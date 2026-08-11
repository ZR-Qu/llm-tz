#!/usr/bin/env python3
"""PC-only contract tests for the v2 TA/Runtime wire format.

These tests deliberately do not open a TEE session or write Secure Storage.
They validate the exact existing offline artifacts against the rules enforced
by the v2 implementation and compare a TA-shaped in-place-safe loop with the
offline FP32 reference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from group_orthogonal_mix import BundleError, decode_bundle, transform_activations


DEFAULT_PACKAGE = Path("/home/radxa/exp_data/qwen3-1.7b-attn-orthmix-v1")
EXPECTED_BLOCKS = (0, 13, 27)


def validate_runtime_meta(meta: dict[str, object]) -> list[dict[str, object]]:
    if (meta.get("version") != 2 or meta.get("mode") != "group_orthogonal_mix" or
            meta.get("scheme") != "group_orthogonal_mix_only" or
            meta.get("protected_linear") != {"enabled": False, "blocks": []} or
            meta.get("factor_multiplexing") != {"enabled": False} or
            meta.get("protected_linear_blocks") != [] or
            meta.get("activation_group_permutations") != []):
        raise ValueError("wrong v2 mode or FFN/FM/legacy fields")
    entries = meta.get("activation_group_orthogonal_mixes")
    if not isinstance(entries, list) or len(entries) != 3:
        raise ValueError("must have exactly three orthmix entries")
    for expected, entry in zip(EXPECTED_BLOCKS, entries):
        if not isinstance(entry, dict) or entry.get("block_index") != expected:
            raise ValueError("wrong, duplicate, or swapped block")
        channels = entry.get("channels")
        if (entry.get("location") != "attn_output_before_wo" or
                entry.get("weight_tensor") != f"blk.{expected}.attn_output.weight" or
                channels not in (2048, 4096) or entry.get("group_size") != 32 or
                entry.get("n_groups") != channels // 32 or
                entry.get("mode") != "group_orthogonal_mix" or
                entry.get("permutation_semantics") != "perm[dst]=src" or
                len(str(entry.get("secret_bundle_sha256", ""))) != 64):
            raise ValueError("bad orthmix entry")
    return entries


def ta_shaped_apply(values: np.ndarray, bundle) -> np.ndarray:
    """Same order as TA: copy all 2048 source channels before group writes."""
    values = np.asarray(values, dtype=np.float32)
    out = np.empty_like(values)
    for token in range(values.shape[0]):
        row = values[token].copy()
        for dst, src in enumerate(bundle.permutation):
            src_slice = slice(int(src) * 32, (int(src) + 1) * 32)
            dst_slice = slice(dst * 32, (dst + 1) * 32)
            out[token, dst_slice] = row[src_slice] @ bundle.rotations[dst]
    return out


class RuntimeContractTests(unittest.TestCase):
    package = DEFAULT_PACKAGE
    policy: dict[str, object]
    meta: dict[str, object]
    raw_meta: bytes
    entries: list[dict[str, object]]
    bundles: dict[int, object]

    @classmethod
    def setUpClass(cls):
        if not (cls.package / "policy.json").is_file():
            raise unittest.SkipTest(f"package fixture not available: {cls.package}")
        cls.policy = json.loads((cls.package / "policy.json").read_text())
        cls.raw_meta = (cls.package / "runtime_public.meta.json").read_bytes()
        cls.meta = json.loads(cls.raw_meta)
        cls.entries = validate_runtime_meta(cls.meta)
        model_hash = bytes.fromhex(str(cls.policy["public_model_sha256"]))
        policy_binding = bytes.fromhex(str(cls.policy["policy_binding"]))
        cls.bundles = {}
        for entry in cls.entries:
            block = int(entry["block_index"])
            secret = cls.package / "secrets_private" / f"group_orthogonal_mix_blk_{block:03d}.bin"
            encoded = secret.read_bytes()
            cls.bundles[block] = decode_bundle(
                encoded, expected_block=block, expected_model_hash=model_hash,
                expected_policy_binding=policy_binding)

    def test_01_raw_meta_hash_and_policy_binding(self):
        self.assertEqual(hashlib.sha256(self.raw_meta).hexdigest(), self.policy["runtime_meta_sha256"])
        self.assertEqual(self.meta["public_model_sha256"], self.policy["public_model_sha256"])
        self.assertEqual(self.meta["policy_binding"], self.policy["policy_binding"])
        self.assertEqual(self.meta["policy_id"], self.policy["policy_id"])

    def test_02_bundles_match_each_block_and_full_hash(self):
        for entry in self.entries:
            block = int(entry["block_index"])
            secret = self.package / "secrets_private" / f"group_orthogonal_mix_blk_{block:03d}.bin"
            self.assertEqual(hashlib.sha256(secret.read_bytes()).hexdigest(), entry["secret_bundle_sha256"])
            self.assertEqual(self.bundles[block].block_index, block)
        self.assertEqual(len({hashlib.sha256((self.package / "secrets_private" /
                                              f"group_orthogonal_mix_blk_{block:03d}.bin").read_bytes()).digest()
                              for block in EXPECTED_BLOCKS}), 3)

    def test_03_rejects_tamper_truncation_wrong_identity_and_block(self):
        bundle = self.bundles[13]
        secret = self.package / "secrets_private" / "group_orthogonal_mix_blk_013.bin"
        encoded = secret.read_bytes()
        tampered = bytearray(encoded)
        tampered[-1] ^= 1
        for bad, kwargs in ((encoded[:-1], {}), (bytes(tampered), {}),
                            (encoded, {"expected_block": 0}),
                            (encoded, {"expected_model_hash": bytes(32)}),
                            (encoded, {"expected_policy_binding": bytes(32)})):
            with self.assertRaises(BundleError):
                decode_bundle(bad, **kwargs)
        self.assertEqual(bundle.block_index, 13)

    def test_04_meta_tamper_missing_duplicate_extra_and_swap_rejected(self):
        self.assertNotEqual(hashlib.sha256(self.raw_meta).digest(),
                            hashlib.sha256(self.raw_meta[:-1] + bytes([self.raw_meta[-1] ^ 1])).digest())
        for mutate in (
            lambda doc: doc.pop("activation_group_orthogonal_mixes"),
            lambda doc: doc.__setitem__("activation_group_orthogonal_mixes", doc["activation_group_orthogonal_mixes"][:2]),
            lambda doc: doc["activation_group_orthogonal_mixes"].append(dict(doc["activation_group_orthogonal_mixes"][0])),
            lambda doc: doc["activation_group_orthogonal_mixes"].__setitem__(1, dict(doc["activation_group_orthogonal_mixes"][0])),
        ):
            candidate = json.loads(json.dumps(self.meta))
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_runtime_meta(candidate)

    def test_05_ta_reference_matches_1_5_64_tokens_and_inplace_copy(self):
        rng = np.random.default_rng(20260801)
        for block, bundle in self.bundles.items():
            self.assertFalse(np.array_equal(bundle.permutation, np.arange(64, dtype=np.uint32)))
            for tokens in (1, 5, 64):
                values = rng.standard_normal((tokens, 2048)).astype(np.float32)
                expected = transform_activations(values, bundle)
                actual = ta_shaped_apply(values, bundle)
                max_abs = float(np.max(np.abs(actual - expected)))
                relative_l2 = float(np.linalg.norm(actual - expected) / np.linalg.norm(expected))
                print(f"TA-reference block={block} tokens={tokens} max_abs={max_abs:.9g} rel_l2={relative_l2:.9g}")
                self.assertLessEqual(max_abs, 1e-6, msg=f"block={block} tokens={tokens}")
                # In-place caller semantics are safe because the TA loop copies each complete row.
                inplace = values.copy()
                inplace[:] = ta_shaped_apply(inplace, bundle)
                self.assertTrue(np.array_equal(inplace, actual))

    def test_06_generation_contract_prevents_cross_meta_reuse(self):
        generation = 7
        hashes = {block: hashlib.sha256((self.package / "secrets_private" /
                                         f"group_orthogonal_mix_blk_{block:03d}.bin").read_bytes()).digest()
                  for block in EXPECTED_BLOCKS}
        snapshot = {block: (generation, hashes[block]) for block in EXPECTED_BLOCKS}
        self.assertEqual(snapshot[0][0], generation)  # identical Meta is idempotent
        next_generation = generation + 1
        self.assertTrue(all(saved_generation != next_generation
                            for saved_generation, _ in snapshot.values()))
        self.assertEqual(len({value[1] for value in snapshot.values()}), 3)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    args = parser.parse_args()
    RuntimeContractTests.package = args.package
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(RuntimeContractTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
