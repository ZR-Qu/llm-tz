#!/usr/bin/env python3
"""Offline integrity checks for a composed FFN + orthmix package."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import unittest

from group_orthogonal_mix import BundleError, decode_bundle
from test_hybrid_runtime_contract import validate_hybrid_policy, validate_hybrid_runtime_meta


DEFAULT_PACKAGE = Path("/home/radxa/exp_data/qwen3-1.7b-ffn-orthmix-v2")
EXPECTED_ORTHMIX_BLOCKS = (0, 13, 27)
EXPECTED_FFN_BLOCKS = tuple(range(28))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class HybridPackageContractTests(unittest.TestCase):
    package = DEFAULT_PACKAGE

    @classmethod
    def setUpClass(cls):
        if not (cls.package / "policy.json").is_file():
            raise unittest.SkipTest(f"package fixture not available: {cls.package}")
        cls.policy = json.loads((cls.package / "policy.json").read_text())
        cls.meta_raw = (cls.package / "runtime_public.meta.json").read_bytes()
        cls.meta = json.loads(cls.meta_raw)
        cls.ffn_manifest = json.loads((cls.package / "secrets_private" / "manifest.json").read_text())
        cls.orthmix_manifest = json.loads((cls.package / "orthmix_manifest.json").read_text())

    def test_01_policy_binds_final_public_artifacts(self):
        policy = self.policy
        self.assertEqual(sha256_file(self.package / policy["model"]), policy["public_model_sha256"])
        self.assertEqual(hashlib.sha256(self.meta_raw).hexdigest(), policy["runtime_meta_sha256"])
        self.assertEqual(sha256_file(self.package / policy["secret_manifest"]),
                         policy["secret_manifest_sha256"])
        self.assertEqual(sha256_file(self.package / policy["orthmix_manifest"]),
                         policy["orthmix_manifest_sha256"])

    def test_02_v3_meta_and_policy_enable_exact_components(self):
        validate_hybrid_runtime_meta(self.meta)
        validate_hybrid_policy(self.policy)
        self.assertEqual(tuple(self.policy["protected_linear"]["block_indices"]), EXPECTED_FFN_BLOCKS)
        self.assertEqual(tuple(entry["block_index"] for entry in self.meta["protected_linear_blocks"]),
                         EXPECTED_FFN_BLOCKS)

    def test_03_ffn_factor_manifest_and_data_match(self):
        manifest = self.ffn_manifest
        self.assertEqual(manifest["mask_mode"], "loro-fm")
        self.assertEqual(manifest["rank"], 8)
        self.assertEqual(tuple(manifest["block_indices"]), EXPECTED_FFN_BLOCKS)
        factor = self.package / "secrets_private" / manifest["fm_factor_file"]
        self.assertEqual(sha256_file(factor), manifest["fm_factor_bin_sha256"])
        for entry in manifest["protected_linear_blocks"]:
            self.assertEqual(sha256_file(self.package / "secrets_private" / entry["secret_file"]),
                             entry["secret_bin_sha256"])

    def test_04_orthmix_manifest_matches_final_meta_and_bundles(self):
        manifest = self.orthmix_manifest
        policy = self.policy
        self.assertEqual(manifest["output_model"], policy["model"])
        self.assertEqual(manifest["output_model_sha256"], policy["public_model_sha256"])
        self.assertEqual(manifest["runtime_meta"], policy["runtime_meta"])
        self.assertEqual(manifest["runtime_meta_sha256"], policy["runtime_meta_sha256"])
        self.assertEqual(manifest["policy_id"], policy["policy_id"])
        self.assertEqual(manifest["policy_binding"], policy["policy_binding"])

        entries = {entry["block_index"]: entry
                   for entry in self.meta["activation_group_orthogonal_mixes"]}
        bundles = {entry["block_index"]: entry for entry in manifest["bundles"]}
        self.assertEqual(tuple(entries), EXPECTED_ORTHMIX_BLOCKS)
        self.assertEqual(tuple(bundles), EXPECTED_ORTHMIX_BLOCKS)
        for block in EXPECTED_ORTHMIX_BLOCKS:
            secret = self.package / bundles[block]["secret"]
            self.assertEqual(sha256_file(secret), bundles[block]["bundle_sha256"])
            self.assertEqual(bundles[block]["bundle_sha256"], entries[block]["secret_bundle_sha256"])

    def test_05_bundles_are_bound_to_final_model_and_policy(self):
        model_hash = bytes.fromhex(self.policy["public_model_sha256"])
        binding = bytes.fromhex(self.policy["policy_binding"])
        for entry in self.meta["activation_group_orthogonal_mixes"]:
            block = entry["block_index"]
            encoded = (self.package / "secrets_private" /
                       f"group_orthogonal_mix_blk_{block:03d}.bin").read_bytes()
            decoded = decode_bundle(encoded, expected_block=block,
                                    expected_model_hash=model_hash,
                                    expected_policy_binding=binding)
            self.assertEqual(decoded.block_index, block)
            with self.assertRaises(BundleError):
                decode_bundle(encoded, expected_block=(block + 1) % 28,
                              expected_model_hash=model_hash,
                              expected_policy_binding=binding)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PACKAGE)
    args = parser.parse_args()
    HybridPackageContractTests.package = args.package.resolve()
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(HybridPackageContractTests))
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
