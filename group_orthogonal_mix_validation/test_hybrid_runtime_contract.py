#!/usr/bin/env python3
"""Schema-only contracts for the version-3 FFN + orthmix deployment path."""

from __future__ import annotations

import copy
import unittest


EXPECTED_BLOCKS = (0, 13, 27)
HEX = "a" * 64


def validate_hybrid_runtime_meta(meta: dict[str, object]) -> None:
    if meta.get("version") != 3 or meta.get("mode") != "ffn_and_group_orthogonal_mix":
        raise ValueError("wrong hybrid version or mode")
    if meta.get("protected_linear", {}).get("enabled") is not True:
        raise ValueError("FFN protection must be enabled")
    ffn_blocks = meta.get("protected_linear_blocks")
    if not isinstance(ffn_blocks, list) or not ffn_blocks:
        raise ValueError("hybrid Meta requires protected_linear_blocks")
    if meta.get("activation_group_permutations") != []:
        raise ValueError("legacy group permutation must be disabled")

    entries = meta.get("activation_group_orthogonal_mixes")
    if not isinstance(entries, list) or len(entries) != len(EXPECTED_BLOCKS):
        raise ValueError("hybrid Meta requires exactly three orthmix entries")
    for expected_block, entry in zip(EXPECTED_BLOCKS, entries):
        if not isinstance(entry, dict) or entry.get("block_index") != expected_block:
            raise ValueError("wrong, duplicate, or swapped orthmix block")
        channels = entry.get("channels")
        if (entry.get("location") != "attn_output_before_wo" or
                entry.get("weight_tensor") != f"blk.{expected_block}.attn_output.weight" or
                channels not in (2048, 4096) or entry.get("group_size") != 32 or
                entry.get("n_groups") != channels // 32 or
                entry.get("mode") != "group_orthogonal_mix" or
                entry.get("permutation_semantics") != "perm[dst]=src" or
                len(str(entry.get("secret_bundle_sha256", ""))) != 64):
            raise ValueError("invalid orthmix entry")


def validate_hybrid_policy(policy: dict[str, object]) -> None:
    if policy.get("protected_linear", {}).get("enabled") is not True:
        raise ValueError("FFN policy must be enabled")
    orthmix = policy.get("activation_group_orthogonal_mix")
    if not isinstance(orthmix, dict) or orthmix.get("enabled") is not True or \
            orthmix.get("scheme") != "group_orthogonal_mix":
        raise ValueError("orthmix policy must be enabled")
    if tuple(orthmix.get("blocks", ())) != EXPECTED_BLOCKS:
        raise ValueError("wrong orthmix policy blocks")
    if not isinstance(policy.get("orthmix_manifest"), str) or \
            len(str(policy.get("orthmix_manifest_sha256", ""))) != 64:
        raise ValueError("orthmix manifest must be policy-bound")


def valid_meta() -> dict[str, object]:
    return {
        "version": 3,
        "mode": "ffn_and_group_orthogonal_mix",
        "protected_linear": {"enabled": True, "blocks": [0]},
        "factor_multiplexing": {"enabled": True},
        "protected_linear_blocks": [{"block_index": 0, "swiglu_node": "ffn_swiglu"}],
        "activation_group_permutations": [],
        "activation_group_orthogonal_mixes": [
            {
                "block_index": block,
                "location": "attn_output_before_wo",
                "weight_tensor": f"blk.{block}.attn_output.weight",
                "channels": 2048,
                "group_size": 32,
                "n_groups": 64,
                "mode": "group_orthogonal_mix",
                "permutation_semantics": "perm[dst]=src",
                "secret_bundle_sha256": HEX,
            }
            for block in EXPECTED_BLOCKS
        ],
    }


def valid_policy() -> dict[str, object]:
    return {
        "protected_linear": {"enabled": True, "blocks": [0]},
        "activation_group_orthogonal_mix": {
            "enabled": True,
            "scheme": "group_orthogonal_mix",
            "blocks": list(EXPECTED_BLOCKS),
        },
        "orthmix_manifest": "orthmix_manifest.json",
        "orthmix_manifest_sha256": HEX,
    }


class HybridRuntimeContractTests(unittest.TestCase):
    def test_valid_hybrid_meta_and_policy(self):
        validate_hybrid_runtime_meta(valid_meta())
        validate_hybrid_policy(valid_policy())

    def test_valid_qwen3_4b_hybrid_meta(self):
        meta = valid_meta()
        for entry in meta["activation_group_orthogonal_mixes"]:
            entry["channels"] = 4096
            entry["n_groups"] = 128
        validate_hybrid_runtime_meta(meta)

    def test_meta_rejects_partial_or_swapped_protection(self):
        for mutate in (
            lambda meta: meta.__setitem__("version", 2),
            lambda meta: meta.__setitem__("mode", "group_orthogonal_mix"),
            lambda meta: meta.__setitem__("protected_linear_blocks", []),
            lambda meta: meta["protected_linear"].__setitem__("enabled", False),
            lambda meta: meta.__setitem__("activation_group_orthogonal_mixes",
                                          meta["activation_group_orthogonal_mixes"][:2]),
            lambda meta: meta["activation_group_orthogonal_mixes"].__setitem__(1,
                copy.deepcopy(meta["activation_group_orthogonal_mixes"][0])),
        ):
            candidate = valid_meta()
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_hybrid_runtime_meta(candidate)

    def test_policy_rejects_unbound_or_disabled_orthmix(self):
        for mutate in (
            lambda policy: policy["protected_linear"].__setitem__("enabled", False),
            lambda policy: policy["activation_group_orthogonal_mix"].__setitem__("enabled", False),
            lambda policy: policy.pop("orthmix_manifest_sha256"),
            lambda policy: policy["activation_group_orthogonal_mix"].__setitem__("blocks", [0, 13]),
        ):
            candidate = valid_policy()
            mutate(candidate)
            with self.assertRaises(ValueError):
                validate_hybrid_policy(candidate)


if __name__ == "__main__":
    unittest.main(verbosity=2)
