#!/usr/bin/env python3
"""Tests for combined v3 Meta/Policy construction without generating a GGUF."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import unittest


TOOL = Path(__file__).resolve().parents[1] / "tools" / "gguf_split" / "compose_ffn_orthmix.py"
SPEC = importlib.util.spec_from_file_location("compose_ffn_orthmix", TOOL)
assert SPEC and SPEC.loader
COMPOSE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(COMPOSE)


class CompositionTests(unittest.TestCase):
    def setUp(self):
        self.ffn_runtime = {
            "version": 2,
            "rank": 8,
            "protected_linear_blocks": [{"block_index": 0, "swiglu_node": "ffn_swiglu-0"}],
            "activation_group_permutations": [],
        }
        self.orthmix_runtime = {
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
                    "secret_bundle_sha256": "a" * 64,
                }
                for block in (0, 13, 27)
            ]
        }
        self.ffn_manifest = {"mask_mode": "loro-fm"}
        self.ffn_policy = {"protected_linear": {"enabled": True, "rank": 8, "blocks": [0]}}

    def test_combined_meta_has_both_protection_paths(self):
        runtime = COMPOSE.make_runtime(
            self.ffn_runtime, self.orthmix_runtime, model_hash="b" * 64,
            binding=COMPOSE.policy_binding("hybrid-test"), policy_id="hybrid-test",
            binding_source="test", ffn_manifest=self.ffn_manifest)
        self.assertEqual(runtime["version"], 3)
        self.assertEqual(runtime["mode"], "ffn_and_group_orthogonal_mix")
        self.assertTrue(runtime["protected_linear"]["enabled"])
        self.assertTrue(runtime["factor_multiplexing"]["enabled"])
        self.assertEqual([entry["block_index"] for entry in runtime["activation_group_orthogonal_mixes"]],
                         [0, 13, 27])

    def test_combined_policy_binds_both_manifests(self):
        policy = COMPOSE.make_policy(
            policy_id="hybrid-test", binding=COMPOSE.policy_binding("hybrid-test"),
            binding_source="test", model_name="public_ffn_orthmix.gguf", model_hash="b" * 64,
            runtime_hash="c" * 64, ffn_manifest_hash="d" * 64,
            orthmix_manifest_hash="e" * 64, ffn_policy=self.ffn_policy)
        self.assertEqual(policy["secret_manifest"], "secrets_private/manifest.json")
        self.assertEqual(policy["orthmix_manifest"], "orthmix_manifest.json")
        self.assertTrue(policy["protected_linear"]["enabled"])
        self.assertTrue(policy["activation_group_orthogonal_mix"]["enabled"])
        self.assertFalse(policy["activation_group_permutation"]["enabled"])
        rendered = json.dumps(policy, indent=2)
        self.assertIn('"protected_linear": {\n    "enabled": true', rendered)
        self.assertIn('"activation_group_permutation": {\n    "enabled": false', rendered)

    def test_orthmix_manifest_is_rebound_to_combined_meta(self):
        manifest = COMPOSE.make_orthmix_manifest(
            {"stage": 2, "output_model": "public_group_orthogonal_mix.gguf"},
            model_name="public_ffn_orthmix.gguf", model_hash="b" * 64,
            runtime_hash="c" * 64, policy_id="hybrid-test",
            binding="d" * 64, binding_source="test")
        self.assertEqual(manifest["output_model"], "public_ffn_orthmix.gguf")
        self.assertEqual(manifest["output_model_sha256"], "b" * 64)
        self.assertEqual(manifest["runtime_meta_sha256"], "c" * 64)
        self.assertEqual(manifest["policy_binding"], "d" * 64)

    def test_rejects_swapped_orthmix_blocks(self):
        self.orthmix_runtime["activation_group_orthogonal_mixes"][1]["block_index"] = 0
        with self.assertRaises(COMPOSE.ComposeError):
            COMPOSE.make_runtime(
                self.ffn_runtime, self.orthmix_runtime, model_hash="b" * 64,
                binding=COMPOSE.policy_binding("hybrid-test"), policy_id="hybrid-test",
                binding_source="test", ffn_manifest=self.ffn_manifest)

    def test_qwen3_4b_profile_is_preserved_in_policy(self):
        for entry in self.orthmix_runtime["activation_group_orthogonal_mixes"]:
            entry["channels"] = 4096
            entry["n_groups"] = 128
        self.assertEqual(COMPOSE.orthmix_profile(self.orthmix_runtime), (4096, 32, 128))
        policy = COMPOSE.make_policy(
            policy_id="hybrid-4b", binding=COMPOSE.policy_binding("hybrid-4b"),
            binding_source="test", model_name="public_ffn_orthmix.gguf",
            model_hash="b" * 64, runtime_hash="c" * 64,
            ffn_manifest_hash="d" * 64, orthmix_manifest_hash="e" * 64,
            ffn_policy=self.ffn_policy, orthmix_channels=4096,
            orthmix_group_size=32, orthmix_n_groups=128)
        self.assertEqual(policy["activation_group_orthogonal_mix"]["channels"], 4096)
        self.assertEqual(policy["activation_group_orthogonal_mix"]["n_groups"], 128)


if __name__ == "__main__":
    unittest.main(verbosity=2)
