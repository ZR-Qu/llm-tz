#!/usr/bin/env python3
"""Unit tests for stage-2 validation and atomic-publish guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "gguf_split"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from group_orthogonal_mix import BundleError, decode_bundle, encode_bundle, make_test_bundle
from obfuscate_group_orthogonal_mix import (
    CHANNELS,
    GROUP_SIZE,
    Stage2Error,
    atomic_publish,
    derive_policy_binding,
    parse_blocks,
    orthmix_profile,
    require_expected_input_hash,
    write_policy,
)


class Stage2Tests(unittest.TestCase):
    def test_01_blocks_are_explicit_and_fixed(self):
        self.assertEqual(parse_blocks("0,13,27"), (0, 13, 27))
        for value in ("", "0,13,13", "0,14,27", "0,13"):
            with self.assertRaises(Stage2Error):
                parse_blocks(value)

    def test_02_policy_binding_is_explicit_and_deterministic(self):
        first = derive_policy_binding("qwen3-stage2-policy")
        self.assertEqual(first, derive_policy_binding("qwen3-stage2-policy"))
        self.assertNotEqual(first, bytes(32))
        with self.assertRaises(Stage2Error):
            derive_policy_binding(" ")

    def test_03_bundle_rejects_block_or_binding_mismatch(self):
        model_hash = hashlib.sha256(b"public gguf").digest()
        binding = derive_policy_binding("qwen3-stage2-policy")
        bundle = make_test_bundle(block_index=13, channels=CHANNELS, group_size=GROUP_SIZE,
                                  seed=7, model_hash=model_hash, policy_binding=binding)
        encoded = encode_bundle(bundle)
        with self.assertRaises(BundleError):
            decode_bundle(encoded, expected_block=0)
        with self.assertRaises(BundleError):
            decode_bundle(encoded, expected_policy_binding=derive_policy_binding("other-policy"))

    def test_04_atomic_publish_removes_interrupted_stage(self):
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "output"
            def interrupted(staging):
                (staging / "partial.gguf").write_bytes(b"partial")
                raise OSError("simulated write interruption")
            with self.assertRaises(OSError):
                atomic_publish(output, interrupted)
            self.assertFalse(output.exists())

    def test_05_numeric_dimensions_are_fixed_for_stage_2(self):
        self.assertEqual(CHANNELS, 2048)
        self.assertEqual(GROUP_SIZE, 32)
        self.assertEqual(CHANNELS // GROUP_SIZE, 64)

    def test_06_expected_input_hash_rejects_wrong_source(self):
        with tempfile.TemporaryDirectory() as root:
            model = Path(root) / "original.gguf"
            model.write_bytes(b"original")
            expected = hashlib.sha256(b"original").hexdigest()
            self.assertEqual(require_expected_input_hash(model, expected), expected)
            with self.assertRaises(Stage2Error):
                require_expected_input_hash(model, hashlib.sha256(b"other").hexdigest())
            with self.assertRaises(Stage2Error):
                require_expected_input_hash(model, "not-a-hash")

    def test_07_policy_uses_the_v2_binding_and_disables_ffn_fm(self):
        with tempfile.TemporaryDirectory() as root:
            policy_path = Path(root) / "policy.json"
            binding = derive_policy_binding("llm-tz-qwen3-1.7b-attn-orthmix-v1")
            write_policy(
                policy_path,
                policy_id="llm-tz-qwen3-1.7b-attn-orthmix-v1",
                policy_binding=binding,
                model_name="public_group_orthogonal_mix.gguf",
                model_hash="a" * 64,
                runtime_meta_name="runtime_public.meta.json",
                runtime_meta_hash="b" * 64,
                manifest_name="manifest.json",
                manifest_hash="c" * 64,
                policy_binding_source="new formal policy.json:policy_id",
            )
            policy = json.loads(policy_path.read_text())
            self.assertEqual(policy["policy_binding"], binding.hex())
            self.assertFalse(policy["protected_linear"]["enabled"])
            self.assertFalse(policy["activation_group_permutation"]["enabled"])
            self.assertTrue(policy["activation_group_orthogonal_mix"]["enabled"])
            self.assertEqual(policy["activation_group_orthogonal_mix"]["blocks"], [0, 13, 27])

    def test_08_supported_wo_profiles_include_qwen3_4b(self):
        self.assertEqual(orthmix_profile((2048, 2048)), (2048, 2048))
        self.assertEqual(orthmix_profile((4096, 2560)), (2560, 4096))
        with self.assertRaises(Stage2Error):
            orthmix_profile((2560, 2560))


if __name__ == "__main__":
    unittest.main(verbosity=2)
