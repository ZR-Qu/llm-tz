#!/usr/bin/env python3
"""Unit tests for the FFN-only package path used before orthmix composition."""

import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def load_tool(name):
    path = ROOT / "tools" / "gguf_split" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROTECTED = load_tool("obfuscate_protected_linear")
POLICY = load_tool("obfuscate_protection_policy")


class FfnOfflineToolTests(unittest.TestCase):
    def test_loro_fm_scale_is_exact_delta_std_ratio(self):
        rng = np.random.default_rng(7)
        weight = rng.normal(size=(4, 6)).astype(np.float32)
        pool = {
            "a": rng.normal(size=(4, 6, 2)).astype(np.float32),
            "b": rng.normal(size=(4, 2, 4)).astype(np.float32),
            "shape_class": 0,
            "noise_mag": 0.04,
        }
        delta, _, diagnostics = PROTECTED.build_loro_fm_delta(
            weight, 2, pool, 2, 0.35, rng
        )
        ratio = float(np.std(delta, dtype=np.float64) / np.std(weight, dtype=np.float64))
        self.assertAlmostEqual(ratio, 0.35, places=6)
        self.assertAlmostEqual(diagnostics["actual_delta_ratio"], 0.35, places=6)

    def test_merge_runtime_meta_accepts_ffn_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pl_meta = root / "protected.json"
            output = root / "runtime.json"
            pl_meta.write_text(json.dumps({
                "version": 2,
                "scheme": "factor_multiplexed_protected_linear_offload",
                "rank": 8,
                "dtype": "fp32",
                "selection": "all_ffn",
                "protected_linear_blocks": [{"block_index": 0}],
            }))
            merged, _, act = POLICY.merge_runtime_meta(
                pl_meta, root / "missing-activation.json", output
            )
            self.assertEqual(merged["policy_components"], ["protected_linear"])
            self.assertEqual(merged["activation_group_permutations"], [])
            self.assertEqual(act["scheme"], "disabled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
