#!/usr/bin/env python3
"""Stage-1 tests for the PC-only group_orthogonal_mix v2 prototype."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

from group_orthogonal_mix import (
    BundleError,
    BundleV2,
    HEADER,
    MAGIC,
    MATRIX_LAYOUT_ROW_MAJOR,
    MODE_GROUP_ORTHOGONAL_MIX,
    ROTATION_DTYPE_FP32,
    VERSION,
    decode_bundle,
    encode_bundle,
    make_test_bundle,
    relative_error,
    transform_activations,
    transform_wo_columns,
)


MODEL_HASH = bytes.fromhex("061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a")
POLICY_BINDING = bytes.fromhex("a93f73b922573ae4ae7de24ee3c45415256e6fe99db73fffb6f869381b1cae11")
DEFAULT_MODEL = Path("/home/radxa/Qwen3-1.7B-Q8_0.gguf")


class Stage1Tests(unittest.TestCase):
    metrics: dict[str, object] = {}
    model_path = DEFAULT_MODEL

    @classmethod
    def setUpClass(cls):
        cls.bundle = make_test_bundle(
            block_index=13,
            channels=2048,
            group_size=32,
            seed=20260731,
            model_hash=MODEL_HASH,
            policy_binding=POLICY_BINDING,
        )
        cls.encoded = encode_bundle(cls.bundle)

    def assert_rejected(self, blob_or_bundle, *, encoded: bool = False, **decode_kwargs):
        with self.assertRaises(BundleError):
            if encoded:
                decode_bundle(blob_or_bundle, **decode_kwargs)
            else:
                encode_bundle(blob_or_bundle)

    def test_01_actual_qwen3_wo_shapes(self):
        if not self.model_path.is_file():
            self.skipTest(f"model fixture not available: {self.model_path}")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))
        from gguf.gguf_reader import GGUFReader

        reader = GGUFReader(str(self.model_path))
        for block in (0, 13, 27):
            tensor = next((item for item in reader.tensors if item.name == f"blk.{block}.attn_output.weight"), None)
            self.assertIsNotNone(tensor)
            self.assertEqual(tuple(int(value) for value in tensor.shape), (2048, 2048))
        self.metrics["qwen3_wo_shape"] = [2048, 2048]
        self.metrics["checked_blocks"] = [0, 13, 27]

    def test_02_fp32_math_2048_channels(self):
        rng = np.random.default_rng(20260801)
        weight = rng.standard_normal((2048, 2048)).astype(np.float32)
        transformed_weight = transform_wo_columns(weight, self.bundle)
        errors = {}
        for tokens in (1, 5):
            x = rng.standard_normal((tokens, 2048)).astype(np.float32)
            baseline = x @ weight.T
            authorized = transform_activations(x, self.bundle) @ transformed_weight.T
            error = relative_error(authorized, baseline)
            self.assertLessEqual(error, 1e-5)
            errors[str(tokens)] = error
        self.metrics["fp32_relative_error"] = errors

    def test_03_bundle_round_trip_and_authenticated_context(self):
        decoded = decode_bundle(
            self.encoded,
            expected_block=13,
            expected_model_hash=MODEL_HASH,
            expected_policy_binding=POLICY_BINDING,
        )
        self.assertEqual(decoded.block_index, self.bundle.block_index)
        self.assertEqual(decoded.channels, self.bundle.channels)
        self.assertEqual(decoded.group_size, self.bundle.group_size)
        self.assertEqual(decoded.n_groups, self.bundle.n_groups)
        self.assertEqual(decoded.model_hash, self.bundle.model_hash)
        self.assertEqual(decoded.policy_binding, self.bundle.policy_binding)
        self.assertTrue(np.array_equal(decoded.permutation, self.bundle.permutation))
        self.assertTrue(np.array_equal(decoded.rotations, self.bundle.rotations))
        self.assert_rejected(self.encoded, encoded=True, expected_block=0)
        self.assert_rejected(self.encoded, encoded=True, expected_policy_binding=bytes(32))
        self.metrics["bundle_bytes"] = len(self.encoded)
        self.metrics["round_trip"] = "pass"

    def test_04_reject_invalid_permutations_and_matrices(self):
        duplicate = self.bundle.permutation.copy()
        duplicate[1] = duplicate[0]
        self.assert_rejected(replace(self.bundle, permutation=duplicate))
        out_of_range = self.bundle.permutation.copy()
        out_of_range[0] = self.bundle.n_groups
        self.assert_rejected(replace(self.bundle, permutation=out_of_range))

        nan_rotations = self.bundle.rotations.copy()
        nan_rotations[0, 0, 0] = np.nan
        self.assert_rejected(replace(self.bundle, rotations=nan_rotations))
        inf_rotations = self.bundle.rotations.copy()
        inf_rotations[0, 0, 0] = np.inf
        self.assert_rejected(replace(self.bundle, rotations=inf_rotations))
        bad_rotations = self.bundle.rotations.copy()
        bad_rotations[0] *= 2.0
        self.assert_rejected(replace(self.bundle, rotations=bad_rotations))

    def test_05_reject_serialization_errors(self):
        self.assert_rejected(self.encoded[:-1], encoded=True)
        fields = list(HEADER.unpack_from(self.encoded))
        fields[1] = VERSION + 1
        self.assert_rejected(HEADER.pack(*fields) + self.encoded[HEADER.size:], encoded=True)
        fields = list(HEADER.unpack_from(self.encoded))
        fields[2] = MODE_GROUP_ORTHOGONAL_MIX + 1
        self.assert_rejected(HEADER.pack(*fields) + self.encoded[HEADER.size:], encoded=True)

        overflow_header = HEADER.pack(
            MAGIC, VERSION, MODE_GROUP_ORTHOGONAL_MIX, 13,
            0xffffffff, 0xffffffff, 0xffffffff,
            ROTATION_DTYPE_FP32, MATRIX_LAYOUT_ROW_MAJOR, 0xffffffff,
            0, MODEL_HASH, POLICY_BINDING, bytes(32),
        )
        self.assert_rejected(overflow_header, encoded=True)
        self.metrics["required_reject_cases"] = [
            "duplicate permutation", "out-of-range permutation", "NaN", "Inf",
            "non-orthogonal matrix", "wrong length", "unknown version",
            "unknown mode", "integer overflow", "wrong block", "wrong policy binding",
        ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()

    Stage1Tests.model_path = args.model
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Stage1Tests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    report = {
        "stage": 1,
        "status": "pass" if result.wasSuccessful() else "fail",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
        "metrics": Stage1Tests.metrics,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(report, indent=2) + "\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
