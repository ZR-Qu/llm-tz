"""PC-only v2 Bundle and FP32 transform prototype for group_orthogonal_mix."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import struct

import numpy as np


MAGIC = b"GOM2"
VERSION = 2
MODE_GROUP_ORTHOGONAL_MIX = 1
ROTATION_DTYPE_FP32 = 1
MATRIX_LAYOUT_ROW_MAJOR = 1
HASH_SIZE = 32
MAX_BLOCKS = 48
MAX_U64 = (1 << 64) - 1
MAX_BUNDLE_BYTES = 16 * 1024 * 1024

# magic, version, mode, block, channels, group_size, n_groups, dtype, layout,
# perm_count, payload_bytes, model_hash, policy_binding, payload_sha256
HEADER = struct.Struct("<4sIIIIIIIIIQ32s32s32s")


class BundleError(ValueError):
    """Raised when an untrusted v2 Bundle is structurally or numerically invalid."""


@dataclass(frozen=True)
class BundleV2:
    block_index: int
    channels: int
    group_size: int
    n_groups: int
    model_hash: bytes
    policy_binding: bytes
    permutation: np.ndarray
    rotations: np.ndarray
    mode: int = MODE_GROUP_ORTHOGONAL_MIX
    rotation_dtype: int = ROTATION_DTYPE_FP32
    matrix_layout: int = MATRIX_LAYOUT_ROW_MAJOR


def _checked_mul(left: int, right: int) -> int:
    if left < 0 or right < 0 or (left and right > MAX_U64 // left):
        raise BundleError("integer overflow")
    return left * right


def _checked_add(left: int, right: int) -> int:
    if left < 0 or right < 0 or left > MAX_U64 - right:
        raise BundleError("integer overflow")
    return left + right


def _expected_payload_bytes(n_groups: int, group_size: int) -> int:
    if n_groups <= 0 or group_size <= 0:
        raise BundleError("group dimensions must be positive")
    permutation_bytes = _checked_mul(n_groups, 4)
    matrix_values = _checked_mul(_checked_mul(n_groups, group_size), group_size)
    matrix_bytes = _checked_mul(matrix_values, 4)
    payload_bytes = _checked_add(permutation_bytes, matrix_bytes)
    if payload_bytes > MAX_BUNDLE_BYTES:
        raise BundleError("bundle exceeds stage-1 size limit")
    return payload_bytes


def _as_hash(value: bytes, name: str) -> bytes:
    value = bytes(value)
    if len(value) != HASH_SIZE:
        raise BundleError(f"{name} must be {HASH_SIZE} bytes")
    return value


def _validate_permutation(permutation: np.ndarray, n_groups: int) -> np.ndarray:
    values = np.asarray(permutation)
    if values.shape != (n_groups,):
        raise BundleError("permutation shape mismatch")
    checked = []
    for value in values.tolist():
        integer = int(value)
        if integer < 0 or integer >= n_groups:
            raise BundleError("permutation value out of range")
        checked.append(integer)
    if len(set(checked)) != n_groups:
        raise BundleError("permutation is not a bijection")
    return np.asarray(checked, dtype=np.uint32)


def _validate_rotations(rotations: np.ndarray, n_groups: int, group_size: int) -> np.ndarray:
    matrices = np.asarray(rotations, dtype=np.float32)
    if matrices.shape != (n_groups, group_size, group_size):
        raise BundleError("rotation matrix shape mismatch")
    if not np.isfinite(matrices).all():
        raise BundleError("rotation matrix contains NaN or Inf")
    identity = np.eye(group_size, dtype=np.float64)
    for matrix in matrices:
        error = np.linalg.norm(matrix.astype(np.float64).T @ matrix.astype(np.float64) - identity, ord="fro")
        if error / group_size > 1e-5:
            raise BundleError("rotation matrix is not orthogonal")
    return matrices


def validate_bundle(bundle: BundleV2) -> tuple[np.ndarray, np.ndarray]:
    if bundle.mode != MODE_GROUP_ORTHOGONAL_MIX:
        raise BundleError("unknown mode")
    if bundle.rotation_dtype != ROTATION_DTYPE_FP32:
        raise BundleError("unsupported rotation dtype")
    if bundle.matrix_layout != MATRIX_LAYOUT_ROW_MAJOR:
        raise BundleError("unsupported matrix layout")
    if bundle.block_index < 0 or bundle.block_index >= MAX_BLOCKS:
        raise BundleError("block index out of range")
    expected_channels = _checked_mul(bundle.group_size, bundle.n_groups)
    if bundle.channels != expected_channels:
        raise BundleError("channels does not equal group_size * n_groups")
    _as_hash(bundle.model_hash, "model_hash")
    _as_hash(bundle.policy_binding, "policy_binding")
    _expected_payload_bytes(bundle.n_groups, bundle.group_size)
    return (
        _validate_permutation(bundle.permutation, bundle.n_groups),
        _validate_rotations(bundle.rotations, bundle.n_groups, bundle.group_size),
    )


def encode_bundle(bundle: BundleV2) -> bytes:
    permutation, rotations = validate_bundle(bundle)
    payload = permutation.astype("<u4", copy=False).tobytes()
    payload += rotations.astype("<f4", copy=False).tobytes(order="C")
    expected = _expected_payload_bytes(bundle.n_groups, bundle.group_size)
    if len(payload) != expected:
        raise BundleError("payload length mismatch")
    header = HEADER.pack(
        MAGIC, VERSION, bundle.mode, bundle.block_index, bundle.channels,
        bundle.group_size, bundle.n_groups, bundle.rotation_dtype,
        bundle.matrix_layout, bundle.n_groups, len(payload),
        _as_hash(bundle.model_hash, "model_hash"),
        _as_hash(bundle.policy_binding, "policy_binding"),
        hashlib.sha256(payload).digest(),
    )
    return header + payload


def decode_bundle(blob: bytes, *, expected_block: int | None = None,
                  expected_model_hash: bytes | None = None,
                  expected_policy_binding: bytes | None = None) -> BundleV2:
    if len(blob) < HEADER.size:
        raise BundleError("truncated header")
    (magic, version, mode, block_index, channels, group_size, n_groups,
     rotation_dtype, matrix_layout, perm_count, payload_bytes, model_hash,
     policy_binding, payload_hash) = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise BundleError("bad magic")
    if version != VERSION:
        raise BundleError("unknown version")
    if mode != MODE_GROUP_ORTHOGONAL_MIX:
        raise BundleError("unknown mode")
    if perm_count != n_groups:
        raise BundleError("permutation count mismatch")
    expected_payload = _expected_payload_bytes(n_groups, group_size)
    if payload_bytes != expected_payload:
        raise BundleError("payload length field mismatch")
    if payload_bytes > MAX_U64 - HEADER.size or len(blob) != HEADER.size + payload_bytes:
        raise BundleError("wrong bundle length")
    payload = blob[HEADER.size:]
    if hashlib.sha256(payload).digest() != payload_hash:
        raise BundleError("payload integrity mismatch")
    permutation_bytes = n_groups * 4
    permutation = np.frombuffer(payload[:permutation_bytes], dtype="<u4").copy()
    rotations = np.frombuffer(payload[permutation_bytes:], dtype="<f4").reshape(
        n_groups, group_size, group_size
    ).copy()
    bundle = BundleV2(
        block_index=block_index,
        channels=channels,
        group_size=group_size,
        n_groups=n_groups,
        model_hash=model_hash,
        policy_binding=policy_binding,
        permutation=permutation,
        rotations=rotations,
        mode=mode,
        rotation_dtype=rotation_dtype,
        matrix_layout=matrix_layout,
    )
    validate_bundle(bundle)
    if expected_block is not None and bundle.block_index != expected_block:
        raise BundleError("unexpected block")
    if expected_model_hash is not None and bundle.model_hash != _as_hash(expected_model_hash, "expected_model_hash"):
        raise BundleError("model hash does not match authenticated context")
    if expected_policy_binding is not None and bundle.policy_binding != _as_hash(expected_policy_binding, "expected_policy_binding"):
        raise BundleError("policy binding does not match authenticated context")
    return bundle


def generate_orthogonal_rotations(n_groups: int, group_size: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rotations = np.empty((n_groups, group_size, group_size), dtype=np.float32)
    for dst in range(n_groups):
        q, upper = np.linalg.qr(rng.standard_normal((group_size, group_size)))
        signs = np.sign(np.diag(upper))
        signs[signs == 0] = 1.0
        rotations[dst] = (q * signs).astype(np.float32)
    return rotations


def make_test_bundle(*, block_index: int, channels: int, group_size: int,
                     seed: int, model_hash: bytes, policy_binding: bytes) -> BundleV2:
    if channels % group_size:
        raise BundleError("channels must be divisible by group_size")
    n_groups = channels // group_size
    rng = np.random.default_rng(seed)
    # np.random.Generator.permutation returns values at each destination index:
    # permutation[dst] is the source group used to construct destination dst.
    permutation = rng.permutation(n_groups).astype(np.uint32)
    return BundleV2(
        block_index=block_index,
        channels=channels,
        group_size=group_size,
        n_groups=n_groups,
        model_hash=model_hash,
        policy_binding=policy_binding,
        permutation=permutation,
        rotations=generate_orthogonal_rotations(n_groups, group_size, seed + 1),
    )


def generate_parameters(n_groups: int, group_size: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Generate only the secret transform parameters, before a model hash exists."""
    rng = np.random.default_rng(seed)
    return (
        rng.permutation(n_groups).astype(np.uint32),
        generate_orthogonal_rotations(n_groups, group_size, seed + 1),
    )


def transform_activations(x: np.ndarray, bundle: BundleV2) -> np.ndarray:
    permutation, rotations = validate_bundle(bundle)
    values = np.asarray(x, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != bundle.channels:
        raise BundleError("activation shape mismatch")
    transformed = np.empty_like(values)
    for dst, src in enumerate(permutation):
        src_slice = slice(int(src) * bundle.group_size, (int(src) + 1) * bundle.group_size)
        dst_slice = slice(dst * bundle.group_size, (dst + 1) * bundle.group_size)
        transformed[:, dst_slice] = values[:, src_slice] @ rotations[dst]
    return transformed


def transform_wo_columns(weight: np.ndarray, bundle: BundleV2) -> np.ndarray:
    permutation, rotations = validate_bundle(bundle)
    values = np.asarray(weight, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != bundle.channels:
        raise BundleError("W_O shape mismatch")
    transformed = np.empty_like(values)
    for dst, src in enumerate(permutation):
        src_slice = slice(int(src) * bundle.group_size, (int(src) + 1) * bundle.group_size)
        dst_slice = slice(dst * bundle.group_size, (dst + 1) * bundle.group_size)
        transformed[:, dst_slice] = values[:, src_slice] @ rotations[dst]
    return transformed


def relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    denominator = max(float(np.linalg.norm(expected)), 1e-30)
    return float(np.linalg.norm(actual - expected) / denominator)
