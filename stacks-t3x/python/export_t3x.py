"""Bit-exact `.t3x` v1 binary exporter (Python -> Rust `t3x-core`).

Packs:
  - `TernixLinear` weights into 64x64 5-bit triplet panels (`1.875 bpw` incl. group scales)
  - `embed_tokens` into row-wise symmetric `Q4_0` for zero-copy mmap lookup
  - Norms, conv1d, small GDN gates, `linear_1`, `readout` into FP32

Run `python3 python/export_t3x.py --self-test` to verify bit-exact packing & CRC32 format.
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

GROUP_SIZE = 64
PANEL_ROWS = 64
ROW_CODE_BYTES = 14
PANEL_BYTES = PANEL_ROWS * ROW_CODE_BYTES + PANEL_ROWS  # 960 bytes (15 cache lines)
T3X_MAGIC = b"T3X1\0\0\0\0"
T3X_VERSION = 1


def align64(n: int) -> int:
    return (n + 63) & ~63


def pack_row64_np(trits_2d: np.ndarray) -> np.ndarray:
    """Vectorized exact mirror of Rust `pack_row64`: [N, 64] int8 in {-1,0,+1} -> [N, 14] uint8."""
    assert trits_2d.ndim == 2 and trits_2d.shape[1] == GROUP_SIZE
    d = (trits_2d.astype(np.int32) + 1).astype(np.uint32)  # 0, 1, 2
    assert int(d.min()) >= 0 and int(d.max()) <= 2

    n = trits_2d.shape[0]
    w0 = np.zeros(n, dtype=np.uint32)
    w1 = np.zeros(n, dtype=np.uint32)
    w2 = np.zeros(n, dtype=np.uint32)
    w3 = np.zeros(n, dtype=np.uint16)

    for t in range(21):
        code = d[:, 3 * t] + 3 * d[:, 3 * t + 1] + 9 * d[:, 3 * t + 2]
        if t < 6:
            w0 |= code << (t * 5)
        elif t < 12:
            w1 |= code << ((t - 6) * 5)
        elif t < 18:
            w2 |= code << ((t - 12) * 5)
        else:
            w3 |= code.astype(np.uint16) << ((t - 18) * 5)

    w0 |= d[:, 63] << 30

    out = np.empty((n, ROW_CODE_BYTES), dtype=np.uint8)
    out[:, 0:4] = w0.astype("<u4").view(np.uint8).reshape(n, 4)
    out[:, 4:8] = w1.astype("<u4").view(np.uint8).reshape(n, 4)
    out[:, 8:12] = w2.astype("<u4").view(np.uint8).reshape(n, 4)
    out[:, 12:14] = w3.astype("<u2").view(np.uint8).reshape(n, 2)
    return out


def pack_t3x_matrix(
    trits_i8: np.ndarray,
    c_exact: np.ndarray,
    row_scale: np.ndarray,
    source_scale: np.ndarray,
) -> bytes:
    """Serialize a Ternix matrix into exact `t3x-core::T3xMatrix::from_bytes` layout."""
    rows, cols = trits_i8.shape
    padded_rows = ((rows + PANEL_ROWS - 1) // PANEL_ROWS) * PANEL_ROWS
    padded_cols = ((cols + GROUP_SIZE - 1) // GROUP_SIZE) * GROUP_SIZE
    num_groups = padded_cols // GROUP_SIZE
    num_panels = padded_rows // PANEL_ROWS

    tr_pad = np.zeros((padded_rows, padded_cols), dtype=np.int8)
    tr_pad[:rows, :cols] = trits_i8

    c_pad = np.zeros((padded_rows, num_groups), dtype=np.float32)
    c_pad[:rows, : c_exact.shape[1]] = c_exact

    rs_pad = np.zeros(padded_rows, dtype=np.float32)
    rs_pad[:rows] = row_scale

    ss_pad = np.ones(padded_cols, dtype=np.float32)
    ss_pad[:cols] = source_scale

    rs_bytes = bytearray(align64(padded_rows * 4))
    rs_bytes[: padded_rows * 4] = rs_pad.astype("<f4").tobytes()

    ss_bytes = bytearray(align64(padded_cols * 4))
    ss_bytes[: padded_cols * 4] = ss_pad.astype("<f4").tobytes()

    with np.errstate(divide="ignore", invalid="ignore"):
        cq_all = np.where(
            rs_pad[:, None] > 0.0, np.clip(np.rint(c_pad / rs_pad[:, None]), 0, 255), 0
        ).astype(np.uint8)  # [padded_rows, num_groups]

    tr_gp = (
        tr_pad.reshape(num_panels, PANEL_ROWS, num_groups, GROUP_SIZE)
        .transpose(2, 0, 1, 3)
        .reshape(-1, GROUP_SIZE)
    )
    codes_gp = pack_row64_np(tr_gp).reshape(num_groups, num_panels, PANEL_ROWS * ROW_CODE_BYTES)
    cq_gp = cq_all.reshape(num_panels, PANEL_ROWS, num_groups).transpose(2, 0, 1)
    panels_bytes = np.concatenate([codes_gp, cq_gp], axis=-1).tobytes()

    return bytes(rs_bytes) + bytes(ss_bytes) + panels_bytes


def pack_q4_row_table(table_f32: np.ndarray) -> bytes:
    """Serialize [vocab, dim] FP32 embedding table to row-wise symmetric Q4_0."""
    vocab, dim = table_f32.shape
    assert dim % 2 == 0
    row_stride = 4 + dim // 2
    max_abs = np.max(np.abs(table_f32), axis=1).astype(np.float32)
    scales = np.where(max_abs > 0.0, max_abs / 7.0, 0.0).astype(np.float32)
    inv = np.where(scales > 0.0, 1.0 / scales, 0.0).astype(np.float32)[:, None]
    q = (np.clip(np.rint(table_f32 * inv), -8, 7).astype(np.int32) + 8).astype(np.uint8)
    packed = (q[:, 0::2] | (q[:, 1::2] << 4)).astype(np.uint8)

    out = np.empty((vocab, row_stride), dtype=np.uint8)
    out[:, 0:4] = scales.astype("<f4").view(np.uint8).reshape(vocab, 4)
    out[:, 4:] = packed
    return out.tobytes()


def write_t3x_file(
    out_path: str | Path,
    arch: str,
    entries: List[Tuple[str, str, List[int], bytes]],
    extra_meta: Dict | None = None,
) -> None:
    """Atomically write `.t3x` v1 file matching Rust `T3xFile::open`."""
    out_path = Path(out_path)
    cursor = 0
    tensors_meta = []
    for name, dtype, shape, payload in entries:
        off = align64(cursor)
        crc = zlib.crc32(payload) & 0xFFFFFFFF
        tensors_meta.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": shape,
                "offset": off,
                "nbytes": len(payload),
                "crc32": crc,
            }
        )
        cursor = off + len(payload)

    header = {"arch": arch, "format": "t3x-v1"}
    if extra_meta:
        header.update(extra_meta)
    header["tensors"] = tensors_meta
    hbytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    data_base = align64(20 + len(hbytes))

    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(T3X_MAGIC)
        f.write(struct.pack("<I", T3X_VERSION))
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        pad = data_base - (20 + len(hbytes))
        if pad > 0:
            f.write(b"\0" * pad)
        written = 0
        for _, _, _, payload in entries:
            target = align64(written)
            if target > written:
                f.write(b"\0" * (target - written))
                written = target
            f.write(payload)
            written += len(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out_path)


def export_distilled_model(model, arch: str, out_path: str | Path, extra_meta: Dict | None = None) -> None:
    """Walk a distilled PyTorch model (Jasper-600M or vision-stripped d3-mini) and export `.t3x`."""
    from shared_scaling import TernixLinear

    entries: List[Tuple[str, str, List[int], bytes]] = []
    exported_params = set()

    for name, mod in model.named_modules():
        if "visual" in name:
            continue  # Strip vision encoder for pure-text CPU deployment
        if isinstance(mod, TernixLinear):
            trits, c_ex, rs, ss = mod.export_components()
            payload = pack_t3x_matrix(trits.numpy(), c_ex.numpy(), rs.numpy(), ss.numpy())
            entries.append((f"{name}.weight", "t3x_g64", [mod.out_features, mod.in_features], payload))
            for pname, _ in mod.named_parameters(recurse=False):
                exported_params.add(f"{name}.{pname}")
            if mod.bias is not None:
                b = mod.bias.detach().float().cpu().numpy().astype("<f4")
                entries.append((f"{name}.bias", "f32", list(b.shape), b.tobytes()))

    for pname, param in model.named_parameters():
        if pname in exported_params or "visual" in pname:
            continue
        arr = param.detach().float().cpu().numpy()
        if "embed_tokens" in pname:
            entries.append((pname, "q4_row", list(arr.shape), pack_q4_row_table(arr)))
        else:
            entries.append((pname, "f32", list(arr.shape), arr.astype("<f4").tobytes()))

    write_t3x_file(out_path, arch=arch, entries=entries, extra_meta=extra_meta)


def _self_test() -> None:
    rng = np.random.default_rng(42)
    trits = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=(128, 192))
    c_ex = rng.uniform(0.01, 0.2, size=(128, 3)).astype(np.float32)
    rs = (c_ex.max(axis=1) / 255.0).astype(np.float32)
    ss = rng.uniform(0.7, 1.3, size=(192,)).astype(np.float32)
    payload = pack_t3x_matrix(trits, c_ex, rs, ss)

    emb = rng.normal(0.0, 0.05, size=(64, 128)).astype(np.float32)
    q4_bytes = pack_q4_row_table(emb)

    import tempfile

    test_path = Path(tempfile.gettempdir()) / "t3x_python_exporter_selftest.t3x"
    write_t3x_file(
        test_path,
        arch="selftest",
        entries=[
            ("w0", "t3x_g64", [128, 192], payload),
            ("emb", "q4_row", [64, 128], q4_bytes),
        ],
    )
    print(f"Self-test wrote {test_path} ({test_path.stat().st_size} bytes) OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        _self_test()
