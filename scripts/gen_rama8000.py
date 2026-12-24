#!/usr/bin/env python3
"""Pack CC BY 4.0 Richardson Lab Top8000 rama8000 2°×2° contour grids into a compact binary.

Source: https://github.com/rlabduke/reference_data/tree/master/Top8000/Top8000_ramachandran_pct_contour_grids
License: Creative Commons Attribution 4.0 International (CC BY 4.0)
Reference: Williams et al., Protein Science 27:293-315 (2018).

Usage:
    python3 scripts/gen_rama8000.py /tmp/rama8000 src/rama8000_data.bin

Quantization:
    Stores 6 classes (general, ile_val, gly, trans_pro, pre_pro, cis_pro) as 180×180 u8 grids
    using log-scale mapping for positive densities in [1e-5, 1.0]:
        q = 0                          if v < 1e-5
        q = round(1 + 254 * (log10(v) + 5) / 5)   clamped to [1, 255]
    Then encodes each 32,400-byte grid with simple byte-RLE (pairs of (count, value),
    where count in 1..255) prefixed by u32 little-endian encoded length.
    Total size is compact (~40–80 KB) while preserving smooth bilinear interpolation
    around the 0.0005, 0.001, 0.002, and 0.02 MolProbity contour boundaries.
"""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

CLASSES = [
    ("general", "rama8000-general-noGPIVpreP.data", 0.0005),
    ("ile_val", "rama8000-ileval-nopreP.data", 0.001),
    ("gly", "rama8000-gly-sym.data", 0.001),
    ("trans_pro", "rama8000-transpro.data", 0.001),
    ("pre_pro", "rama8000-prepro-noGP.data", 0.001),
    ("cis_pro", "rama8000-cispro.data", 0.002),
]

N_BINS = 180
LOG_MIN = -4.0  # 1e-4
LOG_SPAN = 4.0  # up to 1.0


def quantize(v: float) -> int:
    if v < 1e-4:
        return 0
    lv = max(LOG_MIN, min(0.0, math.log10(v)))
    q = round(1.0 + 254.0 * (lv - LOG_MIN) / LOG_SPAN)
    return max(1, min(255, q))


def dequantize(q: int) -> float:
    if q == 0:
        return 0.0
    return 10.0 ** (LOG_MIN + (q - 1) * LOG_SPAN / 254.0)


def load_grid(path: Path) -> tuple[list[float], list[int]]:
    raw = [0.0] * (N_BINS * N_BINS)
    for line in path.read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        phi, psi, val = float(parts[0]), float(parts[1]), float(parts[2])
        bi = int(round((phi + 179.0) / 2.0)) % N_BINS
        bj = int(round((psi + 179.0) / 2.0)) % N_BINS
        raw[bi * N_BINS + bj] = val
    q = [quantize(v) for v in raw]
    return raw, q


def rle_encode(data: list[int]) -> bytes:
    out = bytearray()
    i = 0
    n = len(data)
    while i < n:
        val = data[i]
        cnt = 1
        while i + cnt < n and data[i + cnt] == val and cnt < 255:
            cnt += 1
        out.append(cnt)
        out.append(val)
        i += cnt
    return bytes(out)


def classify(v: float, allowed_cut: float) -> int:
    if v >= 0.02:
        return 2
    if v >= allowed_cut:
        return 1
    return 0


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"Usage: {sys.argv[0]} <rama8000_dir> <out.bin>")
    src_dir = Path(sys.argv[1])
    out_path = Path(sys.argv[2])

    blob = bytearray(b"RM8K")
    blob += struct.pack("<HH", N_BINS, len(CLASSES))

    for name, fname, allowed_cut in CLASSES:
        raw, q = load_grid(src_dir / fname)
        enc = rle_encode(q)
        blob += struct.pack("<I", len(enc))
        blob += enc

        # Verify quantization fidelity against exact region thresholds
        mismatches = 0
        for rv, qv in zip(raw, q):
            if classify(rv, allowed_cut) != classify(dequantize(qv), allowed_cut):
                mismatches += 1
        pct = 100.0 * mismatches / len(raw)
        nz = sum(1 for v in q if v > 0)
        print(f"{name:10s}: nonzero={nz:5d}/32400  rle={len(enc):6d} B  boundary_diff={mismatches:3d} ({pct:.3f}%)")

    out_path.write_bytes(bytes(blob))
    print(f"Wrote {out_path} ({len(blob)} bytes)")


if __name__ == "__main__":
    main()
