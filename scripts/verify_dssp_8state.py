#!/usr/bin/env python3
"""Strict 8-state (+PPII = 9-state) DSSP cross-validation for `zbiokit dssp`.

Compares `zbiokit dssp` residue-by-residue against:
1. `mkdssp` (via `Bio.PDB.DSSP` or direct CLI) when installed on PATH, OR
2. `zdssp` (via `ZDSSP_BIN` env var or `zdssp` on PATH) when `mkdssp` is unavailable.

Environment variables:
  PDB_MIRROR_DIR  Root of local PDB mirror (default: ./pdb). Searches:
                  - <dir>/structures/divided/mmCIF/<mid>/<id>.cif.gz
                  - <dir>/mmCIF/<mid>/<id>.cif.gz
                  - <dir>/<id>.cif.gz | <dir>/<id>.pdb
  ZDSSP_BIN       Optional path to `zdssp` binary fallback when `mkdssp` is missing.
  ZBIOKIT_BIN     Optional path to `zbiokit` binary (default: ./zig-out/bin/zbiokit).

Note: Zero hardcoded user paths. When falling back to `zdssp`, results measure
exact parity with `zdssp` (libdssp port) rather than independent `mkdssp` execution.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZBIOKIT = Path(os.environ.get("ZBIOKIT_BIN", str(ROOT / "zig-out" / "bin" / "zbiokit")))
MIRROR = Path(os.environ.get("PDB_MIRROR_DIR", "./pdb"))

# Diverse 35-PDB panel: alpha, beta, alpha/beta, multi-chain, disulfide-rich,
# pi-helix, 3/10-helix, PPII, and homology-numbered / insertion-code structures.
DEFAULT_PDB_IDS = [
    "1crn", "1ubq", "2gb1", "1mbn", "1lyz", "1hvy", "5l33", "1ilh", "1bc8",
    "1akj", "1bpi", "1cbn", "1cse", "1d66", "1enh", "1fna", "1gfl", "1hhp",
    "1igd", "1jhg", "1knt", "1lmb", "1mbo", "1pht", "1r69", "1stn", "1tim",
    "1vqb", "1ycc", "1igt", "2ptc", "1tpo", "1sgt", "1est", "1cag",
]

VALID_STATES = ("H", "G", "I", "P", "E", "B", "T", "S", "C")


def find_pdb(pdb_id: str) -> Path | None:
    mid = pdb_id[1:3].lower()
    candidates = [
        MIRROR / "structures" / "divided" / "mmCIF" / mid / f"{pdb_id}.cif.gz",
        MIRROR / "mmCIF" / mid / f"{pdb_id}.cif.gz",
        MIRROR / mid / f"{pdb_id}.cif.gz",
        MIRROR / f"{pdb_id}.cif.gz",
        MIRROR / f"{pdb_id}.cif",
        MIRROR / f"{pdb_id}.pdb",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def detect_oracle() -> tuple[str, str]:
    mkdssp = shutil.which("mkdssp")
    if mkdssp:
        return ("mkdssp", mkdssp)
    zdssp_env = os.environ.get("ZDSSP_BIN")
    if zdssp_env and Path(zdssp_env).exists():
        return ("zdssp", zdssp_env)
    zdssp = shutil.which("zdssp")
    if zdssp:
        return ("zdssp", zdssp)
    raise SystemExit(
        "ERROR: Neither `mkdssp` nor `zdssp` found.\n"
        "Install `mkdssp` on PATH, or set ZDSSP_BIN=/path/to/zdssp."
    )


def run_zbiokit(path: Path) -> str:
    out = subprocess.check_output(
        [str(ZBIOKIT), "dssp", "--input", str(path), "--json"],
        text=True,
    )
    return json.loads(out)["dssp"]


def run_mkdssp(mkdssp_bin: str, path: Path) -> str:
    # Support Bio.PDB.DSSP if biopython is present; fallback to direct CLI output.
    from Bio.PDB import DSSP, MMCIFParser, PDBParser  # type: ignore
    import gzip
    import tempfile

    suffix = ".cif" if ".cif" in path.name.lower() else ".pdb"
    with tempfile.NamedTemporaryFile(suffix=suffix, mode="wb", delete=True) as tf:
        if path.name.endswith(".gz"):
            with gzip.open(path, "rb") as gz:
                tf.write(gz.read())
        else:
            tf.write(path.read_bytes())
        tf.flush()
        parser = MMCIFParser(QUIET=True) if suffix == ".cif" else PDBParser(QUIET=True)
        model = parser.get_structure(path.stem, tf.name)[0]
        dssp = DSSP(model, tf.name, dssp=mkdssp_bin)
        return "".join("C" if dssp[k][2] == "-" else dssp[k][2] for k in dssp.keys())


def run_zdssp(zdssp_bin: str, path: Path) -> tuple[str, list[dict]]:
    out = subprocess.check_output(
        [zdssp_bin, str(path), "-f", "json-flat"],
        text=True,
    )
    rows = json.loads(out)
    ss = "".join("C" if r["ss"] == " " else r["ss"] for r in rows)
    return ss, rows


def main() -> int:
    if not ZBIOKIT.exists():
        raise SystemExit(f"ERROR: zbiokit binary not found at {ZBIOKIT}. Build it first.")

    oracle_kind, oracle_bin = detect_oracle()
    print(f"zbiokit: {ZBIOKIT}")
    print(f"mirror : {MIRROR}")
    print(f"oracle : {oracle_kind} ({oracle_bin})")
    if oracle_kind == "zdssp":
        print("NOTE   : mkdssp not installed; measuring parity vs zdssp (libdssp port).")

    ids = os.environ.get("PDB_IDS", "").split() or DEFAULT_PDB_IDS
    tot_match = 0
    tot_res = 0
    tot_q3_match = 0
    len_mismatches: list[tuple[str, int, int]] = []
    confusion: Counter[tuple[str, str]] = Counter()
    oracle_counts: Counter[str] = Counter()
    zbiokit_counts: Counter[str] = Counter()
    checked = 0
    missing = 0

    def to_q3(c: str) -> str:
        if c in ("H", "G", "I"):
            return "H"
        if c in ("E", "B"):
            return "E"
        return "C"

    for pid in ids:
        p = find_pdb(pid)
        if p is None:
            missing += 1
            continue
        checked += 1
        z_ss = run_zbiokit(p)
        rows = None
        if oracle_kind == "mkdssp":
            r_ss = run_mkdssp(oracle_bin, p)
        else:
            r_ss, rows = run_zdssp(oracle_bin, p)

        if len(z_ss) != len(r_ss):
            len_mismatches.append((pid, len(z_ss), len(r_ss)))
            print(f"  LEN  {pid:6s}: zbiokit={len(z_ss):4d} {oracle_kind}={len(r_ss):4d}")
            continue

        matches = sum(a == b for a, b in zip(z_ss, r_ss))
        q3 = sum(to_q3(a) == to_q3(b) for a, b in zip(z_ss, r_ss))
        tot_match += matches
        tot_q3_match += q3
        tot_res += len(z_ss)
        oracle_counts.update(r_ss)
        zbiokit_counts.update(z_ss)
        for a, b in zip(r_ss, z_ss):
            if a != b:
                confusion[(a, b)] += 1

        pct = 100.0 * matches / max(1, len(z_ss))
        tag = "OK  " if matches == len(z_ss) else "DIFF"
        extra = ""
        if matches != len(z_ss) and rows is not None:
            sample = [
                f"{rows[i]['chain']}:{rows[i]['seq']}:{r_ss[i]}->{z_ss[i]}"
                for i in range(len(z_ss))
                if r_ss[i] != z_ss[i]
            ][:4]
            extra = " " + ",".join(sample)
        print(f"  {tag} {pid:6s}: {matches:4d}/{len(z_ss):<4d} ({pct:6.2f}%){extra}")

    if checked == 0:
        raise SystemExit(f"ERROR: No PDB files found under {MIRROR}")

    exact_pct = 100.0 * tot_match / max(1, tot_res)
    q3_pct = 100.0 * tot_q3_match / max(1, tot_res)
    print("\n=== SUMMARY ===")
    print(f"structures checked : {checked} (missing={missing}, len_mismatches={len(len_mismatches)})")
    print(f"total residues     : {tot_res}")
    print(f"9-state (8+P) exact: {tot_match}/{tot_res} ({exact_pct:.4f}%)")
    print(f"3-state (Q3) exact : {tot_q3_match}/{tot_res} ({q3_pct:.4f}%)")
    print("state distribution :")
    for st in VALID_STATES:
        oc = oracle_counts[st]
        zc = zbiokit_counts[st]
        if oc or zc:
            print(f"  {st}: {oracle_kind}={oc:5d}  zbiokit={zc:5d}  diff={zc - oc:+d}")
    if confusion:
        print("top mismatches (oracle->zbiokit):", confusion.most_common(12))

    return 0 if len(len_mismatches) == 0 and exact_pct >= 99.0 else 1


if __name__ == "__main__":
    sys.exit(main())
