#!/usr/bin/env python3
"""End-to-end downstream structural QC demo for `zbiokit`.

Exercises:
  - `zbiokit qc --with-h` (JSONL, CSV, and Apache Parquet outputs)
  - `zbiokit clash --with-h`
  - `zbiokit rotamer`
  - `zbiokit dssp`
  - `zbiokit geom` (rama8000 Top8000 contours)
  - `zbiokit sasa`
  - `zbiokit surf`

Validates emitted Parquet files with `pyarrow.parquet` (schema, row count,
finite numeric ranges, and exact parity against JSONL output).

Environment variables:
  PDB_MIRROR_DIR  Root of local PDB mirror (default: ./pdb).
  ZBIOKIT_BIN     Optional path to `zbiokit` binary (default: ./zig-out/bin/zbiokit).

Run with:
  PDB_MIRROR_DIR=/path/to/pdb uv run --with pyarrow python3 scripts/demo_downstream_qc.py
"""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pyarrow.parquet as pq  # type: ignore

ROOT = Path(__file__).resolve().parent.parent
ZBIOKIT = Path(os.environ.get("ZBIOKIT_BIN", str(ROOT / "zig-out" / "bin" / "zbiokit")))
MIRROR = Path(os.environ.get("PDB_MIRROR_DIR", "./pdb"))

SAMPLE_IDS = ["1crn", "1ubq", "2gb1", "1lyz", "1mbn", "1hvy"]

EXPECTED_PARQUET_COLS = [
    "name",
    "ok",
    "n_chains",
    "n_residues",
    "n_atoms",
    "n_heavy_atoms",
    "mean_bfactor",
    "dssp_helix_pct",
    "dssp_sheet_pct",
    "dssp_coil_pct",
    "rama_favored_pct",
    "rama_outlier_pct",
    "cis_peptides",
    "n_clashes",
    "clashscore",
    "worst_clash_overlap",
    "rotamer_eval",
    "rotamer_favored_pct",
    "rotamer_allowed_pct",
    "rotamer_outlier_pct",
    "molprobity_score",
    "total_sasa",
    "interface_bsa",
    "interface_hbonds",
    "interface_salt_bridges",
    "ca_rmsd",
    "tm_score",
    "gdt_ts",
    "lddt_ca",
    "dockq",
]


def find_pdb(pdb_id: str) -> Path | None:
    mid = pdb_id[1:3].lower()
    for c in (
        MIRROR / "structures" / "divided" / "mmCIF" / mid / f"{pdb_id}.cif.gz",
        MIRROR / "mmCIF" / mid / f"{pdb_id}.cif.gz",
        MIRROR / mid / f"{pdb_id}.cif.gz",
        MIRROR / f"{pdb_id}.cif.gz",
        MIRROR / f"{pdb_id}.cif",
        MIRROR / f"{pdb_id}.pdb",
    ):
        if c.exists():
            return c
    return None


def run_json(args: list[str]) -> dict:
    out = subprocess.check_output([str(ZBIOKIT), *args, "--json"], text=True)
    return json.loads(out)


def main() -> int:
    if not ZBIOKIT.exists():
        raise SystemExit(f"ERROR: zbiokit binary not found at {ZBIOKIT}")

    files = [p for pid in SAMPLE_IDS if (p := find_pdb(pid)) is not None]
    if not files:
        raise SystemExit(f"ERROR: No sample PDB files found under {MIRROR}")

    print(f"Found {len(files)} real PDB structure(s) under {MIRROR}")

    with tempfile.TemporaryDirectory() as td:
        in_dir = Path(td) / "structures"
        in_dir.mkdir()
        for p in files:
            (in_dir / p.name).symlink_to(p.resolve())

        out_jsonl = Path(td) / "qc.jsonl"
        out_csv = Path(td) / "qc.csv"
        out_pq = Path(td) / "qc.parquet"

        print("\n=== 1. Batch `zbiokit qc --with-h` (JSONL, CSV, Parquet) ===")
        for fmt, out_path in (("jsonl", out_jsonl), ("csv", out_csv), ("parquet", out_pq)):
            subprocess.check_call(
                [str(ZBIOKIT), "qc", "--input", str(in_dir), "--with-h", "--format", fmt, "--out", str(out_path)]
            )

        jsonl_rows = {json.loads(line)["name"]: json.loads(line) for line in out_jsonl.read_text().splitlines() if line.strip()}
        with out_csv.open() as f:
            csv_rows = {r["name"]: r for r in csv.DictReader(f)}

        table = pq.read_table(out_pq)
        assert table.num_rows == len(files), f"Parquet rows {table.num_rows} != {len(files)}"
        assert table.column_names == EXPECTED_PARQUET_COLS, (
            f"Parquet columns mismatch:\n  got : {table.column_names}\n  want: {EXPECTED_PARQUET_COLS}"
        )
        pq_rows = {r["name"]: r for r in table.to_pylist()}
        assert set(pq_rows.keys()) == set(jsonl_rows.keys()) == set(csv_rows.keys())

        print(f"Parquet verified: {table.num_rows} rows x {table.num_columns} columns")
        print(f"  {'name':14s} {'res':>4s} {'clash':>6s} {'w_ov':>6s} {'ramaF%':>6s} {'rotF%':>6s} {'rotO%':>6s} {'MP':>5s} {'SASA':>8s}")
        for name in sorted(pq_rows):
            pr = pq_rows[name]
            jr = jsonl_rows[name]
            cr = csv_rows[name]
            assert pr["ok"] is True, f"QC failed for {name}"
            for col in ("clashscore", "worst_clash_overlap", "rama_favored_pct", "rotamer_favored_pct", "rotamer_outlier_pct", "molprobity_score", "total_sasa"):
                assert math.isfinite(pr[col]), f"Non-finite {col} in {name}: {pr[col]}"
                assert abs(pr[col] - jr[col]) <= 1e-2, f"Parquet/JSONL mismatch on {name}.{col}: {pr[col]} vs {jr[col]}"
                assert abs(pr[col] - float(cr[col])) <= 1e-2, f"Parquet/CSV mismatch on {name}.{col}: {pr[col]} vs {cr[col]}"
            assert pr["molprobity_score"] >= 0.5, f"MP score below minimum 0.5: {pr['molprobity_score']}"
            print(
                f"  {name:14s} {pr['n_residues']:4d} {pr['clashscore']:6.2f} {pr['worst_clash_overlap']:6.3f} "
                f"{pr['rama_favored_pct']:6.2f} {pr['rotamer_favored_pct']:6.2f} {pr['rotamer_outlier_pct']:6.2f} "
                f"{pr['molprobity_score']:5.2f} {pr['total_sasa']:8.1f}"
            )

        print("\n=== 2. Per-module smoke & consistency checks ===")
        for p in files[:3]:
            cl = run_json(["clash", "--input", str(p), "--with-h", "--top", "5"])
            rot = run_json(["rotamer", "--input", str(p)])
            ds = run_json(["dssp", "--input", str(p)])
            gm = run_json(["geom", "--input", str(p), "--summary"])
            sa = run_json(["sasa", "--input", str(p)])
            sf = run_json(["surf", "--input", str(p)])

            pr = pq_rows[p.name]
            assert abs(cl["clashscore"] - pr["clashscore"]) <= 0.02
            assert abs(rot["favored_pct"] - pr["rotamer_favored_pct"]) <= 0.02
            assert abs(gm["rama_favored_pct"] - pr["rama_favored_pct"]) <= 0.02
            assert abs(sa["total_sasa"] - pr["total_sasa"]) <= 0.05
            assert sf["ses_area"] > 0.0 and sf["sas_area"] >= sf["ses_area"]
            print(
                f"  {p.name:12s}: clash={cl['clashscore']:5.2f} (n={cl['n_clashes']:3d}, hb_ex={cl['n_hbond_exempt']:3d}) "
                f"rotF={rot['favored_pct']:5.1f}% dssp_res={ds['residues']:3d} "
                f"ramaF={gm['rama_favored_pct']:5.1f}% sasa={sa['total_sasa']:7.1f} ses={sf['ses_area']:7.1f}"
            )

    print("\nALL DOWNSTREAM QC CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
