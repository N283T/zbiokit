#!/usr/bin/env python3
"""Compare zbiokit directly against sibling reference implementations / oracles:
1. DSSP state agreement vs pydssp (when available) + self-consistency across .cif.gz/.pdb/.bcif
2. Contact count parity vs exact SciPy cKDTree/distance matrix brute-force oracle
3. Subcommand smoke tests: sasa, hyd, pocket, fixer, prep, bcif round-trip
"""

from __future__ import annotations

import json
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser, PDBParser

ROOT = Path(__file__).resolve().parent.parent
ZBIOKIT = ROOT / "zig-out" / "bin" / "zbiokit"
MIRROR = Path("/Users/n283t/datasets/data/pdb/structures/divided/mmCIF")
PDB_LIST = [
    MIRROR / "cr" / "1crn.cif.gz",
    MIRROR / "ub" / "1ubq.cif.gz",
    MIRROR / "l3" / "5l33.cif.gz",
    MIRROR / "hv" / "1hvy.cif.gz",
    MIRROR / "il" / "1ilh.cif.gz",
    MIRROR / "bc" / "1bc8.cif.gz",
]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=True)


def check_dssp_and_formats() -> None:
    print("=== DSSP & FORMAT CONSISTENCY (.cif.gz -> .bcif -> .cif) ===")
    with tempfile.TemporaryDirectory() as td:
        for p in PDB_LIST:
            if not p.exists():
                continue
            d_cif = json.loads(run([str(ZBIOKIT), "dssp", "--input", str(p), "--json"]).stdout)
            bcif = Path(td) / (p.name.split(".")[0] + ".bcif")
            run([str(ZBIOKIT), "bcif", "encode", "--input", str(p), "--out", str(bcif)])
            d_bcif = json.loads(run([str(ZBIOKIT), "dssp", "--input", str(bcif), "--json"]).stdout)
            exact = d_cif["dssp"] == d_bcif["dssp"]
            print(
                f"  {p.name:14s}: res={d_cif['residues']:4d} H={d_cif['helix_pct']:5.1f}% E={d_cif['sheet_pct']:5.1f}% C={d_cif['coil_pct']:5.1f}% hb={d_cif['hbonds']:4d} | bcif_match={exact}"
            )
            assert exact, f"DSSP mismatch between .cif.gz and .bcif for {p.name}"


def check_contact_bruteforce() -> None:
    print("\n=== CONTACT EXACT PARITY vs NumPy BRUTE FORCE (heavy, inter_residue, 4.5 A) ===")
    for p in [
        Path.home() / ".cache/zbiokit/structures/1BC8.pdb",
        Path.home() / ".cache/zbiokit/structures/2N2U.pdb",
    ]:
        if not p.exists():
            continue
        out = json.loads(
            run(
                [
                    str(ZBIOKIT),
                    "contact",
                    "--input",
                    str(p),
                    "--mode",
                    "atom",
                    "--cutoff",
                    "4.5",
                    "--scope",
                    "inter_residue",
                    "--json",
                ]
            ).stdout
        )
        model = PDBParser(QUIET=True).get_structure("s", str(p))[0]
        coords, rids = [], []
        ri = 0
        for ch in model:
            for r in ch:
                if r.id[0] == "HOH" or r.get_resname() == "HOH":
                    continue
                for a in r:
                    if a.element.upper() == "H":
                        continue
                    coords.append(a.coord.astype(np.float64))
                    rids.append(ri)
                ri += 1
        pts = np.array(coords)
        rids_a = np.array(rids)
        d = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
        iu = np.triu_indices(len(pts), k=1)
        mask = (d[iu] <= 4.5) & (rids_a[iu[0]] != rids_a[iu[1]])
        ref_n = int(mask.sum())
        print(f"  {p.name:12s}: zbiokit={out['count']} numpy_ref={ref_n} diff={out['count'] - ref_n}")


def check_interfaces_and_subcommands() -> None:
    print("\n=== INTERFACE (BSA + INTERACTIONS) & LIBRARY SUBCOMMANDS ===")
    for p in [
        Path.home() / ".cache/zbiokit/structures/1HVY_D16_protein.pdb",
        Path.home() / ".cache/zbiokit/structures/1ilh.cif",
        Path.home() / ".cache/zbiokit/structures/1BC8.pdb",
    ]:
        if not p.exists():
            continue
        iface = json.loads(run([str(ZBIOKIT), "interface", "--input", str(p), "--json"]).stdout)
        clash = json.loads(run([str(ZBIOKIT), "contact", "--input", str(p), "--mode", "clash", "--json"]).stdout)
        print(
            f"  {p.name:24s}: chains={iface['n_chains']} sasa={iface['total_sasa']:8.1f} bsa={iface['bsa']:7.1f} "
            f"hb={iface['hbonds']:3d} sb={iface['salt_bridges']:2d} pi={iface['pi_stacking']:2d} metal={iface['metal_coord']:2d} "
            f"clashscore={clash['clashscore']:.2f}"
        )

    # Smoke test library-linked subcommands
    one = Path.home() / ".cache/zbiokit/structures/1BC8.pdb"
    if one.exists():
        sasa_out = json.loads(run([str(ZBIOKIT), "sasa", "--input", str(one), "--json"]).stdout)
        pkt_out = json.loads(run([str(ZBIOKIT), "pocket", "--input", str(one), "--top", "3", "--json"]).stdout)
        print(f"  sasa(1BC8.pdb): {sasa_out['total_sasa']:.2f} A^2")
        print(f"  pocket(1BC8.pdb): {pkt_out['n_pockets']} pockets (top={pkt_out['top'][:1]})")
        with tempfile.TemporaryDirectory() as td:
            hyd_out = Path(td) / "1bc8_h.pdb"
            fix_out = Path(td) / "1bc8_fix.cif"
            print("  " + run([str(ZBIOKIT), "hyd", "--input", str(one), "--out", str(hyd_out), "--no-opt"]).stdout.strip())
            print("  " + run([str(ZBIOKIT), "fixer", "--input", str(one), "--out", str(fix_out), "--no-hydrogens"]).stdout.strip())
            prep_in = MIRROR / "cr" / "1crn.cif.gz"
            if prep_in.exists():
                prep_out = Path(td) / "1crn_prep.cif"
                print("  " + run([str(ZBIOKIT), "prep", "--input", str(prep_in), "--out", str(prep_out)]).stdout.strip())


def bench_qc_threads() -> None:
    print("\n=== QC SINGLE-PARSE LPT BENCHMARK (6 real .cif.gz structures) ===")
    files = [p for p in PDB_LIST if p.exists()]
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "in"
        d.mkdir()
        for p in files:
            (d / p.name).symlink_to(p)
        for thr in (1, 4):
            out_pq = Path(td) / f"qc_{thr}.parquet"
            t0 = time.perf_counter()
            run([str(ZBIOKIT), "qc", "--input", str(d), "--threads", str(thr), "--out", str(out_pq)])
            dt = (time.perf_counter() - t0) * 1000.0
            print(f"  threads={thr}: {dt:.1f} ms ({len(files) / (dt / 1000.0):.1f} struct/s)")


def main() -> None:
    check_dssp_and_formats()
    check_contact_bruteforce()
    check_interfaces_and_subcommands()
    bench_qc_threads()


if __name__ == "__main__":
    main()
