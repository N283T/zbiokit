import os
#!/usr/bin/env python3
"""Wave 5 verification & benchmark suite for zbiokit:
1. VIA-align (`--method via`) & LoL-align (`--method lol`) on 1mbo/1ash, 5l33/1oh0/1ar0,
   and >= 18 SCOPe/PDB remote homolog vs non-homolog pairs (reports AUROC & latency).
2. Superposition output check (`--superpose out.pdb` and `out.cif`).
3. Top8000 `rama8000` Ramachandran separation: real crystal structures vs perturbed decoys.
4. `--with-h` / `--protonate` in-memory `zhyd` clashscore & H-bond checks on contact/interface/qc.
"""
from __future__ import annotations

import json
import math
import random
import subprocess
import tempfile
import time
from pathlib import Path

ZB = Path(__file__).resolve().parent.parent / "zig-out" / "bin" / "zbiokit"
PDB_ROOT = Path(os.environ.get("PDB_MMCIF_ROOT", "./pdb/mmCIF"))


def cif_path(pdb_id: str) -> Path:
    pid = pdb_id.lower()
    return PDB_ROOT / pid[1:3] / f"{pid}.cif.gz"


def run_zb(*args: str) -> tuple[str, float]:
    t0 = time.perf_counter()
    res = subprocess.run([str(ZB), *args], capture_output=True, text=True, check=True)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return res.stdout, dt_ms


def auroc(scores: list[float], labels: list[int]) -> float:
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


def main() -> None:
    print("=== 1. VIA-align & LoL-align Pairwise Benchmark ===")
    homologs = [
        ("1mbo", "1ash", "globin remote (~15% id)"),
        ("1mbo", "1ecd", "globin remote"),
        ("1mbo", "1hlb", "globin remote"),
        ("1mbo", "1hbg", "globin remote"),
        ("1ash", "1lh1", "globin remote"),
        ("1mbo", "2hhb", "globin α vs myoglobin"),
        ("1tim", "1ypi", "TIM-barrel"),
        ("1tim", "7tim", "TIM-barrel"),
        ("1lyz", "1lz1", "lysozyme"),
        ("1oh0", "1ar0", "5l33/1oh0/1ar0 pair"),
    ]
    non_homologs = [
        ("1mbo", "1ubq", "globin vs ubiquitin"),
        ("1mbo", "1tim", "globin vs TIM"),
        ("1mbo", "1lyz", "globin vs lysozyme"),
        ("1ash", "1tim", "globin vs TIM"),
        ("1ash", "1ubq", "globin vs ubiquitin"),
        ("1ubq", "1tim", "ubiquitin vs TIM"),
        ("1ubq", "1lyz", "ubiquitin vs lysozyme"),
        ("1crn", "1ubq", "crambin vs ubiquitin"),
        ("1crn", "1tim", "crambin vs TIM"),
        ("1lyz", "1tim", "lysozyme vs TIM"),
        ("1mbo", "1crn", "globin vs crambin"),
        ("1lh1", "1ubq", "globin vs ubiquitin"),
    ]
    extra_pairs = [
        ("5l33", "1oh0", "extra check"),
        ("5l33", "1ar0", "extra check"),
        ("1lyz", "2lzm", "remote/analog lysozyme"),
    ]

    via_z, via_tm, lol_sc, lol_norm, lol_tm, labels = [], [], [], [], [], []
    via_ms_tot, lol_ms_tot = 0.0, 0.0

    print(f"{'Pair':<10} {'Lbl':>3} {'VIA_Z':>7} {'VIA_RMSD':>8} {'VIA_N':>5} {'VIA_TM':>6} {'ms':>6} | {'LoL':>8} {'LoL/L':>6} {'LoL_RMSD':>8} {'LoL_N':>5} {'LoL_TM':>6} {'ms':>6}  Note")
    for a, b, note in homologs + non_homologs:
        y = 1 if (a, b, note) in homologs else 0
        out_v, dt_v = run_zb("align", "--method", "via", "--ref", str(cif_path(a)), "--model", str(cif_path(b)), "--json")
        jv = json.loads(out_v)
        out_l, dt_l = run_zb("align", "--method", "lol", "--ref", str(cif_path(a)), "--model", str(cif_path(b)), "--json")
        jl = json.loads(out_l)
        via_z.append(jv["z_score"])
        via_tm.append(jv["tm_score"])
        lol_sc.append(jl["lol_score"])
        lol_norm.append(jl["lol_norm"])
        lol_tm.append(jl["tm_score"])
        labels.append(y)
        via_ms_tot += dt_v
        lol_ms_tot += dt_l
        print(
            f"{a}:{b:<5} {y:>3} {jv['z_score']:>7.2f} {jv['rmsd_ca']:>8.3f} {jv['n_aligned']:>5d} {jv['tm_score']:>6.3f} {dt_v:>6.1f} | "
            f"{jl['lol_score']:>8.1f} {jl['lol_norm']:>6.2f} {jl['rmsd_ca']:>8.3f} {jl['n_aligned']:>5d} {jl['tm_score']:>6.3f} {dt_l:>6.1f}  {note}"
        )

    print("\nExtra pairs:")
    for a, b, note in extra_pairs:
        out_v, dt_v = run_zb("align", "--method", "via", "--ref", str(cif_path(a)), "--model", str(cif_path(b)), "--json")
        jv = json.loads(out_v)
        out_l, dt_l = run_zb("align", "--method", "lol", "--ref", str(cif_path(a)), "--model", str(cif_path(b)), "--json")
        jl = json.loads(out_l)
        print(
            f"{a}:{b:<5} {'-':>3} {jv['z_score']:>7.2f} {jv['rmsd_ca']:>8.3f} {jv['n_aligned']:>5d} {jv['tm_score']:>6.3f} {dt_v:>6.1f} | "
            f"{jl['lol_score']:>8.1f} {jl['lol_norm']:>6.2f} {jl['rmsd_ca']:>8.3f} {jl['n_aligned']:>5d} {jl['tm_score']:>6.3f} {dt_l:>6.1f}  {note}"
        )

    n_pairs = len(labels)
    print(f"\nAUROC (n={n_pairs}, {sum(labels)} pos / {n_pairs - sum(labels)} neg):")
    print(f"  VIA Z-score  : {auroc(via_z, labels):.4f}  (mean {via_ms_tot/n_pairs:.1f} ms/pair incl. parse+DSSP)")
    print(f"  VIA TM-score : {auroc(via_tm, labels):.4f}")
    print(f"  LoL score    : {auroc(lol_sc, labels):.4f}  (mean {lol_ms_tot/n_pairs:.1f} ms/pair incl. parse+DSSP)")
    print(f"  LoL norm     : {auroc(lol_norm, labels):.4f}")
    print(f"  LoL TM-score : {auroc(lol_tm, labels):.4f}")

    # 2. Superpose output check
    with tempfile.TemporaryDirectory() as td:
        sp_pdb = Path(td) / "1mbo_1ash.pdb"
        sp_cif = Path(td) / "1mbo_1ash.cif"
        run_zb("align", "--method", "via", "--ref", str(cif_path("1mbo")), "--model", str(cif_path("1ash")), "--superpose", str(sp_pdb), "--json")
        run_zb("align", "--method", "lol", "--ref", str(cif_path("1mbo")), "--model", str(cif_path("1ash")), "--superpose", str(sp_cif), "--json")
        print(f"\n=== 2. Superpose Output ===\n  PDB: {sp_pdb.stat().st_size} B, CIF: {sp_cif.stat().st_size} B")

    # 3. Top8000 Ramachandran check: real crystal vs perturbed decoys
    print("\n=== 3. Top8000 rama8000 Real Crystals vs Perturbed Decoys ===")
    crystals = ["1crn", "1ubq", "1mbo", "1ash", "1lyz", "1tim", "1ilh", "5l33"]
    fav_real, out_real = [], []
    for pid in crystals:
        out, _ = run_zb("geom", "--input", str(cif_path(pid)), "--summary", "--json")
        j = json.loads(out)
        fav_real.append(j["rama_favored_pct"])
        out_real.append(j["rama_outlier_pct"])
        print(f"  Crystal {pid}: rama_fav={j['rama_favored_pct']:5.1f}%  rama_out={j['rama_outlier_pct']:4.1f}%  eval={j['rama_eval']}")
    print(f"  Mean Crystal: rama_fav={sum(fav_real)/len(fav_real):.2f}%  rama_out={sum(out_real)/len(out_real):.2f}%")

    # Generate perturbed backbone decoy from 1mbo (simulating under-sampled backbone noise)
    with tempfile.TemporaryDirectory() as td:
        sup_pdb = Path(td) / "1mbo_clean.pdb"
        run_zb("align", "--method", "via", "--ref", str(cif_path("1mbo")), "--model", str(cif_path("1mbo")), "--superpose", str(sup_pdb))
        # Take chain A lines and add Gaussian coordinate noise (sigma=0.35 A -> distorted phi/psi)
        rng = random.Random(42)
        decoy_lines = []
        for line in sup_pdb.read_text().splitlines():
            if line.startswith("ATOM  ") and line[21] == "A":
                x = float(line[30:38]) + rng.gauss(0.0, 0.35)
                y = float(line[38:46]) + rng.gauss(0.0, 0.35)
                z = float(line[46:54]) + rng.gauss(0.0, 0.35)
                decoy_lines.append(f"{line[:30]}{x:8.3f}{y:8.3f}{z:8.3f}{line[54:]}")
        decoy_lines.append("END")
        decoy_pdb = Path(td) / "1mbo_decoy.pdb"
        decoy_pdb.write_text("\n".join(decoy_lines) + "\n")
        out_d, _ = run_zb("geom", "--input", str(decoy_pdb), "--summary", "--json")
        jd = json.loads(out_d)
        print(f"  Decoy (1mbo σ=0.35Å): rama_fav={jd['rama_favored_pct']:5.1f}%  rama_out={jd['rama_outlier_pct']:4.1f}%  eval={jd['rama_eval']}")

    # 4. --with-h / --protonate check via in-memory zhyd
    print("\n=== 4. In-memory zhyd H-aware Clashscore & H-bonds ===")
    for pid in ["1crn", "1ubq", "1mbo", "1bc8"]:
        c_h, _ = run_zb("contact", "--input", str(cif_path(pid)), "--mode", "clash", "--with-h", "--json")
        c_no, _ = run_zb("contact", "--input", str(cif_path(pid)), "--mode", "clash", "--json")
        hb_h, _ = run_zb("contact", "--input", str(cif_path(pid)), "--mode", "interactions", "--with-h", "--json")
        hb_no, _ = run_zb("contact", "--input", str(cif_path(pid)), "--mode", "interactions", "--json")
        jc_h, jc_no = json.loads(c_h), json.loads(c_no)
        jhb_h, jhb_no = json.loads(hb_h), json.loads(hb_no)
        print(
            f"  {pid}: clash(heavy)={jc_no['clashscore']:5.2f} clash(+H)={jc_h['clashscore']:5.2f} "
            f"(n_atoms={jc_h['n_atoms_eval']}) | hbonds(heavy)={jhb_no['hbonds']:3d} hbonds(+H)={jhb_h['hbonds']:3d}"
        )

    # Check qc --with-h single file
    qc_out, qc_ms = run_zb("qc", "--input", str(cif_path("1bc8")), "--with-h", "--format", "jsonl")
    jq = json.loads(qc_out.strip())
    print(f"  qc --with-h 1bc8 ({qc_ms:.1f} ms): rama_fav={jq['rama_favored_pct']:.1f}% clash={jq['clashscore']:.2f} ihb={jq['interface_hbonds']}")


if __name__ == "__main__":
    main()
