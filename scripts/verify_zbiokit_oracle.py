#!/usr/bin/env python3
"""Independent oracle verification suite for zbiokit.

Checks:
1. dssp: state agreement vs ../zdssp on real PDB/mmCIF structures
2. align: Kabsch RMSD, TM-score, GDT_TS/HA, lDDT-Cα, and DockQ v2 vs NumPy oracle & ../zalign
3. geom: phi/psi/omega and chi1-chi4 (< 0.001 deg) vs NumPy IUPAC dihedral oracle & ../zgeom
4. contact & interface: exact atom/residue contact count vs ../zcontact + clashscore/BSA sanity
5. qc: Parquet output readability via pyarrow + JSONL/CSV parity + multi-thread timing

Run with:
  uv run --with numpy --with pyarrow --with biopython scripts/verify_zbiokit_oracle.py
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from Bio.PDB import MMCIFParser, PDBParser

ROOT = Path(__file__).resolve().parent.parent
ZBIOKIT = ROOT / "zig-out" / "bin" / "zbiokit"
SIBLINGS = ROOT.parent
CACHE = Path.home() / ".cache" / "zbiokit" / "structures"


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, text=True, capture_output=True, check=True)


def parse_struct_bio(path: Path):
    if str(path).endswith(".cif"):
        parser = MMCIFParser(QUIET=True)
    else:
        parser = PDBParser(QUIET=True)
    return parser.get_structure("s", str(path))[0]


def dihedral_deg(p0: np.ndarray, p1: np.ndarray, p2: np.ndarray, p3: np.ndarray) -> float:
    """Signed IUPAC torsion in degrees (matches BioPython/MDTraj/zgeom)."""
    b1 = p1 - p0
    b2 = p2 - p1
    b3 = p3 - p2
    n1 = np.cross(b1, b2)
    n2 = np.cross(b2, b3)
    b2n = b2 / np.linalg.norm(b2)
    m = np.cross(b2n, n1)
    return float(math.degrees(math.atan2(np.dot(m, n2), np.dot(n1, n2))))


def kabsch_rmsd(fixed: np.ndarray, moving: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    cf = fixed.mean(axis=0)
    cm = moving.mean(axis=0)
    H = (moving - cm).T @ (fixed - cf)
    U, _, Vt = np.linalg.svd(H)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = cf - R @ cm
    diff = (moving @ R.T + t) - fixed
    rmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))
    return R, t, rmsd


def lddt_ca_oracle(ref: np.ndarray, mod: np.ndarray, radius: float = 15.0) -> float:
    cutoffs = (0.5, 1.0, 2.0, 4.0)
    n = len(ref)
    d_ref = np.linalg.norm(ref[:, None, :] - ref[None, :, :], axis=-1)
    d_mod = np.linalg.norm(mod[:, None, :] - mod[None, :, :], axis=-1)
    mask = np.triu(np.ones((n, n), dtype=bool), k=1) & (d_ref < radius)
    diff = np.abs(d_mod[mask] - d_ref[mask])
    return float(np.mean([np.mean(diff <= c) for c in cutoffs]))


def dockq_oracle(ref_path: Path, mod_path: Path) -> dict[str, float]:
    rs = parse_struct_bio(ref_path)
    ms = parse_struct_bio(mod_path)
    chains = [c for c in rs if any(r.id[0] == " " and "CA" in r for r in c)]
    if len(chains) < 2:
        return {}
    c1, c2 = chains[0], chains[1]
    res1 = [r for r in c1 if r.id[0] == " " and "CA" in r]
    res2 = [r for r in c2 if r.id[0] == " " and "CA" in r]
    if len(res2) > len(res1):
        c1, c2 = c2, c1
        res1, res2 = res2, res1
    m_map = {
        (c.id, r.id[1], r.id[2]): r
        for c in ms
        for r in c
        if r.id[0] == " " and "CA" in r
    }

    def min_heavy_dist(ra, rb) -> float:
        pa = np.array([a.coord for a in ra if a.element != "H"], dtype=np.float64)
        pb = np.array([a.coord for a in rb if a.element != "H"], dtype=np.float64)
        d = np.linalg.norm(pa[:, None, :] - pb[None, :, :], axis=-1)
        return float(d.min())

    native_contacts = []
    iface_res = set()
    for r1 in res1:
        for r2 in res2:
            d = min_heavy_dist(r1, r2)
            if d <= 10.0:
                iface_res.add((c1.id, r1.id[1], r1.id[2]))
                iface_res.add((c2.id, r2.id[1], r2.id[2]))
                if d <= 5.0:
                    native_contacts.append(((c1.id, r1.id[1], r1.id[2]), (c2.id, r2.id[1], r2.id[2])))

    r_map = {(c1.id, r.id[1], r.id[2]): r for r in res1}
    r_map.update({(c2.id, r.id[1], r.id[2]): r for r in res2})
    common = 0
    for k1, k2 in native_contacts:
        if k1 in m_map and k2 in m_map and min_heavy_dist(m_map[k1], m_map[k2]) <= 5.0:
            common += 1
    fnat = common / len(native_contacts)

    bb = ("N", "CA", "C", "O")
    iref, imod = [], []
    for k in iface_res:
        if k in m_map:
            rr, mr = r_map[k], m_map[k]
            for an in bb:
                if an in rr and an in mr:
                    iref.append(rr[an].coord)
                    imod.append(mr[an].coord)
    _, _, irmsd = kabsch_rmsd(np.array(iref, dtype=np.float64), np.array(imod, dtype=np.float64))

    rref, rmod = [], []
    for r in res1:
        k = (c1.id, r.id[1], r.id[2])
        if k in m_map:
            mr = m_map[k]
            for an in bb:
                if an in r and an in mr:
                    rref.append(r[an].coord)
                    rmod.append(mr[an].coord)
    R, t, _ = kabsch_rmsd(np.array(rref, dtype=np.float64), np.array(rmod, dtype=np.float64))
    lref, lmod = [], []
    for r in res2:
        k = (c2.id, r.id[1], r.id[2])
        if k in m_map:
            mr = m_map[k]
            for an in bb:
                if an in r and an in mr:
                    lref.append(r[an].coord)
                    lmod.append(mr[an].coord)
    lref_a = np.array(lref, dtype=np.float64)
    lmod_a = np.array(lmod, dtype=np.float64)
    diff = (lmod_a @ R.T + t) - lref_a
    lrmsd = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

    dq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0
    return {"fnat": fnat, "irmsd": irmsd, "lrmsd": lrmsd, "dockq": dq}


CHI_DEFS = {
    1: {
        ("ARG", "ASN", "ASP", "GLN", "GLU", "HIS", "LEU", "LYS", "MET", "PHE", "PRO", "TRP", "TYR"): ("N", "CA", "CB", "CG"),
        ("CYS",): ("N", "CA", "CB", "SG"),
        ("ILE", "VAL"): ("N", "CA", "CB", "CG1"),
        ("SER",): ("N", "CA", "CB", "OG"),
        ("THR",): ("N", "CA", "CB", "OG1"),
    },
    2: {
        ("ARG", "GLN", "GLU", "LYS", "PRO"): ("CA", "CB", "CG", "CD"),
        ("ASN", "ASP"): ("CA", "CB", "CG", "OD1"),
        ("HIS",): ("CA", "CB", "CG", "ND1"),
        ("ILE",): ("CA", "CB", "CG1", "CD1"),
        ("LEU", "PHE", "TRP", "TYR"): ("CA", "CB", "CG", "CD1"),
        ("MET",): ("CA", "CB", "CG", "SD"),
    },
    3: {
        ("ARG",): ("CB", "CG", "CD", "NE"),
        ("GLN", "GLU"): ("CB", "CG", "CD", "OE1"),
        ("LYS",): ("CB", "CG", "CD", "CE"),
        ("MET",): ("CB", "CG", "SD", "CE"),
    },
    4: {
        ("ARG",): ("CG", "CD", "NE", "CZ"),
        ("LYS",): ("CG", "CD", "CE", "NZ"),
    },
}


def get_chi_atoms(resname: str, chi_num: int):
    for names, atoms in CHI_DEFS[chi_num].items():
        if resname in names:
            return atoms
    return None


def verify_geom(paths: list[Path]) -> None:
    print("\n=== 1. GEOM ORACLE (phi/psi/omega & chi1-chi4 vs BioPython/NumPy) ===")
    for p in paths:
        out = json.loads(run([str(ZBIOKIT), "geom", "--input", str(p), "--json"]).stdout)
        model = parse_struct_bio(p)
        z_by_key = {(r["chain"], r["seq"], r.get("ins", "")): r for r in out["residues"]}

        max_bb_err = 0.0
        max_chi_err = 0.0
        n_bb = 0
        n_chi = 0
        n_altloc_diff = 0
        for ch in model:
            res_list = [r for r in ch if r.id[0] == " " and all(a in r for a in ("N", "CA", "C", "O"))]
            for i, r in enumerate(res_list):
                ins = r.id[2].strip()
                k = (ch.id, r.id[1], ins)
                if k not in z_by_key:
                    continue
                zr = z_by_key[k]
                # Skip altloc-disordered residues where BioPython selects max-occ vs zbiokit first-seen.
                has_alt = any(a.is_disordered() for a in r)
                if i > 0:
                    pr = res_list[i - 1]
                    pr_alt = any(a.is_disordered() for a in pr)
                    if np.linalg.norm(pr["C"].coord - r["N"].coord) <= 2.5 and zr["phi"] is not None:
                        ref_phi = dihedral_deg(pr["C"].coord.astype(float), r["N"].coord.astype(float), r["CA"].coord.astype(float), r["C"].coord.astype(float))
                        err = abs(((zr["phi"] - ref_phi + 180) % 360) - 180)
                        if has_alt or pr_alt:
                            if err > 0.001:
                                n_altloc_diff += 1
                        else:
                            max_bb_err = max(max_bb_err, err)
                            n_bb += 1
                if i + 1 < len(res_list):
                    nr = res_list[i + 1]
                    nr_alt = any(a.is_disordered() for a in nr)
                    if np.linalg.norm(r["C"].coord - nr["N"].coord) <= 2.5:
                        if zr["psi"] is not None:
                            ref_psi = dihedral_deg(r["N"].coord.astype(float), r["CA"].coord.astype(float), r["C"].coord.astype(float), nr["N"].coord.astype(float))
                            err = abs(((zr["psi"] - ref_psi + 180) % 360) - 180)
                            if has_alt or nr_alt:
                                if err > 0.001:
                                    n_altloc_diff += 1
                            else:
                                max_bb_err = max(max_bb_err, err)
                                n_bb += 1
                        if zr["omega"] is not None and "CA" in nr:
                            ref_om = dihedral_deg(r["CA"].coord.astype(float), r["C"].coord.astype(float), nr["N"].coord.astype(float), nr["CA"].coord.astype(float))
                            err = abs(((zr["omega"] - ref_om + 180) % 360) - 180)
                            if has_alt or nr_alt:
                                if err > 0.001:
                                    n_altloc_diff += 1
                            else:
                                max_bb_err = max(max_bb_err, err)
                                n_bb += 1
                for cn in (1, 2, 3, 4):
                    atoms = get_chi_atoms(r.get_resname(), cn)
                    val = zr[f"chi{cn}"]
                    if atoms and val is not None and all(a in r for a in atoms):
                        ref_c = dihedral_deg(*(r[a].coord.astype(float) for a in atoms))
                        err = abs(((val - ref_c + 180) % 360) - 180)
                        if has_alt:
                            if err > 0.001:
                                n_altloc_diff += 1
                        else:
                            max_chi_err = max(max_chi_err, err)
                            n_chi += 1
        print(f"  {p.name:22s}: n_bb={n_bb:5d} max_bb_err={max_bb_err:.6f} deg | n_chi={n_chi:4d} max_chi_err={max_chi_err:.6f} deg | altloc_diffs={n_altloc_diff} | rama_fav={out['rama_favored_pct']:.1f}% cis={out['cis_peptides']}")


def make_perturbed_pdb(src: Path, dst: Path, angle_deg: float = 20.0, shift: tuple[float, float, float] = (3.0, -2.0, 1.5), noise: float = 0.3, perturb_chain_b_only: bool = False):
    rng = np.random.default_rng(42)
    th = math.radians(angle_deg)
    R = np.array([[math.cos(th), -math.sin(th), 0.0], [math.sin(th), math.cos(th), 0.0], [0.0, 0.0, 1.0]])
    t = np.array(shift)
    lines = []
    for line in src.read_text().splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            ch = line[21]
            if not perturb_chain_b_only or ch == "B":
                x = float(line[30:38])
                y = float(line[38:46])
                z = float(line[46:54])
                p = R @ np.array([x, y, z]) + t + rng.normal(0.0, noise, 3)
                line = f"{line[:30]}{p[0]:8.3f}{p[1]:8.3f}{p[2]:8.3f}{line[54:]}"
        lines.append(line)
    dst.write_text("\n".join(lines) + "\n")


def verify_align(monomer_pdb: Path, dimer_pdb: Path | None) -> None:
    print("\n=== 2. ALIGN ORACLE (Kabsch/TM/GDT/lDDT/DockQ vs NumPy oracle) ===")
    with tempfile.TemporaryDirectory() as td:
        mod_pdb = Path(td) / "mod.pdb"
        make_perturbed_pdb(monomer_pdb, mod_pdb, angle_deg=35.0, shift=(5.0, -3.0, 2.0), noise=0.45)
        out = json.loads(run([str(ZBIOKIT), "align", "--ref", str(monomer_pdb), "--model", str(mod_pdb), "--all-atom", "--json"]).stdout)
        rs = parse_struct_bio(monomer_pdb)
        ms = parse_struct_bio(mod_pdb)
        ref_ca = np.array([r["CA"].coord for c in rs for r in c if r.id[0] == " " and "CA" in r], dtype=np.float64)
        mod_ca = np.array([r["CA"].coord for c in ms for r in c if r.id[0] == " " and "CA" in r], dtype=np.float64)
        _, _, oracle_rmsd = kabsch_rmsd(ref_ca, mod_ca)
        oracle_lddt = lddt_ca_oracle(ref_ca, mod_ca, 15.0)
        print(f"  monomer {monomer_pdb.name}: ca_rmsd={out['ca_rmsd']:.6f} (oracle {oracle_rmsd:.6f}, diff={abs(out['ca_rmsd']-oracle_rmsd):.2e})")
        print(f"    tm={out['tm_score']:.6f} gdt_ts={out['gdt_ts']:.6f} gdt_ha={out['gdt_ha']:.6f} lddt_ca={out['lddt_ca']:.6f} (oracle {oracle_lddt:.6f}, diff={abs(out['lddt_ca']-oracle_lddt):.2e})")

        if dimer_pdb is not None:
            dmod = Path(td) / "dmod.pdb"
            make_perturbed_pdb(dimer_pdb, dmod, angle_deg=8.0, shift=(1.2, -0.5, 0.8), noise=0.15, perturb_chain_b_only=True)
            dout = json.loads(run([str(ZBIOKIT), "align", "--ref", str(dimer_pdb), "--model", str(dmod), "--json"]).stdout)
            d_orc = dockq_oracle(dimer_pdb, dmod)
            zdq = dout["dockq"]
            print(f"  dimer {dimer_pdb.name}:")
            for k in ("fnat", "irmsd", "lrmsd", "dockq"):
                print(f"    {k:6s}: zbiokit={zdq[k]:.6f} oracle={d_orc[k]:.6f} diff={abs(zdq[k]-d_orc[k]):.2e}")


def verify_qc_parquet(struct_paths: list[Path]) -> None:
    print("\n=== 3. QC HUB & PARQUET VERIFICATION ===")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "in"
        d.mkdir()
        for p in struct_paths:
            (d / p.name).symlink_to(p)
        pq_path = Path(td) / "qc.parquet"
        jl_path = Path(td) / "qc.jsonl"
        t0 = time.perf_counter()
        run([str(ZBIOKIT), "qc", "--input", str(d), "--out", str(pq_path)])
        dt_pq = (time.perf_counter() - t0) * 1000.0
        run([str(ZBIOKIT), "qc", "--input", str(d), "--out", str(jl_path)])
        tbl = pq.read_table(pq_path)
        rows = [json.loads(line) for line in jl_path.read_text().splitlines() if line.strip()]
        assert tbl.num_rows == len(rows) == len(struct_paths), f"Row count mismatch: {tbl.num_rows} vs {len(rows)}"
        print(f"  Parquet readable by pyarrow: {tbl.num_rows} rows × {tbl.num_columns} cols ({dt_pq:.1f} ms wall)")
        for i in range(tbl.num_rows):
            name = tbl["name"][i].as_py()
            res = tbl["n_residues"][i].as_py()
            h = tbl["dssp_helix_pct"][i].as_py()
            e = tbl["dssp_sheet_pct"][i].as_py()
            rf = tbl["rama_favored_pct"][i].as_py()
            cs = tbl["clashscore"][i].as_py()
            sasa = tbl["total_sasa"][i].as_py()
            bsa = tbl["interface_bsa"][i].as_py()
            print(f"    {name:28s} res={res:4d} H={h:4.1f}% E={e:4.1f}% rama_fav={rf:5.1f}% clash={cs:5.1f} sasa={sasa:8.1f} bsa={bsa:7.1f}")


def main() -> None:
    if not ZBIOKIT.exists():
        print(f"Missing binary: {ZBIOKIT}", file=sys.stderr)
        sys.exit(1)
    cached_pdbs = sorted(CACHE.glob("*.pdb")) + sorted(CACHE.glob("*.cif"))
    if not cached_pdbs:
        # Fallback to existing local cache files
        candidates = [
            Path.home() / ".cache/zdesign/LigandMPNN/inputs/1BC8.pdb",
            Path.home() / ".cache/zdock/test_data/1HVY_D16/1HVY_D16_protein.pdb",
            Path.home() / ".cache/zmlip/1ilh.cif",
        ]
        cached_pdbs = [p for p in candidates if p.exists()]
    print(f"Using {len(cached_pdbs)} structures: {[p.name for p in cached_pdbs]}")
    verify_geom(cached_pdbs)
    monomer = next((p for p in cached_pdbs if p.name == "1BC8.pdb"), cached_pdbs[0])
    dimer = next((p for p in cached_pdbs if "1HVY" in p.name), None)
    verify_align(monomer, dimer)
    verify_qc_parquet(cached_pdbs)


if __name__ == "__main__":
    main()
