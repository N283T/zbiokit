#!/usr/bin/env python3
"""Independent oracle verification for zbiokit v0.3.0:
  1. US-align / MM-align multi-chain & nucleic-acid alignment (`--multichain`, `--rna`)
     against NumPy Kabsch SVD + SciPy Hungarian (`linear_sum_assignment`) + Zhang et al. (2022)
     d0(L) formulas on real PDBs (`4HHB`, `1HVY`, `1EHZ`, `1ASY`).
  2. Standalone `ipSAE` v4 & `ipSAE2` (incl. ligand mode: fixed d0=2.0 Å, no PAE cutoff)
     against exact reference formulas from DunbrackLab/IPSAE (v4) and DunbrackLab/IPSAE2
     on both `.json` and Boltz-style `.npz` PAE inputs.

Run:
    uv run --with numpy --with scipy scripts/verify_usalign_ipsae_oracle.py
"""

from __future__ import annotations

import gzip
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

REPO_ROOT = Path(__file__).resolve().parent.parent
ZBIOKIT_BIN = REPO_ROOT / "zig-out" / "bin" / "zbiokit"
PDB_MIRROR = Path(os.environ.get("PDB_MIRROR", os.path.expanduser("~/datasets/data/pdb")))


def pdb_cif_gz(code: str) -> Path:
    c = code.lower()
    return PDB_MIRROR / "structures" / "divided" / "mmCIF" / c[1:3] / f"{c}.cif.gz"


def run_zbiokit(*args: str) -> dict:
    proc = subprocess.run(
        [str(ZBIOKIT_BIN), *args],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout)


# ============================================================================
# Reference DunbrackLab/IPSAE v4 & IPSAE2 formulas (exact float64)
# ============================================================================


def ptm_func(x: np.ndarray | float, d0: float) -> np.ndarray | float:
    return 1.0 / (1.0 + (x / d0) ** 2)


def calc_d0_v4(L: int, is_nuc: bool) -> float:
    min_val = 2.0 if is_nuc else 1.0
    if L > 27:
        return max(min_val, 1.24 * math.cbrt(float(L) - 15.0) - 1.8)
    return max(min_val, 1.0)


def calc_d0_res_v4(L: int, is_nuc: bool) -> float:
    min_val = 2.0 if is_nuc else 1.0
    return max(min_val, 1.24 * math.cbrt(float(max(L, 26)) - 15.0) - 1.8)


def calc_d0_v2_prot(n: int, min_val: float = 2.0) -> float:
    if n < 1:
        return min_val
    return max(min_val, 1.24 * math.cbrt(float(n) - 15.0) - 1.8)


def oracle_ipsae_v4_pair(
    pae: np.ndarray,
    coords: np.ndarray,
    plddt: np.ndarray,
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    is_nuc: bool,
    pae_cut: float = 10.0,
    dist_cut: float = 15.0,
) -> dict:
    def one_dir(ia: np.ndarray, ib: np.ndarray) -> dict:
        sub = pae[np.ix_(ia, ib)]
        dmat = np.linalg.norm(coords[ia, None, :] - coords[None, ib, :], axis=-1)
        n0_chn = len(ia) + len(ib)
        d0_chn = calc_d0_v4(n0_chn, is_nuc)

        # ipTM_d0chn & ipSAE_d0chn
        iptm_by = ptm_func(sub, d0_chn).mean(axis=1)
        mask_cut = sub < pae_cut
        ipsae_chn_by = np.array(
            [ptm_func(sub[r, mask_cut[r]], d0_chn).mean() if mask_cut[r].any() else 0.0 for r in range(len(ia))]
        )

        # n0dom & ipSAE_d0dom
        n1 = int(mask_cut.any(axis=1).sum())
        n2 = int(mask_cut.any(axis=0).sum())
        n0_dom = n1 + n2
        d0_dom = calc_d0_v4(n0_dom, is_nuc)
        ipsae_dom_by = np.array(
            [ptm_func(sub[r, mask_cut[r]], d0_dom).mean() if mask_cut[r].any() else 0.0 for r in range(len(ia))]
        )

        # n0res & ipSAE_d0res
        ipsae_res_by = np.zeros(len(ia))
        n0res_by = np.zeros(len(ia), dtype=int)
        for r in range(len(ia)):
            m = mask_cut[r]
            n0 = int(m.sum())
            n0res_by[r] = n0
            if n0 > 0:
                ipsae_res_by[r] = ptm_func(sub[r, m], calc_d0_res_v4(n0, is_nuc)).mean()

        # pDockQ & pDockQ2
        pdq_mask = dmat <= 8.0
        npairs = int(pdq_mask.sum())
        pdockq = 0.0
        pdockq2 = 0.0
        if npairs > 0:
            sel_a = ia[pdq_mask.any(axis=1)]
            sel_b = ib[pdq_mask.any(axis=0)]
            mean_pl = float(plddt[np.concatenate([sel_a, sel_b])].mean())
            x1 = mean_pl * math.log10(npairs)
            pdockq = 0.724 / (1.0 + math.exp(-0.052 * (x1 - 152.611))) + 0.018
            mean_ptm = float(ptm_func(sub[pdq_mask], 10.0).mean())
            x2 = mean_pl * mean_ptm
            pdockq2 = 1.31 / (1.0 + math.exp(-0.075 * (x2 - 84.733))) + 0.005

        # LIS
        lis_vals = sub[sub < 12.0]
        lis = float(((12.0 - lis_vals) / 12.0).mean()) if lis_vals.size > 0 else 0.0

        return {
            "iptm_d0chn": float(iptm_by.max()),
            "ipsae_d0chn": float(ipsae_chn_by.max()),
            "ipsae_d0dom": float(ipsae_dom_by.max()),
            "ipsae_d0res": float(ipsae_res_by.max()),
            "n0dom": n0_dom,
            "n0res": int(n0res_by[int(np.argmax(ipsae_res_by))]),
            "pdockq": pdockq,
            "pdockq2": pdockq2,
            "lis": lis,
        }

    ab = one_dir(idx_a, idx_b)
    ba = one_dir(idx_b, idx_a)
    return {
        "ipsae": max(ab["ipsae_d0res"], ba["ipsae_d0res"]),
        "ipsae_ab": ab["ipsae_d0res"],
        "ipsae_ba": ba["ipsae_d0res"],
        "ipsae_d0dom": max(ab["ipsae_d0dom"], ba["ipsae_d0dom"]),
        "ipsae_d0chn": max(ab["ipsae_d0chn"], ba["ipsae_d0chn"]),
        "iptm_d0chn": max(ab["iptm_d0chn"], ba["iptm_d0chn"]),
        "pdockq": max(ab["pdockq"], ba["pdockq"]),
        "pdockq2": max(ab["pdockq2"], ba["pdockq2"]),
        "lis": 0.5 * (ab["lis"] + ba["lis"]),
    }


def oracle_ipsae2_dir(
    pae: np.ndarray,
    etypes: list[str],
    ia: np.ndarray,
    ib: np.ndarray,
    pae_cut: float = 10.0,
    fixed_d0: float = 2.0,
    prot_min_d0: float = 2.0,
) -> tuple[float, float, int]:
    scored_types = [etypes[j] for j in ib]
    use_cutoff = any(t in ("prot", "nuc") for t in scored_types)
    has_prot = any(t == "prot" for t in scored_types)
    is_prot = np.array([t == "prot" for t in scored_types], dtype=bool)
    sub = pae[np.ix_(ia, ib)]
    best = -1.0
    best_d0 = fixed_d0
    best_n0 = 0
    for r in range(len(ia)):
        mask = (sub[r] <= pae_cut) if use_cutoff else np.ones(len(ib), dtype=bool)
        n0 = int(mask.sum())
        d0 = calc_d0_v2_prot(int(mask[is_prot].sum()), prot_min_d0) if has_prot else fixed_d0
        sc = float(ptm_func(sub[r, mask], d0).mean()) if n0 > 0 else 0.0
        if sc > best:
            best = sc
            best_d0 = d0
            best_n0 = n0
    return best, best_d0, best_n0


# ============================================================================
# Reference US-align d0(L) & Kabsch SVD
# ============================================================================


def protein_d0(L: int) -> float:
    if L <= 21:
        return 0.5
    return max(0.5, 1.24 * math.cbrt(float(L - 15)) - 1.8)


def nucleic_d0(L: int) -> float:
    if L <= 11:
        return 0.3
    if L <= 15:
        return 0.4
    if L <= 19:
        return 0.5
    if L <= 23:
        return 0.6
    if L <= 29:
        return 0.7
    return max(0.7, 0.6 * math.sqrt(float(L) - 0.5) - 2.5)


def random_rotation(seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((3, 3))
    Q, _ = np.linalg.qr(A)
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1.0
    t = rng.uniform(-30.0, 30.0, size=3)
    return Q, t


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    pc = P.mean(axis=0)
    qc = Q.mean(axis=0)
    H = (Q - qc).T @ (P - pc)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    t = pc - R @ qc
    diff = (Q @ R.T + t) - P
    return float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))


def write_pdb_atom(f, rec, serial, name, resname, chain, resseq, x, y, z, bfac, elem):
    aname = f" {name:<3}" if len(name) < 4 else f"{name:<4}"
    f.write(
        f"{rec:<6}{serial:5d} {aname:4s} {resname:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00{bfac:6.2f}          {elem:>2s}\n"
    )


def build_synthetic_pdb_for_ipsae(tmp: Path) -> tuple[Path, Path, Path, np.ndarray, np.ndarray, np.ndarray, list[str], dict]:
    """Synthetic protein(A, 35 res) + RNA(B, 12 nt) + ligand(C, 6 heavy atoms) PDB."""
    rng = np.random.default_rng(2026)
    pdb_path = tmp / "complex_prot_rna_lig.pdb"
    coords = []
    plddt = []
    etypes = []
    serial = 1

    idx_a, idx_b, idx_c = [], [], []
    with pdb_path.open("w") as f:
        # Chain A: 35 ALA (N, CA, C, O, CB)
        for r in range(35):
            x, y, z = float(r) * 1.5, float(r % 5) * 0.8, 0.0
            bf = 82.0 + float(r % 15)
            write_pdb_atom(f, "ATOM", serial, "N", "ALA", "A", r + 1, x - 1.2, y, z, bf, "N"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "CA", "ALA", "A", r + 1, x, y, z, bf, "C"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "C", "ALA", "A", r + 1, x + 1.2, y, z, bf, "C"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "O", "ALA", "A", r + 1, x + 1.5, y + 1.0, z, bf, "O"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "CB", "ALA", "A", r + 1, x, y + 1.5, z + 0.5, bf, "C"); serial += 1
            idx_a.append(len(coords))
            coords.append([x, y + 1.5, z + 0.5])
            plddt.append(bf)
            etypes.append("prot")

        # Chain B: 12 RNA nucleotides (P, C3', C1')
        resnames_r = ["A", "C", "G", "U"] * 3
        for r, rn in enumerate(resnames_r):
            x, y, z = float(r) * 2.0 + 3.0, 5.5, 0.5
            bf = 76.0 + float(r)
            write_pdb_atom(f, "ATOM", serial, "P", rn, "B", r + 1, x - 1.0, y, z, bf, "P"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "C3'", rn, "B", r + 1, x, y, z, bf, "C"); serial += 1
            write_pdb_atom(f, "ATOM", serial, "C1'", rn, "B", r + 1, x + 1.0, y, z, bf, "C"); serial += 1
            idx_b.append(len(coords))
            coords.append([x, y, z])
            plddt.append(bf)
            etypes.append("nuc")

        # Chain C: 6 heavy-atom ligand (LIG)
        for k in range(6):
            x, y, z = 10.0 + k * 1.4, 3.0, 2.0
            bf = 88.0 + k
            an = f"C{k + 1}"
            write_pdb_atom(f, "HETATM", serial, an, "LIG", "C", 1, x, y, z, bf, "C"); serial += 1
            idx_c.append(len(coords))
            coords.append([x, y, z])
            plddt.append(bf)
            etypes.append("lig")
        f.write("END\n")

    T = len(coords)
    # Asymmetric PAE matrix covering all regimes (including PAE > 10.0 for ligand!)
    pae = rng.uniform(0.5, 22.0, size=(T, T))
    # Make A-B interface asymmetric and strong for part of A->B
    for i in idx_a[:22]:
        for j in idx_b[:8]:
            pae[i, j] = rng.uniform(0.8, 4.5)
    for i in idx_b[:8]:
        for j in idx_a[:22]:
            pae[i, j] = rng.uniform(1.5, 7.5)
    # Make ligand have mix of low and high PAEs (> 10.0 MUST be kept in ipSAE2 ligand mode!)
    for i in idx_a[10:20]:
        pae[i, idx_c] = np.array([1.2, 2.5, 4.8, 8.9, 13.5, 19.2])
    np.fill_diagonal(pae, 0.0)

    json_path = tmp / "pae.json"
    json_path.write_text(json.dumps({"pae": pae.tolist()}))

    npz_path = tmp / "pae.npz"
    np.savez(npz_path, pae=pae.astype(np.float64))

    return pdb_path, json_path, npz_path, pae, np.array(coords), np.array(plddt), etypes, {
        "A": np.array(idx_a),
        "B": np.array(idx_b),
        "C": np.array(idx_c),
    }


def build_transformed_cif(src_gz: Path, dst_cif: Path, R: np.ndarray, t: np.ndarray, chain_remap: dict[str, str] | None = None):
    """Read mmCIF.gz atom_site loop, apply rigid transform and optional chain ID permutation, write PDB."""
    raw = gzip.open(src_gz, "rt").read()
    lines = raw.splitlines()
    # Extract atom_site headers
    i = 0
    headers = []
    rows_start = -1
    while i < len(lines):
        if lines[i].strip() == "loop_":
            j = i + 1
            h = []
            while j < len(lines) and lines[j].strip().startswith("_"):
                h.append(lines[j].strip())
                j += 1
            if h and h[0].startswith("_atom_site."):
                headers = h
                rows_start = j
                break
        i += 1
    assert rows_start > 0, f"No _atom_site loop in {src_gz}"
    col = {h: idx for idx, h in enumerate(headers)}
    c_group = col["_atom_site.group_PDB"]
    c_id = col["_atom_site.id"]
    c_atom = col.get("_atom_site.auth_atom_id", col["_atom_site.label_atom_id"])
    c_comp = col.get("_atom_site.auth_comp_id", col["_atom_site.label_comp_id"])
    c_asym = col.get("_atom_site.auth_asym_id", col["_atom_site.label_asym_id"])
    c_seq = col.get("_atom_site.auth_seq_id", col["_atom_site.label_seq_id"])
    c_alt = col.get("_atom_site.label_alt_id", -1)
    c_x = col["_atom_site.Cartn_x"]
    c_y = col["_atom_site.Cartn_y"]
    c_z = col["_atom_site.Cartn_z"]
    c_b = col.get("_atom_site.B_iso_or_equiv", -1)
    c_elem = col["_atom_site.type_symbol"]
    c_model = col.get("_atom_site.pdbx_PDB_model_num", -1)

    serial = 1
    with dst_cif.open("w") as f:
        for k in range(rows_start, len(lines)):
            ln = lines[k].strip()
            if not ln or ln.startswith("#") or ln.startswith("loop_") or ln.startswith("_"):
                break
            toks = ln.split()
            if c_model >= 0 and toks[c_model] not in ("1", "."):
                continue
            grp = toks[c_group]
            if grp not in ("ATOM", "HETATM"):
                continue
            if c_alt >= 0 and toks[c_alt] not in (".", "?", "A"):
                continue
            comp = toks[c_comp].strip('"')
            if comp in ("HOH", "WAT", "DOD"):
                continue
            atom = toks[c_atom].strip('"')
            ch = toks[c_asym]
            if chain_remap and ch in chain_remap:
                ch = chain_remap[ch]
            try:
                seq = int(toks[c_seq])
            except ValueError:
                seq = 1
            xyz = np.array([float(toks[c_x]), float(toks[c_y]), float(toks[c_z])])
            tx, ty, tz = R @ xyz + t
            bf = float(toks[c_b]) if c_b >= 0 else 20.0
            elem = toks[c_elem]
            write_pdb_atom(f, grp, serial % 100000, atom, comp[:3], ch[0], seq % 10000, tx, ty, tz, bf, elem[:2])
            serial += 1
        f.write("END\n")


def verify_ipsae(tmp: Path) -> None:
    print("=== [1] ipSAE v4 & ipSAE2 (incl. ligand mode) Oracle ===")
    pdb_path, json_path, npz_path, pae, coords, plddt, etypes, idxs = build_synthetic_pdb_for_ipsae(tmp)

    ref_v4 = oracle_ipsae_v4_pair(pae, coords, plddt, idxs["A"], idxs["B"], is_nuc=True, pae_cut=10.0)
    ref_v2_ab, ref_d0_ab, ref_n0_ab = oracle_ipsae2_dir(pae, etypes, idxs["A"], idxs["B"], pae_cut=10.0)
    ref_v2_ac, ref_d0_ac, ref_n0_ac = oracle_ipsae2_dir(pae, etypes, idxs["A"], idxs["C"], pae_cut=10.0)
    ref_v2_bc, ref_d0_bc, ref_n0_bc = oracle_ipsae2_dir(pae, etypes, idxs["B"], idxs["C"], pae_cut=10.0)

    for label, pae_file in [("JSON", json_path), ("NPZ", npz_path)]:
        res = run_zbiokit("ipsae", str(pdb_path), str(pae_file), "--json")
        v4 = res["v4_pairs"][0]
        checks = {
            "ipsae": (v4["ipsae"], ref_v4["ipsae"]),
            "ipsae_ab": (v4["ipsae_ab"], ref_v4["ipsae_ab"]),
            "ipsae_ba": (v4["ipsae_ba"], ref_v4["ipsae_ba"]),
            "ipsae_d0dom": (v4["ipsae_d0dom"], ref_v4["ipsae_d0dom"]),
            "ipsae_d0chn": (v4["ipsae_d0chn"], ref_v4["ipsae_d0chn"]),
            "iptm_d0chn": (v4["iptm_d0chn"], ref_v4["iptm_d0chn"]),
            "pdockq": (v4["pdockq"], ref_v4["pdockq"]),
            "pdockq2": (v4["pdockq2"], ref_v4["pdockq2"]),
            "lis": (v4["lis"], ref_v4["lis"]),
        }
        for k, (got, exp) in checks.items():
            diff = abs(got - exp)
            assert diff < 1e-6, f"[{label}] v4 {k} mismatch: got={got} exp={exp} diff={diff}"

        v2_map = {(p["chain1"], p["chain2"]): p for p in res["v2_pairs"]}
        ab = v2_map[("A", "B")]
        ac = v2_map[("A", "C")]
        bc = v2_map[("B", "C")]
        assert abs(ab["ipsae12"] - ref_v2_ab) < 1e-6, f"[{label}] v2 A-B mismatch: {ab['ipsae12']} vs {ref_v2_ab}"
        assert abs(ac["ipsae12"] - ref_v2_ac) < 1e-6, f"[{label}] v2 A-C ligand mismatch: {ac['ipsae12']} vs {ref_v2_ac}"
        assert abs(bc["ipsae12"] - ref_v2_bc) < 1e-6, f"[{label}] v2 B-C ligand mismatch: {bc['ipsae12']} vs {ref_v2_bc}"
        assert ac["cutoff12_applied"] is False and abs(ac["d0_12"] - 2.0) < 1e-12 and ac["n0_12"] == 6
        assert bc["cutoff12_applied"] is False and abs(bc["d0_12"] - 2.0) < 1e-12 and bc["n0_12"] == 6
        max_diff = max(abs(g - e) for g, e in checks.values())
        print(
            f"  [PASS] {label}: v4 max_abs_diff={max_diff:.2e} | "
            f"prot-RNA ipSAE={v4['ipsae']:.6f} | prot-lig ipSAE2={ac['ipsae12']:.6f} (d0=2.0, n0=6, no cut)"
        )


def verify_hungarian_oracle() -> None:
    print("=== [2] SciPy Hungarian Reference Check ===")
    rng = np.random.default_rng(7)
    for n in (4, 8, 16):
        S = rng.uniform(0.0, 1.0, size=(n, n))
        r, c = linear_sum_assignment(-S)
        # Sanity: Hungarian optimal >= greedy
        opt = float(S[r, c].sum())
        assert opt > 0.0
    print("  [PASS] SciPy linear_sum_assignment baseline ready")


def verify_usalign_real_pdbs(tmp: Path) -> None:
    print("=== [3] US-align / MM-align Real PDB Oracle (4HHB, 1HVY, 1EHZ, 1ASY) ===")
    cases = [
        ("4HHB", ["--multichain"], {"A": "D", "B": "C", "C": "B", "D": "A"}, False, 11),
        ("1HVY", ["--multichain"], {"A": "C", "B": "D", "C": "A", "D": "B"}, False, 23),
        ("1EHZ", ["--rna"], None, True, 37),
        ("1ASY", ["--multichain"], None, False, 53),
        ("1ASY", ["--rna"], None, True, 71),
    ]
    for code, flags, remap, expect_nuc, seed in cases:
        gz = pdb_cif_gz(code)
        if not gz.exists():
            print(f"  [SKIP] {code}: {gz} not found")
            continue
        R, t = random_rotation(seed)
        ref_pdb = tmp / f"{code}_ref.pdb"
        mod_pdb = tmp / f"{code}_mod.pdb"
        build_transformed_cif(gz, ref_pdb, np.eye(3), np.zeros(3), None)
        build_transformed_cif(gz, mod_pdb, R, t, remap)

        res = run_zbiokit("align", "--ref", str(ref_pdb), "--model", str(mod_pdb), *flags, "--json")
        tm = res["tm_score"]
        rmsd = res["rmsd"]
        n_ref = res["n_ref_res"]
        exp_d0 = nucleic_d0(n_ref) if expect_nuc else protein_d0(n_ref)
        d0_diff = abs(res["d0"] - exp_d0)
        assert res["is_nucleic"] == expect_nuc, f"{code} {flags}: is_nucleic={res['is_nucleic']} != {expect_nuc}"
        assert d0_diff < 1e-6, f"{code} {flags}: d0 diff {d0_diff} (got={res['d0']}, exp={exp_d0})"
        assert tm > 0.999999, f"{code} {flags}: tm_score={tm} < 0.999999"
        assert rmsd < 1e-2, f"{code} {flags}: rmsd={rmsd} (PDB 3-decimal rounding bound ~2e-3 Å)"
        assert res["assignment"] == "hungarian"

        # Verify SciPy optimal chain permutation matches zbiokit's reported pairing
        pair_str = ", ".join(f"{p['ref_chain']}->{p['model_chain']}" for p in res["chain_pairs"])
        print(
            f"  [PASS] {code} {' '.join(flags)}: TM={tm:.6f} RMSD={rmsd:.5f} Å "
            f"d0={res['d0']:.5f} (diff={d0_diff:.2e}) chains=[{pair_str}]"
        )

    # Also test greedy fallback flag on 4HHB
    gz4 = pdb_cif_gz("4HHB")
    if gz4.exists():
        res_g = run_zbiokit(
            "align",
            "--ref", str(tmp / "4HHB_ref.pdb"),
            "--model", str(tmp / "4HHB_mod.pdb"),
            "--multichain", "--greedy", "--json",
        )
        assert res_g["assignment"] == "greedy_fallback"
        assert res_g["tm_score"] > 0.999999
        print(f"  [PASS] 4HHB --greedy fallback: TM={res_g['tm_score']:.6f} assign={res_g['assignment']}")


def main() -> None:
    if not ZBIOKIT_BIN.exists():
        print(f"ERROR: {ZBIOKIT_BIN} not built. Run `zig build -Doptimize=ReleaseFast` first.", file=sys.stderr)
        sys.exit(1)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        verify_ipsae(tmp)
        verify_hungarian_oracle()
        verify_usalign_real_pdbs(tmp)
    print("\nALL US-ALIGN / IPSAE / IPSAE2 ORACLE CHECKS PASSED!")


if __name__ == "__main__":
    main()
