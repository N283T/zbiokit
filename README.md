# zbiokit

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25614705.svg)](https://doi.org/10.5281/zenodo.25614705)

Unified downstream biomolecular structural analysis, quality-control, and structure-preparation CLI + fine-grained Zig 0.17.1 library.

`zbiokit` ties together the 3-tier ZBioKit stack without temporary files:
- **Foundation (`zbiokit-commons`)**: single-pass SIMD mmCIF / BinaryCIF / PDB parsing with transparent `.gz` / `.zst` / `.lz4` decompression, Lean 4-verified uniform spatial grid (`spatial.Grid`), LPT multi-threaded scheduling, Apache Parquet writer, and biological assembly preparation (`prep`).
- **Core single-parse modules** (operating directly on `zbiokit.structure.Structure`): `dssp`, `align` (`align_mod`), `usalign`, `ipsae`, `via_align`, `lol_align`, `rama8000`, `geom`, `contact`, `interface`, and `qc`.
- **Single-source-of-truth library links**: `zsasa` (SASA/BSA via plain slices to avoid diamond-type collisions with `zbiokit_commons@v0.2.1`), `zsurf` (solvent-excluded surface area, volume, and mesh), `zhyd` (also powers in-memory `--with-h`/`--protonate`), `zpocket`, `zgbsa` (clean-room MIT OBC2 Generalized Born implicit solvent with Metal/CUDA GPU acceleration), `z3di` (Foldseek 3Di structural alphabet), `zfixer`, `zchem`, and optional `zpropka` (`-Dpropka=true`, LGPL-2.1 boundary).
- **Clean-room & formal verification**: see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for MIT/Apache-2.0/CC BY 4.0 provenance (zero GPL code copied), `proofs/LolAlignBounds.lean` for LoL-align pruning soundness, and `proofs/UsAlignIpsaeBounds.lean` for US-align/`ipSAE` bounds and chain-permutation invariance (pure Lean 4, zero Mathlib, zero `sorry`).

## Build

Requires Zig 0.17.1 (`build.zig.zon` fetches the pinned public dependencies automatically: `zbiokit-commons`, `zsasa`, `zsurf`, `zhyd`, `zpocket`, `zfixer`, `zchem`, plus lazy `zpropka` when `-Dpropka=true`).

```bash
lean proofs/LolAlignBounds.lean
lean proofs/UsAlignIpsaeBounds.lean
zig fmt --check src/ build.zig
zig build test --summary all
zig build -Dtarget=x86_64-linux-gnu
zig build -Doptimize=ReleaseFast
```

Optional LGPL-2.1 PROPKA 3.5.1 support:

```bash
zig build -Dpropka=true -Doptimize=ReleaseFast
```

## CLI Subcommands

| Subcommand | Description |
| --- | --- |
| `zbiokit dssp` | 8-state DSSP (`H,G,I,E,B,T,S,C`) + PPII (`P`) & Kabsch-Sander H-bond energies (`--batch`, `--json`) |
| `zbiokit align` | Kabsch Cα/backbone/all-atom RMSD, TM-score, GDT_TS/HA, lDDT-Cα/all-atom, DockQ v2, `--multichain`/`--rna`/`--dna` (US-align/MM-align w/ Hungarian chain assignment & Zhang et al. 2022 `d0(L)`), `--method via` (clean-room VIA-align), & `--method lol` (clean-room LoL-align) |
| `zbiokit ipsae` | Standalone Dunbrack `ipSAE` (v4: `d0res`, `d0dom`, `d0chn`, `ipTM_d0chn`, `pDockQ`, `pDockQ2`, `LIS`) & `ipSAE2` (incl. ligand mode: fixed `d0 = 2.0 Å`, no PAE cutoff) from AF2/AF3 `.json` or Boltz-1/2 `.npz` |
| `zbiokit geom` | φ/ψ/ω, χ1–χ4, smooth Top8000 `rama8000` 2°×2° Ramachandran (6 classes: general, Ile/Val, Gly, trans-Pro, pre-Pro, cis-Pro; CC BY 4.0), cis-peptides, Engh-Huber bond/angle z-scores, Cα chirality (`--chain`, `--res-start`, `--res-end`, `--batch`, `--json`) |
| `zbiokit contact` | Spatial-grid atom/residue contacts, H-bonds, salt bridges, π-stacking, hydrophobic contacts, metal coordination, MolProbity-style clashscore (`overlap >= 0.4 Å`), and optional `--with-h`/`--protonate` (in-memory `zhyd`, D-H…A geometry & H-bond clash allowance) |
| `zbiokit interface` | Total SASA & inter-chain BSA (via `zsasa`), interface residues/contacts, and inter-chain interactions (`--with-h`/`--protonate`, `--ph`) |
| `zbiokit qc` | Single-parse LPT multi-threaded batch QC hub emitting `jsonl`, `csv`, or Snappy-compressed Apache `parquet` (with optional `--ref` alignment & DockQ v2, `--with-h`/`--protonate`) |
| `zbiokit catalog` | Label-free whole-PDB binding-event & multi-conformer altloc differential scanner over canonical `zprep` `.bcif[.gz]` files (`--batch`/`--manifest`, `--out`, `--diffs-out`, `--errors-out`, `--threads`, `--cutoff`, `--outer-cutoff`, `--peptide-max-res`) |
| `zbiokit prep` | Biological assembly expansion & cleaning (delegates to `zbiokit_commons.prep`) |
| `zbiokit bcif` | BinaryCIF 0.3.x `encode`/`decode` (delegates to `zbiokit_commons.io.bcif`) |
| `zbiokit pocket` | Library-linked `zpocket` v0.2 multi-detector pocket detection via zero-copy `StructureView` (`--method` across 12 detectors incl. `alpha_sphere`, `castp`, `topofield`, `sasrank`, `consensus`, `--scorer auto`/calibrated/physics/`sasrank`, `--tunnels`, `--dynamic` alias for `dynpocket`, `--inflate` alias for `inflate`, `--json`/`--jsonl`/`--csv`/`--parquet`/`--cif`/`--bcif`, `--export-vina`/`--export-boltz`/`--export-mvsj`) |
| `zbiokit dynpocket` | NMA-driven dynamic, cryptic & allosteric pocket engine via zero-copy `StructureView` + `zpocket.dyn`/`znma` (`--enm auto\|pfanm\|anm\|rtb`, `--modes`, `--rmsd`, `--samples`, `--rank hybrid\|max\|cryptic\|allosteric`, `--method`, `--scorer`, `--device`, `--threads`, `--json`/`--jsonl`/`--parquet`, `--mrc-freq`/`--mrc-cryptic`, `--export-opened-cif`/`--export-vina`/`--export-boltz`; also accessible via `zbiokit pocket --dynamic`) |
| `zbiokit inflate` | `ProbeInflate` single-shot Directed-LRT + mechanics + Top8000 rotamer gate cryptic pocket engine via zero-copy `StructureView` + `zpocket.inflate`/`znma.mechanics` (`--enm auto\|pfanm\|anm\|rtb`, `--modes`, `--target-dr`, `--ablation full\|seeds\|lrt\|mechanics\|rotamer`, `--leverage-weight thermal\|unit`, `--max-inflate-loci`, `--device`, `--threads`, `--json`/`--jsonl`/`--parquet`, `--mrc-inflate`, `--export-opened-cif`/`--export-vina`/`--export-boltz`; also accessible via `zbiokit pocket --inflate`) |
| `zbiokit sasrank` | Pure-Zig segmentation-free SAS-point + flat-array GBDT (+ optional verified physics) pocket & cryptic-site engine via zero-copy `StructureView` + `zpocket.sasrank` (`--profile ligand\|cryptic\|cryptic-static\|cryptic-physics`, `--physics`, `--model <path.json>`, `--point-threshold`, `--top`, `--threads`, `--format table\|json\|jsonl\|csv`, `--json`/`--jsonl`/`--csv`/`--parquet`/`--out-cif`/`--bcif`, `--export-vina`/`--export-boltz`/`--export-mvsj`; also accessible via `zbiokit pocket --method sasrank`) |
| `zbiokit pocket-profile` | Single-parse 3-layer (7-axis Pocket + Interaction + Ligand) & unified local-shell profiling engine (`--mode denovo\|ligand\|residues\|both`, `--local-shell <A>` complete-residue local physics + uncut-complex NMA, `--ligand-file`, `--ligand-chain`/`--ligand-resseq`, `--ligand-asym`/`--ligand-comp`, `--model`, `--residues`, LPT parallel `--batch <manifest.jsonl>` accepting both Atlas manifests and `zbiokit catalog` `events.jsonl`, `--with-nma`/`--with-gbsa`/`--with-pka`/`--with-surf`/`--with-3di`/`--with-sasrank`/`--with-inflate`, Layer 2 `--with-interaction` BSA/non-covalent/ternary PPI decomposition, Layer 3 `--with-ligand` `zchem` descriptors + NPR1/NPR2, JSON/JSONL/CSV/Snappy Parquet, and `--export-fgw-cloud`/`--export-fgw-dir`) |
| `zbiokit sasa` / `surf` / `hyd` / `fixer` / `pka` | Library-linked single-source-of-truth wrappers for `zsasa`, `zsurf`, `zhyd`, `zfixer`, and `zpropka` |

### 3-Layer Pocket, Interaction & Ligand Profiling (`zbiokit pocket-profile`)

Single-parse zero-copy profiling cleanly separating three orthogonal biophysical layers, with optional **Unified Local-Shell Execution** (`--local-shell 25.0`, running all local axes on a complete-residue shell around the ligand while solving global ENM NMA once on the uncut full receptor):

- **Layer 1 — Pocket (receptor-only, 7 axes)**: geometry & Koenderink curvature (Axis 1), discrete-flow topology & Voronoi tunnels (Axis 2), chemistry/ff14SB 4-probe/`zsurf` SES (Axis 3), in-memory `zgbsa` OBC2 Born radii & optional `-Dpropka=true` `zpropka` pKa shifts (Axis 4), uncut-complex `znma` ENM mechanics/PRS/MSF raw + within-protein Z-scores & ranks (Axis 5), DSSP + Top8000 strain + `sasrank`/`inflate` cryptic potential (Axis 6), and Foldseek 3Di entropy/histogram via `z3di` (Axis 7).
- **Layer 2 — Interaction (`--with-interaction`)**: exact local-neighborhood ligand–receptor BSA (`int_bsa_total/polar/apolar` via `zsasa`), non-covalent contact counts (`int_n_hbonds`, `int_n_salt_bridges`, `int_n_pi_stack`, `int_n_hydrophobic`, `int_n_halogen`, `int_n_metal_coord`, `int_n_bridging_waters`, `int_n_clashes`), and continuous multi-chain/ternary decomposition (`int_n_contact_chains`, `int_n_contact_entities`, `int_bsa_chain_dominant_frac`, `int_direct_ppi_bsa`, `int_direct_ppi_contacts`, `int_ligand_bridge_ratio`).
- **Layer 3 — Ligand (`--with-ligand`)**: 3D heavy-atom bond/aromaticity perception and RDKit-compatible descriptors via linked `zchem` (`lig_comp_id`, `lig_heavy_atoms`, `lig_mw`, `lig_n_rings`, `lig_n_arom_rings`, `lig_n_rot_bonds`, `lig_hbd`, `lig_hba`, `lig_tpsa`, `lig_fsp3`, `lig_radius_gyration`, `lig_npr1`, `lig_npr2`).

```bash
# Single complex (3-layer + 25 A local shell + uncut-complex NMA + FGW cloud)
zbiokit pocket-profile complex.bcif.gz --ligand-asym H --ligand-comp LVY --cutoff 4.5 \
  --local-shell 25.0 --all-axes --threads 8 --parquet profile.parquet --export-fgw-cloud pocket.csv

# LPT receptor-grouped parallel batch directly from `zbiokit catalog` events.jsonl
zbiokit pocket-profile --batch events.jsonl --local-shell 25.0 --all-axes --threads 8 \
  --jsonl --out profiles.jsonl --parquet profiles.parquet --export-fgw-dir fgw_clouds/
```

## Oracle Verification (Apple M5 Ultra, Zig 0.17.1 ReleaseFast)

Reproduce:

```bash
uv run --with numpy --with biopython --with pyarrow scripts/verify_zbiokit_oracle.py
uv run --with numpy --with biopython scripts/compare_zdssp_zcontact.py
```

### 1. Geometry (`geom` vs BioPython / NumPy IUPAC Dihedral Oracle)

| Structure | Backbone Dihedrals (`n_bb`) | Max Backbone Error | Sidechain χ1–χ4 (`n_chi`) | Max χ Error | Altloc Diffs* | Rama Favored | Cis Peptides |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1BC8.pdb` | 276 | `0.000129°` | 204 | `0.000132°` | 0 | 86.8% | 1 |
| `1HVY_D16_protein.pdb` | 3,420 | `0.000545°` | 2,248 | `0.000463°` | 0 | 91.1% | 0 |
| `1QJG.pdb` | 0 | `0.000000°` | 6 | `0.000218°` | 0 | — | 0 |
| `2GFB.pdb` | 10,344 | `0.000827°` | 5,688 | `0.000980°` | 0 | 88.9% | 40 |
| `2N2U.pdb` | 198 | `0.000088°` | 149 | `0.000082°` | 0 | 95.4% | 0 |
| `4GYT.pdb` | 1,008 | `0.000278°` | 645 | `0.000309°` | 9 | 96.6% | 0 |
| `1ilh.cif` | 804 | `0.000184°` | 508 | `0.000172°` | 0 | 84.6% | 0 |

*\*`altloc` policy: `zbiokit` keeps the first-seen conformer per atom name (matching `mkdssp`/`zdssp`), whereas BioPython selects the highest-occupancy conformer.*

### 2. Alignment & DockQ v2 (`align` vs NumPy Kabsch / lDDT / DockQ Oracle)

| Target | Metric | `zbiokit` | Oracle | Abs Diff |
| --- | --- | ---: | ---: | ---: |
| `1BC8.pdb` (perturbed monomer) | `ca_rmsd` | `0.735875 Å` | `0.735875 Å` | `1.14e-07` |
| `1BC8.pdb` (perturbed monomer) | `lddt_ca` | `0.874575` | `0.874575` | `1.70e-07` |
| `1HVY_D16` (perturbed chain B) | `fnat` | `0.807947` | `0.807947` | `1.99e-08` |
| `1HVY_D16` (perturbed chain B) | `irmsd` | `1.107952 Å` | `1.107952 Å` | `1.63e-07` |
| `1HVY_D16` (perturbed chain B) | `lrmsd` | `3.736813 Å` | `3.736813 Å` | `7.76e-08` |
| `1HVY_D16` (perturbed chain B) | `dockq` | `0.764329` | `0.764329` | `3.09e-07` |

### 3. DSSP & Format Round-Trip (`.cif.gz` -> `.bcif` -> `dssp` vs `pydssp` Q3)

Structures read from `$PDB_MMCIF_ROOT`:

| Structure | Residues | `H%` / `E%` / `C%` | H-bonds | `.cif.gz` vs `.bcif` Exact | Q3 vs `pydssp` |
| --- | ---: | ---: | ---: | :---: | ---: |
| `1crn.cif.gz` | 46 | `47.8 / 8.7 / 43.5` | 28 | Yes | `91.30%` |
| `1ubq.cif.gz` | 76 | `23.7 / 34.2 / 42.1` | 56 | Yes | `100.00%` |
| `5l33.cif.gz` | 106 | `33.0 / 45.3 / 21.7` | 88 | Yes | `97.17%` |
| `1hvy.cif.gz` | 1,148 | `33.1 / 23.0 / 43.9` | 822 | Yes | `96.95%` |
| `1ilh.cif.gz` | 270 | `55.6 / 7.8 / 36.7` | 195 | Yes | `100.00%` |
| `1bc8.cif.gz` | 93 | `43.0 / 12.9 / 44.1` | 65 | Yes | `100.00%` |

### 4. Contacts & Interfaces (vs NumPy Exact Brute Force)

- Exact heavy-atom inter-residue `4.5 Å` contact count: `1BC8.pdb` `5932 == 5932` (`diff=0`), `2N2U.pdb` `2644 == 2644` (`diff=0`).
- Interface summary (`zsasa` BSA + interactions + clashscore):
  - `1HVY_D16_protein.pdb`: 4 chains, SASA `46,444.6 Å²`, BSA `8,249.5 Å²`, H-bonds `72`, salt bridges `7`, π-stacking `4`, clashscore `8.95`
  - `1ilh.cif`: 1 chain, SASA `14,080.2 Å²`, BSA `0.0 Å²`, clashscore `18.86`
  - `1BC8.pdb`: 3 chains, SASA `8,364.7 Å²`, BSA `2,569.1 Å²`, H-bonds `53`, clashscore `6.69`

## Single-Parse `zbiokit qc` Benchmark (Parquet Output)

30 real `.cif.gz` entries from `$PDB_MMCIF_ROOT/cr/`, single-parse evaluation (DSSP + Ramachandran + cis-peptides + clashscore + `zsasa` SASA/BSA + interface H-bonds/salt-bridges) written to Snappy-compressed Apache Parquet (`30 rows × 23 cols`, verified readable by `pyarrow`):

| Threads | Wall Time | Throughput | Speedup |
| ---: | ---: | ---: | ---: |
| 1 | `462.6 ms` | `64.8 struct/s` | `1.00×` |
| 4 | `119.2 ms` | `251.6 struct/s` | `3.88×` |
| 8 | `78.1 ms` | `384.2 struct/s` | `5.92×` |

## Wave 5: VIA-align, LoL-align, Top8000 `rama8000` & H-Aware QC

Reproduce:

```bash
lean proofs/LolAlignBounds.lean
python3 scripts/verify_wave5_bench.py
```

### 1. Remote Homolog vs Non-Homolog Benchmark (`n = 22`: 10 pos / 12 neg)

| Method / Metric | AUROC | Mean Wall Time (incl. `.cif.gz` parse + DSSP) | `1mbo:1ash` (~15% seq id) | `5l33:1oh0` | `5l33:1ar0` |
| --- | ---: | ---: | --- | --- | --- |
| `align --method via` (`Z-score`) | `1.0000` | `77.2 ms/pair` | `Z=17.80`, `1.988 Å`, `139 res`, `TM=0.819` | `Z=13.26`, `2.083 Å`, `104 res`, `TM=0.795` | `Z=11.99`, `2.433 Å`, `103 res`, `TM=0.752` |
| `align --method lol` (`LoL score`) | `1.0000` | `45.5 ms/pair` | `LoL=3954.3`, `1.980 Å`, `139 res`, `TM=0.819` | `LoL=2645.0`, `2.214 Å`, `104 res`, `TM=0.786` | `LoL=2459.1`, `2.594 Å`, `104 res`, `TM=0.736` |

- `proofs/LolAlignBounds.lean`: pure Lean 4.36.0 (no Mathlib, zero `sorry`, zero custom axioms) proves symmetry, monotonicity, exact length/row upper bounds, and branch-and-bound pruning soundness for the fixed-point local log-odds distance-pair score.
- `--superpose <out.pdb|.cif>` verified on `1mbo:1ash` (4 Å core fit, chains A and B).

### 2. Smooth Top8000 `rama8000` Ramachandran (CC BY 4.0)

Embedded 180×180 2°×2° grids (`src/rama8000_data.bin`, 135 KB RLE-packed, periodic bilinear interpolation) across all 6 MolProbity classes (`general`, `ile_val`, `gly`, `trans_pro`, `pre_pro`, `cis_pro`):
- High-quality crystals: `1crn` `97.7%` fav (`0.0%` out), `1ubq` `100.0%` fav (`0.0%` out), `1mbo` `97.3%` fav (`0.7%` out), `1ash` `95.9%` fav (`1.4%` out), `5l33` `99.0%` fav (`0.0%` out).
- Older 1970s unrefined crystals: `1lyz` `74.0%` fav (`8.7%` out), `1tim` `62.5%` fav (`12.4%` out).
- Perturbed backbone decoy (`1mbo`, Gaussian σ=0.35 Å): `31.0%` fav (`42.8%` out).

### 3. Optional `--with-h` / `--protonate` Mode (in-memory `zhyd`)

Zero temp files; serializes `Structure` to memory, runs `zhyd.run.processSourceToBuffer`, evaluates explicit `D-H…A` H-bonds (`H…A <= 2.6 Å`, `D…A <= 3.5 Å`, `∠ >= 120°`) and all-atom clashscore with `-0.40 Å` MolProbity H-bond overlap allowance:
- `1crn`: heavy H-bonds `129` → explicit `38`; clashscore `18.35` → `23.15` (648 atoms)
- `1ubq`: heavy H-bonds `177` → explicit `67`; clashscore `3.32` → `10.56` (1,231 atoms)
- `1mbo`: heavy H-bonds `599` → explicit `166`; clashscore `7.89` → `18.06` (2,547 atoms)
- `1bc8`: heavy H-bonds `397` → explicit `105`; clashscore `6.69` → `21.88` (2,240 atoms); single-parse `qc --with-h`: `13.4 ms`

## Caveats & Limitations

- **Ramachandran quantization**: `src/rama8000_data.bin` log-quantizes the CC BY 4.0 Top8000 2°×2° grids to 8-bit (`1e-4`–`1.0`), producing 0.003–0.173% boundary-bin differences relative to raw float64 tables; the `general`/`ile_val`/`gly`/`trans_pro`/`pre_pro`/`cis_pro` classes match Williams et al. (2018) cutoffs.
- **Seed coverage on edge remote homologs**: on the 22-pair benchmark both `via` and `lol` reach AUROC `1.0000`, though `via` recovered a partial alignment (`83/141` res, `TM=0.527`) on `1mbo:2hhb` and `lol` recovered a partial alignment (`76/140` res) on `1ash:1lh1` (both still ranked above all non-homologs).
- **Clean-room LoL/VIA differences**: `via_align` and `lol_align` do not include Foldseek/via-align fitted neural encodings, database-wide adjusting/clustering passes, or full Foldseek 3Di tables; scores are intended for fast standalone pairwise alignment and QC.
- **DSSP parity**: verified directly against `pydssp` Q3 (`91.3–100.0%`; `1crn` differs on 4 `G` 3/10-helix residues), while direct `mkdssp`/`zdssp` 8-state verification is recommended before treating rare `T`/`S`/`P` edge cases as bit-exact.
- **Default vs `--with-h` contact mode**: default `contact`/`qc` uses heavy-atom donor/acceptor distance (`<= 3.5 Å`) and vdW overlaps (`>= 0.4 Å`) for speed; pass `--with-h` / `--protonate` to invoke in-memory `zhyd` explicit-hydrogen geometry.
- **Altloc policy**: `Structure` keeps the first-seen conformer per atom name rather than selecting highest occupancy.
- **DockQ v2**: evaluates the first two polymer chains (receptor = longer chain, ligand = shorter chain) without multi-chain Hungarian permutation matching.
- **US-align / MM-align & `ipSAE` / `ipSAE2` (v0.3.0)**:
  - **Asymmetric PAE**: PAE matrices are asymmetric across chains and entity types; `ipSAE` v4 reports both directional (`ab`, `ba`) and `max` values, while `ipSAE2` uses the higher-ranked entity (`prot > nuc > lig > ion`) as the aligned reference frame for mixed pairs.
  - **Ligand `d0 = 2.0 Å` comparability**: `ipSAE2` ligand/ion mode uses a fixed `d0 = 2.0 Å` with **no PAE cutoff** across all ligand heavy atoms, so ligand `ipSAE2` thresholds are not directly comparable to protein–protein `ipSAE` thresholds.
  - **Large-oligomer chain assignment**: exact `O(n^3)` Hungarian (Kuhn-Munkres) assignment switches to a greedy heuristic above `max_hungarian_chains = 64` (or when `--greedy` is passed), and highly symmetric oligomers can yield degenerate equivalent chain assignments.
- **PROPKA license boundary**: `zbiokit pka` is gated behind `-Dpropka=true` (off by default) to isolate `zpropka`'s LGPL-2.1 license.
