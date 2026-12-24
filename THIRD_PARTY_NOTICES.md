# Third-Party Notices and Clean-Room Attribution

`zbiokit` source code authored in this repository is licensed under the **MIT License**.
No GPL-licensed source code (e.g., Foldseek, mkdssp, Reduce, or DSSP) has been copied
into `zbiokit`. Optional LGPL-2.1 integration (`zpropka`) is disabled by default behind
the `-Dpropka=true` build flag.

## Embedded Reference Data

### Top8000 `rama8000` Ramachandran Contour Grids (`src/rama8000_data.bin`)
- **Upstream source**: Richardson Lab `reference_data` repository
  (<https://github.com/rlabduke/reference_data/tree/master/Top8000/Top8000_ramachandran_pct_contour_grids>)
- **Files used**:
  - `rama8000-general-noGPIVpreP.data`
  - `rama8000-ileval-nopreP.data`
  - `rama8000-gly-sym.data`
  - `rama8000-transpro.data`
  - `rama8000-prepro-noGP.data`
  - `rama8000-cispro.data`
- **License**: **Creative Commons Attribution 4.0 International (CC BY 4.0)**
- **Adaptation**: Log-quantized to 8-bit (`1e-4` to `1.0`) and byte-RLE packed by
  `scripts/gen_rama8000.py` for compact embedding and periodic bilinear interpolation in
  `src/rama8000.zig`.
- **Citation**: Williams CJ, Headd JJ, Moriarty NW, Prisant MG, Videau LL, Deis LN,
  Verma V, Keedy DA, Hintze BJ, Chen VB, Jain S, Lewis SM, Arendall WB 3rd, Snoeyink J,
  Adams PD, Lovell SC, Richardson JS, Richardson DC. *MolProbity: More and better reference
  data for improved all-atom structure validation.* Protein Science 27(1):293–315 (2018).

## Clean-Room Algorithm References (Zero Code Copied)

### VIA-align–Compatible Structural Alignment (`src/via_align.zig`)
- **Reference implementation**: `anthropics/via-align`
  (<https://github.com/anthropics/via-align>, **Apache-2.0 License**).
- **Clean-room status**: Implemented independently in pure Zig from the published
  algorithm description (`METHODS.md`) and classical literature, using `zbiokit`'s own
  built-in `src/dssp.zig` (zero external `mkdssp` dependency).
- **Key published methods**:
  - Holm L & Sander C. *Protein structure comparison by alignment of distance matrices.*
    J Mol Biol 233(1):123–138 (1993).
  - Holm L. *Benchmarking fold detection by DaliLite v.5.* Bioinformatics 35(24):5326–5327 (2019).
  - Viterbi AJ. *Error bounds for convolutional codes and an asymptotically optimum decoding
    algorithm.* IEEE Trans Inf Theory 13(2):260–269 (1967).
  - Horn BKP. *Closed-form solution of absolute orientation using unit quaternions.*
    J Opt Soc Am A 4(4):629–642 (1987).

### LoL-align (`src/lol_align.zig` & `proofs/LolAlignBounds.lean`)
- **Published method**: Reifenrath L, Steinegger M, Söding J, et al.
  *LoL-align* (*Nature Methods*, 2026).
- **Clean-room status**: Strictly clean-room MIT Zig implementation using an analytical
  closed-form Laplace-vs-Gamma local log-odds distance-pair kernel and soft forward-backward
  posterior MEA refinement. **Zero GPL code or fitted tables copied from Foldseek.**
- **Formal verification**: Fixed-point monotonicity, symmetry, upper bound, and
  branch-and-bound seed-pruning soundness are formally proved in pure Lean 4 in
  `proofs/LolAlignBounds.lean` (no Mathlib, zero `sorry`, zero custom axioms).

### Classic Structural Biology Methods & Constants
- **Kabsch superposition / TM-score / GDT**: Kabsch (1976, 1978); Horn (1987);
  Zhang Y & Skolnick J, *Nucleic Acids Res* 33(7):2302–2309 (2005).
- **lDDT**: Mariani V, Biasini M, Barbato A, Schwede T, *Bioinformatics* 29(21):2722–2728 (2013).
- **DockQ v2**: Basu S & Wallner B, *PLoS One* 11(8):e0161879 (2016);
  Mirabello C & Wallner B, *Bioinformatics* 40(10):btae586 (2024).
- **DSSP**: Kabsch W & Sander C, *Biopolymers* 22(12):2577–2637 (1983).
- **Bond/angle ideal geometry**: Engh RA & Huber R, *Acta Crystallogr A* 47:392–400 (1991);
  *International Tables for Crystallography* F (2001).
- **Explicit-hydrogen clashscore & H-bond allowance (`src/clash.zig`, `src/contact.zig`)**: Word JM et al., *J Mol Biol*
  285(4):1711–1733 (1999); Chen VB et al., *Acta Crystallogr D* 66:12–21 (2010).
- **Analytical χ1/χ2 rotamer modes & MolProbity composite score (`src/rotamer.zig`)**:
  Clean-room parametric wrapped-angle modes based on published peaks in Lovell SC et al.,
  *Proteins* 40(3):389–408 (2000) ("Penultimate Rotamer Library"), Hintze BJ et al.,
  *Proteins* 84(9):1177–1189 (2016) (Top8000), and the composite quality score equation
  from Chen VB et al., *Acta Crystallogr D* 66(1):12–21 (2010). Zero GPL code or raw
  external rotamer density tables copied.

### US-align / MM-align Multi-Chain & Nucleic-Acid Alignment (`src/usalign.zig`)
- **Published methods**:
  - Zhang C, Shine M, Pyle AM, Zhang Y. *US-align: universal structure alignments of proteins,
    nucleic acids, and macromolecular complexes.* Nature Methods 19(9):1109–1115 (2022).
  - Mukherjee S & Zhang Y. *MM-align: a quick algorithm for aligning multiple-chain
    protein complex structures using iterative dynamic programming.*
    Nucleic Acids Research 37(8):e83 (2009).
- **Clean-room status**: Pure-Zig implementation using Horn quaternion superposition,
  Kuhn-Munkres (Hungarian) assignment (with greedy fallback above 64 chains), and
  Zhang et al. (2022) protein and nucleic-acid `d0(L)` formulas.
- **Formal verification**: `proofs/UsAlignIpsaeBounds.lean` (pure Lean 4, zero Mathlib,
  zero `sorry`, zero custom axioms).

### Standalone `ipSAE` / `ipSAE2` Confidence Scorer (`src/ipsae.zig`)
- **Reference implementations**: `DunbrackLab/IPSAE` (v4, Jan 2026, **MIT License**) and
  `DunbrackLab/IPSAE2` (**MIT License**).
- **Published methods**:
  - Dunbrack RL Jr. *What's wrong with AlphaFold's ipTM score and how to fix it* (2025) &
    *Rēs ipSAE adhūc loquuntur* (2026), *bioRxiv*.
  - Bryant P, Pozatti G, Elofsson A. *Improved prediction of protein-protein interactions
    using AlphaFold2.* Nature Communications 13:1265 (2022) (`pDockQ`).
  - Zhu W, Shenoy A, Kundrotas P, Elofsson A. *Evaluation of AlphaFold-Multimer prediction
    on multi-chain protein complexes.* Bioinformatics 39(7):btad424 (2023) (`pDockQ2`).
  - Kim A-R et al. *Enhanced protein-protein interaction discovery via AlphaFold-Multimer.*
    bioRxiv 10.1101/2024.02.19.580970 (2024) (`LIS`).

## Sibling Library Dependencies
- `zbiokit-commons`, `zsasa`, `zhyd`, `zpocket`, `zfixer`, `zchem`: MIT-licensed companion libraries.
- `zpropka` (optional, `-Dpropka=true`, **off by default**): LGPL-2.1 boundary isolating PROPKA 3.5.1.
