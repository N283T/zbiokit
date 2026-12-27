//! Pure-Zig 7-Axis Multi-Physics Pocket Profiling Engine (`zbiokit pocket-profile`).
//!
//! Single-parse `Structure` -> zero-copy profiling across all 7 biophysical axes:
//!   - Axis 1 (Geometry, Shape & Curvature): volume, SASA, sphericity, elongation,
//!     flatness, anisotropy, rugosity, Koenderink Shape Index & Curvedness, enclosure,
//!     buriedness, depth, size-normalized `vol_norm_sasa` / `area_norm_sasa` (`zpocket`).
//!   - Axis 2 (Topology & Access): `ztopo.flow` discrete-flow SA volume/area, voids,
//!     mouths, H2 persistence, and `ztopo.tunnels` Voronoi exit tunnels.
//!   - Axis 3 (Surface, Chemistry & 4-Probe Energetics): lining hydrophobicity/polarity/
//!     charge/HBD/HBA/aromatics/B-factor Z-score, ff14SB 4-probe energies, and optional
//!     `zsurf` exact SES convex/toroidal/reentrant decomposition (`--with-surf`).
//!   - Axis 4 (Electrostatics, Solvation & Protonation): optional in-memory OBC2
//!     Generalized Born radii `R_i` + within-protein Z-score + polar desolvation strain
//!     (`--with-gbsa`, `zgbsa` with Metal GPU on macOS / CPU FP64 on Linux), plus optional
//!     in-memory PROPKA 3.5.1 `|ΔpKa|` (`--with-pka`, requires `-Dpropka=true` LGPL-2.1).
//!   - Axis 5 (ENM Mechanics & Allostery): optional `znma` force constants `k_i`,
//!     wall rigidity `CV(k_i)`, Binding Leverage, Fast-DPA entropy, PRS `E_i`/`S_j`, MSF
//!     (reporting BOTH raw values AND within-protein Z-score & percentile rank) (`--with-nma`).
//!   - Axis 6 (Plasticity, Cryptic Potential & Stereochemical Strain): single-parse
//!     DSSP H/E/C fractions + Top8000 Ramachandran/rotamer strain + optional `sasrank`
//!     ligand/cryptic point probabilities (`--with-sasrank`) + optional `inflate`
//!     LRT/rotamer-gate cavitation gain (`--with-inflate`).
//!   - Axis 7 (Structural Alphabet): optional Foldseek 3Di pocket-lining Shannon entropy
//!     & 20-state histogram (`--with-3di`, `z3di`).

const std = @import("std");
const math = std.math;
const Allocator = std.mem.Allocator;
const build_options = @import("zbiokit_options");
const commons = @import("zbiokit_commons");
const JsonWriter = commons.io.jsonl.JsonWriter;
const pq_writer = commons.io.parquet.writer;
const zpocket = @import("zpocket");
const zsasa = @import("zsasa");
const zchem = @import("zchem");
const zsurf = @import("zsurf");
const zgbsa = @import("zgbsa");
const z3di = @import("z3di");
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;
const contact = @import("contact.zig");
const pocket_view = @import("pocket_view.zig");
const dssp = @import("dssp.zig");
const geom = @import("geom.zig");
const rotamer = @import("rotamer.zig");

const region_mod = zpocket.describe.region;
const shape_curv = zpocket.geom.shape_curvature;

pub const Mode = enum {
    denovo,
    ligand,
    residues,
    both,

    pub fn parse(s: []const u8) ?Mode {
        if (std.ascii.eqlIgnoreCase(s, "denovo")) return .denovo;
        if (std.ascii.eqlIgnoreCase(s, "ligand")) return .ligand;
        if (std.ascii.eqlIgnoreCase(s, "residues")) return .residues;
        if (std.ascii.eqlIgnoreCase(s, "both")) return .both;
        return null;
    }

    pub fn name(self: Mode) []const u8 {
        return switch (self) {
            .denovo => "denovo",
            .ligand => "ligand",
            .residues => "residues",
            .both => "both",
        };
    }
};

pub const OutputFormat = enum {
    json,
    jsonl,
    csv,
    parquet,

    pub fn parse(s: []const u8) ?OutputFormat {
        if (std.ascii.eqlIgnoreCase(s, "json")) return .json;
        if (std.ascii.eqlIgnoreCase(s, "jsonl") or std.ascii.eqlIgnoreCase(s, "ndjson")) return .jsonl;
        if (std.ascii.eqlIgnoreCase(s, "csv")) return .csv;
        if (std.ascii.eqlIgnoreCase(s, "parquet")) return .parquet;
        return null;
    }
};

pub const ProfileOptions = struct {
    mode: Mode = .denovo,
    /// Primary ligand lining cutoff in Angstroms (default: 4.5 A).
    cutoff: f64 = 4.5,
    /// Optional second ligand lining cutoff (e.g. 6.0 A) to emit dual-shell profiles.
    secondary_cutoff: ?f64 = null,
    /// De-novo detector method used in `denovo` and `both` modes.
    denovo_method: zpocket.model.DetectorKind = .alpha_sphere,
    /// Maximum de-novo pockets profiled per structure (default: 5).
    top_n: usize = 5,
    /// Optional local-shell radius in Angstroms for fast local physics around the ligand
    /// (`0.0` = disabled / full uncut structure). When `> 0` and `--with-nma` is enabled,
    /// global NMA runs once on the uncut full receptor while all local axes run on the
    /// complete-residue shell within `local_shell_radius` Å of any ligand heavy atom.
    local_shell_radius: f64 = 0.0,

    // Axis toggles
    with_topo: bool = true,
    with_tunnels: bool = true,
    with_nma: bool = false,
    with_gbsa: bool = false,
    with_pka: bool = false,
    with_surf: bool = false,
    with_3di: bool = false,
    with_sasrank: bool = true,
    with_inflate: bool = false,
    sasrank_physics: bool = false,
    /// Layer 2: Complex interaction metrics (BSA, non-covalent contacts, ternary PPI decomposition).
    with_interaction: bool = false,
    /// Layer 3: Bound ligand physicochemical & 3D shape descriptors via `zchem`.
    with_ligand: bool = false,

    /// Compute devices & threads
    gbsa_device: zgbsa.obc2.DeviceMode = .auto,
    nma_device: @TypeOf((region_mod.ContextOptions{}).device) = .auto,
    n_threads: u32 = 1,

    /// Pre-loaded Foldseek 3Di encoder weights (required when `with_3di = true`).
    weights_3di: ?*const z3di.model_params.EncoderWeights = null,

    /// Maximum points exported to `--export-fgw-cloud`.
    fgw_max_points: usize = 128,
};

/// Complete 7-Axis Multi-Physics Pocket Profile record.
pub const SevenAxisProfile = struct {
    allocator: Allocator,

    // Identity & context
    pocket_id: []u8,
    entry_id: []u8,
    pocket_class: []u8,
    mode: []const u8,
    source_method: []u8,
    rank: i32 = 1,
    score: f64 = 0.0,
    drug_score: f64 = 0.0,
    cutoff: f64 = 0.0,
    centroid: [3]f64 = .{ 0, 0, 0 },
    bounding_radius: f64 = 0.0,
    n_lining_atoms: i32 = 0,
    n_lining_residues: i32 = 0,
    n_chains: i32 = 0,
    n_protein_res: i32 = 0,
    protein_sasa: f64 = 0.0,
    shell_radius_a: f64 = 0.0,
    shell_n_res: i32 = 0,
    elapsed_ms: f64 = 0.0,

    // Axis 1: Geometry, Shape Anisotropy, Curvature & Size-Normalized
    volume: f64 = 0.0,
    surface_area: f64 = 0.0,
    convex_hull_volume: f64 = 0.0,
    sphericity: f64 = 0.0,
    elongation: f64 = 0.0,
    flatness: f64 = 0.0,
    anisotropy: f64 = 0.0,
    rugosity: f64 = 0.0,
    shape_index_mean: f64 = 0.0,
    shape_index_p10: f64 = 0.0,
    curvedness_mean: f64 = 0.0,
    depth_max: f64 = 0.0,
    depth_mean: f64 = 0.0,
    enclosure: f64 = 0.0,
    buriedness: f64 = 0.0,
    radius_gyration: f64 = 0.0,
    vol_norm_sasa: f64 = 0.0,
    area_norm_sasa: f64 = 0.0,
    surf_apol_vdw14: f64 = 0.0,
    surf_pol_vdw14: f64 = 0.0,
    surf_vdw14: f64 = 0.0,
    n_abpa: i32 = 0,

    // Axis 2: Topology & Access (`ztopo.flow` + `ztopo.tunnels`)
    topo_matched: bool = false,
    is_void: bool = false,
    flow_sa_volume: f64 = 0.0,
    flow_sa_area: f64 = 0.0,
    mouth_count: i32 = 0,
    mouth_area: f64 = 0.0,
    h2_birth: ?f64 = null,
    h2_death: ?f64 = null,
    h2_persistence: ?f64 = null,
    tunnel_bottleneck: ?f64 = null,
    tunnel_length: ?f64 = null,
    tunnel_curvature: ?f64 = null,

    // Axis 3: Physicochemistry, ff14SB 4-Probe Energetics & `zsurf` SES
    hydrophobicity_score: f64 = 0.0,
    prop_polar_atoms: f64 = 0.0,
    polarity_score: i32 = 0,
    charge_score: i32 = 0,
    n_hbd: i32 = 0,
    n_hba: i32 = 0,
    aromatic_res_frac: f64 = 0.0,
    charged_res_frac: f64 = 0.0,
    hydrophobic_res_frac: f64 = 0.0,
    metal_coord_res_count: i32 = 0,
    mean_bfactor: f64 = 0.0,
    bfactor_z_mean: f64 = 0.0,
    probe_e_c_min: f64 = 0.0,
    probe_e_c_mean: f64 = 0.0,
    probe_e_oa_min: f64 = 0.0,
    probe_e_oa_mean: f64 = 0.0,
    probe_e_hd_min: f64 = 0.0,
    probe_e_hd_mean: f64 = 0.0,
    probe_e_elec_mean: f64 = 0.0,
    probe_e_elec_min: f64 = 0.0,
    probe_e_elec_max: f64 = 0.0,
    probe_helmholtz_min: f64 = 0.0,
    probe_helmholtz_mean: f64 = 0.0,
    probe_helmholtz_sum: f64 = 0.0,
    surf_computed: bool = false,
    ses_area: ?f64 = null,
    ses_volume: ?f64 = null,
    ses_convex_frac: ?f64 = null,
    ses_toroidal_frac: ?f64 = null,
    ses_reentrant_frac: ?f64 = null,
    pocket_ses_area: ?f64 = null,

    // Axis 4: Electrostatics, OBC2 Solvation (`zgbsa`) & PROPKA (`zpropka`)
    gbsa_computed: bool = false,
    born_radius_mean: ?f64 = null,
    born_radius_max: ?f64 = null,
    born_radius_z: ?f64 = null,
    born_radius_rank: ?f64 = null,
    polar_desolv_strain_sum: ?f64 = null,
    polar_desolv_strain_mean: ?f64 = null,
    polar_desolv_strain_max: ?f64 = null,
    e_gb_protein: ?f64 = null,
    e_coul_protein: ?f64 = null,
    pka_computed: bool = false,
    pka_n_ionizable: ?i32 = null,
    max_abs_dpka: ?f64 = null,
    mean_abs_dpka: ?f64 = null,
    max_dpka_desolv: ?f64 = null,
    n_dpka_gt1_5: ?i32 = null,
    activated_nuc_dpka: ?f64 = null,

    // Axis 5: ENM Mechanics & Allostery (`znma` — raw + within-protein Z-score & rank)
    nma_computed: bool = false,
    force_constant_mean: ?f64 = null,
    force_constant_z: ?f64 = null,
    force_constant_rank: ?f64 = null,
    rigidity_cv: ?f64 = null,
    binding_leverage_unit: ?f64 = null,
    binding_leverage_thermal: ?f64 = null,
    binding_leverage_z: ?f64 = null,
    binding_leverage_rank: ?f64 = null,
    fast_dpa_entropy: ?f64 = null,
    fast_dpa_z: ?f64 = null,
    fast_dpa_rank: ?f64 = null,
    prs_effectiveness_mean: ?f64 = null,
    prs_effectiveness_z: ?f64 = null,
    prs_effectiveness_rank: ?f64 = null,
    prs_sensitivity_mean: ?f64 = null,
    prs_sensitivity_z: ?f64 = null,
    prs_sensitivity_rank: ?f64 = null,
    msf_mean: ?f64 = null,
    msf_z: ?f64 = null,
    msf_rank: ?f64 = null,
    lrt_chi_open: ?f64 = null,
    lrt_coop_ratio: ?f64 = null,
    lrt_local_strain_ratio: ?f64 = null,

    // Axis 6: Plasticity, Cryptic Potential, DSSP & Top8000 Stereochemical Strain
    dssp_helix_frac: f64 = 0.0,
    dssp_sheet_frac: f64 = 0.0,
    dssp_coil_frac: f64 = 0.0,
    rama_favored_frac: f64 = 0.0,
    rama_outlier_frac: f64 = 0.0,
    rama_mean_score: f64 = 0.0,
    rotamer_outlier_frac: f64 = 0.0,
    rotamer_mean_sd: f64 = 0.0,
    n_cis_peptides: i32 = 0,
    max_bond_z: f64 = 0.0,
    max_angle_z: f64 = 0.0,
    sasrank_computed: bool = false,
    sasrank_ligand_max: ?f64 = null,
    sasrank_ligand_mean: ?f64 = null,
    sasrank_ligand_sum_p2: ?f64 = null,
    sasrank_cryptic_max: ?f64 = null,
    sasrank_cryptic_mean: ?f64 = null,
    sasrank_cryptic_sum_p2: ?f64 = null,
    inflate_computed: bool = false,
    inflate_score_max: ?f64 = null,
    inflate_score_mean: ?f64 = null,
    inflate_lrt_chi_open: ?f64 = null,
    inflate_rotamer_gain: ?f64 = null,
    inflate_dv_total: ?f64 = null,

    // Axis 7: Foldseek 3Di Structural Alphabet
    di3_computed: bool = false,
    di3_n_valid: ?i32 = null,
    di3_entropy: ?f64 = null,
    di3_dominant_state: u8 = '?',
    di3_hist: [20]u32 = @splat(0),

    // Layer 2: Complex Interaction & Multi-Chain / Ternary Decomposition (`--with-interaction`)
    int_computed: bool = false,
    int_bsa_total: ?f64 = null,
    int_bsa_polar: ?f64 = null,
    int_bsa_apolar: ?f64 = null,
    int_n_hbonds: ?i32 = null,
    int_n_salt_bridges: ?i32 = null,
    int_n_pi_stack: ?i32 = null,
    int_n_hydrophobic: ?i32 = null,
    int_n_halogen: ?i32 = null,
    int_n_metal_coord: ?i32 = null,
    int_n_bridging_waters: ?i32 = null,
    int_n_clashes: ?i32 = null,
    int_n_contact_chains: ?i32 = null,
    int_n_contact_entities: ?i32 = null,
    int_bsa_chain_dominant_frac: ?f64 = null,
    int_direct_ppi_bsa: ?f64 = null,
    int_direct_ppi_contacts: ?i32 = null,
    int_ligand_bridge_ratio: ?f64 = null,

    // Layer 3: Bound Ligand Physicochemistry & 3D Shape (`--with-ligand`, via `zchem`)
    lig_computed: bool = false,
    lig_comp_id: []u8 = &.{},
    lig_heavy_atoms: ?i32 = null,
    lig_mw: ?f64 = null,
    lig_n_rings: ?i32 = null,
    lig_n_arom_rings: ?i32 = null,
    lig_n_rot_bonds: ?i32 = null,
    lig_hbd: ?i32 = null,
    lig_hba: ?i32 = null,
    lig_tpsa: ?f64 = null,
    lig_fsp3: ?f64 = null,
    lig_radius_gyration: ?f64 = null,
    lig_npr1: ?f64 = null,
    lig_npr2: ?f64 = null,

    pub fn deinit(self: *SevenAxisProfile) void {
        if (self.pocket_id.len > 0) self.allocator.free(self.pocket_id);
        if (self.entry_id.len > 0) self.allocator.free(self.entry_id);
        if (self.pocket_class.len > 0) self.allocator.free(self.pocket_class);
        if (self.source_method.len > 0) self.allocator.free(self.source_method);
        if (self.lig_comp_id.len > 0) self.allocator.free(self.lig_comp_id);
        self.* = undefined;
    }
};

// ===== Per-Structure Shared Multi-Physics Hub =====

const GbsaCache = struct {
    allocator: Allocator,
    /// Per detection-atom Born radius (length == det_view.atomCount()).
    born_radii: []f64,
    /// Per detection-atom polar self-desolvation strain in kcal/mol (>= 0).
    desolv_strain: []f64,
    /// Per ResidueMap residue mean Born radius Z-score (for FGW cloud attachment).
    res_born_z: []f64,
    e_gb: f64,
    e_coul: f64,

    fn deinit(self: *GbsaCache) void {
        self.allocator.free(self.born_radii);
        self.allocator.free(self.desolv_strain);
        self.allocator.free(self.res_born_z);
        self.* = undefined;
    }
};

const SurfCache = struct {
    allocator: Allocator,
    ses_area: f64,
    ses_volume: f64,
    convex_frac: f64,
    toroidal_frac: f64,
    reentrant_frac: f64,
    /// Per detection-atom SES area (length == det_view.atomCount()).
    atom_area: []f64,

    fn deinit(self: *SurfCache) void {
        self.allocator.free(self.atom_area);
        self.* = undefined;
    }
};

const PkaEntry = struct {
    chain: [8]u8,
    res_num: i32,
    ins_code: u8,
    res_type: [4]u8,
    pka: f64,
    model_pka: f64,
    desolvation: f64,
};

const PkaCache = struct {
    allocator: Allocator,
    entries: []PkaEntry,

    fn deinit(self: *PkaCache) void {
        if (self.entries.len > 0) self.allocator.free(self.entries);
        self.* = undefined;
    }
};

const PkaSummary = struct {
    n_ionizable: i32 = 0,
    max_abs_dpka: f64 = 0.0,
    mean_abs_dpka: f64 = 0.0,
    max_dpka_desolv: f64 = 0.0,
    n_dpka_gt1_5: i32 = 0,
    activated_nuc_dpka: ?f64 = null,
};

/// PROPKA 3.5.1 emits sentinel values (`99.99` / `|ΔpKa| >= 25.0`) for completely
/// buried or un-titratable residues; skip these when aggregating pocket pKa stats.
fn isPropkaSentinel(pka: f64, model_pka: f64) bool {
    if (!math.isFinite(pka) or !math.isFinite(model_pka)) return true;
    if (@abs(pka) >= 90.0) return true;
    const dpka = pka - model_pka;
    if (!math.isFinite(dpka) or @abs(dpka) >= 25.0) return true;
    return false;
}

fn aggregatePkaForLining(
    entries: []const PkaEntry,
    lining_residues: []const zpocket.model.candidate.ResidueRef,
) PkaSummary {
    var n_ion: i32 = 0;
    var max_abs: f64 = 0.0;
    var sum_abs: f64 = 0.0;
    var max_desolv: f64 = 0.0;
    var n_gt15: i32 = 0;
    var best_nuc: ?f64 = null;

    for (lining_residues) |lr| {
        const lch = shortChain(lr.auth_asym_id.slice());
        for (entries) |pe| {
            if (pe.res_num != lr.auth_seq_id) continue;
            if (!std.mem.eql(u8, &pe.chain, &lch)) continue;
            if (pe.ins_code != lr.ins_code) continue;
            if (isPropkaSentinel(pe.pka, pe.model_pka)) continue;
            const dpka = pe.pka - pe.model_pka;
            const ad = @abs(dpka);
            n_ion += 1;
            sum_abs += ad;
            if (ad > max_abs) max_abs = ad;
            if (math.isFinite(pe.desolvation) and @abs(pe.desolvation) > max_desolv) {
                max_desolv = @abs(pe.desolvation);
            }
            if (ad > 1.5) n_gt15 += 1;
            // Catalytic nucleophiles (CYS, TYR, LYS, HIS): most negative ΔpKa indicates activation.
            const rt = std.mem.sliceTo(&pe.res_type, 0);
            if (std.mem.eql(u8, rt, "CYS") or std.mem.eql(u8, rt, "TYR") or
                std.mem.eql(u8, rt, "LYS") or std.mem.eql(u8, rt, "HIS"))
            {
                if (best_nuc == null or dpka < best_nuc.?) best_nuc = dpka;
            }
        }
    }

    return .{
        .n_ionizable = n_ion,
        .max_abs_dpka = if (n_ion > 0) max_abs else 0.0,
        .mean_abs_dpka = if (n_ion > 0) sum_abs / @as(f64, @floatFromInt(n_ion)) else 0.0,
        .max_dpka_desolv = if (n_ion > 0) max_desolv else 0.0,
        .n_dpka_gt1_5 = n_gt15,
        .activated_nuc_dpka = best_nuc,
    };
}

const ThreeDiCache = struct {
    allocator: Allocator,
    /// Per Structure residue index `0..s.residueCount()-1` -> 3Di state `0..19` or `255` if invalid.
    res_state: []u8,

    fn deinit(self: *ThreeDiCache) void {
        if (self.res_state.len > 0) self.allocator.free(self.res_state);
        self.* = undefined;
    }
};

const ResLookupKey = struct {
    chain: [8]u8,
    seq: i32,
    ins: u8,
};

/// Single-parse shared context holding all protein-wide physics computations so
/// multiple pockets (or ligand 4.5 A + 6.0 A + de-novo) run with zero redundant work.
pub const StructureProfileHub = struct {
    allocator: Allocator,
    structure: *const Structure,
    views: pocket_view.PocketViews,
    region_ctx: region_mod.ProteinProfileContext,
    dssp_res: dssp.Result,
    geom_res: geom.GeometryResult,
    rot_res: rotamer.RotamerResult,

    /// Fast lookup from `(auth_asym_id, auth_seq_id, ins_code)` to Structure residue index.
    res_lookup: std.AutoHashMapUnmanaged(ResLookupKey, u32) = .empty,
    /// Fast lookup from Structure residue index to DSSP / Geom / Rotamer array index.
    dssp_by_res: []u32,
    geom_by_res: []u32,
    rot_by_res: []u32,

    gbsa_cache: ?GbsaCache = null,
    surf_cache: ?SurfCache = null,
    pka_cache: ?PkaCache = null,
    di3_cache: ?ThreeDiCache = null,

    pub fn init(
        allocator: Allocator,
        s: *const Structure,
        opts: ProfileOptions,
    ) !StructureProfileHub {
        var views = try pocket_view.PocketViews.fromStructure(allocator, s, .{});
        errdefer views.deinit();

        const dv = views.detectionView();

        // Layer 1 (Pocket) is strictly receptor-only (`dv` excludes ligand/water HETATMs).
        var region_ctx = try region_mod.ProteinProfileContext.init(allocator, dv, dv, .{
            .enable_topo = opts.with_topo,
            .enable_tunnels = opts.with_tunnels,
            .enable_nma = opts.with_nma,
            .enable_sasrank = opts.with_sasrank,
            .enable_inflate = opts.with_inflate,
            .sasrank_physics = opts.sasrank_physics,
            .device = opts.nma_device,
            .n_threads = @max(1, opts.n_threads),
        });
        errdefer region_ctx.deinit();

        var dssp_res = try dssp.calculate(allocator, s, .{});
        errdefer dssp_res.deinit();

        var geom_res = try geom.calculate(allocator, s, .{});
        errdefer geom_res.deinit();

        var rot_res = try rotamer.evaluateFromGeom(allocator, &geom_res);
        errdefer rot_res.deinit();

        // Build residue lookup maps.
        const n_struct_res = s.residueCount();
        var res_lookup: std.AutoHashMapUnmanaged(ResLookupKey, u32) = .empty;
        errdefer res_lookup.deinit(allocator);
        try res_lookup.ensureTotalCapacity(allocator, @intCast(n_struct_res));
        for (0..n_struct_res) |r| {
            if (s.res_is_hetatm[r]) continue;
            const k: ResLookupKey = .{
                .chain = shortChain(s.resAuthChainId(r)),
                .seq = s.resAuthSeqId(r),
                .ins = s.res_ins_code[r],
            };
            _ = try res_lookup.getOrPutValue(allocator, k, @intCast(r));
        }

        const missing: u32 = std.math.maxInt(u32);
        const dssp_by_res = try allocator.alloc(u32, n_struct_res);
        errdefer allocator.free(dssp_by_res);
        @memset(dssp_by_res, missing);
        for (dssp_res.residues, 0..) |dr, idx| {
            if (dr.struct_res_idx < n_struct_res) dssp_by_res[dr.struct_res_idx] = @intCast(idx);
        }

        const geom_by_res = try allocator.alloc(u32, n_struct_res);
        errdefer allocator.free(geom_by_res);
        @memset(geom_by_res, missing);
        for (geom_res.residues, 0..) |gr, idx| {
            if (gr.struct_res_idx < n_struct_res) geom_by_res[gr.struct_res_idx] = @intCast(idx);
        }

        const rot_by_res = try allocator.alloc(u32, n_struct_res);
        errdefer allocator.free(rot_by_res);
        @memset(rot_by_res, missing);
        for (rot_res.residues, 0..) |rr, idx| {
            if (rr.struct_res_idx < n_struct_res) rot_by_res[rr.struct_res_idx] = @intCast(idx);
        }

        // Optional Axis 3: zsurf SES
        var surf_cache: ?SurfCache = null;
        errdefer if (surf_cache) |*sc| sc.deinit();
        if (opts.with_surf and dv.atomCount() >= 4) {
            surf_cache = try computeSurfCache(allocator, dv, opts.n_threads);
        }

        // Optional Axis 4a: zgbsa OBC2 Born radii & polar desolvation strain
        var gbsa_cache: ?GbsaCache = null;
        errdefer if (gbsa_cache) |*gc| gc.deinit();
        if (opts.with_gbsa and dv.atomCount() >= 1) {
            gbsa_cache = try computeGbsaCache(allocator, dv, &region_ctx.res_map, opts.gbsa_device);
        }

        // Optional Axis 4b: zpropka in-memory pKa (only when built with -Dpropka=true)
        var pka_cache: ?PkaCache = null;
        errdefer if (pka_cache) |*pc| pc.deinit();
        if (opts.with_pka and build_options.propka) {
            pka_cache = try computePkaCache(allocator, s);
        }

        // Optional Axis 7: z3di Foldseek 3Di encoding
        var di3_cache: ?ThreeDiCache = null;
        errdefer if (di3_cache) |*dc| dc.deinit();
        if (opts.with_3di) {
            if (opts.weights_3di) |w| {
                di3_cache = try computeThreeDiCache(allocator, s, w);
            }
        }

        return .{
            .allocator = allocator,
            .structure = s,
            .views = views,
            .region_ctx = region_ctx,
            .dssp_res = dssp_res,
            .geom_res = geom_res,
            .rot_res = rot_res,
            .res_lookup = res_lookup,
            .dssp_by_res = dssp_by_res,
            .geom_by_res = geom_by_res,
            .rot_by_res = rot_by_res,
            .gbsa_cache = gbsa_cache,
            .surf_cache = surf_cache,
            .pka_cache = pka_cache,
            .di3_cache = di3_cache,
        };
    }

    pub fn deinit(self: *StructureProfileHub) void {
        self.views.deinit();
        self.region_ctx.deinit();
        self.dssp_res.deinit();
        self.geom_res.deinit();
        self.rot_res.deinit();
        self.res_lookup.deinit(self.allocator);
        self.allocator.free(self.dssp_by_res);
        self.allocator.free(self.geom_by_res);
        self.allocator.free(self.rot_by_res);
        if (self.gbsa_cache) |*gc| gc.deinit();
        if (self.surf_cache) |*sc| sc.deinit();
        if (self.pka_cache) |*pc| pc.deinit();
        if (self.di3_cache) |*dc| dc.deinit();
        self.* = undefined;
    }

    pub const ProfileMeta = struct {
        pocket_id: []const u8,
        entry_id: []const u8,
        pocket_class: []const u8 = "",
        mode: []const u8,
        source_method: []const u8,
        rank: i32 = 1,
        score: f64 = 0.0,
        drug_score: f64 = 0.0,
        cutoff: f64 = 0.0,
        fgw_max_points: usize = 128,
    };

    /// Profile one target region on this structure, optionally exporting its boundary-free
    /// FGW point cloud to `fgw_writer`.
    pub fn profileOne(
        self: *const StructureProfileHub,
        allocator: Allocator,
        target: region_mod.RegionTarget,
        meta: ProfileMeta,
        fgw_csv_writer: ?*std.Io.Writer,
        fgw_jsonl_writer: ?*std.Io.Writer,
    ) !SevenAxisProfile {
        var rp = try region_mod.profileRegion(allocator, &self.region_ctx, target);
        defer rp.deinit();

        // Optional boundary-free FGW point cloud export (reusing SAS surface, 34 static features,
        // Koenderink curvature, and optional OBC2 Born radius Z-score!).
        if (fgw_csv_writer != null or fgw_jsonl_writer != null) {
            var extra_names: [1][]const u8 = undefined;
            var extra_cols: [1][]const f64 = undefined;
            var n_extra: usize = 0;
            if (self.gbsa_cache) |*gc| {
                extra_names[0] = "born_radius_z";
                extra_cols[0] = gc.res_born_z;
                n_extra = 1;
            }
            const fopts: region_mod.FgwCloudOptions = .{
                .max_points = meta.fgw_max_points,
                .extra_res_feature_names = extra_names[0..n_extra],
                .extra_res_features = extra_cols[0..n_extra],
                .include_physics_features = self.region_ctx.sas_features.physics_enabled,
            };
            if (fgw_csv_writer) |w| {
                _ = try region_mod.writeFgwCloudCsv(allocator, w, &self.region_ctx, &rp, fopts);
            }
            if (fgw_jsonl_writer) |w| {
                _ = try region_mod.writeFgwCloudJsonl(allocator, w, &self.region_ctx, &rp, fopts);
            }
        }

        const d = rp.descriptors;
        var out = SevenAxisProfile{
            .allocator = allocator,
            .pocket_id = try allocator.dupe(u8, meta.pocket_id),
            .entry_id = try allocator.dupe(u8, meta.entry_id),
            .pocket_class = try allocator.dupe(u8, meta.pocket_class),
            .mode = meta.mode,
            .source_method = try allocator.dupe(u8, meta.source_method),
            .rank = meta.rank,
            .score = meta.score,
            .drug_score = meta.drug_score,
            .cutoff = meta.cutoff,
            .centroid = rp.centroid,
            .bounding_radius = rp.bounding_radius,
            .n_lining_atoms = @intCast(rp.n_lining_atoms),
            .n_lining_residues = @intCast(rp.n_lining_residues),
            .n_chains = @intCast(rp.n_chains),
            .n_protein_res = @intCast(self.region_ctx.n_protein_res),
            .protein_sasa = self.region_ctx.protein_sasa,

            // Axis 1
            .volume = d.volume,
            .surface_area = d.surface_area,
            .convex_hull_volume = d.convex_hull_volume,
            .sphericity = d.sphericity,
            .elongation = d.elongation,
            .flatness = d.flatness,
            .anisotropy = d.anisotropy,
            .rugosity = d.rugosity,
            .shape_index_mean = d.shape_index_mean,
            .shape_index_p10 = d.shape_index_p10,
            .curvedness_mean = d.curvedness_mean,
            .depth_max = d.depth_max,
            .depth_mean = d.depth_mean,
            .enclosure = d.enclosure,
            .buriedness = d.buriedness,
            .radius_gyration = d.radius_gyration,
            .vol_norm_sasa = d.vol_norm_sasa,
            .area_norm_sasa = d.area_norm_sasa,
            .surf_apol_vdw14 = d.surf_apol_vdw14,
            .surf_pol_vdw14 = d.surf_pol_vdw14,
            .surf_vdw14 = d.surf_vdw14,
            .n_abpa = @intCast(d.n_abpa),

            // Axis 2
            .topo_matched = rp.topo.matched,
            .is_void = rp.topo.is_void,
            .flow_sa_volume = rp.topo.flow_sa_volume,
            .flow_sa_area = rp.topo.flow_sa_area,
            .mouth_count = @intCast(rp.topo.mouth_count),
            .mouth_area = rp.topo.mouth_area,
            .h2_birth = rp.topo.h2_birth,
            .h2_death = rp.topo.h2_death,
            .h2_persistence = rp.topo.h2_persistence,
            .tunnel_bottleneck = rp.topo.tunnel_bottleneck,
            .tunnel_length = rp.topo.tunnel_length,
            .tunnel_curvature = rp.topo.tunnel_curvature,

            // Axis 3 (chemistry & ff14SB 4-probe)
            .hydrophobicity_score = d.hydrophobicity_score,
            .prop_polar_atoms = d.prop_polar_atoms,
            .polarity_score = d.polarity_score,
            .charge_score = d.charge_score,
            .n_hbd = @intCast(d.n_hbd),
            .n_hba = @intCast(d.n_hba),
            .aromatic_res_frac = rp.aromatic_res_frac,
            .charged_res_frac = rp.charged_res_frac,
            .hydrophobic_res_frac = rp.hydrophobic_res_frac,
            .metal_coord_res_count = @intCast(rp.metal_coord_res_count),
            .mean_bfactor = d.mean_bfactor,
            .bfactor_z_mean = rp.bfactor_z_mean,
            .probe_e_c_min = rp.probes.e_c_min,
            .probe_e_c_mean = rp.probes.e_c_mean,
            .probe_e_oa_min = rp.probes.e_oa_min,
            .probe_e_oa_mean = rp.probes.e_oa_mean,
            .probe_e_hd_min = rp.probes.e_hd_min,
            .probe_e_hd_mean = rp.probes.e_hd_mean,
            .probe_e_elec_mean = rp.probes.e_elec_mean,
            .probe_e_elec_min = rp.probes.e_elec_min,
            .probe_e_elec_max = rp.probes.e_elec_max,
            .probe_helmholtz_min = rp.probes.helmholtz_min,
            .probe_helmholtz_mean = rp.probes.helmholtz_mean,
            .probe_helmholtz_sum = rp.probes.helmholtz_sum,
        };
        errdefer out.deinit();

        // Axis 3b: zsurf SES
        if (self.surf_cache) |*sc| {
            out.surf_computed = true;
            out.ses_area = sc.ses_area;
            out.ses_volume = sc.ses_volume;
            out.ses_convex_frac = sc.convex_frac;
            out.ses_toroidal_frac = sc.toroidal_frac;
            out.ses_reentrant_frac = sc.reentrant_frac;
            var p_ses: f64 = 0.0;
            for (rp.lining_atoms) |ai| {
                if (ai < sc.atom_area.len) p_ses += sc.atom_area[ai];
            }
            out.pocket_ses_area = p_ses;
        }

        // Axis 4a: zgbsa OBC2 Born radii & polar desolvation strain
        if (self.gbsa_cache) |*gc| {
            out.gbsa_computed = true;
            out.e_gb_protein = gc.e_gb;
            out.e_coul_protein = gc.e_coul;
            if (rp.lining_atoms.len > 0) {
                const lining_usize = try allocator.alloc(usize, rp.lining_atoms.len);
                defer allocator.free(lining_usize);
                var r_max: f64 = 0.0;
                var ds_sum: f64 = 0.0;
                var ds_max: f64 = 0.0;
                var valid_cnt: usize = 0;
                for (rp.lining_atoms) |ai| {
                    if (ai < gc.born_radii.len) {
                        lining_usize[valid_cnt] = ai;
                        const rb = gc.born_radii[ai];
                        if (rb > r_max) r_max = rb;
                        const ds = gc.desolv_strain[ai];
                        ds_sum += ds;
                        if (ds > ds_max) ds_max = ds;
                        valid_cnt += 1;
                    }
                }
                if (valid_cnt > 0) {
                    const bstats = shape_curv.computeSubsetZScoreAndRank(gc.born_radii, lining_usize[0..valid_cnt]);
                    out.born_radius_mean = bstats.raw_mean;
                    out.born_radius_max = r_max;
                    out.born_radius_z = bstats.z_score;
                    out.born_radius_rank = bstats.percentile_rank;
                    out.polar_desolv_strain_sum = ds_sum;
                    out.polar_desolv_strain_mean = ds_sum / @as(f64, @floatFromInt(valid_cnt));
                    out.polar_desolv_strain_max = ds_max;
                }
            }
        }

        // Axis 4b: PROPKA pKa shifts (when built with -Dpropka=true)
        if (self.pka_cache) |*pc| {
            out.pka_computed = true;
            const pka_sum = aggregatePkaForLining(pc.entries, rp.lining_residues);
            out.pka_n_ionizable = pka_sum.n_ionizable;
            out.max_abs_dpka = pka_sum.max_abs_dpka;
            out.mean_abs_dpka = pka_sum.mean_abs_dpka;
            out.max_dpka_desolv = pka_sum.max_dpka_desolv;
            out.n_dpka_gt1_5 = pka_sum.n_dpka_gt1_5;
            out.activated_nuc_dpka = pka_sum.activated_nuc_dpka;
        }

        // Axis 5: ENM Mechanics & Allostery (raw + within-protein Z-score & rank)
        if (rp.nma.computed) {
            out.nma_computed = true;
            out.force_constant_mean = rp.nma.force_constant_mean;
            out.force_constant_z = rp.nma.force_constant_z;
            out.force_constant_rank = rp.nma.force_constant_rank;
            out.rigidity_cv = rp.nma.rigidity_cv;
            out.binding_leverage_unit = rp.nma.binding_leverage_unit;
            out.binding_leverage_thermal = rp.nma.binding_leverage_thermal;
            out.binding_leverage_z = rp.nma.binding_leverage_z;
            out.binding_leverage_rank = rp.nma.binding_leverage_rank;
            out.fast_dpa_entropy = rp.nma.fast_dpa_entropy;
            out.fast_dpa_z = rp.nma.fast_dpa_z;
            out.fast_dpa_rank = rp.nma.fast_dpa_rank;
            out.prs_effectiveness_mean = rp.nma.prs_effectiveness_mean;
            out.prs_effectiveness_z = rp.nma.prs_effectiveness_z;
            out.prs_effectiveness_rank = rp.nma.prs_effectiveness_rank;
            out.prs_sensitivity_mean = rp.nma.prs_sensitivity_mean;
            out.prs_sensitivity_z = rp.nma.prs_sensitivity_z;
            out.prs_sensitivity_rank = rp.nma.prs_sensitivity_rank;
            out.msf_mean = rp.nma.msf_mean;
            out.msf_z = rp.nma.msf_z;
            out.msf_rank = rp.nma.msf_rank;
            out.lrt_chi_open = rp.nma.lrt_chi_open;
            out.lrt_coop_ratio = rp.nma.lrt_coop_ratio;
            out.lrt_local_strain_ratio = rp.nma.lrt_local_strain_ratio;
        }

        // Axis 6a: DSSP secondary structure & Top8000 Ramachandran / rotamer strain
        self.populateDsspGeomRotamer(rp.lining_residues, &out);

        // Axis 6b: SASRank & ProbeInflate
        if (rp.cryptic.sasrank_computed) {
            out.sasrank_computed = true;
            out.sasrank_ligand_max = rp.cryptic.sasrank_ligand_max;
            out.sasrank_ligand_mean = rp.cryptic.sasrank_ligand_mean;
            out.sasrank_ligand_sum_p2 = rp.cryptic.sasrank_ligand_sum_p2;
            out.sasrank_cryptic_max = rp.cryptic.sasrank_cryptic_max;
            out.sasrank_cryptic_mean = rp.cryptic.sasrank_cryptic_mean;
            out.sasrank_cryptic_sum_p2 = rp.cryptic.sasrank_cryptic_sum_p2;
        }
        if (rp.cryptic.inflate_computed) {
            out.inflate_computed = true;
            out.inflate_score_max = rp.cryptic.inflate_score_max;
            out.inflate_score_mean = rp.cryptic.inflate_score_mean;
            out.inflate_lrt_chi_open = rp.cryptic.inflate_lrt_chi_open;
            out.inflate_rotamer_gain = rp.cryptic.inflate_rotamer_gain;
            out.inflate_dv_total = rp.cryptic.inflate_dv_total;
        }

        // Axis 7: Foldseek 3Di structural alphabet lining entropy & 20-state histogram
        if (self.di3_cache) |*dc| {
            out.di3_computed = true;
            var hist: [20]u32 = @splat(0);
            var n_valid: u32 = 0;
            for (rp.lining_residues) |lr| {
                const k: ResLookupKey = .{
                    .chain = shortChain(lr.auth_asym_id.slice()),
                    .seq = lr.auth_seq_id,
                    .ins = lr.ins_code,
                };
                if (self.res_lookup.get(k)) |r_idx| {
                    if (r_idx < dc.res_state.len) {
                        const st = dc.res_state[r_idx];
                        if (st < 20) {
                            hist[st] += 1;
                            n_valid += 1;
                        }
                    }
                }
            }
            out.di3_hist = hist;
            out.di3_n_valid = @intCast(n_valid);
            if (n_valid > 0) {
                const nf: f64 = @floatFromInt(n_valid);
                var ent: f64 = 0.0;
                var best_st: usize = 0;
                var best_cnt: u32 = 0;
                for (hist, 0..) |cnt, si| {
                    if (cnt > best_cnt) {
                        best_cnt = cnt;
                        best_st = si;
                    }
                    if (cnt > 0) {
                        const p = @as(f64, @floatFromInt(cnt)) / nf;
                        ent -= p * math.log2(p);
                    }
                }
                out.di3_entropy = ent;
                out.di3_dominant_state = z3di.matrices.alphabet[best_st];
            } else {
                out.di3_entropy = 0.0;
                out.di3_dominant_state = '?';
            }
        }

        return out;
    }

    fn populateDsspGeomRotamer(
        self: *const StructureProfileHub,
        lining_residues: []const zpocket.model.candidate.ResidueRef,
        out: *SevenAxisProfile,
    ) void {
        const missing: u32 = std.math.maxInt(u32);
        var n_dssp: u32 = 0;
        var n_helix: u32 = 0;
        var n_sheet: u32 = 0;
        var n_coil: u32 = 0;

        var n_rama: u32 = 0;
        var n_rama_fav: u32 = 0;
        var n_rama_out: u32 = 0;
        var rama_score_sum: f64 = 0.0;
        var rama_score_cnt: u32 = 0;
        var n_cis: i32 = 0;
        var max_bz: f64 = 0.0;
        var max_az: f64 = 0.0;

        var n_rot: u32 = 0;
        var n_rot_out: u32 = 0;
        var rot_sd_sum: f64 = 0.0;
        var rot_sd_cnt: u32 = 0;

        for (lining_residues) |lr| {
            const k: ResLookupKey = .{
                .chain = shortChain(lr.auth_asym_id.slice()),
                .seq = lr.auth_seq_id,
                .ins = lr.ins_code,
            };
            const r_idx = self.res_lookup.get(k) orelse continue;

            const di = self.dssp_by_res[r_idx];
            if (di != missing) {
                n_dssp += 1;
                switch (self.dssp_res.residues[di].secondary_structure) {
                    .alpha_helix, .helix_3, .helix_5 => n_helix += 1,
                    .strand, .beta_bridge => n_sheet += 1,
                    else => n_coil += 1,
                }
            }

            const gi = self.geom_by_res[r_idx];
            if (gi != missing) {
                const gr = self.geom_res.residues[gi];
                if (gr.rama_region != .na) {
                    n_rama += 1;
                    if (gr.rama_region == .favored) n_rama_fav += 1;
                    if (gr.rama_region == .outlier) n_rama_out += 1;
                }
                if (gr.rama_score) |rs| {
                    if (math.isFinite(rs)) {
                        rama_score_sum += rs;
                        rama_score_cnt += 1;
                    }
                }
                if (gr.is_cis) n_cis += 1;
                if (gr.max_bond_z > max_bz) max_bz = gr.max_bond_z;
                if (gr.max_angle_z > max_az) max_az = gr.max_angle_z;
            }

            const ri = self.rot_by_res[r_idx];
            if (ri != missing) {
                const rr = self.rot_res.residues[ri];
                if (rr.region != .na) {
                    n_rot += 1;
                    if (rr.region == .outlier) n_rot_out += 1;
                }
                if (rr.distance_sd) |sd| {
                    if (math.isFinite(sd)) {
                        rot_sd_sum += sd;
                        rot_sd_cnt += 1;
                    }
                }
            }
        }

        if (n_dssp > 0) {
            const nf: f64 = @floatFromInt(n_dssp);
            out.dssp_helix_frac = @as(f64, @floatFromInt(n_helix)) / nf;
            out.dssp_sheet_frac = @as(f64, @floatFromInt(n_sheet)) / nf;
            out.dssp_coil_frac = @as(f64, @floatFromInt(n_coil)) / nf;
        }
        if (n_rama > 0) {
            const nf: f64 = @floatFromInt(n_rama);
            out.rama_favored_frac = @as(f64, @floatFromInt(n_rama_fav)) / nf;
            out.rama_outlier_frac = @as(f64, @floatFromInt(n_rama_out)) / nf;
        }
        if (rama_score_cnt > 0) {
            out.rama_mean_score = rama_score_sum / @as(f64, @floatFromInt(rama_score_cnt));
        }
        out.n_cis_peptides = n_cis;
        out.max_bond_z = max_bz;
        out.max_angle_z = max_az;
        if (n_rot > 0) {
            out.rotamer_outlier_frac = @as(f64, @floatFromInt(n_rot_out)) / @as(f64, @floatFromInt(n_rot));
        }
        if (rot_sd_cnt > 0) {
            out.rotamer_mean_sd = rot_sd_sum / @as(f64, @floatFromInt(rot_sd_cnt));
        }
    }
};

// ===== Axis Helper Builders (zsurf, zgbsa, zpropka, z3di) =====

fn shortChain(s: []const u8) [8]u8 {
    var out: [8]u8 = @splat(0);
    const n = @min(s.len, 8);
    @memcpy(out[0..n], s[0..n]);
    return out;
}

fn computeSurfCache(allocator: Allocator, dv: zpocket.StructureView, n_threads: u32) !?SurfCache {
    const n = dv.atomCount();
    const centers = try allocator.alloc(zsurf.geom.Vec3, n);
    defer allocator.free(centers);
    const radii = try allocator.alloc(f64, n);
    defer allocator.free(radii);
    for (0..n) |i| {
        centers[i] = .{ dv.x[i], dv.y[i], dv.z[i] };
        radii[i] = if (dv.vdw_radius[i] > 0.1) dv.vdw_radius[i] else 1.7;
    }

    var res = zsurf.compute(allocator, centers, radii, 1.4, .{
        .per_atom = true,
        .threads = @max(1, n_threads),
    }) catch return null;
    defer res.deinit(allocator);

    const total = if (res.area > 1e-12) res.area else 1.0;
    const atom_area = try allocator.dupe(f64, res.atom_area);
    return .{
        .allocator = allocator,
        .ses_area = res.area,
        .ses_volume = res.volume,
        .convex_frac = math.clamp(res.convex_area / total, 0.0, 1.0),
        .toroidal_frac = math.clamp(res.toroidal_area / total, 0.0, 1.0),
        .reentrant_frac = math.clamp(res.reentrant_area / total, 0.0, 1.0),
        .atom_area = atom_area,
    };
}

fn computeGbsaCache(
    allocator: Allocator,
    dv: zpocket.StructureView,
    res_map: *const zpocket.dyn.ensemble.ResidueMap,
    device: zgbsa.obc2.DeviceMode,
) !?GbsaCache {
    const n = dv.atomCount();
    if (n == 0) return null;

    const charges = try allocator.alloc(f64, n);
    defer allocator.free(charges);
    const radii = try allocator.alloc(f64, n);
    defer allocator.free(radii);
    const scales = try allocator.alloc(f64, n);
    defer allocator.free(scales);

    for (0..n) |i| {
        const comp = dv.comp_id[i];
        const aname = std.mem.trim(u8, dv.atom_name[i], " ");
        const el_sym = elementSymbol(dv.element[i]);
        const mb = zgbsa.params.mbondi2ForAtom(el_sym, comp, aname);
        radii[i] = mb.radius;
        scales[i] = mb.scale;
        // Detection view contains heavy atoms -> united-atom folded ff14SB charges conserve exact formal charge.
        charges[i] = if (zgbsa.params.lookupResidue(comp)) |rdef|
            (zgbsa.params.lookupFoldedHeavyCharge(rdef, aname) orelse 0.0)
        else
            0.0;
    }

    var res = zgbsa.obc2.evaluate(allocator, dv.x, dv.y, dv.z, charges, radii, scales, .{
        .compute_sasa = false,
        .want_forces = false,
        .device = device,
    }, null) catch return null;
    defer res.deinit();

    const born = try allocator.dupe(f64, res.born_radii);
    errdefer allocator.free(born);

    // Self-desolvation penalty per atom when buried from rho_i -> R_i:
    //   dG_self_i = +0.5 * k_e * q_i^2 * (1/eps_in - 1/eps_out) * (1/rho_i - 1/R_i) >= 0 (kcal/mol)
    const desolv = try allocator.alloc(f64, n);
    errdefer allocator.free(desolv);
    const pref = 0.5 * zgbsa.obc2.COULOMB_KCAL_MOL_A * (1.0 / 1.0 - 1.0 / 78.5);
    for (0..n) |i| {
        const rho_i = @max(radii[i] - zgbsa.obc2.OBC2_OFFSET, 0.1);
        const r_b = @max(born[i], rho_i);
        const pen = pref * charges[i] * charges[i] * ((1.0 / rho_i) - (1.0 / r_b));
        desolv[i] = @max(0.0, pen);
    }

    // Per-residue mean Born radius Z-score for FGW cloud attachment.
    const n_res = res_map.residueCount();
    const res_born_z = try allocator.alloc(f64, n_res);
    errdefer allocator.free(res_born_z);
    @memset(res_born_z, 0.0);

    const b_all = shape_curv.computeValueZScoreAndRank(born, 0.0);
    if (n_res > 0 and b_all.protein_std > 1e-9) {
        const r_sum = try allocator.alloc(f64, n_res);
        defer allocator.free(r_sum);
        const r_cnt = try allocator.alloc(u32, n_res);
        defer allocator.free(r_cnt);
        @memset(r_sum, 0.0);
        @memset(r_cnt, 0);
        for (0..n) |ai| {
            if (ai < res_map.residue_of_atom.len) {
                const ri = res_map.residue_of_atom[ai];
                if (ri < n_res) {
                    r_sum[ri] += born[ai];
                    r_cnt[ri] += 1;
                }
            }
        }
        for (0..n_res) |ri| {
            if (r_cnt[ri] > 0) {
                const rm = r_sum[ri] / @as(f64, @floatFromInt(r_cnt[ri]));
                res_born_z[ri] = (rm - b_all.protein_mean) / b_all.protein_std;
            }
        }
    }

    return .{
        .allocator = allocator,
        .born_radii = born,
        .desolv_strain = desolv,
        .res_born_z = res_born_z,
        .e_gb = res.e_gb,
        .e_coul = res.e_coul,
    };
}

fn elementSymbol(z: u8) []const u8 {
    return switch (z) {
        1 => "H",
        6 => "C",
        7 => "N",
        8 => "O",
        9 => "F",
        15 => "P",
        16 => "S",
        17 => "CL",
        26 => "FE",
        30 => "ZN",
        35 => "BR",
        53 => "I",
        else => "C",
    };
}

fn computePkaCache(allocator: Allocator, s: *const Structure) !?PkaCache {
    if (!build_options.propka) return null;
    const zpropka = @import("zpropka");

    // Serialize strictly protein amino-acid residues (exclude HETATM ligands, waters,
    // UNK, and RNA/DNA polymers so PROPKA never misclassifies nucleic-acid chains as
    // giant HETATM ligands).
    const keep = try allocator.alloc(bool, s.residueCount());
    defer allocator.free(keep);
    var n_kept: usize = 0;
    for (0..s.residueCount()) |r| {
        const comp = s.resCompId(r);
        const ok = !s.res_is_hetatm[r] and
            structure_mod.isStandardAminoAcid(comp) and
            !std.ascii.eqlIgnoreCase(comp, "UNK");
        keep[r] = ok;
        if (ok) n_kept += 1;
    }
    if (n_kept == 0 or n_kept > 3000) return null;
    var rec_only = try s.sliceResidues(allocator, keep);
    defer rec_only.deinit();

    // Guard against unphysical steric-collision cliques (e.g. overlapping symmetry
    // copies or corrupted coordinates where an atom has >= 6 heavy-atom neighbors
    // within 1.95 A): PROPKA's distance-based bond perception + recursive ring DFS
    // (`identifyRing`, depth 10) becomes exponential on such cliques, and pKa values
    // on colliding coordinates are physically meaningless.
    {
        var heavy_coords: std.ArrayList([3]f64) = .empty;
        defer heavy_coords.deinit(allocator);
        try heavy_coords.ensureTotalCapacity(allocator, rec_only.atomCount());
        for (0..rec_only.atomCount()) |ai| {
            if (structure_mod.isHydrogenElement(rec_only.atomElement(ai))) continue;
            heavy_coords.appendAssumeCapacity(.{ rec_only.x[ai], rec_only.y[ai], rec_only.z[ai] });
        }
        if (heavy_coords.items.len >= 6) {
            var grid_opt = try commons.spatial.Grid.init(allocator, heavy_coords.items, 1.95);
            defer if (grid_opt) |*g| g.deinit(allocator);
            const r2: f64 = 1.95 * 1.95;
            if (grid_opt) |*g| {
                for (heavy_coords.items, 0..) |p, idx| {
                    var deg: u32 = 0;
                    if (g.neighbors(p)) |nit_val| {
                        var nit = nit_val;
                        while (nit.next()) |j| {
                            if (j == idx) continue;
                            const q = heavy_coords.items[j];
                            const dx = p[0] - q[0];
                            const dy = p[1] - q[1];
                            const dz = p[2] - q[2];
                            if (dx * dx + dy * dy + dz * dz <= r2) {
                                deg += 1;
                                if (deg >= 6) return null;
                            }
                        }
                    }
                }
            }
        }
    }

    // Bijectively remap distinct multi-character chain IDs (e.g. `AA`, `AB`, `A_2`)
    // to unique single-character PDB chain IDs so fixed-column PDB serialization
    // never merges distinct chains onto the same chain letter.
    const pdb_chain_alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
    var orig_chains: [62][8]u8 = undefined;
    var n_chains_mapped: usize = 0;
    var rev_map: [256]u8 = @splat(255);

    const res_chain_chars = try allocator.alloc(u8, rec_only.residueCount());
    defer allocator.free(res_chain_chars);

    for (0..rec_only.residueCount()) |r| {
        const sc = shortChain(rec_only.resAuthChainId(r));
        var found: ?usize = null;
        for (0..n_chains_mapped) |ci| {
            if (std.mem.eql(u8, &orig_chains[ci], &sc)) {
                found = ci;
                break;
            }
        }
        const idx = found orelse blk: {
            if (n_chains_mapped >= pdb_chain_alphabet.len) return null;
            const ni = n_chains_mapped;
            orig_chains[ni] = sc;
            rev_map[pdb_chain_alphabet[ni]] = @intCast(ni);
            n_chains_mapped += 1;
            break :blk ni;
        };
        res_chain_chars[r] = pdb_chain_alphabet[idx];
    }

    const pdb_bytes = try rec_only.toPdbBytesWithChainMap(allocator, res_chain_chars);
    defer allocator.free(pdb_bytes);

    var pred = zpropka.api.predictPdb(allocator, pdb_bytes, "inmem", .{}) catch return null;
    defer pred.deinit();

    var list: std.ArrayList(PkaEntry) = .empty;
    errdefer list.deinit(allocator);
    for (pred.groups) |g| {
        if (g.ligand) continue;
        var rt_buf: [4]u8 = @splat(0);
        const rt_len = @min(g.residue_type.len, 4);
        @memcpy(rt_buf[0..rt_len], g.residue_type[0..rt_len]);
        const ic: u8 = if (g.icode.len > 0) g.icode[0] else 0;
        const orig_ch: [8]u8 = if (g.chain_id.len > 0 and rev_map[g.chain_id[0]] < n_chains_mapped)
            orig_chains[rev_map[g.chain_id[0]]]
        else
            shortChain(g.chain_id);
        try list.append(allocator, .{
            .chain = orig_ch,
            .res_num = @intCast(g.res_num),
            .ins_code = ic,
            .res_type = rt_buf,
            .pka = g.pka,
            .model_pka = g.model_pka,
            .desolvation = g.desolvation,
        });
    }
    return .{
        .allocator = allocator,
        .entries = try list.toOwnedSlice(allocator),
    };
}

fn computeThreeDiCache(
    allocator: Allocator,
    s: *const Structure,
    weights: *const z3di.model_params.EncoderWeights,
) !ThreeDiCache {
    const n_res = s.residueCount();
    const states = try allocator.alloc(u8, n_res);
    errdefer allocator.free(states);
    @memset(states, 255);

    var ca_buf: std.ArrayList(z3di.encoder.Vec3) = .empty;
    defer ca_buf.deinit(allocator);
    var n_buf: std.ArrayList(z3di.encoder.Vec3) = .empty;
    defer n_buf.deinit(allocator);
    var c_buf: std.ArrayList(z3di.encoder.Vec3) = .empty;
    defer c_buf.deinit(allocator);
    var cb_buf: std.ArrayList(z3di.encoder.Vec3) = .empty;
    defer cb_buf.deinit(allocator);
    var r_idx_buf: std.ArrayList(u32) = .empty;
    defer r_idx_buf.deinit(allocator);

    for (0..s.chainCount()) |ci| {
        if (!s.chain_is_polymer[ci]) continue;
        ca_buf.clearRetainingCapacity();
        n_buf.clearRetainingCapacity();
        c_buf.clearRetainingCapacity();
        cb_buf.clearRetainingCapacity();
        r_idx_buf.clearRetainingCapacity();

        const r_start = s.chain_res_start[ci];
        const r_end = s.chain_res_end[ci];
        var r = r_start;
        while (r < r_end) : (r += 1) {
            if (!s.res_is_protein[r]) continue;
            const toV3 = struct {
                inline fn apply(st: *const Structure, idx: u32) z3di.encoder.Vec3 {
                    if (idx == Structure.null_atom) return z3di.encoder.Vec3.nan;
                    return .{ .x = st.x[idx], .y = st.y[idx], .z = st.z[idx] };
                }
            }.apply;
            try ca_buf.append(allocator, toV3(s, s.res_ca[r]));
            try n_buf.append(allocator, toV3(s, s.res_n[r]));
            try c_buf.append(allocator, toV3(s, s.res_c[r]));
            try cb_buf.append(allocator, toV3(s, s.res_cb[r]));
            try r_idx_buf.append(allocator, r);
        }

        if (ca_buf.items.len < 3) continue;
        var enc = try z3di.encoder.encodeChain(
            allocator,
            ca_buf.items,
            n_buf.items,
            c_buf.items,
            cb_buf.items,
            null,
            weights,
            .{},
        );
        defer enc.deinit(allocator);

        for (r_idx_buf.items, enc.states, enc.valid_mask) |ri, st, ok| {
            if (ok and st < 20) states[ri] = st;
        }
    }

    return .{
        .allocator = allocator,
        .res_state = states,
    };
}

// ===== Uncut Full-Receptor NMA Hub (for Unified Local-Shell Execution) =====

/// Holds a lightweight full-receptor `ProteinProfileContext` with ONLY global ENM NMA
/// enabled (`sas_points_per_atom = 1`, no topo/tunnels/sasrank/inflate) so local-shell
/// profiling (`--local-shell <R>`) gets bit-exact uncut-complex NMA metrics (MSF, k_i,
/// Binding Leverage, Fast-DPA, PRS E_i/S_j, LRT, and full-protein Z-scores/ranks)
/// computed ONCE per receptor and reused across all binding events on that receptor.
pub const UncutNmaHub = struct {
    allocator: Allocator,
    views: pocket_view.PocketViews,
    region_ctx: region_mod.ProteinProfileContext,
    n_protein_res: i32,

    pub fn init(allocator: Allocator, s: *const Structure, opts: ProfileOptions) !UncutNmaHub {
        var views = try pocket_view.PocketViews.fromStructure(allocator, s, .{});
        errdefer views.deinit();
        const dv = views.detectionView();
        var region_ctx = try region_mod.ProteinProfileContext.init(allocator, dv, dv, .{
            .enable_topo = false,
            .enable_tunnels = false,
            .enable_nma = true,
            .enable_sasrank = false,
            .enable_inflate = false,
            .sas_points_per_atom = 1,
            .device = opts.nma_device,
            .n_threads = @max(1, opts.n_threads),
        });
        errdefer region_ctx.deinit();
        return .{
            .allocator = allocator,
            .views = views,
            .region_ctx = region_ctx,
            .n_protein_res = @intCast(region_ctx.n_protein_res),
        };
    }

    pub fn deinit(self: *UncutNmaHub) void {
        self.region_ctx.deinit();
        self.views.deinit();
        self.* = undefined;
    }

    pub fn applyNma(
        self: *const UncutNmaHub,
        allocator: Allocator,
        target: region_mod.RegionTarget,
        out: *SevenAxisProfile,
    ) !void {
        var rp = try region_mod.profileRegion(allocator, &self.region_ctx, target);
        defer rp.deinit();
        if (rp.nma.computed) {
            out.nma_computed = true;
            out.force_constant_mean = rp.nma.force_constant_mean;
            out.force_constant_z = rp.nma.force_constant_z;
            out.force_constant_rank = rp.nma.force_constant_rank;
            out.rigidity_cv = rp.nma.rigidity_cv;
            out.binding_leverage_unit = rp.nma.binding_leverage_unit;
            out.binding_leverage_thermal = rp.nma.binding_leverage_thermal;
            out.binding_leverage_z = rp.nma.binding_leverage_z;
            out.binding_leverage_rank = rp.nma.binding_leverage_rank;
            out.fast_dpa_entropy = rp.nma.fast_dpa_entropy;
            out.fast_dpa_z = rp.nma.fast_dpa_z;
            out.fast_dpa_rank = rp.nma.fast_dpa_rank;
            out.prs_effectiveness_mean = rp.nma.prs_effectiveness_mean;
            out.prs_effectiveness_z = rp.nma.prs_effectiveness_z;
            out.prs_effectiveness_rank = rp.nma.prs_effectiveness_rank;
            out.prs_sensitivity_mean = rp.nma.prs_sensitivity_mean;
            out.prs_sensitivity_z = rp.nma.prs_sensitivity_z;
            out.prs_sensitivity_rank = rp.nma.prs_sensitivity_rank;
            out.msf_mean = rp.nma.msf_mean;
            out.msf_z = rp.nma.msf_z;
            out.msf_rank = rp.nma.msf_rank;
            out.lrt_chi_open = rp.nma.lrt_chi_open;
            out.lrt_coop_ratio = rp.nma.lrt_coop_ratio;
            out.lrt_local_strain_ratio = rp.nma.lrt_local_strain_ratio;
        }
    }
};

// ===== Ligand & Residue Input Loaders =====

/// Rich bound-ligand representation feeding Layer 1 anchoring, Layer 2 interaction,
/// and Layer 3 `zchem` physicochemical & 3D shape descriptors.
pub const LigandData = struct {
    allocator: Allocator,
    comp_id: []u8 = &.{},
    coords: [][3]f64 = &.{},
    atomic_nums: []u8 = &.{},
    /// Optional pre-parsed `zchem.Mol` (populated when loaded from `.sdf`/`.mol`).
    mol: ?zchem.Mol = null,
    /// Residue indices in the source complex `Structure` belonging to this ligand
    /// (used to exclude polymer/peptide ligands from the receptor and skip self-contacts).
    source_res_indices: []u32 = &.{},
    /// True if any residue of this ligand is a non-HETATM polymer residue (e.g. peptide/nucleic).
    is_polymer_ligand: bool = false,

    pub fn deinit(self: *LigandData) void {
        if (self.comp_id.len > 0) self.allocator.free(self.comp_id);
        if (self.coords.len > 0) self.allocator.free(self.coords);
        if (self.atomic_nums.len > 0) self.allocator.free(self.atomic_nums);
        if (self.mol) |*m| m.deinit();
        if (self.source_res_indices.len > 0) self.allocator.free(self.source_res_indices);
        self.* = undefined;
    }
};

fn parseAtomicNumber(elem: []const u8, atom_name: []const u8) u8 {
    const raw = std.mem.trim(u8, elem, " ");
    const sym_src = if (raw.len > 0) raw else commons.io.pdb.inferElementFromAtomName(atom_name);
    if (sym_src.len == 0) return 6;
    if (sym_src.len == 1 and (sym_src[0] == 'D' or sym_src[0] == 'd')) return 1;
    var buf: [2]u8 = undefined;
    const len = @min(sym_src.len, 2);
    buf[0] = std.ascii.toUpper(sym_src[0]);
    if (len == 2) buf[1] = std.ascii.toLower(sym_src[1]);
    return zchem.element.fromSymbol(buf[0..len]) orelse 6;
}

/// Extract heavy-atom 3D coordinates, elements, comp_id, and residue indices of a
/// specific ligand `(chain, resseq)` from a parsed complex `Structure`.
pub fn extractLigandDataFromStructure(
    allocator: Allocator,
    s: *const Structure,
    chain: []const u8,
    resseq: i32,
) !LigandData {
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    var z_nums: std.ArrayList(u8) = .empty;
    errdefer z_nums.deinit(allocator);
    var res_indices: std.ArrayList(u32) = .empty;
    errdefer res_indices.deinit(allocator);
    var comp_id: []const u8 = "";
    var is_poly = false;

    for (0..s.residueCount()) |r| {
        const ch_match = std.mem.eql(u8, s.resAuthChainId(r), chain) or
            std.mem.eql(u8, s.resLabelChainId(r), chain);
        if (!ch_match) continue;
        const seq_match = (s.resAuthSeqId(r) == resseq) or
            (s.resLabelSeqId(r) != Structure.null_seq_id and s.resLabelSeqId(r) == resseq);
        if (!seq_match) continue;
        if (comp_id.len == 0) comp_id = s.resCompId(r);
        if (!s.res_is_hetatm[r]) is_poly = true;
        try res_indices.append(allocator, @intCast(r));
        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
            try coords.append(allocator, .{ s.x[ai], s.y[ai], s.z[ai] });
            try z_nums.append(allocator, parseAtomicNumber(s.atomElement(ai), s.atomName(ai)));
        }
    }
    return .{
        .allocator = allocator,
        .comp_id = try allocator.dupe(u8, comp_id),
        .coords = try coords.toOwnedSlice(allocator),
        .atomic_nums = try z_nums.toOwnedSlice(allocator),
        .source_res_indices = try res_indices.toOwnedSlice(allocator),
        .is_polymer_ligand = is_poly,
    };
}

/// Extract heavy-atom ligand data by `label_asym_id` (with `auth_asym_id` fallback),
/// optional `comp_id` filter, and optional `centroid_hint` disambiguation (used by
/// `--ligand-asym` and direct `zbiokit catalog` `events.jsonl` ingestion).
pub fn extractLigandDataByAsym(
    allocator: Allocator,
    s: *const Structure,
    asym_id: []const u8,
    comp_id_opt: ?[]const u8,
    centroid_hint: ?[3]f64,
) !LigandData {
    // 1. Collect candidate residues matching label_asym_id first (exact in mmCIF/bcif),
    //    falling back to auth_asym_id if no label_asym_id matches.
    var cands: std.ArrayList(u32) = .empty;
    defer cands.deinit(allocator);

    for (0..s.residueCount()) |r| {
        if (structure_mod.isWater(s.resCompId(r))) continue;
        if (std.mem.eql(u8, s.resLabelChainId(r), asym_id)) {
            try cands.append(allocator, @intCast(r));
        }
    }
    var used_auth_fallback = false;
    if (cands.items.len == 0) {
        used_auth_fallback = true;
        for (0..s.residueCount()) |r| {
            if (structure_mod.isWater(s.resCompId(r))) continue;
            if (std.mem.eql(u8, s.resAuthChainId(r), asym_id)) {
                try cands.append(allocator, @intCast(r));
            }
        }
    }
    if (cands.items.len == 0) {
        return .{
            .allocator = allocator,
            .comp_id = if (comp_id_opt) |c| try allocator.dupe(u8, c) else &.{},
        };
    }

    // If multiple residues matched on a shared chain (e.g. legacy PDB auth chain mixing
    // protein + HETATM, or multiple distinct HETATMs), filter by comp_id when present.
    var selected: std.ArrayList(u32) = .empty;
    defer selected.deinit(allocator);

    var has_poly = false;
    var has_het = false;
    for (cands.items) |r| {
        if (s.res_is_hetatm[r]) has_het = true else has_poly = true;
    }

    const filter_by_comp = blk: {
        const cid = comp_id_opt orelse break :blk false;
        if (cid.len == 0) break :blk false;
        if (used_auth_fallback or (has_poly and has_het)) break :blk true;
        // If all residues on this asym are HETATM and have mixed comp_ids, filter by comp_id
        // unless it's a branched glycan where the subunit has heterogeneous sugars.
        if (has_het and cands.items.len > 1) {
            var any_match = false;
            var all_same = true;
            for (cands.items) |r| {
                if (std.ascii.eqlIgnoreCase(s.resCompId(r), cid)) any_match = true else all_same = false;
            }
            if (any_match and !all_same and centroid_hint != null) break :blk true;
        }
        break :blk false;
    };

    if (filter_by_comp) {
        const cid = comp_id_opt.?;
        for (cands.items) |r| {
            if (std.ascii.eqlIgnoreCase(s.resCompId(r), cid)) {
                try selected.append(allocator, r);
            }
        }
    }
    if (selected.items.len == 0) {
        try selected.appendSlice(allocator, cands.items);
    }

    // If multiple separate single-residue HETATM copies matched (e.g. two GOLs on same chain)
    // and centroid_hint is provided, pick the single residue closest to centroid_hint.
    if (selected.items.len > 1 and has_het and !has_poly) {
        if (centroid_hint) |hint| {
            // Check if all residues share the exact same comp_id (repeated small-mol copies)
            // vs connected glycan residues within 5 A of each other.
            var same_comp = true;
            const first_comp = s.resCompId(selected.items[0]);
            for (selected.items[1..]) |r| {
                if (!std.ascii.eqlIgnoreCase(s.resCompId(r), first_comp)) {
                    same_comp = false;
                    break;
                }
            }
            // Compute overall centroid vs single-residue best match
            var all_sum = [3]f64{ 0, 0, 0 };
            var all_cnt: usize = 0;
            var best_r: u32 = selected.items[0];
            var best_d2: f64 = math.inf(f64);
            for (selected.items) |r| {
                var rsum = [3]f64{ 0, 0, 0 };
                var rcnt: usize = 0;
                var ai = s.res_atom_start[r];
                while (ai < s.res_atom_end[r]) : (ai += 1) {
                    if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
                    rsum[0] += s.x[ai];
                    rsum[1] += s.y[ai];
                    rsum[2] += s.z[ai];
                    rcnt += 1;
                    all_sum[0] += s.x[ai];
                    all_sum[1] += s.y[ai];
                    all_sum[2] += s.z[ai];
                    all_cnt += 1;
                }
                if (rcnt > 0) {
                    const inv = 1.0 / @as(f64, @floatFromInt(rcnt));
                    const dx = rsum[0] * inv - hint[0];
                    const dy = rsum[1] * inv - hint[1];
                    const dz = rsum[2] * inv - hint[2];
                    const d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_r = r;
                    }
                }
            }
            var all_d2: f64 = math.inf(f64);
            if (all_cnt > 0) {
                const inv = 1.0 / @as(f64, @floatFromInt(all_cnt));
                const dx = all_sum[0] * inv - hint[0];
                const dy = all_sum[1] * inv - hint[1];
                const dz = all_sum[2] * inv - hint[2];
                all_d2 = dx * dx + dy * dy + dz * dz;
            }
            if (same_comp and best_d2 < all_d2 and best_d2 < 4.0) {
                selected.clearRetainingCapacity();
                try selected.append(allocator, best_r);
            }
        }
    }

    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    var z_nums: std.ArrayList(u8) = .empty;
    errdefer z_nums.deinit(allocator);
    var res_indices: std.ArrayList(u32) = .empty;
    errdefer res_indices.deinit(allocator);
    var comp_id: []const u8 = comp_id_opt orelse "";
    var is_poly = false;

    for (selected.items) |r| {
        if (comp_id.len == 0) comp_id = s.resCompId(r);
        if (!s.res_is_hetatm[r]) is_poly = true;
        try res_indices.append(allocator, r);
        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
            try coords.append(allocator, .{ s.x[ai], s.y[ai], s.z[ai] });
            try z_nums.append(allocator, parseAtomicNumber(s.atomElement(ai), s.atomName(ai)));
        }
    }

    return .{
        .allocator = allocator,
        .comp_id = try allocator.dupe(u8, comp_id),
        .coords = try coords.toOwnedSlice(allocator),
        .atomic_nums = try z_nums.toOwnedSlice(allocator),
        .source_res_indices = try res_indices.toOwnedSlice(allocator),
        .is_polymer_ligand = is_poly,
    };
}

/// Extract heavy-atom 3D coordinates of a specific ligand `(chain, resseq)` from a parsed complex `Structure`.
pub fn extractLigandFromStructure(
    allocator: Allocator,
    s: *const Structure,
    chain: []const u8,
    resseq: i32,
) ![][3]f64 {
    var ld = try extractLigandDataFromStructure(allocator, s, chain, resseq);
    defer {
        if (ld.comp_id.len > 0) allocator.free(ld.comp_id);
        if (ld.atomic_nums.len > 0) allocator.free(ld.atomic_nums);
        if (ld.mol) |*m| m.deinit();
        if (ld.source_res_indices.len > 0) allocator.free(ld.source_res_indices);
    }
    return ld.coords;
}

/// Load rich ligand data (coordinates, elements, optional parsed `zchem.Mol`) from an
/// external ligand file (`.sdf`, `.mol`, `.cif`, `.pdb`, `.bcif`).
pub fn loadLigandDataFile(allocator: Allocator, io: std.Io, path: []const u8) !LigandData {
    const base = commons.io.compress.stripExtension(path);
    if (std.ascii.endsWithIgnoreCase(base, ".sdf") or std.ascii.endsWithIgnoreCase(base, ".mol")) {
        const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, 64 * 1024 * 1024);
        defer allocator.free(raw);
        if (zchem.parseMolfile(allocator, raw, .{ .sanitize = true, .remove_hs = true, .lenient = true })) |mol_val| {
            var m = mol_val;
            errdefer m.deinit();
            if (m.coords) |mc| {
                const n = m.numAtoms();
                var coords = try allocator.alloc([3]f64, n);
                errdefer allocator.free(coords);
                var z_nums = try allocator.alloc(u8, n);
                errdefer allocator.free(z_nums);
                for (0..n) |i| {
                    coords[i] = mc[i];
                    z_nums[i] = m.atoms.items[i].atomic_num;
                }
                const stem = std.fs.path.stem(base);
                return .{
                    .allocator = allocator,
                    .comp_id = try allocator.dupe(u8, stem),
                    .coords = coords,
                    .atomic_nums = z_nums,
                    .mol = m,
                };
            }
            m.deinit();
        } else |_| {}
        const coords = try parseSdfHeavyCoords(allocator, raw);
        errdefer allocator.free(coords);
        const z_nums = try allocator.alloc(u8, coords.len);
        @memset(z_nums, 6);
        return .{
            .allocator = allocator,
            .comp_id = try allocator.dupe(u8, std.fs.path.stem(base)),
            .coords = coords,
            .atomic_nums = z_nums,
        };
    }

    var lig_s = try structure_mod.parseFile(allocator, io, path, .{ .include_hetatm = true, .skip_water = true });
    defer lig_s.deinit();
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    var z_nums: std.ArrayList(u8) = .empty;
    errdefer z_nums.deinit(allocator);
    const comp = if (lig_s.residueCount() > 0) lig_s.resCompId(0) else std.fs.path.stem(base);
    for (0..lig_s.atomCount()) |i| {
        if (structure_mod.isHydrogenElement(lig_s.atomElement(i))) continue;
        try coords.append(allocator, .{ lig_s.x[i], lig_s.y[i], lig_s.z[i] });
        try z_nums.append(allocator, parseAtomicNumber(lig_s.atomElement(i), lig_s.atomName(i)));
    }
    return .{
        .allocator = allocator,
        .comp_id = try allocator.dupe(u8, comp),
        .coords = try coords.toOwnedSlice(allocator),
        .atomic_nums = try z_nums.toOwnedSlice(allocator),
    };
}

/// Load heavy-atom 3D coordinates from an external ligand file (`.sdf`, `.mol`, `.cif`, `.pdb`, `.bcif`).
pub fn loadLigandFile(allocator: Allocator, io: std.Io, path: []const u8) ![][3]f64 {
    var ld = try loadLigandDataFile(allocator, io, path);
    defer {
        if (ld.comp_id.len > 0) allocator.free(ld.comp_id);
        if (ld.atomic_nums.len > 0) allocator.free(ld.atomic_nums);
        if (ld.mol) |*m| m.deinit();
        if (ld.source_res_indices.len > 0) allocator.free(ld.source_res_indices);
    }
    return ld.coords;
}

// ===== Layer 3: Bound Ligand Perception & Descriptors via `zchem` =====

inline fn vec3Sub(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
inline fn vec3Dot(a: [3]f64, b: [3]f64) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline fn vec3Cross(a: [3]f64, b: [3]f64) [3]f64 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
inline fn vec3Norm(a: [3]f64) f64 {
    return @sqrt(vec3Dot(a, a));
}
inline fn vec3Dist(a: [3]f64, b: [3]f64) f64 {
    return vec3Norm(vec3Sub(a, b));
}
inline fn vec3DistSq(a: [3]f64, b: [3]f64) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

fn bondAngleDeg(a: [3]f64, center: [3]f64, b: [3]f64) f64 {
    const u = vec3Sub(a, center);
    const v = vec3Sub(b, center);
    const nu = vec3Norm(u);
    const nv = vec3Norm(v);
    if (nu < 1e-8 or nv < 1e-8) return 0.0;
    const c = math.clamp(vec3Dot(u, v) / (nu * nv), -1.0, 1.0);
    return math.acos(c) * (180.0 / math.pi);
}

fn maxOrganicValence(z: u8) u8 {
    return switch (z) {
        6 => 4,
        7 => 3,
        8 => 2,
        15 => 5,
        16 => 6,
        9, 17, 35, 53 => 1,
        5 => 3,
        else => 4,
    };
}

/// Perceive a sanitized `zchem.Mol` from 3D heavy-atom coordinates and atomic numbers.
/// Uses `zchem.determine_bonds.connect` for covalent connectivity, perceives planar
/// 5/6-membered aromatic rings and exocyclic/acyclic multiple bonds from 3D geometry
/// (bond lengths, angles, Newell ring planarity), and builds a sanitized `zchem.Mol`.
fn perceiveLigandMol(allocator: Allocator, lig: *const LigandData) !?zchem.Mol {
    if (lig.mol) |*existing| {
        return try existing.clone(allocator);
    }
    const n = lig.coords.len;
    if (n == 0 or lig.atomic_nums.len != n) return null;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const aa = arena_state.allocator();

    const z = lig.atomic_nums;
    const coords = lig.coords;

    // 1. Perceive covalent heavy-atom connectivity via zchem.
    const raw_pairs = try zchem.determine_bonds.connect(aa, z, coords, .{});

    // Separate organic bonds from metal coordination bonds so transition metals (e.g. HEM Fe)
    // do not corrupt organic pyrrole/carboxylate valences during sanitization.
    var pairs: std.ArrayList(zchem.determine_bonds.Pair) = .empty;
    for (raw_pairs) |pr| {
        if (zchem.element.isMetal(z[pr[0]]) or zchem.element.isMetal(z[pr[1]])) continue;
        try pairs.append(aa, pr);
    }
    const m_bonds = pairs.items.len;

    const specs = try aa.alloc(zchem.AtomSpec, n);
    for (0..n) |i| specs[i] = .{ .atomic_num = z[i], .formal_charge = 0 };
    // Monoatomic halide ions (F-, Cl-, Br-, I-) in crystal structures carry -1 charge (not HF/HCl).
    if (n == 1 and (z[0] == 9 or z[0] == 17 or z[0] == 35 or z[0] == 53)) {
        specs[0].formal_charge = -1;
    }

    if (m_bonds == 0) {
        const m = zchem.buildMol(allocator, specs, &.{}, .{
            .coords = coords,
            .hydrogens = .implicit,
            .sanitize = true,
            .remove_hs = true,
            .lenient = true,
        }) catch return null;
        return m;
    }

    // Build adjacency list and initial single-bond graph to extract SSSR rings via zchem.
    const adj = try aa.alloc(std.ArrayList(u32), n);
    @memset(adj, .empty);
    const bond_adj = try aa.alloc(std.ArrayList(usize), n);
    @memset(bond_adj, .empty);
    const bond_dists = try aa.alloc(f64, m_bonds);
    for (pairs.items, 0..) |pr, bi| {
        try adj[pr[0]].append(aa, pr[1]);
        try adj[pr[1]].append(aa, pr[0]);
        try bond_adj[pr[0]].append(aa, bi);
        try bond_adj[pr[1]].append(aa, bi);
        bond_dists[bi] = vec3Dist(coords[pr[0]], coords[pr[1]]);
    }

    const bare_bonds = try aa.alloc(zchem.BondSpec, m_bonds);
    for (pairs.items, 0..) |pr, bi| {
        bare_bonds[bi] = .{ .begin = pr[0], .end = pr[1], .order = .single };
    }

    var bare_mol = zchem.buildMol(aa, specs, bare_bonds, .{
        .coords = coords,
        .hydrogens = .implicit,
        .sanitize = false,
        .remove_hs = false,
    }) catch return null;
    const rinfo = bare_mol.ringInfo() catch return null;

    // 2. Perceive terminal oxo double bonds (C=O, COO-, S=O, P=O, N=O).
    const orders = try aa.alloc(zchem.mol.BondOrder, m_bonds);
    @memset(orders, .single);
    const used_val = try aa.alloc(u8, n);
    for (0..n) |i| used_val[i] = @intCast(@min(adj[i].items.len, 255));
    const has_exo_oxo = try aa.alloc(bool, n);
    @memset(has_exo_oxo, false);

    for (0..n) |u| {
        const zu = z[u];
        if (zu != 6 and zu != 16 and zu != 15 and zu != 7) continue;
        var term_o_bonds: [4]usize = undefined;
        var term_o_atoms: [4]u32 = undefined;
        var n_to: usize = 0;
        for (bond_adj[u].items) |bi| {
            const v = if (pairs.items[bi][0] == u) pairs.items[bi][1] else pairs.items[bi][0];
            if (z[v] == 8 and adj[v].items.len == 1 and n_to < 4) {
                term_o_bonds[n_to] = bi;
                term_o_atoms[n_to] = v;
                n_to += 1;
            }
        }
        if (n_to == 0) continue;

        // Sort terminal oxygens shortest-first.
        for (0..n_to) |a| {
            for (a + 1..n_to) |b| {
                if (bond_dists[term_o_bonds[b]] < bond_dists[term_o_bonds[a]]) {
                    std.mem.swap(usize, &term_o_bonds[a], &term_o_bonds[b]);
                    std.mem.swap(u32, &term_o_atoms[a], &term_o_atoms[b]);
                }
            }
        }

        if (zu == 6) {
            if (n_to >= 2 and bond_dists[term_o_bonds[0]] <= 1.32 and bond_dists[term_o_bonds[1]] <= 1.32) {
                // Carboxylate COO-
                if (used_val[u] + 1 <= maxOrganicValence(6)) {
                    orders[term_o_bonds[0]] = .double;
                    used_val[u] += 1;
                    used_val[term_o_atoms[0]] += 1;
                    specs[term_o_atoms[1]].formal_charge = -1;
                    has_exo_oxo[u] = true;
                }
            } else if (bond_dists[term_o_bonds[0]] <= 1.30) {
                if (used_val[u] + 1 <= maxOrganicValence(6)) {
                    orders[term_o_bonds[0]] = .double;
                    used_val[u] += 1;
                    used_val[term_o_atoms[0]] += 1;
                    has_exo_oxo[u] = true;
                }
            }
        } else if (zu == 16) {
            // Sulfonamide / sulfone / sulfoxide: up to 2 S=O bonds (<= 1.52 A).
            var made: usize = 0;
            for (0..n_to) |k| {
                if (made < 2 and bond_dists[term_o_bonds[k]] <= 1.52 and used_val[u] + 1 <= maxOrganicValence(16)) {
                    orders[term_o_bonds[k]] = .double;
                    used_val[u] += 1;
                    used_val[term_o_atoms[k]] += 1;
                    has_exo_oxo[u] = true;
                    made += 1;
                } else if (n_to >= 3 and bond_dists[term_o_bonds[k]] <= 1.54) {
                    specs[term_o_atoms[k]].formal_charge = -1;
                }
            }
        } else if (zu == 15) {
            // Phosphate / phosphonate: 1 P=O (<= 1.54 A), remaining short O as O-.
            if (bond_dists[term_o_bonds[0]] <= 1.54 and used_val[u] + 1 <= maxOrganicValence(15)) {
                orders[term_o_bonds[0]] = .double;
                used_val[u] += 1;
                used_val[term_o_atoms[0]] += 1;
                has_exo_oxo[u] = true;
            }
            for (1..n_to) |k| {
                if (bond_dists[term_o_bonds[k]] <= 1.55) {
                    specs[term_o_atoms[k]].formal_charge = -1;
                }
            }
        } else if (zu == 7) {
            // Nitro (-NO2) or N-oxide
            if (n_to >= 2 and bond_dists[term_o_bonds[0]] <= 1.30 and bond_dists[term_o_bonds[1]] <= 1.30) {
                orders[term_o_bonds[0]] = .double;
                specs[u].formal_charge = 1;
                specs[term_o_atoms[1]].formal_charge = -1;
                used_val[u] += 1;
                used_val[term_o_atoms[0]] += 1;
                has_exo_oxo[u] = true;
            }
        }
    }

    // 3. Perceive planar 5- and 6-membered aromatic rings.
    const in_arom_ring = try aa.alloc(bool, m_bonds);
    @memset(in_arom_ring, false);
    const atom_in_arom = try aa.alloc(bool, n);
    @memset(atom_in_arom, false);

    for (rinfo.atom_rings, rinfo.bond_rings) |aring, bring| {
        const rlen = aring.len;
        if (rlen != 5 and rlen != 6) continue;

        // Allowed aromatic elements: C, N, O, S.
        var elem_ok = true;
        var has_sp3 = false;
        for (aring) |u| {
            if (z[u] != 6 and z[u] != 7 and z[u] != 8 and z[u] != 16) {
                elem_ok = false;
                break;
            }
            if (z[u] == 6 and adj[u].items.len >= 4) {
                has_sp3 = true;
                break;
            }
            // 5-membered lactam/isoindolinone carbonyl ring (e.g. lenalidomide) is not aromatic.
            if (rlen == 5 and has_exo_oxo[u]) {
                has_sp3 = true;
                break;
            }
        }
        if (!elem_ok or has_sp3) continue;

        // Newell plane normal & centroid for ring planarity check.
        var cen = [3]f64{ 0, 0, 0 };
        for (aring) |u| {
            cen[0] += coords[u][0];
            cen[1] += coords[u][1];
            cen[2] += coords[u][2];
        }
        const inv_r = 1.0 / @as(f64, @floatFromInt(rlen));
        cen = .{ cen[0] * inv_r, cen[1] * inv_r, cen[2] * inv_r };
        var nrm = [3]f64{ 0, 0, 0 };
        for (0..rlen) |k| {
            const p0 = vec3Sub(coords[aring[k]], cen);
            const p1 = vec3Sub(coords[aring[(k + 1) % rlen]], cen);
            const c = vec3Cross(p0, p1);
            nrm[0] += c[0];
            nrm[1] += c[1];
            nrm[2] += c[2];
        }
        const nlen = vec3Norm(nrm);
        if (nlen < 1e-6) continue;
        nrm = .{ nrm[0] / nlen, nrm[1] / nlen, nrm[2] / nlen };

        var max_oop: f64 = 0.0;
        for (aring) |u| {
            const d = @abs(vec3Dot(vec3Sub(coords[u], cen), nrm));
            if (d > max_oop) max_oop = d;
        }
        if (max_oop > 0.14) continue;

        // Check every ring atom's bond lengths and local sp2 planarity.
        var geom_ok = true;
        var sum_non_s_len: f64 = 0.0;
        var cnt_non_s: usize = 0;
        for (bring) |bi| {
            const pr = pairs.items[bi];
            const d = bond_dists[bi];
            if (z[pr[0]] == 16 or z[pr[1]] == 16) {
                if (d > 1.80) {
                    geom_ok = false;
                    break;
                }
            } else {
                // Single C-C is ~1.52 A; aromatic C-C/C-N/C-O is ~1.33-1.45 A.
                if (d > 1.48) {
                    geom_ok = false;
                    break;
                }
                sum_non_s_len += d;
                cnt_non_s += 1;
            }
        }
        if (!geom_ok) continue;
        if (cnt_non_s > 0 and (sum_non_s_len / @as(f64, @floatFromInt(cnt_non_s))) > 1.45) continue;

        // Check 3-coordinate ring carbons are planar (angle sum >= 348 deg).
        for (aring) |u| {
            if (z[u] == 6 and adj[u].items.len == 3) {
                const n0 = adj[u].items[0];
                const n1 = adj[u].items[1];
                const n2 = adj[u].items[2];
                const asum = bondAngleDeg(coords[n0], coords[u], coords[n1]) +
                    bondAngleDeg(coords[n1], coords[u], coords[n2]) +
                    bondAngleDeg(coords[n2], coords[u], coords[n0]);
                if (asum < 348.0) {
                    geom_ok = false;
                    break;
                }
            }
        }
        if (!geom_ok) continue;

        for (bring) |bi| in_arom_ring[bi] = true;
        for (aring) |u| atom_in_arom[u] = true;

        // Hückel 6-pi rule for 5-membered aromatic rings (pyrrole, indole, imidazole, pyrazole):
        // if no O, S, or 3-coordinate N already supplies the lone pair, one 2-coordinate N must be [nH].
        if (rlen == 5) {
            var has_lp_donor = false;
            var first_deg2_n: ?u32 = null;
            for (aring) |u| {
                if (z[u] == 8 or z[u] == 16 or (z[u] == 7 and adj[u].items.len >= 3)) {
                    has_lp_donor = true;
                } else if (z[u] == 7 and adj[u].items.len == 2 and first_deg2_n == null) {
                    first_deg2_n = u;
                }
            }
            if (!has_lp_donor) {
                if (first_deg2_n) |nu| {
                    specs[nu].hydrogens = 1;
                }
            }
        }
    }

    for (0..m_bonds) |bi| {
        if (in_arom_ring[bi]) orders[bi] = .aromatic;
    }

    // 4. Perceive remaining non-aromatic multiple bonds (C#C, C#N, C=C, C=N, N=N) by length.
    //    Sort candidate bond indices shortest-first.
    const cand_bonds = try aa.alloc(usize, m_bonds);
    for (0..m_bonds) |bi| cand_bonds[bi] = bi;
    std.mem.sort(usize, cand_bonds, bond_dists, struct {
        fn lt(dists: []const f64, a: usize, b: usize) bool {
            return dists[a] < dists[b];
        }
    }.lt);

    for (cand_bonds) |bi| {
        if (orders[bi] != .single) continue;
        const u = pairs.items[bi][0];
        const v = pairs.items[bi][1];
        if (atom_in_arom[u] or atom_in_arom[v]) continue;
        const zu = z[u];
        const zv = z[v];
        const d = bond_dists[bi];
        const rem_u = maxOrganicValence(zu) -| used_val[u];
        const rem_v = maxOrganicValence(zv) -| used_val[v];
        if (rem_u == 0 or rem_v == 0) continue;

        // Triple bonds: C#C (<= 1.24 A) or C#N (<= 1.20 A)
        if (rem_u >= 2 and rem_v >= 2) {
            if ((zu == 6 and zv == 6 and d <= 1.24) or
                (((zu == 6 and zv == 7) or (zu == 7 and zv == 6)) and d <= 1.20))
            {
                orders[bi] = .triple;
                used_val[u] += 2;
                used_val[v] += 2;
                continue;
            }
        }
        // Double bonds: C=C (<= 1.38 A), C=N (<= 1.32 A), N=N (<= 1.29 A)
        const is_double = (zu == 6 and zv == 6 and d <= 1.38) or
            (((zu == 6 and zv == 7) or (zu == 7 and zv == 6)) and d <= 1.32) or
            (zu == 7 and zv == 7 and d <= 1.29);
        if (is_double) {
            orders[bi] = .double;
            used_val[u] += 1;
            used_val[v] += 1;
        }
    }

    // 5. Build and sanitize with zchem (with clean fallback if aromatic kekulization fails).
    const bond_specs = try aa.alloc(zchem.BondSpec, m_bonds);
    for (pairs.items, orders, 0..) |pr, ord, bi| {
        bond_specs[bi] = .{ .begin = pr[0], .end = pr[1], .order = ord };
    }

    if (zchem.buildMol(allocator, specs, bond_specs, .{
        .coords = coords,
        .hydrogens = .implicit,
        .sanitize = true,
        .remove_hs = true,
        .lenient = false,
    })) |mol_ok| {
        return mol_ok;
    } else |_| {}

    // Fallback 1: retry with lenient sanitization (handles minor valence/kekule quirks).
    if (zchem.buildMol(allocator, specs, bond_specs, .{
        .coords = coords,
        .hydrogens = .implicit,
        .sanitize = true,
        .remove_hs = true,
        .lenient = true,
    })) |mol_ok| {
        return mol_ok;
    } else |_| {}

    // Fallback 2: replace .aromatic with .single (e.g. odd-electron/porphyrin heterocycle) + lenient.
    for (bond_specs) |*bs| {
        if (bs.order == .aromatic) bs.order = .single;
    }
    return zchem.buildMol(allocator, specs, bond_specs, .{
        .coords = coords,
        .hydrogens = .implicit,
        .sanitize = true,
        .remove_hs = true,
        .lenient = true,
    }) catch null;
}

fn populateLigandLayer(
    allocator: Allocator,
    lig: *const LigandData,
    mol_opt: ?*zchem.Mol,
    out: *SevenAxisProfile,
) !void {
    if (lig.coords.len == 0) return;
    if (out.lig_comp_id.len > 0) allocator.free(out.lig_comp_id);
    out.lig_comp_id = try allocator.dupe(u8, lig.comp_id);

    if (mol_opt) |m| {
        out.lig_computed = true;
        out.lig_heavy_atoms = @intCast(zchem.descriptors.heavyAtomCount(m));
        out.lig_mw = zchem.descriptors.molWeight(m);
        out.lig_n_rings = @intCast(try zchem.descriptors.ringCount(m));
        out.lig_n_arom_rings = @intCast(try zchem.descriptors.aromaticRingCount(m));
        out.lig_n_rot_bonds = @intCast(try zchem.descriptors.rotatableBondCount(m));
        out.lig_hbd = @intCast(zchem.descriptors.hBondDonorCount(m));
        out.lig_hba = @intCast(try zchem.descriptors.hBondAcceptorCount(m));
        out.lig_tpsa = try zchem.descriptors.tpsa(m, .{});
        out.lig_fsp3 = zchem.descriptors.fractionCsp3(m);
        if (zchem.descriptors3d.compute(m, .{ .use_atomic_masses = true })) |d3| {
            out.lig_radius_gyration = d3.radius_of_gyration;
            out.lig_npr1 = d3.npr1;
            out.lig_npr2 = d3.npr2;
        } else |_| {
            out.lig_radius_gyration = 0.0;
            out.lig_npr1 = 0.0;
            out.lig_npr2 = 0.0;
        }
    } else {
        // Minimal coordinate-only fallback when mol construction was not possible.
        out.lig_computed = true;
        out.lig_heavy_atoms = @intCast(lig.coords.len);
        var mw: f64 = 0.0;
        for (lig.atomic_nums) |zi| mw += zchem.element.atomicWeight(zi);
        out.lig_mw = mw;
        out.lig_n_rings = 0;
        out.lig_n_arom_rings = 0;
        out.lig_n_rot_bonds = 0;
        out.lig_hbd = 0;
        out.lig_hba = 0;
        out.lig_tpsa = 0.0;
        out.lig_fsp3 = 0.0;
        out.lig_radius_gyration = 0.0;
        out.lig_npr1 = 0.0;
        out.lig_npr2 = 0.0;
    }
}

// ===== Layer 2: Complex Interaction & Ternary Decomposition (`--with-interaction`) =====

const AromRing3D = struct {
    centroid: [3]f64,
    normal: [3]f64,
};

fn vdwRadiusFromZ(z: u8) f64 {
    return switch (z) {
        1 => 1.17,
        6 => 1.70,
        7 => 1.55,
        8 => 1.52,
        9 => 1.47,
        15 => 1.80,
        16 => 1.80,
        17 => 1.75,
        11 => 2.27,
        12 => 1.73,
        19 => 2.75,
        20 => 2.31,
        25 => 2.00,
        26 => 2.00,
        29 => 1.40,
        30 => 1.39,
        34 => 1.90,
        35 => 1.85,
        53 => 1.98,
        else => 1.70,
    };
}

inline fn isPolarZ(z: u8) bool {
    return z == 7 or z == 8;
}

inline fn isMetalCoordPartnerZ(z: u8) bool {
    return z == 7 or z == 8 or z == 16;
}

fn isReceptorPosAtom(s: *const Structure, ai: usize) bool {
    const r = s.atom_res[ai];
    const comp = s.resCompId(r);
    const nm = s.atomName(ai);
    if (std.ascii.eqlIgnoreCase(comp, "LYS") and std.mem.eql(u8, nm, "NZ")) return true;
    if (std.ascii.eqlIgnoreCase(comp, "ARG") and (std.mem.eql(u8, nm, "NH1") or std.mem.eql(u8, nm, "NH2") or std.mem.eql(u8, nm, "NE"))) return true;
    if ((std.ascii.eqlIgnoreCase(comp, "HIS") or std.ascii.eqlIgnoreCase(comp, "HIP") or std.ascii.eqlIgnoreCase(comp, "HSP")) and (std.mem.eql(u8, nm, "ND1") or std.mem.eql(u8, nm, "NE2"))) return true;
    return false;
}

fn isReceptorNegAtom(s: *const Structure, ai: usize) bool {
    const r = s.atom_res[ai];
    const comp = s.resCompId(r);
    const nm = s.atomName(ai);
    if (std.ascii.eqlIgnoreCase(comp, "ASP") and (std.mem.eql(u8, nm, "OD1") or std.mem.eql(u8, nm, "OD2"))) return true;
    if (std.ascii.eqlIgnoreCase(comp, "GLU") and (std.mem.eql(u8, nm, "OE1") or std.mem.eql(u8, nm, "OE2"))) return true;
    if (std.mem.eql(u8, nm, "OXT")) return true;
    return false;
}

fn runZsasaAreas(
    allocator: Allocator,
    xs: []const f64,
    ys: []const f64,
    zs: []const f64,
    rs: []const f64,
) ![]f64 {
    const n = xs.len;
    if (n == 0) return allocator.alloc(f64, 0);
    const x_copy = try allocator.dupe(f64, xs);
    const y_copy = try allocator.dupe(f64, ys);
    const z_copy = try allocator.dupe(f64, zs);
    const r_copy = try allocator.dupe(f64, rs);
    var inp = zsasa.types.AtomInput{
        .x = x_copy,
        .y = y_copy,
        .z = z_copy,
        .r = r_copy,
        .allocator = allocator,
    };
    defer inp.deinit();

    var res = try zsasa.shrake_rupley.calculateSasa(allocator, inp, .{
        .n_points = 100,
        .probe_radius = 1.4,
    });
    defer res.deinit();
    return allocator.dupe(f64, res.atom_areas);
}

fn populateInteractionLayer(
    allocator: Allocator,
    s: *const Structure,
    lig: *const LigandData,
    lig_mol: ?*zchem.Mol,
    exclude_res_mask: ?[]const bool,
    out: *SevenAxisProfile,
) !void {
    const n_lig = lig.coords.len;
    if (n_lig == 0 or lig.atomic_nums.len != n_lig) return;

    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const aa = arena_state.allocator();

    // 1. Collect local receptor heavy atoms within 10.0 A (exact for SASA BSA & contacts)
    //    and identify contacted receptor chains/entities within 4.5 A.
    const LocalRecAtom = struct {
        atom_idx: u32,
        res_idx: u32,
        chain: []const u8,
        entity: []const u8,
        z: u8,
        vdw: f64,
        pos: [3]f64,
        min_d2: f64,
    };
    var rec_local: std.ArrayList(LocalRecAtom) = .empty;
    var contact_chains_map: std.StringHashMapUnmanaged(usize) = .empty;
    var contact_chains_list: std.ArrayList([]const u8) = .empty;
    var contact_entities_map: std.StringHashMapUnmanaged(void) = .empty;

    const r10_sq: f64 = 10.0 * 10.0;
    const r45_sq: f64 = 4.5 * 4.5;

    for (0..s.residueCount()) |r| {
        if (s.res_is_hetatm[r]) continue;
        if (structure_mod.isWater(s.resCompId(r))) continue;
        if (exclude_res_mask) |mask| {
            if (r < mask.len and mask[r]) continue;
        }
        const ch = s.resChainId(r);
        const ent_raw = s.resEntityId(r);
        const ent = if (ent_raw.len > 0) ent_raw else ch;

        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            const el = s.atomElement(ai);
            if (structure_mod.isHydrogenElement(el)) continue;
            const p = [3]f64{ s.x[ai], s.y[ai], s.z[ai] };
            var md2: f64 = math.inf(f64);
            for (lig.coords) |lp| {
                const d2 = vec3DistSq(p, lp);
                if (d2 < md2) md2 = d2;
            }
            if (md2 <= r10_sq) {
                const az = parseAtomicNumber(el, s.atomName(ai));
                try rec_local.append(aa, .{
                    .atom_idx = @intCast(ai),
                    .res_idx = @intCast(r),
                    .chain = ch,
                    .entity = ent,
                    .z = az,
                    .vdw = vdwRadiusFromZ(az),
                    .pos = p,
                    .min_d2 = md2,
                });
                if (md2 <= r45_sq) {
                    const gop = try contact_chains_map.getOrPut(aa, ch);
                    if (!gop.found_existing) {
                        gop.value_ptr.* = contact_chains_list.items.len;
                        try contact_chains_list.append(aa, ch);
                    }
                    try contact_entities_map.put(aa, ent, {});
                }
            }
        }
    }

    const n_rec = rec_local.items.len;
    const n_contact_chains = contact_chains_list.items.len;
    const n_contact_entities = contact_entities_map.count();

    // 2. Ligand-Receptor BSA via `zsasa`: SASA(R_local) + SASA(L) - SASA(R_local + L).
    var bsa_total: f64 = 0.0;
    var bsa_polar: f64 = 0.0;
    var bsa_apolar: f64 = 0.0;
    var bsa_chain_dom: f64 = 0.0;

    if (n_rec > 0) {
        const rx = try aa.alloc(f64, n_rec);
        const ry = try aa.alloc(f64, n_rec);
        const rz = try aa.alloc(f64, n_rec);
        const rr = try aa.alloc(f64, n_rec);
        for (rec_local.items, 0..) |ra, i| {
            rx[i] = ra.pos[0];
            ry[i] = ra.pos[1];
            rz[i] = ra.pos[2];
            rr[i] = ra.vdw;
        }
        const lx = try aa.alloc(f64, n_lig);
        const ly = try aa.alloc(f64, n_lig);
        const lz = try aa.alloc(f64, n_lig);
        const lr = try aa.alloc(f64, n_lig);
        for (0..n_lig) |j| {
            lx[j] = lig.coords[j][0];
            ly[j] = lig.coords[j][1];
            lz[j] = lig.coords[j][2];
            lr[j] = vdwRadiusFromZ(lig.atomic_nums[j]);
        }

        const cx = try aa.alloc(f64, n_rec + n_lig);
        const cy = try aa.alloc(f64, n_rec + n_lig);
        const cz = try aa.alloc(f64, n_rec + n_lig);
        const cr = try aa.alloc(f64, n_rec + n_lig);
        @memcpy(cx[0..n_rec], rx);
        @memcpy(cy[0..n_rec], ry);
        @memcpy(cz[0..n_rec], rz);
        @memcpy(cr[0..n_rec], rr);
        @memcpy(cx[n_rec..], lx);
        @memcpy(cy[n_rec..], ly);
        @memcpy(cz[n_rec..], lz);
        @memcpy(cr[n_rec..], lr);

        const areas_r = try runZsasaAreas(allocator, rx, ry, rz, rr);
        defer allocator.free(areas_r);
        const areas_l = try runZsasaAreas(allocator, lx, ly, lz, lr);
        defer allocator.free(areas_l);
        const areas_rl = try runZsasaAreas(allocator, cx, cy, cz, cr);
        defer allocator.free(areas_rl);

        var chain_bsa: std.StringHashMapUnmanaged(f64) = .empty;
        var sum_rec_bsa: f64 = 0.0;
        for (rec_local.items, 0..) |ra, i| {
            const da = @max(0.0, areas_r[i] - areas_rl[i]);
            if (da <= 0.0) continue;
            bsa_total += da;
            sum_rec_bsa += da;
            if (isPolarZ(ra.z)) bsa_polar += da else bsa_apolar += da;
            const gop = try chain_bsa.getOrPut(aa, ra.chain);
            if (!gop.found_existing) gop.value_ptr.* = 0.0;
            gop.value_ptr.* += da;
        }
        for (0..n_lig) |j| {
            const da = @max(0.0, areas_l[j] - areas_rl[n_rec + j]);
            if (da <= 0.0) continue;
            bsa_total += da;
            if (isPolarZ(lig.atomic_nums[j])) bsa_polar += da else bsa_apolar += da;
        }

        if (sum_rec_bsa > 1e-9) {
            var max_cb: f64 = 0.0;
            var it_cb = chain_bsa.valueIterator();
            while (it_cb.next()) |vp| {
                if (vp.* > max_cb) max_cb = vp.*;
            }
            bsa_chain_dom = math.clamp(max_cb / sum_rec_bsa, 0.0, 1.0);
        }
    }

    // 3. Direct PPI BSA & inter-chain contacts within 8.0 A of ligand (WITHOUT ligand!).
    var direct_ppi_bsa: f64 = 0.0;
    var direct_ppi_contacts: i32 = 0;

    if (n_contact_chains >= 2) {
        // Use a 14.0 A buffer around ligand so atoms inside 8.0 A see exact true burial.
        const PpiAtom = struct {
            res_idx: u32,
            chain_slot: usize,
            in_8a: bool,
            pos: [3]f64,
            vdw: f64,
        };
        var ppi_atoms: std.ArrayList(PpiAtom) = .empty;
        const r14_sq: f64 = 14.0 * 14.0;
        const r8_sq: f64 = 8.0 * 8.0;

        for (0..s.residueCount()) |r| {
            if (s.res_is_hetatm[r]) continue;
            if (structure_mod.isWater(s.resCompId(r))) continue;
            if (exclude_res_mask) |mask| {
                if (r < mask.len and mask[r]) continue;
            }
            const cslot = contact_chains_map.get(s.resChainId(r)) orelse continue;
            var ai = s.res_atom_start[r];
            while (ai < s.res_atom_end[r]) : (ai += 1) {
                const el = s.atomElement(ai);
                if (structure_mod.isHydrogenElement(el)) continue;
                const p = [3]f64{ s.x[ai], s.y[ai], s.z[ai] };
                var md2: f64 = math.inf(f64);
                for (lig.coords) |lp| {
                    const d2 = vec3DistSq(p, lp);
                    if (d2 < md2) md2 = d2;
                }
                if (md2 <= r14_sq) {
                    const az = parseAtomicNumber(el, s.atomName(ai));
                    try ppi_atoms.append(aa, .{
                        .res_idx = @intCast(r),
                        .chain_slot = cslot,
                        .in_8a = (md2 <= r8_sq),
                        .pos = p,
                        .vdw = vdwRadiusFromZ(az),
                    });
                }
            }
        }

        const n_ppi = ppi_atoms.items.len;
        if (n_ppi > 0) {
            const px = try aa.alloc(f64, n_ppi);
            const py = try aa.alloc(f64, n_ppi);
            const pz = try aa.alloc(f64, n_ppi);
            const pr = try aa.alloc(f64, n_ppi);
            for (ppi_atoms.items, 0..) |pa, i| {
                px[i] = pa.pos[0];
                py[i] = pa.pos[1];
                pz[i] = pa.pos[2];
                pr[i] = pa.vdw;
            }
            const areas_all = try runZsasaAreas(allocator, px, py, pz, pr);
            defer allocator.free(areas_all);

            for (0..n_contact_chains) |cs| {
                var c_idxs: std.ArrayList(usize) = .empty;
                for (ppi_atoms.items, 0..) |pa, i| {
                    if (pa.chain_slot == cs) try c_idxs.append(aa, i);
                }
                if (c_idxs.items.len == 0) continue;
                const mx = try aa.alloc(f64, c_idxs.items.len);
                const my = try aa.alloc(f64, c_idxs.items.len);
                const mz = try aa.alloc(f64, c_idxs.items.len);
                const mr = try aa.alloc(f64, c_idxs.items.len);
                for (c_idxs.items, 0..) |gi, li| {
                    mx[li] = px[gi];
                    my[li] = py[gi];
                    mz[li] = pz[gi];
                    mr[li] = pr[gi];
                }
                const areas_c = try runZsasaAreas(allocator, mx, my, mz, mr);
                defer allocator.free(areas_c);

                for (c_idxs.items, 0..) |gi, li| {
                    if (!ppi_atoms.items[gi].in_8a) continue;
                    direct_ppi_bsa += @max(0.0, areas_c[li] - areas_all[gi]);
                }
            }

            // Direct inter-chain residue-pair contacts <= 4.5 A among in_8a atoms.
            var in8_idxs: std.ArrayList(usize) = .empty;
            for (ppi_atoms.items, 0..) |pa, i| {
                if (pa.in_8a) try in8_idxs.append(aa, i);
            }
            const ResPair = struct { a: u32, b: u32 };
            var pair_set: std.AutoHashMapUnmanaged(ResPair, void) = .empty;
            for (in8_idxs.items, 0..) |ia, ii| {
                const pa = ppi_atoms.items[ia];
                for (in8_idxs.items[ii + 1 ..]) |ib| {
                    const pb = ppi_atoms.items[ib];
                    if (pa.chain_slot == pb.chain_slot) continue;
                    if (vec3DistSq(pa.pos, pb.pos) <= r45_sq) {
                        const key: ResPair = .{
                            .a = @min(pa.res_idx, pb.res_idx),
                            .b = @max(pa.res_idx, pb.res_idx),
                        };
                        try pair_set.put(aa, key, {});
                    }
                }
            }
            direct_ppi_contacts = @intCast(pair_set.count());
        }
    }

    const denom = bsa_total + direct_ppi_bsa;
    const bridge_ratio = if (denom > 1e-9) bsa_total / denom else 0.0;

    // 4. Non-covalent ligand-receptor interactions.
    // Determine ligand atom charge hints (for salt bridges) & bonded neighbor (for halogen bonds).
    const lig_pos_chg = try aa.alloc(bool, n_lig);
    const lig_neg_chg = try aa.alloc(bool, n_lig);
    const lig_hal_parent = try aa.alloc(?usize, n_lig);
    @memset(lig_pos_chg, false);
    @memset(lig_neg_chg, false);
    @memset(lig_hal_parent, null);

    if (lig_mol) |m| {
        const m_n = @min(n_lig, m.numAtoms());
        for (0..m_n) |j| {
            const a = m.atoms.items[j];
            if (a.formal_charge > 0) lig_pos_chg[j] = true;
            if (a.formal_charge < 0) lig_neg_chg[j] = true;
            // Detect carboxylate/phosphate/sulfonate oxygens (both O atoms) as negative.
            if (a.atomic_num == 8 and m.degree(@intCast(j)) == 1) {
                const bi = m.bondsOf(@intCast(j))[0];
                const nbr = m.neighbor(@intCast(j), bi);
                const nz = m.atoms.items[nbr].atomic_num;
                if (nz == 6 or nz == 15 or nz == 16) {
                    var neg_o = false;
                    for (m.bondsOf(nbr)) |nbi| {
                        const o2 = m.neighbor(nbr, nbi);
                        if (m.atoms.items[o2].atomic_num == 8 and m.atoms.items[o2].formal_charge < 0) {
                            neg_o = true;
                            break;
                        }
                    }
                    if (neg_o) lig_neg_chg[j] = true;
                }
            }
            // Detect protonatable aliphatic amines / amidines / guanidiniums (non-amide, non-aromatic N).
            if (a.atomic_num == 7 and !a.is_aromatic and a.formal_charge == 0) {
                var near_ewg = false;
                for (m.bondsOf(@intCast(j))) |bi| {
                    const nbr = m.neighbor(@intCast(j), bi);
                    const na = m.atoms.items[nbr];
                    if (na.is_aromatic) {
                        near_ewg = true;
                        break;
                    }
                    if (na.atomic_num == 6 or na.atomic_num == 16) {
                        for (m.bondsOf(nbr)) |nbi| {
                            const b = m.bonds.items[nbi];
                            const o2 = m.neighbor(nbr, nbi);
                            if (b.order == .double and m.atoms.items[o2].atomic_num == 8) {
                                near_ewg = true;
                                break;
                            }
                        }
                    }
                    if (near_ewg) break;
                }
                if (!near_ewg and m.degree(@intCast(j)) <= 3) lig_pos_chg[j] = true;
            }
            // Record bonded carbon parent for Cl/Br/I halogen bond angle check.
            if (a.atomic_num == 17 or a.atomic_num == 35 or a.atomic_num == 53) {
                for (m.bondsOf(@intCast(j))) |bi| {
                    const nbr = m.neighbor(@intCast(j), bi);
                    if (m.atoms.items[nbr].atomic_num == 6) {
                        lig_hal_parent[j] = nbr;
                        break;
                    }
                }
            }
        }
    } else {
        // Ion fallback (e.g. single CL- anion).
        if (n_lig == 1 and (lig.atomic_nums[0] == 17 or lig.atomic_nums[0] == 35 or lig.atomic_nums[0] == 53 or lig.atomic_nums[0] == 9)) {
            lig_neg_chg[0] = true;
        }
    }

    var n_hbonds: i32 = 0;
    var n_salt: i32 = 0;
    var n_hydro: i32 = 0;
    var n_hal: i32 = 0;
    var n_metal: i32 = 0;
    var n_clashes: i32 = 0;

    for (rec_local.items) |ra| {
        if (ra.min_d2 > 36.0) continue; // > 6.0 A from ligand
        const r_pos = isReceptorPosAtom(s, ra.atom_idx);
        const r_neg = isReceptorNegAtom(s, ra.atom_idx);

        for (0..n_lig) |j| {
            const d2 = vec3DistSq(ra.pos, lig.coords[j]);
            if (d2 > 25.0) continue;
            const d = @sqrt(d2);
            const lz = lig.atomic_nums[j];
            const l_vdw = vdwRadiusFromZ(lz);

            // Metal coordination (<= 2.8 A)
            const is_metal_pair = d <= 2.8 and ((zchem.element.isMetal(lz) and isMetalCoordPartnerZ(ra.z)) or
                (zchem.element.isMetal(ra.z) and isMetalCoordPartnerZ(lz)));
            if (is_metal_pair) {
                n_metal += 1;
                continue;
            }

            // Skip covalent bond attachments (< 2.05 A) from non-covalent / clash counts.
            if (d < 2.05) continue;

            // Steric clash (MolProbity overlap >= 0.4 A, with 0.4 A H-bond tolerance on N/O...N/O).
            const hbond_tol: f64 = if (isPolarZ(ra.z) and isPolarZ(lz)) 0.4 else 0.0;
            if ((ra.vdw + l_vdw - d - hbond_tol) >= 0.4) {
                n_clashes += 1;
            }

            // Salt bridge (<= 4.0 A)
            if (d <= 4.0 and ((r_pos and lig_neg_chg[j]) or (r_neg and lig_pos_chg[j]))) {
                n_salt += 1;
                if (d <= 3.5) n_hbonds += 1;
                continue;
            }

            // Heavy-atom polar H-bond (N/O ... N/O <= 3.5 A)
            if (d <= 3.5 and isPolarZ(ra.z) and isPolarZ(lz)) {
                n_hbonds += 1;
                continue;
            }

            // Halogen bond: ligand Cl/Br/I ... receptor O/N/S <= 4.0 A & C-X...A >= 120 deg
            if ((lz == 17 or lz == 35 or lz == 53) and (ra.z == 7 or ra.z == 8 or ra.z == 16)) {
                const max_hd = @min(4.0, ra.vdw + l_vdw + 0.25);
                if (d <= max_hd) {
                    const angle_ok = if (lig_hal_parent[j]) |pi|
                        bondAngleDeg(lig.coords[pi], lig.coords[j], ra.pos) >= 120.0
                    else
                        (d <= ra.vdw + l_vdw);
                    if (angle_ok) {
                        n_hal += 1;
                        continue;
                    }
                }
            }

            // Hydrophobic C ... C (<= 4.0 A)
            if (d <= 4.0 and ra.z == 6 and lz == 6) {
                n_hydro += 1;
            }
        }
    }

    // Bridging HETATM metal ions outside the ligand (within 2.8 A of ligand N/O/S AND receptor N/O/S).
    for (0..s.residueCount()) |r| {
        if (!s.res_is_hetatm[r]) continue;
        if (structure_mod.isWater(s.resCompId(r))) continue;
        if (exclude_res_mask) |mask| {
            if (r < mask.len and mask[r]) continue;
        }
        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            const mz = parseAtomicNumber(s.atomElement(ai), s.atomName(ai));
            if (!zchem.element.isMetal(mz)) continue;
            const mp = [3]f64{ s.x[ai], s.y[ai], s.z[ai] };
            var hits_lig = false;
            for (0..n_lig) |j| {
                if (!isMetalCoordPartnerZ(lig.atomic_nums[j])) continue;
                if (vec3DistSq(mp, lig.coords[j]) <= 2.8 * 2.8) {
                    hits_lig = true;
                    break;
                }
            }
            if (!hits_lig) continue;
            var hits_rec = false;
            for (rec_local.items) |ra| {
                if (!isMetalCoordPartnerZ(ra.z)) continue;
                if (vec3DistSq(mp, ra.pos) <= 2.8 * 2.8) {
                    hits_rec = true;
                    break;
                }
            }
            if (hits_rec) n_metal += 1;
        }
    }

    // 5. π-stacking between receptor aromatic rings and ligand aromatic rings (<= 5.5 A).
    var n_pi: i32 = 0;
    if (lig_mol) |m| {
        var lig_rings: std.ArrayList(AromRing3D) = .empty;
        if (m.ringInfo()) |ri| {
            for (ri.atom_rings, ri.bond_rings) |aring, bring| {
                if (aring.len < 5 or aring.len > 6) continue;
                var all_arom = true;
                for (bring) |bi| {
                    if (!m.bonds.items[bi].is_aromatic) {
                        all_arom = false;
                        break;
                    }
                }
                if (!all_arom) continue;
                var cen = [3]f64{ 0, 0, 0 };
                for (aring) |u| {
                    cen[0] += lig.coords[u][0];
                    cen[1] += lig.coords[u][1];
                    cen[2] += lig.coords[u][2];
                }
                const inv = 1.0 / @as(f64, @floatFromInt(aring.len));
                cen = .{ cen[0] * inv, cen[1] * inv, cen[2] * inv };
                var nrm = [3]f64{ 0, 0, 0 };
                for (0..aring.len) |k| {
                    const p0 = vec3Sub(lig.coords[aring[k]], cen);
                    const p1 = vec3Sub(lig.coords[aring[(k + 1) % aring.len]], cen);
                    const c = vec3Cross(p0, p1);
                    nrm[0] += c[0];
                    nrm[1] += c[1];
                    nrm[2] += c[2];
                }
                const nl = vec3Norm(nrm);
                if (nl > 1e-6) {
                    try lig_rings.append(aa, .{
                        .centroid = cen,
                        .normal = .{ nrm[0] / nl, nrm[1] / nl, nrm[2] / nl },
                    });
                }
            }
        } else |_| {}

        if (lig_rings.items.len > 0) {
            // Collect unique local receptor residues and extract aromatic rings (PHE/TYR/TRP/HIS).
            var seen_res: std.AutoHashMapUnmanaged(u32, void) = .empty;
            for (rec_local.items) |ra| {
                const gop = try seen_res.getOrPut(aa, ra.res_idx);
                if (gop.found_existing) continue;
                const r = ra.res_idx;
                const comp = s.resCompId(r);
                const names: []const []const u8 = if (std.ascii.eqlIgnoreCase(comp, "PHE") or std.ascii.eqlIgnoreCase(comp, "TYR"))
                    &.{ "CG", "CD1", "CD2", "CE1", "CE2", "CZ" }
                else if (std.ascii.eqlIgnoreCase(comp, "TRP"))
                    &.{ "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2" }
                else if (std.ascii.eqlIgnoreCase(comp, "HIS") or std.ascii.eqlIgnoreCase(comp, "HID") or std.ascii.eqlIgnoreCase(comp, "HIE") or std.ascii.eqlIgnoreCase(comp, "HIP"))
                    &.{ "CG", "ND1", "CD2", "CE1", "NE2" }
                else
                    continue;

                var pts: [6][3]f64 = undefined;
                var cnt: usize = 0;
                for (names) |nm| {
                    const ai = s.findAtom(r, nm) orelse break;
                    pts[cnt] = s.atomPos(ai);
                    cnt += 1;
                }
                if (cnt != names.len) continue;
                var cen = [3]f64{ 0, 0, 0 };
                for (pts[0..cnt]) |p| {
                    cen[0] += p[0];
                    cen[1] += p[1];
                    cen[2] += p[2];
                }
                const inv = 1.0 / @as(f64, @floatFromInt(cnt));
                cen = .{ cen[0] * inv, cen[1] * inv, cen[2] * inv };
                const nrm = vec3Cross(vec3Sub(pts[1], pts[0]), vec3Sub(pts[2], pts[0]));
                const nl = vec3Norm(nrm);
                if (nl < 1e-6) continue;
                const r_nrm = [3]f64{ nrm[0] / nl, nrm[1] / nl, nrm[2] / nl };

                for (lig_rings.items) |lr| {
                    const d = vec3Dist(cen, lr.centroid);
                    if (d <= 5.5) {
                        const cang = @abs(vec3Dot(r_nrm, lr.normal));
                        const ang = math.acos(math.clamp(cang, 0.0, 1.0)) * (180.0 / math.pi);
                        if (ang <= 30.0 or ang >= 60.0) n_pi += 1;
                    }
                }
            }
        }
    }

    // 6. Bridging crystal waters (water heavy atom within 3.5 A of ligand AND 3.5 A of receptor).
    var n_bridge_wat: i32 = 0;
    const rw_sq: f64 = 3.5 * 3.5;
    for (0..s.residueCount()) |r| {
        if (!structure_mod.isWater(s.resCompId(r))) continue;
        var bridged = false;
        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
            const wp = [3]f64{ s.x[ai], s.y[ai], s.z[ai] };
            var near_lig = false;
            for (lig.coords) |lp| {
                if (vec3DistSq(wp, lp) <= rw_sq) {
                    near_lig = true;
                    break;
                }
            }
            if (!near_lig) continue;
            for (rec_local.items) |ra| {
                if (vec3DistSq(wp, ra.pos) <= rw_sq) {
                    bridged = true;
                    break;
                }
            }
            if (bridged) break;
        }
        if (bridged) n_bridge_wat += 1;
    }

    out.int_computed = true;
    out.int_bsa_total = bsa_total;
    out.int_bsa_polar = bsa_polar;
    out.int_bsa_apolar = bsa_apolar;
    out.int_n_hbonds = n_hbonds;
    out.int_n_salt_bridges = n_salt;
    out.int_n_pi_stack = n_pi;
    out.int_n_hydrophobic = n_hydro;
    out.int_n_halogen = n_hal;
    out.int_n_metal_coord = n_metal;
    out.int_n_bridging_waters = n_bridge_wat;
    out.int_n_clashes = n_clashes;
    out.int_n_contact_chains = @intCast(n_contact_chains);
    out.int_n_contact_entities = @intCast(n_contact_entities);
    out.int_bsa_chain_dominant_frac = bsa_chain_dom;
    out.int_direct_ppi_bsa = direct_ppi_bsa;
    out.int_direct_ppi_contacts = direct_ppi_contacts;
    out.int_ligand_bridge_ratio = bridge_ratio;
}

/// Apply optional Layer 2 (`--with-interaction`) and Layer 3 (`--with-ligand`) onto `out`.
fn populateExtraLayers(
    allocator: Allocator,
    s: *const Structure,
    lig_opt: ?*const LigandData,
    exclude_res_mask: ?[]const bool,
    opts: ProfileOptions,
    out: *SevenAxisProfile,
) !void {
    if (!opts.with_interaction and !opts.with_ligand) return;
    const lig = lig_opt orelse return;
    if (lig.coords.len == 0) return;

    var mol_opt = try perceiveLigandMol(allocator, lig);
    defer if (mol_opt) |*m| m.deinit();

    const mol_ptr: ?*zchem.Mol = if (mol_opt) |*m| m else null;
    if (opts.with_interaction) {
        try populateInteractionLayer(allocator, s, lig, mol_ptr, exclude_res_mask, out);
    }
    if (opts.with_ligand) {
        try populateLigandLayer(allocator, lig, mol_ptr, out);
    }
}

fn buildExcludeMask(allocator: Allocator, s: *const Structure, lig: *const LigandData) !?[]bool {
    if (lig.source_res_indices.len == 0) return null;
    const mask = try allocator.alloc(bool, s.residueCount());
    @memset(mask, false);
    for (lig.source_res_indices) |ri| {
        if (ri < mask.len) mask[ri] = true;
    }
    return mask;
}

/// Clean pure-Zig V2000 / V3000 SDF/MOL heavy-atom coordinate extractor.
pub fn parseSdfHeavyCoords(allocator: Allocator, text: []const u8) ![][3]f64 {
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);

    var lines = std.mem.splitScalar(u8, text, '\n');
    // Skip 3 header lines.
    _ = lines.next();
    _ = lines.next();
    _ = lines.next();
    const counts_raw = lines.next() orelse return coords.toOwnedSlice(allocator);
    const counts_line = std.mem.trimEnd(u8, counts_raw, "\r");

    if (std.mem.indexOf(u8, counts_line, "V3000") != null) {
        var in_atoms = false;
        while (lines.next()) |raw| {
            const line = std.mem.trim(u8, raw, " \t\r");
            if (std.mem.startsWith(u8, line, "M  V30 BEGIN ATOM")) {
                in_atoms = true;
                continue;
            }
            if (std.mem.startsWith(u8, line, "M  V30 END ATOM")) break;
            if (!in_atoms) continue;
            if (!std.mem.startsWith(u8, line, "M  V30 ")) continue;
            var it = std.mem.tokenizeAny(u8, line[7..], " \t");
            _ = it.next() orelse continue; // atom index
            const sym = it.next() orelse continue;
            if (std.ascii.eqlIgnoreCase(sym, "H") or std.ascii.eqlIgnoreCase(sym, "D")) continue;
            const xs = it.next() orelse continue;
            const ys = it.next() orelse continue;
            const zs = it.next() orelse continue;
            const xv = std.fmt.parseFloat(f64, xs) catch continue;
            const yv = std.fmt.parseFloat(f64, ys) catch continue;
            const zv = std.fmt.parseFloat(f64, zs) catch continue;
            try coords.append(allocator, .{ xv, yv, zv });
        }
        return coords.toOwnedSlice(allocator);
    }

    // V2000 counts line: first 3 chars = atom count.
    if (counts_line.len < 3) return coords.toOwnedSlice(allocator);
    const n_atoms = std.fmt.parseInt(usize, std.mem.trim(u8, counts_line[0..3], " "), 10) catch return coords.toOwnedSlice(allocator);
    for (0..n_atoms) |_| {
        const raw = lines.next() orelse break;
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (line.len < 34) continue;
        const xv = std.fmt.parseFloat(f64, std.mem.trim(u8, line[0..10], " ")) catch continue;
        const yv = std.fmt.parseFloat(f64, std.mem.trim(u8, line[10..20], " ")) catch continue;
        const zv = std.fmt.parseFloat(f64, std.mem.trim(u8, line[20..30], " ")) catch continue;
        const sym_end = @min(line.len, 34);
        const sym = std.mem.trim(u8, line[31..sym_end], " ");
        if (std.ascii.eqlIgnoreCase(sym, "H") or std.ascii.eqlIgnoreCase(sym, "D")) continue;
        try coords.append(allocator, .{ xv, yv, zv });
    }
    return coords.toOwnedSlice(allocator);
}

/// Parse a comma-separated residue list (`"A:42,A_2:150,B:12A"`).
/// Returned `ResidueSpec.chain` slices borrow from `spec_str`.
pub fn parseResidueList(allocator: Allocator, spec_str: []const u8) ![]region_mod.ResidueSpec {
    var out: std.ArrayList(region_mod.ResidueSpec) = .empty;
    errdefer out.deinit(allocator);
    var it = std.mem.tokenizeScalar(u8, spec_str, ',');
    while (it.next()) |raw_tok| {
        const tok = std.mem.trim(u8, raw_tok, " \t");
        if (tok.len == 0) continue;
        if (parseOneResidueSpec(tok)) |sp| {
            try out.append(allocator, sp);
        }
    }
    return out.toOwnedSlice(allocator);
}

pub fn parseOneResidueSpec(tok: []const u8) ?region_mod.ResidueSpec {
    const colon = std.mem.lastIndexOfScalar(u8, tok, ':') orelse return null;
    const chain = std.mem.trim(u8, tok[0..colon], " ");
    const rest = std.mem.trim(u8, tok[colon + 1 ..], " ");
    if (chain.len == 0 or rest.len == 0) return null;

    var seq_str = rest;
    var ins_code: u8 = 0;
    const last = rest[rest.len - 1];
    if (std.ascii.isAlphabetic(last)) {
        ins_code = last;
        seq_str = rest[0 .. rest.len - 1];
    }
    const seq = std.fmt.parseInt(i32, seq_str, 10) catch return null;
    return .{ .chain = chain, .seq = seq, .ins_code = ins_code };
}

// ===== High-Level Single-Structure Multi-Mode Profiling =====

pub const SingleTargetInput = struct {
    entry_id: []const u8,
    pocket_id: []const u8 = "pocket_1",
    pocket_class: []const u8 = "",
    ligand_coords: []const [3]f64 = &.{},
    /// Optional rich ligand data (elements, comp_id, residue indices, parsed Mol) for
    /// Layer 2 (`--with-interaction`) and Layer 3 (`--with-ligand`).
    ligand_data: ?*const LigandData = null,
    residues: []const region_mod.ResidueSpec = &.{},
};

fn countReceptorResidues(s: *const Structure) i32 {
    var cnt: i32 = 0;
    for (0..s.residueCount()) |r| {
        if (!s.res_is_hetatm[r] and !structure_mod.isWater(s.resCompId(r))) cnt += 1;
    }
    return cnt;
}

/// Run `pocket-profile` on a single parsed `Structure` in `ligand`, `residues`, `denovo`, or `both` mode.
pub fn profileStructure(
    allocator: Allocator,
    io: std.Io,
    s: *const Structure,
    input: SingleTargetInput,
    opts: ProfileOptions,
    fgw_cloud_path: ?[]const u8,
) ![]SevenAxisProfile {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);

    // Resolve effective ligand coordinates & rich ligand data.
    const eff_lig_coords: []const [3]f64 = if (input.ligand_coords.len > 0)
        input.ligand_coords
    else if (input.ligand_data) |ld|
        ld.coords
    else
        &.{};

    var synth_lig: ?LigandData = null;
    defer if (synth_lig) |*sl| sl.deinit();
    const eff_lig_data: ?*const LigandData = if (input.ligand_data) |ld|
        ld
    else if (eff_lig_coords.len > 0 and (opts.with_interaction or opts.with_ligand)) blk: {
        const z_arr = try allocator.alloc(u8, eff_lig_coords.len);
        errdefer allocator.free(z_arr);
        @memset(z_arr, 6);
        synth_lig = .{
            .allocator = allocator,
            .coords = try allocator.dupe([3]f64, eff_lig_coords),
            .atomic_nums = z_arr,
        };
        break :blk &synth_lig.?;
    } else null;

    const exclude_mask: ?[]bool = if (eff_lig_data) |ld| try buildExcludeMask(allocator, s, ld) else null;
    defer if (exclude_mask) |m| allocator.free(m);

    // If the target ligand is a polymer chain (e.g. short peptide), build a clean
    // uncut receptor structure excluding that ligand chain for Layer 1 & uncut NMA.
    var rec_without_poly_lig: ?Structure = null;
    defer if (rec_without_poly_lig) |*rs| rs.deinit();
    const full_rec_s: *const Structure = if (eff_lig_data != null and eff_lig_data.?.is_polymer_ligand and exclude_mask != null) blk: {
        const keep = try allocator.alloc(bool, s.residueCount());
        defer allocator.free(keep);
        for (0..s.residueCount()) |r| {
            keep[r] = !s.res_is_hetatm[r] and !structure_mod.isWater(s.resCompId(r)) and !exclude_mask.?[r];
        }
        rec_without_poly_lig = try s.sliceResidues(allocator, keep);
        break :blk &rec_without_poly_lig.?;
    } else s;

    const full_n_protein_res: i32 = countReceptorResidues(full_rec_s);

    // Unified Local-Shell + Uncut-Complex NMA path when `local_shell_radius > 0` and ligand target present.
    const want_shell = opts.local_shell_radius > 0.0 and eff_lig_coords.len > 0 and (opts.mode == .ligand or opts.mode == .both);
    var sliced_shell: ?Structure = null;
    defer if (sliced_shell) |*ss| ss.deinit();
    var uncut_nma: ?UncutNmaHub = null;
    defer if (uncut_nma) |*un| un.deinit();

    var use_shell = false;
    var shell_n_res: i32 = 0;
    if (want_shell) {
        var sl = try s.sliceLocalShell(allocator, eff_lig_coords, opts.local_shell_radius, exclude_mask);
        if (sl.residueCount() >= 4) {
            shell_n_res = @intCast(sl.residueCount());
            sliced_shell = sl;
            use_shell = true;
            if (opts.with_nma) {
                uncut_nma = try UncutNmaHub.init(allocator, full_rec_s, opts);
            }
        } else {
            sl.deinit();
            // Never fall back to full-complex hub on large assemblies when local-shell was requested
            if (full_n_protein_res > 500) return &.{};
        }
    }

    var local_opts = opts;
    if (use_shell) local_opts.with_nma = false;

    const hub_struct: *const Structure = if (use_shell) &sliced_shell.? else full_rec_s;
    var hub = try StructureProfileHub.init(allocator, hub_struct, local_opts);
    defer hub.deinit();

    var results: std.ArrayList(SevenAxisProfile) = .empty;
    errdefer {
        for (results.items) |*r| r.deinit();
        results.deinit(allocator);
    }

    var fgw_exported = false;
    const exportFgwToFile = struct {
        fn openAndRun(
            alloc: Allocator,
            io_h: std.Io,
            hub_ptr: *const StructureProfileHub,
            target: region_mod.RegionTarget,
            meta: StructureProfileHub.ProfileMeta,
            path_opt: ?[]const u8,
            exported_flag: *bool,
        ) !SevenAxisProfile {
            if (path_opt) |fp| {
                if (!exported_flag.*) {
                    exported_flag.* = true;
                    const is_jsonl = std.ascii.endsWithIgnoreCase(fp, ".jsonl") or std.ascii.endsWithIgnoreCase(fp, ".ndjson");
                    const f = try std.Io.Dir.cwd().createFile(io_h, fp, .{});
                    defer f.close(io_h);
                    var buf: [64 * 1024]u8 = undefined;
                    var fw = f.writerStreaming(io_h, &buf);
                    const prof = try hub_ptr.profileOne(
                        alloc,
                        target,
                        meta,
                        if (!is_jsonl) &fw.interface else null,
                        if (is_jsonl) &fw.interface else null,
                    );
                    try fw.interface.flush();
                    return prof;
                }
            }
            return hub_ptr.profileOne(alloc, target, meta, null, null);
        }
    }.openAndRun;

    // 1. Anchored mode(s): `ligand`, `residues`, or `both`
    if (opts.mode == .ligand or (opts.mode == .both and eff_lig_coords.len > 0)) {
        if (eff_lig_coords.len > 0) {
            var mname_buf: [32]u8 = undefined;
            const mname = std.fmt.bufPrint(&mname_buf, "ligand_{d:.1}A", .{opts.cutoff}) catch "ligand";
            const target1: region_mod.RegionTarget = .{ .ligand_coords = .{ .coords = eff_lig_coords, .cutoff = opts.cutoff } };
            var prof = try exportFgwToFile(allocator, io, &hub, target1, .{
                .pocket_id = input.pocket_id,
                .entry_id = input.entry_id,
                .pocket_class = input.pocket_class,
                .mode = "ligand",
                .source_method = mname,
                .rank = 1,
                .cutoff = opts.cutoff,
                .fgw_max_points = opts.fgw_max_points,
            }, fgw_cloud_path, &fgw_exported);
            errdefer prof.deinit();
            if (use_shell) {
                prof.n_protein_res = full_n_protein_res;
                prof.shell_radius_a = opts.local_shell_radius;
                prof.shell_n_res = shell_n_res;
                if (uncut_nma) |*un| try un.applyNma(allocator, target1, &prof);
            }
            try populateExtraLayers(allocator, s, eff_lig_data, exclude_mask, opts, &prof);
            try results.append(allocator, prof);

            if (opts.secondary_cutoff) |cut2| {
                var m2_buf: [32]u8 = undefined;
                const m2 = std.fmt.bufPrint(&m2_buf, "ligand_{d:.1}A", .{cut2}) catch "ligand_2";
                const target2: region_mod.RegionTarget = .{ .ligand_coords = .{ .coords = eff_lig_coords, .cutoff = cut2 } };
                var prof2 = try hub.profileOne(allocator, target2, .{
                    .pocket_id = input.pocket_id,
                    .entry_id = input.entry_id,
                    .pocket_class = input.pocket_class,
                    .mode = "ligand",
                    .source_method = m2,
                    .rank = 1,
                    .cutoff = cut2,
                    .fgw_max_points = opts.fgw_max_points,
                }, null, null);
                errdefer prof2.deinit();
                if (use_shell) {
                    prof2.n_protein_res = full_n_protein_res;
                    prof2.shell_radius_a = opts.local_shell_radius;
                    prof2.shell_n_res = shell_n_res;
                    if (uncut_nma) |*un| try un.applyNma(allocator, target2, &prof2);
                }
                try populateExtraLayers(allocator, s, eff_lig_data, exclude_mask, opts, &prof2);
                try results.append(allocator, prof2);
            }
        }
    }

    if (opts.mode == .residues or (opts.mode == .both and eff_lig_coords.len == 0 and input.residues.len > 0)) {
        if (input.residues.len > 0) {
            const prof = try exportFgwToFile(allocator, io, &hub, .{
                .residues = input.residues,
            }, .{
                .pocket_id = input.pocket_id,
                .entry_id = input.entry_id,
                .pocket_class = input.pocket_class,
                .mode = "residues",
                .source_method = "residues",
                .rank = 1,
                .fgw_max_points = opts.fgw_max_points,
            }, fgw_cloud_path, &fgw_exported);
            try results.append(allocator, prof);
        }
    }

    // 2. De-novo mode: `denovo` or `both`
    if (opts.mode == .denovo or opts.mode == .both) {
        const pipe_params: zpocket.PipelineParams = .{
            .detector = opts.denovo_method,
            .scorer = zpocket.model.params.defaultScorerForDetector(opts.denovo_method),
            .n_threads = @max(1, opts.n_threads),
        };
        const det_dv = hub.views.detectionView();
        var det = try zpocket.detectPockets(allocator, det_dv, det_dv, pipe_params);
        defer det.deinit();

        const n_emit = @min(det.pockets.len, opts.top_n);
        for (det.pockets[0..n_emit], 0..) |*p, pi| {
            var pid_buf: [64]u8 = undefined;
            const pid = if (opts.mode == .denovo)
                std.fmt.bufPrint(&pid_buf, "{s}_p{d}", .{ input.entry_id, pi + 1 }) catch "pocket"
            else
                std.fmt.bufPrint(&pid_buf, "{s}_denovo_{d}", .{ input.pocket_id, pi + 1 }) catch "denovo";

            var prof = try exportFgwToFile(allocator, io, &hub, .{
                .candidate = .{ .pocket = p, .spheres = det.spheres },
            }, .{
                .pocket_id = pid,
                .entry_id = input.entry_id,
                .pocket_class = input.pocket_class,
                .mode = "denovo",
                .source_method = opts.denovo_method.name(),
                .rank = @intCast(pi + 1),
                .score = p.score,
                .drug_score = p.drug_score,
                .fgw_max_points = opts.fgw_max_points,
            }, fgw_cloud_path, &fgw_exported);
            errdefer prof.deinit();
            if (use_shell) {
                prof.n_protein_res = full_n_protein_res;
                prof.shell_radius_a = opts.local_shell_radius;
                prof.shell_n_res = shell_n_res;
                if (uncut_nma) |*un| {
                    var res_specs = try allocator.alloc(region_mod.ResidueSpec, p.lining_residues.len);
                    defer allocator.free(res_specs);
                    for (p.lining_residues, 0..) |lr, ri| {
                        res_specs[ri] = .{ .chain = lr.auth_asym_id.slice(), .seq = lr.auth_seq_id, .ins_code = lr.ins_code };
                    }
                    try un.applyNma(allocator, .{ .residues = res_specs }, &prof);
                }
            }
            try results.append(allocator, prof);
        }
    }

    const elapsed_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) / 1_000_000.0;
    for (results.items) |*r| r.elapsed_ms = elapsed_ms;

    return results.toOwnedSlice(allocator);
}

// ===== LPT Parallel Batch Manifest Engine (`--batch <manifest.jsonl>`) =====

const ManifestItem = struct {
    index: usize,
    pocket_id: []u8,
    entry_id: []u8,
    pocket_class: []u8,
    receptor_path: []u8,
    ligand_chain: ?[]u8 = null,
    ligand_resseq: ?i32 = null,
    /// `zbiokit catalog` `events.jsonl` fields
    ligand_asym_id: ?[]u8 = null,
    ligand_comp_id: ?[]u8 = null,
    centroid_hint: ?[3]f64 = null,
    primary_model_num: ?i32 = null,
    n_contact_entities_hint: ?i32 = null,
    ligand_coords: [][3]f64 = &.{},
    residues_4_5: []OwnedResSpec = &.{},
    residues_6_0: []OwnedResSpec = &.{},

    fn deinit(self: *ManifestItem, allocator: Allocator) void {
        allocator.free(self.pocket_id);
        allocator.free(self.entry_id);
        allocator.free(self.pocket_class);
        allocator.free(self.receptor_path);
        if (self.ligand_chain) |lc| allocator.free(lc);
        if (self.ligand_asym_id) |la| allocator.free(la);
        if (self.ligand_comp_id) |lc| allocator.free(lc);
        if (self.ligand_coords.len > 0) allocator.free(self.ligand_coords);
        for (self.residues_4_5) |r| allocator.free(r.chain);
        if (self.residues_4_5.len > 0) allocator.free(self.residues_4_5);
        for (self.residues_6_0) |r| allocator.free(r.chain);
        if (self.residues_6_0.len > 0) allocator.free(self.residues_6_0);
    }
};

const OwnedResSpec = struct {
    chain: []u8,
    seq: i32,
    ins_code: u8 = 0,
};

fn parseManifestJsonl(allocator: Allocator, text: []const u8) ![]ManifestItem {
    var items: std.ArrayList(ManifestItem) = .empty;
    errdefer {
        for (items.items) |*it| it.deinit(allocator);
        items.deinit(allocator);
    }

    var lines = std.mem.splitScalar(u8, text, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;

        var parsed = std.json.parseFromSlice(std.json.Value, allocator, line, .{}) catch continue;
        defer parsed.deinit();
        if (parsed.value != .object) continue;
        const obj = parsed.value.object;

        const rec_path = getJsonString(obj, "receptor_cif") orelse
            getJsonString(obj, "source_file") orelse
            getJsonString(obj, "structure") orelse
            getJsonString(obj, "input") orelse
            getJsonString(obj, "complex_cif") orelse continue;

        const pid_raw = getJsonString(obj, "pocket_id") orelse
            getJsonString(obj, "event_id") orelse
            getJsonString(obj, "id") orelse std.fs.path.stem(rec_path);
        const eid_raw = getJsonString(obj, "pdbid") orelse
            getJsonString(obj, "entry_id") orelse pid_raw;
        const pcls_raw = getJsonString(obj, "pocket_class") orelse
            getJsonString(obj, "class") orelse
            getJsonString(obj, "ligand_kind") orelse "";

        var item = ManifestItem{
            .index = items.items.len,
            .pocket_id = try allocator.dupe(u8, pid_raw),
            .entry_id = try allocator.dupe(u8, eid_raw),
            .pocket_class = try allocator.dupe(u8, pcls_raw),
            .receptor_path = try allocator.dupe(u8, rec_path),
        };
        errdefer item.deinit(allocator);

        if (getJsonString(obj, "ligand_chain")) |lc| {
            item.ligand_chain = try allocator.dupe(u8, lc);
        }
        if (obj.get("ligand_resseq")) |v| {
            if (v == .integer) item.ligand_resseq = @intCast(v.integer);
        }
        if (getJsonString(obj, "ligand_asym_id")) |la| {
            item.ligand_asym_id = try allocator.dupe(u8, la);
        }
        if (getJsonString(obj, "ligand_comp_id")) |lc| {
            item.ligand_comp_id = try allocator.dupe(u8, lc);
        }
        if (obj.get("primary_model_num")) |v| {
            if (v == .integer) item.primary_model_num = @intCast(v.integer);
        }
        if (obj.get("n_contact_entities_4_5a")) |v| {
            if (v == .integer) item.n_contact_entities_hint = @intCast(v.integer);
        }
        if (obj.get("centroid_x")) |vx| {
            if (obj.get("centroid_y")) |vy| {
                if (obj.get("centroid_z")) |vz| {
                    if (jsonAsFloat(vx)) |cx| {
                        if (jsonAsFloat(vy)) |cy| {
                            if (jsonAsFloat(vz)) |cz| {
                                item.centroid_hint = .{ cx, cy, cz };
                            }
                        }
                    }
                }
            }
        }

        // `ligand_heavy_atom_coords`: [[x, y, z], ...]
        if (obj.get("ligand_heavy_atom_coords")) |v| {
            if (v == .array and v.array.items.len > 0) {
                var coords: std.ArrayList([3]f64) = .empty;
                errdefer coords.deinit(allocator);
                for (v.array.items) |pt| {
                    if (pt == .array and pt.array.items.len >= 3) {
                        const x = jsonAsFloat(pt.array.items[0]) orelse continue;
                        const y = jsonAsFloat(pt.array.items[1]) orelse continue;
                        const z = jsonAsFloat(pt.array.items[2]) orelse continue;
                        try coords.append(allocator, .{ x, y, z });
                    }
                }
                item.ligand_coords = try coords.toOwnedSlice(allocator);
            }
        }

        // `lining_residues_4_5A` / `lining_residues_6_0A` / `residues`
        item.residues_4_5 = try parseJsonResArray(allocator, obj.get("lining_residues_4_5A") orelse obj.get("residues"));
        item.residues_6_0 = try parseJsonResArray(allocator, obj.get("lining_residues_6_0A"));

        try items.append(allocator, item);
    }

    return items.toOwnedSlice(allocator);
}

fn getJsonString(obj: std.json.ObjectMap, key: []const u8) ?[]const u8 {
    const v = obj.get(key) orelse return null;
    return switch (v) {
        .string => |s| if (s.len > 0) s else null,
        else => null,
    };
}

fn jsonAsFloat(v: std.json.Value) ?f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        else => null,
    };
}

fn parseJsonResArray(allocator: Allocator, val_opt: ?std.json.Value) ![]OwnedResSpec {
    const val = val_opt orelse return allocator.alloc(OwnedResSpec, 0);
    if (val != .array or val.array.items.len == 0) return allocator.alloc(OwnedResSpec, 0);
    var out: std.ArrayList(OwnedResSpec) = .empty;
    errdefer {
        for (out.items) |r| allocator.free(r.chain);
        out.deinit(allocator);
    }
    for (val.array.items) |el| {
        if (el == .string) {
            if (parseOneResidueSpec(el.string)) |sp| {
                try out.append(allocator, .{
                    .chain = try allocator.dupe(u8, sp.chain),
                    .seq = sp.seq,
                    .ins_code = sp.ins_code,
                });
            }
        }
    }
    return out.toOwnedSlice(allocator);
}

/// LPT parallel batch execution over a JSONL manifest (`atlas_cohort.jsonl` or `zbiokit catalog` `events.jsonl`).
/// Groups entries sharing the exact same `(receptor_path, primary_model_num)` so each protein
/// structure + uncut-complex NMA / physics context is computed ONCE, sorts groups by
/// descending file size (Longest Processing Time first), and returns profiles in exact
/// deterministic manifest order (bit-identical across thread counts).
pub fn runBatchManifest(
    allocator: Allocator,
    io: std.Io,
    manifest_path: []const u8,
    opts: ProfileOptions,
    export_fgw_dir: ?[]const u8,
) ![]SevenAxisProfile {
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, manifest_path, 256 * 1024 * 1024);
    defer allocator.free(raw);

    const items = try parseManifestJsonl(allocator, raw);
    defer {
        for (items) |*it| it.deinit(allocator);
        allocator.free(items);
    }
    if (items.len == 0) return allocator.alloc(SevenAxisProfile, 0);

    if (export_fgw_dir) |dir| {
        std.Io.Dir.cwd().createDirPath(io, dir) catch {};
    }

    // Group manifest indices by `(receptor_path, model_num)` to parse & run uncut NMA ONCE per receptor.
    const Group = struct {
        path: []const u8,
        model_num: ?i32,
        file_size: u64,
        item_indices: std.ArrayList(usize) = .empty,
    };
    var group_map: std.StringHashMapUnmanaged(usize) = .empty;
    defer {
        var kit = group_map.keyIterator();
        while (kit.next()) |kp| allocator.free(kp.*);
        group_map.deinit(allocator);
    }
    var groups: std.ArrayList(Group) = .empty;
    defer {
        for (groups.items) |*g| g.item_indices.deinit(allocator);
        groups.deinit(allocator);
    }

    for (items, 0..) |*it, idx| {
        const mnum = it.primary_model_num;
        const gkey = try std.fmt.allocPrint(allocator, "{s}\x00{d}", .{ it.receptor_path, mnum orelse 0 });
        if (group_map.get(gkey)) |gi| {
            allocator.free(gkey);
            try groups.items[gi].item_indices.append(allocator, idx);
        } else {
            const gi = groups.items.len;
            const fsz: u64 = if (std.Io.Dir.cwd().statFile(io, it.receptor_path, .{})) |st| st.size else |_| 0;
            try groups.append(allocator, .{ .path = it.receptor_path, .model_num = mnum, .file_size = fsz });
            try groups.items[gi].item_indices.append(allocator, idx);
            try group_map.put(allocator, gkey, gi);
        }
    }

    // LPT schedule: sort groups descending by file size (tie-break by path, then model_num).
    std.mem.sort(Group, groups.items, {}, struct {
        fn lt(_: void, a: Group, b: Group) bool {
            if (a.file_size != b.file_size) return a.file_size > b.file_size;
            const ord = std.mem.order(u8, a.path, b.path);
            if (ord != .eq) return ord == .lt;
            return (a.model_num orelse 0) < (b.model_num orelse 0);
        }
    }.lt);

    const per_item_results = try allocator.alloc(?SevenAxisProfile, items.len);
    defer {
        for (per_item_results) |*slot| {
            if (slot.*) |*p| p.deinit();
        }
        allocator.free(per_item_results);
    }
    @memset(per_item_results, null);

    // Parallelize across protein groups (inner per-protein threads = 1 to avoid oversubscription).
    var worker_opts = opts;
    const outer_threads = @max(1, @min(opts.n_threads, @as(u32, @intCast(groups.items.len))));
    if (outer_threads > 1) worker_opts.n_threads = 1;

    const BatchCtx = struct {
        allocator: Allocator,
        io: std.Io,
        items: []const ManifestItem,
        groups: []const Group,
        opts: ProfileOptions,
        fgw_dir: ?[]const u8,
        out_slots: []?SevenAxisProfile,

        fn run(ctx: @This(), start: usize, end: usize) void {
            for (start..end) |gi| {
                const grp = &ctx.groups[gi];
                processGroup(ctx.allocator, ctx.io, grp.path, grp.model_num, grp.item_indices.items, ctx.items, ctx.opts, ctx.fgw_dir, ctx.out_slots);
            }
        }
    };

    try commons.thread.parallelForRange(allocator, groups.items.len, .{
        .n_threads = outer_threads,
        .chunk_size = 1,
    }, BatchCtx{
        .allocator = allocator,
        .io = io,
        .items = items,
        .groups = groups.items,
        .opts = worker_opts,
        .fgw_dir = export_fgw_dir,
        .out_slots = per_item_results,
    }, BatchCtx.run);

    // Collect non-null profiles in exact canonical manifest order.
    var final_list: std.ArrayList(SevenAxisProfile) = .empty;
    errdefer {
        for (final_list.items) |*p| p.deinit();
        final_list.deinit(allocator);
    }
    for (per_item_results) |*slot| {
        if (slot.*) |prof| {
            try final_list.append(allocator, prof);
            slot.* = null; // transfer ownership
        }
    }
    return final_list.toOwnedSlice(allocator);
}

fn processGroup(
    allocator: Allocator,
    io: std.Io,
    receptor_path: []const u8,
    model_num: ?i32,
    item_indices: []const usize,
    items: []const ManifestItem,
    opts: ProfileOptions,
    fgw_dir: ?[]const u8,
    out_slots: []?SevenAxisProfile,
) void {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    var s = structure_mod.parseFile(allocator, io, receptor_path, .{
        .include_hetatm = true,
        .skip_water = !opts.with_interaction,
        .model_num = model_num,
    }) catch return;
    defer s.deinit();

    const full_n_protein_res: i32 = countReceptorResidues(&s);
    const use_local_shell = opts.local_shell_radius > 0.0;

    // Shared per-receptor hubs (computed ONCE per receptor across all binding events!):
    // - Local-shell mode: compute UncutNmaHub ONCE on the uncut full receptor (if --with-nma).
    // - Full-structure mode: compute full StructureProfileHub ONCE on the full receptor.
    var shared_uncut_nma: ?UncutNmaHub = null;
    defer if (shared_uncut_nma) |*un| un.deinit();
    var shared_full_hub: ?StructureProfileHub = null;
    defer if (shared_full_hub) |*fh| fh.deinit();

    if (use_local_shell) {
        if (opts.with_nma) {
            shared_uncut_nma = UncutNmaHub.init(allocator, &s, opts) catch null;
        }
    } else {
        shared_full_hub = StructureProfileHub.init(allocator, &s, opts) catch return;
    }

    for (item_indices) |ii| {
        const t_item = std.Io.Clock.Timestamp.now(io, .awake);
        const it = &items[ii];
        var res_specs_buf: std.ArrayList(region_mod.ResidueSpec) = .empty;
        defer res_specs_buf.deinit(allocator);

        // Resolve ligand data for this event (explicit coords, chain+resseq, or catalog asym+comp).
        var owned_lig: ?LigandData = null;
        defer if (owned_lig) |*ol| ol.deinit();

        if (it.ligand_coords.len > 0) {
            const z_arr = allocator.alloc(u8, it.ligand_coords.len) catch continue;
            @memset(z_arr, 6);
            const c_dup = allocator.dupe([3]f64, it.ligand_coords) catch {
                allocator.free(z_arr);
                continue;
            };
            const comp_dup: []u8 = if (it.ligand_comp_id) |cid| (allocator.dupe(u8, cid) catch {
                allocator.free(c_dup);
                allocator.free(z_arr);
                continue;
            }) else &.{};
            owned_lig = .{
                .allocator = allocator,
                .comp_id = comp_dup,
                .coords = c_dup,
                .atomic_nums = z_arr,
            };
        } else if (it.ligand_chain != null and it.ligand_resseq != null) {
            owned_lig = extractLigandDataFromStructure(allocator, &s, it.ligand_chain.?, it.ligand_resseq.?) catch null;
        } else if (it.ligand_asym_id) |asym| {
            owned_lig = extractLigandDataByAsym(allocator, &s, asym, it.ligand_comp_id, it.centroid_hint) catch null;
        }

        const lig_ptr: ?*const LigandData = if (owned_lig) |*ol| ol else null;
        const has_lig = (lig_ptr != null and lig_ptr.?.coords.len > 0);
        const exclude_mask: ?[]bool = if (lig_ptr) |lp| (buildExcludeMask(allocator, &s, lp) catch null) else null;
        defer if (exclude_mask) |m| allocator.free(m);

        var target: region_mod.RegionTarget = undefined;
        var mode_str: []const u8 = "ligand";
        var method_buf: [32]u8 = undefined;
        var method_str: []const u8 = "ligand_4.5A";
        var used_cutoff: f64 = opts.cutoff;

        if (has_lig and opts.mode != .residues) {
            target = .{ .ligand_coords = .{ .coords = lig_ptr.?.coords, .cutoff = opts.cutoff } };
            mode_str = "ligand";
            method_str = std.fmt.bufPrint(&method_buf, "ligand_{d:.1}A", .{opts.cutoff}) catch "ligand";
        } else {
            const src_res = if (opts.cutoff >= 5.5 and it.residues_6_0.len > 0)
                it.residues_6_0
            else if (it.residues_4_5.len > 0)
                it.residues_4_5
            else
                it.residues_6_0;
            for (src_res) |r| {
                res_specs_buf.append(allocator, .{ .chain = r.chain, .seq = r.seq, .ins_code = r.ins_code }) catch continue;
            }
            if (res_specs_buf.items.len == 0) continue;
            target = .{ .residues = res_specs_buf.items };
            mode_str = "residues";
            method_str = if (opts.cutoff >= 5.5 and it.residues_6_0.len > 0) "residues_6.0A" else "residues_4.5A";
            used_cutoff = if (opts.cutoff >= 5.5) 6.0 else 4.5;
        }

        var fgw_file_opt: ?std.Io.File = null;
        var fgw_buf: [32 * 1024]u8 = undefined;
        var fgw_fw: std.Io.File.Writer = undefined;
        var fgw_w: ?*std.Io.Writer = null;
        if (fgw_dir) |dir| {
            var fname_buf: [256]u8 = undefined;
            const fname = std.fmt.bufPrint(&fname_buf, "{s}/{s}.csv", .{ dir, it.pocket_id }) catch null;
            if (fname) |fp| {
                if (std.Io.Dir.cwd().createFile(io, fp, .{})) |f| {
                    fgw_file_opt = f;
                    fgw_fw = f.writerStreaming(io, &fgw_buf);
                    fgw_w = &fgw_fw.interface;
                } else |_| {}
            }
        }
        defer {
            if (fgw_w != null) fgw_fw.interface.flush() catch {};
            if (fgw_file_opt) |f| f.close(io);
        }

        const meta: StructureProfileHub.ProfileMeta = .{
            .pocket_id = it.pocket_id,
            .entry_id = it.entry_id,
            .pocket_class = it.pocket_class,
            .mode = mode_str,
            .source_method = method_str,
            .rank = 1,
            .cutoff = used_cutoff,
            .fgw_max_points = opts.fgw_max_points,
        };

        var prof_opt: ?SevenAxisProfile = null;
        if (use_local_shell and has_lig and opts.mode != .residues) {
            var sliced = s.sliceLocalShell(allocator, lig_ptr.?.coords, opts.local_shell_radius, exclude_mask) catch continue;
            defer sliced.deinit();
            if (sliced.residueCount() >= 4) {
                var local_opts = opts;
                local_opts.with_nma = false;
                var local_hub = StructureProfileHub.init(allocator, &sliced, local_opts) catch continue;
                defer local_hub.deinit();
                if (local_hub.profileOne(allocator, target, meta, fgw_w, null)) |pv| {
                    var p = pv;
                    const eff_full_res: i32 = if (lig_ptr.?.is_polymer_ligand)
                        @max(0, full_n_protein_res - @as(i32, @intCast(lig_ptr.?.source_res_indices.len)))
                    else
                        full_n_protein_res;
                    p.n_protein_res = eff_full_res;
                    p.shell_radius_a = opts.local_shell_radius;
                    p.shell_n_res = @intCast(sliced.residueCount());
                    if (opts.with_nma) {
                        if (lig_ptr.?.is_polymer_ligand and exclude_mask != null) {
                            const keep = allocator.alloc(bool, s.residueCount()) catch null;
                            if (keep) |k| {
                                defer allocator.free(k);
                                for (0..s.residueCount()) |r| {
                                    k[r] = !s.res_is_hetatm[r] and !structure_mod.isWater(s.resCompId(r)) and !exclude_mask.?[r];
                                }
                                if (s.sliceResidues(allocator, k)) |rec_only_val| {
                                    var rec_only = rec_only_val;
                                    defer rec_only.deinit();
                                    if (UncutNmaHub.init(allocator, &rec_only, opts)) |un_val| {
                                        var un = un_val;
                                        defer un.deinit();
                                        un.applyNma(allocator, target, &p) catch {};
                                    } else |_| {}
                                } else |_| {}
                            }
                        } else if (shared_uncut_nma) |*un| {
                            un.applyNma(allocator, target, &p) catch {};
                        }
                    }
                    prof_opt = p;
                } else |_| {}
            } else if (full_n_protein_res <= 500) {
                // Tiny receptor fallback -> full hub (never fall back on large assemblies!)
                if (shared_full_hub == null) {
                    shared_full_hub = StructureProfileHub.init(allocator, &s, opts) catch continue;
                }
                if (shared_full_hub.?.profileOne(allocator, target, meta, fgw_w, null)) |pv| {
                    prof_opt = pv;
                } else |_| {}
            }
        } else {
            if (use_local_shell and full_n_protein_res > 500) continue;
            if (lig_ptr != null and lig_ptr.?.is_polymer_ligand and exclude_mask != null) {
                const keep = allocator.alloc(bool, s.residueCount()) catch continue;
                defer allocator.free(keep);
                for (0..s.residueCount()) |r| {
                    keep[r] = !s.res_is_hetatm[r] and !structure_mod.isWater(s.resCompId(r)) and !exclude_mask.?[r];
                }
                var rec_only = s.sliceResidues(allocator, keep) catch continue;
                defer rec_only.deinit();
                var poly_hub = StructureProfileHub.init(allocator, &rec_only, opts) catch continue;
                defer poly_hub.deinit();
                if (poly_hub.profileOne(allocator, target, meta, fgw_w, null)) |pv| {
                    prof_opt = pv;
                } else |_| {}
            } else {
                if (shared_full_hub == null) {
                    shared_full_hub = StructureProfileHub.init(allocator, &s, opts) catch continue;
                }
                if (shared_full_hub.?.profileOne(allocator, target, meta, fgw_w, null)) |pv| {
                    prof_opt = pv;
                } else |_| {}
            }
        }

        if (prof_opt) |*prof| {
            populateExtraLayers(allocator, &s, lig_ptr, exclude_mask, opts, prof) catch {};
            const elapsed_item = @as(f64, @floatFromInt(t_item.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) / 1_000_000.0;
            const shared_ms = @as(f64, @floatFromInt(t0.durationTo(t_item).raw.nanoseconds)) /
                (1_000_000.0 * @as(f64, @floatFromInt(@max(item_indices.len, 1))));
            prof.elapsed_ms = elapsed_item + shared_ms;
            out_slots[ii] = prof.*;
        }
    }
}

// ===== JSON, JSONL, CSV & Snappy-Compressed Apache Parquet Writers =====

fn writeOptFloat(jw: *JsonWriter, key: []const u8, val: ?f64) !void {
    if (val) |v| {
        if (math.isFinite(v)) {
            try jw.fieldFloat(key, v);
        } else {
            try jw.fieldNull(key);
        }
    } else {
        try jw.fieldNull(key);
    }
}

fn writeOptInt(jw: *JsonWriter, key: []const u8, val: ?i32) !void {
    if (val) |v| {
        try jw.fieldInt(key, v);
    } else {
        try jw.fieldNull(key);
    }
}

pub fn writeProfileObject(jw: *JsonWriter, p: *const SevenAxisProfile) !void {
    try jw.beginObject();
    try jw.fieldString("pocket_id", p.pocket_id);
    try jw.fieldString("entry_id", p.entry_id);
    try jw.fieldString("pocket_class", p.pocket_class);
    try jw.fieldString("mode", p.mode);
    try jw.fieldString("source_method", p.source_method);
    try jw.fieldInt("rank", p.rank);
    try jw.fieldFloat("score", p.score);
    try jw.fieldFloat("drug_score", p.drug_score);
    try jw.fieldFloat("cutoff", p.cutoff);
    try jw.fieldFloat("center_x", p.centroid[0]);
    try jw.fieldFloat("center_y", p.centroid[1]);
    try jw.fieldFloat("center_z", p.centroid[2]);
    try jw.fieldFloat("bounding_radius", p.bounding_radius);
    try jw.fieldInt("n_lining_atoms", p.n_lining_atoms);
    try jw.fieldInt("n_lining_residues", p.n_lining_residues);
    try jw.fieldInt("n_chains", p.n_chains);
    try jw.fieldInt("n_protein_res", p.n_protein_res);
    try jw.fieldFloat("protein_sasa", p.protein_sasa);
    try jw.fieldFloat("shell_radius_a", p.shell_radius_a);
    try jw.fieldInt("shell_n_res", p.shell_n_res);
    try jw.fieldFloat("elapsed_ms", p.elapsed_ms);

    // Axis 1
    try jw.fieldFloat("volume", p.volume);
    try jw.fieldFloat("surface_area", p.surface_area);
    try jw.fieldFloat("convex_hull_volume", p.convex_hull_volume);
    try jw.fieldFloat("sphericity", p.sphericity);
    try jw.fieldFloat("elongation", p.elongation);
    try jw.fieldFloat("flatness", p.flatness);
    try jw.fieldFloat("anisotropy", p.anisotropy);
    try jw.fieldFloat("rugosity", p.rugosity);
    try jw.fieldFloat("shape_index_mean", p.shape_index_mean);
    try jw.fieldFloat("shape_index_p10", p.shape_index_p10);
    try jw.fieldFloat("curvedness_mean", p.curvedness_mean);
    try jw.fieldFloat("depth_max", p.depth_max);
    try jw.fieldFloat("depth_mean", p.depth_mean);
    try jw.fieldFloat("enclosure", p.enclosure);
    try jw.fieldFloat("buriedness", p.buriedness);
    try jw.fieldFloat("radius_gyration", p.radius_gyration);
    try jw.fieldFloat("vol_norm_sasa", p.vol_norm_sasa);
    try jw.fieldFloat("area_norm_sasa", p.area_norm_sasa);
    try jw.fieldFloat("surf_apol_vdw14", p.surf_apol_vdw14);
    try jw.fieldFloat("surf_pol_vdw14", p.surf_pol_vdw14);
    try jw.fieldFloat("surf_vdw14", p.surf_vdw14);
    try jw.fieldInt("n_abpa", p.n_abpa);

    // Axis 2
    try jw.fieldBool("topo_matched", p.topo_matched);
    try jw.fieldBool("is_void", p.is_void);
    try jw.fieldFloat("flow_sa_volume", p.flow_sa_volume);
    try jw.fieldFloat("flow_sa_area", p.flow_sa_area);
    try jw.fieldInt("mouth_count", p.mouth_count);
    try jw.fieldFloat("mouth_area", p.mouth_area);
    try writeOptFloat(jw, "h2_birth", p.h2_birth);
    try writeOptFloat(jw, "h2_death", p.h2_death);
    try writeOptFloat(jw, "h2_persistence", p.h2_persistence);
    try writeOptFloat(jw, "tunnel_bottleneck", p.tunnel_bottleneck);
    try writeOptFloat(jw, "tunnel_length", p.tunnel_length);
    try writeOptFloat(jw, "tunnel_curvature", p.tunnel_curvature);

    // Axis 3
    try jw.fieldFloat("hydrophobicity_score", p.hydrophobicity_score);
    try jw.fieldFloat("prop_polar_atoms", p.prop_polar_atoms);
    try jw.fieldInt("polarity_score", p.polarity_score);
    try jw.fieldInt("charge_score", p.charge_score);
    try jw.fieldInt("n_hbd", p.n_hbd);
    try jw.fieldInt("n_hba", p.n_hba);
    try jw.fieldFloat("aromatic_res_frac", p.aromatic_res_frac);
    try jw.fieldFloat("charged_res_frac", p.charged_res_frac);
    try jw.fieldFloat("hydrophobic_res_frac", p.hydrophobic_res_frac);
    try jw.fieldInt("metal_coord_res_count", p.metal_coord_res_count);
    try jw.fieldFloat("mean_bfactor", p.mean_bfactor);
    try jw.fieldFloat("bfactor_z_mean", p.bfactor_z_mean);
    try jw.fieldFloat("probe_e_c_min", p.probe_e_c_min);
    try jw.fieldFloat("probe_e_c_mean", p.probe_e_c_mean);
    try jw.fieldFloat("probe_e_oa_min", p.probe_e_oa_min);
    try jw.fieldFloat("probe_e_oa_mean", p.probe_e_oa_mean);
    try jw.fieldFloat("probe_e_hd_min", p.probe_e_hd_min);
    try jw.fieldFloat("probe_e_hd_mean", p.probe_e_hd_mean);
    try jw.fieldFloat("probe_e_elec_mean", p.probe_e_elec_mean);
    try jw.fieldFloat("probe_e_elec_min", p.probe_e_elec_min);
    try jw.fieldFloat("probe_e_elec_max", p.probe_e_elec_max);
    try jw.fieldFloat("probe_helmholtz_min", p.probe_helmholtz_min);
    try jw.fieldFloat("probe_helmholtz_mean", p.probe_helmholtz_mean);
    try jw.fieldFloat("probe_helmholtz_sum", p.probe_helmholtz_sum);
    try jw.fieldBool("surf_computed", p.surf_computed);
    try writeOptFloat(jw, "ses_area", p.ses_area);
    try writeOptFloat(jw, "ses_volume", p.ses_volume);
    try writeOptFloat(jw, "ses_convex_frac", p.ses_convex_frac);
    try writeOptFloat(jw, "ses_toroidal_frac", p.ses_toroidal_frac);
    try writeOptFloat(jw, "ses_reentrant_frac", p.ses_reentrant_frac);
    try writeOptFloat(jw, "pocket_ses_area", p.pocket_ses_area);

    // Axis 4
    try jw.fieldBool("gbsa_computed", p.gbsa_computed);
    try writeOptFloat(jw, "born_radius_mean", p.born_radius_mean);
    try writeOptFloat(jw, "born_radius_max", p.born_radius_max);
    try writeOptFloat(jw, "born_radius_z", p.born_radius_z);
    try writeOptFloat(jw, "born_radius_rank", p.born_radius_rank);
    try writeOptFloat(jw, "polar_desolv_strain_sum", p.polar_desolv_strain_sum);
    try writeOptFloat(jw, "polar_desolv_strain_mean", p.polar_desolv_strain_mean);
    try writeOptFloat(jw, "polar_desolv_strain_max", p.polar_desolv_strain_max);
    try writeOptFloat(jw, "e_gb_protein", p.e_gb_protein);
    try writeOptFloat(jw, "e_coul_protein", p.e_coul_protein);
    try jw.fieldBool("pka_computed", p.pka_computed);
    try writeOptInt(jw, "pka_n_ionizable", p.pka_n_ionizable);
    try writeOptFloat(jw, "max_abs_dpka", p.max_abs_dpka);
    try writeOptFloat(jw, "mean_abs_dpka", p.mean_abs_dpka);
    try writeOptFloat(jw, "max_dpka_desolv", p.max_dpka_desolv);
    try writeOptInt(jw, "n_dpka_gt1_5", p.n_dpka_gt1_5);
    try writeOptFloat(jw, "activated_nuc_dpka", p.activated_nuc_dpka);

    // Axis 5
    try jw.fieldBool("nma_computed", p.nma_computed);
    try writeOptFloat(jw, "force_constant_mean", p.force_constant_mean);
    try writeOptFloat(jw, "force_constant_z", p.force_constant_z);
    try writeOptFloat(jw, "force_constant_rank", p.force_constant_rank);
    try writeOptFloat(jw, "rigidity_cv", p.rigidity_cv);
    try writeOptFloat(jw, "binding_leverage_unit", p.binding_leverage_unit);
    try writeOptFloat(jw, "binding_leverage_thermal", p.binding_leverage_thermal);
    try writeOptFloat(jw, "binding_leverage_z", p.binding_leverage_z);
    try writeOptFloat(jw, "binding_leverage_rank", p.binding_leverage_rank);
    try writeOptFloat(jw, "fast_dpa_entropy", p.fast_dpa_entropy);
    try writeOptFloat(jw, "fast_dpa_z", p.fast_dpa_z);
    try writeOptFloat(jw, "fast_dpa_rank", p.fast_dpa_rank);
    try writeOptFloat(jw, "prs_effectiveness_mean", p.prs_effectiveness_mean);
    try writeOptFloat(jw, "prs_effectiveness_z", p.prs_effectiveness_z);
    try writeOptFloat(jw, "prs_effectiveness_rank", p.prs_effectiveness_rank);
    try writeOptFloat(jw, "prs_sensitivity_mean", p.prs_sensitivity_mean);
    try writeOptFloat(jw, "prs_sensitivity_z", p.prs_sensitivity_z);
    try writeOptFloat(jw, "prs_sensitivity_rank", p.prs_sensitivity_rank);
    try writeOptFloat(jw, "msf_mean", p.msf_mean);
    try writeOptFloat(jw, "msf_z", p.msf_z);
    try writeOptFloat(jw, "msf_rank", p.msf_rank);
    try writeOptFloat(jw, "lrt_chi_open", p.lrt_chi_open);
    try writeOptFloat(jw, "lrt_coop_ratio", p.lrt_coop_ratio);
    try writeOptFloat(jw, "lrt_local_strain_ratio", p.lrt_local_strain_ratio);

    // Axis 6
    try jw.fieldFloat("dssp_helix_frac", p.dssp_helix_frac);
    try jw.fieldFloat("dssp_sheet_frac", p.dssp_sheet_frac);
    try jw.fieldFloat("dssp_coil_frac", p.dssp_coil_frac);
    try jw.fieldFloat("rama_favored_frac", p.rama_favored_frac);
    try jw.fieldFloat("rama_outlier_frac", p.rama_outlier_frac);
    try jw.fieldFloat("rama_mean_score", p.rama_mean_score);
    try jw.fieldFloat("rotamer_outlier_frac", p.rotamer_outlier_frac);
    try jw.fieldFloat("rotamer_mean_sd", p.rotamer_mean_sd);
    try jw.fieldInt("n_cis_peptides", p.n_cis_peptides);
    try jw.fieldFloat("max_bond_z", p.max_bond_z);
    try jw.fieldFloat("max_angle_z", p.max_angle_z);
    try jw.fieldBool("sasrank_computed", p.sasrank_computed);
    try writeOptFloat(jw, "sasrank_ligand_max", p.sasrank_ligand_max);
    try writeOptFloat(jw, "sasrank_ligand_mean", p.sasrank_ligand_mean);
    try writeOptFloat(jw, "sasrank_ligand_sum_p2", p.sasrank_ligand_sum_p2);
    try writeOptFloat(jw, "sasrank_cryptic_max", p.sasrank_cryptic_max);
    try writeOptFloat(jw, "sasrank_cryptic_mean", p.sasrank_cryptic_mean);
    try writeOptFloat(jw, "sasrank_cryptic_sum_p2", p.sasrank_cryptic_sum_p2);
    try jw.fieldBool("inflate_computed", p.inflate_computed);
    try writeOptFloat(jw, "inflate_score_max", p.inflate_score_max);
    try writeOptFloat(jw, "inflate_score_mean", p.inflate_score_mean);
    try writeOptFloat(jw, "inflate_lrt_chi_open", p.inflate_lrt_chi_open);
    try writeOptFloat(jw, "inflate_rotamer_gain", p.inflate_rotamer_gain);
    try writeOptFloat(jw, "inflate_dv_total", p.inflate_dv_total);

    // Axis 7
    try jw.fieldBool("di3_computed", p.di3_computed);
    try writeOptInt(jw, "di3_n_valid", p.di3_n_valid);
    try writeOptFloat(jw, "di3_entropy", p.di3_entropy);
    const dom = [1]u8{p.di3_dominant_state};
    try jw.fieldString("di3_dominant_state", &dom);
    try jw.fieldKey("di3_hist");
    try jw.beginArray();
    for (p.di3_hist) |h| try jw.writeInt(h);
    try jw.endArray();

    // Layer 2: Complex Interaction & Multi-Chain / Ternary Decomposition
    try jw.fieldBool("int_computed", p.int_computed);
    try writeOptFloat(jw, "int_bsa_total", p.int_bsa_total);
    try writeOptFloat(jw, "int_bsa_polar", p.int_bsa_polar);
    try writeOptFloat(jw, "int_bsa_apolar", p.int_bsa_apolar);
    try writeOptInt(jw, "int_n_hbonds", p.int_n_hbonds);
    try writeOptInt(jw, "int_n_salt_bridges", p.int_n_salt_bridges);
    try writeOptInt(jw, "int_n_pi_stack", p.int_n_pi_stack);
    try writeOptInt(jw, "int_n_hydrophobic", p.int_n_hydrophobic);
    try writeOptInt(jw, "int_n_halogen", p.int_n_halogen);
    try writeOptInt(jw, "int_n_metal_coord", p.int_n_metal_coord);
    try writeOptInt(jw, "int_n_bridging_waters", p.int_n_bridging_waters);
    try writeOptInt(jw, "int_n_clashes", p.int_n_clashes);
    try writeOptInt(jw, "int_n_contact_chains", p.int_n_contact_chains);
    try writeOptInt(jw, "int_n_contact_entities", p.int_n_contact_entities);
    try writeOptFloat(jw, "int_bsa_chain_dominant_frac", p.int_bsa_chain_dominant_frac);
    try writeOptFloat(jw, "int_direct_ppi_bsa", p.int_direct_ppi_bsa);
    try writeOptInt(jw, "int_direct_ppi_contacts", p.int_direct_ppi_contacts);
    try writeOptFloat(jw, "int_ligand_bridge_ratio", p.int_ligand_bridge_ratio);

    // Layer 3: Bound Ligand Physicochemistry & 3D Shape (`zchem`)
    try jw.fieldBool("lig_computed", p.lig_computed);
    try jw.fieldString("lig_comp_id", p.lig_comp_id);
    try writeOptInt(jw, "lig_heavy_atoms", p.lig_heavy_atoms);
    try writeOptFloat(jw, "lig_mw", p.lig_mw);
    try writeOptInt(jw, "lig_n_rings", p.lig_n_rings);
    try writeOptInt(jw, "lig_n_arom_rings", p.lig_n_arom_rings);
    try writeOptInt(jw, "lig_n_rot_bonds", p.lig_n_rot_bonds);
    try writeOptInt(jw, "lig_hbd", p.lig_hbd);
    try writeOptInt(jw, "lig_hba", p.lig_hba);
    try writeOptFloat(jw, "lig_tpsa", p.lig_tpsa);
    try writeOptFloat(jw, "lig_fsp3", p.lig_fsp3);
    try writeOptFloat(jw, "lig_radius_gyration", p.lig_radius_gyration);
    try writeOptFloat(jw, "lig_npr1", p.lig_npr1);
    try writeOptFloat(jw, "lig_npr2", p.lig_npr2);

    try jw.endObject();
}

pub fn writeJson(writer: *std.Io.Writer, profiles: []const SevenAxisProfile) !void {
    var jw = JsonWriter.init(writer);
    try jw.beginObject();
    try jw.fieldString("engine", "zbiokit-pocket-profile");
    try jw.fieldInt("n_profiles", profiles.len);
    try jw.fieldKey("profiles");
    try jw.beginArray();
    for (profiles) |*p| try writeProfileObject(&jw, p);
    try jw.endArray();
    try jw.endObject();
    try jw.endLine();
}

pub fn writeJsonl(writer: *std.Io.Writer, profiles: []const SevenAxisProfile) !void {
    var jw = JsonWriter.init(writer);
    for (profiles) |*p| {
        try writeProfileObject(&jw, p);
        try jw.endLine();
    }
}

pub const csv_header =
    "pocket_id,entry_id,pocket_class,mode,source_method,rank,score,drug_score,cutoff," ++
    "center_x,center_y,center_z,n_lining_atoms,n_lining_residues,n_chains,n_protein_res,protein_sasa,shell_radius_a,shell_n_res," ++
    "volume,surface_area,convex_hull_volume,sphericity,elongation,flatness,anisotropy,rugosity," ++
    "shape_index_mean,shape_index_p10,curvedness_mean,depth_max,depth_mean,enclosure,buriedness,radius_gyration," ++
    "vol_norm_sasa,area_norm_sasa,surf_apol_vdw14,surf_pol_vdw14,n_abpa," ++
    "topo_matched,is_void,flow_sa_volume,mouth_count,mouth_area,h2_persistence,tunnel_bottleneck,tunnel_length,tunnel_curvature," ++
    "hydrophobicity_score,prop_polar_atoms,polarity_score,charge_score,n_hbd,n_hba," ++
    "aromatic_res_frac,charged_res_frac,hydrophobic_res_frac,metal_coord_res_count,mean_bfactor,bfactor_z_mean," ++
    "probe_e_c_min,probe_e_c_mean,probe_e_oa_min,probe_e_hd_min,probe_e_elec_mean,probe_helmholtz_min,probe_helmholtz_mean," ++
    "ses_convex_frac,ses_toroidal_frac,ses_reentrant_frac,pocket_ses_area," ++
    "born_radius_mean,born_radius_max,born_radius_z,born_radius_rank,polar_desolv_strain_sum,polar_desolv_strain_mean," ++
    "pka_n_ionizable,max_abs_dpka,mean_abs_dpka,max_dpka_desolv,n_dpka_gt1_5,activated_nuc_dpka," ++
    "force_constant_mean,force_constant_z,force_constant_rank,rigidity_cv," ++
    "binding_leverage_unit,binding_leverage_thermal,binding_leverage_z,binding_leverage_rank," ++
    "fast_dpa_entropy,fast_dpa_z,fast_dpa_rank," ++
    "prs_effectiveness_mean,prs_effectiveness_z,prs_effectiveness_rank," ++
    "prs_sensitivity_mean,prs_sensitivity_z,prs_sensitivity_rank," ++
    "msf_mean,msf_z,msf_rank,lrt_chi_open,lrt_coop_ratio,lrt_local_strain_ratio," ++
    "dssp_helix_frac,dssp_sheet_frac,dssp_coil_frac,rama_favored_frac,rama_outlier_frac,rama_mean_score," ++
    "rotamer_outlier_frac,rotamer_mean_sd,n_cis_peptides,max_bond_z,max_angle_z," ++
    "sasrank_ligand_max,sasrank_ligand_mean,sasrank_ligand_sum_p2,sasrank_cryptic_max,sasrank_cryptic_mean,sasrank_cryptic_sum_p2," ++
    "inflate_score_max,inflate_score_mean,inflate_lrt_chi_open,inflate_rotamer_gain,inflate_dv_total," ++
    "di3_n_valid,di3_entropy,di3_dominant_state," ++
    "int_computed,int_bsa_total,int_bsa_polar,int_bsa_apolar," ++
    "int_n_hbonds,int_n_salt_bridges,int_n_pi_stack,int_n_hydrophobic,int_n_halogen,int_n_metal_coord,int_n_bridging_waters,int_n_clashes," ++
    "int_n_contact_chains,int_n_contact_entities,int_bsa_chain_dominant_frac,int_direct_ppi_bsa,int_direct_ppi_contacts,int_ligand_bridge_ratio," ++
    "lig_computed,lig_comp_id,lig_heavy_atoms,lig_mw,lig_n_rings,lig_n_arom_rings,lig_n_rot_bonds,lig_hbd,lig_hba,lig_tpsa,lig_fsp3,lig_radius_gyration,lig_npr1,lig_npr2";

fn writeCsvOptF(w: *std.Io.Writer, val: ?f64) !void {
    try w.writeByte(',');
    if (val) |v| {
        if (math.isFinite(v)) try w.print("{d:.6}", .{v});
    }
}

fn writeCsvOptI(w: *std.Io.Writer, val: ?i32) !void {
    try w.writeByte(',');
    if (val) |v| try w.print("{d}", .{v});
}

pub fn writeCsv(writer: *std.Io.Writer, profiles: []const SevenAxisProfile) !void {
    try writer.writeAll(csv_header);
    try writer.writeByte('\n');
    for (profiles) |*p| {
        var cw = commons.io.csv.Writer.init(writer, .{});
        try cw.writeField(p.pocket_id);
        try writer.writeByte(',');
        try cw.writeField(p.entry_id);
        try writer.writeByte(',');
        try cw.writeField(p.pocket_class);
        try writer.writeByte(',');
        try cw.writeField(p.mode);
        try writer.writeByte(',');
        try cw.writeField(p.source_method);
        try writer.print(
            ",{d},{d:.6},{d:.6},{d:.3},{d:.4},{d:.4},{d:.4},{d},{d},{d},{d},{d:.4},{d:.3},{d}",
            .{ p.rank, p.score, p.drug_score, p.cutoff, p.centroid[0], p.centroid[1], p.centroid[2], p.n_lining_atoms, p.n_lining_residues, p.n_chains, p.n_protein_res, p.protein_sasa, p.shell_radius_a, p.shell_n_res },
        );
        try writer.print(
            ",{d:.4},{d:.4},{d:.4},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.4},{d:.4},{d:.6},{d:.6},{d:.4},{d:.6},{d:.6},{d:.4},{d:.4},{d}",
            .{ p.volume, p.surface_area, p.convex_hull_volume, p.sphericity, p.elongation, p.flatness, p.anisotropy, p.rugosity, p.shape_index_mean, p.shape_index_p10, p.curvedness_mean, p.depth_max, p.depth_mean, p.enclosure, p.buriedness, p.radius_gyration, p.vol_norm_sasa, p.area_norm_sasa, p.surf_apol_vdw14, p.surf_pol_vdw14, p.n_abpa },
        );
        try writer.print(",{s},{s},{d:.4},{d},{d:.4}", .{
            if (p.topo_matched) "true" else "false",
            if (p.is_void) "true" else "false",
            p.flow_sa_volume,
            p.mouth_count,
            p.mouth_area,
        });
        try writeCsvOptF(writer, p.h2_persistence);
        try writeCsvOptF(writer, p.tunnel_bottleneck);
        try writeCsvOptF(writer, p.tunnel_length);
        try writeCsvOptF(writer, p.tunnel_curvature);
        try writer.print(
            ",{d:.4},{d:.4},{d},{d},{d},{d},{d:.6},{d:.6},{d:.6},{d},{d:.4},{d:.6},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4},{d:.4}",
            .{ p.hydrophobicity_score, p.prop_polar_atoms, p.polarity_score, p.charge_score, p.n_hbd, p.n_hba, p.aromatic_res_frac, p.charged_res_frac, p.hydrophobic_res_frac, p.metal_coord_res_count, p.mean_bfactor, p.bfactor_z_mean, p.probe_e_c_min, p.probe_e_c_mean, p.probe_e_oa_min, p.probe_e_hd_min, p.probe_e_elec_mean, p.probe_helmholtz_min, p.probe_helmholtz_mean },
        );
        try writeCsvOptF(writer, p.ses_convex_frac);
        try writeCsvOptF(writer, p.ses_toroidal_frac);
        try writeCsvOptF(writer, p.ses_reentrant_frac);
        try writeCsvOptF(writer, p.pocket_ses_area);
        try writeCsvOptF(writer, p.born_radius_mean);
        try writeCsvOptF(writer, p.born_radius_max);
        try writeCsvOptF(writer, p.born_radius_z);
        try writeCsvOptF(writer, p.born_radius_rank);
        try writeCsvOptF(writer, p.polar_desolv_strain_sum);
        try writeCsvOptF(writer, p.polar_desolv_strain_mean);
        try writeCsvOptI(writer, p.pka_n_ionizable);
        try writeCsvOptF(writer, p.max_abs_dpka);
        try writeCsvOptF(writer, p.mean_abs_dpka);
        try writeCsvOptF(writer, p.max_dpka_desolv);
        try writeCsvOptI(writer, p.n_dpka_gt1_5);
        try writeCsvOptF(writer, p.activated_nuc_dpka);
        try writeCsvOptF(writer, p.force_constant_mean);
        try writeCsvOptF(writer, p.force_constant_z);
        try writeCsvOptF(writer, p.force_constant_rank);
        try writeCsvOptF(writer, p.rigidity_cv);
        try writeCsvOptF(writer, p.binding_leverage_unit);
        try writeCsvOptF(writer, p.binding_leverage_thermal);
        try writeCsvOptF(writer, p.binding_leverage_z);
        try writeCsvOptF(writer, p.binding_leverage_rank);
        try writeCsvOptF(writer, p.fast_dpa_entropy);
        try writeCsvOptF(writer, p.fast_dpa_z);
        try writeCsvOptF(writer, p.fast_dpa_rank);
        try writeCsvOptF(writer, p.prs_effectiveness_mean);
        try writeCsvOptF(writer, p.prs_effectiveness_z);
        try writeCsvOptF(writer, p.prs_effectiveness_rank);
        try writeCsvOptF(writer, p.prs_sensitivity_mean);
        try writeCsvOptF(writer, p.prs_sensitivity_z);
        try writeCsvOptF(writer, p.prs_sensitivity_rank);
        try writeCsvOptF(writer, p.msf_mean);
        try writeCsvOptF(writer, p.msf_z);
        try writeCsvOptF(writer, p.msf_rank);
        try writeCsvOptF(writer, p.lrt_chi_open);
        try writeCsvOptF(writer, p.lrt_coop_ratio);
        try writeCsvOptF(writer, p.lrt_local_strain_ratio);
        try writer.print(
            ",{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d:.6},{d},{d:.4},{d:.4}",
            .{ p.dssp_helix_frac, p.dssp_sheet_frac, p.dssp_coil_frac, p.rama_favored_frac, p.rama_outlier_frac, p.rama_mean_score, p.rotamer_outlier_frac, p.rotamer_mean_sd, p.n_cis_peptides, p.max_bond_z, p.max_angle_z },
        );
        try writeCsvOptF(writer, p.sasrank_ligand_max);
        try writeCsvOptF(writer, p.sasrank_ligand_mean);
        try writeCsvOptF(writer, p.sasrank_ligand_sum_p2);
        try writeCsvOptF(writer, p.sasrank_cryptic_max);
        try writeCsvOptF(writer, p.sasrank_cryptic_mean);
        try writeCsvOptF(writer, p.sasrank_cryptic_sum_p2);
        try writeCsvOptF(writer, p.inflate_score_max);
        try writeCsvOptF(writer, p.inflate_score_mean);
        try writeCsvOptF(writer, p.inflate_lrt_chi_open);
        try writeCsvOptF(writer, p.inflate_rotamer_gain);
        try writeCsvOptF(writer, p.inflate_dv_total);
        try writeCsvOptI(writer, p.di3_n_valid);
        try writeCsvOptF(writer, p.di3_entropy);
        try writer.print(",{c},{s}", .{ p.di3_dominant_state, if (p.int_computed) "true" else "false" });
        try writeCsvOptF(writer, p.int_bsa_total);
        try writeCsvOptF(writer, p.int_bsa_polar);
        try writeCsvOptF(writer, p.int_bsa_apolar);
        try writeCsvOptI(writer, p.int_n_hbonds);
        try writeCsvOptI(writer, p.int_n_salt_bridges);
        try writeCsvOptI(writer, p.int_n_pi_stack);
        try writeCsvOptI(writer, p.int_n_hydrophobic);
        try writeCsvOptI(writer, p.int_n_halogen);
        try writeCsvOptI(writer, p.int_n_metal_coord);
        try writeCsvOptI(writer, p.int_n_bridging_waters);
        try writeCsvOptI(writer, p.int_n_clashes);
        try writeCsvOptI(writer, p.int_n_contact_chains);
        try writeCsvOptI(writer, p.int_n_contact_entities);
        try writeCsvOptF(writer, p.int_bsa_chain_dominant_frac);
        try writeCsvOptF(writer, p.int_direct_ppi_bsa);
        try writeCsvOptI(writer, p.int_direct_ppi_contacts);
        try writeCsvOptF(writer, p.int_ligand_bridge_ratio);
        try writer.print(",{s},", .{if (p.lig_computed) "true" else "false"});
        try cw.writeField(p.lig_comp_id);
        try writeCsvOptI(writer, p.lig_heavy_atoms);
        try writeCsvOptF(writer, p.lig_mw);
        try writeCsvOptI(writer, p.lig_n_rings);
        try writeCsvOptI(writer, p.lig_n_arom_rings);
        try writeCsvOptI(writer, p.lig_n_rot_bonds);
        try writeCsvOptI(writer, p.lig_hbd);
        try writeCsvOptI(writer, p.lig_hba);
        try writeCsvOptF(writer, p.lig_tpsa);
        try writeCsvOptF(writer, p.lig_fsp3);
        try writeCsvOptF(writer, p.lig_radius_gyration);
        try writeCsvOptF(writer, p.lig_npr1);
        try writeCsvOptF(writer, p.lig_npr2);
        try writer.writeByte('\n');
    }
}

/// Write `profiles` as a Snappy-compressed Apache Parquet table covering all 7 axes.
pub fn writeParquet(
    allocator: Allocator,
    writer: *std.Io.Writer,
    profiles: []const SevenAxisProfile,
) !void {
    const n = profiles.len;
    var arena = std.heap.ArenaAllocator.init(allocator);
    defer arena.deinit();
    const aa = arena.allocator();

    const nan_f = math.nan(f64);
    const optF = struct {
        inline fn f(v: ?f64) f64 {
            return v orelse nan_f;
        }
    }.f;

    const pocket_id = try aa.alloc([]const u8, n);
    const entry_id = try aa.alloc([]const u8, n);
    const pocket_class = try aa.alloc([]const u8, n);
    const mode = try aa.alloc([]const u8, n);
    const source_method = try aa.alloc([]const u8, n);
    const rank = try aa.alloc(i32, n);
    const score = try aa.alloc(f64, n);
    const drug_score = try aa.alloc(f64, n);
    const cutoff = try aa.alloc(f64, n);
    const cx = try aa.alloc(f64, n);
    const cy = try aa.alloc(f64, n);
    const cz = try aa.alloc(f64, n);
    const n_lat = try aa.alloc(i32, n);
    const n_lres = try aa.alloc(i32, n);
    const n_ch = try aa.alloc(i32, n);
    const n_pres = try aa.alloc(i32, n);
    const psasa = try aa.alloc(f64, n);
    const sh_rad = try aa.alloc(f64, n);
    const sh_nres = try aa.alloc(i32, n);

    const vol = try aa.alloc(f64, n);
    const area = try aa.alloc(f64, n);
    const chv = try aa.alloc(f64, n);
    const sph = try aa.alloc(f64, n);
    const elong = try aa.alloc(f64, n);
    const flat = try aa.alloc(f64, n);
    const aniso = try aa.alloc(f64, n);
    const rug = try aa.alloc(f64, n);
    const si_m = try aa.alloc(f64, n);
    const si_p10 = try aa.alloc(f64, n);
    const curv_m = try aa.alloc(f64, n);
    const dmax = try aa.alloc(f64, n);
    const dmean = try aa.alloc(f64, n);
    const enc = try aa.alloc(f64, n);
    const bur = try aa.alloc(f64, n);
    const rg = try aa.alloc(f64, n);
    const vns = try aa.alloc(f64, n);
    const ans = try aa.alloc(f64, n);

    const topo_m = try aa.alloc(bool, n);
    const is_v = try aa.alloc(bool, n);
    const fvol = try aa.alloc(f64, n);
    const mcnt = try aa.alloc(i32, n);
    const marea = try aa.alloc(f64, n);
    const h2p = try aa.alloc(f64, n);
    const tbn = try aa.alloc(f64, n);
    const tlen = try aa.alloc(f64, n);
    const tcurv = try aa.alloc(f64, n);

    const hydro = try aa.alloc(f64, n);
    const ppol = try aa.alloc(f64, n);
    const chg = try aa.alloc(i32, n);
    const hbd = try aa.alloc(i32, n);
    const hba = try aa.alloc(i32, n);
    const aro_f = try aa.alloc(f64, n);
    const chg_f = try aa.alloc(f64, n);
    const hyd_f = try aa.alloc(f64, n);
    const mcoord = try aa.alloc(i32, n);
    const bfz = try aa.alloc(f64, n);
    const pec = try aa.alloc(f64, n);
    const peoa = try aa.alloc(f64, n);
    const pehd = try aa.alloc(f64, n);
    const peel = try aa.alloc(f64, n);
    const phelm = try aa.alloc(f64, n);
    const ses_cvx = try aa.alloc(f64, n);
    const ses_tor = try aa.alloc(f64, n);
    const ses_ree = try aa.alloc(f64, n);
    const pses = try aa.alloc(f64, n);

    const br_m = try aa.alloc(f64, n);
    const br_max = try aa.alloc(f64, n);
    const br_z = try aa.alloc(f64, n);
    const br_rk = try aa.alloc(f64, n);
    const pds_sum = try aa.alloc(f64, n);
    const pds_m = try aa.alloc(f64, n);
    const pka_max = try aa.alloc(f64, n);
    const pka_mean = try aa.alloc(f64, n);
    const pka_des = try aa.alloc(f64, n);
    const pka_gt15 = try aa.alloc(i32, n);
    const pka_nuc = try aa.alloc(f64, n);

    const fc_m = try aa.alloc(f64, n);
    const fc_z = try aa.alloc(f64, n);
    const fc_rk = try aa.alloc(f64, n);
    const rig_cv = try aa.alloc(f64, n);
    const lev_u = try aa.alloc(f64, n);
    const lev_t = try aa.alloc(f64, n);
    const lev_z = try aa.alloc(f64, n);
    const lev_rk = try aa.alloc(f64, n);
    const dpa = try aa.alloc(f64, n);
    const dpa_z = try aa.alloc(f64, n);
    const dpa_rk = try aa.alloc(f64, n);
    const prs_e = try aa.alloc(f64, n);
    const prs_ez = try aa.alloc(f64, n);
    const prs_erk = try aa.alloc(f64, n);
    const prs_s = try aa.alloc(f64, n);
    const prs_sz = try aa.alloc(f64, n);
    const prs_srk = try aa.alloc(f64, n);
    const msf_m = try aa.alloc(f64, n);
    const msf_z = try aa.alloc(f64, n);
    const msf_rk = try aa.alloc(f64, n);
    const lrt_chi = try aa.alloc(f64, n);

    const dssp_h = try aa.alloc(f64, n);
    const dssp_e = try aa.alloc(f64, n);
    const dssp_c = try aa.alloc(f64, n);
    const rama_f = try aa.alloc(f64, n);
    const rama_o = try aa.alloc(f64, n);
    const rot_o = try aa.alloc(f64, n);
    const rot_sd = try aa.alloc(f64, n);
    const sr_lmax = try aa.alloc(f64, n);
    const sr_lmean = try aa.alloc(f64, n);
    const sr_cmax = try aa.alloc(f64, n);
    const sr_cmean = try aa.alloc(f64, n);
    const inf_max = try aa.alloc(f64, n);
    const inf_mean = try aa.alloc(f64, n);
    const inf_rot = try aa.alloc(f64, n);
    const inf_dv = try aa.alloc(f64, n);
    const di3_ent = try aa.alloc(f64, n);

    // Layer 2: Interaction
    const int_comp = try aa.alloc(bool, n);
    const int_bsa_tot = try aa.alloc(f64, n);
    const int_bsa_pol = try aa.alloc(f64, n);
    const int_bsa_apo = try aa.alloc(f64, n);
    const int_hb = try aa.alloc(i32, n);
    const int_sb = try aa.alloc(i32, n);
    const int_pi = try aa.alloc(i32, n);
    const int_hyd = try aa.alloc(i32, n);
    const int_hal = try aa.alloc(i32, n);
    const int_met = try aa.alloc(i32, n);
    const int_wat = try aa.alloc(i32, n);
    const int_cl = try aa.alloc(i32, n);
    const int_cch = try aa.alloc(i32, n);
    const int_cent = try aa.alloc(i32, n);
    const int_cdom = try aa.alloc(f64, n);
    const int_ppi_bsa = try aa.alloc(f64, n);
    const int_ppi_cnt = try aa.alloc(i32, n);
    const int_br_rat = try aa.alloc(f64, n);

    // Layer 3: Ligand
    const lig_comp_b = try aa.alloc(bool, n);
    const lig_cid = try aa.alloc([]const u8, n);
    const lig_ha = try aa.alloc(i32, n);
    const lig_mw_a = try aa.alloc(f64, n);
    const lig_rng = try aa.alloc(i32, n);
    const lig_arng = try aa.alloc(i32, n);
    const lig_rot = try aa.alloc(i32, n);
    const lig_hbd_a = try aa.alloc(i32, n);
    const lig_hba_a = try aa.alloc(i32, n);
    const lig_tpsa_a = try aa.alloc(f64, n);
    const lig_fsp3_a = try aa.alloc(f64, n);
    const lig_rg_a = try aa.alloc(f64, n);
    const lig_npr1_a = try aa.alloc(f64, n);
    const lig_npr2_a = try aa.alloc(f64, n);

    for (profiles, 0..) |p, i| {
        pocket_id[i] = p.pocket_id;
        entry_id[i] = p.entry_id;
        pocket_class[i] = p.pocket_class;
        mode[i] = p.mode;
        source_method[i] = p.source_method;
        rank[i] = p.rank;
        score[i] = p.score;
        drug_score[i] = p.drug_score;
        cutoff[i] = p.cutoff;
        cx[i] = p.centroid[0];
        cy[i] = p.centroid[1];
        cz[i] = p.centroid[2];
        n_lat[i] = p.n_lining_atoms;
        n_lres[i] = p.n_lining_residues;
        n_ch[i] = p.n_chains;
        n_pres[i] = p.n_protein_res;
        psasa[i] = p.protein_sasa;
        sh_rad[i] = p.shell_radius_a;
        sh_nres[i] = p.shell_n_res;

        vol[i] = p.volume;
        area[i] = p.surface_area;
        chv[i] = p.convex_hull_volume;
        sph[i] = p.sphericity;
        elong[i] = p.elongation;
        flat[i] = p.flatness;
        aniso[i] = p.anisotropy;
        rug[i] = p.rugosity;
        si_m[i] = p.shape_index_mean;
        si_p10[i] = p.shape_index_p10;
        curv_m[i] = p.curvedness_mean;
        dmax[i] = p.depth_max;
        dmean[i] = p.depth_mean;
        enc[i] = p.enclosure;
        bur[i] = p.buriedness;
        rg[i] = p.radius_gyration;
        vns[i] = p.vol_norm_sasa;
        ans[i] = p.area_norm_sasa;

        topo_m[i] = p.topo_matched;
        is_v[i] = p.is_void;
        fvol[i] = p.flow_sa_volume;
        mcnt[i] = p.mouth_count;
        marea[i] = p.mouth_area;
        h2p[i] = optF(p.h2_persistence);
        tbn[i] = optF(p.tunnel_bottleneck);
        tlen[i] = optF(p.tunnel_length);
        tcurv[i] = optF(p.tunnel_curvature);

        hydro[i] = p.hydrophobicity_score;
        ppol[i] = p.prop_polar_atoms;
        chg[i] = p.charge_score;
        hbd[i] = p.n_hbd;
        hba[i] = p.n_hba;
        aro_f[i] = p.aromatic_res_frac;
        chg_f[i] = p.charged_res_frac;
        hyd_f[i] = p.hydrophobic_res_frac;
        mcoord[i] = p.metal_coord_res_count;
        bfz[i] = p.bfactor_z_mean;
        pec[i] = p.probe_e_c_min;
        peoa[i] = p.probe_e_oa_min;
        pehd[i] = p.probe_e_hd_min;
        peel[i] = p.probe_e_elec_mean;
        phelm[i] = p.probe_helmholtz_min;
        ses_cvx[i] = optF(p.ses_convex_frac);
        ses_tor[i] = optF(p.ses_toroidal_frac);
        ses_ree[i] = optF(p.ses_reentrant_frac);
        pses[i] = optF(p.pocket_ses_area);

        br_m[i] = optF(p.born_radius_mean);
        br_max[i] = optF(p.born_radius_max);
        br_z[i] = optF(p.born_radius_z);
        br_rk[i] = optF(p.born_radius_rank);
        pds_sum[i] = optF(p.polar_desolv_strain_sum);
        pds_m[i] = optF(p.polar_desolv_strain_mean);
        pka_max[i] = optF(p.max_abs_dpka);
        pka_mean[i] = optF(p.mean_abs_dpka);
        pka_des[i] = optF(p.max_dpka_desolv);
        pka_gt15[i] = p.n_dpka_gt1_5 orelse -1;
        pka_nuc[i] = optF(p.activated_nuc_dpka);

        fc_m[i] = optF(p.force_constant_mean);
        fc_z[i] = optF(p.force_constant_z);
        fc_rk[i] = optF(p.force_constant_rank);
        rig_cv[i] = optF(p.rigidity_cv);
        lev_u[i] = optF(p.binding_leverage_unit);
        lev_t[i] = optF(p.binding_leverage_thermal);
        lev_z[i] = optF(p.binding_leverage_z);
        lev_rk[i] = optF(p.binding_leverage_rank);
        dpa[i] = optF(p.fast_dpa_entropy);
        dpa_z[i] = optF(p.fast_dpa_z);
        dpa_rk[i] = optF(p.fast_dpa_rank);
        prs_e[i] = optF(p.prs_effectiveness_mean);
        prs_ez[i] = optF(p.prs_effectiveness_z);
        prs_erk[i] = optF(p.prs_effectiveness_rank);
        prs_s[i] = optF(p.prs_sensitivity_mean);
        prs_sz[i] = optF(p.prs_sensitivity_z);
        prs_srk[i] = optF(p.prs_sensitivity_rank);
        msf_m[i] = optF(p.msf_mean);
        msf_z[i] = optF(p.msf_z);
        msf_rk[i] = optF(p.msf_rank);
        lrt_chi[i] = optF(p.lrt_chi_open);

        dssp_h[i] = p.dssp_helix_frac;
        dssp_e[i] = p.dssp_sheet_frac;
        dssp_c[i] = p.dssp_coil_frac;
        rama_f[i] = p.rama_favored_frac;
        rama_o[i] = p.rama_outlier_frac;
        rot_o[i] = p.rotamer_outlier_frac;
        rot_sd[i] = p.rotamer_mean_sd;
        sr_lmax[i] = optF(p.sasrank_ligand_max);
        sr_lmean[i] = optF(p.sasrank_ligand_mean);
        sr_cmax[i] = optF(p.sasrank_cryptic_max);
        sr_cmean[i] = optF(p.sasrank_cryptic_mean);
        inf_max[i] = optF(p.inflate_score_max);
        inf_mean[i] = optF(p.inflate_score_mean);
        inf_rot[i] = optF(p.inflate_rotamer_gain);
        inf_dv[i] = optF(p.inflate_dv_total);
        di3_ent[i] = optF(p.di3_entropy);

        int_comp[i] = p.int_computed;
        int_bsa_tot[i] = optF(p.int_bsa_total);
        int_bsa_pol[i] = optF(p.int_bsa_polar);
        int_bsa_apo[i] = optF(p.int_bsa_apolar);
        int_hb[i] = p.int_n_hbonds orelse -1;
        int_sb[i] = p.int_n_salt_bridges orelse -1;
        int_pi[i] = p.int_n_pi_stack orelse -1;
        int_hyd[i] = p.int_n_hydrophobic orelse -1;
        int_hal[i] = p.int_n_halogen orelse -1;
        int_met[i] = p.int_n_metal_coord orelse -1;
        int_wat[i] = p.int_n_bridging_waters orelse -1;
        int_cl[i] = p.int_n_clashes orelse -1;
        int_cch[i] = p.int_n_contact_chains orelse -1;
        int_cent[i] = p.int_n_contact_entities orelse -1;
        int_cdom[i] = optF(p.int_bsa_chain_dominant_frac);
        int_ppi_bsa[i] = optF(p.int_direct_ppi_bsa);
        int_ppi_cnt[i] = p.int_direct_ppi_contacts orelse -1;
        int_br_rat[i] = optF(p.int_ligand_bridge_ratio);

        lig_comp_b[i] = p.lig_computed;
        lig_cid[i] = p.lig_comp_id;
        lig_ha[i] = p.lig_heavy_atoms orelse -1;
        lig_mw_a[i] = optF(p.lig_mw);
        lig_rng[i] = p.lig_n_rings orelse -1;
        lig_arng[i] = p.lig_n_arom_rings orelse -1;
        lig_rot[i] = p.lig_n_rot_bonds orelse -1;
        lig_hbd_a[i] = p.lig_hbd orelse -1;
        lig_hba_a[i] = p.lig_hba orelse -1;
        lig_tpsa_a[i] = optF(p.lig_tpsa);
        lig_fsp3_a[i] = optF(p.lig_fsp3);
        lig_rg_a[i] = optF(p.lig_radius_gyration);
        lig_npr1_a[i] = optF(p.lig_npr1);
        lig_npr2_a[i] = optF(p.lig_npr2);
    }

    const cols = [_]pq_writer.ColumnSpec{
        .{ .name = "pocket_id", .values = .{ .string = pocket_id } },
        .{ .name = "entry_id", .values = .{ .string = entry_id } },
        .{ .name = "pocket_class", .values = .{ .string = pocket_class } },
        .{ .name = "mode", .values = .{ .string = mode } },
        .{ .name = "source_method", .values = .{ .string = source_method } },
        .{ .name = "rank", .values = .{ .int32 = rank } },
        .{ .name = "score", .values = .{ .double = score } },
        .{ .name = "drug_score", .values = .{ .double = drug_score } },
        .{ .name = "cutoff", .values = .{ .double = cutoff } },
        .{ .name = "center_x", .values = .{ .double = cx } },
        .{ .name = "center_y", .values = .{ .double = cy } },
        .{ .name = "center_z", .values = .{ .double = cz } },
        .{ .name = "n_lining_atoms", .values = .{ .int32 = n_lat } },
        .{ .name = "n_lining_residues", .values = .{ .int32 = n_lres } },
        .{ .name = "n_chains", .values = .{ .int32 = n_ch } },
        .{ .name = "n_protein_res", .values = .{ .int32 = n_pres } },
        .{ .name = "protein_sasa", .values = .{ .double = psasa } },
        .{ .name = "shell_radius_a", .values = .{ .double = sh_rad } },
        .{ .name = "shell_n_res", .values = .{ .int32 = sh_nres } },
        .{ .name = "volume", .values = .{ .double = vol } },
        .{ .name = "surface_area", .values = .{ .double = area } },
        .{ .name = "convex_hull_volume", .values = .{ .double = chv } },
        .{ .name = "sphericity", .values = .{ .double = sph } },
        .{ .name = "elongation", .values = .{ .double = elong } },
        .{ .name = "flatness", .values = .{ .double = flat } },
        .{ .name = "anisotropy", .values = .{ .double = aniso } },
        .{ .name = "rugosity", .values = .{ .double = rug } },
        .{ .name = "shape_index_mean", .values = .{ .double = si_m } },
        .{ .name = "shape_index_p10", .values = .{ .double = si_p10 } },
        .{ .name = "curvedness_mean", .values = .{ .double = curv_m } },
        .{ .name = "depth_max", .values = .{ .double = dmax } },
        .{ .name = "depth_mean", .values = .{ .double = dmean } },
        .{ .name = "enclosure", .values = .{ .double = enc } },
        .{ .name = "buriedness", .values = .{ .double = bur } },
        .{ .name = "radius_gyration", .values = .{ .double = rg } },
        .{ .name = "vol_norm_sasa", .values = .{ .double = vns } },
        .{ .name = "area_norm_sasa", .values = .{ .double = ans } },
        .{ .name = "topo_matched", .values = .{ .boolean = topo_m } },
        .{ .name = "is_void", .values = .{ .boolean = is_v } },
        .{ .name = "flow_sa_volume", .values = .{ .double = fvol } },
        .{ .name = "mouth_count", .values = .{ .int32 = mcnt } },
        .{ .name = "mouth_area", .values = .{ .double = marea } },
        .{ .name = "h2_persistence", .values = .{ .double = h2p } },
        .{ .name = "tunnel_bottleneck", .values = .{ .double = tbn } },
        .{ .name = "tunnel_length", .values = .{ .double = tlen } },
        .{ .name = "tunnel_curvature", .values = .{ .double = tcurv } },
        .{ .name = "hydrophobicity_score", .values = .{ .double = hydro } },
        .{ .name = "prop_polar_atoms", .values = .{ .double = ppol } },
        .{ .name = "charge_score", .values = .{ .int32 = chg } },
        .{ .name = "n_hbd", .values = .{ .int32 = hbd } },
        .{ .name = "n_hba", .values = .{ .int32 = hba } },
        .{ .name = "aromatic_res_frac", .values = .{ .double = aro_f } },
        .{ .name = "charged_res_frac", .values = .{ .double = chg_f } },
        .{ .name = "hydrophobic_res_frac", .values = .{ .double = hyd_f } },
        .{ .name = "metal_coord_res_count", .values = .{ .int32 = mcoord } },
        .{ .name = "bfactor_z_mean", .values = .{ .double = bfz } },
        .{ .name = "probe_e_c_min", .values = .{ .double = pec } },
        .{ .name = "probe_e_oa_min", .values = .{ .double = peoa } },
        .{ .name = "probe_e_hd_min", .values = .{ .double = pehd } },
        .{ .name = "probe_e_elec_mean", .values = .{ .double = peel } },
        .{ .name = "probe_helmholtz_min", .values = .{ .double = phelm } },
        .{ .name = "ses_convex_frac", .values = .{ .double = ses_cvx } },
        .{ .name = "ses_toroidal_frac", .values = .{ .double = ses_tor } },
        .{ .name = "ses_reentrant_frac", .values = .{ .double = ses_ree } },
        .{ .name = "pocket_ses_area", .values = .{ .double = pses } },
        .{ .name = "born_radius_mean", .values = .{ .double = br_m } },
        .{ .name = "born_radius_max", .values = .{ .double = br_max } },
        .{ .name = "born_radius_z", .values = .{ .double = br_z } },
        .{ .name = "born_radius_rank", .values = .{ .double = br_rk } },
        .{ .name = "polar_desolv_strain_sum", .values = .{ .double = pds_sum } },
        .{ .name = "polar_desolv_strain_mean", .values = .{ .double = pds_m } },
        .{ .name = "max_abs_dpka", .values = .{ .double = pka_max } },
        .{ .name = "mean_abs_dpka", .values = .{ .double = pka_mean } },
        .{ .name = "max_dpka_desolv", .values = .{ .double = pka_des } },
        .{ .name = "n_dpka_gt1_5", .values = .{ .int32 = pka_gt15 } },
        .{ .name = "activated_nuc_dpka", .values = .{ .double = pka_nuc } },
        .{ .name = "force_constant_mean", .values = .{ .double = fc_m } },
        .{ .name = "force_constant_z", .values = .{ .double = fc_z } },
        .{ .name = "force_constant_rank", .values = .{ .double = fc_rk } },
        .{ .name = "rigidity_cv", .values = .{ .double = rig_cv } },
        .{ .name = "binding_leverage_unit", .values = .{ .double = lev_u } },
        .{ .name = "binding_leverage_thermal", .values = .{ .double = lev_t } },
        .{ .name = "binding_leverage_z", .values = .{ .double = lev_z } },
        .{ .name = "binding_leverage_rank", .values = .{ .double = lev_rk } },
        .{ .name = "fast_dpa_entropy", .values = .{ .double = dpa } },
        .{ .name = "fast_dpa_z", .values = .{ .double = dpa_z } },
        .{ .name = "fast_dpa_rank", .values = .{ .double = dpa_rk } },
        .{ .name = "prs_effectiveness_mean", .values = .{ .double = prs_e } },
        .{ .name = "prs_effectiveness_z", .values = .{ .double = prs_ez } },
        .{ .name = "prs_effectiveness_rank", .values = .{ .double = prs_erk } },
        .{ .name = "prs_sensitivity_mean", .values = .{ .double = prs_s } },
        .{ .name = "prs_sensitivity_z", .values = .{ .double = prs_sz } },
        .{ .name = "prs_sensitivity_rank", .values = .{ .double = prs_srk } },
        .{ .name = "msf_mean", .values = .{ .double = msf_m } },
        .{ .name = "msf_z", .values = .{ .double = msf_z } },
        .{ .name = "msf_rank", .values = .{ .double = msf_rk } },
        .{ .name = "lrt_chi_open", .values = .{ .double = lrt_chi } },
        .{ .name = "dssp_helix_frac", .values = .{ .double = dssp_h } },
        .{ .name = "dssp_sheet_frac", .values = .{ .double = dssp_e } },
        .{ .name = "dssp_coil_frac", .values = .{ .double = dssp_c } },
        .{ .name = "rama_favored_frac", .values = .{ .double = rama_f } },
        .{ .name = "rama_outlier_frac", .values = .{ .double = rama_o } },
        .{ .name = "rotamer_outlier_frac", .values = .{ .double = rot_o } },
        .{ .name = "rotamer_mean_sd", .values = .{ .double = rot_sd } },
        .{ .name = "sasrank_ligand_max", .values = .{ .double = sr_lmax } },
        .{ .name = "sasrank_ligand_mean", .values = .{ .double = sr_lmean } },
        .{ .name = "sasrank_cryptic_max", .values = .{ .double = sr_cmax } },
        .{ .name = "sasrank_cryptic_mean", .values = .{ .double = sr_cmean } },
        .{ .name = "inflate_score_max", .values = .{ .double = inf_max } },
        .{ .name = "inflate_score_mean", .values = .{ .double = inf_mean } },
        .{ .name = "inflate_rotamer_gain", .values = .{ .double = inf_rot } },
        .{ .name = "inflate_dv_total", .values = .{ .double = inf_dv } },
        .{ .name = "di3_entropy", .values = .{ .double = di3_ent } },
        .{ .name = "int_computed", .values = .{ .boolean = int_comp } },
        .{ .name = "int_bsa_total", .values = .{ .double = int_bsa_tot } },
        .{ .name = "int_bsa_polar", .values = .{ .double = int_bsa_pol } },
        .{ .name = "int_bsa_apolar", .values = .{ .double = int_bsa_apo } },
        .{ .name = "int_n_hbonds", .values = .{ .int32 = int_hb } },
        .{ .name = "int_n_salt_bridges", .values = .{ .int32 = int_sb } },
        .{ .name = "int_n_pi_stack", .values = .{ .int32 = int_pi } },
        .{ .name = "int_n_hydrophobic", .values = .{ .int32 = int_hyd } },
        .{ .name = "int_n_halogen", .values = .{ .int32 = int_hal } },
        .{ .name = "int_n_metal_coord", .values = .{ .int32 = int_met } },
        .{ .name = "int_n_bridging_waters", .values = .{ .int32 = int_wat } },
        .{ .name = "int_n_clashes", .values = .{ .int32 = int_cl } },
        .{ .name = "int_n_contact_chains", .values = .{ .int32 = int_cch } },
        .{ .name = "int_n_contact_entities", .values = .{ .int32 = int_cent } },
        .{ .name = "int_bsa_chain_dominant_frac", .values = .{ .double = int_cdom } },
        .{ .name = "int_direct_ppi_bsa", .values = .{ .double = int_ppi_bsa } },
        .{ .name = "int_direct_ppi_contacts", .values = .{ .int32 = int_ppi_cnt } },
        .{ .name = "int_ligand_bridge_ratio", .values = .{ .double = int_br_rat } },
        .{ .name = "lig_computed", .values = .{ .boolean = lig_comp_b } },
        .{ .name = "lig_comp_id", .values = .{ .string = lig_cid } },
        .{ .name = "lig_heavy_atoms", .values = .{ .int32 = lig_ha } },
        .{ .name = "lig_mw", .values = .{ .double = lig_mw_a } },
        .{ .name = "lig_n_rings", .values = .{ .int32 = lig_rng } },
        .{ .name = "lig_n_arom_rings", .values = .{ .int32 = lig_arng } },
        .{ .name = "lig_n_rot_bonds", .values = .{ .int32 = lig_rot } },
        .{ .name = "lig_hbd", .values = .{ .int32 = lig_hbd_a } },
        .{ .name = "lig_hba", .values = .{ .int32 = lig_hba_a } },
        .{ .name = "lig_tpsa", .values = .{ .double = lig_tpsa_a } },
        .{ .name = "lig_fsp3", .values = .{ .double = lig_fsp3_a } },
        .{ .name = "lig_radius_gyration", .values = .{ .double = lig_rg_a } },
        .{ .name = "lig_npr1", .values = .{ .double = lig_npr1_a } },
        .{ .name = "lig_npr2", .values = .{ .double = lig_npr2_a } },
    };

    try pq_writer.writeTable(allocator, writer, &cols, .{
        .codec = .snappy,
        .created_by = "zbiokit pocket-profile",
    });
}

// ===== Unit Tests =====

fn buildTestPocketCif(allocator: Allocator) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        \\data_TEST_PROF
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    const res_names = [_][]const u8{ "LEU", "ASP", "PHE", "HIS", "CYS", "TYR", "VAL", "GLU" };
    const golden = math.pi * (3.0 - @sqrt(5.0));
    var atom_id: u32 = 1;
    var seq: i32 = 1;
    for (0..28) |k| {
        const kf: f64 = @floatFromInt(k);
        const nf: f64 = 28.0;
        const y_u = 1.0 - (kf + 0.5) * (2.0 / nf);
        const r_xy = @sqrt(@max(0.0, 1.0 - y_u * y_u));
        const th = golden * kf;
        const cx = 6.2 * @cos(th) * r_xy;
        const cy = 5.8 * @sin(th) * r_xy;
        const cz = 7.0 * y_u;
        if (cz > 4.5) continue;
        const comp = res_names[k % res_names.len];
        const offs = [_]struct { el: []const u8, nm: []const u8, dx: f64, dy: f64, dz: f64 }{
            .{ .el = "N", .nm = "N", .dx = -1.2, .dy = 0.0, .dz = 0.0 },
            .{ .el = "C", .nm = "CA", .dx = 0.0, .dy = 0.0, .dz = 0.0 },
            .{ .el = "C", .nm = "C", .dx = 1.2, .dy = 0.2, .dz = 0.0 },
            .{ .el = "O", .nm = "O", .dx = 1.8, .dy = 1.1, .dz = 0.0 },
            .{ .el = "C", .nm = "CB", .dx = 0.0, .dy = -1.3, .dz = 0.5 },
        };
        for (offs) |o| {
            try w.print(
                "ATOM {d} {s} {s} . {s} A {d} A {d} ? {d:.3} {d:.3} {d:.3} {d:.2} 1\n",
                .{ atom_id, o.el, o.nm, comp, seq, seq, cx + o.dx, cy + o.dy, cz + o.dz, 15.0 + kf },
            );
            atom_id += 1;
        }
        seq += 1;
    }
    return aw.toOwnedSlice();
}

test "pocket_profile: 7-axis end-to-end, 1v4 thread determinism, Parquet/CSV/JSON/FGW exports" {
    const alloc = std.testing.allocator;
    const cif = try buildTestPocketCif(alloc);
    defer alloc.free(cif);

    var s = try structure_mod.parseBytes(alloc, "test_prof.cif", cif, .{ .skip_water = true });
    defer s.deinit();

    const synth_3di = z3di.model_params.syntheticTestParams();
    const lig = [_][3]f64{
        .{ 0.0, 0.0, 0.0 },
        .{ 1.5, 0.0, 0.0 },
        .{ 0.0, 1.5, 0.0 },
        .{ 0.0, 0.0, -1.5 },
    };

    const opts1: ProfileOptions = .{
        .mode = .both,
        .cutoff = 6.5,
        .secondary_cutoff = 8.0,
        .denovo_method = .alpha_sphere,
        .top_n = 2,
        .with_topo = true,
        .with_tunnels = true,
        .with_nma = true,
        .with_gbsa = true,
        .with_pka = build_options.propka,
        .with_surf = true,
        .with_3di = true,
        .with_sasrank = true,
        .with_inflate = true,
        .gbsa_device = .cpu,
        .nma_device = .cpu,
        .n_threads = 1,
        .weights_3di = &synth_3di.encoder,
    };
    var opts4 = opts1;
    opts4.n_threads = 4;

    const r1 = try profileStructure(alloc, std.testing.io, &s, .{
        .entry_id = "TEST",
        .pocket_id = "TEST_lig",
        .pocket_class = "noncat_ro5_druggable",
        .ligand_coords = &lig,
    }, opts1, null);
    defer {
        for (r1) |*p| p.deinit();
        alloc.free(r1);
    }

    const r4 = try profileStructure(alloc, std.testing.io, &s, .{
        .entry_id = "TEST",
        .pocket_id = "TEST_lig",
        .pocket_class = "noncat_ro5_druggable",
        .ligand_coords = &lig,
    }, opts4, null);
    defer {
        for (r4) |*p| p.deinit();
        alloc.free(r4);
    }

    // Must emit primary cutoff + secondary cutoff (+ optional de-novo pockets).
    try std.testing.expect(r1.len >= 2);
    try std.testing.expectEqual(r1.len, r4.len);

    // Verify 1v4 bit-identical determinism across all 7 axes!
    for (r1, r4) |a, b| {
        try std.testing.expectEqual(a.n_lining_atoms, b.n_lining_atoms);
        try std.testing.expectEqual(a.volume, b.volume);
        try std.testing.expectEqual(a.sphericity, b.sphericity);
        try std.testing.expectEqual(a.elongation, b.elongation);
        try std.testing.expectEqual(a.flatness, b.flatness);
        try std.testing.expectEqual(a.anisotropy, b.anisotropy);
        try std.testing.expectEqual(a.shape_index_mean, b.shape_index_mean);
        try std.testing.expectEqual(a.ses_convex_frac, b.ses_convex_frac);
        try std.testing.expectEqual(a.born_radius_mean, b.born_radius_mean);
        try std.testing.expectEqual(a.force_constant_z, b.force_constant_z);
        try std.testing.expectEqual(a.binding_leverage_z, b.binding_leverage_z);
        try std.testing.expectEqual(a.sasrank_ligand_max, b.sasrank_ligand_max);
        try std.testing.expectEqual(a.di3_entropy, b.di3_entropy);
    }

    const p0 = r1[0];
    try std.testing.expect(p0.n_lining_atoms > 0);
    try std.testing.expect(p0.surf_computed);
    try std.testing.expect(p0.ses_convex_frac.? >= 0.0 and p0.ses_convex_frac.? <= 1.0);
    try std.testing.expect(p0.gbsa_computed);
    try std.testing.expect(p0.born_radius_mean.? > 1.0);
    try std.testing.expect(p0.nma_computed);
    try std.testing.expect(p0.sasrank_computed);
    try std.testing.expect(p0.inflate_computed);
    try std.testing.expect(p0.di3_computed);
    try std.testing.expect(p0.di3_entropy.? >= 0.0);
    if (build_options.propka) {
        try std.testing.expect(p0.pka_computed);
    } else {
        try std.testing.expect(!p0.pka_computed);
        try std.testing.expect(p0.max_abs_dpka == null);
    }

    // Verify JSON, JSONL, CSV, and Snappy Parquet round-trip!
    var json_aw: std.Io.Writer.Allocating = .init(alloc);
    defer json_aw.deinit();
    try writeJson(&json_aw.writer, r1);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, @intCast(r1.len)), parsed.value.object.get("n_profiles").?.integer);

    var csv_aw: std.Io.Writer.Allocating = .init(alloc);
    defer csv_aw.deinit();
    try writeCsv(&csv_aw.writer, r1);
    try std.testing.expect(std.mem.startsWith(u8, csv_aw.written(), "pocket_id,entry_id,"));

    var pq_aw: std.Io.Writer.Allocating = .init(alloc);
    defer pq_aw.deinit();
    try writeParquet(alloc, &pq_aw.writer, r1);
    var pf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
    defer pf.deinit();
    try std.testing.expectEqual(r1.len, pf.numRows());
}

test "pocket_profile: SDF V2000 parser and residue spec parser" {
    const alloc = std.testing.allocator;
    const sdf =
        \\lig
        \\  zbiokit
        \\
        \\  3  2  0  0  0  0  0  0  0  0999 V2000
        \\    1.0000    2.0000    3.0000 C   0  0  0  0  0  0  0  0  0  0  0  0
        \\    2.5000    2.0000    3.0000 O   0  0  0  0  0  0  0  0  0  0  0  0
        \\    3.0000    2.5000    3.0000 H   0  0  0  0  0  0  0  0  0  0  0  0
        \\M  END
        \\$$$$
        \\
    ;
    const coords = try parseSdfHeavyCoords(alloc, sdf);
    defer alloc.free(coords);
    try std.testing.expectEqual(@as(usize, 2), coords.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), coords[0][0], 1e-6);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), coords[1][0], 1e-6);

    const specs = try parseResidueList(alloc, "A:42,A_2:150,B:12A");
    defer alloc.free(specs);
    try std.testing.expectEqual(@as(usize, 3), specs.len);
    try std.testing.expectEqualStrings("A", specs[0].chain);
    try std.testing.expectEqual(@as(i32, 42), specs[0].seq);
    try std.testing.expectEqualStrings("A_2", specs[1].chain);
    try std.testing.expectEqual(@as(i32, 150), specs[1].seq);
    try std.testing.expectEqual(@as(u8, 'A'), specs[2].ins_code);
}

test "pocket_profile: PROPKA sentinel residues (99.99 / |dpKa| >= 25 / non-finite) are ignored" {
    const mkRes = struct {
        fn make(ch: []const u8, seq: i32) zpocket.model.candidate.ResidueRef {
            return .{
                .auth_asym_id = zpocket.model.candidate.ShortStr.fromSlice(ch),
                .auth_seq_id = seq,
                .ins_code = 0,
            };
        }
    }.make;
    const mkPka = struct {
        fn make(ch: []const u8, seq: i32, rt: []const u8, pka: f64, model_pka: f64, desolv: f64) PkaEntry {
            var rt_buf: [4]u8 = @splat(0);
            const n = @min(rt.len, 4);
            @memcpy(rt_buf[0..n], rt[0..n]);
            return .{
                .chain = shortChain(ch),
                .res_num = seq,
                .ins_code = 0,
                .res_type = rt_buf,
                .pka = pka,
                .model_pka = model_pka,
                .desolvation = desolv,
            };
        }
    }.make;

    const lining = [_]zpocket.model.candidate.ResidueRef{
        mkRes("A", 10),
        mkRes("A", 20),
        mkRes("A", 30),
        mkRes("A", 40),
        mkRes("A", 50),
        mkRes("A", 60),
        mkRes("A", 70),
        mkRes("A", 80),
    };

    const entries = [_]PkaEntry{
        // Valid ionizable residues:
        mkPka("A", 10, "ASP", 5.8, 3.8, 1.4), // dpka = +2.0
        mkPka("A", 20, "CYS", 6.5, 9.0, -1.9), // dpka = -2.5 (activated nucleophile)
        // PROPKA 3.5.1 sentinel / non-finite residues that MUST be skipped:
        mkPka("A", 30, "ASP", 99.99, 3.8, 95.0), // +99.99 sentinel (|pka| >= 90)
        mkPka("A", 40, "CYS", -99.99, 9.0, -99.0), // -99.99 sentinel on nucleophile
        mkPka("A", 50, "HIS", -20.0, 6.5, -26.5), // |dpka| = 26.5 >= 25.0 on nucleophile
        mkPka("A", 60, "GLU", 35.0, 4.5, 30.0), // |dpka| = 30.5 >= 25.0
        mkPka("A", 70, "TYR", math.nan(f64), 10.0, 0.0), // NaN pKa
        mkPka("A", 80, "LYS", math.inf(f64), 10.5, 0.0), // +Inf pKa
    };

    const sum = aggregatePkaForLining(&entries, &lining);
    try std.testing.expectEqual(@as(i32, 2), sum.n_ionizable);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), sum.max_abs_dpka, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 2.25), sum.mean_abs_dpka, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.9), sum.max_dpka_desolv, 1e-12);
    try std.testing.expectEqual(@as(i32, 2), sum.n_dpka_gt1_5);
    try std.testing.expect(sum.activated_nuc_dpka != null);
    try std.testing.expectApproxEqAbs(@as(f64, -2.5), sum.activated_nuc_dpka.?, 1e-12);

    // Pocket containing ONLY sentinel residues must cleanly yield zeroed stats & null nucleophile.
    const only_sentinels = aggregatePkaForLining(entries[2..], &lining);
    try std.testing.expectEqual(@as(i32, 0), only_sentinels.n_ionizable);
    try std.testing.expectEqual(@as(f64, 0.0), only_sentinels.max_abs_dpka);
    try std.testing.expectEqual(@as(f64, 0.0), only_sentinels.mean_abs_dpka);
    try std.testing.expectEqual(@as(f64, 0.0), only_sentinels.max_dpka_desolv);
    try std.testing.expectEqual(@as(i32, 0), only_sentinels.n_dpka_gt1_5);
    try std.testing.expect(only_sentinels.activated_nuc_dpka == null);
}

fn buildTwoDomainTernaryCif(allocator: Allocator, include_direct_ppi: bool) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        \\data_TEST_TERNARY
        \\loop_
        \\_struct_asym.id
        \\_struct_asym.entity_id
        \\A 1
        \\B 2
        \\C 1
        \\L 3
        \\W 4
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\
    );
    var atom_id: u32 = 1;
    const offs = [_]struct { el: []const u8, nm: []const u8, dx: f64, dy: f64, dz: f64 }{
        .{ .el = "N", .nm = "N", .dx = -1.2, .dy = 0.0, .dz = 0.0 },
        .{ .el = "C", .nm = "CA", .dx = 0.0, .dy = 0.0, .dz = 0.0 },
        .{ .el = "C", .nm = "C", .dx = 1.2, .dy = 0.2, .dz = 0.0 },
        .{ .el = "O", .nm = "O", .dx = 1.8, .dy = 1.1, .dz = 0.0 },
        .{ .el = "C", .nm = "CB", .dx = 0.0, .dy = -1.3, .dz = 0.5 },
    };

    // Chain A (entity 1): left half of pocket around x = -4.6 (inner face at x = -2.8)
    for (0..10) |k| {
        const kf: f64 = @floatFromInt(k);
        const y = -4.0 + kf * 0.9;
        const z: f64 = if (k % 2 == 0) -1.5 else 1.5;
        for (offs) |o| {
            try w.print("ATOM {d} {s} {s} . LEU A {d} A {d} ? {d:.3} {d:.3} {d:.3} 20.0 1\n", .{
                atom_id, o.el, o.nm, k + 1, k + 1, -4.6 + o.dx, y + o.dy, z + o.dz,
            });
            atom_id += 1;
        }
    }

    // Chain B (entity 2): right half of pocket, mirrored around x = +4.6 (inner face at x = +2.8)
    const b_x: f64 = if (include_direct_ppi) 4.6 else 5.2;
    for (0..10) |k| {
        const kf: f64 = @floatFromInt(k);
        const y = -4.0 + kf * 0.9;
        const z: f64 = if (k % 2 == 0) 1.5 else -1.5;
        for (offs) |o| {
            try w.print("ATOM {d} {s} {s} . VAL B {d} B {d} ? {d:.3} {d:.3} {d:.3} 20.0 1\n", .{
                atom_id, o.el, o.nm, k + 1, k + 1, b_x - o.dx, y + o.dy, z + o.dz,
            });
            atom_id += 1;
        }
    }
    if (include_direct_ppi) {
        // Explicit direct inter-chain A-B contact pair within 8 A of ligand (at y = 4.5, z = 0)
        for (offs) |o| {
            try w.print("ATOM {d} {s} {s} . ALA A 11 A 11 ? {d:.3} {d:.3} {d:.3} 20.0 1\n", .{
                atom_id, o.el, o.nm, -1.6 + o.dx, 4.5 + o.dy, 0.0 + o.dz,
            });
            atom_id += 1;
        }
        for (offs) |o| {
            try w.print("ATOM {d} {s} {s} . ALA B 11 B 11 ? {d:.3} {d:.3} {d:.3} 20.0 1\n", .{
                atom_id, o.el, o.nm, 1.6 - o.dx, 4.5 + o.dy, 0.0 + o.dz,
            });
            atom_id += 1;
        }
    }

    // Distant Chain C (entity 1) at x = +45 A (strictly outside 25 A local shell, tests uncut NMA!)
    for (0..12) |k| {
        const kf: f64 = @floatFromInt(k);
        for (offs) |o| {
            try w.print("ATOM {d} {s} {s} . GLY C {d} C {d} ? {d:.3} {d:.3} {d:.3} 25.0 1\n", .{
                atom_id, o.el, o.nm, k + 1, k + 1, 45.0 + o.dx, kf * 1.5 + o.dy, o.dz,
            });
            atom_id += 1;
        }
    }

    // Planar benzene + carbonyl benzamide-like ligand (chain L, comp BZM) centered symmetrically between A and B
    const r: f64 = 1.39;
    const x_off: f64 = -0.6;
    const lig_atoms = [_]struct { el: []const u8, nm: []const u8, x: f64, y: f64, z: f64 }{
        .{ .el = "C", .nm = "C1", .x = x_off + r * @cos(0.0), .y = r * @sin(0.0), .z = 0.0 },
        .{ .el = "C", .nm = "C2", .x = x_off + r * @cos(math.pi / 3.0), .y = r * @sin(math.pi / 3.0), .z = 0.0 },
        .{ .el = "C", .nm = "C3", .x = x_off + r * @cos(2.0 * math.pi / 3.0), .y = r * @sin(2.0 * math.pi / 3.0), .z = 0.0 },
        .{ .el = "C", .nm = "C4", .x = x_off + r * @cos(math.pi), .y = r * @sin(math.pi), .z = 0.0 },
        .{ .el = "C", .nm = "C5", .x = x_off + r * @cos(4.0 * math.pi / 3.0), .y = r * @sin(4.0 * math.pi / 3.0), .z = 0.0 },
        .{ .el = "C", .nm = "C6", .x = x_off + r * @cos(5.0 * math.pi / 3.0), .y = r * @sin(5.0 * math.pi / 3.0), .z = 0.0 },
        // Exocyclic amide C(=O)NH2 attached at C1 along +x:
        .{ .el = "C", .nm = "C7", .x = x_off + r + 1.48, .y = 0.0, .z = 0.0 },
        .{ .el = "O", .nm = "O1", .x = x_off + r + 1.48 + 0.62, .y = 1.07, .z = 0.0 },
        .{ .el = "N", .nm = "N1", .x = x_off + r + 1.48 + 0.68, .y = -1.16, .z = 0.0 },
    };
    for (lig_atoms) |la| {
        try w.print("HETATM {d} {s} {s} . BZM L . L 101 ? {d:.3} {d:.3} {d:.3} 15.0 1\n", .{
            atom_id, la.el, la.nm, la.x, la.y, la.z,
        });
        atom_id += 1;
    }

    // Bridging crystal water (chain W, comp HOH) within 3.0 A of both ligand O1 and chain B
    try w.print("HETATM {d} O O . HOH W . W 201 ? {d:.3} {d:.3} {d:.3} 18.0 1\n", .{
        atom_id, 2.8, 2.5, 0.0,
    });

    return aw.toOwnedSlice();
}

test "pocket_profile: local-shell 25A + uncut-complex NMA parity, Layer 2 ternary PPI, Layer 3 zchem & Parquet" {
    const alloc = std.testing.allocator;

    // Case 1: Ternary complex WITH direct A-B PPI + distant Chain C (outside 25 A shell)
    const cif_ppi = try buildTwoDomainTernaryCif(alloc, true);
    defer alloc.free(cif_ppi);
    var s_ppi = try structure_mod.parseBytes(alloc, "ternary_ppi.cif", cif_ppi, .{ .include_hetatm = true, .skip_water = false });
    defer s_ppi.deinit();

    var lig = try extractLigandDataByAsym(alloc, &s_ppi, "L", "BZM", null);
    defer lig.deinit();
    try std.testing.expectEqual(@as(usize, 9), lig.coords.len);
    try std.testing.expectEqualStrings("BZM", lig.comp_id);

    const opts_full: ProfileOptions = .{
        .mode = .ligand,
        .cutoff = 4.5,
        .local_shell_radius = 0.0,
        .with_topo = true,
        .with_tunnels = false,
        .with_nma = true,
        .with_gbsa = true,
        .with_surf = false,
        .with_sasrank = true,
        .with_interaction = true,
        .with_ligand = true,
        .gbsa_device = .cpu,
        .nma_device = .cpu,
        .n_threads = 1,
    };
    var opts_shell = opts_full;
    opts_shell.local_shell_radius = 25.0;

    const r_full = try profileStructure(alloc, std.testing.io, &s_ppi, .{
        .entry_id = "TERN",
        .pocket_id = "TERN_L_BZM",
        .ligand_coords = lig.coords,
        .ligand_data = &lig,
    }, opts_full, null);
    defer {
        for (r_full) |*p| p.deinit();
        alloc.free(r_full);
    }

    const r_shell = try profileStructure(alloc, std.testing.io, &s_ppi, .{
        .entry_id = "TERN",
        .pocket_id = "TERN_L_BZM",
        .ligand_coords = lig.coords,
        .ligand_data = &lig,
    }, opts_shell, null);
    defer {
        for (r_shell) |*p| p.deinit();
        alloc.free(r_shell);
    }

    try std.testing.expectEqual(@as(usize, 1), r_full.len);
    try std.testing.expectEqual(@as(usize, 1), r_shell.len);
    const pf = r_full[0];
    const ps = r_shell[0];

    // Local-shell provenance: distant Chain C (12 res) sliced out while full n_protein_res preserved!
    try std.testing.expectEqual(@as(i32, 34), pf.n_protein_res);
    try std.testing.expectEqual(@as(i32, 34), ps.n_protein_res);
    try std.testing.expectApproxEqAbs(@as(f64, 25.0), ps.shell_radius_a, 1e-12);
    try std.testing.expectEqual(@as(i32, 22), ps.shell_n_res);
    try std.testing.expectEqual(@as(i32, 0), pf.shell_n_res);

    // Uncut-complex NMA MUST be bit-for-bit identical between full and 25 A local shell!
    try std.testing.expect(pf.nma_computed and ps.nma_computed);
    try std.testing.expectEqual(pf.force_constant_mean, ps.force_constant_mean);
    try std.testing.expectEqual(pf.force_constant_z, ps.force_constant_z);
    try std.testing.expectEqual(pf.force_constant_rank, ps.force_constant_rank);
    try std.testing.expectEqual(pf.binding_leverage_thermal, ps.binding_leverage_thermal);
    try std.testing.expectEqual(pf.binding_leverage_z, ps.binding_leverage_z);
    try std.testing.expectEqual(pf.fast_dpa_entropy, ps.fast_dpa_entropy);
    try std.testing.expectEqual(pf.prs_effectiveness_mean, ps.prs_effectiveness_mean);
    try std.testing.expectEqual(pf.prs_sensitivity_mean, ps.prs_sensitivity_mean);
    try std.testing.expectEqual(pf.msf_mean, ps.msf_mean);
    try std.testing.expectEqual(pf.lrt_chi_open, ps.lrt_chi_open);

    // Local geometry identical between full and 25 A shell
    try std.testing.expectEqual(pf.n_lining_atoms, ps.n_lining_atoms);
    try std.testing.expectEqual(pf.volume, ps.volume);
    try std.testing.expectApproxEqAbs(pf.surface_area, ps.surface_area, 1e-9);

    // Layer 2: Interaction & ternary decomposition (A + B with direct PPI & bridging water)
    try std.testing.expect(ps.int_computed);
    try std.testing.expect(ps.int_bsa_total.? > 50.0);
    try std.testing.expectApproxEqAbs(ps.int_bsa_total.?, ps.int_bsa_polar.? + ps.int_bsa_apolar.?, 1e-9);
    try std.testing.expectEqual(@as(i32, 2), ps.int_n_contact_chains.?);
    try std.testing.expectEqual(@as(i32, 2), ps.int_n_contact_entities.?);
    try std.testing.expect(ps.int_bsa_chain_dominant_frac.? > 0.35 and ps.int_bsa_chain_dominant_frac.? < 0.85);
    try std.testing.expect(ps.int_direct_ppi_bsa.? > 0.0);
    try std.testing.expect(ps.int_direct_ppi_contacts.? >= 1);
    try std.testing.expect(ps.int_ligand_bridge_ratio.? > 0.0 and ps.int_ligand_bridge_ratio.? < 1.0);
    try std.testing.expect(ps.int_n_bridging_waters.? >= 1);

    // Layer 3: Benzamide (C7 H7 N O, MW = 121.14, 1 arom ring, 1 rot bond, HBD=1, HBA=1, TPSA=43.09, Fsp3=0)
    try std.testing.expect(ps.lig_computed);
    try std.testing.expectEqualStrings("BZM", ps.lig_comp_id);
    try std.testing.expectEqual(@as(i32, 9), ps.lig_heavy_atoms.?);
    try std.testing.expectApproxEqAbs(@as(f64, 121.14), ps.lig_mw.?, 0.2);
    try std.testing.expectEqual(@as(i32, 1), ps.lig_n_rings.?);
    try std.testing.expectEqual(@as(i32, 1), ps.lig_n_arom_rings.?);
    try std.testing.expectEqual(@as(i32, 1), ps.lig_n_rot_bonds.?);
    try std.testing.expectEqual(@as(i32, 1), ps.lig_hbd.?);
    try std.testing.expectEqual(@as(i32, 1), ps.lig_hba.?);
    try std.testing.expectApproxEqAbs(@as(f64, 43.09), ps.lig_tpsa.?, 0.1);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), ps.lig_fsp3.?, 1e-6);
    try std.testing.expect(ps.lig_radius_gyration.? > 1.5);
    try std.testing.expect(ps.lig_npr1.? >= 0.0 and ps.lig_npr1.? <= ps.lig_npr2.? and ps.lig_npr2.? <= 1.0001);
    try std.testing.expect(ps.lig_npr1.? + ps.lig_npr2.? >= 0.99);

    // Case 2: Separated chains (zero direct PPI) -> ligand_bridge_ratio == 1.0
    const cif_noppi = try buildTwoDomainTernaryCif(alloc, false);
    defer alloc.free(cif_noppi);
    var s_noppi = try structure_mod.parseBytes(alloc, "ternary_noppi.cif", cif_noppi, .{ .include_hetatm = true, .skip_water = false });
    defer s_noppi.deinit();
    var lig2 = try extractLigandDataByAsym(alloc, &s_noppi, "L", "BZM", null);
    defer lig2.deinit();
    var opts_l2 = opts_shell;
    opts_l2.with_nma = false;
    opts_l2.with_gbsa = false;
    opts_l2.with_topo = false;
    opts_l2.with_sasrank = false;
    const r_noppi = try profileStructure(alloc, std.testing.io, &s_noppi, .{
        .entry_id = "TERN2",
        .pocket_id = "TERN2_L_BZM",
        .ligand_coords = lig2.coords,
        .ligand_data = &lig2,
    }, opts_l2, null);
    defer {
        for (r_noppi) |*p| p.deinit();
        alloc.free(r_noppi);
    }
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), r_noppi[0].int_direct_ppi_bsa.?, 1e-9);
    try std.testing.expectEqual(@as(i32, 0), r_noppi[0].int_direct_ppi_contacts.?);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), r_noppi[0].int_ligand_bridge_ratio.?, 1e-9);

    // Parquet + CSV + JSON schema round-trip with all 3-layer + local-shell columns
    var pq_aw: std.Io.Writer.Allocating = .init(alloc);
    defer pq_aw.deinit();
    try writeParquet(alloc, &pq_aw.writer, r_shell);
    var pqf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
    defer pqf.deinit();
    try std.testing.expectEqual(@as(usize, 1), pqf.numRows());
}

test "pocket_profile: parseManifestJsonl supports both legacy Atlas and zbiokit catalog events.jsonl" {
    const alloc = std.testing.allocator;
    const manifest =
        \\{"pocket_id":"1ABC_p1","pdbid":"1ABC","pocket_class":"druggable","receptor_cif":"rec.cif","ligand_chain":"L","ligand_resseq":501,"ligand_heavy_atom_coords":[[1.0,2.0,3.0]]}
        \\{"event_id":"5FQD_H_LVY_1","entry_id":"5FQD","primary_model_num":2,"ligand_kind":"small_mol","ligand_comp_id":"LVY","ligand_asym_id":"H","centroid_x":45.2,"centroid_y":130.8,"centroid_z":16.5,"n_contact_entities_4_5a":2,"source_file":"5fqd.bcif.gz"}
        \\
    ;
    const items = try parseManifestJsonl(alloc, manifest);
    defer {
        for (items) |*it| it.deinit(alloc);
        alloc.free(items);
    }
    try std.testing.expectEqual(@as(usize, 2), items.len);

    // Legacy Atlas row
    try std.testing.expectEqualStrings("1ABC_p1", items[0].pocket_id);
    try std.testing.expectEqualStrings("1ABC", items[0].entry_id);
    try std.testing.expectEqualStrings("druggable", items[0].pocket_class);
    try std.testing.expectEqualStrings("rec.cif", items[0].receptor_path);
    try std.testing.expectEqualStrings("L", items[0].ligand_chain.?);
    try std.testing.expectEqual(@as(i32, 501), items[0].ligand_resseq.?);
    try std.testing.expectEqual(@as(usize, 1), items[0].ligand_coords.len);

    // zbiokit catalog events.jsonl row
    try std.testing.expectEqualStrings("5FQD_H_LVY_1", items[1].pocket_id);
    try std.testing.expectEqualStrings("5FQD", items[1].entry_id);
    try std.testing.expectEqualStrings("small_mol", items[1].pocket_class);
    try std.testing.expectEqualStrings("5fqd.bcif.gz", items[1].receptor_path);
    try std.testing.expectEqualStrings("H", items[1].ligand_asym_id.?);
    try std.testing.expectEqualStrings("LVY", items[1].ligand_comp_id.?);
    try std.testing.expectEqual(@as(i32, 2), items[1].primary_model_num.?);
    try std.testing.expectEqual(@as(i32, 2), items[1].n_contact_entities_hint.?);
    try std.testing.expectApproxEqAbs(@as(f64, 45.2), items[1].centroid_hint.?[0], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 130.8), items[1].centroid_hint.?[1], 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 16.5), items[1].centroid_hint.?[2], 1e-9);
}
