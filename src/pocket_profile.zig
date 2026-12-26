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
const zsurf = @import("zsurf");
const zgbsa = @import("zgbsa");
const z3di = @import("z3di");
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;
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

    pub fn deinit(self: *SevenAxisProfile) void {
        if (self.pocket_id.len > 0) self.allocator.free(self.pocket_id);
        if (self.entry_id.len > 0) self.allocator.free(self.entry_id);
        if (self.pocket_class.len > 0) self.allocator.free(self.pocket_class);
        if (self.source_method.len > 0) self.allocator.free(self.source_method);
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
        const sv = views.sasaView();

        var region_ctx = try region_mod.ProteinProfileContext.init(allocator, dv, sv, .{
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

    const pdb_bytes = try s.toPdbBytes(allocator);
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
        try list.append(allocator, .{
            .chain = shortChain(g.chain_id),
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

// ===== Ligand & Residue Input Loaders =====

/// Extract heavy-atom 3D coordinates of a specific ligand `(chain, resseq)` from a parsed complex `Structure`.
pub fn extractLigandFromStructure(
    allocator: Allocator,
    s: *const Structure,
    chain: []const u8,
    resseq: i32,
) ![][3]f64 {
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    for (0..s.residueCount()) |r| {
        const ch_match = std.mem.eql(u8, s.resAuthChainId(r), chain) or
            std.mem.eql(u8, s.resLabelChainId(r), chain);
        if (!ch_match) continue;
        const seq_match = (s.resAuthSeqId(r) == resseq) or
            (s.resLabelSeqId(r) != Structure.null_seq_id and s.resLabelSeqId(r) == resseq);
        if (!seq_match) continue;
        var ai = s.res_atom_start[r];
        while (ai < s.res_atom_end[r]) : (ai += 1) {
            if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
            try coords.append(allocator, .{ s.x[ai], s.y[ai], s.z[ai] });
        }
    }
    return coords.toOwnedSlice(allocator);
}

/// Load heavy-atom 3D coordinates from an external ligand file (`.sdf`, `.mol`, `.cif`, `.pdb`, `.bcif`).
pub fn loadLigandFile(allocator: Allocator, io: std.Io, path: []const u8) ![][3]f64 {
    const base = commons.io.compress.stripExtension(path);
    if (std.ascii.endsWithIgnoreCase(base, ".sdf") or std.ascii.endsWithIgnoreCase(base, ".mol")) {
        const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, 64 * 1024 * 1024);
        defer allocator.free(raw);
        return parseSdfHeavyCoords(allocator, raw);
    }

    var lig_s = try structure_mod.parseFile(allocator, io, path, .{ .include_hetatm = true, .skip_water = true });
    defer lig_s.deinit();
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    for (0..lig_s.atomCount()) |i| {
        if (structure_mod.isHydrogenElement(lig_s.atomElement(i))) continue;
        try coords.append(allocator, .{ lig_s.x[i], lig_s.y[i], lig_s.z[i] });
    }
    return coords.toOwnedSlice(allocator);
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
    residues: []const region_mod.ResidueSpec = &.{},
};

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

    var hub = try StructureProfileHub.init(allocator, s, opts);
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
    if (opts.mode == .ligand or (opts.mode == .both and input.ligand_coords.len > 0)) {
        if (input.ligand_coords.len > 0) {
            var mname_buf: [32]u8 = undefined;
            const mname = std.fmt.bufPrint(&mname_buf, "ligand_{d:.1}A", .{opts.cutoff}) catch "ligand";
            const prof = try exportFgwToFile(allocator, io, &hub, .{
                .ligand_coords = .{ .coords = input.ligand_coords, .cutoff = opts.cutoff },
            }, .{
                .pocket_id = input.pocket_id,
                .entry_id = input.entry_id,
                .pocket_class = input.pocket_class,
                .mode = "ligand",
                .source_method = mname,
                .rank = 1,
                .cutoff = opts.cutoff,
                .fgw_max_points = opts.fgw_max_points,
            }, fgw_cloud_path, &fgw_exported);
            try results.append(allocator, prof);

            if (opts.secondary_cutoff) |cut2| {
                var m2_buf: [32]u8 = undefined;
                const m2 = std.fmt.bufPrint(&m2_buf, "ligand_{d:.1}A", .{cut2}) catch "ligand_2";
                const prof2 = try hub.profileOne(allocator, .{
                    .ligand_coords = .{ .coords = input.ligand_coords, .cutoff = cut2 },
                }, .{
                    .pocket_id = input.pocket_id,
                    .entry_id = input.entry_id,
                    .pocket_class = input.pocket_class,
                    .mode = "ligand",
                    .source_method = m2,
                    .rank = 1,
                    .cutoff = cut2,
                    .fgw_max_points = opts.fgw_max_points,
                }, null, null);
                try results.append(allocator, prof2);
            }
        }
    }

    if (opts.mode == .residues or (opts.mode == .both and input.ligand_coords.len == 0 and input.residues.len > 0)) {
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
        var det = try zpocket.detectPockets(allocator, hub.views.detectionView(), hub.views.sasaView(), pipe_params);
        defer det.deinit();

        const n_emit = @min(det.pockets.len, opts.top_n);
        for (det.pockets[0..n_emit], 0..) |*p, pi| {
            var pid_buf: [64]u8 = undefined;
            const pid = if (opts.mode == .denovo)
                std.fmt.bufPrint(&pid_buf, "{s}_p{d}", .{ input.entry_id, pi + 1 }) catch "pocket"
            else
                std.fmt.bufPrint(&pid_buf, "{s}_denovo_{d}", .{ input.pocket_id, pi + 1 }) catch "denovo";

            const prof = try exportFgwToFile(allocator, io, &hub, .{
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
    ligand_coords: [][3]f64 = &.{},
    residues_4_5: []OwnedResSpec = &.{},
    residues_6_0: []OwnedResSpec = &.{},

    fn deinit(self: *ManifestItem, allocator: Allocator) void {
        allocator.free(self.pocket_id);
        allocator.free(self.entry_id);
        allocator.free(self.pocket_class);
        allocator.free(self.receptor_path);
        if (self.ligand_chain) |lc| allocator.free(lc);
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
            getJsonString(obj, "structure") orelse
            getJsonString(obj, "input") orelse
            getJsonString(obj, "complex_cif") orelse continue;

        const pid_raw = getJsonString(obj, "pocket_id") orelse
            getJsonString(obj, "id") orelse std.fs.path.stem(rec_path);
        const eid_raw = getJsonString(obj, "pdbid") orelse
            getJsonString(obj, "entry_id") orelse pid_raw;
        const pcls_raw = getJsonString(obj, "pocket_class") orelse
            getJsonString(obj, "class") orelse "";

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

/// LPT parallel batch execution over a JSONL manifest (`atlas_cohort.jsonl`).
/// Groups entries sharing the exact same `receptor_cif` so each protein structure +
/// physics context (ENM/GBSA/PROPKA/SES/3Di/SAS) is computed ONCE, sorts groups by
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

    // Group manifest indices by `receptor_path` to avoid re-parsing shared receptors (e.g. decoys).
    const Group = struct {
        path: []const u8,
        file_size: u64,
        item_indices: std.ArrayList(usize) = .empty,
    };
    var group_map: std.StringHashMapUnmanaged(usize) = .empty;
    defer group_map.deinit(allocator);
    var groups: std.ArrayList(Group) = .empty;
    defer {
        for (groups.items) |*g| g.item_indices.deinit(allocator);
        groups.deinit(allocator);
    }

    for (items, 0..) |*it, idx| {
        if (group_map.get(it.receptor_path)) |gi| {
            try groups.items[gi].item_indices.append(allocator, idx);
        } else {
            const gi = groups.items.len;
            const fsz: u64 = if (std.Io.Dir.cwd().statFile(io, it.receptor_path, .{})) |st| st.size else |_| 0;
            try groups.append(allocator, .{ .path = it.receptor_path, .file_size = fsz });
            try groups.items[gi].item_indices.append(allocator, idx);
            try group_map.put(allocator, it.receptor_path, gi);
        }
    }

    // LPT schedule: sort groups descending by file size (tie-break by path for determinism).
    std.mem.sort(Group, groups.items, {}, struct {
        fn lt(_: void, a: Group, b: Group) bool {
            if (a.file_size != b.file_size) return a.file_size > b.file_size;
            return std.mem.lessThan(u8, a.path, b.path);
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
                processGroup(ctx.allocator, ctx.io, grp.path, grp.item_indices.items, ctx.items, ctx.opts, ctx.fgw_dir, ctx.out_slots);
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
    item_indices: []const usize,
    items: []const ManifestItem,
    opts: ProfileOptions,
    fgw_dir: ?[]const u8,
    out_slots: []?SevenAxisProfile,
) void {
    const t0 = std.Io.Clock.Timestamp.now(io, .awake);
    var s = structure_mod.parseFile(allocator, io, receptor_path, .{ .skip_water = true }) catch return;
    defer s.deinit();

    var hub = StructureProfileHub.init(allocator, &s, opts) catch return;
    defer hub.deinit();

    const per_pocket_ms = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.Timestamp.now(io, .awake)).raw.nanoseconds)) /
        (1_000_000.0 * @as(f64, @floatFromInt(@max(item_indices.len, 1))));

    for (item_indices) |ii| {
        const it = &items[ii];
        var res_specs_buf: std.ArrayList(region_mod.ResidueSpec) = .empty;
        defer res_specs_buf.deinit(allocator);

        var target: region_mod.RegionTarget = undefined;
        var mode_str: []const u8 = "ligand";
        var method_buf: [32]u8 = undefined;
        var method_str: []const u8 = "ligand_4.5A";
        var used_cutoff: f64 = opts.cutoff;

        if (it.ligand_coords.len > 0 and opts.mode != .residues) {
            target = .{ .ligand_coords = .{ .coords = it.ligand_coords, .cutoff = opts.cutoff } };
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

        if (hub.profileOne(allocator, target, .{
            .pocket_id = it.pocket_id,
            .entry_id = it.entry_id,
            .pocket_class = it.pocket_class,
            .mode = mode_str,
            .source_method = method_str,
            .rank = 1,
            .cutoff = used_cutoff,
            .fgw_max_points = opts.fgw_max_points,
        }, fgw_w, null)) |prof_val| {
            var prof = prof_val;
            prof.elapsed_ms = per_pocket_ms;
            out_slots[ii] = prof;
        } else |_| {}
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
    "center_x,center_y,center_z,n_lining_atoms,n_lining_residues,n_chains,n_protein_res,protein_sasa," ++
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
    "di3_n_valid,di3_entropy,di3_dominant_state";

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
            ",{d},{d:.6},{d:.6},{d:.3},{d:.4},{d:.4},{d:.4},{d},{d},{d},{d},{d:.4}",
            .{ p.rank, p.score, p.drug_score, p.cutoff, p.centroid[0], p.centroid[1], p.centroid[2], p.n_lining_atoms, p.n_lining_residues, p.n_chains, p.n_protein_res, p.protein_sasa },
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
        try writer.print(",{c}\n", .{p.di3_dominant_state});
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
