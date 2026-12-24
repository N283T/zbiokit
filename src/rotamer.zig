//! Clean-room Lovell/Top8000-style sidechain rotamer evaluation (χ1 / χ2)
//! and MolProbity-style composite quality index.
//!
//! Design & attribution (strictly clean-room MIT Zig, zero external code or grids copied):
//! - Uses analytical wrapped-angular Mahalanobis ellipses centered on the canonical
//!   rotamer modes published in Lovell SC et al., *Proteins* 40(3):389–408 (2000)
//!   ("Penultimate Rotamer Library") and Hintze BJ et al., *Proteins* 84(9):1177–1189
//!   (2016) (Top8000). This is an analytical parametric approximation rather than raw
//!   Top8000 multi-dimensional kernel-density contour grids.
//! - Composite quality index uses the published MolProbity formula from Chen VB et al.,
//!   *Acta Crystallogr D* 66(1):12–21 (2010):
//!   `0.426 * ln(1 + clashscore) + 0.33 * ln(1 + max(0, rota_out% - 1))`
//!   `+ 0.25 * ln(1 + max(0, (100 - rama_fav%) - 2)) + 0.5`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const geom = @import("geom.zig");
const Structure = structure_mod.Structure;

pub const RotamerRegion = enum {
    favored,
    allowed,
    outlier,
    na,
};

pub const ResidueRotamer = struct {
    struct_res_idx: u32,
    chain_idx: u32,
    seq_id: i32,
    ins_code: u8,
    comp_id: []const u8,
    chi1: ?f64 = null,
    chi2: ?f64 = null,
    region: RotamerRegion = .na,
    nearest_mode: []const u8 = "",
    /// Wrapped angular distance (in standard deviations) to nearest canonical mode.
    distance_sd: ?f64 = null,
};

pub const RotamerSummary = struct {
    n_evaluated: usize = 0,
    n_favored: usize = 0,
    n_allowed: usize = 0,
    n_outlier: usize = 0,

    pub fn favoredPct(self: RotamerSummary) f64 {
        if (self.n_evaluated == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.n_favored)) / @as(f64, @floatFromInt(self.n_evaluated));
    }

    pub fn allowedPct(self: RotamerSummary) f64 {
        if (self.n_evaluated == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.n_allowed)) / @as(f64, @floatFromInt(self.n_evaluated));
    }

    pub fn outlierPct(self: RotamerSummary) f64 {
        if (self.n_evaluated == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.n_outlier)) / @as(f64, @floatFromInt(self.n_evaluated));
    }
};

pub const RotamerResult = struct {
    allocator: Allocator,
    residues: []ResidueRotamer,
    summary: RotamerSummary,

    pub fn deinit(self: *RotamerResult) void {
        self.allocator.free(self.residues);
        self.* = undefined;
    }
};

const Mode = struct {
    name: []const u8,
    chi1: f64,
    s1: f64,
    chi2: f64 = 0.0,
    s2: f64 = 0.0,
    has_chi2: bool = false,
};

/// Thresholds (in wrapped SD units) calibrated to Penultimate/Top8000 favored/allowed shells.
const favored_sd_1d: f64 = 2.6;
const allowed_sd_1d: f64 = 3.6;
const favored_sd_2d: f64 = 2.8;
const allowed_sd_2d: f64 = 3.8;

// Canonical χ1 modes (Ser/Thr/Val/Cys) and χ1/χ2 modes (Lovell et al. 2000).
const modes_ser = [_]Mode{
    .{ .name = "p", .chi1 = 62.0, .s1 = 11.0 },
    .{ .name = "m", .chi1 = -65.0, .s1 = 11.0 },
    .{ .name = "t", .chi1 = 177.0, .s1 = 12.0 },
};
const modes_thr = [_]Mode{
    .{ .name = "p", .chi1 = 62.0, .s1 = 10.0 },
    .{ .name = "m", .chi1 = -60.0, .s1 = 10.0 },
    .{ .name = "t", .chi1 = -175.0, .s1 = 11.0 },
};
const modes_val = [_]Mode{
    .{ .name = "t", .chi1 = 175.0, .s1 = 9.0 },
    .{ .name = "m", .chi1 = -60.0, .s1 = 10.0 },
    .{ .name = "p", .chi1 = 63.0, .s1 = 10.0 },
};
const modes_cys = [_]Mode{
    .{ .name = "m", .chi1 = -65.0, .s1 = 11.0 },
    .{ .name = "t", .chi1 = -177.0, .s1 = 12.0 },
    .{ .name = "p", .chi1 = 62.0, .s1 = 12.0 },
};

const modes_ile = [_]Mode{
    .{ .name = "mt", .chi1 = -63.0, .s1 = 10.0, .chi2 = 169.0, .s2 = 13.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -60.0, .s1 = 11.0, .chi2 = -60.0, .s2 = 14.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 62.0, .s1 = 10.0, .chi2 = 170.0, .s2 = 14.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -170.0, .s1 = 11.0, .chi2 = 168.0, .s2 = 14.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -168.0, .s1 = 11.0, .chi2 = 65.0, .s2 = 15.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -64.0, .s1 = 12.0, .chi2 = 95.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_leu = [_]Mode{
    .{ .name = "mt", .chi1 = -65.0, .s1 = 10.0, .chi2 = 175.0, .s2 = 12.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -177.0, .s1 = 10.0, .chi2 = 65.0, .s2 = 12.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -172.0, .s1 = 11.0, .chi2 = 145.0, .s2 = 16.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -85.0, .s1 = 13.0, .chi2 = 65.0, .s2 = 15.0, .has_chi2 = true },
    .{ .name = "pp", .chi1 = 62.0, .s1 = 12.0, .chi2 = 80.0, .s2 = 16.0, .has_chi2 = true },
};
const modes_asn = [_]Mode{
    .{ .name = "m-20", .chi1 = -66.0, .s1 = 11.0, .chi2 = -20.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "m-80", .chi1 = -66.0, .s1 = 11.0, .chi2 = -80.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "m120", .chi1 = -66.0, .s1 = 11.0, .chi2 = 120.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "t30", .chi1 = -174.0, .s1 = 12.0, .chi2 = 30.0, .s2 = 30.0, .has_chi2 = true },
    .{ .name = "t-20", .chi1 = -174.0, .s1 = 12.0, .chi2 = -20.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "p-10", .chi1 = 62.0, .s1 = 12.0, .chi2 = -10.0, .s2 = 28.0, .has_chi2 = true },
    .{ .name = "p30", .chi1 = 62.0, .s1 = 12.0, .chi2 = 30.0, .s2 = 28.0, .has_chi2 = true },
};
const modes_asp = [_]Mode{
    .{ .name = "m-20", .chi1 = -69.0, .s1 = 11.0, .chi2 = -20.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "m-80", .chi1 = -69.0, .s1 = 11.0, .chi2 = 160.0, .s2 = 25.0, .has_chi2 = true },
    .{ .name = "t0", .chi1 = -174.0, .s1 = 12.0, .chi2 = 0.0, .s2 = 28.0, .has_chi2 = true },
    .{ .name = "t70", .chi1 = -174.0, .s1 = 12.0, .chi2 = 70.0, .s2 = 28.0, .has_chi2 = true },
    .{ .name = "p-10", .chi1 = 62.0, .s1 = 12.0, .chi2 = -10.0, .s2 = 28.0, .has_chi2 = true },
};
const modes_gln = [_]Mode{
    .{ .name = "mt", .chi1 = -65.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -65.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -65.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -176.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -176.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 64.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pm", .chi1 = 64.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_glu = [_]Mode{
    .{ .name = "mt", .chi1 = -66.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -66.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -66.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -176.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -176.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tm", .chi1 = -176.0, .s1 = 12.0, .chi2 = -70.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 65.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_his = [_]Mode{
    .{ .name = "m-70", .chi1 = -65.0, .s1 = 11.0, .chi2 = -70.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "m80", .chi1 = -65.0, .s1 = 11.0, .chi2 = 80.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "m170", .chi1 = -65.0, .s1 = 11.0, .chi2 = 170.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "t-80", .chi1 = -177.0, .s1 = 12.0, .chi2 = -80.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "t60", .chi1 = -177.0, .s1 = 12.0, .chi2 = 60.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "p-80", .chi1 = 63.0, .s1 = 12.0, .chi2 = -80.0, .s2 = 22.0, .has_chi2 = true },
    .{ .name = "p80", .chi1 = 63.0, .s1 = 12.0, .chi2 = 80.0, .s2 = 22.0, .has_chi2 = true },
};
const modes_lys = [_]Mode{
    .{ .name = "mt", .chi1 = -66.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -66.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -66.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -176.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -176.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tm", .chi1 = -176.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 64.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_arg = [_]Mode{
    .{ .name = "mt", .chi1 = -66.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -66.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "mp", .chi1 = -66.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -176.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -176.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 64.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "pm", .chi1 = 64.0, .s1 = 12.0, .chi2 = -65.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_met = [_]Mode{
    .{ .name = "mt", .chi1 = -66.0, .s1 = 11.0, .chi2 = 178.0, .s2 = 16.0, .has_chi2 = true },
    .{ .name = "mm", .chi1 = -66.0, .s1 = 11.0, .chi2 = -65.0, .s2 = 16.0, .has_chi2 = true },
    .{ .name = "tt", .chi1 = -176.0, .s1 = 12.0, .chi2 = 178.0, .s2 = 16.0, .has_chi2 = true },
    .{ .name = "tp", .chi1 = -176.0, .s1 = 12.0, .chi2 = 65.0, .s2 = 17.0, .has_chi2 = true },
    .{ .name = "pt", .chi1 = 64.0, .s1 = 12.0, .chi2 = 180.0, .s2 = 17.0, .has_chi2 = true },
};
const modes_phe_tyr = [_]Mode{
    .{ .name = "m-85", .chi1 = -65.0, .s1 = 11.0, .chi2 = -85.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "m-30", .chi1 = -65.0, .s1 = 11.0, .chi2 = -30.0, .s2 = 20.0, .has_chi2 = true },
    .{ .name = "t80", .chi1 = -177.0, .s1 = 11.0, .chi2 = 80.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "p90", .chi1 = 63.0, .s1 = 11.0, .chi2 = 90.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_trp = [_]Mode{
    .{ .name = "m95", .chi1 = -65.0, .s1 = 11.0, .chi2 = 95.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "m-90", .chi1 = -65.0, .s1 = 11.0, .chi2 = -90.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "m0", .chi1 = -65.0, .s1 = 11.0, .chi2 = -5.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "t90", .chi1 = -177.0, .s1 = 11.0, .chi2 = 90.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "t-105", .chi1 = -177.0, .s1 = 11.0, .chi2 = -105.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "p-90", .chi1 = 63.0, .s1 = 11.0, .chi2 = -90.0, .s2 = 18.0, .has_chi2 = true },
    .{ .name = "p90", .chi1 = 63.0, .s1 = 11.0, .chi2 = 90.0, .s2 = 18.0, .has_chi2 = true },
};
const modes_pro = [_]Mode{
    .{ .name = "exo", .chi1 = -25.0, .s1 = 10.0, .chi2 = 36.0, .s2 = 12.0, .has_chi2 = true },
    .{ .name = "endo", .chi1 = 27.0, .s1 = 10.0, .chi2 = -36.0, .s2 = 12.0, .has_chi2 = true },
};

fn modesForComp(comp: []const u8) ?[]const Mode {
    const one = structure_mod.compToOneLetter(comp);
    return switch (one) {
        'S' => &modes_ser,
        'T' => &modes_thr,
        'V' => &modes_val,
        'C' => &modes_cys,
        'I' => &modes_ile,
        'L' => &modes_leu,
        'N' => &modes_asn,
        'D' => &modes_asp,
        'Q' => &modes_gln,
        'E' => &modes_glu,
        'H' => &modes_his,
        'K' => &modes_lys,
        'R' => &modes_arg,
        'M' => &modes_met,
        'F', 'Y' => &modes_phe_tyr,
        'W' => &modes_trp,
        'P' => &modes_pro,
        else => null,
    };
}

/// Shortest signed angular difference in `[-180, 180]`.
inline fn wrapDiff(a: f64, b: f64) f64 {
    var d = a - b;
    while (d > 180.0) d -= 360.0;
    while (d < -180.0) d += 360.0;
    return d;
}

/// Fold symmetric aromatic χ2 (`PHE`/`TYR` CD1/CD2 equivalent) into `[-90, 90]`,
/// or `wrapDiff` modulo 180° for PHE/TYR so e.g. `-85°` and `+95°` match identically.
inline fn wrapDiffSymmetric180(a: f64, b: f64) f64 {
    var d = a - b;
    while (d > 90.0) d -= 180.0;
    while (d < -90.0) d += 180.0;
    return d;
}

pub const Classification = struct {
    region: RotamerRegion,
    nearest_mode: []const u8,
    distance_sd: ?f64,
};

pub fn classify(comp: []const u8, chi1_opt: ?f64, chi2_opt: ?f64) Classification {
    const modes = modesForComp(comp) orelse return .{ .region = .na, .nearest_mode = "", .distance_sd = null };
    const chi1 = chi1_opt orelse return .{ .region = .na, .nearest_mode = "", .distance_sd = null };
    const one = structure_mod.compToOneLetter(comp);
    const sym_chi2 = (one == 'F' or one == 'Y' or one == 'D');

    const need_chi2 = modes[0].has_chi2;
    if (need_chi2 and chi2_opt == null) {
        // Fallback: evaluate χ1 only when χ2 atom is missing.
        var best_d: f64 = std.math.inf(f64);
        var best_name: []const u8 = "";
        for (modes) |m| {
            const z1 = wrapDiff(chi1, m.chi1) / m.s1;
            const d = @abs(z1);
            if (d < best_d) {
                best_d = d;
                best_name = m.name;
            }
        }
        const reg: RotamerRegion = if (best_d <= favored_sd_1d)
            .favored
        else if (best_d <= allowed_sd_1d)
            .allowed
        else
            .outlier;
        return .{ .region = reg, .nearest_mode = best_name, .distance_sd = best_d };
    }

    var best_d: f64 = std.math.inf(f64);
    var best_name: []const u8 = "";
    for (modes) |m| {
        const z1 = wrapDiff(chi1, m.chi1) / m.s1;
        const d = if (m.has_chi2) blk: {
            const c2 = chi2_opt.?;
            const d2 = if (sym_chi2) wrapDiffSymmetric180(c2, m.chi2) else wrapDiff(c2, m.chi2);
            const z2 = d2 / m.s2;
            break :blk @sqrt(z1 * z1 + z2 * z2);
        } else @abs(z1);
        if (d < best_d) {
            best_d = d;
            best_name = m.name;
        }
    }

    const fav_cut = if (need_chi2) favored_sd_2d else favored_sd_1d;
    const all_cut = if (need_chi2) allowed_sd_2d else allowed_sd_1d;
    const reg: RotamerRegion = if (best_d <= fav_cut)
        .favored
    else if (best_d <= all_cut)
        .allowed
    else
        .outlier;
    return .{ .region = reg, .nearest_mode = best_name, .distance_sd = best_d };
}

/// Evaluate sidechain rotamers directly from a `geom.GeometryResult` (avoids recomputing χ angles).
pub fn evaluateFromGeom(allocator: Allocator, g: *const geom.GeometryResult) !RotamerResult {
    const out = try allocator.alloc(ResidueRotamer, g.residues.len);
    errdefer allocator.free(out);
    var summary = RotamerSummary{};

    for (g.residues, 0..) |rg, i| {
        const cls = classify(rg.comp_id, rg.chi1, rg.chi2);
        out[i] = .{
            .struct_res_idx = rg.struct_res_idx,
            .chain_idx = rg.chain_idx,
            .seq_id = rg.seq_id,
            .ins_code = rg.ins_code,
            .comp_id = rg.comp_id,
            .chi1 = rg.chi1,
            .chi2 = rg.chi2,
            .region = cls.region,
            .nearest_mode = cls.nearest_mode,
            .distance_sd = cls.distance_sd,
        };
        if (cls.region != .na) {
            summary.n_evaluated += 1;
            switch (cls.region) {
                .favored => summary.n_favored += 1,
                .allowed => summary.n_allowed += 1,
                .outlier => summary.n_outlier += 1,
                .na => unreachable,
            }
        }
    }

    return .{
        .allocator = allocator,
        .residues = out,
        .summary = summary,
    };
}

/// Evaluate sidechain rotamers directly on a parsed `Structure`.
pub fn calculate(allocator: Allocator, s: *const Structure, opts: geom.GeometryOptions) !RotamerResult {
    var g = try geom.calculate(allocator, s, opts);
    defer g.deinit();
    return try evaluateFromGeom(allocator, &g);
}

/// MolProbity-style composite quality index (Chen et al., *Acta Crystallogr D* 66:12–21, 2010).
/// Lower is better (roughly calibrated to crystallographic resolution in Å; minimum 0.50).
pub fn molprobityScore(clashscore: f64, rama_favored_pct: f64, rotamer_outlier_pct: f64) f64 {
    const clash_term = 0.426 * @log(1.0 + @max(0.0, clashscore));
    const rota_term = 0.33 * @log(1.0 + @max(0.0, rotamer_outlier_pct - 1.0));
    const rama_term = 0.25 * @log(1.0 + @max(0.0, (100.0 - rama_favored_pct) - 2.0));
    return clash_term + rota_term + rama_term + 0.5;
}

test "rotamer classifies canonical favored modes and eclipsed outliers" {
    try std.testing.expectEqual(RotamerRegion.favored, classify("VAL", 175.0, null).region);
    try std.testing.expectEqual(RotamerRegion.outlier, classify("VAL", 0.0, null).region);
    try std.testing.expectEqual(RotamerRegion.favored, classify("LEU", -65.0, 175.0).region);
    try std.testing.expectEqual(RotamerRegion.outlier, classify("LEU", 0.0, 0.0).region);
    try std.testing.expectEqual(RotamerRegion.favored, classify("PHE", -65.0, 95.0).region); // symmetric to -85
    try std.testing.expectEqual(RotamerRegion.outlier, classify("PHE", 120.0, 0.0).region);
    try std.testing.expectEqual(RotamerRegion.na, classify("ALA", null, null).region);
    try std.testing.expectEqual(RotamerRegion.na, classify("GLY", null, null).region);
}

test "molprobityScore matches Chen et al. (2010) formula" {
    // Ideal structure: 0.50
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), molprobityScore(0.0, 100.0, 0.0), 1e-12);
    // Reference check: clash=3, rama_fav=98, rota_out=1 -> 0.426*ln(4)+0.5
    const expected = 0.426 * @log(4.0) + 0.5;
    try std.testing.expectApproxEqAbs(expected, molprobityScore(3.0, 98.0, 1.0), 1e-12);
    // Poor structure should score strictly worse than good structure
    try std.testing.expect(molprobityScore(25.0, 85.0, 8.0) > molprobityScore(3.0, 98.0, 1.0));
}
