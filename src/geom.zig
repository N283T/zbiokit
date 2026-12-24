//! Comprehensive protein geometry & stereochemical validation:
//! - Backbone dihedrals: φ (phi), ψ (psi), ω (omega)
//! - Sidechain rotamers: χ1, χ2, χ3, χ4 (IUPAC heavy-atom definitions)
//! - Ramachandran classification: favored / allowed / outlier (general, Gly, Pro, pre-Pro)
//! - Cis-peptide detection (`|ω| < 30°`, distinguishing cis-Pro vs non-Pro cis)
//! - Engh & Huber covalent bond-length and bond-angle z-score checks
//! - Cα chirality check (L-amino acid improper/signed volume check)
//! - Optional chain & residue selection filter

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;
const Vec3 = structure_mod.Vec3;

pub const RamaClass = enum {
    general,
    gly,
    pro,
    pre_pro,
};

pub const RamaRegion = enum {
    favored,
    allowed,
    outlier,
    na,
};

pub const GeometryOptions = struct {
    chain: ?[]const u8 = null,
    res_start: ?i32 = null,
    res_end: ?i32 = null,
    /// Maximum C(i-1)-N(i) peptide bond distance to consider residues covalently linked.
    max_peptide_bond: f64 = 2.5,
};

pub const ResidueGeom = struct {
    struct_res_idx: u32,
    chain_idx: u32,
    seq_id: i32,
    ins_code: u8,
    comp_id: []const u8,
    phi: ?f64 = null,
    psi: ?f64 = null,
    omega: ?f64 = null,
    chi1: ?f64 = null,
    chi2: ?f64 = null,
    chi3: ?f64 = null,
    chi4: ?f64 = null,
    rama_class: RamaClass = .general,
    rama_region: RamaRegion = .na,
    is_cis: bool = false,
    is_trans: bool = false,
    ca_chirality_ok: ?bool = null,
    max_bond_z: f64 = 0.0,
    max_angle_z: f64 = 0.0,
};

pub const GeometrySummary = struct {
    n_residues: usize = 0,
    n_rama_eval: usize = 0,
    n_rama_favored: usize = 0,
    n_rama_allowed: usize = 0,
    n_rama_outlier: usize = 0,
    n_cis_peptides: usize = 0,
    n_cis_non_pro: usize = 0,
    n_bond_outliers: usize = 0, // |z| > 4.0
    n_angle_outliers: usize = 0, // |z| > 4.0
    n_chirality_outliers: usize = 0,
    rmsz_bonds: f64 = 0.0,
    rmsz_angles: f64 = 0.0,

    pub fn ramaFavoredPct(self: GeometrySummary) f64 {
        if (self.n_rama_eval == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.n_rama_favored)) / @as(f64, @floatFromInt(self.n_rama_eval));
    }
    pub fn ramaOutlierPct(self: GeometrySummary) f64 {
        if (self.n_rama_eval == 0) return 0.0;
        return 100.0 * @as(f64, @floatFromInt(self.n_rama_outlier)) / @as(f64, @floatFromInt(self.n_rama_eval));
    }
};

pub const GeometryResult = struct {
    allocator: Allocator,
    residues: []ResidueGeom,
    summary: GeometrySummary,

    pub fn deinit(self: *GeometryResult) void {
        self.allocator.free(self.residues);
        self.* = undefined;
    }
};

// ============================================================================
// Pure vector geometry (IUPAC signed torsion in degrees)
// ============================================================================

inline fn sub(a: Vec3, b: Vec3) Vec3 {
    return .{ a[0] - b[0], a[1] - b[1], a[2] - b[2] };
}
inline fn dot(a: Vec3, b: Vec3) f64 {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
inline fn cross(a: Vec3, b: Vec3) Vec3 {
    return .{ a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0] };
}
inline fn norm(a: Vec3) f64 {
    return @sqrt(dot(a, a));
}
pub fn distance(a: Vec3, b: Vec3) f64 {
    return norm(sub(a, b));
}
pub fn angleDeg(a: Vec3, b: Vec3, c: Vec3) ?f64 {
    const ba = sub(a, b);
    const bc = sub(c, b);
    const denom = norm(ba) * norm(bc);
    if (denom <= 1e-12) return null;
    return std.math.acos(std.math.clamp(dot(ba, bc) / denom, -1.0, 1.0)) * (180.0 / std.math.pi);
}

/// Signed IUPAC torsion in `[-180, 180]` degrees (matches BioPython/MDTraj/zgeom).
pub fn dihedralDeg(a: Vec3, b: Vec3, c: Vec3, d: Vec3) ?f64 {
    const b1 = sub(b, a);
    const b2 = sub(c, b);
    const b3 = sub(d, c);
    const n1 = cross(b1, b2);
    const n2 = cross(b2, b3);
    const b1_len = norm(b1);
    const b2_len = norm(b2);
    const b3_len = norm(b3);
    if (b1_len <= 1e-12 or b2_len <= 1e-12 or b3_len <= 1e-12) return null;
    if (norm(n1) / (b1_len * b2_len) <= 1e-12 or norm(n2) / (b2_len * b3_len) <= 1e-12) return null;
    const b2n = Vec3{ b2[0] / b2_len, b2[1] / b2_len, b2[2] / b2_len };
    const m = cross(b2n, n1);
    return std.math.atan2(dot(m, n2), dot(n1, n2)) * (180.0 / std.math.pi);
}

// ============================================================================
// Sidechain χ1–χ4 IUPAC definitions
// ============================================================================

const ChiDef = struct {
    a1: []const u8,
    a2: []const u8,
    a3: []const u8,
    a4: []const u8,
};

fn chiDef(comp: []const u8, chi_num: u8) ?ChiDef {
    const one = structure_mod.compToOneLetter(comp);
    return switch (chi_num) {
        1 => switch (one) {
            'R', 'N', 'D', 'Q', 'E', 'H', 'L', 'K', 'M', 'F', 'P', 'W', 'Y' => .{ .a1 = "N", .a2 = "CA", .a3 = "CB", .a4 = "CG" },
            'C' => .{ .a1 = "N", .a2 = "CA", .a3 = "CB", .a4 = "SG" },
            'I', 'V' => .{ .a1 = "N", .a2 = "CA", .a3 = "CB", .a4 = "CG1" },
            'S' => .{ .a1 = "N", .a2 = "CA", .a3 = "CB", .a4 = "OG" },
            'T' => .{ .a1 = "N", .a2 = "CA", .a3 = "CB", .a4 = "OG1" },
            else => null,
        },
        2 => switch (one) {
            'R', 'Q', 'E', 'K', 'P' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "CD" },
            'N' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "OD1" },
            'D' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "OD1" },
            'H' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "ND1" },
            'I' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG1", .a4 = "CD1" },
            'L', 'F', 'W', 'Y' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "CD1" },
            'M' => .{ .a1 = "CA", .a2 = "CB", .a3 = "CG", .a4 = "SD" },
            else => null,
        },
        3 => switch (one) {
            'R' => .{ .a1 = "CB", .a2 = "CG", .a3 = "CD", .a4 = "NE" },
            'Q' => .{ .a1 = "CB", .a2 = "CG", .a3 = "CD", .a4 = "OE1" },
            'E' => .{ .a1 = "CB", .a2 = "CG", .a3 = "CD", .a4 = "OE1" },
            'K' => .{ .a1 = "CB", .a2 = "CG", .a3 = "CD", .a4 = "CE" },
            'M' => .{ .a1 = "CB", .a2 = "CG", .a3 = "SD", .a4 = "CE" },
            else => null,
        },
        4 => switch (one) {
            'R' => .{ .a1 = "CG", .a2 = "CD", .a3 = "NE", .a4 = "CZ" },
            'K' => .{ .a1 = "CG", .a2 = "CD", .a3 = "CE", .a4 = "NZ" },
            else => null,
        },
        else => null,
    };
}

fn computeChi(s: *const Structure, r: usize, comp: []const u8, chi_num: u8) ?f64 {
    const def = chiDef(comp, chi_num) orelse return null;
    const a1i = s.findAtom(r, def.a1) orelse return null;
    const a2i = s.findAtom(r, def.a2) orelse return null;
    const a3i = s.findAtom(r, def.a3) orelse return null;
    const a4i = s.findAtom(r, def.a4) orelse return null;
    return dihedralDeg(s.atomPos(a1i), s.atomPos(a2i), s.atomPos(a3i), s.atomPos(a4i));
}

// ============================================================================
// Ramachandran classification (Top8000 / Richardson-style analytic contours)
// ============================================================================

fn inBox(phi: f64, psi: f64, pmin: f64, pmax: f64, smin: f64, smax: f64) bool {
    return phi >= pmin and phi <= pmax and psi >= smin and psi <= smax;
}

/// Analytic class-specific Ramachandran region check (general, Gly, Pro, pre-Pro).
/// Note: Approximates Richardson Top8000/MolProbity 98%/99.95% density contours via
/// smooth bounding boxes (documented caveat vs full 2°×2° Top8000 lookup tables).
pub fn classifyRamachandran(phi: f64, psi: f64, cls: RamaClass) RamaRegion {
    switch (cls) {
        .general => {
            // Favored: right-handed α (incl. 3/10 & C-cap shoulder), β-sheet / PPII, left-handed α.
            if (inBox(phi, psi, -120, -35, -62, 5) or
                inBox(phi, psi, -175, -42, 92, 180) or
                inBox(phi, psi, -175, -60, -180, -148) or
                inBox(phi, psi, 38, 88, 5, 72))
            {
                return .favored;
            }
            if (inBox(phi, psi, -180, -20, -85, 30) or
                inBox(phi, psi, -180, -25, 60, 180) or
                inBox(phi, psi, -180, -40, -180, -128) or
                inBox(phi, psi, 20, 120, -25, 105))
            {
                return .allowed;
            }
            return .outlier;
        },
        .gly => {
            if (inBox(phi, psi, -120, -35, -65, 20) or
                inBox(phi, psi, 35, 120, -20, 65) or
                inBox(phi, psi, -180, -50, 100, 180) or
                inBox(phi, psi, 50, 180, -180, -100) or
                inBox(phi, psi, -180, -100, -180, -120) or
                inBox(phi, psi, 100, 180, 120, 180))
            {
                return .favored;
            }
            if (inBox(phi, psi, -180, -15, -180, 180) or
                inBox(phi, psi, 15, 180, -180, 180) or
                inBox(phi, psi, -180, 180, -180, -90) or
                inBox(phi, psi, -180, 180, 90, 180))
            {
                return .allowed;
            }
            return .outlier;
        },
        .pro => {
            if (inBox(phi, psi, -98, -35, 115, 180) or
                inBox(phi, psi, -98, -35, -180, -145) or
                inBox(phi, psi, -98, -35, -58, 12))
            {
                return .favored;
            }
            if (inBox(phi, psi, -115, -22, -78, 40) or
                inBox(phi, psi, -115, -22, 90, 180) or
                inBox(phi, psi, -115, -22, -180, -130))
            {
                return .allowed;
            }
            return .outlier;
        },
        .pre_pro => {
            if (inBox(phi, psi, -170, -40, 90, 180) or
                inBox(phi, psi, -170, -55, -180, -148) or
                inBox(phi, psi, -110, -38, -60, 0) or
                inBox(phi, psi, 40, 82, 18, 70))
            {
                return .favored;
            }
            if (inBox(phi, psi, -180, -20, 60, 180) or
                inBox(phi, psi, -145, -25, -78, 25) or
                inBox(phi, psi, -180, -45, -180, -135) or
                inBox(phi, psi, 28, 100, 0, 90))
            {
                return .allowed;
            }
            return .outlier;
        },
    }
}

// ============================================================================
// Engh & Huber (1991/2001) backbone ideal bond lengths & angles
// ============================================================================

const IdealParam = struct { mean: f64, std: f64 };
const ideal_n_ca = IdealParam{ .mean = 1.458, .std = 0.019 };
const ideal_ca_c = IdealParam{ .mean = 1.525, .std = 0.021 };
const ideal_c_o = IdealParam{ .mean = 1.231, .std = 0.020 };
const ideal_c_n_peptide = IdealParam{ .mean = 1.329, .std = 0.014 };
const ideal_n_ca_c = IdealParam{ .mean = 111.2, .std = 2.8 };
const ideal_ca_c_o = IdealParam{ .mean = 120.8, .std = 1.7 };
const ideal_ca_c_n = IdealParam{ .mean = 116.2, .std = 2.0 };
const ideal_o_c_n = IdealParam{ .mean = 123.0, .std = 1.6 };
const ideal_c_n_ca = IdealParam{ .mean = 121.7, .std = 1.8 };

inline fn zScore(val: f64, p: IdealParam) f64 {
    return (val - p.mean) / p.std;
}

/// Evaluate backbone & sidechain geometry directly on a single-parse `Structure`.
pub fn calculate(allocator: Allocator, s: *const Structure, opts: GeometryOptions) !GeometryResult {
    var list: std.ArrayList(ResidueGeom) = .empty;
    errdefer list.deinit(allocator);

    // Collect selected protein residues (retaining chain continuity).
    var prot_idx: std.ArrayList(u32) = .empty;
    defer prot_idx.deinit(allocator);
    for (0..s.residueCount()) |r| {
        if (!s.res_is_protein[r]) continue;
        if (opts.chain) |ch| {
            if (!std.mem.eql(u8, s.resChainId(r), ch) and !std.mem.eql(u8, s.resAuthChainId(r), ch)) continue;
        }
        if (opts.res_start) |lo| if (s.res_seq_id[r] < lo) continue;
        if (opts.res_end) |hi| if (s.res_seq_id[r] > hi) continue;
        try prot_idx.append(allocator, @intCast(r));
    }

    var summary = GeometrySummary{ .n_residues = prot_idx.items.len };
    var bond_z2_sum: f64 = 0.0;
    var bond_z_n: usize = 0;
    var angle_z2_sum: f64 = 0.0;
    var angle_z_n: usize = 0;

    for (prot_idx.items, 0..) |r, idx| {
        const comp = s.resCompId(r);
        const ci = s.res_chain[r];
        const ni = s.res_n[r];
        const cai = s.res_ca[r];
        const c_atom = s.res_c[r];
        const oi = s.res_o[r];
        const cbi = s.res_cb[r];

        var rg = ResidueGeom{
            .struct_res_idx = r,
            .chain_idx = ci,
            .seq_id = s.res_seq_id[r],
            .ins_code = s.res_ins_code[r],
            .comp_id = comp,
        };

        // Check peptide bond links to prev/next.
        const has_prev = if (idx > 0) blk: {
            const pr = prot_idx.items[idx - 1];
            if (s.res_chain[pr] != ci) break :blk false;
            const pc = s.res_c[pr];
            if (pc == Structure.null_atom or ni == Structure.null_atom) break :blk false;
            break :blk distance(s.atomPos(pc), s.atomPos(ni)) <= opts.max_peptide_bond;
        } else false;

        const has_next = if (idx + 1 < prot_idx.items.len) blk: {
            const nr = prot_idx.items[idx + 1];
            if (s.res_chain[nr] != ci) break :blk false;
            const nn = s.res_n[nr];
            if (c_atom == Structure.null_atom or nn == Structure.null_atom) break :blk false;
            break :blk distance(s.atomPos(c_atom), s.atomPos(nn)) <= opts.max_peptide_bond;
        } else false;

        if (has_prev and ni != Structure.null_atom and cai != Structure.null_atom and c_atom != Structure.null_atom) {
            const pc = s.res_c[prot_idx.items[idx - 1]];
            rg.phi = dihedralDeg(s.atomPos(pc), s.atomPos(ni), s.atomPos(cai), s.atomPos(c_atom));
        }
        if (has_next and ni != Structure.null_atom and cai != Structure.null_atom and c_atom != Structure.null_atom) {
            const nr = prot_idx.items[idx + 1];
            const nn = s.res_n[nr];
            const nca = s.res_ca[nr];
            rg.psi = dihedralDeg(s.atomPos(ni), s.atomPos(cai), s.atomPos(c_atom), s.atomPos(nn));
            if (nca != Structure.null_atom) {
                rg.omega = dihedralDeg(s.atomPos(cai), s.atomPos(c_atom), s.atomPos(nn), s.atomPos(nca));
            }
        }

        // Sidechain chi1..chi4
        rg.chi1 = computeChi(s, r, comp, 1);
        rg.chi2 = computeChi(s, r, comp, 2);
        rg.chi3 = computeChi(s, r, comp, 3);
        rg.chi4 = computeChi(s, r, comp, 4);

        // Ramachandran class & region
        const is_gly = std.ascii.eqlIgnoreCase(comp, "GLY");
        const is_pro = std.ascii.eqlIgnoreCase(comp, "PRO") or std.ascii.eqlIgnoreCase(comp, "HYP");
        const next_is_pro = has_next and blk: {
            const nc = s.resCompId(prot_idx.items[idx + 1]);
            break :blk std.ascii.eqlIgnoreCase(nc, "PRO") or std.ascii.eqlIgnoreCase(nc, "HYP");
        };
        rg.rama_class = if (is_gly) .gly else if (is_pro) .pro else if (next_is_pro) .pre_pro else .general;
        if (rg.phi != null and rg.psi != null) {
            rg.rama_region = classifyRamachandran(rg.phi.?, rg.psi.?, rg.rama_class);
            summary.n_rama_eval += 1;
            switch (rg.rama_region) {
                .favored => summary.n_rama_favored += 1,
                .allowed => summary.n_rama_allowed += 1,
                .outlier => summary.n_rama_outlier += 1,
                .na => {},
            }
        }

        // Cis/trans peptide (omega belongs to peptide bond i -> i+1).
        if (rg.omega) |om| {
            if (@abs(om) < 30.0) {
                rg.is_cis = true;
                summary.n_cis_peptides += 1;
                if (!next_is_pro) summary.n_cis_non_pro += 1;
            } else if (@abs(om) > 150.0) {
                rg.is_trans = true;
            }
        }

        // Cα chirality check (L-amino acids have positive signed volume of (N-CA) × (C-CA) · (CB-CA)).
        if (!is_gly and ni != Structure.null_atom and cai != Structure.null_atom and c_atom != Structure.null_atom and cbi != Structure.null_atom) {
            const v_n = sub(s.atomPos(ni), s.atomPos(cai));
            const v_c = sub(s.atomPos(c_atom), s.atomPos(cai));
            const v_cb = sub(s.atomPos(cbi), s.atomPos(cai));
            const vol = dot(cross(v_n, v_c), v_cb);
            rg.ca_chirality_ok = vol > 0.0;
            if (vol <= 0.0) summary.n_chirality_outliers += 1;
        }

        // Engh-Huber bond lengths & angles
        if (ni != Structure.null_atom and cai != Structure.null_atom) {
            const z = zScore(distance(s.atomPos(ni), s.atomPos(cai)), ideal_n_ca);
            rg.max_bond_z = @max(rg.max_bond_z, @abs(z));
            bond_z2_sum += z * z;
            bond_z_n += 1;
            if (@abs(z) > 4.0) summary.n_bond_outliers += 1;
        }
        if (cai != Structure.null_atom and c_atom != Structure.null_atom) {
            const z = zScore(distance(s.atomPos(cai), s.atomPos(c_atom)), ideal_ca_c);
            rg.max_bond_z = @max(rg.max_bond_z, @abs(z));
            bond_z2_sum += z * z;
            bond_z_n += 1;
            if (@abs(z) > 4.0) summary.n_bond_outliers += 1;
        }
        if (c_atom != Structure.null_atom and oi != Structure.null_atom) {
            const z = zScore(distance(s.atomPos(c_atom), s.atomPos(oi)), ideal_c_o);
            rg.max_bond_z = @max(rg.max_bond_z, @abs(z));
            bond_z2_sum += z * z;
            bond_z_n += 1;
            if (@abs(z) > 4.0) summary.n_bond_outliers += 1;
        }
        if (has_next and c_atom != Structure.null_atom) {
            const nr = prot_idx.items[idx + 1];
            const nn = s.res_n[nr];
            const z = zScore(distance(s.atomPos(c_atom), s.atomPos(nn)), ideal_c_n_peptide);
            rg.max_bond_z = @max(rg.max_bond_z, @abs(z));
            bond_z2_sum += z * z;
            bond_z_n += 1;
            if (@abs(z) > 4.0) summary.n_bond_outliers += 1;

            if (cai != Structure.null_atom) {
                if (angleDeg(s.atomPos(cai), s.atomPos(c_atom), s.atomPos(nn))) |a| {
                    const az = zScore(a, ideal_ca_c_n);
                    rg.max_angle_z = @max(rg.max_angle_z, @abs(az));
                    angle_z2_sum += az * az;
                    angle_z_n += 1;
                    if (@abs(az) > 4.0) summary.n_angle_outliers += 1;
                }
            }
            if (oi != Structure.null_atom) {
                if (angleDeg(s.atomPos(oi), s.atomPos(c_atom), s.atomPos(nn))) |a| {
                    const az = zScore(a, ideal_o_c_n);
                    rg.max_angle_z = @max(rg.max_angle_z, @abs(az));
                    angle_z2_sum += az * az;
                    angle_z_n += 1;
                    if (@abs(az) > 4.0) summary.n_angle_outliers += 1;
                }
            }
            const nca = s.res_ca[nr];
            if (nca != Structure.null_atom) {
                if (angleDeg(s.atomPos(c_atom), s.atomPos(nn), s.atomPos(nca))) |a| {
                    const az = zScore(a, ideal_c_n_ca);
                    rg.max_angle_z = @max(rg.max_angle_z, @abs(az));
                    angle_z2_sum += az * az;
                    angle_z_n += 1;
                    if (@abs(az) > 4.0) summary.n_angle_outliers += 1;
                }
            }
        }
        if (ni != Structure.null_atom and cai != Structure.null_atom and c_atom != Structure.null_atom) {
            if (angleDeg(s.atomPos(ni), s.atomPos(cai), s.atomPos(c_atom))) |a| {
                const az = zScore(a, ideal_n_ca_c);
                rg.max_angle_z = @max(rg.max_angle_z, @abs(az));
                angle_z2_sum += az * az;
                angle_z_n += 1;
                if (@abs(az) > 4.0) summary.n_angle_outliers += 1;
            }
        }
        if (cai != Structure.null_atom and c_atom != Structure.null_atom and oi != Structure.null_atom) {
            if (angleDeg(s.atomPos(cai), s.atomPos(c_atom), s.atomPos(oi))) |a| {
                const az = zScore(a, ideal_ca_c_o);
                rg.max_angle_z = @max(rg.max_angle_z, @abs(az));
                angle_z2_sum += az * az;
                angle_z_n += 1;
                if (@abs(az) > 4.0) summary.n_angle_outliers += 1;
            }
        }

        try list.append(allocator, rg);
    }

    if (bond_z_n > 0) summary.rmsz_bonds = @sqrt(bond_z2_sum / @as(f64, @floatFromInt(bond_z_n)));
    if (angle_z_n > 0) summary.rmsz_angles = @sqrt(angle_z2_sum / @as(f64, @floatFromInt(angle_z_n)));

    return .{
        .allocator = allocator,
        .residues = try list.toOwnedSlice(allocator),
        .summary = summary,
    };
}

test "dihedralDeg matches IUPAC sign convention and Ramachandran regions" {
    const d = dihedralDeg(.{ 0, 1, 0 }, .{ 0, 0, 0 }, .{ 1, 0, 0 }, .{ 1, 0, 1 }).?;
    try std.testing.expectApproxEqAbs(@as(f64, 90.0), d, 1e-10);
    try std.testing.expectEqual(RamaRegion.favored, classifyRamachandran(-63.0, -43.0, .general));
    try std.testing.expectEqual(RamaRegion.favored, classifyRamachandran(-120.0, 130.0, .general));
    try std.testing.expectEqual(RamaRegion.outlier, classifyRamachandran(150.0, -30.0, .general));
    try std.testing.expectEqual(RamaRegion.favored, classifyRamachandran(90.0, 10.0, .gly));
    try std.testing.expectEqual(RamaRegion.favored, classifyRamachandran(-65.0, 145.0, .pro));
}
