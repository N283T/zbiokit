//! Spatial-grid atom/residue contact detection, non-covalent interaction typing,
//! and MolProbity-style steric clashscore (`overlap >= 0.4 Å`).
//!
//! Uses `zbiokit_commons.spatial.Grid` (Lean 4 proven cell rule) for O(N + k) neighbor search.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const zhyd = @import("zhyd");
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;
const Vec3 = structure_mod.Vec3;

pub const Scope = enum { inter_residue, inter_chain, all };

pub const AtomContact = struct {
    a: u32,
    b: u32,
    distance: f64,
};

pub const ResidueContact = struct {
    atom_a: u32,
    atom_b: u32,
    res_a: u32,
    res_b: u32,
    distance: f64,
};

pub const InteractionKind = enum {
    hbond,
    salt_bridge,
    pi_stacking,
    hydrophobic,
    metal_coord,
};

pub const Interaction = struct {
    kind: InteractionKind,
    atom_a: u32,
    atom_b: u32,
    res_a: u32,
    res_b: u32,
    distance: f64,
    angle_deg: ?f64 = null,
};

pub const Clash = struct {
    atom_a: u32,
    atom_b: u32,
    res_a: u32,
    res_b: u32,
    distance: f64,
    overlap: f64,
};

pub const ClashResult = struct {
    allocator: Allocator,
    clashes: []Clash,
    /// Number of heavy atoms (or all atoms evaluated) used for per-1000-atom clashscore normalization.
    n_atoms_eval: usize,
    /// MolProbity-style clashscore: `1000 * n_clashes / n_atoms_eval`.
    clashscore: f64,

    pub fn deinit(self: *ClashResult) void {
        self.allocator.free(self.clashes);
        self.* = undefined;
    }
};

pub const InteractionCounts = struct {
    hbonds: usize = 0,
    salt_bridges: usize = 0,
    pi_stacking: usize = 0,
    hydrophobic: usize = 0,
    metal_coord: usize = 0,
};

pub const InteractionResult = struct {
    allocator: Allocator,
    interactions: []Interaction,
    counts: InteractionCounts,

    pub fn deinit(self: *InteractionResult) void {
        self.allocator.free(self.interactions);
        self.* = undefined;
    }
};

inline fn distSq(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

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

/// Standard van der Waals radii (Bondi / MolProbity defaults, Å).
pub fn vdwRadius(elem: []const u8) f64 {
    if (elem.len == 0) return 1.70;
    const c0 = std.ascii.toUpper(elem[0]);
    if (elem.len == 1) {
        return switch (c0) {
            'H', 'D' => 1.17,
            'C' => 1.70,
            'N' => 1.55,
            'O' => 1.52,
            'F' => 1.47,
            'P' => 1.80,
            'S' => 1.80,
            'K' => 2.75,
            'I' => 1.98,
            else => 1.70,
        };
    }
    const c1 = std.ascii.toUpper(elem[1]);
    if (c0 == 'C' and c1 == 'L') return 1.75;
    if (c0 == 'B' and c1 == 'R') return 1.85;
    if (c0 == 'S' and c1 == 'E') return 1.90;
    if (c0 == 'M' and c1 == 'G') return 1.73;
    if (c0 == 'Z' and c1 == 'N') return 1.39;
    if (c0 == 'F' and c1 == 'E') return 2.00;
    if (c0 == 'C' and c1 == 'A') return 2.31;
    if (c0 == 'M' and c1 == 'N') return 2.00;
    if (c0 == 'C' and c1 == 'U') return 1.40;
    if (c0 == 'N' and c1 == 'A') return 2.27;
    return 1.70;
}

pub fn isMetal(elem: []const u8) bool {
    const metals = [_][]const u8{ "ZN", "MG", "CA", "FE", "MN", "CU", "CO", "NI", "MO", "CD", "HG", "NA", "K" };
    for (metals) |m| {
        if (std.ascii.eqlIgnoreCase(elem, m)) return true;
    }
    return false;
}

fn isPolarElem(elem: []const u8) bool {
    return elem.len == 1 and (elem[0] == 'N' or elem[0] == 'O' or elem[0] == 'n' or elem[0] == 'o');
}

fn isCarbonElem(elem: []const u8) bool {
    return elem.len == 1 and (elem[0] == 'C' or elem[0] == 'c');
}

fn isPositiveAtom(s: *const Structure, ai: usize) bool {
    const r = s.atom_res[ai];
    const comp = s.resCompId(r);
    const nm = s.atomName(ai);
    if (std.ascii.eqlIgnoreCase(comp, "LYS") and std.mem.eql(u8, nm, "NZ")) return true;
    if (std.ascii.eqlIgnoreCase(comp, "ARG") and (std.mem.eql(u8, nm, "NH1") or std.mem.eql(u8, nm, "NH2") or std.mem.eql(u8, nm, "NE"))) return true;
    if ((std.ascii.eqlIgnoreCase(comp, "HIS") or std.ascii.eqlIgnoreCase(comp, "HIP") or std.ascii.eqlIgnoreCase(comp, "HSP")) and (std.mem.eql(u8, nm, "ND1") or std.mem.eql(u8, nm, "NE2"))) return true;
    return false;
}

fn isNegativeAtom(s: *const Structure, ai: usize) bool {
    const r = s.atom_res[ai];
    const comp = s.resCompId(r);
    const nm = s.atomName(ai);
    if (std.ascii.eqlIgnoreCase(comp, "ASP") and (std.mem.eql(u8, nm, "OD1") or std.mem.eql(u8, nm, "OD2"))) return true;
    if (std.ascii.eqlIgnoreCase(comp, "GLU") and (std.mem.eql(u8, nm, "OE1") or std.mem.eql(u8, nm, "OE2"))) return true;
    if (std.mem.eql(u8, nm, "OXT")) return true;
    return false;
}

/// Compute exact atom-level contacts within `cutoff` Å using `zbiokit_commons.spatial.Grid`.
/// Returns sorted list `(a < b)` matching `zcontact` exact semantics (`d <= cutoff`).
pub fn atomContacts(
    allocator: Allocator,
    s: *const Structure,
    cutoff: f64,
    scope: Scope,
    heavy_only: bool,
) ![]AtomContact {
    const n = s.atomCount();
    if (n < 2) return allocator.alloc(AtomContact, 0);

    const coords = try s.atomCoords(allocator);
    defer allocator.free(coords);

    var out: std.ArrayList(AtomContact) = .empty;
    errdefer out.deinit(allocator);
    const cut2 = cutoff * cutoff;

    var grid_opt = try commons.spatial.Grid.init(allocator, coords, cutoff);
    defer if (grid_opt) |*g| g.deinit(allocator);

    for (0..n) |i| {
        if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(i))) continue;
        const ri = s.atom_res[i];
        const ci = s.res_chain[ri];
        if (grid_opt) |*g| {
            if (g.neighbors(coords[i])) |it_val| {
                var it = it_val;
                while (it.next()) |j_u32| {
                    const j: usize = j_u32;
                    if (j <= i) continue;
                    if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(j))) continue;
                    const rj = s.atom_res[j];
                    if (scope == .inter_residue and ri == rj) continue;
                    if (scope == .inter_chain and std.mem.eql(u8, s.chainName(ci), s.chainName(s.res_chain[rj]))) continue;
                    const d2 = distSq(coords[i], coords[j]);
                    if (d2 <= cut2) {
                        try out.append(allocator, .{ .a = @intCast(i), .b = @intCast(j), .distance = @sqrt(d2) });
                    }
                }
                continue;
            }
        }
        for (i + 1..n) |j| {
            if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(j))) continue;
            const rj = s.atom_res[j];
            if (scope == .inter_residue and ri == rj) continue;
            if (scope == .inter_chain and std.mem.eql(u8, s.chainName(ci), s.chainName(s.res_chain[rj]))) continue;
            const d2 = distSq(coords[i], coords[j]);
            if (d2 <= cut2) {
                try out.append(allocator, .{ .a = @intCast(i), .b = @intCast(j), .distance = @sqrt(d2) });
            }
        }
    }

    std.mem.sort(AtomContact, out.items, {}, struct {
        fn lt(_: void, a: AtomContact, b: AtomContact) bool {
            return a.a < b.a or (a.a == b.a and a.b < b.b);
        }
    }.lt);
    return out.toOwnedSlice(allocator);
}

/// Compute minimum-distance residue-pair contacts within `cutoff` Å.
pub fn residueContacts(
    allocator: Allocator,
    s: *const Structure,
    cutoff: f64,
    scope: Scope,
    heavy_only: bool,
) ![]ResidueContact {
    const acontacts = try atomContacts(allocator, s, cutoff, scope, heavy_only);
    defer allocator.free(acontacts);

    const RKey = struct { a: u32, b: u32 };
    var idx_map: std.AutoHashMapUnmanaged(RKey, usize) = .empty;
    defer idx_map.deinit(allocator);
    var out: std.ArrayList(ResidueContact) = .empty;
    errdefer out.deinit(allocator);

    for (acontacts) |c| {
        const ra = s.atom_res[c.a];
        const rb = s.atom_res[c.b];
        const key = RKey{ .a = @min(ra, rb), .b = @max(ra, rb) };
        if (idx_map.get(key)) |idx| {
            if (c.distance < out.items[idx].distance) {
                out.items[idx] = .{ .atom_a = c.a, .atom_b = c.b, .res_a = key.a, .res_b = key.b, .distance = c.distance };
            }
        } else {
            try idx_map.put(allocator, key, out.items.len);
            try out.append(allocator, .{ .atom_a = c.a, .atom_b = c.b, .res_a = key.a, .res_b = key.b, .distance = c.distance });
        }
    }

    std.mem.sort(ResidueContact, out.items, {}, struct {
        fn lt(_: void, a: ResidueContact, b: ResidueContact) bool {
            return a.res_a < b.res_a or (a.res_a == b.res_a and a.res_b < b.res_b);
        }
    }.lt);
    return out.toOwnedSlice(allocator);
}

const AromaticRing = struct {
    res_idx: u32,
    chain_idx: u32,
    centroid: Vec3,
    normal: Vec3,
    rep_atom: u32,
};

fn extractAromaticRings(allocator: Allocator, s: *const Structure) ![]AromaticRing {
    var rings: std.ArrayList(AromaticRing) = .empty;
    errdefer rings.deinit(allocator);

    for (0..s.residueCount()) |r| {
        const comp = s.resCompId(r);
        const names: []const []const u8 = if (std.ascii.eqlIgnoreCase(comp, "PHE") or std.ascii.eqlIgnoreCase(comp, "TYR"))
            &.{ "CG", "CD1", "CD2", "CE1", "CE2", "CZ" }
        else if (std.ascii.eqlIgnoreCase(comp, "TRP"))
            &.{ "CD2", "CE2", "CE3", "CZ2", "CZ3", "CH2" }
        else if (std.ascii.eqlIgnoreCase(comp, "HIS") or std.ascii.eqlIgnoreCase(comp, "HID") or std.ascii.eqlIgnoreCase(comp, "HIE") or std.ascii.eqlIgnoreCase(comp, "HIP"))
            &.{ "CG", "ND1", "CD2", "CE1", "NE2" }
        else
            continue;

        var pts: [6]Vec3 = undefined;
        var count: usize = 0;
        var first_atom: u32 = 0;
        for (names) |nm| {
            const ai = s.findAtom(r, nm) orelse break;
            if (count == 0) first_atom = ai;
            pts[count] = s.atomPos(ai);
            count += 1;
        }
        if (count != names.len) continue;

        var cen: Vec3 = .{ 0, 0, 0 };
        for (pts[0..count]) |p| {
            cen[0] += p[0];
            cen[1] += p[1];
            cen[2] += p[2];
        }
        const inv = 1.0 / @as(f64, @floatFromInt(count));
        cen = .{ cen[0] * inv, cen[1] * inv, cen[2] * inv };
        const nrm = cross(sub(pts[1], pts[0]), sub(pts[2], pts[0]));
        const nlen = norm(nrm);
        if (nlen < 1e-6) continue;
        try rings.append(allocator, .{
            .res_idx = @intCast(r),
            .chain_idx = s.res_chain[r],
            .centroid = cen,
            .normal = .{ nrm[0] / nlen, nrm[1] / nlen, nrm[2] / nlen },
            .rep_atom = first_atom,
        });
    }
    return rings.toOwnedSlice(allocator);
}

/// Detect H-bonds, salt bridges, π-stacking, hydrophobic contacts, and metal coordination.
pub fn detectInteractions(allocator: Allocator, s: *const Structure, scope: Scope) !InteractionResult {
    const acontacts = try atomContacts(allocator, s, 4.5, scope, true);
    defer allocator.free(acontacts);

    var out: std.ArrayList(Interaction) = .empty;
    errdefer out.deinit(allocator);
    var counts = InteractionCounts{};

    for (acontacts) |c| {
        const ra = s.atom_res[c.a];
        const rb = s.atom_res[c.b];
        if (ra == rb) continue;
        // Skip covalently bonded adjacent backbone atoms.
        const same_chain = s.res_chain[ra] == s.res_chain[rb];
        const seq_diff = if (same_chain) @abs(@as(i64, s.res_seq_id[ra]) - @as(i64, s.res_seq_id[rb])) else 999;
        if (seq_diff == 1 and c.distance < 2.2) continue;

        const ea = s.atomElement(c.a);
        const eb = s.atomElement(c.b);

        // Metal coordination (<= 2.8 Å)
        if (c.distance <= 2.8 and ((isMetal(ea) and isPolarElem(eb)) or (isMetal(eb) and isPolarElem(ea)) or (isMetal(ea) and std.ascii.eqlIgnoreCase(eb, "S")) or (isMetal(eb) and std.ascii.eqlIgnoreCase(ea, "S")))) {
            try out.append(allocator, .{ .kind = .metal_coord, .atom_a = c.a, .atom_b = c.b, .res_a = ra, .res_b = rb, .distance = c.distance });
            counts.metal_coord += 1;
            continue;
        }

        // Salt bridge (oppositely charged heavy atoms <= 4.0 Å)
        const pos_neg = (isPositiveAtom(s, c.a) and isNegativeAtom(s, c.b)) or (isNegativeAtom(s, c.a) and isPositiveAtom(s, c.b));
        if (pos_neg and c.distance <= 4.0) {
            try out.append(allocator, .{ .kind = .salt_bridge, .atom_a = c.a, .atom_b = c.b, .res_a = ra, .res_b = rb, .distance = c.distance });
            counts.salt_bridges += 1;
            // Also count strong polar contact as H-bond if <= 3.5 Å
            if (c.distance <= 3.5) {
                try out.append(allocator, .{ .kind = .hbond, .atom_a = c.a, .atom_b = c.b, .res_a = ra, .res_b = rb, .distance = c.distance });
                counts.hbonds += 1;
            }
            continue;
        }

        // Heavy-atom polar H-bond proxy (N/O ... N/O <= 3.5 Å, skipping adjacent peptide N-C/O)
        if (c.distance <= 3.5 and isPolarElem(ea) and isPolarElem(eb)) {
            if (seq_diff == 1) {
                const na = s.atomName(c.a);
                const nb = s.atomName(c.b);
                if ((std.mem.eql(u8, na, "O") and std.mem.eql(u8, nb, "N")) or (std.mem.eql(u8, na, "N") and std.mem.eql(u8, nb, "O"))) continue;
            }
            try out.append(allocator, .{ .kind = .hbond, .atom_a = c.a, .atom_b = c.b, .res_a = ra, .res_b = rb, .distance = c.distance });
            counts.hbonds += 1;
            continue;
        }

        // Hydrophobic contact (non-adjacent C...C <= 4.0 Å)
        if (c.distance <= 4.0 and seq_diff > 1 and isCarbonElem(ea) and isCarbonElem(eb)) {
            try out.append(allocator, .{ .kind = .hydrophobic, .atom_a = c.a, .atom_b = c.b, .res_a = ra, .res_b = rb, .distance = c.distance });
            counts.hydrophobic += 1;
        }
    }

    // π-stacking (ring centroid distance <= 5.5 Å, parallel or T-shaped).
    const rings = try extractAromaticRings(allocator, s);
    defer allocator.free(rings);
    for (rings, 0..) |r1, i| {
        for (rings[i + 1 ..]) |r2| {
            if (scope == .inter_chain and std.mem.eql(u8, s.chainName(r1.chain_idx), s.chainName(r2.chain_idx))) continue;
            const d = norm(sub(r1.centroid, r2.centroid));
            if (d <= 5.5) {
                const cang = @abs(dot(r1.normal, r2.normal));
                const ang = std.math.acos(std.math.clamp(cang, 0.0, 1.0)) * (180.0 / std.math.pi);
                if (ang <= 30.0 or ang >= 60.0) {
                    try out.append(allocator, .{
                        .kind = .pi_stacking,
                        .atom_a = r1.rep_atom,
                        .atom_b = r2.rep_atom,
                        .res_a = r1.res_idx,
                        .res_b = r2.res_idx,
                        .distance = d,
                        .angle_deg = ang,
                    });
                    counts.pi_stacking += 1;
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .interactions = try out.toOwnedSlice(allocator),
        .counts = counts,
    };
}

/// MolProbity-style steric clashscore on heavy atoms (or all atoms if hydrogens present):
/// flags non-bonded pairs (separated by > 1 residue along the same chain, or different chains)
/// whose van der Waals overlap `r_i + r_j - d >= overlap_cutoff` (default `0.4 Å`).
pub fn clashscore(allocator: Allocator, s: *const Structure, overlap_cutoff: f64, heavy_only: bool) !ClashResult {
    const n = s.atomCount();
    const max_reach: f64 = 4.5; // max vdw sum - 0.4
    const coords = try s.atomCoords(allocator);
    defer allocator.free(coords);
    const radii = try allocator.alloc(f64, n);
    defer allocator.free(radii);
    var n_eval: usize = 0;
    for (0..n) |i| {
        const el = s.atomElement(i);
        radii[i] = vdwRadius(el);
        if (!heavy_only or !structure_mod.isHydrogenElement(el)) n_eval += 1;
    }

    var clashes: std.ArrayList(Clash) = .empty;
    errdefer clashes.deinit(allocator);

    var grid_opt = try commons.spatial.Grid.init(allocator, coords, max_reach);
    defer if (grid_opt) |*g| g.deinit(allocator);

    for (0..n) |i| {
        if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(i))) continue;
        const ri = s.atom_res[i];
        const ci = s.res_chain[ri];
        const seq_i = s.res_seq_id[ri];

        if (grid_opt) |*g| {
            if (g.neighbors(coords[i])) |it_val| {
                var it = it_val;
                while (it.next()) |j_u32| {
                    const j: usize = j_u32;
                    if (j <= i) continue;
                    if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(j))) continue;
                    const rj = s.atom_res[j];
                    if (ri == rj) continue;
                    // Skip covalent peptide neighbors and disulfide SG-SG.
                    if (std.mem.eql(u8, s.chainName(ci), s.chainName(s.res_chain[rj])) and @abs(@as(i64, seq_i) - @as(i64, s.res_seq_id[rj])) <= 1) continue;
                    const d = @sqrt(distSq(coords[i], coords[j]));
                    const ov = (radii[i] + radii[j]) - d;
                    if (ov >= overlap_cutoff) {
                        if (d < 2.25 and std.mem.eql(u8, s.atomName(i), "SG") and std.mem.eql(u8, s.atomName(j), "SG")) continue;
                        if (isMetal(s.atomElement(i)) or isMetal(s.atomElement(j))) continue;
                        try clashes.append(allocator, .{ .atom_a = @intCast(i), .atom_b = @intCast(j), .res_a = ri, .res_b = rj, .distance = d, .overlap = ov });
                    }
                }
                continue;
            }
        }
        for (i + 1..n) |j| {
            if (heavy_only and structure_mod.isHydrogenElement(s.atomElement(j))) continue;
            const rj = s.atom_res[j];
            if (ri == rj) continue;
            if (ci == s.res_chain[rj] and @abs(@as(i64, seq_i) - @as(i64, s.res_seq_id[rj])) <= 1) continue;
            const d = @sqrt(distSq(coords[i], coords[j]));
            const ov = (radii[i] + radii[j]) - d;
            if (ov >= overlap_cutoff) {
                if (d < 2.25 and std.mem.eql(u8, s.atomName(i), "SG") and std.mem.eql(u8, s.atomName(j), "SG")) continue;
                if (isMetal(s.atomElement(i)) or isMetal(s.atomElement(j))) continue;
                try clashes.append(allocator, .{ .atom_a = @intCast(i), .atom_b = @intCast(j), .res_a = ri, .res_b = rj, .distance = d, .overlap = ov });
            }
        }
    }

    const score = if (n_eval > 0) 1000.0 * @as(f64, @floatFromInt(clashes.items.len)) / @as(f64, @floatFromInt(n_eval)) else 0.0;
    return .{
        .allocator = allocator,
        .clashes = try clashes.toOwnedSlice(allocator),
        .n_atoms_eval = n_eval,
        .clashscore = score,
    };
}

// ============================================================================
// Optional explicit-hydrogen mode (`--with-h` / `--protonate`, powered by `zhyd` in memory)
// ============================================================================

/// Protonate `s` completely in memory using the linked `zhyd` library (zero temp files).
pub fn protonateInMemory(allocator: Allocator, s: *const Structure, ph: ?f32, optimize: bool) !Structure {
    const pdb_bytes = try s.toPdbBytes(allocator);
    defer allocator.free(pdb_bytes);

    var buf_out = try zhyd.run.processSourceToBuffer(
        allocator,
        .{
            .input_path = "zbiokit_mem.pdb",
            .format = .pdb,
            .ph = ph,
            .no_opt = !optimize,
            .quiet = true,
            .strip_h = true,
        },
        pdb_bytes,
        false,
        false,
    );
    defer buf_out.deinit(allocator);

    return try structure_mod.parseBytes(allocator, "zbiokit_mem_h.pdb", buf_out.output, .{
        .skip_water = true,
        .dedup_altloc = true,
    });
}

/// Find the covalently bonded same-residue heavy atom (`d <= 1.35 Å`) for hydrogen `hi`.
fn findBondedHeavy(s: *const Structure, hi: usize) ?u32 {
    const r = s.atom_res[hi];
    const hp = s.atomPos(hi);
    var best_d2: f64 = 1.35 * 1.35;
    var best_ai: ?u32 = null;
    var ai = s.res_atom_start[r];
    while (ai < s.res_atom_end[r]) : (ai += 1) {
        if (ai == hi) continue;
        if (structure_mod.isHydrogenElement(s.atomElement(ai))) continue;
        const d2 = distSq(hp, s.atomPos(ai));
        if (d2 < best_d2) {
            best_d2 = d2;
            best_ai = ai;
        }
    }
    return best_ai;
}

inline fn hbondAngleDeg(donor: Vec3, h: Vec3, acceptor: Vec3) f64 {
    const v1 = sub(donor, h);
    const v2 = sub(acceptor, h);
    const denom = norm(v1) * norm(v2);
    if (denom <= 1e-12) return 0.0;
    return std.math.acos(std.math.clamp(dot(v1, v2) / denom, -1.0, 1.0)) * (180.0 / std.math.pi);
}

/// Explicit-hydrogen geometric H-bond & non-covalent interaction detection.
/// Uses `D-H...A` geometry (`D...A <= 3.5 Å`, `H...A <= 2.6 Å`, `∠D-H...A >= 120°`)
/// on a structure that already contains hydrogens (e.g. from `protonateInMemory`).
pub fn detectInteractionsWithH(allocator: Allocator, s: *const Structure, scope: Scope) !InteractionResult {
    // Start from heavy-atom salt bridges, π-stacking, hydrophobic, metal coordination,
    // and replace heavy-atom H-bond proxy with explicit D-H...A H-bonds.
    var base = try detectInteractions(allocator, s, scope);
    defer base.deinit();

    var out: std.ArrayList(Interaction) = .empty;
    errdefer out.deinit(allocator);
    var counts = InteractionCounts{};

    for (base.interactions) |it| {
        if (it.kind == .hbond) continue;
        try out.append(allocator, it);
        switch (it.kind) {
            .salt_bridge => counts.salt_bridges += 1,
            .pi_stacking => counts.pi_stacking += 1,
            .hydrophobic => counts.hydrophobic += 1,
            .metal_coord => counts.metal_coord += 1,
            .hbond => unreachable,
        }
    }

    const n = s.atomCount();
    const coords = try s.atomCoords(allocator);
    defer allocator.free(coords);

    var grid_opt = try commons.spatial.Grid.init(allocator, coords, 2.65);
    defer if (grid_opt) |*g| g.deinit(allocator);

    for (0..n) |hi| {
        if (!structure_mod.isHydrogenElement(s.atomElement(hi))) continue;
        const di = findBondedHeavy(s, hi) orelse continue;
        const de = s.atomElement(di);
        if (!isPolarElem(de)) continue;
        const rh = s.atom_res[hi];
        const ch = s.res_chain[rh];
        const dp = coords[di];
        const hp = coords[hi];

        if (grid_opt) |*g| {
            if (g.neighbors(hp)) |it_val| {
                var it = it_val;
                while (it.next()) |ai_u32| {
                    const ai: usize = ai_u32;
                    if (ai == di or ai == hi) continue;
                    const ae = s.atomElement(ai);
                    if (!isPolarElem(ae)) continue;
                    const ra = s.atom_res[ai];
                    if (scope == .inter_residue and ra == rh) continue;
                    if (scope == .inter_chain and std.mem.eql(u8, s.chainName(ch), s.chainName(s.res_chain[ra]))) continue;
                    const ap = coords[ai];
                    const d_ha = @sqrt(distSq(hp, ap));
                    if (d_ha > 2.6) continue;
                    const d_da = @sqrt(distSq(dp, ap));
                    if (d_da > 3.5) continue;
                    const ang = hbondAngleDeg(dp, hp, ap);
                    if (ang >= 120.0) {
                        try out.append(allocator, .{
                            .kind = .hbond,
                            .atom_a = di,
                            .atom_b = @intCast(ai),
                            .res_a = rh,
                            .res_b = ra,
                            .distance = d_da,
                            .angle_deg = ang,
                        });
                        counts.hbonds += 1;
                    }
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .interactions = try out.toOwnedSlice(allocator),
        .counts = counts,
    };
}

/// MolProbity-style all-atom explicit-hydrogen clashscore (`overlap >= 0.4 Å`) with
/// standard polar H radius (`1.00 Å`), nonpolar H radius (`1.17 Å`), and `-0.40 Å`
/// H-bond overlap allowance for favorable `D-H...A` contacts (`∠ >= 100°`).
pub fn clashscoreWithH(allocator: Allocator, s: *const Structure, overlap_cutoff: f64) !ClashResult {
    const n = s.atomCount();
    const coords = try s.atomCoords(allocator);
    defer allocator.free(coords);
    const radii = try allocator.alloc(f64, n);
    defer allocator.free(radii);
    const parent_heavy = try allocator.alloc(?u32, n);
    defer allocator.free(parent_heavy);
    const is_polar_h = try allocator.alloc(bool, n);
    defer allocator.free(is_polar_h);

    for (0..n) |i| {
        const el = s.atomElement(i);
        if (structure_mod.isHydrogenElement(el)) {
            const p = findBondedHeavy(s, i);
            parent_heavy[i] = p;
            const pol = if (p) |pi| isPolarElem(s.atomElement(pi)) else false;
            is_polar_h[i] = pol;
            radii[i] = if (pol) 1.00 else 1.17;
        } else {
            parent_heavy[i] = null;
            is_polar_h[i] = false;
            radii[i] = vdwRadius(el);
        }
    }

    var clashes: std.ArrayList(Clash) = .empty;
    errdefer clashes.deinit(allocator);

    var grid_opt = try commons.spatial.Grid.init(allocator, coords, 4.2);
    defer if (grid_opt) |*g| g.deinit(allocator);

    for (0..n) |i| {
        const ri = s.atom_res[i];
        const ci = s.res_chain[ri];
        const seq_i = s.res_seq_id[ri];

        if (grid_opt) |*g| {
            if (g.neighbors(coords[i])) |it_val| {
                var it = it_val;
                while (it.next()) |j_u32| {
                    const j: usize = j_u32;
                    if (j <= i) continue;
                    const rj = s.atom_res[j];
                    if (ri == rj) continue;
                    if (std.mem.eql(u8, s.chainName(ci), s.chainName(s.res_chain[rj])) and @abs(@as(i64, seq_i) - @as(i64, s.res_seq_id[rj])) <= 1) continue;
                    const d = @sqrt(distSq(coords[i], coords[j]));
                    var ov = (radii[i] + radii[j]) - d;
                    if (ov < overlap_cutoff) continue;
                    if (d < 2.25 and std.mem.eql(u8, s.atomName(i), "SG") and std.mem.eql(u8, s.atomName(j), "SG")) continue;
                    if (isMetal(s.atomElement(i)) or isMetal(s.atomElement(j))) continue;
                    // Apply MolProbity H-bond overlap allowance (-0.40 Å) for polar D-H...A geometry.
                    if (is_polar_h[i] and isPolarElem(s.atomElement(j))) {
                        if (parent_heavy[i]) |di| {
                            if (hbondAngleDeg(coords[di], coords[i], coords[j]) >= 100.0) ov -= 0.40;
                        }
                    } else if (is_polar_h[j] and isPolarElem(s.atomElement(i))) {
                        if (parent_heavy[j]) |dj| {
                            if (hbondAngleDeg(coords[dj], coords[j], coords[i]) >= 100.0) ov -= 0.40;
                        }
                    }
                    if (ov >= overlap_cutoff) {
                        try clashes.append(allocator, .{ .atom_a = @intCast(i), .atom_b = @intCast(j), .res_a = ri, .res_b = rj, .distance = d, .overlap = ov });
                    }
                }
            }
        }
    }

    const score = if (n > 0) 1000.0 * @as(f64, @floatFromInt(clashes.items.len)) / @as(f64, @floatFromInt(n)) else 0.0;
    return .{
        .allocator = allocator,
        .clashes = try clashes.toOwnedSlice(allocator),
        .n_atoms_eval = n,
        .clashscore = score,
    };
}

test "atomContacts and clashscore detect close non-bonded pair" {
    const pdb =
        \\ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
        \\ATOM      2  CA  ALA A   5       2.500   0.000   0.000  1.00 20.00           C
        \\ATOM      3  CA  ALA A  10      20.000   0.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    var s = try structure_mod.parseBytes(std.testing.allocator, "c.pdb", pdb, .{});
    defer s.deinit();
    const ac = try atomContacts(std.testing.allocator, &s, 4.0, .inter_residue, true);
    defer std.testing.allocator.free(ac);
    try std.testing.expectEqual(@as(usize, 1), ac.len);
    try std.testing.expectApproxEqAbs(@as(f64, 2.5), ac[0].distance, 1e-12);

    var cr = try clashscore(std.testing.allocator, &s, 0.4, true);
    defer cr.deinit();
    try std.testing.expectEqual(@as(usize, 1), cr.clashes.len); // 1.7 + 1.7 - 2.5 = 0.9 >= 0.4
    try std.testing.expectApproxEqAbs(@as(f64, 0.9), cr.clashes[0].overlap, 1e-12);
}
