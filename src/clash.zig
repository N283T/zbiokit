//! MolProbity-style all-atom steric clashscore (`overlap >= 0.4 Å`).
//!
//! Uses `zbiokit_commons.spatial.Grid` for O(N) neighbor search, constructs a
//! covalent bond graph to exclude bonded 1-2, 1-3, and 1-4 atom pairs, applies
//! the Word et al. (1999) / Chen et al. (2010) `-0.40 Å` H-bond overlap allowance
//! for valid donor–acceptor geometry, and supports optional in-memory explicit
//! hydrogen placement via `zhyd` (`--with-h`).
//!
//! Reference (clean-room MIT implementation, zero code copied):
//! - Word JM et al., *J Mol Biol* 285(4):1711–1733 (1999).
//! - Chen VB et al., *Acta Crystallogr D* 66(1):12–21 (2010).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const structure_mod = @import("structure.zig");
const contact = @import("contact.zig");
const Structure = structure_mod.Structure;
const Vec3 = structure_mod.Vec3;

pub const ClashOptions = struct {
    /// Minimum van der Waals overlap (r_i + r_j - d) to report as a clash (Å).
    overlap_cutoff: f64 = 0.4,
    /// Protonate structure in memory with `zhyd` before evaluating clashes.
    with_h: bool = false,
    /// Optional target pH for `zhyd` protonation.
    ph: ?f32 = null,
    /// Optimize rotatable hydrogens/flips during `zhyd` protonation.
    optimize_h: bool = true,
    /// H-bond overlap allowance (Å) subtracted for favorable D-H...A / polar D...A pairs.
    hbond_allowance: f64 = 0.40,
    /// Minimum D-H...A angle (deg) to qualify for H-bond overlap allowance.
    min_hbond_angle_deg: f64 = 100.0,
    /// Maximum D...A distance (Å) to qualify for H-bond overlap allowance.
    max_hbond_da_dist: f64 = 3.5,
    /// Maximum H...A distance (Å) to qualify for explicit-H H-bond allowance.
    max_hbond_ha_dist: f64 = 2.7,
    /// Exclude metal coordination contacts up to this distance (Å).
    metal_coord_cutoff: f64 = 2.9,
};

pub const ClashDetail = struct {
    atom_a: u32,
    atom_b: u32,
    res_a: u32,
    res_b: u32,
    distance: f64,
    vdw_sum: f64,
    overlap: f64,
};

pub const ClashReport = struct {
    allocator: Allocator,
    clashes: []ClashDetail,
    n_atoms_eval: usize,
    n_heavy_atoms: usize,
    n_h_atoms: usize,
    n_excluded_bonded: usize,
    n_hbond_exempt: usize,
    worst_overlap: f64,
    /// MolProbity-style clashscore: `1000.0 * clashes.len / n_atoms_eval`.
    clashscore: f64,
    overlap_cutoff: f64,
    with_h: bool,

    pub fn deinit(self: *ClashReport) void {
        self.allocator.free(self.clashes);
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

inline fn norm(a: Vec3) f64 {
    return @sqrt(dot(a, a));
}

inline fn angleDeg(a: Vec3, b: Vec3, c: Vec3) f64 {
    const v1 = sub(a, b);
    const v2 = sub(c, b);
    const denom = norm(v1) * norm(v2);
    if (denom <= 1e-12) return 0.0;
    return std.math.acos(std.math.clamp(dot(v1, v2) / denom, -1.0, 1.0)) * (180.0 / std.math.pi);
}

fn isPolarElem(elem: []const u8) bool {
    if (elem.len != 1) return false;
    return switch (std.ascii.toUpper(elem[0])) {
        'N', 'O', 'F', 'S' => true,
        else => false,
    };
}

fn isHBondPolar(elem: []const u8) bool {
    if (elem.len != 1) return false;
    return switch (std.ascii.toUpper(elem[0])) {
        'N', 'O', 'F' => true,
        else => false,
    };
}

/// Approximate covalent single-bond radius (Cordero et al. 2008 / standard defaults, Å).
pub fn covalentRadius(elem: []const u8) f64 {
    if (elem.len == 0) return 0.76;
    const c0 = std.ascii.toUpper(elem[0]);
    if (elem.len == 1) {
        return switch (c0) {
            'H', 'D' => 0.31,
            'C' => 0.76,
            'N' => 0.71,
            'O' => 0.66,
            'F' => 0.57,
            'P' => 1.07,
            'S' => 1.05,
            'I' => 1.39,
            'K' => 2.03,
            else => 0.76,
        };
    }
    const c1 = std.ascii.toUpper(elem[1]);
    if (c0 == 'C' and c1 == 'L') return 1.02;
    if (c0 == 'B' and c1 == 'R') return 1.20;
    if (c0 == 'S' and c1 == 'E') return 1.20;
    if (c0 == 'M' and c1 == 'G') return 1.41;
    if (c0 == 'Z' and c1 == 'N') return 1.22;
    if (c0 == 'F' and c1 == 'E') return 1.32;
    if (c0 == 'C' and c1 == 'A') return 1.76;
    if (c0 == 'M' and c1 == 'N') return 1.39;
    if (c0 == 'C' and c1 == 'U') return 1.32;
    if (c0 == 'N' and c1 == 'A') return 1.66;
    return 0.76;
}

const BondGraph = struct {
    allocator: Allocator,
    /// Per-atom adjacency list stored flat via CSR offsets.
    offsets: []u32,
    adj: []u32,
    /// Parent heavy atom for hydrogen atoms (null for heavy atoms).
    parent_heavy: []?u32,
    /// Whether atom is a polar hydrogen bonded to N/O/F/S.
    is_polar_h: []bool,

    fn deinit(self: *BondGraph) void {
        self.allocator.free(self.offsets);
        self.allocator.free(self.adj);
        self.allocator.free(self.parent_heavy);
        self.allocator.free(self.is_polar_h);
        self.* = undefined;
    }

    inline fn neighbors(self: *const BondGraph, i: usize) []const u32 {
        return self.adj[self.offsets[i]..self.offsets[i + 1]];
    }
};

fn buildBondGraph(allocator: Allocator, s: *const Structure, coords: []const Vec3) !BondGraph {
    const n = s.atomCount();
    const is_h = try allocator.alloc(bool, n);
    defer allocator.free(is_h);
    const cov_r = try allocator.alloc(f64, n);
    defer allocator.free(cov_r);
    const parent_heavy = try allocator.alloc(?u32, n);
    errdefer allocator.free(parent_heavy);
    const is_polar_h = try allocator.alloc(bool, n);
    errdefer allocator.free(is_polar_h);

    for (0..n) |i| {
        const el = s.atomElement(i);
        is_h[i] = structure_mod.isHydrogenElement(el);
        cov_r[i] = covalentRadius(el);
        parent_heavy[i] = null;
        is_polar_h[i] = false;
    }

    // Collect undirected bond pairs (u, v).
    var edges: std.ArrayList([2]u32) = .empty;
    defer edges.deinit(allocator);

    // 1. Intra-residue bonds (heavy-heavy and H-to-nearest-heavy).
    for (0..s.residueCount()) |r| {
        const start = s.res_atom_start[r];
        const end = s.res_atom_end[r];
        var i: usize = start;
        while (i < end) : (i += 1) {
            if (is_h[i]) {
                // Attach H to its single closest same-residue heavy atom within 1.35 Å.
                var best_d2: f64 = 1.35 * 1.35;
                var best_j: ?u32 = null;
                var j: usize = start;
                while (j < end) : (j += 1) {
                    if (is_h[j] or j == i) continue;
                    const d2 = distSq(coords[i], coords[j]);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_j = @intCast(j);
                    }
                }
                if (best_j) |bj| {
                    parent_heavy[i] = bj;
                    is_polar_h[i] = isPolarElem(s.atomElement(bj));
                    try edges.append(allocator, .{ @intCast(i), bj });
                }
                continue;
            }
            var j: usize = i + 1;
            while (j < end) : (j += 1) {
                if (is_h[j]) continue;
                const el_i = s.atomElement(i);
                const el_j = s.atomElement(j);
                const is_s_s = std.ascii.eqlIgnoreCase(el_i, "S") and std.ascii.eqlIgnoreCase(el_j, "S");
                const tol: f64 = if (is_s_s) 0.35 else 0.45;
                const max_d = @min(if (is_s_s) @as(f64, 2.35) else @as(f64, 2.15), cov_r[i] + cov_r[j] + tol);
                if (distSq(coords[i], coords[j]) <= max_d * max_d) {
                    try edges.append(allocator, .{ @intCast(i), @intCast(j) });
                }
            }
        }
    }

    // 2. Inter-residue polymeric links: peptide C(i)-N(i+1) and nucleic O3'(i)-P(i+1).
    for (1..s.residueCount()) |r| {
        const pr = r - 1;
        if (s.res_chain[pr] != s.res_chain[r]) continue;
        if (s.res_c[pr] != Structure.null_atom and s.res_n[r] != Structure.null_atom) {
            const ci = s.res_c[pr];
            const ni = s.res_n[r];
            if (distSq(coords[ci], coords[ni]) <= 1.85 * 1.85) {
                try edges.append(allocator, .{ ci, ni });
            }
        }
        if (s.findAtom(pr, "O3'")) |o3| {
            if (s.findAtom(r, "P")) |pa| {
                if (distSq(coords[o3], coords[pa]) <= 2.05 * 2.05) {
                    try edges.append(allocator, .{ o3, pa });
                }
            }
        }
    }

    // 3. Disulfide SG-SG covalent bridges (using spatial search over SG atoms).
    var sg_atoms: std.ArrayList(u32) = .empty;
    defer sg_atoms.deinit(allocator);
    for (0..n) |i| {
        if (!is_h[i] and std.mem.eql(u8, s.atomName(i), "SG")) {
            try sg_atoms.append(allocator, @intCast(i));
        }
    }
    for (sg_atoms.items, 0..) |ai, idx| {
        for (sg_atoms.items[idx + 1 ..]) |aj| {
            if (s.atom_res[ai] == s.atom_res[aj]) continue;
            if (distSq(coords[ai], coords[aj]) <= 2.35 * 2.35) {
                try edges.append(allocator, .{ ai, aj });
            }
        }
    }

    // Build CSR adjacency list.
    const deg = try allocator.alloc(u32, n);
    defer allocator.free(deg);
    @memset(deg, 0);
    for (edges.items) |e| {
        deg[e[0]] += 1;
        deg[e[1]] += 1;
    }

    const offsets = try allocator.alloc(u32, n + 1);
    errdefer allocator.free(offsets);
    offsets[0] = 0;
    for (0..n) |i| {
        offsets[i + 1] = offsets[i] + deg[i];
    }
    const adj = try allocator.alloc(u32, offsets[n]);
    errdefer allocator.free(adj);

    const cursor = try allocator.alloc(u32, n);
    defer allocator.free(cursor);
    @memcpy(cursor, offsets[0..n]);
    for (edges.items) |e| {
        adj[cursor[e[0]]] = e[1];
        cursor[e[0]] += 1;
        adj[cursor[e[1]]] = e[0];
        cursor[e[1]] += 1;
    }

    return .{
        .allocator = allocator,
        .offsets = offsets,
        .adj = adj,
        .parent_heavy = parent_heavy,
        .is_polar_h = is_polar_h,
    };
}

/// Mark all atoms within graph distance <= 3 (1-2, 1-3, 1-4 pairs) of `src` using `stamp`.
fn markBondedWithin3(
    graph: *const BondGraph,
    src: u32,
    tags: []u32,
    stamp: u32,
    queue: *[64]u32,
    depths: *[64]u8,
) void {
    var head: usize = 0;
    var tail: usize = 0;
    tags[src] = stamp;
    queue[tail] = src;
    depths[tail] = 0;
    tail += 1;

    while (head < tail) {
        const u = queue[head];
        const du = depths[head];
        head += 1;
        if (du >= 3) continue;
        for (graph.neighbors(u)) |v| {
            if (tags[v] == stamp) continue;
            tags[v] = stamp;
            if (tail < queue.len) {
                queue[tail] = v;
                depths[tail] = du + 1;
                tail += 1;
            }
        }
    }
}

fn hasPolarHBondPartner(
    graph: *const BondGraph,
    coords: []const Vec3,
    donor: usize,
    acceptor: usize,
    opts: ClashOptions,
) bool {
    const ap = coords[acceptor];
    const dp = coords[donor];
    if (distSq(dp, ap) > opts.max_hbond_da_dist * opts.max_hbond_da_dist) return false;
    for (graph.neighbors(donor)) |nb| {
        if (!graph.is_polar_h[nb]) continue;
        const hp = coords[nb];
        if (distSq(hp, ap) <= opts.max_hbond_ha_dist * opts.max_hbond_ha_dist) {
            if (angleDeg(dp, hp, ap) >= opts.min_hbond_angle_deg) return true;
        }
    }
    return false;
}

/// Evaluate clashes directly on an already-loaded `Structure` (no implicit protonation).
/// Uses explicit-H radii & D-H...A allowance automatically when hydrogen atoms are present.
pub fn evaluate(allocator: Allocator, s: *const Structure, opts: ClashOptions, has_h: bool) !ClashReport {
    const n = s.atomCount();
    const coords = try s.atomCoords(allocator);
    defer allocator.free(coords);

    var graph = try buildBondGraph(allocator, s, coords);
    defer graph.deinit();

    const radii = try allocator.alloc(f64, n);
    defer allocator.free(radii);
    const elem_metal = try allocator.alloc(bool, n);
    defer allocator.free(elem_metal);
    const elem_h = try allocator.alloc(bool, n);
    defer allocator.free(elem_h);
    const elem_hbond_polar = try allocator.alloc(bool, n);
    defer allocator.free(elem_hbond_polar);

    var n_heavy: usize = 0;
    var n_h: usize = 0;
    var max_r: f64 = 0.0;
    for (0..n) |i| {
        const el = s.atomElement(i);
        const h_flag = structure_mod.isHydrogenElement(el);
        elem_h[i] = h_flag;
        elem_metal[i] = contact.isMetal(el);
        elem_hbond_polar[i] = isHBondPolar(el);
        if (h_flag) {
            n_h += 1;
            radii[i] = if (graph.is_polar_h[i]) 1.00 else 1.17;
        } else {
            n_heavy += 1;
            radii[i] = contact.vdwRadius(el);
        }
        if (radii[i] > max_r) max_r = radii[i];
    }

    const search_radius = @max(1.0, 2.0 * max_r - opts.overlap_cutoff);
    var grid_opt = try commons.spatial.Grid.init(allocator, coords, search_radius);
    defer if (grid_opt) |*g| g.deinit(allocator);

    const tags = try allocator.alloc(u32, n);
    defer allocator.free(tags);
    @memset(tags, 0);
    var bfs_q: [64]u32 = undefined;
    var bfs_d: [64]u8 = undefined;

    var clashes: std.ArrayList(ClashDetail) = .empty;
    errdefer clashes.deinit(allocator);
    var n_excluded_bonded: usize = 0;
    var n_hbond_exempt: usize = 0;
    var worst_overlap: f64 = 0.0;

    const handlePair = struct {
        fn check(
            alloc: Allocator,
            st: *const Structure,
            gr: *const BondGraph,
            pos: []const Vec3,
            rads: []const f64,
            metals: []const bool,
            hb_polar: []const bool,
            tgs: []const u32,
            stamp: u32,
            i: usize,
            j: usize,
            o: ClashOptions,
            use_h: bool,
            out_list: *std.ArrayList(ClashDetail),
            excl_bonded: *usize,
            hb_exempt: *usize,
            worst: *f64,
        ) !void {
            const vdw_sum = rads[i] + rads[j];
            const raw_cut = vdw_sum - o.overlap_cutoff;
            if (raw_cut <= 0.0) return;
            const d2 = distSq(pos[i], pos[j]);
            if (d2 > raw_cut * raw_cut) return;

            // Exclude bonded 1-2, 1-3, 1-4 pairs.
            if (tgs[j] == stamp) {
                excl_bonded.* += 1;
                return;
            }

            const d = @sqrt(d2);
            // Exclude metal coordination contacts.
            if ((metals[i] or metals[j]) and d <= o.metal_coord_cutoff) return;

            var ov = vdw_sum - d;
            if (ov < o.overlap_cutoff) return;

            // Apply MolProbity H-bond overlap allowance for valid donor-acceptor pairs.
            var allowance_applied = false;
            if (use_h) {
                if (gr.is_polar_h[i] and hb_polar[j]) {
                    if (gr.parent_heavy[i]) |di| {
                        if (d <= o.max_hbond_ha_dist and
                            distSq(pos[di], pos[j]) <= o.max_hbond_da_dist * o.max_hbond_da_dist and
                            angleDeg(pos[di], pos[i], pos[j]) >= o.min_hbond_angle_deg)
                        {
                            allowance_applied = true;
                        }
                    }
                } else if (gr.is_polar_h[j] and hb_polar[i]) {
                    if (gr.parent_heavy[j]) |dj| {
                        if (d <= o.max_hbond_ha_dist and
                            distSq(pos[dj], pos[i]) <= o.max_hbond_da_dist * o.max_hbond_da_dist and
                            angleDeg(pos[dj], pos[j], pos[i]) >= o.min_hbond_angle_deg)
                        {
                            allowance_applied = true;
                        }
                    }
                } else if (hb_polar[i] and hb_polar[j]) {
                    if (hasPolarHBondPartner(gr, pos, i, j, o) or hasPolarHBondPartner(gr, pos, j, i, o)) {
                        allowance_applied = true;
                    }
                }
            } else if (hb_polar[i] and hb_polar[j] and d >= 2.3 and d <= o.max_hbond_da_dist) {
                allowance_applied = true;
            }

            if (allowance_applied) {
                ov -= o.hbond_allowance;
                if (ov < o.overlap_cutoff) {
                    hb_exempt.* += 1;
                    return;
                }
            }

            if (ov > worst.*) worst.* = ov;
            try out_list.append(alloc, .{
                .atom_a = @intCast(i),
                .atom_b = @intCast(j),
                .res_a = st.atom_res[i],
                .res_b = st.atom_res[j],
                .distance = d,
                .vdw_sum = vdw_sum,
                .overlap = ov,
            });
        }
    };

    for (0..n) |i| {
        const stamp: u32 = @intCast(i + 1);
        markBondedWithin3(&graph, @intCast(i), tags, stamp, &bfs_q, &bfs_d);

        if (grid_opt) |*g| {
            if (g.neighbors(coords[i])) |it_val| {
                var it = it_val;
                while (it.next()) |j_u32| {
                    const j: usize = j_u32;
                    if (j <= i) continue;
                    try handlePair.check(
                        allocator,
                        s,
                        &graph,
                        coords,
                        radii,
                        elem_metal,
                        elem_hbond_polar,
                        tags,
                        stamp,
                        i,
                        j,
                        opts,
                        has_h,
                        &clashes,
                        &n_excluded_bonded,
                        &n_hbond_exempt,
                        &worst_overlap,
                    );
                }
                continue;
            }
        }
        for (i + 1..n) |j| {
            try handlePair.check(
                allocator,
                s,
                &graph,
                coords,
                radii,
                elem_metal,
                elem_hbond_polar,
                tags,
                stamp,
                i,
                j,
                opts,
                has_h,
                &clashes,
                &n_excluded_bonded,
                &n_hbond_exempt,
                &worst_overlap,
            );
        }
    }

    // Sort worst clashes first (deterministic tie-break on atom indices).
    std.mem.sort(ClashDetail, clashes.items, {}, struct {
        fn lt(_: void, a: ClashDetail, b: ClashDetail) bool {
            if (a.overlap != b.overlap) return a.overlap > b.overlap;
            if (a.atom_a != b.atom_a) return a.atom_a < b.atom_a;
            return a.atom_b < b.atom_b;
        }
    }.lt);

    const score = if (n > 0) 1000.0 * @as(f64, @floatFromInt(clashes.items.len)) / @as(f64, @floatFromInt(n)) else 0.0;
    return .{
        .allocator = allocator,
        .clashes = try clashes.toOwnedSlice(allocator),
        .n_atoms_eval = n,
        .n_heavy_atoms = n_heavy,
        .n_h_atoms = n_h,
        .n_excluded_bonded = n_excluded_bonded,
        .n_hbond_exempt = n_hbond_exempt,
        .worst_overlap = worst_overlap,
        .clashscore = score,
        .overlap_cutoff = opts.overlap_cutoff,
        .with_h = has_h,
    };
}

/// High-level entry point supporting optional in-memory `zhyd` protonation.
pub fn compute(allocator: Allocator, s: *const Structure, opts: ClashOptions) !ClashReport {
    if (opts.with_h) {
        var hs = try contact.protonateInMemory(allocator, s, opts.ph, opts.optimize_h);
        defer hs.deinit();
        return try evaluate(allocator, &hs, opts, true);
    }
    var has_h = false;
    for (0..s.atomCount()) |i| {
        if (structure_mod.isHydrogenElement(s.atomElement(i))) {
            has_h = true;
            break;
        }
    }
    return try evaluate(allocator, s, opts, has_h);
}

test "clash excludes 1-2/1-3/1-4 bonded pairs and valid H-bond pairs, detects real clashes" {
    const pdb =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 20.00           C
        \\ATOM      3  C   ALA A   1       2.000   1.420   0.000  1.00 20.00           C
        \\ATOM      4  O   ALA A   1       1.250   2.400   0.000  1.00 20.00           O
        \\ATOM      5  CB  ALA A   1       1.950  -0.750   1.250  1.00 20.00           C
        \\ATOM      6  N   ALA A   5       1.250   5.100   0.000  1.00 20.00           N
        \\ATOM      7  CA  ALA A   5       5.000   0.000   0.000  1.00 20.00           C
        \\ATOM      8  C   ALA A  10      10.000   0.000   0.000  1.00 20.00           C
        \\ATOM      9  C   ALA A  15      12.400   0.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    // O(1) to N(5) is 2.70 A (valid H-bond, overlap 1.52+1.55-2.70=0.37 < 0.4 or saved by allowance).
    // C(10) to C(15) is 2.40 A (non-bonded overlap 1.70+1.70-2.40 = 1.00 A).
    var s = try structure_mod.parseBytes(std.testing.allocator, "clash.pdb", pdb, .{});
    defer s.deinit();
    var r = try compute(std.testing.allocator, &s, .{});
    defer r.deinit();
    try std.testing.expectEqual(@as(usize, 1), r.clashes.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.00), r.worst_overlap, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1000.0 / 9.0), r.clashscore, 1e-9);
    try std.testing.expect(r.n_excluded_bonded > 0);
}

test "clash applies explicit-H H-bond allowance while catching bad polar overlap" {
    const pdb =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 20.00           N
        \\ATOM      2  H   ALA A   1       1.000   0.000   0.000  1.00 20.00           H
        \\ATOM      3  O   ALA A   5       2.850   0.000   0.000  1.00 20.00           O
        \\ATOM      4  C   ALA A  10      10.000   0.000   0.000  1.00 20.00           C
        \\ATOM      5  H1  ALA A  10      11.090   0.000   0.000  1.00 20.00           H
        \\ATOM      6  C   ALA A  15      13.200   0.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    // Polar H(1)-O(5) distance = 1.85 A, vdw_sum=2.52, raw_ov=0.67, angle=180 deg -> allowance -0.40 -> 0.27 < 0.40 (OK).
    // C(10)-C(15) distance = 3.20 A, vdw_sum=3.40, ov=0.20 < 0.40 (OK).
    // Nonpolar H1(10)-C(15) distance = 2.11 A, vdw_sum=2.87, ov=0.76 >= 0.40 (CLASH).
    var s = try structure_mod.parseBytes(std.testing.allocator, "clash_h.pdb", pdb, .{});
    defer s.deinit();
    var r = try compute(std.testing.allocator, &s, .{});
    defer r.deinit();
    try std.testing.expect(r.with_h);
    try std.testing.expectEqual(@as(usize, 1), r.clashes.len);
    try std.testing.expect(r.n_hbond_exempt >= 1);
    try std.testing.expectApproxEqAbs(@as(f64, 0.76), r.worst_overlap, 1e-12);
}
