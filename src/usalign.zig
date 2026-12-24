//! Clean-room pure-Zig US-align / MM-align multi-chain & nucleic-acid structural alignment.
//!
//! References:
//! - Zhang, Shine, Pyle & Zhang (2022), *Nature Methods* 19(9):1109–1115 (US-align).
//! - Mukherjee & Zhang (2009), *Nucleic Acids Research* 37(8):e83 (MM-align).
//! - Kuhn (1955) / Munkres (1957) Hungarian optimal assignment algorithm.
//! - Horn (1987) quaternion superposition (via `align.superpose`).
//!
//! Formal properties (TM-score in `[0, 1]`, `d0(L)` monotonicity, and chain-permutation
//! invariance) are proved in pure Lean 4 in `proofs/UsAlignIpsaeBounds.lean`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const align_mod = @import("align.zig");
const Structure = structure_mod.Structure;
const Vec3 = align_mod.Vec3;
const Transform = align_mod.Transform;

/// Above this chain count, switch from exact O(n^3) Hungarian assignment to greedy fallback.
pub const default_max_hungarian_chains: usize = 64;

pub const PolymerKind = enum {
    protein,
    rna,
    dna,

    pub fn isNucleic(self: PolymerKind) bool {
        return self == .rna or self == .dna;
    }

    pub fn label(self: PolymerKind) []const u8 {
        return switch (self) {
            .protein => "protein",
            .rna => "rna",
            .dna => "dna",
        };
    }
};

pub const Mode = enum {
    auto,
    protein,
    rna,
    dna,
    multichain,
};

pub const AssignMethod = enum {
    hungarian,
    greedy_fallback,

    pub fn label(self: AssignMethod) []const u8 {
        return switch (self) {
            .hungarian => "hungarian",
            .greedy_fallback => "greedy_fallback",
        };
    }
};

pub const Options = struct {
    mode: Mode = .auto,
    max_hungarian_chains: usize = default_max_hungarian_chains,
    force_greedy: bool = false,
    max_outer_iters: usize = 6,
    /// Optional explicit chain filter for single-chain RNA/DNA mode.
    ref_chain: ?[]const u8 = null,
    model_chain: ?[]const u8 = null,
};

pub const ChainExtract = struct {
    chain_idx: u32,
    chain_id: []const u8,
    kind: PolymerKind,
    coords: []Vec3,
    seq_ids: []i32,
    comp_ids: [][]const u8,

    pub fn deinit(self: *ChainExtract, allocator: Allocator) void {
        allocator.free(self.coords);
        allocator.free(self.seq_ids);
        allocator.free(self.comp_ids);
        self.* = undefined;
    }
};

pub const ChainPairResult = struct {
    ref_chain_id: []const u8,
    model_chain_id: []const u8,
    kind: PolymerKind,
    ref_len: usize,
    model_len: usize,
    n_aligned: usize,
    pair_tm_score: f64,
    pair_rmsd: f64,
};

pub const UsAlignResult = struct {
    allocator: Allocator,
    tm_score: f64, // normalized by total L_ref (over aligned polymer kind)
    tm_score_model: f64, // normalized by total L_model
    d0: f64,
    d0_model: f64,
    rmsd: f64,
    n_aligned: usize,
    n_ref_res: usize,
    n_model_res: usize,
    n_ref_chains: usize,
    n_model_chains: usize,
    assignment_method: AssignMethod,
    is_nucleic: bool,
    transform: Transform,
    chain_pairs: []ChainPairResult,

    pub fn deinit(self: *UsAlignResult) void {
        self.allocator.free(self.chain_pairs);
        self.* = undefined;
    }
};

// ============================================================================
// d0(L) formulas (Zhang et al. 2022 Nature Methods)
// ============================================================================

/// Standard protein TM-score scaling factor `d0(L)` (Zhang & Skolnick 2004).
pub fn proteinD0(L: usize) f64 {
    if (L <= 21) return 0.5;
    return @max(0.5, 1.24 * std.math.cbrt(@as(f64, @floatFromInt(L - 15))) - 1.8);
}

/// US-align / RNA-align nucleic-acid `d0(L)` formula (Zhang et al. 2022, Nature Methods).
/// For `L >= 30`: `0.6 * sqrt(L - 0.5) - 2.5`.
/// For `L < 30`: official US-align step table `{<=11: 0.3, <=15: 0.4, <=19: 0.5, <=23: 0.6, <=29: 0.7}`.
pub fn nucleicD0(L: usize) f64 {
    if (L <= 11) return 0.3;
    if (L <= 15) return 0.4;
    if (L <= 19) return 0.5;
    if (L <= 23) return 0.6;
    if (L <= 29) return 0.7;
    return @max(0.7, 0.6 * @sqrt(@as(f64, @floatFromInt(L)) - 0.5) - 2.5);
}

pub inline fn tmD0(L: usize, is_nucleic: bool) f64 {
    return if (is_nucleic) nucleicD0(L) else proteinD0(L);
}

// ============================================================================
// Polymer & Representative Atom Extraction
// ============================================================================

pub fn isRnaCompId(comp: []const u8) bool {
    return std.mem.eql(u8, comp, "A") or std.mem.eql(u8, comp, "C") or
        std.mem.eql(u8, comp, "G") or std.mem.eql(u8, comp, "U") or
        std.mem.eql(u8, comp, "I") or std.mem.eql(u8, comp, "PSU") or
        std.mem.eql(u8, comp, "1MA") or std.mem.eql(u8, comp, "5MC") or
        std.mem.eql(u8, comp, "M2G") or std.mem.eql(u8, comp, "7MG") or
        std.mem.eql(u8, comp, "H2U") or std.mem.eql(u8, comp, "OMG") or
        std.mem.eql(u8, comp, "OMC") or std.mem.eql(u8, comp, "5MU") or
        std.mem.eql(u8, comp, "OMU");
}

pub fn isDnaCompId(comp: []const u8) bool {
    return std.mem.eql(u8, comp, "DA") or std.mem.eql(u8, comp, "DC") or
        std.mem.eql(u8, comp, "DG") or std.mem.eql(u8, comp, "DT") or
        std.mem.eql(u8, comp, "DI") or std.mem.eql(u8, comp, "DU");
}

fn findAtomInRes(s: *const Structure, r: usize, target: []const u8) ?u32 {
    const start = s.res_atom_start[r];
    const end = s.res_atom_end[r];
    for (start..end) |ai| {
        if (std.mem.eql(u8, s.atomName(ai), target)) return @intCast(ai);
    }
    return null;
}

/// Find representative atom for a residue:
/// - Protein: `CA`
/// - RNA/DNA: `C3'`, fallback `P`
fn repAtomForResidue(s: *const Structure, r: usize, kind: PolymerKind) ?u32 {
    return switch (kind) {
        .protein => if (s.res_ca[r] != Structure.null_atom) s.res_ca[r] else findAtomInRes(s, r, "CA"),
        .rna, .dna => findAtomInRes(s, r, "C3'") orelse findAtomInRes(s, r, "P"),
    };
}

pub fn extractChains(
    allocator: Allocator,
    s: *const Structure,
    mode: Mode,
    chain_filter: ?[]const u8,
) ![]ChainExtract {
    var out: std.ArrayList(ChainExtract) = .empty;
    errdefer {
        for (out.items) |*c| c.deinit(allocator);
        out.deinit(allocator);
    }

    for (0..s.chainCount()) |ci| {
        const cid = s.str(s.chain_id[ci]);
        if (chain_filter) |cf| {
            const auth_id = s.str(s.chain_auth_id[ci]);
            if (!std.mem.eql(u8, cid, cf) and !std.mem.eql(u8, auth_id, cf)) continue;
        }
        const rs = s.chain_res_start[ci];
        const re = s.chain_res_end[ci];

        var n_prot: usize = 0;
        var n_rna: usize = 0;
        var n_dna: usize = 0;
        for (rs..re) |r| {
            if (s.res_is_hetatm[r]) {
                // Modified RNA/DNA residues are occasionally labeled HETATM in mmCIF.
                const comp = s.resCompId(r);
                if (isRnaCompId(comp)) {
                    n_rna += 1;
                } else if (isDnaCompId(comp)) {
                    n_dna += 1;
                }
                continue;
            }
            const comp = s.resCompId(r);
            if (s.res_is_protein[r] and s.res_ca[r] != Structure.null_atom) {
                n_prot += 1;
            } else if (isDnaCompId(comp)) {
                n_dna += 1;
            } else if (isRnaCompId(comp)) {
                n_rna += 1;
            }
        }

        const kind: PolymerKind = if (n_dna > n_rna and n_dna >= n_prot and n_dna >= 3)
            .dna
        else if (n_rna >= n_dna and n_rna >= n_prot and n_rna >= 3)
            .rna
        else if (n_prot >= 3)
            .protein
        else
            continue;

        // Apply mode filter
        switch (mode) {
            .rna => if (kind != .rna) continue,
            .dna => if (kind != .dna) continue,
            .protein => if (kind != .protein) continue,
            .auto, .multichain => {},
        }

        var coords: std.ArrayList(Vec3) = .empty;
        errdefer coords.deinit(allocator);
        var seq_ids: std.ArrayList(i32) = .empty;
        errdefer seq_ids.deinit(allocator);
        var comp_ids: std.ArrayList([]const u8) = .empty;
        errdefer comp_ids.deinit(allocator);

        for (rs..re) |r| {
            const comp = s.resCompId(r);
            const match_res = switch (kind) {
                .protein => !s.res_is_hetatm[r] and s.res_is_protein[r],
                .rna => isRnaCompId(comp),
                .dna => isDnaCompId(comp),
            };
            if (!match_res) continue;
            const ai = repAtomForResidue(s, r, kind) orelse continue;
            try coords.append(allocator, s.atomPos(ai));
            try seq_ids.append(allocator, s.res_seq_id[r]);
            try comp_ids.append(allocator, comp);
        }

        if (coords.items.len < 3) {
            coords.deinit(allocator);
            seq_ids.deinit(allocator);
            comp_ids.deinit(allocator);
            continue;
        }

        try out.append(allocator, .{
            .chain_idx = @intCast(ci),
            .chain_id = cid,
            .kind = kind,
            .coords = try coords.toOwnedSlice(allocator),
            .seq_ids = try seq_ids.toOwnedSlice(allocator),
            .comp_ids = try comp_ids.toOwnedSlice(allocator),
        });
    }

    return out.toOwnedSlice(allocator);
}

// ============================================================================
// Hungarian (Kuhn-Munkres) Optimal Assignment & Greedy Fallback
// ============================================================================

/// Exact O(n^3) Kuhn-Munkres (Hungarian) algorithm maximizing total score over a
/// rectangular `rows x cols` score matrix.
/// Returns slice of length `rows`, where `result[i]` is the assigned column index
/// (`null` if `cols < rows` and row `i` is unassigned).
pub fn hungarianMaxAssignment(
    allocator: Allocator,
    scores: []const f64,
    rows: usize,
    cols: usize,
) ![]?usize {
    const out = try allocator.alloc(?usize, rows);
    @memset(out, null);
    if (rows == 0 or cols == 0) return out;

    const transposed = rows > cols;
    const n = if (transposed) cols else rows;
    const m = if (transposed) rows else cols;

    var max_val: f64 = 0.0;
    for (scores[0 .. rows * cols]) |v| {
        if (v > max_val) max_val = v;
    }

    // 1-indexed arrays as in the classic Jonker/e-maxx Kuhn-Munkres formulation.
    const u = try allocator.alloc(f64, n + 1);
    defer allocator.free(u);
    const v = try allocator.alloc(f64, m + 1);
    defer allocator.free(v);
    const p = try allocator.alloc(usize, m + 1);
    defer allocator.free(p);
    const way = try allocator.alloc(usize, m + 1);
    defer allocator.free(way);
    const minv = try allocator.alloc(f64, m + 1);
    defer allocator.free(minv);
    const used = try allocator.alloc(bool, m + 1);
    defer allocator.free(used);

    @memset(u, 0.0);
    @memset(v, 0.0);
    @memset(p, 0);
    @memset(way, 0);

    for (1..n + 1) |i| {
        p[0] = i;
        var j0: usize = 0;
        @memset(minv, std.math.inf(f64));
        @memset(used, false);
        while (true) {
            used[j0] = true;
            const row_i = p[j0];
            var delta = std.math.inf(f64);
            var j1: usize = 0;
            for (1..m + 1) |j| {
                if (used[j]) continue;
                const s_val = if (transposed)
                    scores[(j - 1) * cols + (row_i - 1)]
                else
                    scores[(row_i - 1) * cols + (j - 1)];
                const cost = max_val - s_val;
                const cur = cost - u[row_i] - v[j];
                if (cur < minv[j]) {
                    minv[j] = cur;
                    way[j] = j0;
                }
                if (minv[j] < delta) {
                    delta = minv[j];
                    j1 = j;
                }
            }
            for (0..m + 1) |j| {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if (p[j0] == 0) break;
        }
        while (true) {
            const j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if (j0 == 0) break;
        }
    }

    for (1..m + 1) |j| {
        if (p[j] == 0) continue;
        if (transposed) {
            out[j - 1] = p[j] - 1;
        } else {
            out[p[j] - 1] = j - 1;
        }
    }
    return out;
}

/// Greedy maximum-score assignment fallback for very large oligomers (`max(rows, cols) > max_hungarian_chains`).
pub fn greedyMaxAssignment(
    allocator: Allocator,
    scores: []const f64,
    rows: usize,
    cols: usize,
) ![]?usize {
    const out = try allocator.alloc(?usize, rows);
    @memset(out, null);
    if (rows == 0 or cols == 0) return out;

    const used_col = try allocator.alloc(bool, cols);
    defer allocator.free(used_col);
    @memset(used_col, false);

    const k = @min(rows, cols);
    for (0..k) |_| {
        var best_val: f64 = -std.math.inf(f64);
        var best_r: usize = 0;
        var best_c: usize = 0;
        var found = false;
        for (0..rows) |r| {
            if (out[r] != null) continue;
            for (0..cols) |c| {
                if (used_col[c]) continue;
                const val = scores[r * cols + c];
                if (!found or val > best_val) {
                    best_val = val;
                    best_r = r;
                    best_c = c;
                    found = true;
                }
            }
        }
        if (!found) break;
        out[best_r] = best_c;
        used_col[best_c] = true;
    }
    return out;
}

// ============================================================================
// Pairwise Chain Alignment (TM-score Optimization + DP Refinement)
// ============================================================================

inline fn dist2(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

pub fn tmScoreAtTransformWithD0(
    fixed: []const Vec3,
    moving: []const Vec3,
    tr: Transform,
    d0: f64,
    norm_len: usize,
) f64 {
    if (norm_len == 0 or fixed.len == 0) return 0.0;
    const d02 = d0 * d0;
    var sum: f64 = 0.0;
    for (fixed, moving) |a, b| {
        sum += 1.0 / (1.0 + dist2(a, tr.apply(b)) / d02);
    }
    return sum / @as(f64, @floatFromInt(norm_len));
}

const PairMatch = struct {
    ref_idx: []usize,
    mod_idx: []usize,
    tm_score: f64,
    transform: Transform,

    fn deinit(self: *PairMatch, allocator: Allocator) void {
        allocator.free(self.ref_idx);
        allocator.free(self.mod_idx);
        self.* = undefined;
    }
};

/// Monotone Needleman-Wunsch alignment maximizing sum of `1 / (1 + d^2 / d0^2)`
/// between `ref` and `tr.apply(mod)` with zero gap penalty.
fn dpAlignWithTransform(
    allocator: Allocator,
    ref_coords: []const Vec3,
    mod_coords: []const Vec3,
    tr: Transform,
    d0: f64,
    out_r: *std.ArrayList(usize),
    out_m: *std.ArrayList(usize),
) !void {
    const n = ref_coords.len;
    const m = mod_coords.len;
    const w = m + 1;
    const dp = try allocator.alloc(f64, (n + 1) * w);
    defer allocator.free(dp);
    const bt = try allocator.alloc(u8, (n + 1) * w); // 0=diag, 1=up, 2=left
    defer allocator.free(bt);

    @memset(dp[0..w], 0.0);
    @memset(bt[0..w], 2);
    for (0..n + 1) |i| {
        dp[i * w] = 0.0;
        bt[i * w] = 1;
    }

    const d02 = d0 * d0;
    const mod_t = try allocator.alloc(Vec3, m);
    defer allocator.free(mod_t);
    for (mod_coords, 0..) |c, j| mod_t[j] = tr.apply(c);

    for (0..n) |i| {
        const ri = ref_coords[i];
        const row = (i + 1) * w;
        const prev = i * w;
        for (0..m) |j| {
            const sc = 1.0 / (1.0 + dist2(ri, mod_t[j]) / d02);
            const diag = dp[prev + j] + sc;
            const up = dp[prev + j + 1];
            const left = dp[row + j];
            if (diag >= up and diag >= left) {
                dp[row + j + 1] = diag;
                bt[row + j + 1] = 0;
            } else if (up >= left) {
                dp[row + j + 1] = up;
                bt[row + j + 1] = 1;
            } else {
                dp[row + j + 1] = left;
                bt[row + j + 1] = 2;
            }
        }
    }

    out_r.clearRetainingCapacity();
    out_m.clearRetainingCapacity();
    var i = n;
    var j = m;
    while (i > 0 and j > 0) {
        switch (bt[i * w + j]) {
            0 => {
                try out_r.append(allocator, i - 1);
                try out_m.append(allocator, j - 1);
                i -= 1;
                j -= 1;
            },
            1 => i -= 1,
            else => j -= 1,
        }
    }
    std.mem.reverse(usize, out_r.items);
    std.mem.reverse(usize, out_m.items);
}

fn refineTransform(
    allocator: Allocator,
    ref_coords: []const Vec3,
    mod_coords: []const Vec3,
    r_idx: []const usize,
    m_idx: []const usize,
    d0: f64,
    norm_len: usize,
    init_tr: Transform,
) !struct { tr: Transform, score: f64 } {
    const k = r_idx.len;
    if (k < 3) return .{ .tr = init_tr, .score = 0.0 };

    const fixed = try allocator.alloc(Vec3, k);
    defer allocator.free(fixed);
    const moving = try allocator.alloc(Vec3, k);
    defer allocator.free(moving);
    const sf = try allocator.alloc(Vec3, k);
    defer allocator.free(sf);
    const sm = try allocator.alloc(Vec3, k);
    defer allocator.free(sm);
    const sel = try allocator.alloc(usize, k);
    defer allocator.free(sel);
    const prev_sel = try allocator.alloc(usize, k);
    defer allocator.free(prev_sel);

    for (0..k) |idx| {
        fixed[idx] = ref_coords[r_idx[idx]];
        moving[idx] = mod_coords[m_idx[idx]];
    }

    const d0_search = std.math.clamp(d0, 4.5, 8.0);
    var cand = init_tr;
    var best_tr = init_tr;
    var best_score = tmScoreAtTransformWithD0(fixed, moving, cand, d0, norm_len);

    var prev_count: usize = 0;
    for (0..12) |_| {
        var thr = d0_search + 1.0;
        var count: usize = 0;
        while (true) {
            const c2 = thr * thr;
            count = 0;
            for (fixed, moving, 0..) |a, b, idx| {
                if (dist2(a, cand.apply(b)) < c2) {
                    sel[count] = idx;
                    count += 1;
                }
            }
            if (count >= 3 or k <= 3 or thr > 30.0) break;
            thr += 0.5;
        }
        if (count < 3) break;
        for (sel[0..count], 0..) |src, dst| {
            sf[dst] = fixed[src];
            sm[dst] = moving[src];
        }
        cand = try align_mod.superpose(sf[0..count], sm[0..count]);
        const sc = tmScoreAtTransformWithD0(fixed, moving, cand, d0, norm_len);
        if (sc > best_score) {
            best_score = sc;
            best_tr = cand;
        }
        if (count == prev_count and std.mem.eql(usize, sel[0..count], prev_sel[0..prev_count])) break;
        @memcpy(prev_sel[0..count], sel[0..count]);
        prev_count = count;
    }

    return .{ .tr = best_tr, .score = best_score };
}

/// Align two polymer chains (same kind: protein-protein or nucleic-nucleic).
/// Returns aligned residue index pairs and best pairwise TM-score normalized by `norm_len`.
fn alignChainPair(
    allocator: Allocator,
    rc: *const ChainExtract,
    mc: *const ChainExtract,
    global_tr: ?Transform,
    norm_len: usize,
) !PairMatch {
    const is_nuc = rc.kind.isNucleic();
    const d0 = tmD0(norm_len, is_nuc);
    const n = rc.coords.len;
    const m = mc.coords.len;

    // Fast path: when given an active global transform (MM-align outer iteration),
    // compute optimal monotone DP directly under the global rigid transform.
    if (global_tr) |gtr| {
        var out_r: std.ArrayList(usize) = .empty;
        errdefer out_r.deinit(allocator);
        var out_m: std.ArrayList(usize) = .empty;
        errdefer out_m.deinit(allocator);

        try dpAlignWithTransform(allocator, rc.coords, mc.coords, gtr, d0, &out_r, &out_m);
        const k = out_r.items.len;
        var sum: f64 = 0.0;
        const d02 = d0 * d0;
        for (0..k) |idx| {
            sum += 1.0 / (1.0 + dist2(rc.coords[out_r.items[idx]], gtr.apply(mc.coords[out_m.items[idx]])) / d02);
        }
        return .{
            .ref_idx = try out_r.toOwnedSlice(allocator),
            .mod_idx = try out_m.toOwnedSlice(allocator),
            .tm_score = if (norm_len > 0) sum / @as(f64, @floatFromInt(norm_len)) else 0.0,
            .transform = gtr,
        };
    }

    // Equal-length fast path: check direct 1:1 pairing first (catches homomers/conformers instantly).
    var best_score: f64 = -1.0;
    var best_tr: Transform = .{
        .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
        .translation = .{ 0, 0, 0 },
        .rmsd = 0.0,
        .determinant = 1.0,
    };
    var best_r: std.ArrayList(usize) = .empty;
    errdefer best_r.deinit(allocator);
    var best_m: std.ArrayList(usize) = .empty;
    errdefer best_m.deinit(allocator);

    if (n == m and n >= 3) {
        const idx_all = try allocator.alloc(usize, n);
        defer allocator.free(idx_all);
        for (0..n) |i| idx_all[i] = i;
        const sup = try align_mod.superpose(rc.coords, mc.coords);
        const refd = try refineTransform(allocator, rc.coords, mc.coords, idx_all, idx_all, d0, norm_len, sup);
        if (refd.score > best_score) {
            best_score = refd.score;
            best_tr = refd.tr;
            best_r.clearRetainingCapacity();
            best_m.clearRetainingCapacity();
            try best_r.appendSlice(allocator, idx_all);
            try best_m.appendSlice(allocator, idx_all);
        }
        // If near-perfect match, no need for expensive fragment seeding.
        if (best_score > 0.90) {
            return .{
                .ref_idx = try best_r.toOwnedSlice(allocator),
                .mod_idx = try best_m.toOwnedSlice(allocator),
                .tm_score = best_score,
                .transform = best_tr,
            };
        }
    }

    // Also try residue-seq_id match (handles trimmed structures or missing terminal residues).
    {
        var sr: std.ArrayList(usize) = .empty;
        defer sr.deinit(allocator);
        var sm: std.ArrayList(usize) = .empty;
        defer sm.deinit(allocator);
        var j: usize = 0;
        for (0..n) |i| {
            while (j < m and mc.seq_ids[j] < rc.seq_ids[i]) : (j += 1) {}
            if (j < m and mc.seq_ids[j] == rc.seq_ids[i]) {
                try sr.append(allocator, i);
                try sm.append(allocator, j);
                j += 1;
            }
        }
        if (sr.items.len >= 3) {
            const sf = try allocator.alloc(Vec3, sr.items.len);
            defer allocator.free(sf);
            const smv = try allocator.alloc(Vec3, sm.items.len);
            defer allocator.free(smv);
            for (0..sr.items.len) |idx| {
                sf[idx] = rc.coords[sr.items[idx]];
                smv[idx] = mc.coords[sm.items[idx]];
            }
            const sup = try align_mod.superpose(sf, smv);
            const refd = try refineTransform(allocator, rc.coords, mc.coords, sr.items, sm.items, d0, norm_len, sup);
            if (refd.score > best_score) {
                best_score = refd.score;
                best_tr = refd.tr;
                best_r.clearRetainingCapacity();
                best_m.clearRetainingCapacity();
                try best_r.appendSlice(allocator, sr.items);
                try best_m.appendSlice(allocator, sm.items);
            }
            if (best_score > 0.90) {
                return .{
                    .ref_idx = try best_r.toOwnedSlice(allocator),
                    .mod_idx = try best_m.toOwnedSlice(allocator),
                    .tm_score = best_score,
                    .transform = best_tr,
                };
            }
        }
    }

    // Gapless sliding-fragment seeding + DP refinement (handles arbitrary lengths & circular/insert differences).
    const min_len = @min(n, m);
    const frag_len: usize = if (min_len >= 20) 20 else if (min_len >= 12) 12 else @max(min_len, 3);
    const step_r: usize = @max(1, n / 8);
    const step_m: usize = @max(1, m / 8);
    var cur_r: std.ArrayList(usize) = .empty;
    defer cur_r.deinit(allocator);
    var cur_m: std.ArrayList(usize) = .empty;
    defer cur_m.deinit(allocator);

    var sr: usize = 0;
    while (sr + frag_len <= n) : (sr += step_r) {
        var sm: usize = 0;
        while (sm + frag_len <= m) : (sm += step_m) {
            const init_tr = align_mod.superpose(rc.coords[sr .. sr + frag_len], mc.coords[sm .. sm + frag_len]) catch continue;
            try dpAlignWithTransform(allocator, rc.coords, mc.coords, init_tr, d0, &cur_r, &cur_m);
            if (cur_r.items.len < 3) continue;
            const refd = try refineTransform(allocator, rc.coords, mc.coords, cur_r.items, cur_m.items, d0, norm_len, init_tr);
            if (refd.score > best_score) {
                best_score = refd.score;
                best_tr = refd.tr;
                best_r.clearRetainingCapacity();
                best_m.clearRetainingCapacity();
                try best_r.appendSlice(allocator, cur_r.items);
                try best_m.appendSlice(allocator, cur_m.items);
            }
        }
    }

    if (best_score < 0.0) best_score = 0.0;
    return .{
        .ref_idx = try best_r.toOwnedSlice(allocator),
        .mod_idx = try best_m.toOwnedSlice(allocator),
        .tm_score = best_score,
        .transform = best_tr,
    };
}

// ============================================================================
// Multi-Chain US-align / MM-align Driver
// ============================================================================

pub fn alignMultichain(
    allocator: Allocator,
    ref_s: *const Structure,
    mod_s: *const Structure,
    opts: Options,
) !UsAlignResult {
    const ref_chains = try extractChains(allocator, ref_s, opts.mode, opts.ref_chain);
    defer {
        for (ref_chains) |*c| c.deinit(allocator);
        allocator.free(ref_chains);
    }
    const mod_chains = try extractChains(allocator, mod_s, opts.mode, opts.model_chain);
    defer {
        for (mod_chains) |*c| c.deinit(allocator);
        allocator.free(mod_chains);
    }

    if (ref_chains.len == 0 or mod_chains.len == 0) return error.NoAlignedChains;

    var has_nuc = false;
    var n_ref_res: usize = 0;
    var n_mod_res: usize = 0;
    for (ref_chains) |c| {
        n_ref_res += c.coords.len;
        if (c.kind.isNucleic()) has_nuc = true;
    }
    for (mod_chains) |c| {
        n_mod_res += c.coords.len;
        if (c.kind.isNucleic()) has_nuc = true;
    }
    const is_nuc_mode = (opts.mode == .rna or opts.mode == .dna) or (has_nuc and blk: {
        for (ref_chains) |c| if (!c.kind.isNucleic()) break :blk false;
        break :blk true;
    });

    const d0_ref = tmD0(n_ref_res, is_nuc_mode);
    const d0_mod = tmD0(n_mod_res, is_nuc_mode);
    const nr = ref_chains.len;
    const nm = mod_chains.len;

    const use_greedy = opts.force_greedy or @max(nr, nm) > opts.max_hungarian_chains;
    const assign_method: AssignMethod = if (use_greedy) .greedy_fallback else .hungarian;

    // Initial pairwise chain TM-score matrix (type-incompatible pairs get score 0).
    const score_mat = try allocator.alloc(f64, nr * nm);
    defer allocator.free(score_mat);
    @memset(score_mat, 0.0);

    var best_seed_score: f64 = -1.0;
    var best_seed_tr: Transform = .{
        .rotation = .{ .{ 1, 0, 0 }, .{ 0, 1, 0 }, .{ 0, 0, 1 } },
        .translation = .{ 0, 0, 0 },
        .rmsd = 0.0,
        .determinant = 1.0,
    };

    for (0..nr) |i| {
        for (0..nm) |j| {
            const compat = (ref_chains[i].kind == mod_chains[j].kind) or
                (ref_chains[i].kind.isNucleic() and mod_chains[j].kind.isNucleic());
            if (!compat) continue;
            const norm = @max(ref_chains[i].coords.len, mod_chains[j].coords.len);
            var pm = try alignChainPair(allocator, &ref_chains[i], &mod_chains[j], null, norm);
            defer pm.deinit(allocator);
            // Weight by aligned chain length so large chains anchor initial frame reliably.
            const wscore = pm.tm_score * @as(f64, @floatFromInt(norm));
            score_mat[i * nm + j] = wscore;
            if (wscore > best_seed_score) {
                best_seed_score = wscore;
                best_seed_tr = pm.transform;
            }
        }
    }

    // Collect candidate initial rigid transforms:
    // - Best single-chain transform
    // - Initial assignment concatenated transform (handles heteromers with different seeds)
    const cur_assign = if (use_greedy)
        try greedyMaxAssignment(allocator, score_mat, nr, nm)
    else
        try hungarianMaxAssignment(allocator, score_mat, nr, nm);
    defer allocator.free(cur_assign);

    var global_best_tm: f64 = -1.0;
    var global_best_tr: Transform = best_seed_tr;
    const global_best_assign = try allocator.alloc(?usize, nr);
    defer allocator.free(global_best_assign);
    @memcpy(global_best_assign, cur_assign);

    // Seed transforms from each top-scoring matched chain pair (up to 4 seeds to catch heteromer orientation).
    var seed_trs: std.ArrayList(Transform) = .empty;
    defer seed_trs.deinit(allocator);
    try seed_trs.append(allocator, best_seed_tr);
    for (0..@min(nr, 4)) |i| {
        const j = cur_assign[i] orelse continue;
        if (score_mat[i * nm + j] <= 0.0) continue;
        const norm = @max(ref_chains[i].coords.len, mod_chains[j].coords.len);
        var pm = try alignChainPair(allocator, &ref_chains[i], &mod_chains[j], null, norm);
        defer pm.deinit(allocator);
        try seed_trs.append(allocator, pm.transform);
    }

    var all_fixed: std.ArrayList(Vec3) = .empty;
    defer all_fixed.deinit(allocator);
    var all_moving: std.ArrayList(Vec3) = .empty;
    defer all_moving.deinit(allocator);
    var all_ri: std.ArrayList(usize) = .empty;
    defer all_ri.deinit(allocator);
    var all_mi: std.ArrayList(usize) = .empty;
    defer all_mi.deinit(allocator);
    var all_idx: std.ArrayList(usize) = .empty;
    defer all_idx.deinit(allocator);

    for (seed_trs.items) |seed_tr| {
        var cur_tr = seed_tr;
        var last_score: f64 = -1.0;

        for (0..opts.max_outer_iters) |_| {
            // Re-score every compatible chain pair under the current global transform.
            @memset(score_mat, 0.0);
            for (0..nr) |i| {
                for (0..nm) |j| {
                    const compat = (ref_chains[i].kind == mod_chains[j].kind) or
                        (ref_chains[i].kind.isNucleic() and mod_chains[j].kind.isNucleic());
                    if (!compat) continue;
                    var pm = try alignChainPair(allocator, &ref_chains[i], &mod_chains[j], cur_tr, n_ref_res);
                    defer pm.deinit(allocator);
                    score_mat[i * nm + j] = pm.tm_score;
                }
            }

            const new_assign = if (use_greedy)
                try greedyMaxAssignment(allocator, score_mat, nr, nm)
            else
                try hungarianMaxAssignment(allocator, score_mat, nr, nm);
            defer allocator.free(new_assign);

            // Concatenate paired residue coordinates under `new_assign` and refine global transform.
            all_fixed.clearRetainingCapacity();
            all_moving.clearRetainingCapacity();
            for (0..nr) |i| {
                const j = new_assign[i] orelse continue;
                if (score_mat[i * nm + j] <= 0.0) continue;
                var pm = try alignChainPair(allocator, &ref_chains[i], &mod_chains[j], cur_tr, n_ref_res);
                defer pm.deinit(allocator);
                for (0..pm.ref_idx.len) |k| {
                    try all_fixed.append(allocator, ref_chains[i].coords[pm.ref_idx[k]]);
                    try all_moving.append(allocator, mod_chains[j].coords[pm.mod_idx[k]]);
                }
            }
            if (all_fixed.items.len < 3) break;

            all_idx.clearRetainingCapacity();
            for (0..all_fixed.items.len) |k| try all_idx.append(allocator, k);
            const refd = try refineTransform(
                allocator,
                all_fixed.items,
                all_moving.items,
                all_idx.items,
                all_idx.items,
                d0_ref,
                n_ref_res,
                cur_tr,
            );
            cur_tr = refd.tr;
            if (refd.score > global_best_tm) {
                global_best_tm = refd.score;
                global_best_tr = cur_tr;
                @memcpy(global_best_assign, new_assign);
            }
            if (@abs(refd.score - last_score) < 1e-6) break;
            last_score = refd.score;
        }
    }

    // Build final per-chain summary & exact overall RMSD / TM-scores under `global_best_tr`.
    var pairs_out: std.ArrayList(ChainPairResult) = .empty;
    errdefer pairs_out.deinit(allocator);
    all_fixed.clearRetainingCapacity();
    all_moving.clearRetainingCapacity();

    const d02_ref = d0_ref * d0_ref;
    const d02_mod = d0_mod * d0_mod;
    var sum_tm_ref: f64 = 0.0;
    var sum_tm_mod: f64 = 0.0;
    var sum_d2: f64 = 0.0;
    var n_aligned: usize = 0;

    for (0..nr) |i| {
        const j = global_best_assign[i] orelse continue;
        const compat = (ref_chains[i].kind == mod_chains[j].kind) or
            (ref_chains[i].kind.isNucleic() and mod_chains[j].kind.isNucleic());
        if (!compat) continue;
        var pm = try alignChainPair(allocator, &ref_chains[i], &mod_chains[j], global_best_tr, ref_chains[i].coords.len);
        defer pm.deinit(allocator);
        if (pm.ref_idx.len == 0) continue;

        var pair_d2: f64 = 0.0;
        for (0..pm.ref_idx.len) |k| {
            const a = ref_chains[i].coords[pm.ref_idx[k]];
            const b = mod_chains[j].coords[pm.mod_idx[k]];
            const dd2 = dist2(a, global_best_tr.apply(b));
            pair_d2 += dd2;
            sum_d2 += dd2;
            sum_tm_ref += 1.0 / (1.0 + dd2 / d02_ref);
            sum_tm_mod += 1.0 / (1.0 + dd2 / d02_mod);
            try all_fixed.append(allocator, a);
            try all_moving.append(allocator, b);
        }
        n_aligned += pm.ref_idx.len;
        try pairs_out.append(allocator, .{
            .ref_chain_id = ref_chains[i].chain_id,
            .model_chain_id = mod_chains[j].chain_id,
            .kind = ref_chains[i].kind,
            .ref_len = ref_chains[i].coords.len,
            .model_len = mod_chains[j].coords.len,
            .n_aligned = pm.ref_idx.len,
            .pair_tm_score = pm.tm_score,
            .pair_rmsd = @sqrt(pair_d2 / @as(f64, @floatFromInt(pm.ref_idx.len))),
        });
    }

    const final_tm_ref = if (n_ref_res > 0) sum_tm_ref / @as(f64, @floatFromInt(n_ref_res)) else 0.0;
    const final_tm_mod = if (n_mod_res > 0) sum_tm_mod / @as(f64, @floatFromInt(n_mod_res)) else 0.0;
    const final_rmsd = if (n_aligned > 0) @sqrt(sum_d2 / @as(f64, @floatFromInt(n_aligned))) else 0.0;
    global_best_tr.rmsd = final_rmsd;

    return .{
        .allocator = allocator,
        .tm_score = final_tm_ref,
        .tm_score_model = final_tm_mod,
        .d0 = d0_ref,
        .d0_model = d0_mod,
        .rmsd = final_rmsd,
        .n_aligned = n_aligned,
        .n_ref_res = n_ref_res,
        .n_model_res = n_mod_res,
        .n_ref_chains = nr,
        .n_model_chains = nm,
        .assignment_method = assign_method,
        .is_nucleic = is_nuc_mode,
        .transform = global_best_tr,
        .chain_pairs = try pairs_out.toOwnedSlice(allocator),
    };
}

// ============================================================================
// Unit Tests
// ============================================================================

test "d0(L) formulas match Zhang et al. 2022 protein and nucleic acid curves" {
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), proteinD0(10), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), proteinD0(21), 1e-12);
    try std.testing.expect(proteinD0(100) > proteinD0(50));
    try std.testing.expectApproxEqAbs(1.24 * std.math.cbrt(@as(f64, 85.0)) - 1.8, proteinD0(100), 1e-12);

    try std.testing.expectApproxEqAbs(@as(f64, 0.3), nucleicD0(10), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.4), nucleicD0(14), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.5), nucleicD0(18), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.6), nucleicD0(22), 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 0.7), nucleicD0(29), 1e-12);
    try std.testing.expectApproxEqAbs(0.6 * @sqrt(99.5) - 2.5, nucleicD0(100), 1e-12);
    try std.testing.expect(nucleicD0(200) > nucleicD0(100));
}

test "Hungarian optimal assignment matches exact optimum on rectangular & permuted matrices" {
    const allocator = std.testing.allocator;
    // 3x3 matrix where greedy picks (0,0)=10 -> (1,1)=9 -> (2,2)=1 (total=20),
    // but optimal Hungarian picks (0,1)=9 -> (1,0)=8 -> (2,2)=1? No: (0,0)=10, (1,2)=8, (2,1)=9 = 27.
    const scores = [_]f64{
        10.0, 9.0, 1.0,
        5.0,  1.0, 8.0,
        1.0,  9.0, 2.0,
    };
    const asgn = try hungarianMaxAssignment(allocator, &scores, 3, 3);
    defer allocator.free(asgn);
    var tot: f64 = 0.0;
    for (asgn, 0..) |mc, r| tot += scores[r * 3 + mc.?];
    try std.testing.expectApproxEqAbs(@as(f64, 27.0), tot, 1e-12);
    try std.testing.expectEqual(@as(?usize, 0), asgn[0]);
    try std.testing.expectEqual(@as(?usize, 2), asgn[1]);
    try std.testing.expectEqual(@as(?usize, 1), asgn[2]);

    // Rectangular 2x4 matrix
    const rect = [_]f64{
        0.2, 0.9, 0.1,  0.5,
        0.3, 0.4, 0.95, 0.6,
    };
    const rasgn = try hungarianMaxAssignment(allocator, &rect, 2, 4);
    defer allocator.free(rasgn);
    try std.testing.expectEqual(@as(?usize, 1), rasgn[0]);
    try std.testing.expectEqual(@as(?usize, 2), rasgn[1]);
}
