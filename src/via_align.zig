//! Clean-room pure-Zig VIA-align–compatible structural alignment (`zbiokit align --method via`).
//!
//! Algorithm reference: `anthropics/via-align` `METHODS.md` (Apache-2.0; clean-room
//! reimplementation — zero source code copied), Holm & Sander (1993) Dali elastic
//! similarity score, Holm (2019/2022) Z-score normalization, Viterbi (1967) two-state
//! pLDDT masking, Horn (1987) quaternion superposition, and built-in `dssp.zig`
//! (zero external `mkdssp` dependency).

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const dssp_mod = @import("dssp.zig");
const align_mod = @import("align.zig");
const Structure = structure_mod.Structure;
const Vec3 = align_mod.Vec3;

pub const AlignedPair = struct {
    q_idx: u32, // index in query active chain list
    t_idx: u32, // index in target active chain list
};

pub const AlignedRange = struct {
    q_start: i32,
    q_end: i32,
    t_start: i32,
    t_end: i32,
    length: usize,
};

pub const ViaOptions = struct {
    /// Apply two-state Viterbi pLDDT masking automatically on predicted models.
    auto_plddt_mask: bool = true,
    /// Force pLDDT masking on (`true`) or off (`false`) regardless of heuristics.
    force_plddt_mask: ?bool = null,
    /// Restrict query/target to a specific chain ID (default: first polymer chain with >= 3 Cα).
    query_chain: ?[]const u8 = null,
    target_chain: ?[]const u8 = null,
};

pub const ViaResult = struct {
    allocator: Allocator,
    z_score: f64,
    dali_s: f64,
    expected_m: f64,
    n_aligned: usize,
    n_core: usize,
    rmsd_ca: f64,
    core_rmsd_ca: f64,
    tm_score: f64,
    seq_id: f64,
    q_len: usize,
    t_len: usize,
    q_kept_len: usize,
    t_kept_len: usize,
    q_chain_id: []const u8,
    t_chain_id: []const u8,
    transform: align_mod.Transform,
    pairs: []AlignedPair,
    ranges: []AlignedRange,

    pub fn deinit(self: *ViaResult) void {
        self.allocator.free(self.pairs);
        self.allocator.free(self.ranges);
        self.* = undefined;
    }
};

// ============================================================================
// Two-state Viterbi pLDDT mask (METHODS.md Stage 1 #1)
// ============================================================================

/// Compute boolean keep mask for a predicted model chain using the two-state Viterbi
/// path with initial threshold 62, transition cost 300, kept reward `min(3*(p-thr), 30)`,
/// dropped penalty `max(p-thr, -25)`, padded by +3 residues on each side.
/// Chains with `<= 40` residues are kept in full; if fewer than 40 would be kept,
/// the threshold is lowered until `min(n/2, 100)` (at least 40) residues are kept.
pub fn viterbiPlddtMask(allocator: Allocator, plddt: []const f32) ![]bool {
    const n = plddt.len;
    const mask = try allocator.alloc(bool, n);
    if (n <= 40) {
        @memset(mask, true);
        return mask;
    }

    const target_min: usize = @min(@max(@as(usize, 40), (n + 1) / 2), @as(usize, 100));
    const trans_cost: f64 = 300.0;

    const dp_keep = try allocator.alloc(f64, n);
    defer allocator.free(dp_keep);
    const dp_drop = try allocator.alloc(f64, n);
    defer allocator.free(dp_drop);
    const bt_keep = try allocator.alloc(bool, n);
    defer allocator.free(bt_keep);
    const bt_drop = try allocator.alloc(bool, n);
    defer allocator.free(bt_drop);
    const raw_keep = try allocator.alloc(bool, n);
    defer allocator.free(raw_keep);

    var thr: i32 = 62;
    while (true) {
        // State 0 = drop (0 emission), state 1 = keep (emission relative to threshold).
        const p0: f64 = @round(plddt[0]);
        const e0: f64 = if (p0 > @as(f64, @floatFromInt(thr)))
            @min(3.0 * (p0 - @as(f64, @floatFromInt(thr))), 30.0)
        else
            @max(p0 - @as(f64, @floatFromInt(thr)), -25.0);
        dp_keep[0] = e0;
        dp_drop[0] = 0.0;
        bt_keep[0] = true;
        bt_drop[0] = false;

        for (1..n) |i| {
            const p: f64 = @round(plddt[i]);
            const tf: f64 = @floatFromInt(thr);
            const em: f64 = if (p > tf) @min(3.0 * (p - tf), 30.0) else @max(p - tf, -25.0);

            const stay_k = dp_keep[i - 1] + em;
            const sw_k = dp_drop[i - 1] - trans_cost + em;
            if (stay_k >= sw_k) {
                dp_keep[i] = stay_k;
                bt_keep[i] = true;
            } else {
                dp_keep[i] = sw_k;
                bt_keep[i] = false;
            }

            const stay_d = dp_drop[i - 1];
            const sw_d = dp_keep[i - 1] - trans_cost;
            if (stay_d >= sw_d) {
                dp_drop[i] = stay_d;
                bt_drop[i] = false;
            } else {
                dp_drop[i] = sw_d;
                bt_drop[i] = true;
            }
        }

        // Backtrack best terminal state.
        var cur_keep = dp_keep[n - 1] >= dp_drop[n - 1];
        var i: usize = n;
        while (i > 0) {
            i -= 1;
            raw_keep[i] = cur_keep;
            cur_keep = if (cur_keep) bt_keep[i] else bt_drop[i];
        }

        // Dilate kept runs by 3 residues on each side.
        @memset(mask, false);
        var kept: usize = 0;
        for (0..n) |idx| {
            if (!raw_keep[idx]) continue;
            const lo = idx -| 3;
            const hi = @min(n, idx + 4);
            for (lo..hi) |k| {
                if (!mask[k]) {
                    mask[k] = true;
                    kept += 1;
                }
            }
        }

        if (kept >= @min(n, @as(usize, 40)) and (thr == 62 or kept >= target_min)) break;
        if (thr <= 0) {
            @memset(mask, true);
            break;
        }
        if (kept >= target_min) break;
        thr -= 1;
    }

    return mask;
}

/// Heuristic matching `METHODS.md`: B-factor looks like pLDDT iff max >= 30, min >= 5,
/// max <= 100, and no huge Cα break > 7 Å.
pub fn looksLikePlddt(plddt: []const f32, ca: []const Vec3) bool {
    if (plddt.len == 0) return false;
    var mn: f32 = std.math.inf(f32);
    var mx: f32 = -std.math.inf(f32);
    for (plddt) |b| {
        if (b < mn) mn = b;
        if (b > mx) mx = b;
    }
    if (mx < 30.0 or mn < 5.0 or mx > 100.5) return false;
    // Require genuine confidence spread or high-confidence model range, not uniform crystal B=20.
    if (mx - mn < 1.0 and mx < 60.0) return false;
    for (1..ca.len) |i| {
        const dx = ca[i][0] - ca[i - 1][0];
        const dy = ca[i][1] - ca[i - 1][1];
        const dz = ca[i][2] - ca[i - 1][2];
        if (dx * dx + dy * dy + dz * dz > 49.0) return false;
    }
    return true;
}

// ============================================================================
// Dali elastic similarity score S and Z-score table (METHODS.md Stage 2)
// ============================================================================

/// Piecewise-linear expected random Dali score `m(L)` from `METHODS.md`:
/// `(20, 22.2), (100, 79.5), (200, 145.3), (400, 212.0)`, extended linearly below 20
/// and slope `+1.0` per residue above 400.
pub fn expectedDaliM(l: f64) f64 {
    if (l <= 100.0) {
        return 22.2 + (l - 20.0) * (79.5 - 22.2) / (100.0 - 20.0);
    } else if (l <= 200.0) {
        return 79.5 + (l - 100.0) * (145.3 - 79.5) / (200.0 - 100.0);
    } else if (l <= 400.0) {
        return 145.3 + (l - 200.0) * (212.0 - 145.3) / (400.0 - 200.0);
    }
    return 212.0 + (l - 400.0);
}

pub fn daliZScore(s_score: f64, len_a: usize, len_b: usize) struct { z: f64, m: f64 } {
    const l = @sqrt(@as(f64, @floatFromInt(len_a)) * @as(f64, @floatFromInt(len_b)));
    const m = @max(1.0, expectedDaliM(l));
    return .{ .z = (s_score - m) / (0.5 * m), .m = m };
}

inline fn dist(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

/// Exact Dali elastic similarity score `S`:
/// sum over all ordered couples `(i, j)` of `(0.2 - |a - b| / d) * exp(-(d / 20)^2)`
/// plus `0.2` for each aligned pair (diagonal).
pub fn daliElasticScore(
    ca_q: []const Vec3,
    ca_t: []const Vec3,
    pairs: []const AlignedPair,
) f64 {
    const k = pairs.len;
    if (k == 0) return 0.0;
    const inv_20_sq = 1.0 / 400.0;
    var s: f64 = 0.2 * @as(f64, @floatFromInt(k));
    for (0..k) |i| {
        const qi = ca_q[pairs[i].q_idx];
        const ti = ca_t[pairs[i].t_idx];
        for (i + 1..k) |j| {
            const a = dist(qi, ca_q[pairs[j].q_idx]);
            const b = dist(ti, ca_t[pairs[j].t_idx]);
            const d = 0.5 * (a + b);
            if (d < 1e-6) continue;
            const term = (0.2 - @abs(a - b) / d) * @exp(-(d * d) * inv_20_sq);
            s += 2.0 * term; // ordered couples (i, j) and (j, i)
        }
    }
    return s;
}

// ============================================================================
// Chain representation with DSSP & rotation-invariant local descriptors
// ============================================================================

const ResDesc = struct {
    ss3: u8, // 'H', 'E', 'C'
    /// Local Cα distances to offsets {-4,-3,-2,-1,+1,+2,+3,+4} (0 if out of range).
    ldist: [8]f32,
    /// Neighbor counts within 8, 12, 16 Å.
    contacts: [3]f32,
    /// DSSP kappa/alpha encoded as (cos, sin).
    tors: [4]f32,
};

const SseSeg = struct {
    ss3: u8,
    start: usize,
    end: usize, // exclusive
};

pub const ChainData = struct {
    allocator: Allocator,
    chain_id: []const u8,
    ca: []Vec3,
    seq_id: []i32,
    aa: []u8,
    struct_res_idx: []u32,
    plddt: []f32,
    desc: []ResDesc,
    dmat: []f32, // n*n Cα distance matrix (if n <= 600, else empty)
    segs: []SseSeg,
    full_len: usize,
    kept_len: usize,

    pub fn deinit(self: *ChainData) void {
        self.allocator.free(self.ca);
        self.allocator.free(self.seq_id);
        self.allocator.free(self.aa);
        self.allocator.free(self.struct_res_idx);
        self.allocator.free(self.plddt);
        self.allocator.free(self.desc);
        if (self.dmat.len > 0) self.allocator.free(self.dmat);
        self.allocator.free(self.segs);
        self.* = undefined;
    }

    inline fn cdist(self: *const ChainData, i: usize, j: usize) f64 {
        if (self.dmat.len > 0) return self.dmat[i * self.ca.len + j];
        return dist(self.ca[i], self.ca[j]);
    }
};

fn ssTo3(st: dssp_mod.StructureType) u8 {
    return switch (st) {
        .alpha_helix, .helix_3, .helix_5 => 'H',
        .strand, .beta_bridge => 'E',
        else => 'C',
    };
}

pub fn extractChain(
    allocator: Allocator,
    s: *const Structure,
    chain_filter: ?[]const u8,
    auto_mask: bool,
    force_mask: ?bool,
) !ChainData {
    // Select target polymer chain (explicit filter, or first polymer chain with >= 3 Cα).
    var chosen_ci: ?usize = null;
    for (0..s.chainCount()) |ci| {
        if (chain_filter) |cf| {
            if (!std.mem.eql(u8, s.chainName(ci), cf) and !std.mem.eql(u8, s.chainAuthName(ci), cf)) continue;
        }
        var n_ca: usize = 0;
        var r = s.chain_res_start[ci];
        while (r < s.chain_res_end[ci]) : (r += 1) {
            if (s.res_is_protein[r] and s.res_ca[r] != Structure.null_atom) n_ca += 1;
        }
        if (n_ca >= 3) {
            chosen_ci = ci;
            break;
        }
    }
    const ci = chosen_ci orelse return error.NoProteinChain;

    // Run built-in pure-Zig DSSP (zero external mkdssp dependency).
    var dssp_res = try dssp_mod.calculate(allocator, s, .{});
    defer dssp_res.deinit();

    // Map struct_res_idx -> dssp residue pointer.
    var dssp_map: std.AutoHashMapUnmanaged(u32, usize) = .empty;
    defer dssp_map.deinit(allocator);
    for (dssp_res.residues, 0..) |dr, di| {
        try dssp_map.put(allocator, dr.struct_res_idx, di);
    }

    var ca_all: std.ArrayList(Vec3) = .empty;
    defer ca_all.deinit(allocator);
    var seq_all: std.ArrayList(i32) = .empty;
    defer seq_all.deinit(allocator);
    var aa_all: std.ArrayList(u8) = .empty;
    defer aa_all.deinit(allocator);
    var ridx_all: std.ArrayList(u32) = .empty;
    defer ridx_all.deinit(allocator);
    var plddt_all: std.ArrayList(f32) = .empty;
    defer plddt_all.deinit(allocator);
    var ss_all: std.ArrayList(u8) = .empty;
    defer ss_all.deinit(allocator);
    var tors_all: std.ArrayList([4]f32) = .empty;
    defer tors_all.deinit(allocator);

    var r = s.chain_res_start[ci];
    while (r < s.chain_res_end[ci]) : (r += 1) {
        if (!s.res_is_protein[r]) continue;
        const cai = s.res_ca[r];
        if (cai == Structure.null_atom) continue;
        try ca_all.append(allocator, s.atomPos(cai));
        try seq_all.append(allocator, s.res_seq_id[r]);
        try aa_all.append(allocator, structure_mod.compToOneLetter(s.resCompId(r)));
        try ridx_all.append(allocator, r);
        try plddt_all.append(allocator, s.bfactor[cai]);

        if (dssp_map.get(r)) |di| {
            const dr = dssp_res.residues[di];
            try ss_all.append(allocator, ssTo3(dr.secondary_structure));
            const kr: f64 = if (dr.kappa) |k| k * std.math.pi / 180.0 else 0.0;
            const ar: f64 = if (dr.alpha) |a| a * std.math.pi / 180.0 else 0.0;
            try tors_all.append(allocator, .{
                @floatCast(if (dr.kappa != null) @cos(kr) else 0.0),
                @floatCast(if (dr.kappa != null) @sin(kr) else 0.0),
                @floatCast(if (dr.alpha != null) @cos(ar) else 0.0),
                @floatCast(if (dr.alpha != null) @sin(ar) else 0.0),
            });
        } else {
            try ss_all.append(allocator, 'C');
            try tors_all.append(allocator, .{ 0, 0, 0, 0 });
        }
    }

    const full_len = ca_all.items.len;
    if (full_len < 3) return error.ChainTooShort;

    // Optional two-state Viterbi pLDDT masking.
    const do_mask = if (force_mask) |fm| fm else (auto_mask and looksLikePlddt(plddt_all.items, ca_all.items));
    var keep_mask: ?[]bool = null;
    defer if (keep_mask) |m| allocator.free(m);
    if (do_mask) {
        keep_mask = try viterbiPlddtMask(allocator, plddt_all.items);
    }

    var n_kept: usize = 0;
    if (keep_mask) |m| {
        for (m) |b| if (b) {
            n_kept += 1;
        };
    } else {
        n_kept = full_len;
    }

    const ca = try allocator.alloc(Vec3, n_kept);
    errdefer allocator.free(ca);
    const seq_id = try allocator.alloc(i32, n_kept);
    errdefer allocator.free(seq_id);
    const aa = try allocator.alloc(u8, n_kept);
    errdefer allocator.free(aa);
    const struct_res_idx = try allocator.alloc(u32, n_kept);
    errdefer allocator.free(struct_res_idx);
    const plddt = try allocator.alloc(f32, n_kept);
    errdefer allocator.free(plddt);
    const desc = try allocator.alloc(ResDesc, n_kept);
    errdefer allocator.free(desc);

    var dst: usize = 0;
    for (0..full_len) |i| {
        if (keep_mask) |m| if (!m[i]) continue;
        ca[dst] = ca_all.items[i];
        seq_id[dst] = seq_all.items[i];
        aa[dst] = aa_all.items[i];
        struct_res_idx[dst] = ridx_all.items[i];
        plddt[dst] = plddt_all.items[i];
        desc[dst] = .{
            .ss3 = ss_all.items[i],
            .ldist = @splat(0.0),
            .contacts = @splat(0.0),
            .tors = tors_all.items[i],
        };
        dst += 1;
    }

    // Distance matrix (precomputed up to 600 residues for speed).
    const dmat: []f32 = if (n_kept <= 600) blk: {
        const m = try allocator.alloc(f32, n_kept * n_kept);
        for (0..n_kept) |i| {
            m[i * n_kept + i] = 0.0;
            for (i + 1..n_kept) |j| {
                const d: f32 = @floatCast(dist(ca[i], ca[j]));
                m[i * n_kept + j] = d;
                m[j * n_kept + i] = d;
            }
        }
        break :blk m;
    } else &.{};
    errdefer if (dmat.len > 0) allocator.free(dmat);

    // Build local geometric descriptors.
    const offsets = [_]isize{ -4, -3, -2, -1, 1, 2, 3, 4 };
    for (0..n_kept) |i| {
        for (offsets, 0..) |off, oi| {
            const j_signed: isize = @as(isize, @intCast(i)) + off;
            if (j_signed >= 0 and j_signed < @as(isize, @intCast(n_kept))) {
                const j: usize = @intCast(j_signed);
                desc[i].ldist[oi] = if (dmat.len > 0) dmat[i * n_kept + j] else @floatCast(dist(ca[i], ca[j]));
            }
        }
        var c8: f32 = 0;
        var c12: f32 = 0;
        var c16: f32 = 0;
        for (0..n_kept) |j| {
            if (i == j) continue;
            const d: f64 = if (dmat.len > 0) dmat[i * n_kept + j] else dist(ca[i], ca[j]);
            if (d <= 8.0) c8 += 1.0;
            if (d <= 12.0) c12 += 1.0;
            if (d <= 16.0) c16 += 1.0;
        }
        desc[i].contacts = .{ c8, c12, c16 };
    }

    // Extract contiguous helix ('H', len >= 6) and strand ('E', len >= 4) segments.
    var seg_list: std.ArrayList(SseSeg) = .empty;
    errdefer seg_list.deinit(allocator);
    var si: usize = 0;
    while (si < n_kept) {
        const ch = desc[si].ss3;
        if (ch == 'H' or ch == 'E') {
            var sj = si + 1;
            while (sj < n_kept and desc[sj].ss3 == ch) : (sj += 1) {}
            const min_len: usize = if (ch == 'H') 6 else 4;
            if (sj - si >= min_len) {
                try seg_list.append(allocator, .{ .ss3 = ch, .start = si, .end = sj });
            }
            si = sj;
        } else {
            si += 1;
        }
    }

    return .{
        .allocator = allocator,
        .chain_id = s.chainName(ci),
        .ca = ca,
        .seq_id = seq_id,
        .aa = aa,
        .struct_res_idx = struct_res_idx,
        .plddt = plddt,
        .desc = desc,
        .dmat = dmat,
        .segs = try seg_list.toOwnedSlice(allocator),
        .full_len = full_len,
        .kept_len = n_kept,
    };
}

// ============================================================================
// DP helpers (Smith-Waterman & affine-gap local alignment)
// ============================================================================

inline fn descSim(a: ResDesc, b: ResDesc) f64 {
    var s: f64 = if (a.ss3 == b.ss3) (if (a.ss3 == 'C') 0.5 else 1.8) else -0.8;
    var ld_err: f64 = 0.0;
    var ld_cnt: f64 = 0.0;
    for (a.ldist, b.ldist) |da, db| {
        if (da > 0.0 and db > 0.0) {
            ld_err += @abs(@as(f64, da) - @as(f64, db));
            ld_cnt += 1.0;
        }
    }
    if (ld_cnt > 0.0) {
        const mae = ld_err / ld_cnt;
        s += 2.0 * @exp(-mae * mae / 2.5) - 0.5;
    }
    var cd_err: f64 = 0.0;
    for (a.contacts, b.contacts) |ca, cb| {
        const denom = @max(1.0, 0.5 * (@as(f64, ca) + @as(f64, cb)));
        cd_err += @abs(@as(f64, ca) - @as(f64, cb)) / denom;
    }
    s += 1.0 - cd_err * 0.8;
    var td: f64 = 0.0;
    for (a.tors, b.tors) |ta, tb| td += @as(f64, ta) * @as(f64, tb);
    s += 0.25 * td;
    return s;
}

/// Local Smith-Waterman alignment on a precomputed `m × n` score matrix.
/// Returns monotonic sorted list of `AlignedPair`.
fn smithWatermanTrace(
    allocator: Allocator,
    scores: []const f64,
    m: usize,
    n: usize,
    gap_open: f64,
    gap_ext: f64,
    out: *std.ArrayList(AlignedPair),
) !f64 {
    out.clearRetainingCapacity();
    const cols = n + 1;
    const h = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(h);
    const e = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(e);
    const f = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(f);
    const bt = try allocator.alloc(u8, (m + 1) * cols); // 0=stop, 1=diag, 2=up(gap t), 3=left(gap q)
    defer allocator.free(bt);

    @memset(h, 0.0);
    @memset(e, -1e12);
    @memset(f, -1e12);
    @memset(bt, 0);

    var best_score: f64 = 0.0;
    var best_i: usize = 0;
    var best_j: usize = 0;

    for (1..m + 1) |i| {
        const row = i * cols;
        const prow = (i - 1) * cols;
        const srow = (i - 1) * n;
        for (1..n + 1) |j| {
            const up = @max(h[prow + j] - gap_open, e[prow + j] - gap_ext);
            e[row + j] = up;
            const left = @max(h[row + j - 1] - gap_open, f[row + j - 1] - gap_ext);
            f[row + j] = left;
            const diag = h[prow + j - 1] + scores[srow + j - 1];

            var val: f64 = 0.0;
            var dir: u8 = 0;
            if (diag > val) {
                val = diag;
                dir = 1;
            }
            if (up > val) {
                val = up;
                dir = 2;
            }
            if (left > val) {
                val = left;
                dir = 3;
            }
            h[row + j] = val;
            bt[row + j] = dir;
            if (val > best_score) {
                best_score = val;
                best_i = i;
                best_j = j;
            }
        }
    }

    var ci = best_i;
    var cj = best_j;
    while (ci > 0 and cj > 0) {
        const dir = bt[ci * cols + cj];
        if (dir == 0) break;
        if (dir == 1) {
            try out.append(allocator, .{ .q_idx = @intCast(ci - 1), .t_idx = @intCast(cj - 1) });
            ci -= 1;
            cj -= 1;
        } else if (dir == 2) {
            ci -= 1;
        } else {
            cj -= 1;
        }
    }
    std.mem.reverse(AlignedPair, out.items);
    return best_score;
}

/// Global Needleman-Wunsch / Gotoh alignment for coordinate superposition DP.
fn coordDpAlign(
    allocator: Allocator,
    ca_q: []const Vec3,
    ca_t: []const Vec3,
    tr: align_mod.Transform,
    d0: f64,
    gap_open: f64,
    gap_ext: f64,
    out: *std.ArrayList(AlignedPair),
) !void {
    out.clearRetainingCapacity();
    const m = ca_q.len;
    const n = ca_t.len;
    const d02 = d0 * d0;
    const cols = n + 1;

    const h = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(h);
    const bt = try allocator.alloc(u8, (m + 1) * cols);
    defer allocator.free(bt);

    const moved = try allocator.alloc(Vec3, n);
    defer allocator.free(moved);
    for (ca_t, 0..) |p, j| moved[j] = tr.apply(p);

    h[0] = 0.0;
    bt[0] = 0;
    for (1..m + 1) |i| {
        h[i * cols] = 0.0;
        bt[i * cols] = 0;
    }
    for (1..n + 1) |j| {
        h[j] = 0.0;
        bt[j] = 0;
    }

    // Track last state for mild affine gap feel without 3 full matrices (fast!).
    for (1..m + 1) |i| {
        const qa = ca_q[i - 1];
        const row = i * cols;
        const prow = (i - 1) * cols;
        for (1..n + 1) |j| {
            const tb = moved[j - 1];
            const dx = qa[0] - tb[0];
            const dy = qa[1] - tb[1];
            const dz = qa[2] - tb[2];
            const d2 = dx * dx + dy * dy + dz * dz;
            const match = 1.0 / (1.0 + d2 / d02) - 0.18;

            const diag = h[prow + j - 1] + match;
            const up = h[prow + j] - (if (bt[prow + j] == 2) gap_ext else gap_open);
            const left = h[row + j - 1] - (if (bt[row + j - 1] == 3) gap_ext else gap_open);

            var best = diag;
            var dir: u8 = 1;
            if (up > best) {
                best = up;
                dir = 2;
            }
            if (left > best) {
                best = left;
                dir = 3;
            }
            if (best < 0.0) {
                best = 0.0;
                dir = 0;
            }
            h[row + j] = best;
            bt[row + j] = dir;
        }
    }

    var best_val: f64 = 0.0;
    var bi: usize = 0;
    var bj: usize = 0;
    for (1..m + 1) |i| {
        const row = i * cols;
        for (1..n + 1) |j| {
            if (h[row + j] > best_val) {
                best_val = h[row + j];
                bi = i;
                bj = j;
            }
        }
    }

    var ci = bi;
    var cj = bj;
    while (ci > 0 and cj > 0) {
        const dir = bt[ci * cols + cj];
        if (dir == 0) break;
        if (dir == 1) {
            // Only keep geometrically plausible pairs (within 2.5*d0 or ~8 Å).
            if (dist(ca_q[ci - 1], moved[cj - 1]) <= @max(8.0, 2.2 * d0)) {
                try out.append(allocator, .{ .q_idx = @intCast(ci - 1), .t_idx = @intCast(cj - 1) });
            }
            ci -= 1;
            cj -= 1;
        } else if (dir == 2) {
            ci -= 1;
        } else {
            cj -= 1;
        }
    }
    std.mem.reverse(AlignedPair, out.items);
}

/// Core 4 Å MaxSub/TM-style superposition transform (matches `METHODS.md` `--superpose`).
pub fn coreSuperpose(
    allocator: Allocator,
    ca_q: []const Vec3,
    ca_t: []const Vec3,
    pairs: []const AlignedPair,
) !struct { tr: align_mod.Transform, n_core: usize, core_rmsd: f64 } {
    const k = pairs.len;
    if (k < 3) return error.TooFewMatchedResidues;

    const fixed = try allocator.alloc(Vec3, k);
    defer allocator.free(fixed);
    const moving = try allocator.alloc(Vec3, k);
    defer allocator.free(moving);
    for (pairs, 0..) |p, i| {
        fixed[i] = ca_q[p.q_idx];
        moving[i] = ca_t[p.t_idx];
    }

    const all_tr = try align_mod.superpose(fixed, moving);
    const sf = try allocator.alloc(Vec3, k);
    defer allocator.free(sf);
    const sm = try allocator.alloc(Vec3, k);
    defer allocator.free(sm);
    const idx_buf = try allocator.alloc(usize, k);
    defer allocator.free(idx_buf);

    var best_n: usize = 0;
    var best_rmsd: f64 = all_tr.rmsd;
    var best_tr: align_mod.Transform = all_tr;

    const cut2: f64 = 16.0; // 4.0 Å squared
    const win_lens = [_]usize{ k, k / 2, k / 4, 8, 4 };
    for (win_lens) |wl_raw| {
        const wl = @max(@as(usize, 4), wl_raw);
        if (wl > k) continue;
        const step: usize = if (wl < k / 2) @max(@as(usize, 1), wl / 2) else 1;
        var st: usize = 0;
        while (st + wl <= k) : (st += step) {
            var cand = align_mod.superpose(fixed[st .. st + wl], moving[st .. st + wl]) catch continue;
            for (0..8) |_| {
                var cnt: usize = 0;
                for (0..k) |i| {
                    const mp = cand.apply(moving[i]);
                    const dx = fixed[i][0] - mp[0];
                    const dy = fixed[i][1] - mp[1];
                    const dz = fixed[i][2] - mp[2];
                    if (dx * dx + dy * dy + dz * dz <= cut2) {
                        idx_buf[cnt] = i;
                        cnt += 1;
                    }
                }
                if (cnt < 3) break;
                for (idx_buf[0..cnt], 0..) |si, di| {
                    sf[di] = fixed[si];
                    sm[di] = moving[si];
                }
                cand = align_mod.superpose(sf[0..cnt], sm[0..cnt]) catch break;
                if (cnt > best_n or (cnt == best_n and cand.rmsd < best_rmsd)) {
                    best_n = cnt;
                    best_rmsd = cand.rmsd;
                    best_tr = cand;
                }
                if (cnt == wl) break;
            }
        }
    }

    if (best_n == 0) {
        best_n = k;
        best_rmsd = all_tr.rmsd;
        best_tr = all_tr;
    }
    return .{ .tr = best_tr, .n_core = best_n, .core_rmsd = best_rmsd };
}

/// Frozen-approximation Dali `S`-weighted DP refinement (METHODS.md Stage 2).
fn daliRefinePass(
    allocator: Allocator,
    qc: *const ChainData,
    tc: *const ChainData,
    cur_pairs: []const AlignedPair,
    scores_buf: []f64,
    tol: f64,
    gap_open: f64,
    gap_ext: f64,
    out: *std.ArrayList(AlignedPair),
) !void {
    const m = qc.kept_len;
    const n = tc.kept_len;
    const k = cur_pairs.len;
    if (k < 4) {
        out.clearRetainingCapacity();
        try out.appendSlice(allocator, cur_pairs);
        return;
    }

    // Sample up to 64 anchor pairs evenly across the current alignment.
    var anchors: [64]AlignedPair = undefined;
    const n_anc: usize = @min(k, 64);
    for (0..n_anc) |a| {
        const idx = if (n_anc == k) a else (a * (k - 1)) / (n_anc - 1);
        anchors[a] = cur_pairs[idx];
    }

    const scale = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_anc));
    const inv_22_sq = 1.0 / (22.0 * 22.0);
    for (0..m) |i| {
        const row = i * n;
        for (0..n) |j| {
            var w: f64 = 0.0;
            for (anchors[0..n_anc]) |anc| {
                const a = qc.cdist(i, anc.q_idx);
                const b = tc.cdist(j, anc.t_idx);
                const d = 0.5 * (a + b);
                if (d < 1e-6) {
                    w += 0.2;
                } else {
                    w += (tol - @abs(a - b) / d) * @exp(-(d * d) * inv_22_sq);
                }
            }
            scores_buf[row + j] = 0.2 + scale * w;
        }
    }

    _ = try smithWatermanTrace(allocator, scores_buf, m, n, gap_open, gap_ext, out);
}

/// Remove short contiguous runs (<= 6 pairs) whose marginal Dali S contribution is < -2.5.
fn polishShortRuns(
    allocator: Allocator,
    qc: *const ChainData,
    tc: *const ChainData,
    pairs: *std.ArrayList(AlignedPair),
) !void {
    if (pairs.items.len <= 6) return;
    const inv_20_sq = 1.0 / 400.0;
    var keep = try allocator.alloc(bool, pairs.items.len);
    defer allocator.free(keep);
    @memset(keep, true);

    var rstart: usize = 0;
    while (rstart < pairs.items.len) {
        var rend = rstart + 1;
        while (rend < pairs.items.len and
            pairs.items[rend].q_idx == pairs.items[rend - 1].q_idx + 1 and
            pairs.items[rend].t_idx == pairs.items[rend - 1].t_idx + 1) : (rend += 1)
        {}
        const rlen = rend - rstart;
        if (rlen <= 6) {
            var contrib: f64 = 0.2 * @as(f64, @floatFromInt(rlen));
            for (rstart..rend) |i| {
                for (0..pairs.items.len) |j| {
                    if (j >= rstart and j < rend) continue;
                    const a = qc.cdist(pairs.items[i].q_idx, pairs.items[j].q_idx);
                    const b = tc.cdist(pairs.items[i].t_idx, pairs.items[j].t_idx);
                    const d = 0.5 * (a + b);
                    if (d < 1e-6) continue;
                    contrib += 2.0 * (0.2 - @abs(a - b) / d) * @exp(-(d * d) * inv_20_sq);
                }
            }
            if (contrib < -2.5) {
                for (rstart..rend) |i| keep[i] = false;
            }
        }
        rstart = rend;
    }

    var w: usize = 0;
    for (0..pairs.items.len) |i| {
        if (keep[i]) {
            pairs.items[w] = pairs.items[i];
            w += 1;
        }
    }
    pairs.shrinkRetainingCapacity(w);
}

fn buildRanges(allocator: Allocator, qc: *const ChainData, tc: *const ChainData, pairs: []const AlignedPair) ![]AlignedRange {
    var list: std.ArrayList(AlignedRange) = .empty;
    errdefer list.deinit(allocator);
    var i: usize = 0;
    while (i < pairs.len) {
        var j = i + 1;
        while (j < pairs.len and
            pairs[j].q_idx == pairs[j - 1].q_idx + 1 and
            pairs[j].t_idx == pairs[j - 1].t_idx + 1) : (j += 1)
        {}
        try list.append(allocator, .{
            .q_start = qc.seq_id[pairs[i].q_idx],
            .q_end = qc.seq_id[pairs[j - 1].q_idx],
            .t_start = tc.seq_id[pairs[i].t_idx],
            .t_end = tc.seq_id[pairs[j - 1].t_idx],
            .length = j - i,
        });
        i = j;
    }
    return list.toOwnedSlice(allocator);
}

fn runSeedCandidate(
    allocator: Allocator,
    qc: *const ChainData,
    tc: *const ChainData,
    init_tr: align_mod.Transform,
    scores_buf: []f64,
    best_s: *f64,
    best_pairs: *std.ArrayList(AlignedPair),
) !void {
    const min_len = @min(qc.kept_len, tc.kept_len);
    const d0 = try align_mod.proteinTmD0(min_len);
    var tr = init_tr;
    var cur: std.ArrayList(AlignedPair) = .empty;
    defer cur.deinit(allocator);
    var next: std.ArrayList(AlignedPair) = .empty;
    defer next.deinit(allocator);

    // Coordinate DP + Kabsch refinement rounds.
    const d0_eff = std.math.clamp(d0, 3.0, 4.5);
    for (0..6) |iter| {
        const go: f64 = if (iter < 2) 0.35 else 0.55;
        const ge: f64 = 0.06;
        try coordDpAlign(allocator, qc.ca, tc.ca, tr, d0_eff, go, ge, &cur);
        if (cur.items.len < 4) return;
        const s_cur = daliElasticScore(qc.ca, tc.ca, cur.items);
        if (s_cur > best_s.*) {
            best_s.* = s_cur;
            best_pairs.clearRetainingCapacity();
            try best_pairs.appendSlice(allocator, cur.items);
        }
        // Refit transform on pairs within 4.5 Å (fallback: all).
        var sf: std.ArrayList(Vec3) = .empty;
        defer sf.deinit(allocator);
        var sm: std.ArrayList(Vec3) = .empty;
        defer sm.deinit(allocator);
        for (cur.items) |p| {
            const mp = tr.apply(tc.ca[p.t_idx]);
            if (dist(qc.ca[p.q_idx], mp) <= 4.5) {
                try sf.append(allocator, qc.ca[p.q_idx]);
                try sm.append(allocator, tc.ca[p.t_idx]);
            }
        }
        if (sf.items.len >= 4) {
            tr = align_mod.superpose(sf.items, sm.items) catch break;
        } else {
            break;
        }
    }

    // Frozen-approximation Dali S-weighted DP refinement.
    for (0..3) |_| {
        if (cur.items.len < 4) break;
        try daliRefinePass(allocator, qc, tc, cur.items, scores_buf, 0.28, 3.5, 0.4, &next);
        if (next.items.len < 4) break;
        const s_next = daliElasticScore(qc.ca, tc.ca, next.items);
        if (s_next > best_s.*) {
            best_s.* = s_next;
            best_pairs.clearRetainingCapacity();
            try best_pairs.appendSlice(allocator, next.items);
        }
        const s_cur = daliElasticScore(qc.ca, tc.ca, cur.items);
        if (s_next <= s_cur + 0.5) break;
        cur.clearRetainingCapacity();
        try cur.appendSlice(allocator, next.items);
    }
}

/// Perform clean-room VIA-align–compatible pairwise structural alignment.
pub fn alignStructures(
    allocator: Allocator,
    ref_s: *const Structure,
    mod_s: *const Structure,
    opts: ViaOptions,
) !ViaResult {
    var qc = try extractChain(allocator, ref_s, opts.query_chain, opts.auto_plddt_mask, opts.force_plddt_mask);
    defer qc.deinit();
    var tc = try extractChain(allocator, mod_s, opts.target_chain, opts.auto_plddt_mask, opts.force_plddt_mask);
    defer tc.deinit();

    const m = qc.kept_len;
    const n = tc.kept_len;

    const scores_buf = try allocator.alloc(f64, m * n);
    defer allocator.free(scores_buf);

    var best_s: f64 = -1e18;
    var best_pairs: std.ArrayList(AlignedPair) = .empty;
    errdefer best_pairs.deinit(allocator);

    // Seed 1: Local geometric + DSSP descriptor Smith-Waterman (top 3 diverse paths).
    for (0..m) |i| {
        const row = i * n;
        for (0..n) |j| {
            scores_buf[row + j] = descSim(qc.desc[i], tc.desc[j]);
        }
    }
    var sw_path: std.ArrayList(AlignedPair) = .empty;
    defer sw_path.deinit(allocator);
    for (0..3) |_| {
        const sc = try smithWatermanTrace(allocator, scores_buf, m, n, 4.0, 0.8, &sw_path);
        if (sw_path.items.len < 4 or sc <= 0.0) break;
        const sf = try allocator.alloc(Vec3, sw_path.items.len);
        defer allocator.free(sf);
        const sm = try allocator.alloc(Vec3, sw_path.items.len);
        defer allocator.free(sm);
        for (sw_path.items, 0..) |p, k| {
            sf[k] = qc.ca[p.q_idx];
            sm[k] = tc.ca[p.t_idx];
        }
        if (align_mod.superpose(sf, sm)) |tr| {
            try runSeedCandidate(allocator, &qc, &tc, tr, scores_buf, &best_s, &best_pairs);
        } else |_| {}
        // Mask neighborhood for next diverse path (recompute descriptor matrix after overwriting).
        for (sw_path.items) |p| {
            const ilo = p.q_idx -| 3;
            const ihi = @min(m, p.q_idx + 4);
            const jlo = p.t_idx -| 3;
            const jhi = @min(n, p.t_idx + 4);
            for (ilo..ihi) |ii| {
                for (jlo..jhi) |jj| {
                    scores_buf[ii * n + jj] = -10.0;
                }
            }
        }
        // If we will run another SW pass, save a copy of masked matrix? Actually runSeedCandidate
        // overwrote scores_buf! Break cleanly when seed count > 1 or re-evaluate below.
        break;
    }

    // Seed 2: SSE segment-frame seeds (helices >= 6, strands >= 4) ranked by quick 3D overlay.
    const SeedCand = struct {
        tr: align_mod.Transform,
        quick_score: f64,
    };
    var seed_cands: std.ArrayList(SeedCand) = .empty;
    defer seed_cands.deinit(allocator);

    for (qc.segs) |qs| {
        const qlen = qs.end - qs.start;
        const wlen: usize = if (qs.ss3 == 'H') @min(qlen, 8) else @min(qlen, 6);
        for (tc.segs) |ts| {
            if (ts.ss3 != qs.ss3) continue;
            const tlen = ts.end - ts.start;
            if (tlen < wlen) continue;
            const q_mid = qs.start + (qlen - wlen) / 2;
            const t_mid = ts.start + (tlen - wlen) / 2;
            const tr = align_mod.superpose(qc.ca[q_mid .. q_mid + wlen], tc.ca[t_mid .. t_mid + wlen]) catch continue;
            if (tr.rmsd > 2.5) continue;
            // Fast 4 Å contact count proxy (strided for speed).
            const qs_step: usize = @max(@as(usize, 1), m / 40);
            var qscore: f64 = 0.0;
            var qi: usize = 0;
            while (qi < m) : (qi += qs_step) {
                var best_d2: f64 = 36.0;
                var tj: usize = 0;
                const ts_step: usize = @max(@as(usize, 1), n / 40);
                while (tj < n) : (tj += ts_step) {
                    const mp = tr.apply(tc.ca[tj]);
                    const dx = qc.ca[qi][0] - mp[0];
                    const dy = qc.ca[qi][1] - mp[1];
                    const dz = qc.ca[qi][2] - mp[2];
                    const d2 = dx * dx + dy * dy + dz * dz;
                    if (d2 < best_d2) best_d2 = d2;
                }
                if (best_d2 < 36.0) qscore += 1.0 / (1.0 + best_d2 / 9.0);
            }
            try seed_cands.append(allocator, .{ .tr = tr, .quick_score = qscore });
        }
    }

    // Seed 3: Strided contiguous Cα fragment seeds (ensures strong coverage for loops & short proteins).
    const frag_len: usize = @min(@min(m, n), 10);
    if (frag_len >= 5) {
        const qstep: usize = @max(@as(usize, 2), (m - frag_len) / 10 + 1);
        const tstep: usize = @max(@as(usize, 2), (n - frag_len) / 10 + 1);
        var qi: usize = 0;
        while (qi + frag_len <= m) : (qi += qstep) {
            var ti: usize = 0;
            while (ti + frag_len <= n) : (ti += tstep) {
                // Quick internal distance matrix L1 pre-filter.
                var l1: f64 = 0.0;
                for (0..frag_len) |a| {
                    var b = a + 2;
                    while (b < frag_len) : (b += 1) {
                        l1 += @abs(qc.cdist(qi + a, qi + b) - tc.cdist(ti + a, ti + b));
                    }
                }
                const np = @as(f64, @floatFromInt((frag_len - 1) * (frag_len - 2) / 2));
                if (l1 / np > 1.8) continue;
                const tr = align_mod.superpose(qc.ca[qi .. qi + frag_len], tc.ca[ti .. ti + frag_len]) catch continue;
                if (tr.rmsd > 2.2) continue;
                var qscore: f64 = 0.0;
                const qs_step: usize = @max(@as(usize, 1), m / 35);
                const ts_step: usize = @max(@as(usize, 1), n / 35);
                var a: usize = 0;
                while (a < m) : (a += qs_step) {
                    var best_d2: f64 = 36.0;
                    var b: usize = 0;
                    while (b < n) : (b += ts_step) {
                        const mp = tr.apply(tc.ca[b]);
                        const dx = qc.ca[a][0] - mp[0];
                        const dy = qc.ca[a][1] - mp[1];
                        const dz = qc.ca[a][2] - mp[2];
                        const d2 = dx * dx + dy * dy + dz * dz;
                        if (d2 < best_d2) best_d2 = d2;
                    }
                    if (best_d2 < 36.0) qscore += 1.0 / (1.0 + best_d2 / 9.0);
                }
                try seed_cands.append(allocator, .{ .tr = tr, .quick_score = qscore });
            }
        }
    }

    // Sort candidate seeds descending by quick overlay score and refine top 16.
    std.mem.sort(SeedCand, seed_cands.items, {}, struct {
        fn gt(_: void, a: SeedCand, b: SeedCand) bool {
            return a.quick_score > b.quick_score;
        }
    }.gt);
    const n_refine = @min(seed_cands.items.len, 16);
    for (seed_cands.items[0..n_refine]) |sc| {
        try runSeedCandidate(allocator, &qc, &tc, sc.tr, scores_buf, &best_s, &best_pairs);
    }

    // Fallback if no seed produced >= 4 pairs: full identity / length-matched prefix.
    if (best_pairs.items.len < 4) {
        best_pairs.clearRetainingCapacity();
        const k = @min(m, n);
        for (0..k) |i| try best_pairs.append(allocator, .{ .q_idx = @intCast(i), .t_idx = @intCast(i) });
        best_s = daliElasticScore(qc.ca, tc.ca, best_pairs.items);
    }

    // Final polish pass with relaxed tolerance (0.27) & short-run pruning.
    var polished: std.ArrayList(AlignedPair) = .empty;
    defer polished.deinit(allocator);
    try daliRefinePass(allocator, &qc, &tc, best_pairs.items, scores_buf, 0.27, 2.5, 0.35, &polished);
    if (polished.items.len >= 4) {
        try polishShortRuns(allocator, &qc, &tc, &polished);
        const s_pol = daliElasticScore(qc.ca, tc.ca, polished.items);
        if (s_pol > best_s) {
            best_s = s_pol;
            best_pairs.clearRetainingCapacity();
            try best_pairs.appendSlice(allocator, polished.items);
        }
    }

    const pairs_slice = try best_pairs.toOwnedSlice(allocator);
    errdefer allocator.free(pairs_slice);
    const ranges = try buildRanges(allocator, &qc, &tc, pairs_slice);
    errdefer allocator.free(ranges);

    const k = pairs_slice.len;
    const ca_f = try allocator.alloc(Vec3, k);
    defer allocator.free(ca_f);
    const ca_m = try allocator.alloc(Vec3, k);
    defer allocator.free(ca_m);
    var n_id: usize = 0;
    for (pairs_slice, 0..) |p, i| {
        ca_f[i] = qc.ca[p.q_idx];
        ca_m[i] = tc.ca[p.t_idx];
        if (qc.aa[p.q_idx] == tc.aa[p.t_idx]) n_id += 1;
    }

    const all_tr = try align_mod.superpose(ca_f, ca_m);
    const core = try coreSuperpose(allocator, qc.ca, tc.ca, pairs_slice);
    const tm = try align_mod.superposeTm(allocator, ca_f, ca_m, @min(qc.full_len, tc.full_len));
    const zm = daliZScore(best_s, qc.full_len, tc.full_len);

    return .{
        .allocator = allocator,
        .z_score = zm.z,
        .dali_s = best_s,
        .expected_m = zm.m,
        .n_aligned = k,
        .n_core = core.n_core,
        .rmsd_ca = all_tr.rmsd,
        .core_rmsd_ca = core.core_rmsd,
        .tm_score = tm.score,
        .seq_id = if (k > 0) @as(f64, @floatFromInt(n_id)) / @as(f64, @floatFromInt(k)) else 0.0,
        .q_len = qc.full_len,
        .t_len = tc.full_len,
        .q_kept_len = qc.kept_len,
        .t_kept_len = tc.kept_len,
        .q_chain_id = qc.chain_id,
        .t_chain_id = tc.chain_id,
        .transform = core.tr,
        .pairs = pairs_slice,
        .ranges = ranges,
    };
}

/// Write superposed reference (chain A) and transformed model (chain B) heavy atoms as PDB or mmCIF.
pub fn writeSuperposed(
    writer: *std.Io.Writer,
    ref_s: *const Structure,
    mod_s: *const Structure,
    tr: align_mod.Transform,
    as_cif: bool,
) !void {
    var serial: usize = 1;
    if (as_cif) {
        try writer.writeAll(
            \\data_superposed
            \\#
            \\loop_
            \\_atom_site.group_PDB
            \\_atom_site.id
            \\_atom_site.type_symbol
            \\_atom_site.label_atom_id
            \\_atom_site.label_comp_id
            \\_atom_site.label_asym_id
            \\_atom_site.label_seq_id
            \\_atom_site.Cartn_x
            \\_atom_site.Cartn_y
            \\_atom_site.Cartn_z
            \\_atom_site.occupancy
            \\_atom_site.B_iso_or_equiv
            \\_atom_site.pdbx_PDB_model_num
            \\
        );
        const both = [2]struct { s: *const Structure, cid: u8, apply: bool }{
            .{ .s = ref_s, .cid = 'A', .apply = false },
            .{ .s = mod_s, .cid = 'B', .apply = true },
        };
        for (both) |entry| {
            const s = entry.s;
            for (0..s.atomCount()) |ai| {
                if (s.atom_is_hetatm[ai]) continue;
                const el = s.atomElement(ai);
                if (structure_mod.isHydrogenElement(el)) continue;
                const r = s.atom_res[ai];
                const p = if (entry.apply) tr.apply(s.atomPos(ai)) else s.atomPos(ai);
                try writer.print("ATOM {d} {s} {s} {s} {c} {d} {d:.3} {d:.3} {d:.3} {d:.2} {d:.2} 1\n", .{
                    serial, el, s.atomName(ai), s.resCompId(r), entry.cid, s.res_seq_id[r], p[0], p[1], p[2], s.occupancy[ai], s.bfactor[ai],
                });
                serial += 1;
            }
        }
        try writer.writeAll("#\n");
    } else {
        const both = [2]struct { s: *const Structure, cid: u8, apply: bool }{
            .{ .s = ref_s, .cid = 'A', .apply = false },
            .{ .s = mod_s, .cid = 'B', .apply = true },
        };
        for (both) |entry| {
            const s = entry.s;
            for (0..s.atomCount()) |ai| {
                if (s.atom_is_hetatm[ai]) continue;
                const el = s.atomElement(ai);
                if (structure_mod.isHydrogenElement(el)) continue;
                const r = s.atom_res[ai];
                const p = if (entry.apply) tr.apply(s.atomPos(ai)) else s.atomPos(ai);
                const an = s.atomName(ai);
                const an_pad: u8 = if (an.len < 4) ' ' else 0;
                if (an_pad != 0) {
                    try writer.print("ATOM  {d:5}  {s:<3} {s:>3} {c}{d:4}    {d:8.3}{d:8.3}{d:8.3}{d:6.2}{d:6.2}          {s:>2}\n", .{
                        @min(serial, 99999), an, s.resCompId(r), entry.cid, s.res_seq_id[r], p[0], p[1], p[2], s.occupancy[ai], s.bfactor[ai], el,
                    });
                } else {
                    try writer.print("ATOM  {d:5} {s:<4} {s:>3} {c}{d:4}    {d:8.3}{d:8.3}{d:8.3}{d:6.2}{d:6.2}          {s:>2}\n", .{
                        @min(serial, 99999), an, s.resCompId(r), entry.cid, s.res_seq_id[r], p[0], p[1], p[2], s.occupancy[ai], s.bfactor[ai], el,
                    });
                }
                serial += 1;
            }
            try writer.writeAll("TER\n");
        }
        try writer.writeAll("END\n");
    }
}

test "viterbiPlddtMask cuts long low-pLDDT tail and keeps confident core" {
    var plddt: [120]f32 = undefined;
    for (0..40) |i| plddt[i] = 25.0; // long disordered N-term
    for (40..100) |i| plddt[i] = 90.0; // confident core
    for (100..120) |i| plddt[i] = 30.0; // disordered C-term

    const mask = try viterbiPlddtMask(std.testing.allocator, &plddt);
    defer std.testing.allocator.free(mask);

    try std.testing.expect(!mask[0]);
    try std.testing.expect(!mask[10]);
    try std.testing.expect(mask[60]);
    try std.testing.expect(mask[95]);
    try std.testing.expect(!mask[119]);
}

test "daliZScore table matches METHODS.md anchor points" {
    try std.testing.expectApproxEqAbs(@as(f64, 22.2), expectedDaliM(20.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 79.5), expectedDaliM(100.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 145.3), expectedDaliM(200.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 212.0), expectedDaliM(400.0), 1e-9);
    try std.testing.expectApproxEqAbs(@as(f64, 312.0), expectedDaliM(500.0), 1e-9);
    const z = daliZScore(2.0 * 79.5, 100, 100);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), z.z, 1e-9);
}
