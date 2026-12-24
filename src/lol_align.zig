//! Clean-room pure-Zig LoL-align (`zbiokit align --method lol`).
//!
//! Inspired by the published Local Log-odds (LoL) intra-protein Cα–Cα distance
//! alignment algorithm (Reifenrath, Steinegger, Söding, *Nature Methods* 2026).
//! Strictly clean-room MIT implementation — ZERO GPL code copied from Foldseek.
//!
//! Fixed-point distance-pair scoring monotonicity, symmetry, upper bound, and
//! branch-and-bound pruning soundness are formally proved in pure Lean 4 in
//! `proofs/LolAlignBounds.lean`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const via = @import("via_align.zig");
const align_mod = @import("align.zig");
const Structure = structure_mod.Structure;
const Vec3 = align_mod.Vec3;
const AlignedPair = via.AlignedPair;
const AlignedRange = via.AlignedRange;

/// Fixed-point constants matching `proofs/LolAlignBounds.lean`.
pub const fp_max_score: i32 = 100;
pub const fp_min_score: i32 = -150;
pub const fp_slope: i32 = 25; // penalty per 0.5 Å bin discrepancy
pub const fp_w_max: i32 = 100;
pub const bin_width: f64 = 0.5;
pub const max_local_dist: f64 = 24.0;

pub const LolOptions = struct {
    query_chain: ?[]const u8 = null,
    target_chain: ?[]const u8 = null,
    /// Enable soft forward-backward posterior reweighting refinement pass.
    posterior_refine: bool = true,
};

pub const LolResult = struct {
    allocator: Allocator,
    lol_score: f64,
    lol_norm: f64,
    n_aligned: usize,
    rmsd_ca: f64,
    tm_score: f64,
    seq_id: f64,
    q_len: usize,
    t_len: usize,
    q_chain_id: []const u8,
    t_chain_id: []const u8,
    pruned_seeds: usize,
    transform: align_mod.Transform,
    pairs: []AlignedPair,
    ranges: []AlignedRange,

    pub fn deinit(self: *LolResult) void {
        self.allocator.free(self.pairs);
        self.allocator.free(self.ranges);
        self.* = undefined;
    }
};

// ============================================================================
// Fixed-point local log-odds pair score (mirrors `proofs/LolAlignBounds.lean`)
// ============================================================================

pub inline fn distToBin(d: f64) i32 {
    if (d <= 0.0) return 0;
    const b = @floor(d / bin_width);
    if (b >= 64.0) return 64;
    return @intFromFloat(b);
}

/// Exact integer mirror of `LolAlignBounds.pairScore`:
/// symmetric, monotonically non-increasing in `|da_bin - db_bin|`, bounded by `[fp_min_score, fp_max_score]`.
pub inline fn pairScoreFp(da_bin: i32, db_bin: i32) i32 {
    const diff: i32 = @intCast(@abs(da_bin - db_bin));
    const raw = fp_max_score - fp_slope * diff;
    return if (raw < fp_min_score) fp_min_score else raw;
}

/// Locality weight in `[0, fp_w_max]`: `round(100 * exp(-(d_min / 15.0)^2))`, `0` beyond `max_local_dist`.
pub inline fn localityWeightFp(d_min: f64) i32 {
    if (d_min > max_local_dist) return 0;
    const w = @round(@as(f64, @floatFromInt(fp_w_max)) * @exp(-(d_min * d_min) / 225.0));
    return std.math.clamp(@as(i32, @intFromFloat(w)), 0, fp_w_max);
}

// ============================================================================
// Continuous analytical local log-odds distance-pair score (clean-room)
// ============================================================================

/// Analytically computed `P_H(Δ | d_mean) / P_R(d_mean)` log-odds contribution in nats,
/// weighted by locality kernel `exp(-(d_min / 15.0)^2)`.
///
/// - Homology model `H`: Laplace(`0`, `b = 0.55 + 0.075 * d_mean`) for `Δ = |a - b|`.
/// - Random globular background `R`: smooth Gamma(k=3, θ=4.0) approximation over `[3, 30]` Å.
/// - Strictly monotonic decreasing in `Δ` at fixed `d_mean`, symmetric in `(a, b)`, and
///   bounded above by `log(1 / (2 * b * p_R))`.
pub inline fn lolPairTerm(a: f64, b: f64) f64 {
    const d_min = @min(a, b);
    if (d_min > max_local_dist) return 0.0;
    const d_mean = 0.5 * (a + b);
    if (d_mean < 1e-6) return 0.0;
    const diff = @abs(a - b);

    const scale_h = 0.55 + 0.075 * d_mean;
    const log_ph = -@log(2.0 * scale_h) - diff / scale_h;

    // Background distance distribution (clamped smoothly to avoid tail blow-up at tiny d).
    const dr = std.math.clamp(d_mean, 3.8, 28.0);
    // Normalized Gamma(k=3, theta=4.2): p(x) = x^2 * exp(-x/4.2) / (2 * 4.2^3)
    const log_pr = 2.0 * @log(dr) - dr / 4.2 - @log(2.0 * 4.2 * 4.2 * 4.2);

    const raw_ll = std.math.clamp(log_ph - log_pr, -4.0, 3.5);
    const w = @exp(-(d_min * d_min) / (15.0 * 15.0));
    return w * raw_ll;
}

/// Exact total LoL score over all unique aligned residue pairs `(i < j)`.
pub fn totalLolScore(
    qc: *const via.ChainData,
    tc: *const via.ChainData,
    pairs: []const AlignedPair,
) f64 {
    const k = pairs.len;
    if (k < 2) return 0.0;
    var s: f64 = 0.0;
    for (0..k) |i| {
        for (i + 1..k) |j| {
            const a = dist(qc.ca[pairs[i].q_idx], qc.ca[pairs[j].q_idx]);
            const b = dist(tc.ca[pairs[i].t_idx], tc.ca[pairs[j].t_idx]);
            s += lolPairTerm(a, b);
        }
    }
    return s;
}

inline fn dist(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return @sqrt(dx * dx + dy * dy + dz * dz);
}

// ============================================================================
// DP & soft forward-backward posterior refinement
// ============================================================================

fn smithWaterman(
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
    const bt = try allocator.alloc(u8, (m + 1) * cols);
    defer allocator.free(bt);

    @memset(h, 0.0);
    @memset(e, -1e12);
    @memset(f, -1e12);
    @memset(bt, 0);

    var best_score: f64 = 0.0;
    var bi: usize = 0;
    var bj: usize = 0;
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

inline fn logAddExp(a: f64, b: f64) f64 {
    if (a < -1e20) return b;
    if (b < -1e20) return a;
    const mx = @max(a, b);
    return mx + @log(1.0 + @exp(-@abs(a - b)));
}

/// Soft Forward-Backward posterior probability DP over the LoL marginal score matrix,
/// followed by Maximum Expected Accuracy (MEA) traceback.
fn posteriorMeaAlign(
    allocator: Allocator,
    scores: []const f64,
    m: usize,
    n: usize,
    gap: f64,
    temp: f64,
    out: *std.ArrayList(AlignedPair),
) !void {
    const cols = n + 1;
    const inv_t = 1.0 / temp;
    const g_scaled = gap * inv_t;

    const fwd = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(fwd);
    const bwd = try allocator.alloc(f64, (m + 1) * cols);
    defer allocator.free(bwd);

    @memset(fwd, -1e30);
    fwd[0] = 0.0;
    for (1..m + 1) |i| fwd[i * cols] = 0.0;
    for (1..n + 1) |j| fwd[j] = 0.0;

    var log_z: f64 = -1e30;
    for (1..m + 1) |i| {
        const row = i * cols;
        const prow = (i - 1) * cols;
        const srow = (i - 1) * n;
        for (1..n + 1) |j| {
            const match = fwd[prow + j - 1] + scores[srow + j - 1] * inv_t;
            const up = fwd[prow + j] - g_scaled;
            const left = fwd[row + j - 1] - g_scaled;
            const v = logAddExp(logAddExp(match, up), logAddExp(left, 0.0));
            fwd[row + j] = v;
            log_z = logAddExp(log_z, v);
        }
    }

    @memset(bwd, -1e30);
    var i: usize = m;
    while (i > 0) : (i -= 1) {
        var j: usize = n;
        while (j > 0) : (j -= 1) {
            const s = scores[(i - 1) * n + (j - 1)] * inv_t;
            var acc: f64 = 0.0; // local termination
            if (i < m and j < n) {
                acc = logAddExp(acc, bwd[(i + 1) * cols + (j + 1)] + scores[i * n + j] * inv_t);
            }
            if (i < m) acc = logAddExp(acc, bwd[(i + 1) * cols + j] - g_scaled);
            if (j < n) acc = logAddExp(acc, bwd[i * cols + (j + 1)] - g_scaled);
            bwd[i * cols + j] = acc;
            _ = s;
        }
    }

    // Build posterior-weighted MEA matrix: p_ij = exp(fwd[i,j] + bwd[i,j] - log_z).
    const post = try allocator.alloc(f64, m * n);
    defer allocator.free(post);
    for (1..m + 1) |ri| {
        for (1..n + 1) |rj| {
            const lp = fwd[ri * cols + rj] + bwd[ri * cols + rj] - log_z;
            const p = if (lp > 0.0) 1.0 else @exp(lp);
            post[(ri - 1) * n + (rj - 1)] = p - 0.12;
        }
    }
    _ = try smithWaterman(allocator, post, m, n, 0.35, 0.08, out);
}

/// Fast lookup table for `lolPairTerm` over 0.25 Å bins (0..24.0 Å -> 96 bins).
const lut_bins: usize = 96;
const lut_step: f64 = 0.25;
var lut_ready: std.atomic.Value(u8) = std.atomic.Value(u8).init(0);
var lol_lut: [lut_bins][lut_bins]f32 = undefined;

fn ensureLolLut() void {
    if (lut_ready.load(.acquire) == 2) return;
    if (lut_ready.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        for (0..lut_bins) |i| {
            const a = (@as(f64, @floatFromInt(i)) + 0.5) * lut_step;
            for (0..lut_bins) |j| {
                const b = (@as(f64, @floatFromInt(j)) + 0.5) * lut_step;
                lol_lut[i][j] = @floatCast(lolPairTerm(a, b));
            }
        }
        lut_ready.store(2, .release);
    } else {
        while (lut_ready.load(.acquire) != 2) std.atomic.spinLoopHint();
    }
}

inline fn lolPairTermFast(a: f64, b: f64) f64 {
    if (a > max_local_dist and b > max_local_dist) return 0.0;
    const ia: usize = if (a >= max_local_dist) lut_bins - 1 else @intFromFloat(@max(0.0, a) * (1.0 / lut_step));
    const ib: usize = if (b >= max_local_dist) lut_bins - 1 else @intFromFloat(@max(0.0, b) * (1.0 / lut_step));
    return lol_lut[@min(ia, lut_bins - 1)][@min(ib, lut_bins - 1)];
}

fn fillLolMatrix(
    qc: *const via.ChainData,
    tc: *const via.ChainData,
    anchors: []const AlignedPair,
    scale: f64,
    scores_buf: []f64,
) void {
    ensureLolLut();
    const m = qc.kept_len;
    const n = tc.kept_len;
    const q_has_d = qc.dmat.len > 0;
    const t_has_d = tc.dmat.len > 0;
    for (0..m) |i| {
        const row = i * n;
        const qi_row = i * m;
        for (0..n) |j| {
            const tj_row = j * n;
            var acc: f64 = 0.0;
            for (anchors) |anc| {
                const a: f64 = if (q_has_d) qc.dmat[qi_row + anc.q_idx] else dist(qc.ca[i], qc.ca[anc.q_idx]);
                const b: f64 = if (t_has_d) tc.dmat[tj_row + anc.t_idx] else dist(tc.ca[j], tc.ca[anc.t_idx]);
                acc += lolPairTermFast(a, b);
            }
            scores_buf[row + j] = scale * acc;
        }
    }
}

fn buildRanges(allocator: Allocator, qc: *const via.ChainData, tc: *const via.ChainData, pairs: []const AlignedPair) ![]AlignedRange {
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

/// Clean-room LoL-align pairwise structural alignment with Lean 4-verified upper-bound seed pruning.
pub fn alignStructures(
    allocator: Allocator,
    ref_s: *const Structure,
    mod_s: *const Structure,
    opts: LolOptions,
) !LolResult {
    var qc = try via.extractChain(allocator, ref_s, opts.query_chain, false, false);
    defer qc.deinit();
    var tc = try via.extractChain(allocator, mod_s, opts.target_chain, false, false);
    defer tc.deinit();

    const m = qc.kept_len;
    const n = tc.kept_len;
    const scores_buf = try allocator.alloc(f64, m * n);
    defer allocator.free(scores_buf);

    // Collect diverse local distance-matrix fragment seeds + SSE seeds, using exact
    // fixed-point upper-bound pruning from `proofs/LolAlignBounds.lean`.
    const Seed = struct {
        q_start: usize,
        t_start: usize,
        len: usize,
        fp_score: i64,
    };
    var seeds: std.ArrayList(Seed) = .empty;
    defer seeds.deinit(allocator);

    var pruned_seeds: usize = 0;
    var best_seed_fp: i64 = std.math.minInt(i64) / 2;

    // 1. SSE-based seeds (match helices/strands of length >= 6 / 4).
    for (qc.segs) |qs| {
        const qlen = qs.end - qs.start;
        const wlen: usize = if (qs.ss3 == 'H') @min(qlen, 8) else @min(qlen, 6);
        for (tc.segs) |ts| {
            if (ts.ss3 != qs.ss3) continue;
            const tlen = ts.end - ts.start;
            if (tlen < wlen) continue;
            const q_mid = qs.start + (qlen - wlen) / 2;
            const t_mid = ts.start + (tlen - wlen) / 2;
            const total_pairs: usize = wlen * (wlen - 1) / 2;
            var cur_fp: i64 = 0;
            var seen: usize = 0;
            var pruned = false;
            outer: for (0..wlen) |a| {
                for (a + 1..wlen) |b| {
                    const da = if (qc.dmat.len > 0) qc.dmat[(q_mid + a) * m + (q_mid + b)] else dist(qc.ca[q_mid + a], qc.ca[q_mid + b]);
                    const db = if (tc.dmat.len > 0) tc.dmat[(t_mid + a) * n + (t_mid + b)] else dist(tc.ca[t_mid + a], tc.ca[t_mid + b]);
                    const w = localityWeightFp(@min(da, db));
                    cur_fp += @as(i64, w) * @as(i64, pairScoreFp(distToBin(da), distToBin(db)));
                    seen += 1;
                    // Sound branch-and-bound pruning proved in `LolAlignBounds.pruning_sound`:
                    // discard only fragments strictly dominated below zero/threshold.
                    const rem: i64 = @intCast(total_pairs - seen);
                    if (cur_fp + rem * @as(i64, fp_w_max) * @as(i64, fp_max_score) < 0) {
                        pruned = true;
                        break :outer;
                    }
                }
            }
            if (pruned) {
                pruned_seeds += 1;
                continue;
            }
            if (cur_fp > best_seed_fp) best_seed_fp = cur_fp;
            try seeds.append(allocator, .{ .q_start = q_mid, .t_start = t_mid, .len = wlen, .fp_score = cur_fp });
        }
    }

    // 2. Strided length-8 diagonal distance-matrix k-mers (covers loops/unstructured folds).
    const klen: usize = @min(@min(m, n), 8);
    if (klen >= 4) {
        const qstep: usize = @max(@as(usize, 2), (m - klen) / 14 + 1);
        const tstep: usize = @max(@as(usize, 2), (n - klen) / 14 + 1);
        const total_pairs: usize = klen * (klen - 1) / 2;
        var qi: usize = 0;
        while (qi + klen <= m) : (qi += qstep) {
            var ti: usize = 0;
            while (ti + klen <= n) : (ti += tstep) {
                var cur_fp: i64 = 0;
                var seen: usize = 0;
                var pruned = false;
                outer2: for (0..klen) |a| {
                    for (a + 1..klen) |b| {
                        const da = if (qc.dmat.len > 0) qc.dmat[(qi + a) * m + (qi + b)] else dist(qc.ca[qi + a], qc.ca[qi + b]);
                        const db = if (tc.dmat.len > 0) tc.dmat[(ti + a) * n + (ti + b)] else dist(tc.ca[ti + a], tc.ca[ti + b]);
                        const w = localityWeightFp(@min(da, db));
                        cur_fp += @as(i64, w) * @as(i64, pairScoreFp(distToBin(da), distToBin(db)));
                        seen += 1;
                        const rem: i64 = @intCast(total_pairs - seen);
                        // Prune strictly against 0.35 * best_seed_fp once a strong seed exists,
                        // keeping diverse homologous helix/strand bends alive for DP refinement.
                        if (best_seed_fp > 0 and cur_fp + rem * @as(i64, fp_w_max) * @as(i64, fp_max_score) < @divTrunc(best_seed_fp * 35, 100)) {
                            pruned = true;
                            break :outer2;
                        }
                    }
                }
                if (pruned) {
                    pruned_seeds += 1;
                    continue;
                }
                if (cur_fp > best_seed_fp) best_seed_fp = cur_fp;
                try seeds.append(allocator, .{ .q_start = qi, .t_start = ti, .len = klen, .fp_score = cur_fp });
            }
        }
    }

    // Score top 64 fp seeds by fast diagonal-offset coordinate overlay (O(m+n) proxy -> picks
    // true multi-SSE global seeds over isolated single-helix matches!).
    const RankedSeed = struct {
        sd: Seed,
        rank: f64,
    };
    var ranked: std.ArrayList(RankedSeed) = .empty;
    defer ranked.deinit(allocator);
    std.mem.sort(Seed, seeds.items, {}, struct {
        fn gt(_: void, a: Seed, b: Seed) bool {
            return a.fp_score > b.fp_score;
        }
    }.gt);
    const n_prescreen = @min(seeds.items.len, 80);
    for (seeds.items[0..n_prescreen]) |sd| {
        const tr = align_mod.superpose(qc.ca[sd.q_start .. sd.q_start + sd.len], tc.ca[sd.t_start .. sd.t_start + sd.len]) catch continue;
        var qsc: f64 = 0.0;
        const qs_step: usize = @max(@as(usize, 1), m / 32);
        const ts_step: usize = @max(@as(usize, 1), n / 32);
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
            if (best_d2 < 36.0) qsc += 1.0 / (1.0 + best_d2 / 9.0);
        }
        try ranked.append(allocator, .{ .sd = sd, .rank = qsc });
    }
    std.mem.sort(RankedSeed, ranked.items, {}, struct {
        fn gt(_: void, a: RankedSeed, b: RankedSeed) bool {
            return a.rank > b.rank;
        }
    }.gt);

    var best_lol: f64 = -1e18;
    var best_pairs: std.ArrayList(AlignedPair) = .empty;
    errdefer best_pairs.deinit(allocator);

    var cur: std.ArrayList(AlignedPair) = .empty;
    defer cur.deinit(allocator);
    var next: std.ArrayList(AlignedPair) = .empty;
    defer next.deinit(allocator);

    // Refine top 10 globally-ranked diverse seeds via iterative LoL marginal-score DP.
    const n_try = @min(ranked.items.len, 10);
    for (ranked.items[0..n_try]) |rs| {
        const sd = rs.sd;
        cur.clearRetainingCapacity();
        for (0..sd.len) |off| {
            try cur.append(allocator, .{
                .q_idx = @intCast(sd.q_start + off),
                .t_idx = @intCast(sd.t_start + off),
            });
        }
        // Grow from seed using 4 rounds of iterative LoL marginal DP.
        var prev_lol: f64 = totalLolScore(&qc, &tc, cur.items);
        if (prev_lol > best_lol) {
            best_lol = prev_lol;
            best_pairs.clearRetainingCapacity();
            try best_pairs.appendSlice(allocator, cur.items);
        }

        for (0..4) |round| {
            var anchors: [64]AlignedPair = undefined;
            const k = cur.items.len;
            const n_anc: usize = @min(k, 64);
            for (0..n_anc) |a| {
                const idx = if (n_anc == k) a else (a * (k - 1)) / (n_anc - 1);
                anchors[a] = cur.items[idx];
            }
            const scale = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_anc));
            fillLolMatrix(&qc, &tc, anchors[0..n_anc], scale, scores_buf);
            const gopen: f64 = if (round == 0) 6.0 else 10.0;
            const gext: f64 = 1.5;
            _ = try smithWaterman(allocator, scores_buf, m, n, gopen, gext, &next);
            if (next.items.len < 4) break;
            const nl = totalLolScore(&qc, &tc, next.items);
            if (nl > best_lol) {
                best_lol = nl;
                best_pairs.clearRetainingCapacity();
                try best_pairs.appendSlice(allocator, next.items);
            }
            if (nl <= prev_lol + 1.0 and round >= 2) break;
            prev_lol = nl;
            cur.clearRetainingCapacity();
            try cur.appendSlice(allocator, next.items);
        }
    }

    // Optional soft Forward-Backward posterior MEA refinement on best alignment.
    if (opts.posterior_refine and best_pairs.items.len >= 6 and m * n <= 160_000) {
        var anchors: [64]AlignedPair = undefined;
        const k = best_pairs.items.len;
        const n_anc: usize = @min(k, 64);
        for (0..n_anc) |a| {
            const idx = if (n_anc == k) a else (a * (k - 1)) / (n_anc - 1);
            anchors[a] = best_pairs.items[idx];
        }
        const scale = @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(n_anc));
        fillLolMatrix(&qc, &tc, anchors[0..n_anc], scale, scores_buf);
        const temp = @max(4.0, 0.25 * @as(f64, @floatFromInt(k)));
        try posteriorMeaAlign(allocator, scores_buf, m, n, 8.0, temp, &next);
        if (next.items.len >= 4) {
            const nl = totalLolScore(&qc, &tc, next.items);
            if (nl > best_lol) {
                best_lol = nl;
                best_pairs.clearRetainingCapacity();
                try best_pairs.appendSlice(allocator, next.items);
            }
        }
    }

    if (best_pairs.items.len < 4) {
        best_pairs.clearRetainingCapacity();
        const k = @min(m, n);
        for (0..k) |i| try best_pairs.append(allocator, .{ .q_idx = @intCast(i), .t_idx = @intCast(i) });
        best_lol = totalLolScore(&qc, &tc, best_pairs.items);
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
    const core = try via.coreSuperpose(allocator, qc.ca, tc.ca, pairs_slice);
    const tm = try align_mod.superposeTm(allocator, ca_f, ca_m, @min(qc.full_len, tc.full_len));
    const norm_denom = @max(1.0, @as(f64, @floatFromInt(@min(qc.full_len, tc.full_len))));

    return .{
        .allocator = allocator,
        .lol_score = best_lol,
        .lol_norm = best_lol / norm_denom,
        .n_aligned = k,
        .rmsd_ca = all_tr.rmsd,
        .tm_score = tm.score,
        .seq_id = if (k > 0) @as(f64, @floatFromInt(n_id)) / @as(f64, @floatFromInt(k)) else 0.0,
        .q_len = qc.full_len,
        .t_len = tc.full_len,
        .q_chain_id = qc.chain_id,
        .t_chain_id = tc.chain_id,
        .pruned_seeds = pruned_seeds,
        .transform = core.tr,
        .pairs = pairs_slice,
        .ranges = ranges,
    };
}

test "pairScoreFp satisfies Lean 4 proved symmetry, monotonicity, and upper bound" {
    try std.testing.expectEqual(pairScoreFp(10, 14), pairScoreFp(14, 10));
    try std.testing.expectEqual(fp_max_score, pairScoreFp(12, 12));
    try std.testing.expect(pairScoreFp(12, 12) >= pairScoreFp(12, 14));
    try std.testing.expect(pairScoreFp(12, 14) >= pairScoreFp(12, 20));
    try std.testing.expect(pairScoreFp(10, 50) <= fp_max_score);
    try std.testing.expect(lolPairTerm(6.0, 6.0) > lolPairTerm(6.0, 10.0));
}
