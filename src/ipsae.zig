//! Standalone clean-room pure-Zig `ipSAE` (v4, 2026) and `ipSAE2` (incl. ligand mode)
//! confidence scorer for AlphaFold2/ColabFold, AlphaFold3, and Boltz-1/2 outputs.
//!
//! References:
//! - Dunbrack (2025, 2026) *bioRxiv*, `DunbrackLab/IPSAE` (`ipsae.py` v4, Jan 2026, MIT):
//!   `ipSAE` (`d0res`), `ipSAE_d0dom`, `ipSAE_d0chn`, `ipTM_d0chn`, `pDockQ`, `pDockQ2`, `LIS`.
//! - `DunbrackLab/IPSAE2` (`src/ipsae/scores.py`, MIT):
//!   directional entity-type scoring (`prot > nuc > lig > ion`), `protein_min_d0 = 2.0`,
//!   and ligand/ion mode with **fixed `d0 = 2.0 Å` and NO PAE cutoff**.
//! - pDockQ: Bryant, Pozatti & Elofsson (2022), *Nature Communications* 13:1265.
//! - pDockQ2: Zhu, Shenoy, Kundrotas & Elofsson (2023), *Bioinformatics* 39(7):btad424.
//! - LIS: Kim et al. (2024), *bioRxiv* 10.1101/2024.02.19.580970.
//!
//! Formal properties (`ptmFunc`/`ipSAE` in `[0, 1]`, `d0(L)` monotonicity, and PAE
//! cutoff monotonicity) are proved in pure Lean 4 in `proofs/UsAlignIpsaeBounds.lean`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const structure_mod = @import("structure.zig");
const usalign_mod = @import("usalign.zig");
const Structure = structure_mod.Structure;

pub const default_pae_cutoff: f64 = 10.0;
pub const default_dist_cutoff: f64 = 15.0;
pub const default_contact_cutoff: f64 = 5.0;
pub const default_ligand_d0: f64 = 2.0;

pub const EntityType = enum(u8) {
    prot = 0,
    nuc = 1,
    lig = 2,
    ion = 3,

    pub fn label(self: EntityType) []const u8 {
        return switch (self) {
            .prot => "prot",
            .nuc => "nuc",
            .lig => "lig",
            .ion => "ion",
        };
    }

    pub fn isPolymer(self: EntityType) bool {
        return self == .prot or self == .nuc;
    }
};

pub const Options = struct {
    pae_cutoff: f64 = default_pae_cutoff,
    dist_cutoff: f64 = default_dist_cutoff,
    contact_cutoff: f64 = default_contact_cutoff,
    ligand_d0: f64 = default_ligand_d0,
    protein_min_d0_v2: f64 = 2.0,
    all_pairs: bool = true,
};

// ============================================================================
// Core Dunbrack formulas (exact double-precision)
// ============================================================================

/// Exact `DunbrackLab/IPSAE` v4 `calc_d0(L, pair_type)` (`min=1.0` protein, `2.0` nucleic).
pub inline fn calcD0V4(L_u: usize, is_nucleic_pair: bool) f64 {
    const min_val: f64 = if (is_nucleic_pair) 2.0 else 1.0;
    if (L_u > 27) {
        const L: f64 = @floatFromInt(L_u);
        return @max(min_val, 1.24 * std.math.cbrt(L - 15.0) - 1.8);
    }
    return @max(min_val, 1.0);
}

/// Exact `DunbrackLab/IPSAE` v4 `calc_d0_array(L, pair_type)` (Jan 3, 2026: `min=1.00`).
pub inline fn calcD0ResV4(L_u: usize, is_nucleic_pair: bool) f64 {
    const min_val: f64 = if (is_nucleic_pair) 2.0 else 1.0;
    const L: f64 = @floatFromInt(@max(L_u, 26));
    return @max(min_val, 1.24 * std.math.cbrt(L - 15.0) - 1.8);
}

/// Exact `DunbrackLab/IPSAE2` `protein_d0(n, minimum=2.0)`.
pub inline fn calcD0V2Protein(n: usize, min_val: f64) f64 {
    if (n < 1) return min_val;
    return @max(min_val, 1.24 * std.math.cbrt(@as(f64, @floatFromInt(n)) - 15.0) - 1.8);
}

pub inline fn ptmFunc(x: f64, d0: f64) f64 {
    const r = x / d0;
    return 1.0 / (1.0 + r * r);
}

// ============================================================================
// Result structs
// ============================================================================

/// Dunbrack v4 polymer-polymer pair metrics (exact `ipsae.py` Jan 2026 conventions).
pub const V4PairMetrics = struct {
    chain_a: u32,
    chain_b: u32,
    chain_a_name: []const u8 = "",
    chain_b_name: []const u8 = "",
    is_nucleic_pair: bool,
    ipsae: f64, // max(ab, ba) d0res
    ipsae_ab: f64,
    ipsae_ba: f64,
    ipsae_d0dom: f64,
    ipsae_d0chn: f64,
    iptm_d0chn: f64,
    pdockq: f64,
    pdockq2: f64,
    lis: f64, // mean of AB and BA LIS
    lis_max: f64,
    nres1: u32,
    nres2: u32,
    n0chn: u32,
    n0dom: u32,
    n0res: u32,
    d0res: f64,
    valid_pairs: u32,
    dist_valid_pairs: u32,
};

/// Dunbrack v2 (`ipSAE2`) pair metrics supporting `prot`, `nuc`, `lig`, and `ion`.
pub const V2PairMetrics = struct {
    chain1: u32,
    chain2: u32,
    chain1_name: []const u8 = "",
    chain2_name: []const u8 = "",
    type1: EntityType,
    type2: EntityType,
    ipsae: f64, // directional (1->2) for mixed types, max(1->2, 2->1) for same type
    ipsae12: f64,
    ipsae21: f64,
    source_is_12: bool,
    ipae12: ?f64,
    ipae21: ?f64,
    n0_12: u32,
    n0_21: u32,
    d0_12: f64,
    d0_21: f64,
    cutoff12_applied: bool,
    cutoff21_applied: bool,
    in_contact: bool,
};

pub const IpsaeResult = struct {
    allocator: Allocator,
    n_tokens: usize = 0,
    pae_dim: usize = 0,
    /// Global maxima across polymer pairs (v4)
    ipsae: f64 = 0.0,
    ipsae_d0dom: f64 = 0.0,
    ipsae_d0chn: f64 = 0.0,
    iptm_d0chn: f64 = 0.0,
    pdockq: f64 = 0.0,
    pdockq2: f64 = 0.0,
    lis: f64 = 0.0,
    /// Global maximum ligand/ion `ipSAE2` (if any non-polymer pairs exist)
    ipsae2_ligand_max: ?f64 = null,
    /// Global maximum `ipSAE2` across all scored entity pairs
    ipsae2_max: f64 = 0.0,
    v4_pairs: []V4PairMetrics = &.{},
    v2_pairs: []V2PairMetrics = &.{},

    pub fn deinit(self: *IpsaeResult) void {
        for (self.v4_pairs) |pm| {
            if (pm.chain_a_name.len > 0) self.allocator.free(pm.chain_a_name);
            if (pm.chain_b_name.len > 0) self.allocator.free(pm.chain_b_name);
        }
        if (self.v4_pairs.len > 0) self.allocator.free(self.v4_pairs);
        for (self.v2_pairs) |pm| {
            if (pm.chain1_name.len > 0) self.allocator.free(pm.chain1_name);
            if (pm.chain2_name.len > 0) self.allocator.free(pm.chain2_name);
        }
        if (self.v2_pairs.len > 0) self.allocator.free(self.v2_pairs);
        self.* = undefined;
    }
};

// ============================================================================
// Core scorers operating on token arrays
// ============================================================================

pub const TokenInput = struct {
    pae: []const f64, // [T * T] row-major in Angstroms
    coords: []const [3]f64, // [T] representative coords (CB/CA/C3'/heavy)
    plddt: []const f64, // [T] in [0, 100] (auto-scaled if all <= 1.05)
    chain_ids: []const u32, // [T] integer chain ID
    chain_names: []const []const u8 = &.{}, // optional display names indexed by unique chain order
    res_keys: []const i32 = &.{}, // optional residue seq_id for unique residue counting in v4
    entity_types: []const EntityType, // [T] prot / nuc / lig / ion
};

pub fn computeTokens(
    allocator: Allocator,
    tok: TokenInput,
    opts: Options,
) !IpsaeResult {
    const T = tok.chain_ids.len;
    if (T == 0 or tok.pae.len < T * T or tok.coords.len < T or tok.plddt.len < T or tok.entity_types.len < T) {
        return error.InvalidInputDimensions;
    }

    var max_pl: f64 = 0.0;
    for (tok.plddt[0..T]) |v| {
        if (std.math.isFinite(v) and v > max_pl) max_pl = v;
    }
    const pl_scale: f64 = if (max_pl > 0.0 and max_pl <= 1.05) 100.0 else 1.0;

    // Collect unique chains in first-appearance order.
    var uniq_chains: std.ArrayList(u32) = .empty;
    defer uniq_chains.deinit(allocator);
    var chain_type: std.ArrayList(EntityType) = .empty;
    defer chain_type.deinit(allocator);
    var chain_name: std.ArrayList([]const u8) = .empty;
    defer chain_name.deinit(allocator);

    const token_ci = try allocator.alloc(usize, T);
    defer allocator.free(token_ci);

    for (0..T) |i| {
        const cid = tok.chain_ids[i];
        var found: ?usize = null;
        for (uniq_chains.items, 0..) |uc, ui| {
            if (uc == cid) {
                found = ui;
                break;
            }
        }
        if (found) |ui| {
            token_ci[i] = ui;
            // Higher priority polymer type wins if mixed within a chain (matches `ipsae.py`).
            const et = tok.entity_types[i];
            if (et == .nuc and chain_type.items[ui] == .prot) {
                chain_type.items[ui] = .nuc;
            } else if (@backingInt(et) < @backingInt(chain_type.items[ui])) {
                chain_type.items[ui] = et;
            }
        } else {
            const ui = uniq_chains.items.len;
            try uniq_chains.append(allocator, cid);
            try chain_type.append(allocator, tok.entity_types[i]);
            const nm = if (tok.chain_names.len > i) tok.chain_names[i] else "";
            try chain_name.append(allocator, nm);
            token_ci[i] = ui;
        }
    }

    const C = uniq_chains.items.len;
    if (C < 2) return .{ .allocator = allocator, .n_tokens = T, .pae_dim = T };

    // Build per-chain token index lists.
    const chain_toks = try allocator.alloc(std.ArrayList(usize), C);
    defer {
        for (chain_toks) |*lst| lst.deinit(allocator);
        allocator.free(chain_toks);
    }
    for (chain_toks) |*lst| lst.* = .empty;
    for (0..T) |i| {
        try chain_toks[token_ci[i]].append(allocator, i);
    }

    // ------------------------------------------------------------------------
    // Part A: Classic Dunbrack v4 (polymer-polymer pairs only)
    // ------------------------------------------------------------------------
    var v4_list: std.ArrayList(V4PairMetrics) = .empty;
    errdefer {
        for (v4_list.items) |pm| {
            if (pm.chain_a_name.len > 0) allocator.free(pm.chain_a_name);
            if (pm.chain_b_name.len > 0) allocator.free(pm.chain_b_name);
        }
        v4_list.deinit(allocator);
    }

    const seen_i = try allocator.alloc(bool, T);
    defer allocator.free(seen_i);
    const seen_j = try allocator.alloc(bool, T);
    defer allocator.free(seen_j);
    const pdq_seen = try allocator.alloc(bool, T);
    defer allocator.free(pdq_seen);

    const dist_cut_sq = opts.dist_cutoff * opts.dist_cutoff;
    const pdq_cut_sq = 64.0;

    var res = IpsaeResult{
        .allocator = allocator,
        .n_tokens = T,
        .pae_dim = T,
    };

    for (0..C) |a| {
        if (!chain_type.items[a].isPolymer()) continue;
        for (a + 1..C) |b| {
            if (!chain_type.items[b].isPolymer()) continue;
            const is_nuc_pair = (chain_type.items[a] == .nuc) or (chain_type.items[b] == .nuc);

            const ab = computeV4Dir(
                chain_toks[a].items,
                chain_toks[b].items,
                is_nuc_pair,
                tok,
                T,
                opts.pae_cutoff,
                dist_cut_sq,
                pdq_cut_sq,
                pl_scale,
                seen_i,
                seen_j,
                pdq_seen,
            );
            const ba = computeV4Dir(
                chain_toks[b].items,
                chain_toks[a].items,
                is_nuc_pair,
                tok,
                T,
                opts.pae_cutoff,
                dist_cut_sq,
                pdq_cut_sq,
                pl_scale,
                seen_i,
                seen_j,
                pdq_seen,
            );

            const ab_wins = ab.ipsae_d0res >= ba.ipsae_d0res;
            const ca_name = if (chain_name.items[a].len > 0) try allocator.dupe(u8, chain_name.items[a]) else "";
            errdefer if (ca_name.len > 0) allocator.free(ca_name);
            const cb_name = if (chain_name.items[b].len > 0) try allocator.dupe(u8, chain_name.items[b]) else "";
            errdefer if (cb_name.len > 0) allocator.free(cb_name);

            const pm = V4PairMetrics{
                .chain_a = uniq_chains.items[a],
                .chain_b = uniq_chains.items[b],
                .chain_a_name = ca_name,
                .chain_b_name = cb_name,
                .is_nucleic_pair = is_nuc_pair,
                .ipsae = @max(ab.ipsae_d0res, ba.ipsae_d0res),
                .ipsae_ab = ab.ipsae_d0res,
                .ipsae_ba = ba.ipsae_d0res,
                .ipsae_d0dom = @max(ab.ipsae_d0dom, ba.ipsae_d0dom),
                .ipsae_d0chn = @max(ab.ipsae_d0chn, ba.ipsae_d0chn),
                .iptm_d0chn = @max(ab.iptm_d0chn, ba.iptm_d0chn),
                .pdockq = @max(ab.pdockq, ba.pdockq),
                .pdockq2 = @max(ab.pdockq2, ba.pdockq2),
                .lis = 0.5 * (ab.lis + ba.lis),
                .lis_max = @max(ab.lis, ba.lis),
                .nres1 = @intCast(chain_toks[a].items.len),
                .nres2 = @intCast(chain_toks[b].items.len),
                .n0chn = @intCast(chain_toks[a].items.len + chain_toks[b].items.len),
                .n0dom = if (ab.ipsae_d0dom >= ba.ipsae_d0dom) ab.n0dom else ba.n0dom,
                .n0res = if (ab_wins) ab.n0res else ba.n0res,
                .d0res = if (ab_wins) ab.d0res else ba.d0res,
                .valid_pairs = ab.valid_pairs + ba.valid_pairs,
                .dist_valid_pairs = ab.dist_valid_pairs + ba.dist_valid_pairs,
            };
            try v4_list.append(allocator, pm);

            if (pm.ipsae > res.ipsae) res.ipsae = pm.ipsae;
            if (pm.ipsae_d0dom > res.ipsae_d0dom) res.ipsae_d0dom = pm.ipsae_d0dom;
            if (pm.ipsae_d0chn > res.ipsae_d0chn) res.ipsae_d0chn = pm.ipsae_d0chn;
            if (pm.iptm_d0chn > res.iptm_d0chn) res.iptm_d0chn = pm.iptm_d0chn;
            if (pm.pdockq > res.pdockq) res.pdockq = pm.pdockq;
            if (pm.pdockq2 > res.pdockq2) res.pdockq2 = pm.pdockq2;
            if (pm.lis > res.lis) res.lis = pm.lis;
        }
    }

    // ------------------------------------------------------------------------
    // Part B: Dunbrack v2 (`ipSAE2`, incl. ligand/ion mode: fixed d0=2.0, no PAE cutoff)
    // ------------------------------------------------------------------------
    // Sort unique chain indices by TYPE_ORDER: prot(0) < nuc(1) < lig(2) < ion(3).
    const order = try allocator.alloc(usize, C);
    defer allocator.free(order);
    for (0..C) |i| order[i] = i;
    std.mem.sort(usize, order, chain_type.items, struct {
        fn lt(ctypes: []const EntityType, i: usize, j: usize) bool {
            const ti = @backingInt(ctypes[i]);
            const tj = @backingInt(ctypes[j]);
            if (ti != tj) return ti < tj;
            return i < j;
        }
    }.lt);

    var v2_list: std.ArrayList(V2PairMetrics) = .empty;
    errdefer {
        for (v2_list.items) |pm| {
            if (pm.chain1_name.len > 0) allocator.free(pm.chain1_name);
            if (pm.chain2_name.len > 0) allocator.free(pm.chain2_name);
        }
        v2_list.deinit(allocator);
    }

    const contact_cut_sq = opts.contact_cutoff * opts.contact_cutoff;
    for (0..C) |oi| {
        const c1 = order[oi];
        const t1 = chain_type.items[c1];
        for (oi + 1..C) |oj| {
            const c2 = order[oj];
            const t2 = chain_type.items[c2];
            // Matches IPSAE2: skip ion-ion pairs.
            if (t1 == .ion and t2 == .ion) continue;

            const in_contact = checkTokenContact(tok.coords, chain_toks[c1].items, chain_toks[c2].items, contact_cut_sq);
            if (!in_contact and !opts.all_pairs) continue;

            const d12 = computeV2Dir(chain_toks[c1].items, chain_toks[c2].items, tok, T, opts);
            const d21 = computeV2Dir(chain_toks[c2].items, chain_toks[c1].items, tok, T, opts);

            // Same-type pairs take max(1->2, 2->1); mixed pairs take directional 1->2
            // (aligning on the higher-ranked entity type).
            var score = d12.score;
            var src_12 = true;
            if (t1 == t2 and d21.score > d12.score) {
                score = d21.score;
                src_12 = false;
            }

            const c1_name = if (chain_name.items[c1].len > 0) try allocator.dupe(u8, chain_name.items[c1]) else "";
            errdefer if (c1_name.len > 0) allocator.free(c1_name);
            const c2_name = if (chain_name.items[c2].len > 0) try allocator.dupe(u8, chain_name.items[c2]) else "";
            errdefer if (c2_name.len > 0) allocator.free(c2_name);

            try v2_list.append(allocator, .{
                .chain1 = uniq_chains.items[c1],
                .chain2 = uniq_chains.items[c2],
                .chain1_name = c1_name,
                .chain2_name = c2_name,
                .type1 = t1,
                .type2 = t2,
                .ipsae = score,
                .ipsae12 = d12.score,
                .ipsae21 = d21.score,
                .source_is_12 = src_12,
                .ipae12 = d12.ipae,
                .ipae21 = d21.ipae,
                .n0_12 = d12.n0,
                .n0_21 = d21.n0,
                .d0_12 = d12.d0,
                .d0_21 = d21.d0,
                .cutoff12_applied = t2.isPolymer(),
                .cutoff21_applied = t1.isPolymer(),
                .in_contact = in_contact,
            });

            if (score > res.ipsae2_max) res.ipsae2_max = score;
            if (t1 == .lig or t2 == .lig or t1 == .ion or t2 == .ion) {
                if (res.ipsae2_ligand_max == null or score > res.ipsae2_ligand_max.?) {
                    res.ipsae2_ligand_max = score;
                }
            }
        }
    }

    res.v4_pairs = try v4_list.toOwnedSlice(allocator);
    res.v2_pairs = try v2_list.toOwnedSlice(allocator);
    return res;
}

const V4DirStats = struct {
    iptm_d0chn: f64 = 0.0,
    ipsae_d0chn: f64 = 0.0,
    ipsae_d0dom: f64 = 0.0,
    ipsae_d0res: f64 = 0.0,
    n0dom: u32 = 0,
    n0res: u32 = 0,
    d0res: f64 = 1.0,
    pdockq: f64 = 0.0,
    pdockq2: f64 = 0.0,
    lis: f64 = 0.0,
    valid_pairs: u32 = 0,
    dist_valid_pairs: u32 = 0,
};

fn computeV4Dir(
    idx_a: []const usize,
    idx_b: []const usize,
    is_nuc_pair: bool,
    tok: TokenInput,
    T: usize,
    pae_cut: f64,
    dist_cut_sq: f64,
    pdq_cut_sq: f64,
    pl_scale: f64,
    seen_i: []bool,
    seen_j: []bool,
    pdq_seen: []bool,
) V4DirStats {
    var out: V4DirStats = .{};
    const n0_chn = idx_a.len + idx_b.len;
    const d0_chn = calcD0V4(n0_chn, is_nuc_pair);

    for (idx_a) |ti| {
        seen_i[ti] = false;
        pdq_seen[ti] = false;
    }
    for (idx_b) |tj| {
        seen_j[tj] = false;
        pdq_seen[tj] = false;
    }

    var pdq_pairs: usize = 0;
    var pdq2_sum: f64 = 0.0;
    var lis_sum: f64 = 0.0;
    var lis_cnt: usize = 0;
    var max_iptm_chn: f64 = 0.0;
    var max_ipsae_chn: f64 = 0.0;

    // Pass 1: pDockQ, pDockQ2, LIS, ipTM_d0chn, ipSAE_d0chn, and n0dom sets.
    for (idx_a) |ti| {
        const ci = tok.coords[ti];
        const row = ti * T;
        var sum_all: f64 = 0.0;
        var cnt_all: usize = 0;
        var sum_cut: f64 = 0.0;
        var cnt_cut: usize = 0;

        for (idx_b) |tj| {
            const pval = tok.pae[row + tj];
            if (!std.math.isFinite(pval)) continue;

            if (pval < 12.0) {
                lis_sum += (12.0 - pval) / 12.0;
                lis_cnt += 1;
            }

            const cj = tok.coords[tj];
            const dx = ci[0] - cj[0];
            const dy = ci[1] - cj[1];
            const dz = ci[2] - cj[2];
            const d2 = dx * dx + dy * dy + dz * dz;

            if (d2 <= pdq_cut_sq) {
                pdq_pairs += 1;
                pdq_seen[ti] = true;
                pdq_seen[tj] = true;
                pdq2_sum += ptmFunc(pval, 10.0);
            }

            const tm_chn = ptmFunc(pval, d0_chn);
            sum_all += tm_chn;
            cnt_all += 1;

            if (pval < pae_cut) {
                sum_cut += tm_chn;
                cnt_cut += 1;
                out.valid_pairs += 1;
                seen_i[ti] = true;
                seen_j[tj] = true;
                if (d2 < dist_cut_sq) out.dist_valid_pairs += 1;
            }
        }

        if (cnt_all > 0) {
            const v = sum_all / @as(f64, @floatFromInt(cnt_all));
            if (v > max_iptm_chn) max_iptm_chn = v;
        }
        if (cnt_cut > 0) {
            const v = sum_cut / @as(f64, @floatFromInt(cnt_cut));
            if (v > max_ipsae_chn) max_ipsae_chn = v;
        }
    }

    out.iptm_d0chn = max_iptm_chn;
    out.ipsae_d0chn = max_ipsae_chn;
    out.lis = if (lis_cnt > 0) lis_sum / @as(f64, @floatFromInt(lis_cnt)) else 0.0;

    if (pdq_pairs > 0) {
        var pl_sum: f64 = 0.0;
        var pl_cnt: usize = 0;
        for (idx_a) |ti| {
            if (pdq_seen[ti]) {
                pl_sum += tok.plddt[ti] * pl_scale;
                pl_cnt += 1;
            }
        }
        for (idx_b) |tj| {
            if (pdq_seen[tj]) {
                pl_sum += tok.plddt[tj] * pl_scale;
                pl_cnt += 1;
            }
        }
        const mean_pl = pl_sum / @as(f64, @floatFromInt(@max(pl_cnt, 1)));
        const x1 = mean_pl * @log10(@as(f64, @floatFromInt(pdq_pairs)));
        out.pdockq = 0.724 / (1.0 + @exp(-0.052 * (x1 - 152.611))) + 0.018;

        const mean_ptm = pdq2_sum / @as(f64, @floatFromInt(pdq_pairs));
        const x2 = mean_pl * mean_ptm;
        out.pdockq2 = 1.31 / (1.0 + @exp(-0.075 * (x2 - 84.733))) + 0.005;
    }

    // Pass 2: n0dom, ipSAE_d0dom, and ipSAE (d0res).
    var n_dom1: usize = 0;
    var n_dom2: usize = 0;
    for (idx_a) |ti| if (seen_i[ti]) {
        n_dom1 += 1;
    };
    for (idx_b) |tj| if (seen_j[tj]) {
        n_dom2 += 1;
    };
    const n0_dom = n_dom1 + n_dom2;
    const d0_dom = calcD0V4(n0_dom, is_nuc_pair);
    out.n0dom = @intCast(n0_dom);

    var max_ipsae_dom: f64 = 0.0;
    var max_ipsae_res: f64 = 0.0;
    var best_n0res: usize = 0;
    var best_d0res: f64 = calcD0ResV4(0, is_nuc_pair);

    for (idx_a) |ti| {
        const row = ti * T;
        var n0_res_i: usize = 0;
        var sum_dom: f64 = 0.0;
        for (idx_b) |tj| {
            const pval = tok.pae[row + tj];
            if (!std.math.isFinite(pval)) continue;
            if (pval < pae_cut) {
                n0_res_i += 1;
                sum_dom += ptmFunc(pval, d0_dom);
            }
        }
        if (n0_res_i == 0) continue;

        const v_dom = sum_dom / @as(f64, @floatFromInt(n0_res_i));
        if (v_dom > max_ipsae_dom) max_ipsae_dom = v_dom;

        const d0_res_i = calcD0ResV4(n0_res_i, is_nuc_pair);
        var sum_res: f64 = 0.0;
        for (idx_b) |tj| {
            const pval = tok.pae[row + tj];
            if (!std.math.isFinite(pval)) continue;
            if (pval < pae_cut) {
                sum_res += ptmFunc(pval, d0_res_i);
            }
        }
        const v_res = sum_res / @as(f64, @floatFromInt(n0_res_i));
        if (v_res > max_ipsae_res) {
            max_ipsae_res = v_res;
            best_n0res = n0_res_i;
            best_d0res = d0_res_i;
        }
    }

    out.ipsae_d0dom = max_ipsae_dom;
    out.ipsae_d0res = max_ipsae_res;
    out.n0res = @intCast(best_n0res);
    out.d0res = best_d0res;
    return out;
}

const V2DirStats = struct {
    score: f64 = 0.0,
    ipae: ?f64 = null,
    n0: u32 = 0,
    d0: f64 = 2.0,
};

/// Exact `DunbrackLab/IPSAE2` `score_direction`:
/// - When scored chain contains any `prot` or `nuc`: apply `pae <= pae_cutoff`.
/// - When scored chain is `lig` or `ion` only: **NO PAE cutoff**, fixed `d0 = 2.0 Å`.
/// - When scored chain contains `prot`: `d0 = max(protein_min_d0_v2, 1.24 * cbrt(n_prot - 15) - 1.8)`.
/// - Otherwise (`nuc` / `lig` / `ion`): fixed `d0 = ligand_d0` (2.0 Å).
fn computeV2Dir(
    aligned_idx: []const usize,
    scored_idx: []const usize,
    tok: TokenInput,
    T: usize,
    opts: Options,
) V2DirStats {
    if (aligned_idx.len == 0 or scored_idx.len == 0) return .{};

    var use_cutoff = false;
    var has_protein = false;
    for (scored_idx) |tj| {
        const et = tok.entity_types[tj];
        if (et == .prot) {
            use_cutoff = true;
            has_protein = true;
        } else if (et == .nuc) {
            use_cutoff = true;
        }
    }

    var best: V2DirStats = .{
        .score = -1.0,
        .d0 = opts.ligand_d0,
    };

    for (aligned_idx) |ti| {
        const row = ti * T;
        var count: usize = 0;
        var prot_count: usize = 0;
        var pae_sum: f64 = 0.0;

        for (scored_idx) |tj| {
            const pval = tok.pae[row + tj];
            if (!std.math.isFinite(pval)) {
                if (use_cutoff) continue;
                // Non-finite ligand/ion PAE invalidates this reference frame.
                count = 0;
                break;
            }
            if (!use_cutoff or pval <= opts.pae_cutoff) {
                count += 1;
                if (tok.entity_types[tj] == .prot) prot_count += 1;
                pae_sum += pval;
            }
        }

        const d0 = if (has_protein)
            calcD0V2Protein(prot_count, opts.protein_min_d0_v2)
        else
            opts.ligand_d0;

        var score: f64 = 0.0;
        var ipae: ?f64 = null;
        if (count > 0) {
            var ptm_sum: f64 = 0.0;
            for (scored_idx) |tj| {
                const pval = tok.pae[row + tj];
                if (!std.math.isFinite(pval)) continue;
                if (!use_cutoff or pval <= opts.pae_cutoff) {
                    ptm_sum += ptmFunc(pval, d0);
                }
            }
            score = ptm_sum / @as(f64, @floatFromInt(count));
            ipae = pae_sum / @as(f64, @floatFromInt(count));
        }

        if (score > best.score) {
            best = .{
                .score = score,
                .ipae = ipae,
                .n0 = @intCast(count),
                .d0 = d0,
            };
        }
    }

    if (best.score < 0.0) best.score = 0.0;
    return best;
}

fn checkTokenContact(coords: []const [3]f64, idx_a: []const usize, idx_b: []const usize, cut_sq: f64) bool {
    for (idx_a) |i| {
        const a = coords[i];
        for (idx_b) |j| {
            const b = coords[j];
            const dx = a[0] - b[0];
            const dy = a[1] - b[1];
            const dz = a[2] - b[2];
            if (dx * dx + dy * dy + dz * dz <= cut_sq) return true;
        }
    }
    return false;
}

// ============================================================================
// Structure Token Extraction
// ============================================================================

fn isWaterCompId(comp: []const u8) bool {
    return std.mem.eql(u8, comp, "HOH") or std.mem.eql(u8, comp, "WAT") or
        std.mem.eql(u8, comp, "DOD") or std.mem.eql(u8, comp, "H2O");
}

fn isCommonIonCompId(comp: []const u8) bool {
    const ions = [_][]const u8{
        "MG", "ZN", "CA", "MN", "FE", "FE2", "CU", "CU1", "NI", "CO",
        "NA", "K",  "CL", "BR", "I",  "F",   "CD", "HG",  "PB", "BA",
        "SR", "CS", "RB", "LI", "AL", "AG",  "AU", "PT",  "CR", "MO",
    };
    for (ions) |ion| {
        if (std.mem.eql(u8, comp, ion)) return true;
    }
    return false;
}

fn findAtomInRes(s: *const Structure, r: usize, name: []const u8) ?u32 {
    for (s.res_atom_start[r]..s.res_atom_end[r]) |ai| {
        if (std.mem.eql(u8, s.atomName(ai), name)) return @intCast(ai);
    }
    return null;
}

pub const ExtractedTokens = struct {
    allocator: Allocator,
    coords: [][3]f64,
    plddt: []f64,
    chain_ids: []u32,
    chain_names: [][]const u8,
    entity_types: []EntityType,

    pub fn deinit(self: *ExtractedTokens) void {
        self.allocator.free(self.coords);
        self.allocator.free(self.plddt);
        self.allocator.free(self.chain_ids);
        self.allocator.free(self.chain_names);
        self.allocator.free(self.entity_types);
        self.* = undefined;
    }
};

pub const TokenizeMode = enum {
    /// Polymer residues = 1 token; ligand/ion heavy atoms = 1 token each (AF3 / Boltz-2 standard).
    atom_ligand,
    /// All non-water residues = 1 token each.
    residue_all,
    /// Polymer residues only (skip ligands/ions).
    polymer_only,
};

pub fn extractTokensFromStructure(
    allocator: Allocator,
    s: *const Structure,
    mode: TokenizeMode,
) !ExtractedTokens {
    var coords: std.ArrayList([3]f64) = .empty;
    errdefer coords.deinit(allocator);
    var plddt: std.ArrayList(f64) = .empty;
    errdefer plddt.deinit(allocator);
    var chain_ids: std.ArrayList(u32) = .empty;
    errdefer chain_ids.deinit(allocator);
    var chain_names: std.ArrayList([]const u8) = .empty;
    errdefer chain_names.deinit(allocator);
    var entity_types: std.ArrayList(EntityType) = .empty;
    errdefer entity_types.deinit(allocator);

    for (0..s.residueCount()) |r| {
        const comp = s.resCompId(r);
        if (isWaterCompId(comp)) continue;
        const ci = s.res_chain[r];
        const cname = s.str(s.chain_id[ci]);

        const is_rna = usalign_mod.isRnaCompId(comp);
        const is_dna = usalign_mod.isDnaCompId(comp);
        const is_prot = !s.res_is_hetatm[r] and s.res_is_protein[r];

        if (is_prot) {
            const rep = if (s.res_cb[r] != Structure.null_atom)
                s.res_cb[r]
            else if (s.res_ca[r] != Structure.null_atom)
                s.res_ca[r]
            else
                s.res_atom_start[r];
            try coords.append(allocator, s.atomPos(rep));
            try plddt.append(allocator, s.bfactor[rep]);
            try chain_ids.append(allocator, ci);
            try chain_names.append(allocator, cname);
            try entity_types.append(allocator, .prot);
        } else if (is_rna or is_dna) {
            const rep = findAtomInRes(s, r, "C3'") orelse findAtomInRes(s, r, "P") orelse s.res_atom_start[r];
            try coords.append(allocator, s.atomPos(rep));
            try plddt.append(allocator, s.bfactor[rep]);
            try chain_ids.append(allocator, ci);
            try chain_names.append(allocator, cname);
            try entity_types.append(allocator, .nuc);
        } else {
            if (mode == .polymer_only) continue;
            const n_res_atoms = s.res_atom_end[r] - s.res_atom_start[r];
            const et: EntityType = if (isCommonIonCompId(comp) or n_res_atoms == 1) .ion else .lig;
            if (mode == .residue_all) {
                const rep = s.res_atom_start[r];
                try coords.append(allocator, s.atomPos(rep));
                try plddt.append(allocator, s.bfactor[rep]);
                try chain_ids.append(allocator, ci);
                try chain_names.append(allocator, cname);
                try entity_types.append(allocator, et);
            } else {
                for (s.res_atom_start[r]..s.res_atom_end[r]) |ai| {
                    const elem = s.atomElement(ai);
                    if (std.mem.eql(u8, elem, "H") or std.mem.eql(u8, elem, "D")) continue;
                    try coords.append(allocator, s.atomPos(ai));
                    try plddt.append(allocator, s.bfactor[ai]);
                    try chain_ids.append(allocator, ci);
                    try chain_names.append(allocator, cname);
                    try entity_types.append(allocator, et);
                }
            }
        }
    }

    return .{
        .allocator = allocator,
        .coords = try coords.toOwnedSlice(allocator),
        .plddt = try plddt.toOwnedSlice(allocator),
        .chain_ids = try chain_ids.toOwnedSlice(allocator),
        .chain_names = try chain_names.toOwnedSlice(allocator),
        .entity_types = try entity_types.toOwnedSlice(allocator),
    };
}

// ============================================================================
// PAE / pLDDT File Parsers (.json, .npz via zbiokit-commons)
// ============================================================================

pub const PaeData = struct {
    allocator: Allocator,
    dim: usize,
    matrix: []f64, // [dim * dim] row-major
    plddt: ?[]f64 = null,

    pub fn deinit(self: *PaeData) void {
        self.allocator.free(self.matrix);
        if (self.plddt) |p| self.allocator.free(p);
        self.* = undefined;
    }
};

fn readScalarFromNpy(bytes: []const u8, offset: usize, descr: []const u8) !f64 {
    if (std.mem.eql(u8, descr, "<f4") or std.mem.eql(u8, descr, "f4")) {
        if (offset + 4 > bytes.len) return error.MalformedNpy;
        return @as(f32, @bitCast(std.mem.readInt(u32, bytes[offset..][0..4], .little)));
    } else if (std.mem.eql(u8, descr, ">f4")) {
        if (offset + 4 > bytes.len) return error.MalformedNpy;
        return @as(f32, @bitCast(std.mem.readInt(u32, bytes[offset..][0..4], .big)));
    } else if (std.mem.eql(u8, descr, "<f8") or std.mem.eql(u8, descr, "f8")) {
        if (offset + 8 > bytes.len) return error.MalformedNpy;
        return @bitCast(std.mem.readInt(u64, bytes[offset..][0..8], .little));
    } else if (std.mem.eql(u8, descr, ">f8")) {
        if (offset + 8 > bytes.len) return error.MalformedNpy;
        return @bitCast(std.mem.readInt(u64, bytes[offset..][0..8], .big));
    } else if (std.mem.eql(u8, descr, "<f2") or std.mem.eql(u8, descr, "f2")) {
        if (offset + 2 > bytes.len) return error.MalformedNpy;
        return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[offset..][0..2], .little))));
    } else if (std.mem.eql(u8, descr, ">f2")) {
        if (offset + 2 > bytes.len) return error.MalformedNpy;
        return @floatCast(@as(f16, @bitCast(std.mem.readInt(u16, bytes[offset..][0..2], .big))));
    }
    return error.UnsupportedNpyDType;
}

fn npyElemSize(descr: []const u8) !usize {
    if (std.mem.endsWith(u8, descr, "f4")) return 4;
    if (std.mem.endsWith(u8, descr, "f8")) return 8;
    if (std.mem.endsWith(u8, descr, "f2")) return 2;
    return error.UnsupportedNpyDType;
}

/// Parse Boltz-1/2 (or NumPy) `.npz` archive containing `pae.npy` (and optional `plddt.npy`).
pub fn parsePaeNpz(allocator: Allocator, bytes: []const u8) !PaeData {
    var arch = try commons.io.ml.zip.open(allocator, bytes);
    defer arch.deinit(allocator);

    const pae_entry = arch.find("pae.npy") orelse blk: {
        for (arch.entries) |e| {
            if (std.mem.endsWith(u8, e.name, ".npy") and std.mem.indexOf(u8, e.name, "pae") != null) {
                break :blk e;
            }
        }
        if (arch.entries.len == 1 and std.mem.endsWith(u8, arch.entries[0].name, ".npy")) {
            break :blk arch.entries[0];
        }
        return error.MissingPaeArray;
    };

    const raw = try pae_entry.readAlloc(allocator, 512 * 1024 * 1024);
    defer allocator.free(raw);

    const view = try commons.io.ml.npy.parse(raw);
    if (view.ndim != 2 or view.shape[0] != view.shape[1] or view.shape[0] == 0) {
        return error.InvalidPaeShape;
    }
    const n = view.shape[0];
    const esz = try npyElemSize(view.descr);
    if (view.data.len < n * n * esz) return error.TruncatedNpyData;

    const matrix = try allocator.alloc(f64, n * n);
    errdefer allocator.free(matrix);
    for (0..n) |i| {
        for (0..n) |j| {
            const idx = if (view.fortran_order) j * n + i else i * n + j;
            matrix[i * n + j] = try readScalarFromNpy(view.data, idx * esz, view.descr);
        }
    }

    var plddt_opt: ?[]f64 = null;
    if (arch.find("plddt.npy")) |pe| {
        const praw = pe.readAlloc(allocator, 64 * 1024 * 1024) catch null;
        if (praw) |pb| {
            defer allocator.free(pb);
            if (commons.io.ml.npy.parse(pb)) |pv| {
                const pel = pv.numel();
                if (pel > 0) {
                    if (npyElemSize(pv.descr)) |pesz| {
                        if (pv.data.len >= pel * pesz) {
                            const parr = try allocator.alloc(f64, pel);
                            var ok = true;
                            for (0..pel) |k| {
                                parr[k] = readScalarFromNpy(pv.data, k * pesz, pv.descr) catch {
                                    ok = false;
                                    break;
                                };
                            }
                            if (ok) {
                                plddt_opt = parr;
                            } else {
                                allocator.free(parr);
                            }
                        }
                    } else |_| {}
                }
            } else |_| {}
        }
    }

    return .{
        .allocator = allocator,
        .dim = n,
        .matrix = matrix,
        .plddt = plddt_opt,
    };
}

/// Parse standalone `plddt.npz` (Boltz-1/2).
pub fn parsePlddtNpz(allocator: Allocator, bytes: []const u8) ![]f64 {
    var arch = try commons.io.ml.zip.open(allocator, bytes);
    defer arch.deinit(allocator);
    const entry = arch.find("plddt.npy") orelse if (arch.entries.len > 0) arch.entries[0] else return error.MissingPlddtArray;
    const raw = try entry.readAlloc(allocator, 64 * 1024 * 1024);
    defer allocator.free(raw);
    const view = try commons.io.ml.npy.parse(raw);
    const n = view.numel();
    const esz = try npyElemSize(view.descr);
    if (view.data.len < n * esz) return error.TruncatedNpyData;
    const out = try allocator.alloc(f64, n);
    errdefer allocator.free(out);
    for (0..n) |k| out[k] = try readScalarFromNpy(view.data, k * esz, view.descr);
    return out;
}

fn jsonValueToF64(v: std.json.Value) !f64 {
    return switch (v) {
        .float => |f| f,
        .integer => |i| @floatFromInt(i),
        .number_string => |s| try std.fmt.parseFloat(f64, s),
        else => error.InvalidJsonNumber,
    };
}

/// Parse AF2/ColabFold or AF3 PAE JSON (`predicted_aligned_error` or `pae`, optionally `plddt`).
pub fn parsePaeJson(allocator: Allocator, bytes: []const u8) !PaeData {
    var parsed = try std.json.parseFromSlice(std.json.Value, allocator, bytes, .{});
    defer parsed.deinit();

    const root_obj: std.json.ObjectMap = switch (parsed.value) {
        .object => |o| o,
        .array => |arr| blk: {
            if (arr.items.len == 0) return error.EmptyPaeJson;
            break :blk switch (arr.items[0]) {
                .object => |o| o,
                else => return error.InvalidPaeJson,
            };
        },
        else => return error.InvalidPaeJson,
    };

    const pae_val = root_obj.get("pae") orelse root_obj.get("predicted_aligned_error") orelse return error.MissingPaeKey;
    const rows = switch (pae_val) {
        .array => |a| a.items,
        else => return error.InvalidPaeMatrix,
    };
    const n = rows.len;
    if (n == 0) return error.EmptyPaeMatrix;

    const matrix = try allocator.alloc(f64, n * n);
    errdefer allocator.free(matrix);
    for (rows, 0..) |row_v, i| {
        const cols = switch (row_v) {
            .array => |a| a.items,
            else => return error.InvalidPaeMatrix,
        };
        if (cols.len != n) return error.InvalidPaeShape;
        for (cols, 0..) |cell, j| {
            matrix[i * n + j] = try jsonValueToF64(cell);
        }
    }

    var plddt_opt: ?[]f64 = null;
    if (root_obj.get("plddt")) |pv| {
        if (pv == .array and pv.array.items.len == n) {
            const parr = try allocator.alloc(f64, n);
            var ok = true;
            for (pv.array.items, 0..) |cell, k| {
                parr[k] = jsonValueToF64(cell) catch {
                    ok = false;
                    break;
                };
            }
            if (ok) plddt_opt = parr else allocator.free(parr);
        }
    }

    return .{
        .allocator = allocator,
        .dim = n,
        .matrix = matrix,
        .plddt = plddt_opt,
    };
}

/// Read a file into memory, transparently decompressing `.gz`/`.zst`/`.lz4`.
pub fn readPaeFile(allocator: Allocator, io: std.Io, path: []const u8) !PaeData {
    const decoded = try commons.io.compress.readFileMaybeCompressed(allocator, io, path, 512 * 1024 * 1024);
    defer allocator.free(decoded);

    const base = commons.io.compress.stripExtension(path);
    if (std.ascii.endsWithIgnoreCase(base, ".npz") or
        (decoded.len >= 4 and decoded[0] == 'P' and decoded[1] == 'K' and decoded[2] == 3 and decoded[3] == 4))
    {
        return parsePaeNpz(allocator, decoded);
    }
    return parsePaeJson(allocator, decoded);
}

/// Load structure + PAE file (`.json` or `.npz`), auto-match tokenization, and score.
pub fn scoreFiles(
    allocator: Allocator,
    io: std.Io,
    struct_path: []const u8,
    pae_path: []const u8,
    plddt_path: ?[]const u8,
    opts: Options,
) !IpsaeResult {
    var s = try structure_mod.parseFile(allocator, io, struct_path, .{ .skip_water = true });
    defer s.deinit();
    var pae_data = try readPaeFile(allocator, io, pae_path);
    defer pae_data.deinit();

    var ext_plddt: ?[]f64 = null;
    defer if (ext_plddt) |ep| allocator.free(ep);
    if (plddt_path) |pp| {
        const praw = try commons.io.compress.readFileMaybeCompressed(allocator, io, pp, 64 * 1024 * 1024);
        defer allocator.free(praw);
        ext_plddt = try parsePlddtNpz(allocator, praw);
    }

    // Try standard tokenization orders to match PAE dimension cleanly.
    const modes = [_]TokenizeMode{ .atom_ligand, .residue_all, .polymer_only };
    var matched_tok: ?ExtractedTokens = null;
    for (modes) |m| {
        var t = try extractTokensFromStructure(allocator, &s, m);
        if (t.coords.len == pae_data.dim) {
            matched_tok = t;
            break;
        }
        t.deinit();
    }
    var tok = matched_tok orelse return error.PaeDimensionMismatch;
    defer tok.deinit();

    const plddt_slice: []const f64 = if (ext_plddt) |ep|
        if (ep.len == tok.plddt.len) ep else tok.plddt
    else if (pae_data.plddt) |pp|
        if (pp.len == tok.plddt.len) pp else tok.plddt
    else
        tok.plddt;

    return computeTokens(allocator, .{
        .pae = pae_data.matrix,
        .coords = tok.coords,
        .plddt = plddt_slice,
        .chain_ids = tok.chain_ids,
        .chain_names = tok.chain_names,
        .entity_types = tok.entity_types,
    }, opts);
}

// ============================================================================
// Unit Tests
// ============================================================================

test "ipSAE v4 matches exact DunbrackLab/IPSAE formulas on synthetic dimer" {
    const allocator = std.testing.allocator;
    const T: usize = 80;
    var pae: [T * T]f64 = undefined;
    var coords: [T][3]f64 = undefined;
    var plddt: [T]f64 = undefined;
    var cids: [T]u32 = undefined;
    var etypes: [T]EntityType = undefined;

    for (0..T) |i| {
        cids[i] = if (i < 40) 0 else 1;
        etypes[i] = .prot;
        plddt[i] = 90.0;
        const local = i % 40;
        if (local < 20) {
            coords[i] = .{ @floatFromInt(local), if (i < 40) 0.0 else 6.0, 0.0 };
        } else {
            coords[i] = .{ 100.0 + @as(f64, @floatFromInt(local)), if (i < 40) 0.0 else 50.0, 0.0 };
        }
    }
    for (0..T) |i| {
        for (0..T) |j| {
            const li = i % 40;
            const lj = j % 40;
            pae[i * T + j] = if (cids[i] == cids[j]) 1.0 else if (li < 20 and lj < 20) 2.0 else 25.0;
        }
    }

    var res = try computeTokens(allocator, .{
        .pae = &pae,
        .coords = &coords,
        .plddt = &plddt,
        .chain_ids = &cids,
        .entity_types = &etypes,
    }, .{});
    defer res.deinit();

    const exp_d0res = calcD0ResV4(20, false);
    const exp_ipsae = ptmFunc(2.0, exp_d0res);
    const exp_d0dom = calcD0V4(40, false);
    const exp_ipsae_dom = ptmFunc(2.0, exp_d0dom);

    try std.testing.expectApproxEqAbs(exp_ipsae, res.ipsae, 1e-12);
    try std.testing.expectApproxEqAbs(exp_ipsae_dom, res.ipsae_d0dom, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 10.0 / 12.0), res.lis, 1e-12);
    try std.testing.expect(res.pdockq > 0.5);
    try std.testing.expect(res.pdockq2 > 0.5);
}

test "ipSAE2 ligand mode uses fixed d0=2.0 and NO PAE cutoff" {
    const allocator = std.testing.allocator;
    // Chain 0: 4 protein residues; Chain 1: 3 ligand heavy atoms.
    // Even with PAE = 15.0 (> 10.0 cutoff!), ligand mode MUST include all ligand atoms with d0=2.0.
    const T: usize = 7;
    var pae: [T * T]f64 = undefined;
    var coords: [T][3]f64 = undefined;
    var plddt: [T]f64 = undefined;
    var cids = [T]u32{ 0, 0, 0, 0, 1, 1, 1 };
    var etypes = [T]EntityType{ .prot, .prot, .prot, .prot, .lig, .lig, .lig };

    for (0..T) |i| {
        coords[i] = .{ @floatFromInt(i), 0.0, 0.0 };
        plddt[i] = 90.0;
        for (0..T) |j| pae[i * T + j] = 15.0;
    }
    // Reference frame token 1 scores ligand tokens 4,5,6 with PAEs [1.0, 2.0, 15.0]
    pae[1 * T + 4] = 1.0;
    pae[1 * T + 5] = 2.0;
    pae[1 * T + 6] = 15.0;

    var res = try computeTokens(allocator, .{
        .pae = &pae,
        .coords = &coords,
        .plddt = &plddt,
        .chain_ids = &cids,
        .entity_types = &etypes,
    }, .{ .pae_cutoff = 10.0 });
    defer res.deinit();

    const expected = (ptmFunc(1.0, 2.0) + ptmFunc(2.0, 2.0) + ptmFunc(15.0, 2.0)) / 3.0;
    try std.testing.expectEqual(@as(usize, 0), res.v4_pairs.len);
    try std.testing.expectEqual(@as(usize, 1), res.v2_pairs.len);
    try std.testing.expectApproxEqAbs(expected, res.v2_pairs[0].ipsae, 1e-12);
    try std.testing.expectApproxEqAbs(expected, res.ipsae2_ligand_max.?, 1e-12);
    try std.testing.expect(!res.v2_pairs[0].cutoff12_applied);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), res.v2_pairs[0].d0_12, 1e-12);
    try std.testing.expectEqual(@as(u32, 3), res.v2_pairs[0].n0_12);
}

test "parsePaeJson parses AF2 array-wrapped and AF3 dict formats" {
    const allocator = std.testing.allocator;
    const af2 = "[{\"predicted_aligned_error\":[[0.0,1.5],[2.5,0.0]],\"plddt\":[90,80]}]";
    var p1 = try parsePaeJson(allocator, af2);
    defer p1.deinit();
    try std.testing.expectEqual(@as(usize, 2), p1.dim);
    try std.testing.expectApproxEqAbs(@as(f64, 1.5), p1.matrix[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 80.0), p1.plddt.?[1], 1e-12);

    const af3 = "{\"pae\":[[0,3.25],[4.5,0]]}";
    var p2 = try parsePaeJson(allocator, af3);
    defer p2.deinit();
    try std.testing.expectEqual(@as(usize, 2), p2.dim);
    try std.testing.expectApproxEqAbs(@as(f64, 3.25), p2.matrix[1], 1e-12);
}

test "parsePaeNpz round-trips f32 C-order pae.npy inside ZIP" {
    const allocator = std.testing.allocator;
    const vals = [_]f32{ 0.0, 2.0, 4.0, 0.0 };
    const shape = [_]usize{ 2, 2 };
    var aw: std.Io.Writer.Allocating = .init(allocator);
    defer aw.deinit();
    try commons.io.ml.npy.writeTyped(f32, &aw.writer, &shape, &vals);
    const npy_bytes = aw.written();

    const entries = [_]commons.io.ml.zip.WriteEntry{
        .{ .name = "pae.npy", .data = npy_bytes },
    };
    const zip_bytes = try commons.io.ml.zip.writeArchive(allocator, &entries);
    defer allocator.free(zip_bytes);

    var pd = try parsePaeNpz(allocator, zip_bytes);
    defer pd.deinit();
    try std.testing.expectEqual(@as(usize, 2), pd.dim);
    try std.testing.expectApproxEqAbs(@as(f64, 2.0), pd.matrix[1], 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 4.0), pd.matrix[2], 1e-12);
}
