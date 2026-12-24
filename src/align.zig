//! Structural alignment & quality scoring:
//! - Kabsch RMSD (Cα, backbone, all-atom; Horn 4×4 quaternion Jacobi)
//! - TM-score (Zhang-Skolnick iterative multi-fragment heuristic matching TMscore/US-align)
//! - GDT_TS & GDT_HA (independently optimized cutoffs)
//! - lDDT-Cα & all-atom lDDT (OpenStructure tolerance convention)
//! - DockQ v2 (`fnat`, `iRMSD`, `LRMSD`, `DockQ`) for protein-protein complexes (dimers)

const std = @import("std");
const Allocator = std.mem.Allocator;
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;

pub const Vec3 = [3]f64;
pub const Mat3 = [3][3]f64;

pub const gdt_ts_cutoffs = [4]f64{ 1.0, 2.0, 4.0, 8.0 };
pub const gdt_ha_cutoffs = [4]f64{ 0.5, 1.0, 2.0, 4.0 };
pub const lddt_cutoffs = [4]f64{ 0.5, 1.0, 2.0, 4.0 };

pub const Transform = struct {
    rotation: Mat3,
    translation: Vec3,
    rmsd: f64,
    determinant: f64,

    pub fn apply(self: Transform, p: Vec3) Vec3 {
        var out: Vec3 = self.translation;
        for (0..3) |i| {
            for (0..3) |j| out[i] += self.rotation[i][j] * p[j];
        }
        return out;
    }
};

pub const TmResult = struct {
    transform: Transform,
    score: f64,
    d0: f64,
    normalization_length: usize,
};

pub const Gdt = struct {
    fractions: [4]f64,
    score: f64,
    normalization_length: usize,
};

pub const GdtScores = struct {
    ts: Gdt,
    ha: Gdt,
};

pub const LddtResult = struct {
    score: f64,
    fractions: [4]f64,
    conserved: [4]usize,
    reference_contacts: usize,
    inclusion_radius: f64,
    sequence_separation: usize,
};

pub const AtomSelection = enum {
    ca,
    backbone,
    all_heavy,
};

pub const DockQResult = struct {
    fnat: f64,
    irmsd: f64,
    lrmsd: f64,
    dockq: f64,
    native_contacts: usize,
    common_contacts: usize,
    interface_residues: usize,
    receptor_chain: u32,
    ligand_chain: u32,
};

pub const AlignSummary = struct {
    n_matched_res: usize,
    n_ref_res: usize,
    n_model_res: usize,
    ca_rmsd: f64,
    backbone_rmsd: ?f64 = null,
    all_atom_rmsd: ?f64 = null,
    tm_score: f64,
    tm_d0: f64,
    gdt_ts: f64,
    gdt_ha: f64,
    lddt_ca: f64,
    lddt_all_atom: ?f64 = null,
    dockq: ?DockQResult = null,
};

pub fn proteinTmD0(normalization_length: usize) !f64 {
    if (normalization_length == 0) return error.InvalidNormalizationLength;
    if (normalization_length <= 21) return 0.5;
    return @max(0.5, 1.24 * std.math.cbrt(@as(f64, @floatFromInt(normalization_length - 15))) - 1.8);
}

inline fn dist2(a: Vec3, b: Vec3) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

pub fn weightedRmsd(fixed: []const Vec3, moving: []const Vec3, rotation: Mat3, translation: Vec3) f64 {
    if (fixed.len == 0) return 0.0;
    var ss: f64 = 0.0;
    for (fixed, moving) |a, b| {
        var d2: f64 = 0.0;
        for (0..3) |k| {
            var delta = translation[k] - a[k];
            for (0..3) |j| delta += rotation[k][j] * b[j];
            d2 += delta * delta;
        }
        ss += d2;
    }
    return @sqrt(@max(0.0, ss / @as(f64, @floatFromInt(fixed.len))));
}

/// Optimal proper rotation (det R = +1) minimizing RMSD of `moving` onto `fixed` (Horn quaternion Jacobi).
pub fn superpose(fixed: []const Vec3, moving: []const Vec3) !Transform {
    if (fixed.len != moving.len) return error.LengthMismatch;
    if (fixed.len < 3) return error.TooFewPoints;

    var cf: Vec3 = .{ 0, 0, 0 };
    var cm: Vec3 = .{ 0, 0, 0 };
    const inv_n = 1.0 / @as(f64, @floatFromInt(fixed.len));
    for (fixed, moving) |a, b| {
        for (0..3) |k| {
            cf[k] += a[k];
            cm[k] += b[k];
        }
    }
    for (0..3) |k| {
        cf[k] *= inv_n;
        cm[k] *= inv_n;
    }

    var s: Mat3 = .{ .{ 0, 0, 0 }, .{ 0, 0, 0 }, .{ 0, 0, 0 } };
    for (fixed, moving) |a, b| {
        for (0..3) |r| {
            for (0..3) |c| {
                s[r][c] += (b[r] - cm[r]) * (a[c] - cf[c]);
            }
        }
    }

    const tr = s[0][0] + s[1][1] + s[2][2];
    var n: [4][4]f64 = .{
        .{ tr, s[1][2] - s[2][1], s[2][0] - s[0][2], s[0][1] - s[1][0] },
        .{ s[1][2] - s[2][1], s[0][0] - s[1][1] - s[2][2], s[0][1] + s[1][0], s[2][0] + s[0][2] },
        .{ s[2][0] - s[0][2], s[0][1] + s[1][0], -s[0][0] + s[1][1] - s[2][2], s[1][2] + s[2][1] },
        .{ s[0][1] - s[1][0], s[2][0] + s[0][2], s[1][2] + s[2][1], -s[0][0] - s[1][1] + s[2][2] },
    };
    const q = largestEigenvector4(&n);
    const r = quatMatrix(q);
    var t = cf;
    for (0..3) |i| {
        for (0..3) |j| t[i] -= r[i][j] * cm[j];
    }
    return .{
        .rotation = r,
        .translation = t,
        .rmsd = weightedRmsd(fixed, moving, r, t),
        .determinant = 1.0,
    };
}

fn largestEigenvector4(a: *[4][4]f64) [4]f64 {
    var v: [4][4]f64 = .{
        .{ 1, 0, 0, 0 },
        .{ 0, 1, 0, 0 },
        .{ 0, 0, 1, 0 },
        .{ 0, 0, 0, 1 },
    };
    for (0..64) |_| {
        var p: usize = 0;
        var q: usize = 1;
        var mx = @abs(a[0][1]);
        for (0..4) |i| for (i + 1..4) |j| {
            if (@abs(a[i][j]) > mx) {
                mx = @abs(a[i][j]);
                p = i;
                q = j;
            }
        };
        if (mx < 1e-15) break;
        const phi = 0.5 * std.math.atan2(2.0 * a[p][q], a[q][q] - a[p][p]);
        const c = @cos(phi);
        const s = @sin(phi);
        const app = a[p][p];
        const aqq = a[q][q];
        const apq = a[p][q];
        a[p][p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
        a[q][q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for (0..4) |k| if (k != p and k != q) {
            const akp = a[k][p];
            const akq = a[k][q];
            a[k][p] = c * akp - s * akq;
            a[p][k] = a[k][p];
            a[k][q] = s * akp + c * akq;
            a[q][k] = a[k][q];
        };
        for (0..4) |k| {
            const vkp = v[k][p];
            const vkq = v[k][q];
            v[k][p] = c * vkp - s * vkq;
            v[k][q] = s * vkp + c * vkq;
        }
    }
    var imax: usize = 0;
    for (1..4) |i| {
        if (a[i][i] > a[imax][imax]) imax = i;
    }
    return .{ v[0][imax], v[1][imax], v[2][imax], v[3][imax] };
}

fn quatMatrix(q: [4]f64) Mat3 {
    const w = q[0];
    const x = q[1];
    const y = q[2];
    const z = q[3];
    return .{
        .{ 1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w) },
        .{ 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w) },
        .{ 2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y) },
    };
}

pub fn tmScoreAtTransform(fixed: []const Vec3, moving: []const Vec3, r: Mat3, t: Vec3, norm_len: usize) !f64 {
    const d0 = try proteinTmD0(norm_len);
    const d02 = d0 * d0;
    var sum: f64 = 0.0;
    for (fixed, moving) |a, b| {
        var d2: f64 = 0.0;
        for (0..3) |k| {
            var delta = t[k] - a[k];
            for (0..3) |j| delta += r[k][j] * b[j];
            d2 += delta * delta;
        }
        sum += 1.0 / (1.0 + d2 / d02);
    }
    return sum / @as(f64, @floatFromInt(norm_len));
}

fn tmFragmentLengths(pair_count: usize, out: *[6]usize) usize {
    const minimum = @min(pair_count, 4);
    var count: usize = 0;
    for (0..5) |i| {
        count += 1;
        out[i] = pair_count / (@as(usize, 1) << @intCast(i));
        if (out[i] <= minimum) {
            out[i] = minimum;
            return count;
        }
    }
    out[5] = minimum;
    return 6;
}

fn tmSelect(fixed: []const Vec3, moving: []const Vec3, tr: Transform, cutoff: f64, indices: []usize, norm_len: usize) !struct { count: usize, score: f64 } {
    var threshold = cutoff;
    var inc: usize = 0;
    while (true) {
        const c2 = threshold * threshold;
        var count: usize = 0;
        for (fixed, moving, 0..) |a, b, i| {
            if (dist2(a, tr.apply(b)) < c2) {
                indices[count] = i;
                count += 1;
            }
        }
        if (count >= 3 or fixed.len <= 3) {
            return .{
                .count = count,
                .score = try tmScoreAtTransform(fixed, moving, tr.rotation, tr.translation, norm_len),
            };
        }
        inc += 1;
        threshold = cutoff + 0.5 * @as(f64, @floatFromInt(inc));
    }
}

/// Zhang-Skolnick iterative multi-fragment TM-score superposition (matches `zalign` & official TMscore).
pub fn superposeTm(allocator: Allocator, fixed: []const Vec3, moving: []const Vec3, norm_len: usize) !TmResult {
    if (fixed.len != moving.len) return error.LengthMismatch;
    if (fixed.len < 3) return error.TooFewPoints;
    if (norm_len < fixed.len or norm_len == 0) return error.InvalidNormalizationLength;

    const d0 = try proteinTmD0(norm_len);
    const d0_search = std.math.clamp(d0, 4.5, 8.0);

    const indices = try allocator.alloc(usize, fixed.len);
    defer allocator.free(indices);
    const prev_indices = try allocator.alloc(usize, fixed.len);
    defer allocator.free(prev_indices);
    const sf = try allocator.alloc(Vec3, fixed.len);
    defer allocator.free(sf);
    const sm = try allocator.alloc(Vec3, moving.len);
    defer allocator.free(sm);

    var best_score: f64 = -1.0;
    var best_tr: Transform = undefined;
    var lengths: [6]usize = undefined;
    const n_len = tmFragmentLengths(fixed.len, &lengths);

    // For very large structures (> 400 residues), stride starts modestly while preserving exact short fragments.
    for (lengths[0..n_len]) |flen| {
        const step: usize = if (fixed.len > 400 and flen < fixed.len / 2) 2 else 1;
        var start: usize = 0;
        while (start + flen <= fixed.len) : (start += step) {
            var cand = try superpose(fixed[start .. start + flen], moving[start .. start + flen]);
            var sel = try tmSelect(fixed, moving, cand, d0_search - 1.0, indices, norm_len);
            if (sel.score > best_score) {
                best_score = sel.score;
                best_tr = cand;
            }
            for (0..20) |_| {
                if (sel.count < 3) break;
                const old_c = sel.count;
                @memcpy(prev_indices[0..old_c], indices[0..old_c]);
                for (indices[0..old_c], 0..) |src, dst| {
                    sf[dst] = fixed[src];
                    sm[dst] = moving[src];
                }
                cand = try superpose(sf[0..old_c], sm[0..old_c]);
                sel = try tmSelect(fixed, moving, cand, d0_search + 1.0, indices, norm_len);
                if (sel.score > best_score) {
                    best_score = sel.score;
                    best_tr = cand;
                }
                if (sel.count == old_c and std.mem.eql(usize, indices[0..old_c], prev_indices[0..old_c])) break;
            }
        }
    }

    best_tr.rmsd = weightedRmsd(fixed, moving, best_tr.rotation, best_tr.translation);
    return .{
        .transform = best_tr,
        .score = best_score,
        .d0 = d0,
        .normalization_length = norm_len,
    };
}

fn distanceCount(fixed: []const Vec3, moving: []const Vec3, tr: Transform, cutoff: f64) usize {
    const c2 = cutoff * cutoff;
    var count: usize = 0;
    for (fixed, moving) |a, b| {
        if (dist2(a, tr.apply(b)) < c2) count += 1;
    }
    return count;
}

/// Independently maximized GDT_TS (1,2,4,8 Å) and GDT_HA (0.5,1,2,4 Å) matching `zalign` / TMscore.
pub fn optimizeGdt(allocator: Allocator, fixed: []const Vec3, moving: []const Vec3, norm_len: usize) !GdtScores {
    if (fixed.len != moving.len) return error.LengthMismatch;
    if (fixed.len < 3) return error.TooFewPoints;
    if (norm_len < fixed.len or norm_len == 0) return error.InvalidNormalizationLength;

    const d0 = try proteinTmD0(norm_len);
    const d0_search = std.math.clamp(d0, 4.5, 8.0);
    const indices = try allocator.alloc(usize, fixed.len);
    defer allocator.free(indices);
    const prev_indices = try allocator.alloc(usize, fixed.len);
    defer allocator.free(prev_indices);
    const sf = try allocator.alloc(Vec3, fixed.len);
    defer allocator.free(sf);
    const sm = try allocator.alloc(Vec3, moving.len);
    defer allocator.free(sm);

    const cutoffs = [5]f64{ 0.5, 1.0, 2.0, 4.0, 8.0 };
    var maxima = [5]usize{ 0, 0, 0, 0, 0 };
    var lengths: [6]usize = undefined;
    const n_len = tmFragmentLengths(fixed.len, &lengths);

    for (lengths[0..n_len]) |flen| {
        const step: usize = if (fixed.len > 400 and flen < fixed.len / 2) 2 else 1;
        var start: usize = 0;
        while (start + flen <= fixed.len) : (start += step) {
            var cand = try superpose(fixed[start .. start + flen], moving[start .. start + flen]);
            for (cutoffs, 0..) |c, i| maxima[i] = @max(maxima[i], distanceCount(fixed, moving, cand, c));
            var sel = try tmSelect(fixed, moving, cand, d0_search - 1.0, indices, norm_len);
            for (0..20) |_| {
                if (sel.count < 3) break;
                const old_c = sel.count;
                @memcpy(prev_indices[0..old_c], indices[0..old_c]);
                for (indices[0..old_c], 0..) |src, dst| {
                    sf[dst] = fixed[src];
                    sm[dst] = moving[src];
                }
                cand = try superpose(sf[0..old_c], sm[0..old_c]);
                for (cutoffs, 0..) |c, i| maxima[i] = @max(maxima[i], distanceCount(fixed, moving, cand, c));
                sel = try tmSelect(fixed, moving, cand, d0_search + 1.0, indices, norm_len);
                if (sel.count == old_c and std.mem.eql(usize, indices[0..old_c], prev_indices[0..old_c])) break;
            }
        }
    }

    const denom = @as(f64, @floatFromInt(norm_len));
    var ts = Gdt{ .fractions = undefined, .score = 0, .normalization_length = norm_len };
    var ha = Gdt{ .fractions = undefined, .score = 0, .normalization_length = norm_len };
    const ts_idx = [4]usize{ 1, 2, 3, 4 };
    const ha_idx = [4]usize{ 0, 1, 2, 3 };
    for (ts_idx, 0..) |si, i| {
        ts.fractions[i] = @as(f64, @floatFromInt(maxima[si])) / denom;
        ts.score += ts.fractions[i] * 0.25;
    }
    for (ha_idx, 0..) |si, i| {
        ha.fractions[i] = @as(f64, @floatFromInt(maxima[si])) / denom;
        ha.score += ha.fractions[i] * 0.25;
    }
    return .{ .ts = ts, .ha = ha };
}

/// Superposition-independent lDDT-Cα (OpenStructure tolerance convention: `diff <= cutoff`).
pub fn lddtCa(reference: []const Vec3, model_by_ref: []const ?Vec3, inclusion_radius: f64, seq_sep: usize) !LddtResult {
    if (reference.len != model_by_ref.len) return error.LengthMismatch;
    var conserved = [4]usize{ 0, 0, 0, 0 };
    var contacts: usize = 0;
    const r2 = inclusion_radius * inclusion_radius;
    for (reference, 0..) |a, i| {
        for (reference[i + 1 ..], i + 1..) |b, j| {
            if (j - i <= seq_sep) continue;
            const ref_d2 = dist2(a, b);
            if (!(ref_d2 < r2)) continue;
            contacts += 1;
            const ma = model_by_ref[i] orelse continue;
            const mb = model_by_ref[j] orelse continue;
            const diff = @abs(@sqrt(dist2(ma, mb)) - @sqrt(ref_d2));
            for (lddt_cutoffs, 0..) |cut, k| {
                if (diff <= cut) conserved[k] += 1;
            }
        }
    }
    if (contacts == 0) return error.NoLddtContacts;
    const denom = @as(f64, @floatFromInt(contacts));
    var fracs: [4]f64 = undefined;
    var score: f64 = 0.0;
    for (conserved, 0..) |c, k| {
        fracs[k] = @as(f64, @floatFromInt(c)) / denom;
        score += fracs[k] * 0.25;
    }
    return .{
        .score = score,
        .fractions = fracs,
        .conserved = conserved,
        .reference_contacts = contacts,
        .inclusion_radius = inclusion_radius,
        .sequence_separation = seq_sep,
    };
}

/// All-atom lDDT across matched heavy atoms belonging to different residues (`|res_a - res_b| > 0`).
pub fn lddtAllAtom(
    ref_coords: []const Vec3,
    ref_res_idx: []const u32,
    model_coords: []const ?Vec3,
    inclusion_radius: f64,
) !LddtResult {
    if (ref_coords.len != model_coords.len or ref_coords.len != ref_res_idx.len) return error.LengthMismatch;
    var conserved = [4]usize{ 0, 0, 0, 0 };
    var contacts: usize = 0;
    const r2 = inclusion_radius * inclusion_radius;
    for (ref_coords, 0..) |a, i| {
        for (ref_coords[i + 1 ..], i + 1..) |b, j| {
            if (ref_res_idx[i] == ref_res_idx[j]) continue;
            const ref_d2 = dist2(a, b);
            if (!(ref_d2 < r2)) continue;
            contacts += 1;
            const ma = model_coords[i] orelse continue;
            const mb = model_coords[j] orelse continue;
            const diff = @abs(@sqrt(dist2(ma, mb)) - @sqrt(ref_d2));
            for (lddt_cutoffs, 0..) |cut, k| {
                if (diff <= cut) conserved[k] += 1;
            }
        }
    }
    if (contacts == 0) return error.NoLddtContacts;
    const denom = @as(f64, @floatFromInt(contacts));
    var fracs: [4]f64 = undefined;
    var score: f64 = 0.0;
    for (conserved, 0..) |c, k| {
        fracs[k] = @as(f64, @floatFromInt(c)) / denom;
        score += fracs[k] * 0.25;
    }
    return .{
        .score = score,
        .fractions = fracs,
        .conserved = conserved,
        .reference_contacts = contacts,
        .inclusion_radius = inclusion_radius,
        .sequence_separation = 0,
    };
}

// ============================================================================
// DockQ v2 (CAPRI / Basu & Wallner 2016; Mirabello & Wallner 2024)
// ============================================================================

/// Compute residue-pair heavy-atom contact (any heavy atom pair <= cutoff Å).
fn residueMinDistSq(s: *const Structure, r1: usize, r2: usize) f64 {
    var best: f64 = std.math.inf(f64);
    var i = s.res_atom_start[r1];
    while (i < s.res_atom_end[r1]) : (i += 1) {
        if (structure_mod.isHydrogenElement(s.atomElement(i))) continue;
        const p1 = s.atomPos(i);
        var j = s.res_atom_start[r2];
        while (j < s.res_atom_end[r2]) : (j += 1) {
            if (structure_mod.isHydrogenElement(s.atomElement(j))) continue;
            const d2 = dist2(p1, s.atomPos(j));
            if (d2 < best) best = d2;
        }
    }
    return best;
}

const ResKey = struct {
    chain_hash: u64,
    seq_id: i32,
    ins_code: u8,
};

fn resKey(s: *const Structure, r: usize) ResKey {
    return .{
        .chain_hash = std.hash.Wyhash.hash(0, s.resChainId(r)),
        .seq_id = s.res_seq_id[r],
        .ins_code = s.res_ins_code[r],
    };
}

/// Compute DockQ v2 for a dimer (first two polymer chains, or explicit chain indices).
/// Uses standard CAPRI definitions:
/// - `fnat`: fraction of native inter-chain residue contacts (heavy atom <= 5.0 Å) preserved in model.
/// - `iRMSD`: backbone (N, CA, C, O) RMSD of native interface residues (heavy atom <= 10.0 Å).
/// - `LRMSD`: backbone (N, CA, C, O) RMSD of ligand (shorter chain) after receptor superposition.
/// - `DockQ = (fnat + 1/(1 + (iRMSD/1.5)^2) + 1/(1 + (LRMSD/8.5)^2)) / 3`.
pub fn computeDockQ(allocator: Allocator, ref: *const Structure, model: *const Structure) !?DockQResult {
    // Identify first two polymer chains in reference.
    var poly_chains: std.ArrayList(u32) = .empty;
    defer poly_chains.deinit(allocator);
    for (0..ref.chainCount()) |ci| {
        if (ref.chain_is_polymer[ci]) try poly_chains.append(allocator, @intCast(ci));
    }
    if (poly_chains.items.len < 2) return null;

    // Pick receptor (longer) and ligand (shorter) from the first two polymer chains.
    var c1 = poly_chains.items[0];
    var c2 = poly_chains.items[1];
    const len1 = ref.chain_res_end[c1] - ref.chain_res_start[c1];
    const len2 = ref.chain_res_end[c2] - ref.chain_res_start[c2];
    if (len2 > len1) std.mem.swap(u32, &c1, &c2);

    // Build map from ResKey -> model residue index.
    var model_map: std.AutoHashMapUnmanaged(ResKey, u32) = .empty;
    defer model_map.deinit(allocator);
    for (0..model.residueCount()) |r| {
        if (!model.res_is_protein[r]) continue;
        try model_map.put(allocator, resKey(model, r), @intCast(r));
    }

    // Native residue contact set (<= 5.0 Å) and interface residue set (<= 10.0 Å).
    const Pair = struct { r1: u32, r2: u32 };
    var native_contacts: std.ArrayList(Pair) = .empty;
    defer native_contacts.deinit(allocator);
    var iface_res: std.AutoHashMapUnmanaged(u32, void) = .empty;
    defer iface_res.deinit(allocator);

    const cut5_sq = 5.0 * 5.0;
    const cut10_sq = 10.0 * 10.0;

    var r1 = ref.chain_res_start[c1];
    while (r1 < ref.chain_res_end[c1]) : (r1 += 1) {
        if (!ref.res_is_protein[r1]) continue;
        var r2 = ref.chain_res_start[c2];
        while (r2 < ref.chain_res_end[c2]) : (r2 += 1) {
            if (!ref.res_is_protein[r2]) continue;
            const d2 = residueMinDistSq(ref, r1, r2);
            if (d2 <= cut10_sq) {
                try iface_res.put(allocator, r1, {});
                try iface_res.put(allocator, r2, {});
                if (d2 <= cut5_sq) {
                    try native_contacts.append(allocator, .{ .r1 = r1, .r2 = r2 });
                }
            }
        }
    }
    if (native_contacts.items.len == 0) return null;

    var common: usize = 0;
    for (native_contacts.items) |p| {
        const mr1 = model_map.get(resKey(ref, p.r1)) orelse continue;
        const mr2 = model_map.get(resKey(ref, p.r2)) orelse continue;
        if (residueMinDistSq(model, mr1, mr2) <= cut5_sq) common += 1;
    }
    const fnat = @as(f64, @floatFromInt(common)) / @as(f64, @floatFromInt(native_contacts.items.len));

    // iRMSD on backbone (N, CA, C, O) of interface residues.
    var iref: std.ArrayList(Vec3) = .empty;
    defer iref.deinit(allocator);
    var imod: std.ArrayList(Vec3) = .empty;
    defer imod.deinit(allocator);
    var it = iface_res.keyIterator();
    while (it.next()) |rp| {
        const rr = rp.*;
        const mr = model_map.get(resKey(ref, rr)) orelse continue;
        const ref_bb = [4]u32{ ref.res_n[rr], ref.res_ca[rr], ref.res_c[rr], ref.res_o[rr] };
        const mod_bb = [4]u32{ model.res_n[mr], model.res_ca[mr], model.res_c[mr], model.res_o[mr] };
        for (ref_bb, mod_bb) |ra, ma| {
            if (ra != Structure.null_atom and ma != Structure.null_atom) {
                try iref.append(allocator, ref.atomPos(ra));
                try imod.append(allocator, model.atomPos(ma));
            }
        }
    }
    const irmsd = if (iref.items.len >= 3) (try superpose(iref.items, imod.items)).rmsd else 0.0;

    // LRMSD: superpose receptor (c1) backbone, apply transform to ligand (c2) backbone.
    var rref: std.ArrayList(Vec3) = .empty;
    defer rref.deinit(allocator);
    var rmod: std.ArrayList(Vec3) = .empty;
    defer rmod.deinit(allocator);
    r1 = ref.chain_res_start[c1];
    while (r1 < ref.chain_res_end[c1]) : (r1 += 1) {
        if (!ref.res_is_protein[r1]) continue;
        const mr = model_map.get(resKey(ref, r1)) orelse continue;
        const ref_bb = [4]u32{ ref.res_n[r1], ref.res_ca[r1], ref.res_c[r1], ref.res_o[r1] };
        const mod_bb = [4]u32{ model.res_n[mr], model.res_ca[mr], model.res_c[mr], model.res_o[mr] };
        for (ref_bb, mod_bb) |ra, ma| {
            if (ra != Structure.null_atom and ma != Structure.null_atom) {
                try rref.append(allocator, ref.atomPos(ra));
                try rmod.append(allocator, model.atomPos(ma));
            }
        }
    }
    var lref: std.ArrayList(Vec3) = .empty;
    defer lref.deinit(allocator);
    var lmod: std.ArrayList(Vec3) = .empty;
    defer lmod.deinit(allocator);
    var r2 = ref.chain_res_start[c2];
    while (r2 < ref.chain_res_end[c2]) : (r2 += 1) {
        if (!ref.res_is_protein[r2]) continue;
        const mr = model_map.get(resKey(ref, r2)) orelse continue;
        const ref_bb = [4]u32{ ref.res_n[r2], ref.res_ca[r2], ref.res_c[r2], ref.res_o[r2] };
        const mod_bb = [4]u32{ model.res_n[mr], model.res_ca[mr], model.res_c[mr], model.res_o[mr] };
        for (ref_bb, mod_bb) |ra, ma| {
            if (ra != Structure.null_atom and ma != Structure.null_atom) {
                try lref.append(allocator, ref.atomPos(ra));
                try lmod.append(allocator, model.atomPos(ma));
            }
        }
    }
    const lrmsd = if (rref.items.len >= 3 and lref.items.len >= 1) blk: {
        const rec_tr = try superpose(rref.items, rmod.items);
        break :blk weightedRmsd(lref.items, lmod.items, rec_tr.rotation, rec_tr.translation);
    } else 0.0;

    const dockq = (fnat + 1.0 / (1.0 + (irmsd / 1.5) * (irmsd / 1.5)) + 1.0 / (1.0 + (lrmsd / 8.5) * (lrmsd / 8.5))) / 3.0;
    return .{
        .fnat = fnat,
        .irmsd = irmsd,
        .lrmsd = lrmsd,
        .dockq = dockq,
        .native_contacts = native_contacts.items.len,
        .common_contacts = common,
        .interface_residues = iface_res.count(),
        .receptor_chain = c1,
        .ligand_chain = c2,
    };
}

/// Compare `model` against `ref` matching protein residues by `(chain_id, seq_id, ins_code)`
/// (or sequentially when chain IDs differ and residue counts match).
pub fn compareStructures(allocator: Allocator, ref: *const Structure, model: *const Structure, compute_all_atom: bool) !AlignSummary {
    var model_map: std.AutoHashMapUnmanaged(ResKey, u32) = .empty;
    defer model_map.deinit(allocator);
    var ref_prot: std.ArrayList(u32) = .empty;
    defer ref_prot.deinit(allocator);
    var mod_prot: std.ArrayList(u32) = .empty;
    defer mod_prot.deinit(allocator);

    for (0..ref.residueCount()) |r| {
        if (ref.res_is_protein[r] and ref.res_ca[r] != Structure.null_atom) try ref_prot.append(allocator, @intCast(r));
    }
    for (0..model.residueCount()) |r| {
        if (model.res_is_protein[r] and model.res_ca[r] != Structure.null_atom) {
            try mod_prot.append(allocator, @intCast(r));
            try model_map.put(allocator, resKey(model, r), @intCast(r));
        }
    }

    var matched_ref: std.ArrayList(u32) = .empty;
    defer matched_ref.deinit(allocator);
    var matched_mod: std.ArrayList(u32) = .empty;
    defer matched_mod.deinit(allocator);
    var ref_ca_all: std.ArrayList(Vec3) = .empty;
    defer ref_ca_all.deinit(allocator);
    var mod_ca_opt: std.ArrayList(?Vec3) = .empty;
    defer mod_ca_opt.deinit(allocator);

    for (ref_prot.items) |rr| {
        try ref_ca_all.append(allocator, ref.atomPos(ref.res_ca[rr]));
        if (model_map.get(resKey(ref, rr))) |mr| {
            try matched_ref.append(allocator, rr);
            try matched_mod.append(allocator, mr);
            try mod_ca_opt.append(allocator, model.atomPos(model.res_ca[mr]));
        } else {
            try mod_ca_opt.append(allocator, null);
        }
    }

    // Fallback to sequential correspondence if key-matching yielded < 3 pairs and counts match.
    if (matched_ref.items.len < 3 and ref_prot.items.len == mod_prot.items.len and ref_prot.items.len >= 3) {
        matched_ref.clearRetainingCapacity();
        matched_mod.clearRetainingCapacity();
        mod_ca_opt.clearRetainingCapacity();
        for (ref_prot.items, mod_prot.items) |rr, mr| {
            try matched_ref.append(allocator, rr);
            try matched_mod.append(allocator, mr);
            try mod_ca_opt.append(allocator, model.atomPos(model.res_ca[mr]));
        }
    }

    if (matched_ref.items.len < 3) return error.TooFewMatchedResidues;

    const ca_fixed = try allocator.alloc(Vec3, matched_ref.items.len);
    defer allocator.free(ca_fixed);
    const ca_moving = try allocator.alloc(Vec3, matched_ref.items.len);
    defer allocator.free(ca_moving);
    for (matched_ref.items, matched_mod.items, 0..) |rr, mr, i| {
        ca_fixed[i] = ref.atomPos(ref.res_ca[rr]);
        ca_moving[i] = model.atomPos(model.res_ca[mr]);
    }

    const kabsch = try superpose(ca_fixed, ca_moving);
    const tm = try superposeTm(allocator, ca_fixed, ca_moving, ref_prot.items.len);
    const gdt = try optimizeGdt(allocator, ca_fixed, ca_moving, ref_prot.items.len);
    const lddt_c = try lddtCa(ref_ca_all.items, mod_ca_opt.items, 15.0, 0);

    // Backbone RMSD (N, CA, C, O).
    var bb_ref: std.ArrayList(Vec3) = .empty;
    defer bb_ref.deinit(allocator);
    var bb_mod: std.ArrayList(Vec3) = .empty;
    defer bb_mod.deinit(allocator);
    for (matched_ref.items, matched_mod.items) |rr, mr| {
        const ra_arr = [4]u32{ ref.res_n[rr], ref.res_ca[rr], ref.res_c[rr], ref.res_o[rr] };
        const ma_arr = [4]u32{ model.res_n[mr], model.res_ca[mr], model.res_c[mr], model.res_o[mr] };
        for (ra_arr, ma_arr) |ra, ma| {
            if (ra != Structure.null_atom and ma != Structure.null_atom) {
                try bb_ref.append(allocator, ref.atomPos(ra));
                try bb_mod.append(allocator, model.atomPos(ma));
            }
        }
    }
    const bb_rmsd: ?f64 = if (bb_ref.items.len >= 3) (try superpose(bb_ref.items, bb_mod.items)).rmsd else null;

    var aa_rmsd: ?f64 = null;
    var lddt_aa: ?f64 = null;
    if (compute_all_atom) {
        var ar: std.ArrayList(Vec3) = .empty;
        defer ar.deinit(allocator);
        var am: std.ArrayList(Vec3) = .empty;
        defer am.deinit(allocator);
        var am_opt: std.ArrayList(?Vec3) = .empty;
        defer am_opt.deinit(allocator);
        var ridx: std.ArrayList(u32) = .empty;
        defer ridx.deinit(allocator);
        for (matched_ref.items, matched_mod.items) |rr, mr| {
            var ai = ref.res_atom_start[rr];
            while (ai < ref.res_atom_end[rr]) : (ai += 1) {
                if (structure_mod.isHydrogenElement(ref.atomElement(ai))) continue;
                const pos = ref.atomPos(ai);
                const m_opt = model.findAtom(mr, ref.atomName(ai));
                try ar.append(allocator, pos);
                try ridx.append(allocator, rr);
                if (m_opt) |mi| {
                    try am.append(allocator, model.atomPos(mi));
                    try am_opt.append(allocator, model.atomPos(mi));
                } else {
                    try am_opt.append(allocator, null);
                }
            }
        }
        if (ar.items.len == am.items.len and ar.items.len >= 3) {
            aa_rmsd = (try superpose(ar.items, am.items)).rmsd;
        }
        if (ar.items.len > 0 and ar.items.len <= 4000) {
            if (lddtAllAtom(ar.items, ridx.items, am_opt.items, 15.0)) |lr| {
                lddt_aa = lr.score;
            } else |_| {}
        }
    }

    const dq = computeDockQ(allocator, ref, model) catch null;

    return .{
        .n_matched_res = matched_ref.items.len,
        .n_ref_res = ref_prot.items.len,
        .n_model_res = mod_prot.items.len,
        .ca_rmsd = kabsch.rmsd,
        .backbone_rmsd = bb_rmsd,
        .all_atom_rmsd = aa_rmsd,
        .tm_score = tm.score,
        .tm_d0 = tm.d0,
        .gdt_ts = gdt.ts.score,
        .gdt_ha = gdt.ha.score,
        .lddt_ca = lddt_c.score,
        .lddt_all_atom = lddt_aa,
        .dockq = dq,
    };
}

test "superpose recovers known rigid transform and TM/GDT/lDDT = 1.0" {
    const moving = [_]Vec3{
        .{ 0, 0, 0 }, .{ 3.8, 0, 0 }, .{ 5.4, 3.4, 0 }, .{ 2.1, 5.2, 2.3 }, .{ 0.5, 2.2, 5.1 },
    };
    // 90 deg rotation around Z + translation (3, -2, 5)
    var fixed: [5]Vec3 = undefined;
    for (moving, 0..) |p, i| {
        fixed[i] = .{ -p[1] + 3.0, p[0] - 2.0, p[2] + 5.0 };
    }
    const tr = try superpose(&fixed, &moving);
    try std.testing.expectApproxEqAbs(@as(f64, 0.0), tr.rmsd, 1e-12);
    const tm = try superposeTm(std.testing.allocator, &fixed, &moving, fixed.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), tm.score, 1e-12);
    const gdt = try optimizeGdt(std.testing.allocator, &fixed, &moving, fixed.len);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), gdt.ts.score, 1e-12);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), gdt.ha.score, 1e-12);
    const m_opt = [_]?Vec3{ fixed[0], fixed[1], fixed[2], fixed[3], fixed[4] };
    const ld = try lddtCa(&moving, &m_opt, 15.0, 0);
    try std.testing.expectApproxEqAbs(@as(f64, 1.0), ld.score, 1e-12);
}
