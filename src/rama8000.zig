//! Smooth Richardson Lab Top8000 `rama8000` 2°×2° Ramachandran contour lookup tables.
//!
//! Data source: https://github.com/rlabduke/reference_data/tree/master/Top8000/Top8000_ramachandran_pct_contour_grids
//! License: Creative Commons Attribution 4.0 International (CC BY 4.0)
//! Citation: Williams CJ et al., MolProbity: More and better reference data for improved
//! all-atom structure validation, Protein Science 27:293-315 (2018).
//!
//! The 6 residue classes (`general`, `ile_val`, `gly`, `trans_pro`, `pre_pro`, `cis_pro`)
//! are RLE-packed into `src/rama8000_data.bin` (180×180 u8 log-quantized grids, generated
//! by `scripts/gen_rama8000.py`). Evaluation uses periodic bilinear interpolation over
//! `[-180, 180)` with MolProbity contour thresholds:
//! - Favored: `score >= 0.02` (all classes)
//! - Allowed: `>= 0.0005` (general), `>= 0.001` (ile_val, gly, trans_pro, pre_pro), `>= 0.002` (cis_pro)
//! - Outlier: below the allowed threshold.

const std = @import("std");

pub const n_bins: usize = 180;
pub const n_classes: usize = 6;
const grid_len: usize = n_bins * n_bins;
const log_min: f64 = -4.0;
const log_span: f64 = 4.0;

pub const Class = enum(u8) {
    general = 0,
    ile_val = 1,
    gly = 2,
    trans_pro = 3,
    pre_pro = 4,
    cis_pro = 5,

    pub fn favoredCutoff(self: Class) f64 {
        _ = self;
        return 0.02;
    }

    pub fn allowedCutoff(self: Class) f64 {
        return switch (self) {
            .general => 0.0005,
            .ile_val, .gly, .trans_pro, .pre_pro => 0.001,
            .cis_pro => 0.002,
        };
    }
};

pub const Region = enum {
    favored,
    allowed,
    outlier,
};

const raw_blob = @embedFile("rama8000_data.bin");

// Thread-safe one-time unpack into static float32 tables (zero heap allocations).
var init_state: std.atomic.Value(u8) = std.atomic.Value(u8).init(0); // 0=uninit, 1=init, 2=ready
var tables: [n_classes][grid_len]f32 = undefined;

fn dequantize(q: u8) f32 {
    if (q == 0) return 0.0;
    const lv = log_min + @as(f64, @floatFromInt(q - 1)) * log_span / 254.0;
    return @floatCast(std.math.pow(f64, 10.0, lv));
}

fn ensureInit() void {
    if (init_state.load(.acquire) == 2) return;
    if (init_state.cmpxchgStrong(0, 1, .acq_rel, .acquire) == null) {
        // Parse header: "RM8K", u16 n_bins, u16 n_classes.
        std.debug.assert(raw_blob.len >= 8);
        std.debug.assert(std.mem.eql(u8, raw_blob[0..4], "RM8K"));
        var pos: usize = 8;
        for (0..n_classes) |ci| {
            const enc_len = std.mem.readInt(u32, raw_blob[pos..][0..4], .little);
            pos += 4;
            const end = pos + enc_len;
            std.debug.assert(end <= raw_blob.len);
            var dst: usize = 0;
            while (pos < end) {
                const count: usize = raw_blob[pos];
                const val = dequantize(raw_blob[pos + 1]);
                pos += 2;
                for (0..count) |_| {
                    if (dst < grid_len) {
                        tables[ci][dst] = val;
                        dst += 1;
                    }
                }
            }
            while (dst < grid_len) : (dst += 1) {
                tables[ci][dst] = 0.0;
            }
        }
        init_state.store(2, .release);
    } else {
        while (init_state.load(.acquire) != 2) {
            std.atomic.spinLoopHint();
        }
    }
}

/// Evaluate smooth periodic bilinear-interpolated Top8000 percentile density at `(phi, psi)` in degrees.
pub fn score(phi_deg: f64, psi_deg: f64, cls: Class) f64 {
    ensureInit();
    const ci = @backingInt(cls);
    const grid = &tables[ci];

    // Grid centers are -179, -177, ..., +179 (width 2.0°, periodic modulo 180).
    const nf: f64 = @floatFromInt(n_bins);
    var u = (phi_deg + 179.0) * 0.5;
    var v = (psi_deg + 179.0) * 0.5;
    u = u - @floor(u / nf) * nf;
    v = v - @floor(v / nf) * nf;

    const fu = @floor(u);
    const fv = @floor(v);
    const tx = u - fu;
    const ty = v - fv;

    const bi0: usize = @as(usize, @intFromFloat(fu)) % n_bins;
    const bj0: usize = @as(usize, @intFromFloat(fv)) % n_bins;
    const bi1: usize = (bi0 + 1) % n_bins;
    const bj1: usize = (bj0 + 1) % n_bins;

    const c00: f64 = grid[bi0 * n_bins + bj0];
    const c01: f64 = grid[bi0 * n_bins + bj1];
    const c10: f64 = grid[bi1 * n_bins + bj0];
    const c11: f64 = grid[bi1 * n_bins + bj1];

    const c0 = c00 * (1.0 - ty) + c01 * ty;
    const c1 = c10 * (1.0 - ty) + c11 * ty;
    return c0 * (1.0 - tx) + c1 * tx;
}

/// Classify `(phi, psi)` into favored / allowed / outlier using Top8000 contours.
pub fn classify(phi_deg: f64, psi_deg: f64, cls: Class) Region {
    const s = score(phi_deg, psi_deg, cls);
    if (s >= cls.favoredCutoff()) return .favored;
    if (s >= cls.allowedCutoff()) return .allowed;
    return .outlier;
}

test "Top8000 rama8000 classifies canonical regions accurately" {
    try std.testing.expectEqual(Region.favored, classify(-63.0, -43.0, .general));
    try std.testing.expectEqual(Region.favored, classify(-120.0, 130.0, .general));
    try std.testing.expectEqual(Region.outlier, classify(150.0, -30.0, .general));
    try std.testing.expectEqual(Region.outlier, classify(0.0, 0.0, .general));
    try std.testing.expectEqual(Region.favored, classify(90.0, 10.0, .gly));
    try std.testing.expectEqual(Region.favored, classify(-65.0, 145.0, .trans_pro));
    try std.testing.expectEqual(Region.favored, classify(-75.0, 155.0, .cis_pro));
    try std.testing.expectEqual(Region.favored, classify(-125.0, 130.0, .ile_val));
    try std.testing.expectEqual(Region.favored, classify(-125.0, 135.0, .pre_pro));
    // Periodic wrap check: -180 and +180 yield identical density.
    try std.testing.expectApproxEqAbs(score(-180.0, 130.0, .general), score(180.0, 130.0, .general), 1e-6);
}
