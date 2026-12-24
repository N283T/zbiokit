//! Modernized 8-state DSSP (`H, G, I, E, B, T, S, C`) + PPII (`P`) secondary structure assignment
//! and Kabsch-Sander backbone H-bond energy calculation.
//!
//! Operates directly on the single-parse `Structure` (no temp files, supports PDB/mmCIF/BinaryCIF
//! and compressed inputs transparently via `structure.zig`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;

pub const Vec3f = struct {
    x: f32 = 0,
    y: f32 = 0,
    z: f32 = 0,

    pub inline fn sub(a: Vec3f, b: Vec3f) Vec3f {
        return .{ .x = a.x - b.x, .y = a.y - b.y, .z = a.z - b.z };
    }
    pub inline fn scale(a: Vec3f, s: f32) Vec3f {
        return .{ .x = a.x * s, .y = a.y * s, .z = a.z * s };
    }
    pub inline fn dot(a: Vec3f, b: Vec3f) f32 {
        return a.x * b.x + a.y * b.y + a.z * b.z;
    }
    pub inline fn cross(a: Vec3f, b: Vec3f) Vec3f {
        return .{
            .x = a.y * b.z - a.z * b.y,
            .y = a.z * b.x - a.x * b.z,
            .z = a.x * b.y - a.y * b.x,
        };
    }
    pub inline fn lengthSq(a: Vec3f) f32 {
        return a.x * a.x + a.y * a.y + a.z * a.z;
    }
    pub inline fn length(a: Vec3f) f32 {
        return @sqrt(a.lengthSq());
    }
    pub inline fn distance(a: Vec3f, b: Vec3f) f32 {
        return a.sub(b).length();
    }
    pub inline fn distanceSq(a: Vec3f, b: Vec3f) f32 {
        return a.sub(b).lengthSq();
    }
};

pub const kCouplingConstantF32: f32 = -27.888;
pub const kMinHBondEnergyF32: f32 = -9.9;
pub const kMaxHBondEnergyF32: f32 = -0.5;
pub const kMinimalDistance: f64 = 0.5;
pub const kMinimalCADistance: f64 = 9.0;
pub const kMaxPeptideBondLength: f32 = 2.5;

pub const StructureType = enum(u8) {
    loop = ' ',
    alpha_helix = 'H',
    beta_bridge = 'B',
    strand = 'E',
    helix_3 = 'G',
    helix_5 = 'I',
    helix_pp2 = 'P',
    turn = 'T',
    bend = 'S',

    /// Canonical 1-letter DSSP code using `C` for coil/loop (for CLI/QC summaries).
    pub fn codeC(self: StructureType) u8 {
        return if (self == .loop) 'C' else @backingInt(self);
    }

    /// Classic mkdssp code using `' '` for loop.
    pub fn codeDssp(self: StructureType) u8 {
        return @backingInt(self);
    }
};

pub const HelixType = enum(u2) {
    helix_3_10 = 0,
    alpha = 1,
    pi = 2,
    pp = 3,

    pub fn stride(self: HelixType) usize {
        return switch (self) {
            .helix_3_10 => 3,
            .alpha => 4,
            .pi => 5,
            .pp => 3,
        };
    }
};

pub const HelixPos = enum(u3) { none = 0, start = 1, end = 2, start_and_end = 3, middle = 4 };
pub const BridgeType = enum(u2) { none = 0, parallel = 1, anti_parallel = 2 };
pub const ChainBreakType = enum(u2) { none = 0, new_chain = 1, gap = 2 };

pub const HBond = struct {
    residue_index: ?u32 = null,
    energy: f32 = 0.0,
};

pub const Config = struct {
    pp_stretch: u32 = 3,
    prefer_pi_helices: bool = true,
};

pub const ResidueDssp = struct {
    struct_res_idx: u32,
    chain_idx: u32,
    seq_id: i32,
    ins_code: u8,
    number: u32,
    is_pro: bool,
    n: Vec3f,
    ca: Vec3f,
    c: Vec3f,
    o: Vec3f,
    h: Vec3f = .{},
    phi: ?f32 = null,
    psi: ?f32 = null,
    omega: ?f32 = null,
    kappa: ?f32 = null,
    alpha: ?f32 = null,
    tco: ?f32 = null,
    hbond_donor: [2]HBond = .{ .{}, .{} },
    hbond_acceptor: [2]HBond = .{ .{}, .{} },
    secondary_structure: StructureType = .loop,
    helix_flags: [4]HelixPos = .{ .none, .none, .none, .none },
    bend: bool = false,
    sheet: u32 = 0,
    strand: u32 = 0,
    chain_break: ChainBreakType = .none,
    ss_bridge_nr: u16 = 0,

    pub fn getHelixFlag(self: *const ResidueDssp, ht: HelixType) HelixPos {
        return self.helix_flags[@backingInt(ht)];
    }
    pub fn setHelixFlag(self: *ResidueDssp, ht: HelixType, pos: HelixPos) void {
        self.helix_flags[@backingInt(ht)] = pos;
    }
    pub fn isHelixStart(self: *const ResidueDssp, ht: HelixType) bool {
        const f = self.getHelixFlag(ht);
        return f == .start or f == .start_and_end;
    }
};

pub const Statistics = struct {
    total_residues: u32 = 0,
    chain_breaks: u32 = 0,
    hbond_count: u32 = 0,
    counts: [9]u32 = @splat(0),

    pub fn getCount(self: *const Statistics, st: StructureType) u32 {
        return self.counts[stIdx(st)];
    }

    pub fn helixFraction(self: *const Statistics) f64 {
        if (self.total_residues == 0) return 0.0;
        const h = self.getCount(.alpha_helix) + self.getCount(.helix_3) + self.getCount(.helix_5);
        return @as(f64, @floatFromInt(h)) / @as(f64, @floatFromInt(self.total_residues));
    }

    pub fn sheetFraction(self: *const Statistics) f64 {
        if (self.total_residues == 0) return 0.0;
        const b = self.getCount(.strand) + self.getCount(.beta_bridge);
        return @as(f64, @floatFromInt(b)) / @as(f64, @floatFromInt(self.total_residues));
    }

    pub fn coilFraction(self: *const Statistics) f64 {
        if (self.total_residues == 0) return 0.0;
        const c = self.total_residues - (self.getCount(.alpha_helix) + self.getCount(.helix_3) + self.getCount(.helix_5) + self.getCount(.strand) + self.getCount(.beta_bridge));
        return @as(f64, @floatFromInt(c)) / @as(f64, @floatFromInt(self.total_residues));
    }

    fn stIdx(st: StructureType) usize {
        return switch (st) {
            .loop => 0,
            .alpha_helix => 1,
            .beta_bridge => 2,
            .strand => 3,
            .helix_3 => 4,
            .helix_5 => 5,
            .helix_pp2 => 6,
            .turn => 7,
            .bend => 8,
        };
    }
};

pub const Result = struct {
    allocator: Allocator,
    residues: []ResidueDssp,
    stats: Statistics,

    pub fn deinit(self: *Result) void {
        self.allocator.free(self.residues);
        self.* = undefined;
    }

    /// Return DSSP state string using `C` for coil/loop.
    pub fn stateStringC(self: *const Result, allocator: Allocator) ![]u8 {
        const buf = try allocator.alloc(u8, self.residues.len);
        for (self.residues, 0..) |r, i| buf[i] = r.secondary_structure.codeC();
        return buf;
    }
};

fn vecFromStruct(s: *const Structure, idx: u32) Vec3f {
    return .{
        .x = @floatCast(s.x[idx]),
        .y = @floatCast(s.y[idx]),
        .z = @floatCast(s.z[idx]),
    };
}

fn dihedralAngle(a: Vec3f, b: Vec3f, c: Vec3f, d: Vec3f) ?f32 {
    const b1 = b.sub(a);
    const b2 = c.sub(b);
    const b3 = d.sub(c);
    const n1 = b1.cross(b2);
    const n2 = b2.cross(b3);
    const n1_len = n1.length();
    const n2_len = n2.length();
    const b2_len = b2.length();
    if (n1_len < 1e-6 or n2_len < 1e-6 or b2_len < 1e-6) return null;
    const un1 = n1.scale(1.0 / n1_len);
    const un2 = n2.scale(1.0 / n2_len);
    const ub = b2.scale(1.0 / b2_len);
    const m1 = un1.cross(ub);
    const x = un1.dot(un2);
    const y = m1.dot(un2);
    // Match standard signed IUPAC convention (mkdssp sign matches atan2(-y, x)).
    return std.math.atan2(-y, x) * (180.0 / std.math.pi);
}

fn kappaAngle(ca_prev2: Vec3f, ca: Vec3f, ca_next2: Vec3f) ?f32 {
    const v1 = ca.sub(ca_prev2);
    const v2 = ca_next2.sub(ca);
    const l1 = v1.length();
    const l2 = v2.length();
    if (l1 < 1e-6 or l2 < 1e-6) return null;
    const cos_a = std.math.clamp(v1.dot(v2) / (l1 * l2), -1.0, 1.0);
    return std.math.acos(cos_a) * (180.0 / std.math.pi);
}

fn cosinusAngle(p1: Vec3f, p2: Vec3f, p3: Vec3f, p4: Vec3f) ?f32 {
    const v1 = p2.sub(p1);
    const v2 = p4.sub(p3);
    const l1 = v1.length();
    const l2 = v2.length();
    if (l1 < 1e-6 or l2 < 1e-6) return null;
    return std.math.clamp(v1.dot(v2) / (l1 * l2), -1.0, 1.0);
}

fn noChainBreak(residues: []const ResidueDssp, from: usize, to: usize) bool {
    if (from >= to) return true;
    const end = @min(to + 1, residues.len);
    for (residues[from + 1 .. end]) |r| {
        if (r.chain_break != .none) return false;
    }
    return true;
}

fn updateHBondPair(pair: *[2]HBond, partner_idx: u32, energy: f32) void {
    if (energy < pair[0].energy) {
        pair[1] = pair[0];
        pair[0] = .{ .residue_index = partner_idx, .energy = energy };
    } else if (energy < pair[1].energy) {
        pair[1] = .{ .residue_index = partner_idx, .energy = energy };
    }
}

fn calcHBondEnergy(residues: []ResidueDssp, donor_idx: u32, acceptor_idx: u32) void {
    const donor = &residues[donor_idx];
    const acceptor = &residues[acceptor_idx];
    if (donor.is_pro or donor_idx == acceptor_idx) return;

    const d_ho: f64 = @floatCast(donor.h.distance(acceptor.o));
    const d_hc: f64 = @floatCast(donor.h.distance(acceptor.c));
    const d_nc: f64 = @floatCast(donor.n.distance(acceptor.c));
    const d_no: f64 = @floatCast(donor.n.distance(acceptor.o));

    var energy: f64 = 0.0;
    if (d_ho < kMinimalDistance or d_hc < kMinimalDistance or d_nc < kMinimalDistance or d_no < kMinimalDistance) {
        energy = kMinHBondEnergyF32;
    } else {
        const kC: f64 = kCouplingConstantF32;
        energy = kC / d_ho - kC / d_hc + kC / d_nc - kC / d_no;
    }
    energy = @round(energy * 1000.0) / 1000.0;
    if (energy < kMinHBondEnergyF32) energy = kMinHBondEnergyF32;

    const e_f32: f32 = @floatCast(energy);
    updateHBondPair(&residues[donor_idx].hbond_acceptor, acceptor_idx, e_f32);
    updateHBondPair(&residues[acceptor_idx].hbond_donor, donor_idx, e_f32);
}

fn testBond(residues: []const ResidueDssp, donor_idx: u32, acceptor_idx: u32) bool {
    for (residues[donor_idx].hbond_acceptor) |hb| {
        if (hb.residue_index) |idx| {
            if (idx == acceptor_idx and hb.energy < kMaxHBondEnergyF32) return true;
        }
    }
    return false;
}

fn findNearPairs(allocator: Allocator, residues: []const ResidueDssp) ![][2]u32 {
    const n = residues.len;
    if (n < 2) return allocator.alloc([2]u32, 0);

    const pts = try allocator.alloc([3]f64, n);
    defer allocator.free(pts);
    for (residues, 0..) |r, i| {
        pts[i] = .{ @floatCast(r.ca.x), @floatCast(r.ca.y), @floatCast(r.ca.z) };
    }

    var pairs: std.ArrayList([2]u32) = .empty;
    errdefer pairs.deinit(allocator);
    const max_d2: f32 = @floatCast(kMinimalCADistance * kMinimalCADistance);

    if (try commons.spatial.Grid.init(allocator, pts, kMinimalCADistance)) |grid_val| {
        var grid = grid_val;
        defer grid.deinit(allocator);
        for (0..n) |i| {
            if (grid.neighbors(pts[i])) |it_val| {
                var it = it_val;
                while (it.next()) |j| {
                    if (j <= i) continue;
                    if (residues[i].ca.distanceSq(residues[j].ca) < max_d2) {
                        try pairs.append(allocator, .{ @intCast(i), j });
                    }
                }
            } else {
                for (i + 1..n) |j| {
                    if (residues[i].ca.distanceSq(residues[j].ca) < max_d2) {
                        try pairs.append(allocator, .{ @intCast(i), @intCast(j) });
                    }
                }
            }
        }
    } else {
        for (0..n) |i| {
            for (i + 1..n) |j| {
                if (residues[i].ca.distanceSq(residues[j].ca) < max_d2) {
                    try pairs.append(allocator, .{ @intCast(i), @intCast(j) });
                }
            }
        }
    }

    std.mem.sort([2]u32, pairs.items, {}, struct {
        fn lt(_: void, a: [2]u32, b: [2]u32) bool {
            if (a[0] != b[0]) return a[0] < b[0];
            return a[1] < b[1];
        }
    }.lt);

    return pairs.toOwnedSlice(allocator);
}

const Bridge = struct {
    bridge_type: BridgeType,
    sheet: u32 = 0,
    ladder: u32 = 0,
    chain_idx: u32 = 0,
    i_indices: std.ArrayList(u32) = .empty,
    j_indices: std.ArrayList(u32) = .empty,

    fn deinit(self: *Bridge, allocator: Allocator) void {
        self.i_indices.deinit(allocator);
        self.j_indices.deinit(allocator);
    }
    fn iBegin(self: *const Bridge) u32 {
        return self.i_indices.items[0];
    }
    fn iEnd(self: *const Bridge) u32 {
        return self.i_indices.items[self.i_indices.items.len - 1];
    }
    fn jBegin(self: *const Bridge) u32 {
        return self.j_indices.items[0];
    }
    fn jEnd(self: *const Bridge) u32 {
        return self.j_indices.items[self.j_indices.items.len - 1];
    }
};

fn testBridge(residues: []const ResidueDssp, i: u32, j: u32) BridgeType {
    const n: u32 = @intCast(residues.len);
    if (i == 0 or j == 0 or i + 1 >= n or j + 1 >= n) return .none;
    if (!noChainBreak(residues, i - 1, i + 1)) return .none;
    if (!noChainBreak(residues, j - 1, j + 1)) return .none;

    if ((testBond(residues, i + 1, j) and testBond(residues, j, i - 1)) or
        (testBond(residues, j + 1, i) and testBond(residues, i, j - 1)))
    {
        return .parallel;
    }
    if ((testBond(residues, i + 1, j - 1) and testBond(residues, j + 1, i - 1)) or
        (testBond(residues, j, i) and testBond(residues, i, j)))
    {
        return .anti_parallel;
    }
    return .none;
}

fn shares(a: []const u32, b: []const u32) bool {
    for (a) |va| {
        for (b) |vb| {
            if (va == vb) return true;
        }
    }
    return false;
}

fn bridgesLinked(a: *const Bridge, b: *const Bridge) bool {
    return shares(a.i_indices.items, b.i_indices.items) or
        shares(a.i_indices.items, b.j_indices.items) or
        shares(a.j_indices.items, b.i_indices.items) or
        shares(a.j_indices.items, b.j_indices.items);
}

fn calculateBetaSheets(allocator: Allocator, s: *const Structure, residues: []ResidueDssp, pairs: []const [2]u32) !void {
    var bridges: std.ArrayList(Bridge) = .empty;
    defer {
        for (bridges.items) |*b| b.deinit(allocator);
        bridges.deinit(allocator);
    }

    for (pairs) |pair| {
        const i = pair[0];
        const j = pair[1];
        const bt = testBridge(residues, i, j);
        if (bt == .none) continue;

        var extended = false;
        for (bridges.items) |*bridge| {
            if (bridge.bridge_type != bt) continue;
            if (i != bridge.iEnd() + 1) continue;
            if (bt == .parallel) {
                if (j == bridge.jEnd() + 1) {
                    try bridge.i_indices.append(allocator, i);
                    try bridge.j_indices.append(allocator, j);
                    extended = true;
                    break;
                }
            } else {
                if (j + 1 == bridge.jBegin()) {
                    try bridge.i_indices.append(allocator, i);
                    try bridge.j_indices.insert(allocator, 0, j);
                    extended = true;
                    break;
                }
            }
        }
        if (!extended) {
            var nb = Bridge{ .bridge_type = bt, .chain_idx = residues[i].chain_idx };
            try nb.i_indices.append(allocator, i);
            try nb.j_indices.append(allocator, j);
            try bridges.append(allocator, nb);
        }
    }

    const SortCtx = struct {
        st: *const Structure,
        fn lt(ctx: @This(), a: Bridge, b: Bridge) bool {
            const ca = ctx.st.chainName(a.chain_idx);
            const cb = ctx.st.chainName(b.chain_idx);
            const cmp = std.mem.order(u8, ca, cb);
            if (cmp != .eq) return cmp == .lt;
            if (a.iBegin() != b.iBegin()) return a.iBegin() < b.iBegin();
            if (a.i_indices.items.len != b.i_indices.items.len) return a.i_indices.items.len > b.i_indices.items.len;
            return a.jBegin() < b.jBegin();
        }
    };
    std.mem.sort(Bridge, bridges.items, SortCtx{ .st = s }, SortCtx.lt);

    // Merge bulges (matching mkdssp / zdssp).
    var bi: usize = 0;
    while (bi < bridges.items.len) : (bi += 1) {
        var bj: usize = bi + 1;
        while (bj < bridges.items.len) {
            if (bridges.items[bi].bridge_type != bridges.items[bj].bridge_type) {
                bj += 1;
                continue;
            }
            const ibi = bridges.items[bi].iBegin();
            const iei = bridges.items[bi].iEnd();
            const ibj = bridges.items[bj].iBegin();
            const iej = bridges.items[bj].iEnd();
            if (ibj > iei and ibj - iei >= 6) {
                bj += 1;
                continue;
            }
            if (iei >= ibj and ibi <= iej) {
                bj += 1;
                continue;
            }
            const jbi = bridges.items[bi].jBegin();
            const jei = bridges.items[bi].jEnd();
            const jbj = bridges.items[bj].jBegin();
            const jej = bridges.items[bj].jEnd();
            if (!noChainBreak(residues, @min(ibi, ibj), @max(iei, iej)) or
                !noChainBreak(residues, @min(jbi, jbj), @max(jei, jej)))
            {
                bj += 1;
                continue;
            }
            const is_bulge = if (bridges.items[bi].bridge_type == .parallel)
                (jbj >= jei and jbj - jei < 6 and ibj > iei and ibj - iei < 3) or (jbj >= jei and jbj - jei < 3)
            else
                (jbi >= jej and jbi - jej < 6 and ibj > iei and ibj - iei < 3) or (jbi >= jej and jbi - jej < 3);

            if (is_bulge) {
                try bridges.items[bi].i_indices.appendSlice(allocator, bridges.items[bj].i_indices.items);
                if (bridges.items[bi].bridge_type == .parallel) {
                    try bridges.items[bi].j_indices.appendSlice(allocator, bridges.items[bj].j_indices.items);
                } else {
                    var pos: usize = 0;
                    for (bridges.items[bj].j_indices.items) |idx| {
                        try bridges.items[bi].j_indices.insert(allocator, pos, idx);
                        pos += 1;
                    }
                }
                bridges.items[bj].deinit(allocator);
                _ = bridges.orderedRemove(bj);
            } else {
                bj += 1;
            }
        }
    }

    // Group connected ladders into sheets.
    const assigned = try allocator.alloc(bool, bridges.items.len);
    defer allocator.free(assigned);
    @memset(assigned, false);
    var ladder_id: u32 = 0;
    var sheet_id: u32 = 1;
    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(allocator);
    for (0..bridges.items.len) |start| {
        if (assigned[start]) continue;
        queue.clearRetainingCapacity();
        try queue.append(allocator, start);
        assigned[start] = true;
        var qi: usize = 0;
        while (qi < queue.items.len) : (qi += 1) {
            const a = queue.items[qi];
            for (0..bridges.items.len) |b_idx| {
                if (assigned[b_idx]) continue;
                if (bridgesLinked(&bridges.items[a], &bridges.items[b_idx])) {
                    assigned[b_idx] = true;
                    try queue.append(allocator, b_idx);
                }
            }
        }
        for (queue.items) |idx| {
            bridges.items[idx].sheet = sheet_id;
            bridges.items[idx].ladder = ladder_id;
            ladder_id += 1;
        }
        sheet_id += 1;
    }

    // Assign E / B.
    for (bridges.items) |*bridge| {
        const ss: StructureType = if (bridge.i_indices.items.len > 1) .strand else .beta_bridge;
        var idx = bridge.iBegin();
        while (idx <= bridge.iEnd()) : (idx += 1) {
            if (residues[idx].secondary_structure != .strand) residues[idx].secondary_structure = ss;
            residues[idx].sheet = bridge.sheet;
        }
        var jdx = @min(bridge.jBegin(), bridge.jEnd());
        const j_max = @max(bridge.jBegin(), bridge.jEnd());
        while (jdx <= j_max) : (jdx += 1) {
            if (residues[jdx].secondary_structure != .strand) residues[jdx].secondary_structure = ss;
            residues[jdx].sheet = bridge.sheet;
        }
    }

    var strand_nr: u32 = 0;
    var sid: u32 = 1;
    while (sid < sheet_id) : (sid += 1) {
        var last_nr: i64 = -2;
        for (residues) |*res| {
            if (res.sheet != sid) continue;
            if (@as(i64, @intCast(res.number)) != last_nr + 1) strand_nr += 1;
            res.strand = strand_nr;
            last_nr = @intCast(res.number);
        }
    }
}

fn calculateAlphaHelices(residues: []ResidueDssp, prefer_pi: bool) void {
    const n = residues.len;
    if (n < 4) return;
    const htypes = [_]HelixType{ .helix_3_10, .alpha, .pi };
    for (htypes) |ht| {
        const stride = ht.stride();
        for (0..n) |i| {
            if (i + stride >= n) break;
            if (!noChainBreak(residues, i, i + stride)) continue;
            if (!testBond(residues, @intCast(i + stride), @intCast(i))) continue;
            residues[i + stride].setHelixFlag(ht, if (residues[i + stride].getHelixFlag(ht) == .start) .start_and_end else .end);
            for (i + 1..i + stride) |j| {
                if (residues[j].getHelixFlag(ht) == .none) residues[j].setHelixFlag(ht, .middle);
            }
            residues[i].setHelixFlag(ht, if (residues[i].getHelixFlag(ht) == .end) .start_and_end else .start);
        }
    }
    for (residues) |*res| {
        if (res.kappa) |k| res.bend = k > 70.0;
    }
    if (n >= 5) {
        for (1..n) |i| {
            if (i + 4 >= n) break;
            if (residues[i].isHelixStart(.alpha) and residues[i - 1].isHelixStart(.alpha)) {
                for (i..i + 4) |j| residues[j].secondary_structure = .alpha_helix;
            }
        }
    }
    if (n >= 4) {
        for (1..n) |i| {
            if (i + 3 >= n) break;
            if (residues[i].isHelixStart(.helix_3_10) and residues[i - 1].isHelixStart(.helix_3_10)) {
                var ok = true;
                for (i..i + 3) |j| {
                    const ss = residues[j].secondary_structure;
                    if (ss != .loop and ss != .helix_3) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    for (i..i + 3) |j| residues[j].secondary_structure = .helix_3;
                }
            }
        }
    }
    if (n >= 6) {
        for (1..n) |i| {
            if (i + 5 >= n) break;
            if (residues[i].isHelixStart(.pi) and residues[i - 1].isHelixStart(.pi)) {
                var ok = true;
                for (i..i + 5) |j| {
                    const ss = residues[j].secondary_structure;
                    if (ss == .loop or ss == .helix_5 or (prefer_pi and ss == .alpha_helix)) continue;
                    ok = false;
                    break;
                }
                if (ok) {
                    for (i..i + 5) |j| residues[j].secondary_structure = .helix_5;
                }
            }
        }
    }
    for (1..n) |i| {
        if (i + 1 >= n) break;
        if (residues[i].secondary_structure != .loop) continue;
        var is_turn = false;
        for (htypes) |ht| {
            const stride = ht.stride();
            for (1..stride) |k| {
                if (i >= k and residues[i - k].isHelixStart(ht)) {
                    is_turn = true;
                    break;
                }
            }
            if (is_turn) break;
        }
        if (is_turn) {
            residues[i].secondary_structure = .turn;
        } else if (residues[i].bend) {
            residues[i].secondary_structure = .bend;
        }
    }
}

fn calculatePPHelices(residues: []ResidueDssp, stretch: u32) void {
    const n = residues.len;
    if (n < 3) return;
    const phi_min: f32 = -75.0 - 29.0;
    const phi_max: f32 = -75.0 + 29.0;
    const psi_min: f32 = 145.0 - 29.0;
    const psi_max: f32 = 145.0 + 29.0;
    for (1..n) |i| {
        if (i + stretch >= n) break;
        var ok = true;
        for (0..stretch) |k| {
            const phi = residues[i + k].phi orelse 360.0;
            const psi = residues[i + k].psi orelse 360.0;
            if (phi < phi_min or phi > phi_max or psi < psi_min or psi > psi_max) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        for (0..stretch) |k| {
            const idx = i + k;
            if (residues[idx].secondary_structure == .loop) {
                residues[idx].secondary_structure = .helix_pp2;
            }
        }
    }
}

/// Run full DSSP secondary-structure assignment directly on a parsed `Structure`.
pub fn calculate(allocator: Allocator, s: *const Structure, config: Config) !Result {
    // Filter to complete protein residues (N, CA, C, O present), deduplicating by (chain, seq_id, ins_code).
    const SeenKey = struct { chain_idx: u32, seq_id: i32, ins_code: u8 };
    var seen: std.AutoHashMapUnmanaged(SeenKey, void) = .empty;
    defer seen.deinit(allocator);

    var list: std.ArrayList(ResidueDssp) = .empty;
    errdefer list.deinit(allocator);

    for (0..s.residueCount()) |r| {
        if (!s.res_is_protein[r]) continue;
        const ni = s.res_n[r];
        const cai = s.res_ca[r];
        const ci = s.res_c[r];
        const oi = s.res_o[r];
        if (ni == Structure.null_atom or cai == Structure.null_atom or ci == Structure.null_atom or oi == Structure.null_atom) continue;

        const key = SeenKey{
            .chain_idx = s.res_chain[r],
            .seq_id = s.res_seq_id[r],
            .ins_code = s.res_ins_code[r],
        };
        const gop = try seen.getOrPut(allocator, key);
        if (gop.found_existing) continue;

        const is_pro = std.ascii.eqlIgnoreCase(s.resCompId(r), "PRO") or std.ascii.eqlIgnoreCase(s.resCompId(r), "HYP");
        try list.append(allocator, .{
            .struct_res_idx = @intCast(r),
            .chain_idx = s.res_chain[r],
            .seq_id = s.res_seq_id[r],
            .ins_code = s.res_ins_code[r],
            .number = @intCast(list.items.len),
            .is_pro = is_pro,
            .n = vecFromStruct(s, ni),
            .ca = vecFromStruct(s, cai),
            .c = vecFromStruct(s, ci),
            .o = vecFromStruct(s, oi),
        });
    }

    const residues = try list.toOwnedSlice(allocator);
    errdefer allocator.free(residues);

    // Chain breaks.
    if (residues.len > 1) {
        for (1..residues.len) |i| {
            const prev = &residues[i - 1];
            const cur = &residues[i];
            if (!std.mem.eql(u8, s.chainName(prev.chain_idx), s.chainName(cur.chain_idx))) {
                cur.chain_break = .new_chain;
            } else if (prev.c.distance(cur.n) > kMaxPeptideBondLength) {
                cur.chain_break = .gap;
            }
        }
    }

    // Amide hydrogen placement (matches mkdssp).
    for (residues, 0..) |*res, i| {
        if (i == 0 or res.chain_break != .none or res.is_pro) {
            res.h = .{};
            continue;
        }
        const co = residues[i - 1].o.sub(residues[i - 1].c);
        const co_len = co.length();
        if (co_len < 1e-6) {
            res.h = .{};
            continue;
        }
        res.h = res.n.sub(co.scale(1.0 / co_len));
    }

    // Backbone geometry.
    const n = residues.len;
    for (residues, 0..) |*res, i| {
        if (i > 0 and res.chain_break == .none) {
            res.phi = dihedralAngle(residues[i - 1].c, res.n, res.ca, res.c);
            res.tco = cosinusAngle(res.c, res.o, residues[i - 1].c, residues[i - 1].o);
        }
        if (i + 1 < n and residues[i + 1].chain_break == .none) {
            res.psi = dihedralAngle(res.n, res.ca, res.c, residues[i + 1].n);
            res.omega = dihedralAngle(res.ca, res.c, residues[i + 1].n, residues[i + 1].ca);
        }
        if (i > 0 and i + 2 < n and noChainBreak(residues, i - 1, i + 2)) {
            res.alpha = dihedralAngle(residues[i - 1].ca, res.ca, residues[i + 1].ca, residues[i + 2].ca);
        }
        if (i >= 2 and i + 2 < n and noChainBreak(residues, i - 2, i + 2)) {
            res.kappa = kappaAngle(residues[i - 2].ca, res.ca, residues[i + 2].ca);
        }
    }

    // Disulfide bridges.
    var ss_nr: u16 = 0;
    for (s.disulfides) |b| {
        const c1 = s.str_pool[b.chain1 .. b.chain1 + b.chain1_len];
        const c2 = s.str_pool[b.chain2 .. b.chain2 + b.chain2_len];
        var idx1: ?usize = null;
        var idx2: ?usize = null;
        for (residues, 0..) |res, idx| {
            const cn = s.chainName(res.chain_idx);
            if (idx1 == null and res.seq_id == b.seq1 and std.mem.eql(u8, cn, c1)) idx1 = idx;
            if (idx2 == null and res.seq_id == b.seq2 and std.mem.eql(u8, cn, c2)) idx2 = idx;
        }
        if (idx1 != null and idx2 != null) {
            ss_nr += 1;
            residues[idx1.?].ss_bridge_nr = ss_nr;
            residues[idx2.?].ss_bridge_nr = ss_nr;
        }
    }

    // Near pairs + H-bond energies.
    const near_pairs = try findNearPairs(allocator, residues);
    defer allocator.free(near_pairs);

    for (near_pairs) |pair| {
        calcHBondEnergy(residues, pair[0], pair[1]);
        if (pair[1] != pair[0] + 1) {
            calcHBondEnergy(residues, pair[1], pair[0]);
        }
    }

    // Beta sheets, helices, PPII.
    try calculateBetaSheets(allocator, s, residues, near_pairs);
    calculateAlphaHelices(residues, config.prefer_pi_helices);
    calculatePPHelices(residues, config.pp_stretch);

    // Statistics.
    var stats = Statistics{ .total_residues = @intCast(residues.len) };
    for (residues) |res| {
        if (res.chain_break != .none) stats.chain_breaks += 1;
        stats.counts[Statistics.stIdx(res.secondary_structure)] += 1;
        for (res.hbond_acceptor) |hb| {
            if (hb.residue_index != null and hb.energy < kMaxHBondEnergyF32) stats.hbond_count += 1;
        }
    }

    return .{
        .allocator = allocator,
        .residues = residues,
        .stats = stats,
    };
}

test "dssp assigns alpha helix on ideal poly-ALA helix" {
    // Build a 12-residue ideal right-handed alpha helix backbone.
    var pdb: std.Io.Writer.Allocating = .init(std.testing.allocator);
    defer pdb.deinit();
    const w = &pdb.writer;
    const rad_per_res: f64 = 100.0 * std.math.pi / 180.0;
    const rise: f64 = 1.5;
    const r_ca: f64 = 2.3;
    var serial: usize = 1;
    for (0..12) |i| {
        const t = @as(f64, @floatFromInt(i)) * rad_per_res;
        const z = @as(f64, @floatFromInt(i)) * rise;
        const ca = [3]f64{ r_ca * @cos(t), r_ca * @sin(t), z };
        const n = [3]f64{ 2.15 * @cos(t - 0.35), 2.15 * @sin(t - 0.35), z - 0.52 };
        const c = [3]f64{ 2.15 * @cos(t + 0.35), 2.15 * @sin(t + 0.35), z + 0.52 };
        const o = [3]f64{ 2.25 * @cos(t + 0.35), 2.25 * @sin(t + 0.35), z + 1.75 };
        const names = [_][]const u8{ "N", "CA", "C", "O" };
        const pts = [_][3]f64{ n, ca, c, o };
        const elems = [_][]const u8{ "N", "C", "C", "O" };
        for (names, pts, elems) |nm, pt, el| {
            try w.print("ATOM  {d:>5}  {s:<3} ALA A{d:>4}    {d:>8.3}{d:>8.3}{d:>8.3}  1.00 90.00           {s}\n", .{ serial, nm, i + 1, pt[0], pt[1], pt[2], el });
            serial += 1;
        }
    }
    var s = try structure_mod.parseBytes(std.testing.allocator, "helix.pdb", pdb.written(), .{});
    defer s.deinit();
    var res = try calculate(std.testing.allocator, &s, .{});
    defer res.deinit();
    try std.testing.expectEqual(@as(u32, 12), res.stats.total_residues);
    try std.testing.expect(res.stats.getCount(.alpha_helix) >= 6);
}

test "dssp computes kappa bend across non-consecutive auth_seq_id when backbone is continuous" {
    // 5 residues with a homology numbering jump (34 -> 37) but continuous < 2.5 A peptide bonds
    // and a sharp > 70 deg CA virtual bend at residue 3 (index 2).
    const pdb =
        \\ATOM      1  N   ALA A  32      -4.000   0.000   0.000  1.00 20.00           N
        \\ATOM      2  CA  ALA A  32      -3.800   0.000   0.000  1.00 20.00           C
        \\ATOM      3  C   ALA A  32      -3.000   0.000   0.000  1.00 20.00           C
        \\ATOM      4  O   ALA A  32      -3.000   1.200   0.000  1.00 20.00           O
        \\ATOM      5  N   ALA A  33      -2.000   0.000   0.000  1.00 20.00           N
        \\ATOM      6  CA  ALA A  33      -1.800   0.000   0.000  1.00 20.00           C
        \\ATOM      7  C   ALA A  33      -1.000   0.000   0.000  1.00 20.00           C
        \\ATOM      8  O   ALA A  33      -1.000   1.200   0.000  1.00 20.00           O
        \\ATOM      9  N   GLY A  34      -0.200   0.000   0.000  1.00 20.00           N
        \\ATOM     10  CA  GLY A  34       0.000   0.000   0.000  1.00 20.00           C
        \\ATOM     11  C   GLY A  34       0.000   0.800   0.000  1.00 20.00           C
        \\ATOM     12  O   GLY A  34       1.200   0.800   0.000  1.00 20.00           O
        \\ATOM     13  N   SER A  37       0.000   1.800   0.000  1.00 20.00           N
        \\ATOM     14  CA  SER A  37       0.000   2.000   0.000  1.00 20.00           C
        \\ATOM     15  C   SER A  37       0.000   2.800   0.000  1.00 20.00           C
        \\ATOM     16  O   SER A  37       1.200   2.800   0.000  1.00 20.00           O
        \\ATOM     17  N   TYR A  38       0.000   3.800   0.000  1.00 20.00           N
        \\ATOM     18  CA  TYR A  38       0.000   4.000   0.000  1.00 20.00           C
        \\ATOM     19  C   TYR A  38       0.000   4.800   0.000  1.00 20.00           C
        \\ATOM     20  O   TYR A  38       1.200   4.800   0.000  1.00 20.00           O
        \\END
        \\
    ;
    var s = try structure_mod.parseBytes(std.testing.allocator, "jump.pdb", pdb, .{});
    defer s.deinit();
    var res = try calculate(std.testing.allocator, &s, .{});
    defer res.deinit();
    try std.testing.expectEqual(@as(u32, 5), res.stats.total_residues);
    try std.testing.expect(res.residues[2].kappa != null);
    try std.testing.expectApproxEqAbs(@as(f32, 90.0), res.residues[2].kappa.?, 0.1);
    try std.testing.expect(res.residues[2].bend);
}
