//! Interface analysis & buried surface area (BSA) powered directly by `zsasa`
//! and `contact.zig` — passing plain coordinate/radius slices across module boundaries
//! to avoid diamond-type collisions with `zsasa`'s internal `zbiokit_commons@v0.2.1`.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zsasa = @import("zsasa");
const structure_mod = @import("structure.zig");
const contact = @import("contact.zig");
const Structure = structure_mod.Structure;

pub const InterfaceSummary = struct {
    total_sasa: f64 = 0.0,
    /// Sum of per-chain monomer SASAs (for multi-chain complexes).
    sum_monomer_sasa: f64 = 0.0,
    /// Buried surface area: `sum_monomer_sasa - total_sasa` (total across all chain pairs).
    bsa: f64 = 0.0,
    n_chains: usize = 0,
    n_interface_residues: usize = 0,
    n_interface_contacts: usize = 0,
    interactions: contact.InteractionCounts = .{},
};

/// Compute total Shrake-Rupley SASA directly via `zsasa` library using plain slices.
pub fn computeSasaTotal(allocator: Allocator, s: *const Structure, chain_name_filter: ?[]const u8, n_points: u32, probe_radius: f64) !f64 {
    var count: usize = 0;
    for (0..s.atomCount()) |i| {
        if (structure_mod.isHydrogenElement(s.atomElement(i))) continue;
        if (chain_name_filter) |cf| {
            if (!std.mem.eql(u8, s.resChainId(s.atom_res[i]), cf)) continue;
        }
        count += 1;
    }
    if (count == 0) return 0.0;

    const xs = try allocator.alloc(f64, count);
    const ys = try allocator.alloc(f64, count);
    const zs = try allocator.alloc(f64, count);
    const rs = try allocator.alloc(f64, count);
    var idx: usize = 0;
    for (0..s.atomCount()) |i| {
        const el = s.atomElement(i);
        if (structure_mod.isHydrogenElement(el)) continue;
        if (chain_name_filter) |cf| {
            if (!std.mem.eql(u8, s.resChainId(s.atom_res[i]), cf)) continue;
        }
        xs[idx] = s.x[i];
        ys[idx] = s.y[i];
        zs[idx] = s.z[i];
        rs[idx] = contact.vdwRadius(el);
        idx += 1;
    }

    var input = zsasa.types.AtomInput{
        .x = xs,
        .y = ys,
        .z = zs,
        .r = rs,
        .allocator = allocator,
    };
    defer input.deinit();

    var res = try zsasa.shrake_rupley.calculateSasa(allocator, input, .{
        .n_points = n_points,
        .probe_radius = probe_radius,
    });
    defer res.deinit();
    return res.total_area;
}

/// Analyze complex total SASA, inter-chain BSA (via `zsasa`), interface residues,
/// and inter-chain non-covalent interactions (H-bonds, salt bridges, π-stacking,
/// hydrophobic contacts, metal coordination).
pub fn analyze(allocator: Allocator, s: *const Structure, n_points: u32, probe_radius: f64) !InterfaceSummary {
    return analyzeOptions(allocator, s, n_points, probe_radius, false, null);
}

pub fn analyzeOptions(
    allocator: Allocator,
    s: *const Structure,
    n_points: u32,
    probe_radius: f64,
    with_h: bool,
    ph: ?f32,
) !InterfaceSummary {
    const total_sasa = try computeSasaTotal(allocator, s, null, n_points, probe_radius);

    // Group by unique chain name containing at least one heavy atom.
    var active_chains: std.ArrayList([]const u8) = .empty;
    defer active_chains.deinit(allocator);
    for (0..s.chainCount()) |ci| {
        var has_heavy = false;
        var r = s.chain_res_start[ci];
        while (r < s.chain_res_end[ci]) : (r += 1) {
            var ai = s.res_atom_start[r];
            while (ai < s.res_atom_end[r]) : (ai += 1) {
                if (!structure_mod.isHydrogenElement(s.atomElement(ai))) {
                    has_heavy = true;
                    break;
                }
            }
            if (has_heavy) break;
        }
        if (!has_heavy) continue;
        const cname = s.chainName(ci);
        var dup = false;
        for (active_chains.items) |prev| {
            if (std.mem.eql(u8, prev, cname)) {
                dup = true;
                break;
            }
        }
        if (!dup) try active_chains.append(allocator, cname);
    }

    var summary = InterfaceSummary{
        .total_sasa = total_sasa,
        .sum_monomer_sasa = total_sasa,
        .bsa = 0.0,
        .n_chains = active_chains.items.len,
    };

    if (active_chains.items.len >= 2) {
        var sum_mono: f64 = 0.0;
        for (active_chains.items) |ci| {
            sum_mono += try computeSasaTotal(allocator, s, ci, n_points, probe_radius);
        }
        summary.sum_monomer_sasa = sum_mono;
        summary.bsa = @max(0.0, sum_mono - total_sasa);

        const ic = try contact.atomContacts(allocator, s, 4.5, .inter_chain, true);
        defer allocator.free(ic);
        summary.n_interface_contacts = ic.len;

        var iface_res: std.AutoHashMapUnmanaged(u32, void) = .empty;
        defer iface_res.deinit(allocator);
        for (ic) |c| {
            try iface_res.put(allocator, s.atom_res[c.a], {});
            try iface_res.put(allocator, s.atom_res[c.b], {});
        }
        summary.n_interface_residues = iface_res.count();

        var inter = if (with_h) blk: {
            var hs = try contact.protonateInMemory(allocator, s, ph, true);
            defer hs.deinit();
            break :blk try contact.detectInteractionsWithH(allocator, &hs, .inter_chain);
        } else try contact.detectInteractions(allocator, s, .inter_chain);
        defer inter.deinit();
        summary.interactions = inter.counts;
    }

    return summary;
}

test "computeSasaTotal matches 4*pi*(r+probe)^2 for single atom" {
    const pdb =
        \\ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
        \\END
        \\
    ;
    var s = try structure_mod.parseBytes(std.testing.allocator, "one.pdb", pdb, .{});
    defer s.deinit();
    const sasa = try computeSasaTotal(std.testing.allocator, &s, null, 400, 1.4);
    const expected = 4.0 * std.math.pi * (1.70 + 1.4) * (1.70 + 1.4);
    try std.testing.expectApproxEqRel(expected, sasa, 0.02);
}
