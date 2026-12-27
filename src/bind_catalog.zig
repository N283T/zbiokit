//! Label-free, zero-bias whole-PDB binding-event catalog & multi-conformer
//! altloc differential extractor (`zbiokit catalog`).
//!
//! Reads canonical `zprep` BinaryCIF (`.bcif` / `.bcif.gz`) files via lazy
//! column decoding (`zbiokit_commons.io.bcif.column.Container`) and extracts
//! every non-water binding event (small molecules, cofactors, crystallization
//! additives, metals/ions, branched glycans, short peptides <= 25 aa, and
//! protein-bound nucleic acids) across all biological-assembly conformer models.
//!
//! Explicitly separates objective structural facts:
//! - Receptor context (`n_contact_chains_4_5a`, `n_contact_entities_4_5a`,
//!   `interchain_direct_contacts_4_5a`, `has_internal_missing_near_pocket`)
//! - Interaction facts (`is_covalent`, `covale_partner_res`, `has_metal_bridge`,
//!   `n_bridging_waters`, `min_dist_to_receptor`, `n_lining_res_4_5a/6_0a`)
//! - Ligand facts (`ligand_kind`, `ligand_comp_id`, `ligand_heavy_atoms`,
//!   `ligand_n_residues`, `ligand_is_cyclic`, `ligand_prd_id`, centroid)
//! - Multi-conformer altloc/NMR diffs (`models_present`, `ligand_changes_across_models`,
//!   `alt_ligand_comp_id`, `ligand_max_shift_a`, `lining_jaccard_min`,
//!   `bridging_water_delta`)

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const bcif_col = commons.io.bcif.column;
const compress = commons.io.compress;
const spatial = commons.spatial;
const thread = commons.thread;
const jsonl = commons.io.jsonl;

pub const CatalogConfig = struct {
    contact_cutoff: f64 = 4.5,
    outer_cutoff: f64 = 6.0,
    water_cutoff: f64 = 3.5,
    metal_ligand_cutoff: f64 = 4.5,
    metal_receptor_cutoff: f64 = 3.0,
    missing_near_cutoff: f64 = 10.0,
    peptide_max_res: usize = 25,
    max_file_bytes: usize = 2 * 1024 * 1024 * 1024,
    threads: usize = 0,
    fail_fast: bool = false,
};

pub const LigandKind = enum(u8) {
    small_mol,
    ion_metal,
    branched_glycan,
    peptide,
    nucleic_acid,

    pub fn name(self: LigandKind) []const u8 {
        return switch (self) {
            .small_mol => "small_mol",
            .ion_metal => "ion_metal",
            .branched_glycan => "branched_glycan",
            .peptide => "peptide",
            .nucleic_acid => "nucleic_acid",
        };
    }
};

const EntityKind = enum(u8) {
    polymer,
    non_polymer,
    branched,
    water,
    unknown,

    fn parse(s: []const u8) EntityKind {
        if (std.ascii.eqlIgnoreCase(s, "polymer")) return .polymer;
        if (std.ascii.eqlIgnoreCase(s, "non-polymer")) return .non_polymer;
        if (std.ascii.eqlIgnoreCase(s, "branched")) return .branched;
        if (std.ascii.eqlIgnoreCase(s, "water")) return .water;
        return .unknown;
    }
};

const PolyKind = enum(u8) {
    none,
    polypeptide,
    nucleic,
    other,

    fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
        if (needle.len == 0 or haystack.len < needle.len) return false;
        for (0..haystack.len - needle.len + 1) |i| {
            if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
        }
        return false;
    }

    fn parse(s: []const u8) PolyKind {
        if (s.len == 0 or std.ascii.eqlIgnoreCase(s, "none")) return .none;
        if (std.ascii.startsWithIgnoreCase(s, "polypeptide")) return .polypeptide;
        if (containsIgnoreCase(s, "ribonucleotide")) return .nucleic;
        return .other;
    }
};

const SubunitMeta = struct {
    id: u32,
    label: []const u8,
    entity_id: []const u8,
    entity_type: EntityKind,
    poly_type: PolyKind,
    same_type_unit_id: u32,
    covalent_unit_id: u32,
    prd_id: []const u8,
    is_cyclic: bool,
};

const MissingSpanMeta = struct {
    subunit_id: u32,
    seq_start: i32,
    seq_end: i32,
    length: u32,
    is_internal: bool,
};

const CovaleEdge = struct {
    asym1: []const u8,
    comp1: []const u8,
    seq1: i32,
    asym2: []const u8,
    comp2: []const u8,
    seq2: i32,
};

const AtomRec = struct {
    x: f64,
    y: f64,
    z: f64,
    seq_id: i32,
    auth_seq_id: i32,
    model_num: i32,
    subunit_id: u32,
    same_type_unit_id: u32,
    covalent_unit_id: u32,
    comp_id: []const u8,
    elem: []const u8,
    atom_name: []const u8,
    is_water: bool,
    is_metal_elem: bool,
};

const ResidueKey = struct {
    subunit_id: u32,
    auth_seq_id: i32,
};

const ResPairKey = struct {
    s1: u32,
    r1: i32,
    s2: u32,
    r2: i32,
};

const ModelEvent = struct {
    unit_key: u64, // encodes (kind_tag, id) for matching across models
    kind: LigandKind,
    comp_id: []const u8,
    asym_id: []const u8,
    prd_id: []const u8,
    is_cyclic: bool,
    n_residues: u32,
    n_heavy_atoms: u32,
    centroid: [3]f64,
    radius: f64,
    min_dist: f64,
    n_lining_4_5: u32,
    n_lining_6_0: u32,
    n_contact_chains: u32,
    n_contact_entities: u32,
    interchain_direct_contacts: u32,
    is_covalent: bool,
    covale_partner_res: []const u8,
    has_metal_bridge: bool,
    metal_elem: []const u8,
    n_bridging_waters: u32,
    has_internal_missing_near: bool,
    nearest_missing_span_len: u32,
    lining_4_5: []ResidueKey,
    contact_chains_csv: []const u8,
};

const DiffModelSnapshot = struct {
    model_num: i32,
    present: bool,
    comp_id: []const u8,
    shift_a: f64,
    lining_jaccard: f64,
    n_lining_4_5: u32,
    n_bridging_waters: u32,
};

pub const FileScanStats = struct {
    n_events: usize = 0,
    n_diff_events: usize = 0,
    n_models: usize = 0,
};

fn isHydrogenElem(e: []const u8) bool {
    return (e.len == 1 and (e[0] == 'H' or e[0] == 'h' or e[0] == 'D' or e[0] == 'd'));
}

fn isWaterComp(c: []const u8) bool {
    return std.ascii.eqlIgnoreCase(c, "HOH") or
        std.ascii.eqlIgnoreCase(c, "DOD") or
        std.ascii.eqlIgnoreCase(c, "WAT");
}

fn isMetalElement(e: []const u8) bool {
    const metals = [_][]const u8{
        "LI", "BE", "NA", "MG", "AL", "K",  "CA", "SC", "TI", "V",  "CR", "MN", "FE", "CO", "NI", "CU", "ZN", "GA",
        "RB", "SR", "Y",  "ZR", "MO", "RU", "RH", "PD", "AG", "CD", "IN", "SN", "CS", "BA", "LA", "CE", "PR", "ND",
        "SM", "EU", "GD", "TB", "DY", "HO", "ER", "TM", "YB", "LU", "W",  "RE", "OS", "IR", "PT", "AU", "HG", "TL",
        "PB", "BI", "U",
    };
    for (metals) |m| {
        if (std.ascii.eqlIgnoreCase(e, m)) return true;
    }
    return false;
}

inline fn distSq(a: [3]f64, b: [3]f64) f64 {
    const dx = a[0] - b[0];
    const dy = a[1] - b[1];
    const dz = a[2] - b[2];
    return dx * dx + dy * dy + dz * dz;
}

fn sortUniqueResidues(list: *std.ArrayListUnmanaged(ResidueKey)) void {
    if (list.items.len <= 1) return;
    std.mem.sort(ResidueKey, list.items, {}, struct {
        fn lt(_: void, a: ResidueKey, b: ResidueKey) bool {
            if (a.subunit_id != b.subunit_id) return a.subunit_id < b.subunit_id;
            return a.auth_seq_id < b.auth_seq_id;
        }
    }.lt);
    var out_len: usize = 1;
    for (list.items[1..]) |rk| {
        const prev = list.items[out_len - 1];
        if (rk.subunit_id != prev.subunit_id or rk.auth_seq_id != prev.auth_seq_id) {
            list.items[out_len] = rk;
            out_len += 1;
        }
    }
    list.items.len = out_len;
}

fn residueJaccardSorted(a: []const ResidueKey, b: []const ResidueKey) f64 {
    if (a.len == 0 and b.len == 0) return 1.0;
    if (a.len == 0 or b.len == 0) return 0.0;
    var i: usize = 0;
    var j: usize = 0;
    var inter: usize = 0;
    while (i < a.len and j < b.len) {
        const ra = a[i];
        const rb = b[j];
        if (ra.subunit_id == rb.subunit_id and ra.auth_seq_id == rb.auth_seq_id) {
            inter += 1;
            i += 1;
            j += 1;
        } else if (ra.subunit_id < rb.subunit_id or (ra.subunit_id == rb.subunit_id and ra.auth_seq_id < rb.auth_seq_id)) {
            i += 1;
        } else {
            j += 1;
        }
    }
    const uni = a.len + b.len - inter;
    return if (uni == 0) 1.0 else @as(f64, @floatFromInt(inter)) / @as(f64, @floatFromInt(uni));
}

fn extractModelEvents(
    arena: Allocator,
    work: Allocator,
    atoms: []const AtomRec,
    subunits: []const SubunitMeta,
    missing_spans: []const MissingSpanMeta,
    covale_edges: []const CovaleEdge,
    cfg: CatalogConfig,
    n_receptor_chains_out: *u32,
    n_receptor_res_out: *u32,
) ![]ModelEvent {
    const n_sub = subunits.len;
    if (atoms.len == 0 or n_sub == 0) return &.{};

    // 1. Count unique heavy-atom residues per polymer subunit in this model.
    const poly_res_sets = try arena.alloc(std.AutoHashMapUnmanaged(i32, void), n_sub);
    for (poly_res_sets) |*m| m.* = .{};
    for (atoms) |a| {
        if (a.subunit_id >= n_sub) continue;
        if (subunits[a.subunit_id].entity_type == .polymer) {
            try poly_res_sets[a.subunit_id].put(arena, a.auth_seq_id, {});
        }
    }

    var n_prot_receptor_chains: usize = 0;
    for (subunits, 0..) |sub, si| {
        if (sub.entity_type == .polymer and sub.poly_type == .polypeptide and poly_res_sets[si].count() > cfg.peptide_max_res) {
            n_prot_receptor_chains += 1;
        }
    }

    // Role classification per subunit:
    // 0 = receptor polymer chain
    // 1 = ligand polymer (short peptide <= 25 aa or nucleic acid when protein receptor exists)
    // 2 = non-polymer / branched ligand
    // 3 = water
    const sub_role = try arena.alloc(u8, n_sub);
    var rec_chains: u32 = 0;
    var rec_res: u32 = 0;
    for (subunits, 0..) |sub, si| {
        switch (sub.entity_type) {
            .water => sub_role[si] = 3,
            .non_polymer, .branched => sub_role[si] = 2,
            .polymer => {
                const nres = poly_res_sets[si].count();
                if (sub.poly_type == .polypeptide) {
                    if (nres > cfg.peptide_max_res or n_prot_receptor_chains == 0) {
                        sub_role[si] = 0;
                        rec_chains += 1;
                        rec_res += @intCast(nres);
                    } else {
                        sub_role[si] = 1; // short peptide ligand
                    }
                } else if (sub.poly_type == .nucleic) {
                    if (n_prot_receptor_chains > 0) {
                        sub_role[si] = 1; // nucleic acid binding to protein receptor
                    } else {
                        sub_role[si] = 0; // standalone nucleic acid receptor (e.g. RNA riboswitch)
                        rec_chains += 1;
                        rec_res += @intCast(nres);
                    }
                } else {
                    sub_role[si] = if (nres > cfg.peptide_max_res) 0 else 1;
                    if (sub_role[si] == 0) {
                        rec_chains += 1;
                        rec_res += @intCast(nres);
                    }
                }
            },
            .unknown => sub_role[si] = 2,
        }
    }
    n_receptor_chains_out.* = rec_chains;
    n_receptor_res_out.* = rec_res;
    if (rec_chains == 0) return &.{};

    // 2. Collect receptor atoms, water atoms, metal atoms, and map (subunit_id, seq_id) -> anchor coord for missing spans.
    var rec_coords: std.ArrayListUnmanaged([3]f64) = .empty;
    var rec_atom_idx: std.ArrayListUnmanaged(u32) = .empty;
    var wat_coords: std.ArrayListUnmanaged([3]f64) = .empty;
    var wat_res_id: std.ArrayListUnmanaged(u64) = .empty;
    var met_coords: std.ArrayListUnmanaged([3]f64) = .empty;
    var met_atom_idx: std.ArrayListUnmanaged(u32) = .empty;

    // Anchor coordinates for missing-span endpoints: key = (subunit_id << 32) | @as(u32, @bitCast(seq_id))
    var seq_anchor: std.AutoHashMapUnmanaged(u64, [3]f64) = .{};

    // Group ligand atoms by unit_key:
    // - non-polymer/branched: (0 << 32) | same_type_unit_id
    // - peptide/nucleic ligand: (1 << 32) | subunit_id
    var lig_groups: std.AutoArrayHashMapUnmanaged(u64, std.ArrayListUnmanaged(u32)) = .{};

    for (atoms, 0..) |a, ai| {
        if (a.subunit_id >= n_sub) continue;
        if (a.is_water or sub_role[a.subunit_id] == 3) {
            try wat_coords.append(arena, .{ a.x, a.y, a.z });
            const wkey: u64 = (@as(u64, a.subunit_id) << 32) | @as(u32, @bitCast(a.auth_seq_id));
            try wat_res_id.append(arena, wkey);
            continue;
        }
        const role = sub_role[a.subunit_id];
        if (role == 0) {
            try rec_coords.append(arena, .{ a.x, a.y, a.z });
            try rec_atom_idx.append(arena, @intCast(ai));
            if (a.seq_id != 0 and (std.mem.eql(u8, a.atom_name, "CA") or std.mem.eql(u8, a.atom_name, "P"))) {
                const skey: u64 = (@as(u64, a.subunit_id) << 32) | @as(u32, @bitCast(a.seq_id));
                try seq_anchor.put(arena, skey, .{ a.x, a.y, a.z });
            }
        } else {
            const ukey: u64 = if (role == 1)
                (@as(u64, 1) << 32) | @as(u64, a.subunit_id)
            else
                @as(u64, a.same_type_unit_id);
            const gop = try lig_groups.getOrPut(arena, ukey);
            if (!gop.found_existing) gop.value_ptr.* = .empty;
            try gop.value_ptr.append(arena, @intCast(ai));

            if (a.is_metal_elem) {
                try met_coords.append(arena, .{ a.x, a.y, a.z });
                try met_atom_idx.append(arena, @intCast(ai));
            }
        }
    }

    if (rec_coords.items.len == 0 or lig_groups.count() == 0) return &.{};

    // Build spatial grids (outer_cutoff = 6.0 A covers 4.5 A and 6.0 A queries in one grid!).
    var rec_grid_opt = try spatial.Grid.init(work, rec_coords.items, cfg.outer_cutoff);
    defer if (rec_grid_opt) |*g| g.deinit(work);

    var wat_grid_opt = if (wat_coords.items.len > 0)
        try spatial.Grid.init(work, wat_coords.items, cfg.water_cutoff)
    else
        null;
    defer if (wat_grid_opt) |*g| g.deinit(work);

    var met_grid_opt = if (met_coords.items.len > 0)
        try spatial.Grid.init(work, met_coords.items, cfg.metal_ligand_cutoff)
    else
        null;
    defer if (met_grid_opt) |*g| g.deinit(work);

    // Pre-mark which water molecules contact any receptor atom within water_cutoff (3.5 A)
    // Only lazily check receptor contact for waters near a ligand (super fast!).
    const c45_2 = cfg.contact_cutoff * cfg.contact_cutoff;
    const c60_2 = cfg.outer_cutoff * cfg.outer_cutoff;
    const cw_2 = cfg.water_cutoff * cfg.water_cutoff;
    const cm_lig_2 = cfg.metal_ligand_cutoff * cfg.metal_ligand_cutoff;
    const cm_rec_2 = cfg.metal_receptor_cutoff * cfg.metal_receptor_cutoff;
    const cmiss_2 = cfg.missing_near_cutoff * cfg.missing_near_cutoff;

    // Pre-index missing spans by subunit_id
    const spans_by_sub = try arena.alloc(std.ArrayListUnmanaged(MissingSpanMeta), n_sub);
    for (spans_by_sub) |*s| s.* = .empty;
    for (missing_spans) |ms| {
        if (ms.subunit_id < n_sub) try spans_by_sub[ms.subunit_id].append(arena, ms);
    }

    var events: std.ArrayListUnmanaged(ModelEvent) = .empty;
    var lining45_tmp: std.ArrayListUnmanaged(ResidueKey) = .empty;
    var lining60_tmp: std.ArrayListUnmanaged(ResidueKey) = .empty;
    var contact_subs_tmp: std.ArrayListUnmanaged(u32) = .empty;
    var lig_sub_set: std.AutoHashMapUnmanaged(u32, void) = .{};
    var lig_res_set: std.AutoHashMapUnmanaged(u64, void) = .{};
    var bridge_wat_set: std.AutoHashMapUnmanaged(u64, void) = .{};

    var it_lig = lig_groups.iterator();
    while (it_lig.next()) |entry| {
        const ukey = entry.key_ptr.*;
        const aidxs = entry.value_ptr.items;
        if (aidxs.len == 0) continue;

        lining45_tmp.clearRetainingCapacity();
        lining60_tmp.clearRetainingCapacity();
        contact_subs_tmp.clearRetainingCapacity();
        lig_sub_set.clearRetainingCapacity();
        lig_res_set.clearRetainingCapacity();
        bridge_wat_set.clearRetainingCapacity();

        var sum_x: f64 = 0;
        var sum_y: f64 = 0;
        var sum_z: f64 = 0;
        var min_d2: f64 = std.math.inf(f64);
        var has_metal_in_lig = false;

        for (aidxs) |ai| {
            const la = atoms[ai];
            sum_x += la.x;
            sum_y += la.y;
            sum_z += la.z;
            if (la.is_metal_elem) has_metal_in_lig = true;
            try lig_sub_set.put(arena, la.subunit_id, {});
            const rkey: u64 = (@as(u64, la.subunit_id) << 32) | @as(u32, @bitCast(la.auth_seq_id));
            try lig_res_set.put(arena, rkey, {});

            const lp = [3]f64{ la.x, la.y, la.z };
            if (rec_grid_opt) |*rg| {
                if (rg.neighbors(lp)) |nit_val| {
                    var nit = nit_val;
                    while (nit.next()) |r_local_idx| {
                        const rp = rec_coords.items[r_local_idx];
                        const d2 = distSq(lp, rp);
                        if (d2 <= c60_2) {
                            const ra = atoms[rec_atom_idx.items[r_local_idx]];
                            try lining60_tmp.append(arena, .{ .subunit_id = ra.subunit_id, .auth_seq_id = ra.auth_seq_id });
                            if (d2 <= c45_2) {
                                if (d2 < min_d2) min_d2 = d2;
                                try lining45_tmp.append(arena, .{ .subunit_id = ra.subunit_id, .auth_seq_id = ra.auth_seq_id });
                            }
                        }
                    }
                }
            } else {
                for (rec_coords.items, 0..) |rp, r_local_idx| {
                    const d2 = distSq(lp, rp);
                    if (d2 <= c60_2) {
                        const ra = atoms[rec_atom_idx.items[r_local_idx]];
                        try lining60_tmp.append(arena, .{ .subunit_id = ra.subunit_id, .auth_seq_id = ra.auth_seq_id });
                        if (d2 <= c45_2) {
                            if (d2 < min_d2) min_d2 = d2;
                            try lining45_tmp.append(arena, .{ .subunit_id = ra.subunit_id, .auth_seq_id = ra.auth_seq_id });
                        }
                    }
                }
            }
        }

        sortUniqueResidues(&lining45_tmp);
        if (lining45_tmp.items.len == 0) continue; // Not contacting any receptor chain within 4.5 A
        sortUniqueResidues(&lining60_tmp);

        const inv_n = 1.0 / @as(f64, @floatFromInt(aidxs.len));
        const centroid = [3]f64{ sum_x * inv_n, sum_y * inv_n, sum_z * inv_n };
        var max_r2: f64 = 0.0;
        for (aidxs) |ai| {
            const la = atoms[ai];
            const d2 = distSq(centroid, .{ la.x, la.y, la.z });
            if (d2 > max_r2) max_r2 = d2;
        }
        const radius = @sqrt(max_r2);

        // Classify ligand kind
        const first_atom = atoms[aidxs[0]];
        const first_sub = subunits[first_atom.subunit_id];
        const kind: LigandKind = blk: {
            if (sub_role[first_atom.subunit_id] == 1) {
                break :blk if (first_sub.poly_type == .nucleic) .nucleic_acid else .peptide;
            }
            if (first_sub.entity_type == .branched) break :blk .branched_glycan;
            if (aidxs.len == 1 or (aidxs.len <= 2 and has_metal_in_lig)) break :blk .ion_metal;
            break :blk .small_mol;
        };

        // Determine distinct contacted receptor chains and entity_ids
        var ent_set: std.StringHashMapUnmanaged(void) = .{};
        for (lining45_tmp.items) |rk| {
            var seen = false;
            for (contact_subs_tmp.items) |cs| {
                if (cs == rk.subunit_id) {
                    seen = true;
                    break;
                }
            }
            if (!seen) {
                try contact_subs_tmp.append(arena, rk.subunit_id);
                const eid = subunits[rk.subunit_id].entity_id;
                if (eid.len > 0) try ent_set.put(arena, eid, {});
            }
        }
        const n_contact_chains: u32 = @intCast(contact_subs_tmp.items.len);
        const n_contact_entities: u32 = @intCast(@max(1, ent_set.count()));

        // Contact chains CSV string (sorted by subunit label)
        var chain_labels = try arena.alloc([]const u8, contact_subs_tmp.items.len);
        for (contact_subs_tmp.items, 0..) |cs, ci| chain_labels[ci] = subunits[cs].label;
        std.mem.sort([]const u8, chain_labels, {}, struct {
            fn lt(_: void, a: []const u8, b: []const u8) bool {
                return std.mem.lessThan(u8, a, b);
            }
        }.lt);
        const contact_chains_csv = try std.mem.join(arena, ",", chain_labels);

        // Interchain direct contacts within 8.0 A of ligand (only when >= 2 contact chains and non-giant ligand)
        var interchain_direct: u32 = 0;
        if (n_contact_chains >= 2 and aidxs.len <= 500 and lining60_tmp.items.len <= 200) {
            var pair_set: std.AutoHashMapUnmanaged(ResPairKey, void) = .{};
            // Gather receptor atoms belonging to contacted chains within (radius + 8.0 A) of ligand centroid
            var local_rec_atoms: std.ArrayListUnmanaged(u32) = .empty;
            const sphere_r2 = (radius + 8.0) * (radius + 8.0);
            for (rec_coords.items, 0..) |rp, r_local_idx| {
                if (distSq(centroid, rp) <= sphere_r2) {
                    const ra = atoms[rec_atom_idx.items[r_local_idx]];
                    var in_contact = false;
                    for (contact_subs_tmp.items) |cs| {
                        if (cs == ra.subunit_id) {
                            in_contact = true;
                            break;
                        }
                    }
                    if (in_contact) try local_rec_atoms.append(arena, @intCast(r_local_idx));
                }
            }
            // Query receptor grid (or brute-force fallback for tiny/flat structures) for inter-chain 4.5 A pairs
            if (rec_grid_opt) |*rg| {
                for (local_rec_atoms.items) |li_rec| {
                    const ra1 = atoms[rec_atom_idx.items[li_rec]];
                    const p1 = rec_coords.items[li_rec];
                    if (rg.neighbors(p1)) |nit_val| {
                        var nit = nit_val;
                        while (nit.next()) |rj_rec| {
                            const ra2 = atoms[rec_atom_idx.items[rj_rec]];
                            if (ra2.subunit_id <= ra1.subunit_id) continue;
                            if (distSq(p1, rec_coords.items[rj_rec]) <= c45_2) {
                                var ok2 = false;
                                for (contact_subs_tmp.items) |cs| {
                                    if (cs == ra2.subunit_id) {
                                        ok2 = true;
                                        break;
                                    }
                                }
                                if (!ok2) continue;
                                try pair_set.put(arena, .{
                                    .s1 = ra1.subunit_id,
                                    .r1 = ra1.auth_seq_id,
                                    .s2 = ra2.subunit_id,
                                    .r2 = ra2.auth_seq_id,
                                }, {});
                            }
                        }
                    }
                }
            } else {
                for (local_rec_atoms.items, 0..) |li_rec, ii| {
                    const ra1 = atoms[rec_atom_idx.items[li_rec]];
                    const p1 = rec_coords.items[li_rec];
                    for (local_rec_atoms.items[ii + 1 ..]) |rj_rec| {
                        const ra2 = atoms[rec_atom_idx.items[rj_rec]];
                        if (ra2.subunit_id == ra1.subunit_id) continue;
                        if (distSq(p1, rec_coords.items[rj_rec]) <= c45_2) {
                            const key: ResPairKey = if (ra1.subunit_id < ra2.subunit_id)
                                .{ .s1 = ra1.subunit_id, .r1 = ra1.auth_seq_id, .s2 = ra2.subunit_id, .r2 = ra2.auth_seq_id }
                            else
                                .{ .s1 = ra2.subunit_id, .r1 = ra2.auth_seq_id, .s2 = ra1.subunit_id, .r2 = ra1.auth_seq_id };
                            try pair_set.put(arena, key, {});
                        }
                    }
                }
            }
            interchain_direct = @intCast(pair_set.count());
        }

        // Covalent attachment check via normalized `_struct_conn`
        var is_covalent = false;
        var covale_partner_res: []const u8 = "";
        for (covale_edges) |ce| {
            var p1_in_lig = false;
            var p2_in_lig = false;
            var p1_in_rec = false;
            var p2_in_rec = false;
            var sub_it = lig_sub_set.keyIterator();
            while (sub_it.next()) |sid_ptr| {
                const lbl = subunits[sid_ptr.*].label;
                if (std.mem.eql(u8, lbl, ce.asym1)) p1_in_lig = true;
                if (std.mem.eql(u8, lbl, ce.asym2)) p2_in_lig = true;
            }
            if (!p1_in_lig and !p2_in_lig) continue;
            for (contact_subs_tmp.items) |cs| {
                const lbl = subunits[cs].label;
                if (std.mem.eql(u8, lbl, ce.asym1)) p1_in_rec = true;
                if (std.mem.eql(u8, lbl, ce.asym2)) p2_in_rec = true;
            }
            if (p1_in_lig and p2_in_rec) {
                is_covalent = true;
                covale_partner_res = ce.comp2;
                break;
            } else if (p2_in_lig and p1_in_rec) {
                is_covalent = true;
                covale_partner_res = ce.comp1;
                break;
            }
        }

        // Metal-bridge check (for non-ion ligands: nearby metal <= 4.5 A that also coordinates receptor <= 3.0 A)
        var has_metal_bridge = false;
        var metal_elem: []const u8 = "";
        if (kind != .ion_metal and met_coords.items.len > 0) {
            outer_met: for (aidxs) |ai| {
                const la = atoms[ai];
                const lp = [3]f64{ la.x, la.y, la.z };
                if (met_grid_opt) |*mg| {
                    if (mg.neighbors(lp)) |mit_val| {
                        var mit = mit_val;
                        while (mit.next()) |mi_local| {
                            const ma = atoms[met_atom_idx.items[mi_local]];
                            if (lig_sub_set.contains(ma.subunit_id)) continue;
                            const mp = met_coords.items[mi_local];
                            if (distSq(lp, mp) > cm_lig_2) continue;
                            if (rec_grid_opt) |*rg| {
                                if (rg.neighbors(mp)) |rit_val| {
                                    var rit = rit_val;
                                    while (rit.next()) |r_local| {
                                        if (distSq(mp, rec_coords.items[r_local]) <= cm_rec_2) {
                                            has_metal_bridge = true;
                                            metal_elem = ma.elem;
                                            break :outer_met;
                                        }
                                    }
                                }
                            } else {
                                for (rec_coords.items) |rp| {
                                    if (distSq(mp, rp) <= cm_rec_2) {
                                        has_metal_bridge = true;
                                        metal_elem = ma.elem;
                                        break :outer_met;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (met_coords.items, 0..) |mp, mi_local| {
                        const ma = atoms[met_atom_idx.items[mi_local]];
                        if (lig_sub_set.contains(ma.subunit_id)) continue;
                        if (distSq(lp, mp) > cm_lig_2) continue;
                        for (rec_coords.items) |rp| {
                            if (distSq(mp, rp) <= cm_rec_2) {
                                has_metal_bridge = true;
                                metal_elem = ma.elem;
                                break :outer_met;
                            }
                        }
                    }
                }
            }
        }

        // Bridging water count: water within 3.5 A of ligand AND within 3.5 A of receptor
        if (wat_coords.items.len > 0 and aidxs.len <= 500) {
            for (aidxs) |ai| {
                const la = atoms[ai];
                const lp = [3]f64{ la.x, la.y, la.z };
                if (wat_grid_opt) |*wg| {
                    if (wg.neighbors(lp)) |wit_val| {
                        var wit = wit_val;
                        while (wit.next()) |wi_local| {
                            const wkey = wat_res_id.items[wi_local];
                            if (bridge_wat_set.contains(wkey)) continue;
                            const wp = wat_coords.items[wi_local];
                            if (distSq(lp, wp) > cw_2) continue;
                            if (rec_grid_opt) |*rg| {
                                if (rg.neighbors(wp)) |rit_val| {
                                    var rit = rit_val;
                                    while (rit.next()) |r_local| {
                                        if (distSq(wp, rec_coords.items[r_local]) <= cw_2) {
                                            try bridge_wat_set.put(arena, wkey, {});
                                            break;
                                        }
                                    }
                                }
                            } else {
                                for (rec_coords.items) |rp| {
                                    if (distSq(wp, rp) <= cw_2) {
                                        try bridge_wat_set.put(arena, wkey, {});
                                        break;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for (wat_coords.items, 0..) |wp, wi_local| {
                        const wkey = wat_res_id.items[wi_local];
                        if (bridge_wat_set.contains(wkey)) continue;
                        if (distSq(lp, wp) > cw_2) continue;
                        for (rec_coords.items) |rp| {
                            if (distSq(wp, rp) <= cw_2) {
                                try bridge_wat_set.put(arena, wkey, {});
                                break;
                            }
                        }
                    }
                }
            }
        }

        // Missing-span proximity check on contacted receptor chains
        var has_internal_missing = false;
        var nearest_span_len: u32 = 0;
        var best_span_d2: f64 = std.math.inf(f64);
        for (contact_subs_tmp.items) |cs| {
            for (spans_by_sub[cs].items) |ms| {
                if (!ms.is_internal) continue;
                const anchors = [2]i32{ ms.seq_start - 1, ms.seq_end + 1 };
                for (anchors) |anc_seq| {
                    const skey: u64 = (@as(u64, cs) << 32) | @as(u32, @bitCast(anc_seq));
                    if (seq_anchor.get(skey)) |ap| {
                        const d2 = distSq(ap, centroid);
                        const thresh = (radius + cfg.missing_near_cutoff);
                        if (d2 <= thresh * thresh) {
                            // Refine against actual ligand atoms
                            var min_ld2: f64 = std.math.inf(f64);
                            for (aidxs) |ai| {
                                const la = atoms[ai];
                                const ld2 = distSq(ap, .{ la.x, la.y, la.z });
                                if (ld2 < min_ld2) min_ld2 = ld2;
                            }
                            if (min_ld2 <= cmiss_2) {
                                has_internal_missing = true;
                                if (min_ld2 < best_span_d2) {
                                    best_span_d2 = min_ld2;
                                    nearest_span_len = ms.length;
                                }
                            }
                        }
                    }
                }
            }
        }

        const lining_copy = try arena.dupe(ResidueKey, lining45_tmp.items);
        try events.append(arena, .{
            .unit_key = ukey,
            .kind = kind,
            .comp_id = first_atom.comp_id,
            .asym_id = first_sub.label,
            .prd_id = first_sub.prd_id,
            .is_cyclic = first_sub.is_cyclic,
            .n_residues = @intCast(lig_res_set.count()),
            .n_heavy_atoms = @intCast(aidxs.len),
            .centroid = centroid,
            .radius = radius,
            .min_dist = @sqrt(min_d2),
            .n_lining_4_5 = @intCast(lining45_tmp.items.len),
            .n_lining_6_0 = @intCast(lining60_tmp.items.len),
            .n_contact_chains = n_contact_chains,
            .n_contact_entities = n_contact_entities,
            .interchain_direct_contacts = interchain_direct,
            .is_covalent = is_covalent,
            .covale_partner_res = covale_partner_res,
            .has_metal_bridge = has_metal_bridge,
            .metal_elem = metal_elem,
            .n_bridging_waters = @intCast(bridge_wat_set.count()),
            .has_internal_missing_near = has_internal_missing,
            .nearest_missing_span_len = nearest_span_len,
            .lining_4_5 = lining_copy,
            .contact_chains_csv = contact_chains_csv,
        });
    }

    // Sort deterministically by (asym_id, comp_id, centroid)
    std.mem.sort(ModelEvent, events.items, {}, struct {
        fn lt(_: void, a: ModelEvent, b: ModelEvent) bool {
            const cmp_a = std.mem.order(u8, a.asym_id, b.asym_id);
            if (cmp_a != .eq) return cmp_a == .lt;
            const cmp_c = std.mem.order(u8, a.comp_id, b.comp_id);
            if (cmp_c != .eq) return cmp_c == .lt;
            return a.unit_key < b.unit_key;
        }
    }.lt);

    return events.items;
}

/// Scan a single canonical `zprep` `.bcif` / `.bcif.gz` file and append JSONL lines
/// to `events_buf` (all Model-1 binding events with multi-conformer diff summaries)
/// and optionally `diffs_buf` (events exhibiting conformer-to-conformer changes).
pub fn scanBcifFile(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    cfg: CatalogConfig,
    events_buf: *std.Io.Writer.Allocating,
    diffs_buf: ?*std.Io.Writer.Allocating,
) !FileScanStats {
    const raw = try compress.readFileMaybeCompressed(allocator, io, path, cfg.max_file_bytes);
    defer allocator.free(raw);
    return scanBcifBytes(allocator, raw, path, cfg, events_buf, diffs_buf);
}

pub fn scanBcifBytes(
    allocator: Allocator,
    raw: []const u8,
    source_path: []const u8,
    cfg: CatalogConfig,
    events_buf: *std.Io.Writer.Allocating,
    diffs_buf: ?*std.Io.Writer.Allocating,
) !FileScanStats {
    var arena_state = std.heap.ArenaAllocator.init(allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();

    const container = try bcif_col.Container.open(arena, allocator, raw);
    const blk = container.firstBlock();

    // 1. Metadata: _entry, _exptl, _zbiokit_prep
    var entry_id: []const u8 = blk.header();
    if (try blk.category("entry")) |cat| {
        if (cat.rows > 0) {
            const c = try cat.column("id");
            if (try c.str(0)) |s| entry_id = s;
        }
    }
    var exp_method: []const u8 = "";
    if (try blk.category("exptl")) |cat| {
        if (cat.rows > 0) {
            const c = try cat.column("method");
            if (try c.str(0)) |s| exp_method = s;
        }
    }
    var assembly_id: []const u8 = "";
    var resolution: ?f64 = null;
    var fallback_asym = false;
    var conformer_fallback: []const u8 = "none";
    if (try blk.category("zbiokit_prep")) |cat| {
        if (cat.rows > 0) {
            if (try (try cat.column("assembly_id")).str(0)) |s| assembly_id = s;
            resolution = (try cat.column("resolution")).float64(0);
            if (try (try cat.column("fallback_asym")).str(0)) |s| {
                fallback_asym = std.ascii.eqlIgnoreCase(s, "yes") or std.ascii.eqlIgnoreCase(s, "true");
            }
            if (try (try cat.column("conformer_fallback")).str(0)) |s| conformer_fallback = s;
        }
    }

    // 2. _zbiokit_subunit
    var subunits: []SubunitMeta = &.{};
    if (try blk.category("zbiokit_subunit")) |cat| {
        if (cat.rows > 0) {
            const c_id = try cat.column("id");
            const c_lbl = try cat.column("label");
            const c_eid = try cat.column("entity_id");
            const c_et = try cat.column("entity_type");
            const c_pt = try cat.column("polymer_type");
            const c_st = try cat.column("same_type_unit_id");
            const c_cv = try cat.column("covalent_unit_id");
            const c_prd = try cat.column("prd_id");
            const c_cyc = try cat.column("is_cyclic");

            var max_id: usize = 0;
            for (0..cat.rows) |r| {
                const id_v: usize = @intCast(@max(0, c_id.int(r) orelse @as(i32, @intCast(r))));
                if (id_v > max_id) max_id = id_v;
            }
            subunits = try arena.alloc(SubunitMeta, max_id + 1);
            for (subunits, 0..) |*sm, idx| {
                sm.* = .{
                    .id = @intCast(idx),
                    .label = "",
                    .entity_id = "",
                    .entity_type = .unknown,
                    .poly_type = .none,
                    .same_type_unit_id = @intCast(idx),
                    .covalent_unit_id = @intCast(idx),
                    .prd_id = "",
                    .is_cyclic = false,
                };
            }
            for (0..cat.rows) |r| {
                const id_v: usize = @intCast(@max(0, c_id.int(r) orelse @as(i32, @intCast(r))));
                const cyc_s = (try c_cyc.str(r)) orelse "";
                subunits[id_v] = .{
                    .id = @intCast(id_v),
                    .label = (try c_lbl.str(r)) orelse "",
                    .entity_id = (try c_eid.str(r)) orelse "",
                    .entity_type = EntityKind.parse((try c_et.str(r)) orelse ""),
                    .poly_type = PolyKind.parse((try c_pt.str(r)) orelse ""),
                    .same_type_unit_id = @intCast(@max(0, c_st.int(r) orelse @as(i32, @intCast(id_v)))),
                    .covalent_unit_id = @intCast(@max(0, c_cv.int(r) orelse @as(i32, @intCast(id_v)))),
                    .prd_id = (try c_prd.str(r)) orelse "",
                    .is_cyclic = std.ascii.eqlIgnoreCase(cyc_s, "yes"),
                };
            }
        }
    }

    // 3. _zbiokit_missing_span
    var missing_spans: std.ArrayListUnmanaged(MissingSpanMeta) = .empty;
    if (try blk.category("zbiokit_missing_span")) |cat| {
        if (cat.rows > 0) {
            const c_sid = try cat.column("subunit_id");
            const c_ss = try cat.column("seq_start");
            const c_se = try cat.column("seq_end");
            const c_len = try cat.column("length");
            const c_nt = try cat.column("is_nterm");
            const c_ct = try cat.column("is_cterm");
            try missing_spans.ensureTotalCapacity(arena, cat.rows);
            for (0..cat.rows) |r| {
                const nt = std.ascii.eqlIgnoreCase((try c_nt.str(r)) orelse "", "yes");
                const ct = std.ascii.eqlIgnoreCase((try c_ct.str(r)) orelse "", "yes");
                missing_spans.appendAssumeCapacity(.{
                    .subunit_id = @intCast(@max(0, c_sid.int(r) orelse 0)),
                    .seq_start = c_ss.int(r) orelse 0,
                    .seq_end = c_se.int(r) orelse 0,
                    .length = @intCast(@max(0, c_len.int(r) orelse 0)),
                    .is_internal = !nt and !ct,
                });
            }
        }
    }

    // 4. _struct_conn (covale edges only)
    var covale_edges: std.ArrayListUnmanaged(CovaleEdge) = .empty;
    if (try blk.category("struct_conn")) |cat| {
        if (cat.rows > 0) {
            const c_type = try cat.column("conn_type_id");
            const c_a1 = try cat.column("ptnr1_label_asym_id");
            const c_c1 = try cat.column("ptnr1_label_comp_id");
            const c_s1 = try cat.column("ptnr1_label_seq_id");
            const c_a2 = try cat.column("ptnr2_label_asym_id");
            const c_c2 = try cat.column("ptnr2_label_comp_id");
            const c_s2 = try cat.column("ptnr2_label_seq_id");
            for (0..cat.rows) |r| {
                const ct = (try c_type.str(r)) orelse "";
                if (!std.ascii.eqlIgnoreCase(ct, "covale")) continue;
                try covale_edges.append(arena, .{
                    .asym1 = (try c_a1.str(r)) orelse "",
                    .comp1 = (try c_c1.str(r)) orelse "",
                    .seq1 = c_s1.int(r) orelse 0,
                    .asym2 = (try c_a2.str(r)) orelse "",
                    .comp2 = (try c_c2.str(r)) orelse "",
                    .seq2 = c_s2.int(r) orelse 0,
                });
            }
        }
    }

    // 5. _atom_site grouped by model_num (skipping H/D for contact geometry)
    const atom_cat = (try blk.category("atom_site")) orelse return .{};
    if (atom_cat.rows == 0 or subunits.len == 0) return .{};

    const c_elem = try atom_cat.column("type_symbol");
    const c_aname = try atom_cat.column("label_atom_id");
    const c_comp = try atom_cat.column("label_comp_id");
    const c_seq = try atom_cat.column("label_seq_id");
    const c_x = try atom_cat.column("Cartn_x");
    const c_y = try atom_cat.column("Cartn_y");
    const c_z = try atom_cat.column("Cartn_z");
    const c_aseq = try atom_cat.column("auth_seq_id");
    const c_mod = try atom_cat.column("pdbx_PDB_model_num");
    const c_sub = try atom_cat.column("zbiokit_subunit_id");
    const c_stu = try atom_cat.column("zbiokit_same_type_unit_id");
    const c_cov = try atom_cat.column("zbiokit_covalent_unit_id");

    var model_atoms: std.AutoArrayHashMapUnmanaged(i32, std.ArrayListUnmanaged(AtomRec)) = .{};
    for (0..atom_cat.rows) |r| {
        const elem = (try c_elem.str(r)) orelse "";
        if (isHydrogenElem(elem)) continue;
        const x = c_x.float64(r) orelse continue;
        const y = c_y.float64(r) orelse continue;
        const z = c_z.float64(r) orelse continue;
        const mnum = c_mod.int(r) orelse 1;
        const comp = (try c_comp.str(r)) orelse "";
        const sid: u32 = @intCast(@max(0, c_sub.int(r) orelse 0));
        const stu: u32 = @intCast(@max(0, c_stu.int(r) orelse @as(i32, @intCast(sid))));
        const covu: u32 = @intCast(@max(0, c_cov.int(r) orelse @as(i32, @intCast(sid))));
        const gop = try model_atoms.getOrPut(arena, mnum);
        if (!gop.found_existing) gop.value_ptr.* = .empty;
        try gop.value_ptr.append(arena, .{
            .x = x,
            .y = y,
            .z = z,
            .seq_id = c_seq.int(r) orelse 0,
            .auth_seq_id = c_aseq.int(r) orelse 0,
            .model_num = mnum,
            .subunit_id = sid,
            .same_type_unit_id = stu,
            .covalent_unit_id = covu,
            .comp_id = comp,
            .elem = elem,
            .atom_name = (try c_aname.str(r)) orelse "",
            .is_water = isWaterComp(comp),
            .is_metal_elem = isMetalElement(elem),
        });
    }

    const n_models = model_atoms.count();
    if (n_models == 0) return .{};

    // Sort model numbers ascending so model 1 is always first
    const mnums = try arena.dupe(i32, model_atoms.keys());
    std.mem.sort(i32, mnums, {}, std.sort.asc(i32));

    var n_rec_chains_m1: u32 = 0;
    var n_rec_res_m1: u32 = 0;
    const per_model_events = try arena.alloc([]ModelEvent, n_models);
    for (mnums, 0..) |mnum, mi| {
        var rc: u32 = 0;
        var rr: u32 = 0;
        per_model_events[mi] = try extractModelEvents(
            arena,
            allocator,
            model_atoms.get(mnum).?.items,
            subunits,
            missing_spans.items,
            covale_edges.items,
            cfg,
            &rc,
            &rr,
        );
        if (mi == 0) {
            n_rec_chains_m1 = rc;
            n_rec_res_m1 = rr;
        }
    }

    // Cluster events across all conformer models so that even altloc-B-only ligands
    // (absent in Model 1, present only in Model >= 2) are captured with zero bias.
    const matched_flags = try arena.alloc([]bool, n_models);
    for (0..n_models) |mi| {
        matched_flags[mi] = try arena.alloc(bool, per_model_events[mi].len);
        @memset(matched_flags[mi], false);
    }

    var n_total_events: usize = 0;
    var n_diff_events: usize = 0;
    var jw = jsonl.JsonWriter.init(&events_buf.writer);

    for (0..n_models) |seed_mi| {
        for (per_model_events[seed_mi], 0..) |ev, seed_ei| {
            if (matched_flags[seed_mi][seed_ei]) continue;
            matched_flags[seed_mi][seed_ei] = true;

            const eidx = n_total_events;
            n_total_events += 1;

            var models_present: u32 = 1;
            var lig_changes = false;
            var alt_comp_id: []const u8 = "";
            var max_shift: f64 = 0.0;
            var min_jacc: f64 = 1.0;
            var min_wat: u32 = ev.n_bridging_waters;
            var max_wat: u32 = ev.n_bridging_waters;

            var snaps: std.ArrayListUnmanaged(DiffModelSnapshot) = .empty;
            if (diffs_buf != null and n_models > 1) {
                for (0..seed_mi) |prev_mi| {
                    try snaps.append(arena, .{
                        .model_num = mnums[prev_mi],
                        .present = false,
                        .comp_id = "",
                        .shift_a = -1.0,
                        .lining_jaccard = 0.0,
                        .n_lining_4_5 = 0,
                        .n_bridging_waters = 0,
                    });
                }
                try snaps.append(arena, .{
                    .model_num = mnums[seed_mi],
                    .present = true,
                    .comp_id = ev.comp_id,
                    .shift_a = 0.0,
                    .lining_jaccard = 1.0,
                    .n_lining_4_5 = ev.n_lining_4_5,
                    .n_bridging_waters = ev.n_bridging_waters,
                });
            }

            for (seed_mi + 1..n_models) |mi| {
                const others = per_model_events[mi];
                var matched_idx: ?usize = null;
                // Priority 1: exact same unit_key within 5.0 A
                for (others, 0..) |oe, oi| {
                    if (matched_flags[mi][oi]) continue;
                    if (oe.unit_key == ev.unit_key and distSq(ev.centroid, oe.centroid) <= 25.0) {
                        matched_idx = oi;
                        break;
                    }
                }
                // Priority 2: spatial/pocket overlap (catches competing hetero-overlap ligands,
                // including asymmetric-size swaps such as SO4 vs drug or ADP vs inhibitor).
                if (matched_idx == null) {
                    var best_score: f64 = -1.0;
                    for (others, 0..) |oe, oi| {
                        if (matched_flags[mi][oi]) continue;
                        const d2 = distSq(ev.centroid, oe.centroid);
                        const overlap_r = ev.radius + oe.radius + 1.0;
                        if (d2 > @max(9.0, overlap_r * overlap_r)) continue;
                        const jac = residueJaccardSorted(ev.lining_4_5, oe.lining_4_5);
                        const is_hit = (d2 <= 9.0) or (jac >= 0.35);
                        if (!is_hit) continue;
                        const score = jac * 10.0 - @sqrt(d2);
                        if (score > best_score) {
                            best_score = score;
                            matched_idx = oi;
                        }
                    }
                }

                if (matched_idx) |oi| {
                    matched_flags[mi][oi] = true;
                    const mo = others[oi];
                    models_present += 1;
                    const sh = @sqrt(distSq(ev.centroid, mo.centroid));
                    if (sh > max_shift) max_shift = sh;
                    const jac = residueJaccardSorted(ev.lining_4_5, mo.lining_4_5);
                    if (jac < min_jacc) min_jacc = jac;
                    if (mo.n_bridging_waters < min_wat) min_wat = mo.n_bridging_waters;
                    if (mo.n_bridging_waters > max_wat) max_wat = mo.n_bridging_waters;
                    if (!std.mem.eql(u8, ev.comp_id, mo.comp_id)) {
                        lig_changes = true;
                        if (alt_comp_id.len == 0) alt_comp_id = mo.comp_id;
                    }
                    if (diffs_buf != null) {
                        try snaps.append(arena, .{
                            .model_num = mnums[mi],
                            .present = true,
                            .comp_id = mo.comp_id,
                            .shift_a = sh,
                            .lining_jaccard = jac,
                            .n_lining_4_5 = mo.n_lining_4_5,
                            .n_bridging_waters = mo.n_bridging_waters,
                        });
                    }
                } else if (diffs_buf != null) {
                    try snaps.append(arena, .{
                        .model_num = mnums[mi],
                        .present = false,
                        .comp_id = "",
                        .shift_a = -1.0,
                        .lining_jaccard = 0.0,
                        .n_lining_4_5 = 0,
                        .n_bridging_waters = 0,
                    });
                }
            }

            const wat_delta: u32 = max_wat - min_wat;
            const has_conformer_diff = (n_models > 1) and (models_present < n_models or lig_changes or min_jacc < 0.9999 or max_shift >= 0.5 or wat_delta > 0);
            if (has_conformer_diff) n_diff_events += 1;

            var id_buf: [96]u8 = undefined;
            const event_id = std.fmt.bufPrint(&id_buf, "{s}_{s}_{s}_{d}", .{ entry_id, ev.asym_id, ev.comp_id, eidx }) catch entry_id;

            try jw.beginObject();
            try jw.fieldString("event_id", event_id);
            try jw.fieldString("entry_id", entry_id);
            try jw.fieldString("assembly_id", assembly_id);
            try jw.fieldString("exp_method", exp_method);
            if (resolution) |r| {
                try jw.fieldFloat("resolution", r);
            } else {
                try jw.fieldNull("resolution");
            }
            try jw.fieldBool("fallback_asym", fallback_asym);
            try jw.fieldString("conformer_fallback", conformer_fallback);
            try jw.fieldInt("n_models", @as(i64, @intCast(n_models)));
            try jw.fieldInt("primary_model_num", @as(i64, mnums[seed_mi]));
            try jw.fieldInt("n_receptor_chains_total", @as(i64, @intCast(n_rec_chains_m1)));
            try jw.fieldInt("n_receptor_res_total", @as(i64, @intCast(n_rec_res_m1)));
            // Ligand facts
            try jw.fieldString("ligand_kind", ev.kind.name());
            try jw.fieldString("ligand_comp_id", ev.comp_id);
            try jw.fieldString("ligand_asym_id", ev.asym_id);
            try jw.fieldString("ligand_prd_id", ev.prd_id);
            try jw.fieldBool("ligand_is_cyclic", ev.is_cyclic);
            try jw.fieldInt("ligand_n_residues", @as(i64, @intCast(ev.n_residues)));
            try jw.fieldInt("ligand_heavy_atoms", @as(i64, @intCast(ev.n_heavy_atoms)));
            try jw.fieldFloat("centroid_x", ev.centroid[0]);
            try jw.fieldFloat("centroid_y", ev.centroid[1]);
            try jw.fieldFloat("centroid_z", ev.centroid[2]);
            try jw.fieldFloat("ligand_radius", ev.radius);
            // Receptor & interaction facts
            try jw.fieldFloat("min_dist_to_receptor", ev.min_dist);
            try jw.fieldInt("n_lining_res_4_5a", @as(i64, @intCast(ev.n_lining_4_5)));
            try jw.fieldInt("n_lining_res_6_0a", @as(i64, @intCast(ev.n_lining_6_0)));
            try jw.fieldInt("n_contact_chains_4_5a", @as(i64, @intCast(ev.n_contact_chains)));
            try jw.fieldInt("n_contact_entities_4_5a", @as(i64, @intCast(ev.n_contact_entities)));
            try jw.fieldString("contact_chains", ev.contact_chains_csv);
            try jw.fieldInt("interchain_direct_contacts_4_5a", @as(i64, @intCast(ev.interchain_direct_contacts)));
            try jw.fieldBool("is_covalent", ev.is_covalent);
            try jw.fieldString("covale_partner_res", ev.covale_partner_res);
            try jw.fieldBool("has_metal_bridge", ev.has_metal_bridge);
            try jw.fieldString("metal_elem", ev.metal_elem);
            try jw.fieldInt("n_bridging_waters", @as(i64, @intCast(ev.n_bridging_waters)));
            try jw.fieldBool("has_internal_missing_near_pocket", ev.has_internal_missing_near);
            try jw.fieldInt("nearest_missing_span_len", @as(i64, @intCast(ev.nearest_missing_span_len)));
            // Multi-conformer altloc/NMR diff summary
            try jw.fieldInt("models_present", @as(i64, @intCast(models_present)));
            try jw.fieldBool("ligand_changes_across_models", lig_changes);
            try jw.fieldString("alt_ligand_comp_id", alt_comp_id);
            try jw.fieldFloat("ligand_max_shift_a", max_shift);
            try jw.fieldFloat("lining_jaccard_min", min_jacc);
            try jw.fieldInt("bridging_water_delta", @as(i64, @intCast(wat_delta)));
            try jw.fieldBool("has_conformer_diff", has_conformer_diff);
            try jw.fieldString("source_file", source_path);
            try jw.endObject();
            try events_buf.writer.writeByte('\n');

            if (diffs_buf) |db| {
                if (has_conformer_diff) {
                    var djw = jsonl.JsonWriter.init(&db.writer);
                    try djw.beginObject();
                    try djw.fieldString("event_id", event_id);
                    try djw.fieldString("entry_id", entry_id);
                    try djw.fieldString("ligand_kind", ev.kind.name());
                    try djw.fieldString("ligand_comp_id", ev.comp_id);
                    try djw.fieldString("alt_ligand_comp_id", alt_comp_id);
                    try djw.fieldBool("ligand_changes_across_models", lig_changes);
                    try djw.fieldInt("n_models", @as(i64, @intCast(n_models)));
                    try djw.fieldInt("primary_model_num", @as(i64, mnums[seed_mi]));
                    try djw.fieldInt("models_present", @as(i64, @intCast(models_present)));
                    try djw.fieldFloat("ligand_max_shift_a", max_shift);
                    try djw.fieldFloat("lining_jaccard_min", min_jacc);
                    try djw.fieldInt("bridging_water_delta", @as(i64, @intCast(wat_delta)));
                    try djw.fieldKey("models");
                    try djw.beginArray();
                    for (snaps.items) |sp| {
                        try djw.beginObject();
                        try djw.fieldInt("model_num", @as(i64, @intCast(sp.model_num)));
                        try djw.fieldBool("present", sp.present);
                        try djw.fieldString("comp_id", sp.comp_id);
                        try djw.fieldFloat("shift_a", sp.shift_a);
                        try djw.fieldFloat("lining_jaccard", sp.lining_jaccard);
                        try djw.fieldInt("n_lining_4_5a", @as(i64, @intCast(sp.n_lining_4_5)));
                        try djw.fieldInt("n_bridging_waters", @as(i64, @intCast(sp.n_bridging_waters)));
                        try djw.endObject();
                    }
                    try djw.endArray();
                    try djw.endObject();
                    try db.writer.writeByte('\n');
                }
            }
        }
    }

    return .{
        .n_events = n_total_events,
        .n_diff_events = n_diff_events,
        .n_models = n_models,
    };
}

pub const InputItem = struct {
    path: []const u8,
    size: u64,
};

pub const BatchStats = struct {
    total_files: usize = 0,
    succeeded: usize = 0,
    failed: usize = 0,
    total_events: usize = 0,
    total_diff_events: usize = 0,
};

fn isBcifPath(path: []const u8) bool {
    const inner = compress.stripExtension(path);
    return std.ascii.endsWithIgnoreCase(inner, ".bcif");
}

/// Recursively collect `.bcif` / `.bcif.gz` files under `dir_path`, sorted lexicographically.
pub fn collectBcifFiles(allocator: Allocator, io: std.Io, dir_path: []const u8) ![]InputItem {
    var list: std.ArrayListUnmanaged(InputItem) = .empty;
    errdefer {
        for (list.items) |it| allocator.free(it.path);
        list.deinit(allocator);
    }

    var dir = try std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true });
    defer dir.close(io);
    var walker = try dir.walk(allocator);
    defer walker.deinit();

    const trimmed = std.mem.trimEnd(u8, dir_path, "/");
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!isBcifPath(entry.basename)) continue;
        const full = if (trimmed.len == 0 or std.mem.eql(u8, trimmed, "."))
            try allocator.dupe(u8, entry.path)
        else
            try std.fmt.allocPrint(allocator, "{s}/{s}", .{ trimmed, entry.path });
        errdefer allocator.free(full);
        const st = std.Io.Dir.cwd().statFile(io, full, .{}) catch {
            try list.append(allocator, .{ .path = full, .size = 0 });
            continue;
        };
        try list.append(allocator, .{ .path = full, .size = st.size });
    }

    std.mem.sort(InputItem, list.items, {}, struct {
        fn lt(_: void, a: InputItem, b: InputItem) bool {
            return std.mem.lessThan(u8, a.path, b.path);
        }
    }.lt);
    return list.toOwnedSlice(allocator);
}

pub fn collectManifestFiles(allocator: Allocator, io: std.Io, manifest_path: []const u8) ![]InputItem {
    const raw = try std.Io.Dir.cwd().readFileAlloc(io, manifest_path, allocator, std.Io.Limit.limited(128 * 1024 * 1024));
    defer allocator.free(raw);
    var list: std.ArrayListUnmanaged(InputItem) = .empty;
    errdefer {
        for (list.items) |it| allocator.free(it.path);
        list.deinit(allocator);
    }
    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line_raw| {
        const line = std.mem.trim(u8, line_raw, " \t\r");
        if (line.len == 0 or line[0] == '#') continue;
        const dup = try allocator.dupe(u8, line);
        errdefer allocator.free(dup);
        const st = std.Io.Dir.cwd().statFile(io, dup, .{}) catch {
            try list.append(allocator, .{ .path = dup, .size = 0 });
            continue;
        };
        try list.append(allocator, .{ .path = dup, .size = st.size });
    }
    return list.toOwnedSlice(allocator);
}

pub fn freeInputFiles(allocator: Allocator, items: []InputItem) void {
    for (items) |it| allocator.free(it.path);
    allocator.free(items);
}

pub fn runBatch(
    allocator: Allocator,
    io: std.Io,
    items: []const InputItem,
    cfg: CatalogConfig,
    events_writer: *std.Io.Writer,
    diffs_writer: ?*std.Io.Writer,
    errors_writer: ?*std.Io.Writer,
) !BatchStats {
    const weights = try allocator.alloc(u64, items.len);
    defer allocator.free(weights);
    for (items, weights) |it, *w| w.* = it.size;

    var ev_em = thread.OrderedEmitter.init(allocator, io, events_writer);
    defer ev_em.deinit();

    var df_em_storage: thread.OrderedEmitter = undefined;
    var df_em: ?*thread.OrderedEmitter = null;
    if (diffs_writer) |dw| {
        df_em_storage = thread.OrderedEmitter.init(allocator, io, dw);
        df_em = &df_em_storage;
    }
    defer if (df_em) |em| em.deinit();

    var err_em_storage: thread.OrderedEmitter = undefined;
    var err_em: ?*thread.OrderedEmitter = null;
    if (errors_writer) |ew| {
        err_em_storage = thread.OrderedEmitter.init(allocator, io, ew);
        err_em = &err_em_storage;
    }
    defer if (err_em) |em| em.deinit();

    const Ctx = struct {
        allocator: Allocator,
        io: std.Io,
        cfg: CatalogConfig,
        ev_em: *thread.OrderedEmitter,
        df_em: ?*thread.OrderedEmitter,
        err_em: ?*thread.OrderedEmitter,
    };
    const ctx: Ctx = .{
        .allocator = allocator,
        .io = io,
        .cfg = cfg,
        .ev_em = &ev_em,
        .df_em = df_em,
        .err_em = err_em,
    };

    const worker = struct {
        fn run(c: Ctx, idx: usize, item: InputItem) anyerror!FileScanStats {
            var ev_buf: std.Io.Writer.Allocating = .init(c.allocator);
            defer ev_buf.deinit();
            var df_buf: std.Io.Writer.Allocating = .init(c.allocator);
            defer df_buf.deinit();

            const st = scanBcifFile(
                c.allocator,
                c.io,
                item.path,
                c.cfg,
                &ev_buf,
                if (c.df_em != null) &df_buf else null,
            ) catch |err| {
                try c.ev_em.emit(idx, "");
                if (c.df_em) |dem| try dem.emit(idx, "");
                if (c.err_em) |eem| {
                    var ebuf: std.Io.Writer.Allocating = .init(c.allocator);
                    defer ebuf.deinit();
                    var jw = jsonl.JsonWriter.init(&ebuf.writer);
                    try jw.beginObject();
                    try jw.fieldString("file", item.path);
                    try jw.fieldString("error", @errorName(err));
                    try jw.endObject();
                    try ebuf.writer.writeByte('\n');
                    try eem.emit(idx, ebuf.written());
                }
                return err;
            };

            try c.ev_em.emit(idx, ev_buf.written());
            if (c.df_em) |dem| try dem.emit(idx, df_buf.written());
            if (c.err_em) |eem| try eem.emit(idx, "");
            return st;
        }
    }.run;

    var outcome = try thread.runBatch(
        InputItem,
        FileScanStats,
        allocator,
        items,
        weights,
        .{ .n_threads = cfg.threads, .fail_fast = cfg.fail_fast },
        ctx,
        worker,
    );
    defer outcome.deinit();

    var total_events: usize = 0;
    var total_diff_events: usize = 0;
    for (outcome.results) |maybe_s| {
        if (maybe_s) |s| {
            total_events += s.n_events;
            total_diff_events += s.n_diff_events;
        }
    }

    return .{
        .total_files = items.len,
        .succeeded = outcome.succeeded,
        .failed = outcome.failed,
        .total_events = total_events,
        .total_diff_events = total_diff_events,
    };
}

test "scanBcifBytes detects heteromeric interface, bridging water, covalent bond, missing span, and competing conformer ligand" {
    const alloc = std.testing.allocator;
    const bcif = commons.io.bcif;

    // Build a minimal multi-model canonical zprep BinaryCIF in memory:
    // Model 1: receptor chains A (entity 1) & B (entity 2), ligand LIG (sub 2) bridging A & B,
    //          covalent to A:CYS, bridging water HOH (sub 3), internal missing span on A near LIG.
    // Model 2: competing ligand ALT (sub 4) at the same spatial location!
    var arena_state = std.heap.ArenaAllocator.init(alloc);
    defer arena_state.deinit();
    const a = arena_state.allocator();

    const mkVal = struct {
        fn p(s: []const u8) bcif.Value {
            return .{ .text = s, .kind = .present };
        }
    }.p;

    const entry_cols = [_]bcif.Column{.{ .name = "id", .values = &.{mkVal("SYN1")} }};
    const prep_cols = [_]bcif.Column{
        .{ .name = "assembly_id", .values = &.{mkVal("1")} },
        .{ .name = "resolution", .values = &.{mkVal("1.500")} },
        .{ .name = "fallback_asym", .values = &.{mkVal("no")} },
        .{ .name = "conformer_fallback", .values = &.{mkVal("none")} },
    };
    const sub_cols = [_]bcif.Column{
        .{ .name = "id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("2"), mkVal("3"), mkVal("4") } },
        .{ .name = "label", .values = &.{ mkVal("A"), mkVal("B"), mkVal("C"), mkVal("W"), mkVal("D") } },
        .{ .name = "entity_id", .values = &.{ mkVal("1"), mkVal("2"), mkVal("3"), mkVal("4"), mkVal("5") } },
        .{ .name = "entity_type", .values = &.{ mkVal("polymer"), mkVal("polymer"), mkVal("non-polymer"), mkVal("water"), mkVal("non-polymer") } },
        .{ .name = "polymer_type", .values = &.{ mkVal("polypeptide(L)"), mkVal("polypeptide(L)"), mkVal("none"), mkVal("none"), mkVal("none") } },
        .{ .name = "same_type_unit_id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("2"), mkVal("3"), mkVal("4") } },
        .{ .name = "covalent_unit_id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("0"), mkVal("3"), mkVal("4") } },
        .{ .name = "prd_id", .values = &.{ mkVal(""), mkVal(""), mkVal(""), mkVal(""), mkVal("") } },
        .{ .name = "is_cyclic", .values = &.{ mkVal("no"), mkVal("no"), mkVal("no"), mkVal("no"), mkVal("no") } },
    };
    const miss_cols = [_]bcif.Column{
        .{ .name = "subunit_id", .values = &.{mkVal("0")} },
        .{ .name = "seq_start", .values = &.{mkVal("2")} },
        .{ .name = "seq_end", .values = &.{mkVal("7")} },
        .{ .name = "length", .values = &.{mkVal("6")} },
        .{ .name = "is_nterm", .values = &.{mkVal("no")} },
        .{ .name = "is_cterm", .values = &.{mkVal("no")} },
    };
    const conn_cols = [_]bcif.Column{
        .{ .name = "conn_type_id", .values = &.{mkVal("covale")} },
        .{ .name = "ptnr1_label_asym_id", .values = &.{mkVal("A")} },
        .{ .name = "ptnr1_label_comp_id", .values = &.{mkVal("CYS")} },
        .{ .name = "ptnr1_label_seq_id", .values = &.{mkVal("1")} },
        .{ .name = "ptnr2_label_asym_id", .values = &.{mkVal("C")} },
        .{ .name = "ptnr2_label_comp_id", .values = &.{mkVal("LIG")} },
        .{ .name = "ptnr2_label_seq_id", .values = &.{.{ .text = ".", .kind = .not_applicable }} },
    };

    // 2 models x (2 receptor atoms + 2 ligand atoms + 1 bridging water)
    const atom_cols = [_]bcif.Column{
        .{ .name = "type_symbol", .values = &.{ mkVal("C"), mkVal("C"), mkVal("C"), mkVal("N"), mkVal("O"), mkVal("C"), mkVal("C"), mkVal("C"), mkVal("O"), mkVal("O") } },
        .{ .name = "label_atom_id", .values = &.{ mkVal("CA"), mkVal("CA"), mkVal("C1"), mkVal("N1"), mkVal("O"), mkVal("CA"), mkVal("CA"), mkVal("C1"), mkVal("O1"), mkVal("O") } },
        .{ .name = "label_comp_id", .values = &.{ mkVal("CYS"), mkVal("TRP"), mkVal("LIG"), mkVal("LIG"), mkVal("HOH"), mkVal("CYS"), mkVal("TRP"), mkVal("ALT"), mkVal("ALT"), mkVal("HOH") } },
        .{ .name = "label_seq_id", .values = &.{ mkVal("1"), mkVal("1"), mkVal("0"), mkVal("0"), mkVal("0"), mkVal("1"), mkVal("1"), mkVal("0"), mkVal("0"), mkVal("0") } },
        .{ .name = "Cartn_x", .values = &.{ mkVal("0.000"), mkVal("3.800"), mkVal("2.000"), mkVal("2.500"), mkVal("0.500"), mkVal("0.000"), mkVal("3.800"), mkVal("2.100"), mkVal("2.600"), mkVal("0.500") } },
        .{ .name = "Cartn_y", .values = &.{ mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.500"), mkVal("2.200"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.500"), mkVal("2.200") } },
        .{ .name = "Cartn_z", .values = &.{ mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000"), mkVal("0.000") } },
        .{ .name = "auth_seq_id", .values = &.{ mkVal("10"), mkVal("20"), mkVal("101"), mkVal("101"), mkVal("201"), mkVal("10"), mkVal("20"), mkVal("102"), mkVal("102"), mkVal("201") } },
        .{ .name = "pdbx_PDB_model_num", .values = &.{ mkVal("1"), mkVal("1"), mkVal("1"), mkVal("1"), mkVal("1"), mkVal("2"), mkVal("2"), mkVal("2"), mkVal("2"), mkVal("2") } },
        .{ .name = "zbiokit_subunit_id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("2"), mkVal("2"), mkVal("3"), mkVal("0"), mkVal("1"), mkVal("4"), mkVal("4"), mkVal("3") } },
        .{ .name = "zbiokit_same_type_unit_id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("2"), mkVal("2"), mkVal("3"), mkVal("0"), mkVal("1"), mkVal("4"), mkVal("4"), mkVal("3") } },
        .{ .name = "zbiokit_covalent_unit_id", .values = &.{ mkVal("0"), mkVal("1"), mkVal("0"), mkVal("0"), mkVal("3"), mkVal("0"), mkVal("1"), mkVal("4"), mkVal("4"), mkVal("3") } },
    };

    const cats = [_]bcif.Category{
        .{ .name = "entry", .columns = &entry_cols },
        .{ .name = "zbiokit_prep", .columns = &prep_cols },
        .{ .name = "zbiokit_subunit", .columns = &sub_cols },
        .{ .name = "zbiokit_missing_span", .columns = &miss_cols },
        .{ .name = "struct_conn", .columns = &conn_cols },
        .{ .name = "atom_site", .columns = &atom_cols },
    };
    const blocks = try a.alloc(bcif.DataBlock, 1);
    blocks[0] = .{ .name = "SYN1", .categories = &cats };
    const doc: bcif.Document = .{ .arena = arena_state, .blocks = blocks };
    const encoded = try bcif.encode(alloc, doc);
    defer alloc.free(encoded);

    var ev_buf: std.Io.Writer.Allocating = .init(alloc);
    defer ev_buf.deinit();
    var df_buf: std.Io.Writer.Allocating = .init(alloc);
    defer df_buf.deinit();

    const st = try scanBcifBytes(alloc, encoded, "syn1.bcif", .{}, &ev_buf, &df_buf);
    try std.testing.expectEqual(@as(usize, 1), st.n_events);
    try std.testing.expectEqual(@as(usize, 1), st.n_diff_events);
    try std.testing.expectEqual(@as(usize, 2), st.n_models);

    const out = ev_buf.written();
    try std.testing.expect(std.mem.indexOf(u8, out, "\"n_contact_chains_4_5a\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"n_contact_entities_4_5a\":2") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"interchain_direct_contacts_4_5a\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"is_covalent\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"covale_partner_res\":\"CYS\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"n_bridging_waters\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"has_internal_missing_near_pocket\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"nearest_missing_span_len\":6") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"ligand_changes_across_models\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "\"alt_ligand_comp_id\":\"ALT\"") != null);
    try std.testing.expect(df_buf.written().len > 0);
}
