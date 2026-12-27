//! Single-parse residue-indexed SoA biomolecular `Structure`.
//!
//! Reads PDB, mmCIF, and BinaryCIF (including `.gz`, `.zst`, and `.lz4` wrappers)
//! ONCE via `zbiokit_commons.io` into a compact, owned Structure feeding every
//! downstream analysis module (`dssp`, `align`, `geom`, `contact`, `interface`,
//! `qc`, `sasa`, `pocket`, etc.) with zero temporary files.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const compress = commons.io.compress;
const pdb_io = commons.io.pdb;
const cif_parser = commons.io.cif_parser;
const bcif_io = commons.io.bcif;
const fast_parse = commons.io.fast_parse;

pub const Vec3 = [3]f64;

pub const Format = enum {
    pdb,
    mmcif,
    bcif,
};

pub const ParseOptions = struct {
    /// Include `HETATM` records (ligands, ions, waters).
    include_hetatm: bool = true,
    /// Exclude water molecules (`HOH`, `WAT`, `DOD`, `H2O`).
    skip_water: bool = false,
    /// Parse only the first model when multiple models exist.
    first_model_only: bool = true,
    /// Filter to a specific model number (overrides `first_model_only` when set).
    model_num: ?i32 = null,
    /// Keep only blank or first/preferred altloc (`0` = keep first seen per atom name).
    dedup_altloc: bool = true,
    /// For mmCIF/BinaryCIF, prefer `auth_*` identifiers over `label_*`.
    prefer_auth: bool = true,
    /// Maximum decompressed input file size in bytes.
    max_file_bytes: usize = 512 * 1024 * 1024,
};

pub const DisulfideBond = struct {
    chain1: u32, // offset in str_pool
    chain1_len: u8,
    seq1: i32,
    chain2: u32,
    chain2_len: u8,
    seq2: i32,
};

pub const StrSlice = struct {
    off: u32 = 0,
    len: u16 = 0,
};

pub const ResidueView = struct {
    idx: u32,
    chain_idx: u32,
    atom_start: u32,
    atom_end: u32,
    seq_id: i32,
    ins_code: u8,
    comp_id: []const u8,
    chain_id: []const u8,
    auth_chain_id: []const u8,
    is_hetatm: bool,
    is_protein: bool,
    n_atom: ?u32,
    ca_atom: ?u32,
    c_atom: ?u32,
    o_atom: ?u32,
    cb_atom: ?u32,
};

pub const Structure = struct {
    allocator: Allocator,
    /// Backing pool for all owned strings (atom names, res names, chain IDs, elements).
    str_pool: []u8 = &.{},
    format: Format = .pdb,
    source_name: []u8 = &.{},

    // --- Atom SoA (length = n_atoms) ---
    x: []f64 = &.{},
    y: []f64 = &.{},
    z: []f64 = &.{},
    occupancy: []f32 = &.{},
    bfactor: []f32 = &.{},
    serial: []i32 = &.{},
    atom_name: []StrSlice = &.{},
    element: []StrSlice = &.{},
    atom_res: []u32 = &.{},
    atom_is_hetatm: []bool = &.{},
    atom_alt_loc: []u8 = &.{},

    // --- Residue SoA (length = n_residues) ---
    res_chain: []u32 = &.{},
    res_atom_start: []u32 = &.{},
    res_atom_end: []u32 = &.{},
    res_seq_id: []i32 = &.{},
    /// mmCIF `label_seq_id` (`null_seq_id` when absent, e.g. non-polymer HETATM); equals `res_seq_id` for PDB.
    res_label_seq_id: []i32 = &.{},
    /// mmCIF `auth_seq_id` / PDB residue sequence number.
    res_auth_seq_id: []i32 = &.{},
    /// mmCIF `label_asym_id` per residue (falls back to `auth_asym_id` for PDB).
    res_label_asym_id: []StrSlice = &.{},
    /// mmCIF `label_entity_id` per residue (`""` when absent, e.g. PDB).
    res_entity_id: []StrSlice = &.{},
    res_ins_code: []u8 = &.{},
    res_comp_id: []StrSlice = &.{},
    res_is_hetatm: []bool = &.{},
    res_is_protein: []bool = &.{},
    /// Backbone & Cβ atom indices (`null_atom` if absent).
    res_n: []u32 = &.{},
    res_ca: []u32 = &.{},
    res_c: []u32 = &.{},
    res_o: []u32 = &.{},
    res_cb: []u32 = &.{},

    // --- Chain SoA (length = n_chains) ---
    chain_id: []StrSlice = &.{},
    chain_auth_id: []StrSlice = &.{},
    chain_res_start: []u32 = &.{},
    chain_res_end: []u32 = &.{},
    chain_is_polymer: []bool = &.{},

    // --- Metadata ---
    disulfides: []DisulfideBond = &.{},

    pub const null_atom: u32 = std.math.maxInt(u32);
    pub const null_seq_id: i32 = std.math.minInt(i32);

    pub fn deinit(self: *Structure) void {
        const a = self.allocator;
        if (self.str_pool.len > 0) a.free(self.str_pool);
        if (self.source_name.len > 0) a.free(self.source_name);
        if (self.x.len > 0) a.free(self.x);
        if (self.y.len > 0) a.free(self.y);
        if (self.z.len > 0) a.free(self.z);
        if (self.occupancy.len > 0) a.free(self.occupancy);
        if (self.bfactor.len > 0) a.free(self.bfactor);
        if (self.serial.len > 0) a.free(self.serial);
        if (self.atom_name.len > 0) a.free(self.atom_name);
        if (self.element.len > 0) a.free(self.element);
        if (self.atom_res.len > 0) a.free(self.atom_res);
        if (self.atom_is_hetatm.len > 0) a.free(self.atom_is_hetatm);
        if (self.atom_alt_loc.len > 0) a.free(self.atom_alt_loc);

        if (self.res_chain.len > 0) a.free(self.res_chain);
        if (self.res_atom_start.len > 0) a.free(self.res_atom_start);
        if (self.res_atom_end.len > 0) a.free(self.res_atom_end);
        if (self.res_seq_id.len > 0) a.free(self.res_seq_id);
        if (self.res_label_seq_id.len > 0) a.free(self.res_label_seq_id);
        if (self.res_auth_seq_id.len > 0) a.free(self.res_auth_seq_id);
        if (self.res_label_asym_id.len > 0) a.free(self.res_label_asym_id);
        if (self.res_entity_id.len > 0) a.free(self.res_entity_id);
        if (self.res_ins_code.len > 0) a.free(self.res_ins_code);
        if (self.res_comp_id.len > 0) a.free(self.res_comp_id);
        if (self.res_is_hetatm.len > 0) a.free(self.res_is_hetatm);
        if (self.res_is_protein.len > 0) a.free(self.res_is_protein);
        if (self.res_n.len > 0) a.free(self.res_n);
        if (self.res_ca.len > 0) a.free(self.res_ca);
        if (self.res_c.len > 0) a.free(self.res_c);
        if (self.res_o.len > 0) a.free(self.res_o);
        if (self.res_cb.len > 0) a.free(self.res_cb);

        if (self.chain_id.len > 0) a.free(self.chain_id);
        if (self.chain_auth_id.len > 0) a.free(self.chain_auth_id);
        if (self.chain_res_start.len > 0) a.free(self.chain_res_start);
        if (self.chain_res_end.len > 0) a.free(self.chain_res_end);
        if (self.chain_is_polymer.len > 0) a.free(self.chain_is_polymer);
        if (self.disulfides.len > 0) a.free(self.disulfides);
        self.* = undefined;
    }

    pub inline fn atomCount(self: *const Structure) usize {
        return self.x.len;
    }

    pub inline fn residueCount(self: *const Structure) usize {
        return self.res_seq_id.len;
    }

    pub inline fn chainCount(self: *const Structure) usize {
        return self.chain_id.len;
    }

    pub inline fn str(self: *const Structure, s: StrSlice) []const u8 {
        return self.str_pool[s.off .. s.off + s.len];
    }

    pub inline fn atomName(self: *const Structure, i: usize) []const u8 {
        return self.str(self.atom_name[i]);
    }

    pub inline fn atomElement(self: *const Structure, i: usize) []const u8 {
        return self.str(self.element[i]);
    }

    pub inline fn atomPos(self: *const Structure, i: usize) Vec3 {
        return .{ self.x[i], self.y[i], self.z[i] };
    }

    pub inline fn resCompId(self: *const Structure, r: usize) []const u8 {
        return self.str(self.res_comp_id[r]);
    }

    pub inline fn resChainId(self: *const Structure, r: usize) []const u8 {
        return self.str(self.chain_id[self.res_chain[r]]);
    }

    pub inline fn resAuthChainId(self: *const Structure, r: usize) []const u8 {
        return self.str(self.chain_auth_id[self.res_chain[r]]);
    }

    pub inline fn resLabelChainId(self: *const Structure, r: usize) []const u8 {
        if (self.res_label_asym_id.len > r) return self.str(self.res_label_asym_id[r]);
        return self.resChainId(r);
    }

    pub inline fn resEntityId(self: *const Structure, r: usize) []const u8 {
        if (self.res_entity_id.len > r) return self.str(self.res_entity_id[r]);
        return "";
    }

    pub inline fn resLabelSeqId(self: *const Structure, r: usize) i32 {
        if (self.res_label_seq_id.len > r) return self.res_label_seq_id[r];
        return self.res_seq_id[r];
    }

    pub inline fn resAuthSeqId(self: *const Structure, r: usize) i32 {
        if (self.res_auth_seq_id.len > r) return self.res_auth_seq_id[r];
        return self.res_seq_id[r];
    }

    pub inline fn chainName(self: *const Structure, c: usize) []const u8 {
        return self.str(self.chain_id[c]);
    }

    pub inline fn chainAuthName(self: *const Structure, c: usize) []const u8 {
        return self.str(self.chain_auth_id[c]);
    }

    pub fn residueView(self: *const Structure, r: usize) ResidueView {
        const ci = self.res_chain[r];
        return .{
            .idx = @intCast(r),
            .chain_idx = ci,
            .atom_start = self.res_atom_start[r],
            .atom_end = self.res_atom_end[r],
            .seq_id = self.res_seq_id[r],
            .ins_code = self.res_ins_code[r],
            .comp_id = self.str(self.res_comp_id[r]),
            .chain_id = self.str(self.chain_id[ci]),
            .auth_chain_id = self.str(self.chain_auth_id[ci]),
            .is_hetatm = self.res_is_hetatm[r],
            .is_protein = self.res_is_protein[r],
            .n_atom = optAtom(self.res_n[r]),
            .ca_atom = optAtom(self.res_ca[r]),
            .c_atom = optAtom(self.res_c[r]),
            .o_atom = optAtom(self.res_o[r]),
            .cb_atom = optAtom(self.res_cb[r]),
        };
    }

    /// Find an atom by name inside residue `r`.
    pub fn findAtom(self: *const Structure, r: usize, name: []const u8) ?u32 {
        const start = self.res_atom_start[r];
        const end = self.res_atom_end[r];
        var i = start;
        while (i < end) : (i += 1) {
            if (std.mem.eql(u8, self.atomName(i), name)) return i;
        }
        return null;
    }

    /// Return mean B-factor (or pLDDT on AlphaFold/ESMFold/Boltz outputs) over Cα atoms
    /// (falling back to all atoms if no Cα atoms exist).
    pub fn meanBfactor(self: *const Structure) f64 {
        var sum: f64 = 0;
        var count: usize = 0;
        for (0..self.residueCount()) |r| {
            const ca = self.res_ca[r];
            if (ca != null_atom) {
                sum += @floatCast(self.bfactor[ca]);
                count += 1;
            }
        }
        if (count == 0) {
            for (self.bfactor) |b| {
                sum += @floatCast(b);
                count += 1;
            }
        }
        return if (count > 0) sum / @as(f64, @floatFromInt(count)) else 0.0;
    }

    /// Count heavy (non-hydrogen) atoms.
    pub fn heavyAtomCount(self: *const Structure) usize {
        var n: usize = 0;
        for (0..self.atomCount()) |i| {
            if (!isHydrogenElement(self.atomElement(i))) n += 1;
        }
        return n;
    }

    /// Count polymer (protein) chains.
    pub fn polymerChainCount(self: *const Structure) usize {
        var n: usize = 0;
        for (self.chain_is_polymer) |p| if (p) {
            n += 1;
        };
        return n;
    }

    /// Count protein residues.
    pub fn proteinResidueCount(self: *const Structure) usize {
        var n: usize = 0;
        for (self.res_is_protein) |p| if (p) {
            n += 1;
        };
        return n;
    }

    /// One-letter sequence for protein residues in a chain (or all protein residues if `chain_idx == null`).
    pub fn extractSequence(self: *const Structure, allocator: Allocator, chain_idx: ?u32) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(allocator);
        for (0..self.residueCount()) |r| {
            if (!self.res_is_protein[r]) continue;
            if (chain_idx) |ci| {
                if (self.res_chain[r] != ci) continue;
            }
            try out.append(allocator, compToOneLetter(self.resCompId(r)));
        }
        return out.toOwnedSlice(allocator);
    }

    /// Collect all protein Cα coordinates (optionally restricted to one chain).
    pub fn extractCaCoords(self: *const Structure, allocator: Allocator, chain_idx: ?u32) ![]Vec3 {
        var out: std.ArrayList(Vec3) = .empty;
        errdefer out.deinit(allocator);
        for (0..self.residueCount()) |r| {
            if (!self.res_is_protein[r]) continue;
            if (chain_idx) |ci| {
                if (self.res_chain[r] != ci) continue;
            }
            const ca = self.res_ca[r];
            if (ca == null_atom) continue;
            try out.append(allocator, self.atomPos(ca));
        }
        return out.toOwnedSlice(allocator);
    }

    /// Build a flat `[3]f64` coordinate array for all atoms (used with `zbiokit_commons.spatial.Grid`).
    pub fn atomCoords(self: *const Structure, allocator: Allocator) ![]Vec3 {
        const coords = try allocator.alloc(Vec3, self.atomCount());
        for (0..self.atomCount()) |i| {
            coords[i] = .{ self.x[i], self.y[i], self.z[i] };
        }
        return coords;
    }

    /// Build a new `Structure` containing complete intact residues selected by `keep_res`.
    pub fn sliceResidues(self: *const Structure, allocator: Allocator, keep_res: []const bool) !Structure {
        var b = Builder{ .allocator = allocator };
        defer b.deinit();

        const copy_opts: ParseOptions = .{
            .include_hetatm = true,
            .skip_water = false,
            .dedup_altloc = false,
        };

        const n_res = @min(self.residueCount(), keep_res.len);
        for (0..n_res) |r| {
            if (!keep_res[r]) continue;
            const comp = self.resCompId(r);
            const ch = self.resChainId(r);
            const auth_ch = self.resAuthChainId(r);
            const label_ch = self.resLabelChainId(r);
            const ent = self.resEntityId(r);
            const rseq = self.res_seq_id[r];
            const lseq = self.resLabelSeqId(r);
            const aseq = self.resAuthSeqId(r);
            const ins = self.res_ins_code[r];
            const is_het = self.res_is_hetatm[r];

            var ai = self.res_atom_start[r];
            while (ai < self.res_atom_end[r]) : (ai += 1) {
                try b.addAtom(.{
                    .x = self.x[ai],
                    .y = self.y[ai],
                    .z = self.z[ai],
                    .occupancy = self.occupancy[ai],
                    .bfactor = self.bfactor[ai],
                    .serial = self.serial[ai],
                    .atom_name = self.atomName(ai),
                    .element = self.atomElement(ai),
                    .comp_id = comp,
                    .chain_id = ch,
                    .auth_chain_id = auth_ch,
                    .label_chain_id = label_ch,
                    .entity_id = ent,
                    .res_seq = rseq,
                    .label_seq = lseq,
                    .auth_seq = aseq,
                    .ins_code = ins,
                    .alt_loc = self.atom_alt_loc[ai],
                    .is_hetatm = is_het,
                }, copy_opts);
            }
        }

        var out = try b.finish();
        out.format = self.format;
        out.source_name = try allocator.dupe(u8, self.source_name);
        return out;
    }

    /// Build a complete-residue local-shell receptor `Structure` containing all non-water
    /// polymer receptor residues (`!res_is_hetatm` and not marked in `exclude_res_mask`)
    /// that have at least one heavy atom within `radius` Å of any atom in `ligand_coords`.
    pub fn sliceLocalShell(
        self: *const Structure,
        allocator: Allocator,
        ligand_coords: []const Vec3,
        radius: f64,
        exclude_res_mask: ?[]const bool,
    ) !Structure {
        const n_res = self.residueCount();
        const keep_res = try allocator.alloc(bool, n_res);
        defer allocator.free(keep_res);
        @memset(keep_res, false);

        const r2 = radius * radius;
        if (ligand_coords.len > 0 and radius > 0.0) {
            for (0..n_res) |r| {
                if (self.res_is_hetatm[r]) continue;
                if (isWater(self.resCompId(r))) continue;
                if (exclude_res_mask) |mask| {
                    if (r < mask.len and mask[r]) continue;
                }
                var hit = false;
                var ai = self.res_atom_start[r];
                outer: while (ai < self.res_atom_end[r]) : (ai += 1) {
                    if (isHydrogenElement(self.atomElement(ai))) continue;
                    const ax = self.x[ai];
                    const ay = self.y[ai];
                    const az = self.z[ai];
                    for (ligand_coords) |lp| {
                        const dx = ax - lp[0];
                        const dy = ay - lp[1];
                        const dz = az - lp[2];
                        if (dx * dx + dy * dy + dz * dz <= r2) {
                            hit = true;
                            break :outer;
                        }
                    }
                }
                if (hit) keep_res[r] = true;
            }
        }
        return self.sliceResidues(allocator, keep_res);
    }

    /// Serialize this structure to PDB text in memory (for passing to libraries that
    /// take PDB text without touching the filesystem, e.g., `zpropka` or `zhyd`).
    pub fn toPdbBytes(self: *const Structure, allocator: Allocator) ![]u8 {
        return self.toPdbBytesWithChainMap(allocator, null);
    }

    /// Like `toPdbBytes`, optionally overriding the single-character PDB chain ID
    /// per residue (`res_chain_char.len == self.residueCount()`) to prevent collisions
    /// when multi-character mmCIF/BinaryCIF chain IDs (e.g. `AA`, `AB`, `A_2`) share
    /// the same first byte.
    pub fn toPdbBytesWithChainMap(
        self: *const Structure,
        allocator: Allocator,
        res_chain_char: ?[]const u8,
    ) ![]u8 {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        errdefer aw.deinit();
        const w = &aw.writer;
        for (0..self.atomCount()) |i| {
            const r = self.atom_res[i];
            const rec = if (self.atom_is_hetatm[i]) "HETATM" else "ATOM  ";
            const serial_mod: u32 = @intCast(@mod(self.serial[i], 100000));
            const raw_name = self.atomName(i);
            const name = if (raw_name.len >= 2 and ((raw_name[0] == '"' and raw_name[raw_name.len - 1] == '"') or (raw_name[0] == '\'' and raw_name[raw_name.len - 1] == '\'')))
                raw_name[1 .. raw_name.len - 1]
            else
                raw_name;
            const comp = self.resCompId(r);
            const ch = self.resAuthChainId(r);
            const ch_byte: u8 = if (res_chain_char) |cm|
                (if (r < cm.len) cm[r] else 'A')
            else if (ch.len > 0)
                ch[0]
            else
                'A';
            const res_seq: i32 = std.math.clamp(self.res_seq_id[r], -999, 9999);
            var res_seq_field: [4]u8 = undefined;
            if (res_seq >= 0) {
                _ = std.fmt.bufPrint(&res_seq_field, "{d:>4}", .{@as(u32, @intCast(res_seq))}) catch unreachable;
            } else {
                _ = std.fmt.bufPrint(&res_seq_field, "{d:>4}", .{res_seq}) catch unreachable;
            }
            const ins: u8 = if (self.res_ins_code[r] != 0) self.res_ins_code[r] else ' ';
            const elem = self.atomElement(i);
            var name_field: [4]u8 = .{ ' ', ' ', ' ', ' ' };
            if (name.len >= 4) {
                @memcpy(&name_field, name[0..4]);
            } else if (elem.len == 2 and name.len >= 2) {
                @memcpy(name_field[0..name.len], name);
            } else {
                const start: usize = if (name.len < 4) 1 else 0;
                const copy_len = @min(name.len, 4 - start);
                @memcpy(name_field[start .. start + copy_len], name[0..copy_len]);
            }
            var comp_field: [3]u8 = .{ ' ', ' ', ' ' };
            if (comp.len >= 3) {
                @memcpy(&comp_field, comp[comp.len - 3 ..]);
            } else {
                @memcpy(comp_field[3 - comp.len ..], comp);
            }
            var elem_field: [2]u8 = .{ ' ', ' ' };
            if (elem.len >= 2) {
                elem_field[0] = std.ascii.toUpper(elem[0]);
                elem_field[1] = std.ascii.toUpper(elem[1]);
            } else if (elem.len == 1) {
                elem_field[1] = std.ascii.toUpper(elem[0]);
            }
            try w.print(
                "{s}{d:>5} {s} {s} {c}{s}{c}   {d:>8.3}{d:>8.3}{d:>8.3}{d:>6.2}{d:>6.2}          {s}\n",
                .{
                    rec,
                    serial_mod,
                    name_field,
                    comp_field,
                    ch_byte,
                    res_seq_field,
                    ins,
                    self.x[i],
                    self.y[i],
                    self.z[i],
                    self.occupancy[i],
                    self.bfactor[i],
                    elem_field,
                },
            );
        }
        try w.writeAll("END\n");
        return aw.toOwnedSlice();
    }
};

inline fn optAtom(idx: u32) ?u32 {
    return if (idx == Structure.null_atom) null else idx;
}

pub fn isWater(comp_id: []const u8) bool {
    return std.ascii.eqlIgnoreCase(comp_id, "HOH") or
        std.ascii.eqlIgnoreCase(comp_id, "WAT") or
        std.ascii.eqlIgnoreCase(comp_id, "DOD") or
        std.ascii.eqlIgnoreCase(comp_id, "H2O") or
        std.ascii.eqlIgnoreCase(comp_id, "SOL") or
        std.ascii.eqlIgnoreCase(comp_id, "TIP") or
        std.ascii.eqlIgnoreCase(comp_id, "TIP3");
}

pub fn isHydrogenElement(elem: []const u8) bool {
    return elem.len == 1 and (elem[0] == 'H' or elem[0] == 'h' or elem[0] == 'D' or elem[0] == 'd');
}

pub fn isStandardAminoAcid(comp_id: []const u8) bool {
    return compToOneLetter(comp_id) != 'X' or
        std.ascii.eqlIgnoreCase(comp_id, "MSE") or
        std.ascii.eqlIgnoreCase(comp_id, "SEC") or
        std.ascii.eqlIgnoreCase(comp_id, "PYL") or
        std.ascii.eqlIgnoreCase(comp_id, "UNK");
}

pub fn isAminoAcidLike(comp_id: []const u8) bool {
    if (isStandardAminoAcid(comp_id)) return true;
    const extras = [_][]const u8{
        "HSD", "HSE", "HSP", "HID", "HIE", "HIP", "CYX", "CYM", "ASH", "GLH", "LYN",
        "SEP", "TPO", "PTR", "CSO", "CSD", "CME", "HYP", "MLY", "M3L", "PCA",
    };
    for (extras) |e| {
        if (std.ascii.eqlIgnoreCase(comp_id, e)) return true;
    }
    return false;
}

pub fn compToOneLetter(comp_id: []const u8) u8 {
    if (comp_id.len != 3) return 'X';
    var buf: [3]u8 = undefined;
    for (comp_id, 0..) |c, i| buf[i] = std.ascii.toUpper(c);
    const s = &buf;
    if (std.mem.eql(u8, s, "ALA")) return 'A';
    if (std.mem.eql(u8, s, "ARG")) return 'R';
    if (std.mem.eql(u8, s, "ASN")) return 'N';
    if (std.mem.eql(u8, s, "ASP")) return 'D';
    if (std.mem.eql(u8, s, "CYS") or std.mem.eql(u8, s, "CYX") or std.mem.eql(u8, s, "CYM")) return 'C';
    if (std.mem.eql(u8, s, "GLN")) return 'Q';
    if (std.mem.eql(u8, s, "GLU") or std.mem.eql(u8, s, "GLH")) return 'E';
    if (std.mem.eql(u8, s, "GLY")) return 'G';
    if (std.mem.eql(u8, s, "HIS") or std.mem.eql(u8, s, "HSD") or std.mem.eql(u8, s, "HSE") or std.mem.eql(u8, s, "HSP") or std.mem.eql(u8, s, "HID") or std.mem.eql(u8, s, "HIE") or std.mem.eql(u8, s, "HIP")) return 'H';
    if (std.mem.eql(u8, s, "ILE")) return 'I';
    if (std.mem.eql(u8, s, "LEU")) return 'L';
    if (std.mem.eql(u8, s, "LYS") or std.mem.eql(u8, s, "LYN")) return 'K';
    if (std.mem.eql(u8, s, "MET") or std.mem.eql(u8, s, "MSE")) return 'M';
    if (std.mem.eql(u8, s, "PHE")) return 'F';
    if (std.mem.eql(u8, s, "PRO") or std.mem.eql(u8, s, "HYP")) return 'P';
    if (std.mem.eql(u8, s, "SER") or std.mem.eql(u8, s, "SEP")) return 'S';
    if (std.mem.eql(u8, s, "THR") or std.mem.eql(u8, s, "TPO")) return 'T';
    if (std.mem.eql(u8, s, "TRP")) return 'W';
    if (std.mem.eql(u8, s, "TYR") or std.mem.eql(u8, s, "PTR")) return 'Y';
    if (std.mem.eql(u8, s, "VAL")) return 'V';
    if (std.mem.eql(u8, s, "ASH")) return 'D';
    return 'X';
}

pub fn detectFormat(path: []const u8, data: []const u8) Format {
    if (bcif_io.looksLike(data)) return .bcif;
    const base = compress.stripExtension(path);
    if (std.ascii.endsWithIgnoreCase(base, ".bcif")) return .bcif;
    if (std.ascii.endsWithIgnoreCase(base, ".cif") or std.ascii.endsWithIgnoreCase(base, ".mmcif")) return .mmcif;
    if (std.ascii.endsWithIgnoreCase(base, ".pdb") or std.ascii.endsWithIgnoreCase(base, ".ent")) return .pdb;
    // Content fallback
    const trimmed = std.mem.trimStart(u8, data, " \t\r\n");
    if (std.mem.startsWith(u8, trimmed, "data_") or std.mem.startsWith(u8, trimmed, "loop_") or std.mem.startsWith(u8, trimmed, "_atom_site")) {
        return .mmcif;
    }
    return .pdb;
}

/// Read and parse a structure file from disk (supports `.pdb`, `.cif`, `.mmcif`, `.bcif`,
/// plus `.gz`, `.zst`, and `.lz4` wrappers).
pub fn parseFile(allocator: Allocator, io: std.Io, path: []const u8, opts: ParseOptions) !Structure {
    const raw = try compress.readFileMaybeCompressed(allocator, io, path, opts.max_file_bytes);
    defer allocator.free(raw);
    return parseBytes(allocator, path, raw, opts);
}

/// Parse a structure from an in-memory buffer (automatically decompressing if wrapped).
pub fn parseBytes(allocator: Allocator, name: []const u8, raw_bytes: []const u8, opts: ParseOptions) !Structure {
    const data = try compress.decompressMaybeSlice(allocator, raw_bytes, opts.max_file_bytes);
    defer allocator.free(data);

    const fmt = detectFormat(name, data);
    var s = switch (fmt) {
        .pdb => try parsePdb(allocator, data, opts),
        .mmcif => try parseMmcif(allocator, data, opts),
        .bcif => try parseBcif(allocator, data, opts),
    };
    s.format = fmt;
    s.source_name = try allocator.dupe(u8, name);
    return s;
}

// ============================================================================
// Internal builder that interns strings and builds residue/chain SoA indices
// ============================================================================

const RawAtom = struct {
    x: f64,
    y: f64,
    z: f64,
    occupancy: f32,
    bfactor: f32,
    serial: i32,
    atom_name: []const u8,
    element: []const u8,
    comp_id: []const u8,
    chain_id: []const u8,
    auth_chain_id: []const u8,
    label_chain_id: []const u8,
    entity_id: []const u8 = "",
    res_seq: i32,
    label_seq: i32,
    auth_seq: i32,
    ins_code: u8,
    alt_loc: u8,
    is_hetatm: bool,
};

const Builder = struct {
    allocator: Allocator,
    pool: std.ArrayList(u8) = .empty,
    intern_map: std.StringHashMapUnmanaged(StrSlice) = .empty,

    // Atom arrays
    x: std.ArrayList(f64) = .empty,
    y: std.ArrayList(f64) = .empty,
    z: std.ArrayList(f64) = .empty,
    occupancy: std.ArrayList(f32) = .empty,
    bfactor: std.ArrayList(f32) = .empty,
    serial: std.ArrayList(i32) = .empty,
    atom_name: std.ArrayList(StrSlice) = .empty,
    element: std.ArrayList(StrSlice) = .empty,
    atom_res: std.ArrayList(u32) = .empty,
    atom_is_hetatm: std.ArrayList(bool) = .empty,
    atom_alt_loc: std.ArrayList(u8) = .empty,

    // Residue arrays
    res_chain: std.ArrayList(u32) = .empty,
    res_atom_start: std.ArrayList(u32) = .empty,
    res_atom_end: std.ArrayList(u32) = .empty,
    res_seq_id: std.ArrayList(i32) = .empty,
    res_label_seq_id: std.ArrayList(i32) = .empty,
    res_auth_seq_id: std.ArrayList(i32) = .empty,
    res_label_asym_id: std.ArrayList(StrSlice) = .empty,
    res_entity_id: std.ArrayList(StrSlice) = .empty,
    res_ins_code: std.ArrayList(u8) = .empty,
    res_comp_id: std.ArrayList(StrSlice) = .empty,
    res_is_hetatm: std.ArrayList(bool) = .empty,
    res_is_protein: std.ArrayList(bool) = .empty,
    res_n: std.ArrayList(u32) = .empty,
    res_ca: std.ArrayList(u32) = .empty,
    res_c: std.ArrayList(u32) = .empty,
    res_o: std.ArrayList(u32) = .empty,
    res_cb: std.ArrayList(u32) = .empty,

    // Chain arrays
    chain_id: std.ArrayList(StrSlice) = .empty,
    chain_auth_id: std.ArrayList(StrSlice) = .empty,
    chain_res_start: std.ArrayList(u32) = .empty,
    chain_res_end: std.ArrayList(u32) = .empty,
    chain_is_polymer: std.ArrayList(bool) = .empty,

    // Disulfides
    disulfides: std.ArrayList(DisulfideBond) = .empty,

    // Altloc dedup tracking inside current residue
    seen_names: std.ArrayList(StrSlice) = .empty,
    has_cur_res: bool = false,
    cur_chain_str: StrSlice = .{},
    cur_res_seq: i32 = 0,
    cur_ins_code: u8 = 0,
    cur_comp_str: StrSlice = .{},
    cur_hetatm: bool = false,
    cur_chain_idx: u32 = 0,
    cur_res_idx: u32 = 0,

    fn deinit(self: *Builder) void {
        const a = self.allocator;
        self.pool.deinit(a);
        self.intern_map.deinit(a);
        self.x.deinit(a);
        self.y.deinit(a);
        self.z.deinit(a);
        self.occupancy.deinit(a);
        self.bfactor.deinit(a);
        self.serial.deinit(a);
        self.atom_name.deinit(a);
        self.element.deinit(a);
        self.atom_res.deinit(a);
        self.atom_is_hetatm.deinit(a);
        self.atom_alt_loc.deinit(a);
        self.res_chain.deinit(a);
        self.res_atom_start.deinit(a);
        self.res_atom_end.deinit(a);
        self.res_seq_id.deinit(a);
        self.res_label_seq_id.deinit(a);
        self.res_auth_seq_id.deinit(a);
        self.res_label_asym_id.deinit(a);
        self.res_entity_id.deinit(a);
        self.res_ins_code.deinit(a);
        self.res_comp_id.deinit(a);
        self.res_is_hetatm.deinit(a);
        self.res_is_protein.deinit(a);
        self.res_n.deinit(a);
        self.res_ca.deinit(a);
        self.res_c.deinit(a);
        self.res_o.deinit(a);
        self.res_cb.deinit(a);
        self.chain_id.deinit(a);
        self.chain_auth_id.deinit(a);
        self.chain_res_start.deinit(a);
        self.chain_res_end.deinit(a);
        self.chain_is_polymer.deinit(a);
        self.disulfides.deinit(a);
        self.seen_names.deinit(a);
    }

    fn intern(self: *Builder, s: []const u8) !StrSlice {
        if (s.len == 0) return .{ .off = 0, .len = 0 };
        if (self.intern_map.get(s)) |existing| return existing;
        const off: u32 = @intCast(self.pool.items.len);
        const len: u16 = @intCast(@min(s.len, std.math.maxInt(u16)));
        try self.pool.appendSlice(self.allocator, s[0..len]);
        const sl = StrSlice{ .off = off, .len = len };
        // Re-key map safely after pool may have grown: store only slices from the owned pool
        // by rebuilding if needed. Even simpler: linear-check or store offsets.
        // We use a separate lookup only if pool didn't relocate; safer to refresh via off.
        try self.intern_map.put(self.allocator, self.pool.items[off .. off + len], sl);
        return sl;
    }

    /// Safe intern using offset scan when hashmap keys could dangle on ArrayList reallocation.
    fn internSafe(self: *Builder, s: []const u8) !StrSlice {
        if (s.len == 0) return .{ .off = 0, .len = 0 };
        const len: u16 = @intCast(@min(s.len, std.math.maxInt(u16)));
        const slice = s[0..len];
        // ALWAYS look up first — keys point into `self.pool.items` which is valid here.
        if (self.intern_map.get(slice)) |existing| return existing;
        const prev_cap = self.pool.capacity;
        const off: u32 = @intCast(self.pool.items.len);
        try self.pool.appendSlice(self.allocator, slice);
        const sl = StrSlice{ .off = off, .len = len };
        if (self.pool.capacity != prev_cap) {
            // Pool reallocated; rebuild intern_map keys pointing into new backing buffer.
            var new_map: std.StringHashMapUnmanaged(StrSlice) = .empty;
            var it = self.intern_map.valueIterator();
            while (it.next()) |val| {
                try new_map.put(self.allocator, self.pool.items[val.off .. val.off + val.len], val.*);
            }
            self.intern_map.deinit(self.allocator);
            self.intern_map = new_map;
        }
        try self.intern_map.put(self.allocator, self.pool.items[off .. off + len], sl);
        return sl;
    }

    fn poolSlice(self: *const Builder, s: StrSlice) []const u8 {
        return self.pool.items[s.off .. s.off + s.len];
    }

    fn addAtom(self: *Builder, atom: RawAtom, opts: ParseOptions) !void {
        if (!opts.include_hetatm and atom.is_hetatm) return;
        if (opts.skip_water and isWater(atom.comp_id)) return;

        const ch_s = try self.internSafe(atom.chain_id);
        const auth_ch_s = try self.internSafe(atom.auth_chain_id);
        const label_ch_s = try self.internSafe(atom.label_chain_id);
        const ent_s = try self.internSafe(atom.entity_id);
        const comp_s = try self.internSafe(atom.comp_id);
        const name_s = try self.internSafe(atom.atom_name);
        const elem_str = if (atom.element.len > 0) atom.element else inferElement(atom.atom_name);
        const elem_s = try self.internSafe(elem_str);

        const same_res = self.has_cur_res and
            self.cur_chain_str.off == ch_s.off and
            self.cur_chain_str.len == ch_s.len and
            self.cur_res_seq == atom.res_seq and
            self.cur_ins_code == atom.ins_code and
            self.cur_comp_str.off == comp_s.off and
            self.cur_comp_str.len == comp_s.len and
            self.cur_hetatm == atom.is_hetatm;

        if (!same_res) {
            const need_new_chain = !self.has_cur_res or
                self.cur_chain_str.off != ch_s.off or
                self.cur_chain_str.len != ch_s.len or
                (self.cur_hetatm != atom.is_hetatm and atom.is_hetatm == false);

            // Note: PDB structures sometimes have HETATM ligands sharing a chain ID
            // with the protein, so only open a new chain if chain ID changed.
            const chain_changed = !self.has_cur_res or
                self.cur_chain_str.off != ch_s.off or
                self.cur_chain_str.len != ch_s.len;
            _ = need_new_chain;

            if (chain_changed) {
                if (self.has_cur_res) {
                    self.chain_res_end.items[self.cur_chain_idx] = @intCast(self.res_seq_id.items.len);
                }
                self.cur_chain_idx = @intCast(self.chain_id.items.len);
                try self.chain_id.append(self.allocator, ch_s);
                try self.chain_auth_id.append(self.allocator, auth_ch_s);
                try self.chain_res_start.append(self.allocator, @intCast(self.res_seq_id.items.len));
                try self.chain_res_end.append(self.allocator, @intCast(self.res_seq_id.items.len));
                try self.chain_is_polymer.append(self.allocator, false);
            }

            if (self.has_cur_res) {
                self.res_atom_end.items[self.cur_res_idx] = @intCast(self.x.items.len);
            }

            self.cur_res_idx = @intCast(self.res_seq_id.items.len);
            const is_prot = !atom.is_hetatm and isAminoAcidLike(atom.comp_id);
            try self.res_chain.append(self.allocator, self.cur_chain_idx);
            try self.res_atom_start.append(self.allocator, @intCast(self.x.items.len));
            try self.res_atom_end.append(self.allocator, @intCast(self.x.items.len));
            try self.res_seq_id.append(self.allocator, atom.res_seq);
            try self.res_label_seq_id.append(self.allocator, atom.label_seq);
            try self.res_auth_seq_id.append(self.allocator, atom.auth_seq);
            try self.res_label_asym_id.append(self.allocator, label_ch_s);
            try self.res_entity_id.append(self.allocator, ent_s);
            try self.res_ins_code.append(self.allocator, atom.ins_code);
            try self.res_comp_id.append(self.allocator, comp_s);
            try self.res_is_hetatm.append(self.allocator, atom.is_hetatm);
            try self.res_is_protein.append(self.allocator, is_prot);
            try self.res_n.append(self.allocator, Structure.null_atom);
            try self.res_ca.append(self.allocator, Structure.null_atom);
            try self.res_c.append(self.allocator, Structure.null_atom);
            try self.res_o.append(self.allocator, Structure.null_atom);
            try self.res_cb.append(self.allocator, Structure.null_atom);
            if (is_prot) self.chain_is_polymer.items[self.cur_chain_idx] = true;

            self.seen_names.clearRetainingCapacity();
            self.has_cur_res = true;
            self.cur_chain_str = ch_s;
            self.cur_res_seq = atom.res_seq;
            self.cur_ins_code = atom.ins_code;
            self.cur_comp_str = comp_s;
            self.cur_hetatm = atom.is_hetatm;
        }

        if (opts.dedup_altloc) {
            for (self.seen_names.items) |prev_name| {
                if (prev_name.off == name_s.off and prev_name.len == name_s.len) return;
            }
            try self.seen_names.append(self.allocator, name_s);
        }

        const ai: u32 = @intCast(self.x.items.len);
        try self.x.append(self.allocator, atom.x);
        try self.y.append(self.allocator, atom.y);
        try self.z.append(self.allocator, atom.z);
        try self.occupancy.append(self.allocator, atom.occupancy);
        try self.bfactor.append(self.allocator, atom.bfactor);
        try self.serial.append(self.allocator, atom.serial);
        try self.atom_name.append(self.allocator, name_s);
        try self.element.append(self.allocator, elem_s);
        try self.atom_res.append(self.allocator, self.cur_res_idx);
        try self.atom_is_hetatm.append(self.allocator, atom.is_hetatm);
        try self.atom_alt_loc.append(self.allocator, atom.alt_loc);

        // Cache backbone & Cβ indices
        const nm = self.poolSlice(name_s);
        if (nm.len == 1) {
            if (nm[0] == 'N' and self.res_n.items[self.cur_res_idx] == Structure.null_atom) self.res_n.items[self.cur_res_idx] = ai;
            if (nm[0] == 'C' and self.res_c.items[self.cur_res_idx] == Structure.null_atom) self.res_c.items[self.cur_res_idx] = ai;
            if (nm[0] == 'O' and self.res_o.items[self.cur_res_idx] == Structure.null_atom) self.res_o.items[self.cur_res_idx] = ai;
        } else if (nm.len == 2 and nm[0] == 'C') {
            if (nm[1] == 'A' and self.res_ca.items[self.cur_res_idx] == Structure.null_atom) self.res_ca.items[self.cur_res_idx] = ai;
            if (nm[1] == 'B' and self.res_cb.items[self.cur_res_idx] == Structure.null_atom) self.res_cb.items[self.cur_res_idx] = ai;
        } else if (std.mem.eql(u8, nm, "OXT") and self.res_o.items[self.cur_res_idx] == Structure.null_atom) {
            // Keep null for missing O; do not substitute OXT.
        }
    }

    fn finish(self: *Builder) !Structure {
        if (self.has_cur_res) {
            self.res_atom_end.items[self.cur_res_idx] = @intCast(self.x.items.len);
            self.chain_res_end.items[self.cur_chain_idx] = @intCast(self.res_seq_id.items.len);
        }
        // Mark residue as protein if it has N, CA, C, O (handles modified/non-standard polymer residues).
        for (0..self.res_seq_id.items.len) |r| {
            if (!self.res_is_hetatm.items[r] and
                self.res_n.items[r] != Structure.null_atom and
                self.res_ca.items[r] != Structure.null_atom and
                self.res_c.items[r] != Structure.null_atom and
                self.res_o.items[r] != Structure.null_atom)
            {
                self.res_is_protein.items[r] = true;
                self.chain_is_polymer.items[self.res_chain.items[r]] = true;
            }
        }
        const a = self.allocator;
        return .{
            .allocator = a,
            .str_pool = try self.pool.toOwnedSlice(a),
            .x = try self.x.toOwnedSlice(a),
            .y = try self.y.toOwnedSlice(a),
            .z = try self.z.toOwnedSlice(a),
            .occupancy = try self.occupancy.toOwnedSlice(a),
            .bfactor = try self.bfactor.toOwnedSlice(a),
            .serial = try self.serial.toOwnedSlice(a),
            .atom_name = try self.atom_name.toOwnedSlice(a),
            .element = try self.element.toOwnedSlice(a),
            .atom_res = try self.atom_res.toOwnedSlice(a),
            .atom_is_hetatm = try self.atom_is_hetatm.toOwnedSlice(a),
            .atom_alt_loc = try self.atom_alt_loc.toOwnedSlice(a),
            .res_chain = try self.res_chain.toOwnedSlice(a),
            .res_atom_start = try self.res_atom_start.toOwnedSlice(a),
            .res_atom_end = try self.res_atom_end.toOwnedSlice(a),
            .res_seq_id = try self.res_seq_id.toOwnedSlice(a),
            .res_label_seq_id = try self.res_label_seq_id.toOwnedSlice(a),
            .res_auth_seq_id = try self.res_auth_seq_id.toOwnedSlice(a),
            .res_label_asym_id = try self.res_label_asym_id.toOwnedSlice(a),
            .res_entity_id = try self.res_entity_id.toOwnedSlice(a),
            .res_ins_code = try self.res_ins_code.toOwnedSlice(a),
            .res_comp_id = try self.res_comp_id.toOwnedSlice(a),
            .res_is_hetatm = try self.res_is_hetatm.toOwnedSlice(a),
            .res_is_protein = try self.res_is_protein.toOwnedSlice(a),
            .res_n = try self.res_n.toOwnedSlice(a),
            .res_ca = try self.res_ca.toOwnedSlice(a),
            .res_c = try self.res_c.toOwnedSlice(a),
            .res_o = try self.res_o.toOwnedSlice(a),
            .res_cb = try self.res_cb.toOwnedSlice(a),
            .chain_id = try self.chain_id.toOwnedSlice(a),
            .chain_auth_id = try self.chain_auth_id.toOwnedSlice(a),
            .chain_res_start = try self.chain_res_start.toOwnedSlice(a),
            .chain_res_end = try self.chain_res_end.toOwnedSlice(a),
            .chain_is_polymer = try self.chain_is_polymer.toOwnedSlice(a),
            .disulfides = try self.disulfides.toOwnedSlice(a),
        };
    }
};

fn inferElement(atom_name: []const u8) []const u8 {
    if (atom_name.len == 0) return "C";
    if (std.ascii.isDigit(atom_name[0])) {
        if (atom_name.len > 1) return atom_name[1..2];
        return "H";
    }
    return atom_name[0..1];
}

// ============================================================================
// Format-specific parsers feeding Builder
// ============================================================================

fn parsePdb(allocator: Allocator, data: []const u8, opts: ParseOptions) !Structure {
    var b = Builder{ .allocator = allocator };
    defer b.deinit();

    var it = pdb_io.RecordIterator.init(data);
    var first_model: ?i32 = null;

    while (try it.next()) |rec| {
        switch (rec) {
            .ssbond => |ss| {
                const c1_buf = [_]u8{ss.chain1};
                const c2_buf = [_]u8{ss.chain2};
                const s1 = try b.internSafe(&c1_buf);
                const s2 = try b.internSafe(&c2_buf);
                try b.disulfides.append(allocator, .{
                    .chain1 = s1.off,
                    .chain1_len = @intCast(s1.len),
                    .seq1 = ss.seq1,
                    .chain2 = s2.off,
                    .chain2_len = @intCast(s2.len),
                    .seq2 = ss.seq2,
                });
            },
            .atom => |al| {
                if (opts.model_num) |want| {
                    if (al.model_num != want) continue;
                } else if (opts.first_model_only) {
                    if (first_model) |fm| {
                        if (al.model_num != fm) break;
                    } else {
                        first_model = al.model_num;
                    }
                }
                const ch_buf = [_]u8{al.chain_id};
                try b.addAtom(.{
                    .x = al.x,
                    .y = al.y,
                    .z = al.z,
                    .occupancy = @floatCast(al.occupancy),
                    .bfactor = @floatCast(al.temp_factor),
                    .serial = al.serial,
                    .atom_name = al.name,
                    .element = al.element,
                    .comp_id = al.res_name,
                    .chain_id = &ch_buf,
                    .auth_chain_id = &ch_buf,
                    .label_chain_id = &ch_buf,
                    .res_seq = al.res_seq,
                    .label_seq = al.res_seq,
                    .auth_seq = al.res_seq,
                    .ins_code = al.i_code,
                    .alt_loc = al.alt_loc,
                    .is_hetatm = al.is_hetatm,
                }, opts);
            },
            else => {},
        }
    }

    return b.finish();
}

fn parseMmcif(allocator: Allocator, data: []const u8, opts: ParseOptions) !Structure {
    var list = try cif_parser.parseAtomSites(allocator, data, .{
        .include_hetatm = opts.include_hetatm,
        .first_model_only = opts.first_model_only,
        .model_num = opts.model_num,
        .prefer_auth = false, // gives label_* in chain_id/seq_id AND auth_* in auth_chain_id/auth_seq_id
    });
    defer list.deinit();

    var b = Builder{ .allocator = allocator };
    defer b.deinit();

    // Parse disulfide bridges from _struct_conn if present.
    if ((cif_parser.CategoryScanner.open(allocator, data, "struct_conn") catch null)) |sc_val| {
        var sc = sc_val;
        defer sc.deinit();
        const c_type = sc.colIndex("conn_type_id");
        const c_ch1 = if (opts.prefer_auth) sc.colIndex("ptnr1_auth_asym_id") orelse sc.colIndex("ptnr1_label_asym_id") else sc.colIndex("ptnr1_label_asym_id") orelse sc.colIndex("ptnr1_auth_asym_id");
        const c_seq1 = if (opts.prefer_auth) sc.colIndex("ptnr1_auth_seq_id") orelse sc.colIndex("ptnr1_label_seq_id") else sc.colIndex("ptnr1_label_seq_id") orelse sc.colIndex("ptnr1_auth_seq_id");
        const c_ch2 = if (opts.prefer_auth) sc.colIndex("ptnr2_auth_asym_id") orelse sc.colIndex("ptnr2_label_asym_id") else sc.colIndex("ptnr2_label_asym_id") orelse sc.colIndex("ptnr2_auth_asym_id");
        const c_seq2 = if (opts.prefer_auth) sc.colIndex("ptnr2_auth_seq_id") orelse sc.colIndex("ptnr2_label_seq_id") else sc.colIndex("ptnr2_label_seq_id") orelse sc.colIndex("ptnr2_auth_seq_id");
        if (c_type != null and c_ch1 != null and c_seq1 != null and c_ch2 != null and c_seq2 != null) {
            while ((sc.nextRow() catch null)) |row| {
                const ct = row.get(c_type.?) orelse continue;
                if (!std.ascii.eqlIgnoreCase(ct, "disulf")) continue;
                const ch1 = row.get(c_ch1.?) orelse continue;
                const ch2 = row.get(c_ch2.?) orelse continue;
                const seq1_s = row.get(c_seq1.?) orelse continue;
                const seq2_s = row.get(c_seq2.?) orelse continue;
                const seq1 = fast_parse.parseInt(i32, seq1_s) catch continue;
                const seq2 = fast_parse.parseInt(i32, seq2_s) catch continue;
                const s1 = try b.internSafe(ch1);
                const s2 = try b.internSafe(ch2);
                try b.disulfides.append(allocator, .{
                    .chain1 = s1.off,
                    .chain1_len = @intCast(s1.len),
                    .seq1 = seq1,
                    .chain2 = s2.off,
                    .chain2_len = @intCast(s2.len),
                    .seq2 = seq2,
                });
            }
        }
    }

    // Map label_asym_id -> entity_id from _struct_asym if present.
    var asym_to_entity: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer asym_to_entity.deinit(allocator);
    if ((cif_parser.CategoryScanner.open(allocator, data, "struct_asym") catch null)) |sa_val| {
        var sa = sa_val;
        defer sa.deinit();
        const c_id = sa.colIndex("id");
        const c_ent = sa.colIndex("entity_id");
        if (c_id != null and c_ent != null) {
            while ((sa.nextRow() catch null)) |row| {
                const aid = row.get(c_id.?) orelse continue;
                const eid = row.get(c_ent.?) orelse continue;
                try asym_to_entity.put(allocator, aid, eid);
            }
        }
    }

    for (list.atoms) |at| {
        const alt_byte: u8 = if (at.alt_id != '.' and at.alt_id != '?') at.alt_id else 0;
        const ins_byte: u8 = if (at.ins_code != '.' and at.ins_code != '?') at.ins_code else 0;
        const auth_ch = if (at.auth_chain_id.len > 0) at.auth_chain_id else at.chain_id;
        const label_ch = if (at.chain_id.len > 0) at.chain_id else auth_ch;
        const chain_id = if (opts.prefer_auth) auth_ch else label_ch;
        const ent_id = asym_to_entity.get(label_ch) orelse "";
        const label_seq: i32 = if (!at.is_hetatm and at.seq_id != 0) at.seq_id else Structure.null_seq_id;
        const auth_seq: i32 = at.auth_seq_id;
        const seq_id: i32 = if (opts.prefer_auth) (if (auth_seq != 0) auth_seq else at.seq_id) else at.seq_id;
        try b.addAtom(.{
            .x = at.x,
            .y = at.y,
            .z = at.z,
            .occupancy = @floatCast(at.occupancy),
            .bfactor = @floatCast(at.b_factor),
            .serial = at.id,
            .atom_name = at.atom_name,
            .element = at.type_symbol,
            .comp_id = at.comp_id,
            .chain_id = chain_id,
            .auth_chain_id = auth_ch,
            .label_chain_id = label_ch,
            .entity_id = ent_id,
            .res_seq = seq_id,
            .label_seq = label_seq,
            .auth_seq = auth_seq,
            .ins_code = ins_byte,
            .alt_loc = alt_byte,
            .is_hetatm = at.is_hetatm,
        }, opts);
    }

    return b.finish();
}

fn bcifStr(col: ?bcif_io.Column, row: usize) []const u8 {
    const c = col orelse return "";
    if (row >= c.values.len) return "";
    const v = c.values[row];
    return if (v.kind == .present) v.text else "";
}

fn bcifF64(col: ?bcif_io.Column, row: usize, default_val: f64) f64 {
    const s = bcifStr(col, row);
    if (s.len == 0) return default_val;
    return fast_parse.parseFloatEsd(s) catch default_val;
}

fn bcifI32Opt(col: ?bcif_io.Column, row: usize) ?i32 {
    const s = bcifStr(col, row);
    if (s.len == 0) return null;
    return fast_parse.parseInt(i32, s) catch null;
}

fn bcifI32(col: ?bcif_io.Column, row: usize, default_val: i32) i32 {
    return bcifI32Opt(col, row) orelse default_val;
}

fn parseBcif(allocator: Allocator, data: []const u8, opts: ParseOptions) !Structure {
    var doc = try bcif_io.parse(allocator, data);
    defer doc.deinit();

    var b = Builder{ .allocator = allocator };
    defer b.deinit();

    if (doc.blocks.len == 0) return b.finish();
    const block = doc.blocks[0];
    const cat = block.category("atom_site") orelse return b.finish();

    const c_group = cat.column("group_PDB");
    const c_id = cat.column("id");
    const c_sym = cat.column("type_symbol");
    const c_latom = cat.column("label_atom_id");
    const c_aatom = cat.column("auth_atom_id");
    const c_alt = cat.column("label_alt_id");
    const c_lcomp = cat.column("label_comp_id");
    const c_acomp = cat.column("auth_comp_id");
    const c_lasym = cat.column("label_asym_id");
    const c_aasym = cat.column("auth_asym_id");
    const c_entity = cat.column("label_entity_id");
    const c_lseq = cat.column("label_seq_id");
    const c_aseq = cat.column("auth_seq_id");
    const c_ins = cat.column("pdbx_PDB_ins_code");
    const c_x = cat.column("Cartn_x");
    const c_y = cat.column("Cartn_y");
    const c_z = cat.column("Cartn_z");
    const c_occ = cat.column("occupancy");
    const c_bfac = cat.column("B_iso_or_equiv");
    const c_model = cat.column("pdbx_PDB_model_num");

    var first_model: ?i32 = null;
    for (0..cat.rowCount()) |row| {
        const g = bcifStr(c_group, row);
        const is_het = std.mem.eql(u8, g, "HETATM");
        if (!opts.include_hetatm and is_het) continue;

        const mnum = bcifI32(c_model, row, 1);
        if (opts.model_num) |want| {
            if (mnum != want) continue;
        } else if (opts.first_model_only) {
            if (first_model) |fm| {
                if (mnum != fm) continue;
            } else {
                first_model = mnum;
            }
        }

        const atom_name = if (opts.prefer_auth)
            (if (bcifStr(c_aatom, row).len > 0) bcifStr(c_aatom, row) else bcifStr(c_latom, row))
        else
            (if (bcifStr(c_latom, row).len > 0) bcifStr(c_latom, row) else bcifStr(c_aatom, row));
        const comp_id = if (opts.prefer_auth)
            (if (bcifStr(c_acomp, row).len > 0) bcifStr(c_acomp, row) else bcifStr(c_lcomp, row))
        else
            (if (bcifStr(c_lcomp, row).len > 0) bcifStr(c_lcomp, row) else bcifStr(c_acomp, row));
        const lasym = bcifStr(c_lasym, row);
        const aasym = bcifStr(c_aasym, row);
        const label_chain_id = if (lasym.len > 0) lasym else aasym;
        const auth_chain_id = if (aasym.len > 0) aasym else lasym;
        const chain_id = if (opts.prefer_auth) auth_chain_id else label_chain_id;
        const lseq_opt = bcifI32Opt(c_lseq, row);
        const aseq_opt = bcifI32Opt(c_aseq, row);
        const label_seq: i32 = lseq_opt orelse Structure.null_seq_id;
        const auth_seq: i32 = aseq_opt orelse lseq_opt orelse 0;
        const seq_id: i32 = if (opts.prefer_auth)
            auth_seq
        else
            (lseq_opt orelse aseq_opt orelse 0);
        const alt_s = bcifStr(c_alt, row);
        const ins_s = bcifStr(c_ins, row);
        try b.addAtom(.{
            .x = bcifF64(c_x, row, 0.0),
            .y = bcifF64(c_y, row, 0.0),
            .z = bcifF64(c_z, row, 0.0),
            .occupancy = @floatCast(bcifF64(c_occ, row, 1.0)),
            .bfactor = @floatCast(bcifF64(c_bfac, row, 0.0)),
            .serial = bcifI32(c_id, row, @intCast(row + 1)),
            .atom_name = atom_name,
            .element = bcifStr(c_sym, row),
            .comp_id = comp_id,
            .chain_id = chain_id,
            .auth_chain_id = auth_chain_id,
            .label_chain_id = label_chain_id,
            .entity_id = bcifStr(c_entity, row),
            .res_seq = seq_id,
            .label_seq = label_seq,
            .auth_seq = auth_seq,
            .ins_code = if (ins_s.len > 0 and ins_s[0] != '.' and ins_s[0] != '?') ins_s[0] else 0,
            .alt_loc = if (alt_s.len > 0 and alt_s[0] != '.' and alt_s[0] != '?') alt_s[0] else 0,
            .is_hetatm = is_het,
        }, opts);
    }

    return b.finish();
}

test "parsePdb builds residue-indexed SoA and round-trips to PDB" {
    const pdb =
        \\ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00 90.00           N
        \\ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00 92.00           C
        \\ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00 91.00           C
        \\ATOM      4  O   ALA A   1       1.246   2.390   0.000  1.00 89.00           O
        \\ATOM      5  CB  ALA A   1       1.960  -0.760  -1.220  1.00 88.00           C
        \\ATOM      6  N   GLY A   2       3.320   1.530   0.000  1.00 85.00           N
        \\ATOM      7  CA  GLY A   2       3.960   2.840   0.000  1.00 86.00           C
        \\ATOM      8  C   GLY A   2       5.480   2.740   0.000  1.00 87.00           C
        \\ATOM      9  O   GLY A   2       6.060   1.650   0.000  1.00 84.00           O
        \\HETATM   10  O   HOH A 101      10.000  10.000  10.000  1.00 20.00           O
        \\END
        \\
    ;
    var s = try parseBytes(std.testing.allocator, "test.pdb", pdb, .{});
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 10), s.atomCount());
    try std.testing.expectEqual(@as(usize, 3), s.residueCount());
    try std.testing.expectEqual(@as(usize, 2), s.proteinResidueCount());
    try std.testing.expectEqual(@as(usize, 1), s.chainCount());
    try std.testing.expectEqualStrings("ALA", s.resCompId(0));
    try std.testing.expectEqualStrings("GLY", s.resCompId(1));
    try std.testing.expectApproxEqAbs(@as(f64, 89.0), s.meanBfactor(), 1e-6);

    const out = try s.toPdbBytes(std.testing.allocator);
    defer std.testing.allocator.free(out);
    var s2 = try parseBytes(std.testing.allocator, "rt.pdb", out, .{});
    defer s2.deinit();
    try std.testing.expectEqual(s.atomCount(), s2.atomCount());
    try std.testing.expectEqual(s.residueCount(), s2.residueCount());
}

test "toPdbBytes never emits '+' sign for large serial or res_seq" {
    const pdb =
        \\ATOM   9369  CA  ALA A1514      16.061   3.037  -6.336  1.00 37.28           C
        \\ATOM  12345  CA  GLY A-123       1.000   2.000   3.000  1.00 20.00           C
        \\END
        \\
    ;
    var s = try parseBytes(std.testing.allocator, "big.pdb", pdb, .{});
    defer s.deinit();
    const out = try s.toPdbBytes(std.testing.allocator);
    defer std.testing.allocator.free(out);
    try std.testing.expect(std.mem.indexOfScalar(u8, out, '+') == null);
    var lines = std.mem.splitScalar(u8, out, '\n');
    const l1 = lines.next().?;
    const l2 = lines.next().?;
    try std.testing.expectEqual(@as(usize, 78), l1.len);
    try std.testing.expectEqual(@as(usize, 78), l2.len);
    try std.testing.expect(std.mem.startsWith(u8, l1, "ATOM   9369  CA  ALA A1514   "));
    try std.testing.expect(std.mem.startsWith(u8, l2, "ATOM  12345  CA  GLY A-123   "));
}
