//! Zero-copy borrowed `zpocket.StructureView` adapter for `zbiokit.structure.Structure`.
//!
//! Bridges `zbiokit`'s single-parse `Structure` directly into `zpocket` v0.2 without
//! temporary files or double-allocation copies:
//! - Coordinates (`x`, `y`, `z`, already `f64`) and `is_hetatm` are borrowed directly
//!   from `Structure` with ZERO copies whenever heavy atoms form a contiguous prefix
//!   with `ATOM` records preceding `HETATM` records (the standard PDB/mmCIF layout).
//! - String slices (`atom_name`, `comp_id`, `label_asym_id`, `auth_asym_id`) always
//!   borrow directly from `Structure.str_pool` with ZERO string duplication.
//! - A single shared SoA layout backs both `detectionView()` (`[0..det_len]`, `ATOM`
//!   heavy atoms) and `sasaView()` (`[0..sasa_len]`, `ATOM + non-water HETATM` heavy
//!   atoms), preserving BOTH `label_*` and `auth_*` residue identifiers.

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const zpocket = @import("zpocket");
const structure_mod = @import("structure.zig");
const Structure = structure_mod.Structure;

pub const Options = struct {
    /// Pauling electronegativity threshold matching `zpocket.io.loader.LoadOptions`.
    polar_electroneg_threshold: f64 = 2.8,
};

pub const Error = error{
    NoAtomsFound,
} || Allocator.Error;

/// Borrowed/minimal-conversion adapter producing both `detectionView()` and `sasaView()`
/// for `zpocket.detectPockets`. Must not outlive the source `Structure`.
pub const PocketViews = struct {
    allocator: Allocator,
    /// True when `x`, `y`, `z`, and `is_hetatm` point directly into `Structure`
    /// with zero coordinate duplication.
    coords_borrowed: bool,
    det_len: usize,
    sasa_len: usize,

    x: []const f64,
    y: []const f64,
    z: []const f64,
    is_hetatm: []const bool,

    // Per-atom derived / widened views (length = sasa_len).
    // All `[]const u8` entries borrow directly from `Structure.str_pool`.
    vdw_radius: []f64,
    bfactor: []f64,
    element: []u8,
    is_polar: []bool,
    atom_name: [][]const u8,
    comp_id: [][]const u8,
    label_asym_id: [][]const u8,
    label_seq_id: []i32,
    auth_asym_id: [][]const u8,
    auth_seq_id: []i32,
    ins_code: []u8,

    pub fn fromStructure(allocator: Allocator, s: *const Structure, opts: Options) Error!PocketViews {
        const n_total = s.atomCount();
        var det_count: usize = 0;
        var het_count: usize = 0;
        var saw_het = false;
        var saw_skipped = false;
        var can_borrow = true;

        for (0..n_total) |i| {
            const z = keptAtomicNumber(s, i);
            if (z == 0) {
                saw_skipped = true;
                continue;
            }
            if (saw_skipped) can_borrow = false;
            if (s.atom_is_hetatm[i]) {
                saw_het = true;
                het_count += 1;
            } else {
                if (saw_het) can_borrow = false;
                det_count += 1;
            }
        }

        if (det_count == 0) return error.NoAtomsFound;
        const sasa_count = det_count + het_count;

        const vdw = try allocator.alloc(f64, sasa_count);
        errdefer allocator.free(vdw);
        const bf = try allocator.alloc(f64, sasa_count);
        errdefer allocator.free(bf);
        const elem = try allocator.alloc(u8, sasa_count);
        errdefer allocator.free(elem);
        const polar = try allocator.alloc(bool, sasa_count);
        errdefer allocator.free(polar);
        const aname = try allocator.alloc([]const u8, sasa_count);
        errdefer allocator.free(aname);
        const comp = try allocator.alloc([]const u8, sasa_count);
        errdefer allocator.free(comp);
        const lasym = try allocator.alloc([]const u8, sasa_count);
        errdefer allocator.free(lasym);
        const lseq = try allocator.alloc(i32, sasa_count);
        errdefer allocator.free(lseq);
        const aasym = try allocator.alloc([]const u8, sasa_count);
        errdefer allocator.free(aasym);
        const aseq = try allocator.alloc(i32, sasa_count);
        errdefer allocator.free(aseq);
        const ins = try allocator.alloc(u8, sasa_count);
        errdefer allocator.free(ins);

        if (can_borrow) {
            for (0..sasa_count) |i| {
                const z = keptAtomicNumber(s, i);
                fillDerived(s, i, i, z, opts, vdw, bf, elem, polar, aname, comp, lasym, lseq, aasym, aseq, ins);
            }
            return .{
                .allocator = allocator,
                .coords_borrowed = true,
                .det_len = det_count,
                .sasa_len = sasa_count,
                .x = s.x[0..sasa_count],
                .y = s.y[0..sasa_count],
                .z = s.z[0..sasa_count],
                .is_hetatm = s.atom_is_hetatm[0..sasa_count],
                .vdw_radius = vdw,
                .bfactor = bf,
                .element = elem,
                .is_polar = polar,
                .atom_name = aname,
                .comp_id = comp,
                .label_asym_id = lasym,
                .label_seq_id = lseq,
                .auth_asym_id = aasym,
                .auth_seq_id = aseq,
                .ins_code = ins,
            };
        }

        // Compacted path: hydrogens, invalid coordinates, or interleaved ATOM/HETATM records.
        // Still allocates a single shared array (ATOMs in [0..det_count], HETATMs in [det_count..sasa_count])
        // and borrows all strings directly from `Structure.str_pool`.
        const xs = try allocator.alloc(f64, sasa_count);
        errdefer allocator.free(xs);
        const ys = try allocator.alloc(f64, sasa_count);
        errdefer allocator.free(ys);
        const zs = try allocator.alloc(f64, sasa_count);
        errdefer allocator.free(zs);
        const hets = try allocator.alloc(bool, sasa_count);
        errdefer allocator.free(hets);

        var det_i: usize = 0;
        var het_i: usize = det_count;
        for (0..n_total) |i| {
            const z = keptAtomicNumber(s, i);
            if (z == 0) continue;
            const dst: usize = if (s.atom_is_hetatm[i]) blk: {
                const idx = het_i;
                het_i += 1;
                break :blk idx;
            } else blk: {
                const idx = det_i;
                det_i += 1;
                break :blk idx;
            };
            xs[dst] = s.x[i];
            ys[dst] = s.y[i];
            zs[dst] = s.z[i];
            hets[dst] = s.atom_is_hetatm[i];
            fillDerived(s, i, dst, z, opts, vdw, bf, elem, polar, aname, comp, lasym, lseq, aasym, aseq, ins);
        }

        return .{
            .allocator = allocator,
            .coords_borrowed = false,
            .det_len = det_count,
            .sasa_len = sasa_count,
            .x = xs,
            .y = ys,
            .z = zs,
            .is_hetatm = hets,
            .vdw_radius = vdw,
            .bfactor = bf,
            .element = elem,
            .is_polar = polar,
            .atom_name = aname,
            .comp_id = comp,
            .label_asym_id = lasym,
            .label_seq_id = lseq,
            .auth_asym_id = aasym,
            .auth_seq_id = aseq,
            .ins_code = ins,
        };
    }

    pub fn detectionView(self: *const PocketViews) zpocket.StructureView {
        return self.sliceView(self.det_len);
    }

    pub fn sasaView(self: *const PocketViews) zpocket.StructureView {
        return self.sliceView(self.sasa_len);
    }

    fn sliceView(self: *const PocketViews, n: usize) zpocket.StructureView {
        return .{
            .x = self.x[0..n],
            .y = self.y[0..n],
            .z = self.z[0..n],
            .vdw_radius = self.vdw_radius[0..n],
            .bfactor = self.bfactor[0..n],
            .element = self.element[0..n],
            .is_polar = self.is_polar[0..n],
            .is_hetatm = self.is_hetatm[0..n],
            .atom_name = self.atom_name[0..n],
            .comp_id = self.comp_id[0..n],
            .label_asym_id = self.label_asym_id[0..n],
            .label_seq_id = self.label_seq_id[0..n],
            .auth_asym_id = self.auth_asym_id[0..n],
            .auth_seq_id = self.auth_seq_id[0..n],
            .ins_code = self.ins_code[0..n],
        };
    }

    pub fn deinit(self: *PocketViews) void {
        const a = self.allocator;
        if (!self.coords_borrowed) {
            if (self.x.len > 0) a.free(@constCast(self.x));
            if (self.y.len > 0) a.free(@constCast(self.y));
            if (self.z.len > 0) a.free(@constCast(self.z));
            if (self.is_hetatm.len > 0) a.free(@constCast(self.is_hetatm));
        }
        if (self.vdw_radius.len > 0) a.free(self.vdw_radius);
        if (self.bfactor.len > 0) a.free(self.bfactor);
        if (self.element.len > 0) a.free(self.element);
        if (self.is_polar.len > 0) a.free(self.is_polar);
        if (self.atom_name.len > 0) a.free(self.atom_name);
        if (self.comp_id.len > 0) a.free(self.comp_id);
        if (self.label_asym_id.len > 0) a.free(self.label_asym_id);
        if (self.label_seq_id.len > 0) a.free(self.label_seq_id);
        if (self.auth_asym_id.len > 0) a.free(self.auth_asym_id);
        if (self.auth_seq_id.len > 0) a.free(self.auth_seq_id);
        if (self.ins_code.len > 0) a.free(self.ins_code);
        self.* = undefined;
    }
};

inline fn normalizeChainId(raw: []const u8) []const u8 {
    if (raw.len == 1 and (raw[0] == ' ' or raw[0] == 0)) return "";
    return raw;
}

inline fn coordsValid(x: f64, y: f64, z: f64) bool {
    if (!std.math.isFinite(x) or !std.math.isFinite(y) or !std.math.isFinite(z)) return false;
    return @abs(x) < 9990.0 and @abs(y) < 9990.0 and @abs(z) < 9990.0;
}

fn resolveAtomicNumber(elem_raw: []const u8, atom_name_raw: []const u8) u8 {
    const trimmed = std.mem.trim(u8, elem_raw, " ");
    if (trimmed.len > 0) {
        if (std.ascii.eqlIgnoreCase(trimmed, "D")) return 1;
        return zpocket.chem.electroneg.atomicNumberFromSymbol(trimmed);
    }
    const inferred = commons.io.pdb.inferElementFromAtomName(atom_name_raw);
    if (inferred.len == 0) return 0;
    if (std.ascii.eqlIgnoreCase(inferred, "D")) return 1;
    return zpocket.chem.electroneg.atomicNumberFromSymbol(inferred);
}

/// Returns atomic number `Z >= 2` if atom `i` should be retained, or `0` if filtered out.
fn keptAtomicNumber(s: *const Structure, i: usize) u8 {
    const r = s.atom_res[i];
    if (structure_mod.isWater(s.resCompId(r))) return 0;
    if (!coordsValid(s.x[i], s.y[i], s.z[i])) return 0;
    const z = resolveAtomicNumber(s.atomElement(i), s.atomName(i));
    if (z <= 1) return 0;
    return z;
}

fn fillDerived(
    s: *const Structure,
    src_i: usize,
    dst_i: usize,
    z: u8,
    opts: Options,
    vdw: []f64,
    bf: []f64,
    elem: []u8,
    polar: []bool,
    aname: [][]const u8,
    comp: [][]const u8,
    lasym: [][]const u8,
    lseq: []i32,
    aasym: [][]const u8,
    aseq: []i32,
    ins: []u8,
) void {
    const r = s.atom_res[src_i];
    vdw[dst_i] = zpocket.chem.electroneg.vdwRadius(z);
    bf[dst_i] = @floatCast(s.bfactor[src_i]);
    elem[dst_i] = z;
    polar[dst_i] = zpocket.chem.electroneg.electronegativity(z) >= opts.polar_electroneg_threshold;
    aname[dst_i] = s.atomName(src_i);
    comp[dst_i] = s.resCompId(r);
    lasym[dst_i] = normalizeChainId(s.resLabelChainId(r));
    lseq[dst_i] = s.resLabelSeqId(r);
    aasym[dst_i] = normalizeChainId(s.resAuthChainId(r));
    aseq[dst_i] = s.resAuthSeqId(r);
    ins[dst_i] = s.res_ins_code[r];
}

// ============================================================================
// Tests
// ============================================================================

test "PocketViews: zero-copy coordinate borrow & dual label/auth IDs on mmCIF" {
    const alloc = std.testing.allocator;
    const cif_data =
        \\data_DUAL
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\ATOM 1 C CA . ALA A 1 X 101 A 1.0 2.0 3.0 12.5 1
        \\ATOM 2 O O . ALA A 1 X 101 A 2.2 2.0 3.0 15.0 1
        \\ATOM 3 S SG . CYS A 2 X 102 ? 3.5 2.0 3.0 14.0 1
        \\HETATM 4 C C1 . LIG C . X 600 ? 4.0 5.0 6.0 10.0 1
        \\HETATM 5 O O . HOH D . W 900 ? 9.0 9.0 9.0 20.0 1
        \\
    ;
    var s = try structure_mod.parseBytes(alloc, "dual.cif", cif_data, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();

    // Contiguous heavy ATOM prefix followed by non-water HETATM -> zero-copy coords!
    try std.testing.expect(views.coords_borrowed);
    const dv = views.detectionView();
    const sv = views.sasaView();
    dv.validate();
    sv.validate();
    try std.testing.expectEqual(@as(usize, 3), dv.atomCount());
    try std.testing.expectEqual(@as(usize, 4), sv.atomCount());
    try std.testing.expectEqual(s.x.ptr, dv.x.ptr);
    try std.testing.expectEqual(s.y.ptr, dv.y.ptr);
    try std.testing.expectEqual(s.z.ptr, dv.z.ptr);
    try std.testing.expectEqual(s.atom_is_hetatm.ptr, dv.is_hetatm.ptr);

    // Dual label_* and auth_* residue IDs preserved simultaneously!
    try std.testing.expectEqualStrings("A", dv.label_asym_id[0]);
    try std.testing.expectEqual(@as(i32, 1), dv.label_seq_id[0]);
    try std.testing.expectEqualStrings("X", dv.auth_asym_id[0]);
    try std.testing.expectEqual(@as(i32, 101), dv.auth_seq_id[0]);
    try std.testing.expectEqual(@as(u8, 'A'), dv.ins_code[0]);

    // HETATM ligand preserves distinct label_asym_id ("C") even when auth_asym_id ("X") matches protein!
    try std.testing.expectEqualStrings("C", sv.label_asym_id[3]);
    try std.testing.expectEqual(zpocket.model.structure_view.null_seq_id, sv.label_seq_id[3]);
    try std.testing.expectEqualStrings("X", sv.auth_asym_id[3]);
    try std.testing.expectEqual(@as(i32, 600), sv.auth_seq_id[3]);

    // Pauling EN polarity matches zpocket: C=apolar, O=polar, S(2.58 < 2.8)=apolar.
    try std.testing.expect(!dv.is_polar[0]);
    try std.testing.expect(dv.is_polar[1]);
    try std.testing.expect(!dv.is_polar[2]);
}

test "PocketViews: compacted fallback when hydrogens and interleaved HETATMs are present" {
    const alloc = std.testing.allocator;
    const pdb_data =
        \\ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 10.00           C
        \\ATOM      2  HA  ALA A   1       0.500   0.500   0.500  1.00 10.00           H
        \\HETATM    3  ZN  ZN  A 201       4.000   0.000   0.000  1.00 15.00          ZN
        \\ATOM      4  O   ALA A   2       2.000   0.000   0.000  1.00 12.00           O
        \\END
        \\
    ;
    var s = try structure_mod.parseBytes(alloc, "interleaved.pdb", pdb_data, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();

    try std.testing.expect(!views.coords_borrowed);
    const dv = views.detectionView();
    const sv = views.sasaView();
    try std.testing.expectEqual(@as(usize, 2), dv.atomCount());
    try std.testing.expectEqual(@as(usize, 3), sv.atomCount());
    try std.testing.expect(!sv.is_hetatm[0]);
    try std.testing.expect(!sv.is_hetatm[1]);
    try std.testing.expect(sv.is_hetatm[2]);
    try std.testing.expectEqual(@as(u8, 30), sv.element[2]); // Zn
    // String slices still borrow directly from Structure.str_pool.
    const pool_start = @intFromPtr(s.str_pool.ptr);
    const pool_end = pool_start + s.str_pool.len;
    const name_ptr = @intFromPtr(dv.atom_name[0].ptr);
    try std.testing.expect(name_ptr >= pool_start and name_ptr < pool_end);
}

/// Build a deterministic synthetic elongated protein cleft in mmCIF format with
/// distinct `label_*` (`A`, `1..N`) and `auth_*` (`X`, `101..100+N`) residue IDs
/// so all detectors (`alpha_sphere`, `castp`, `topofield`, `consensus`) find >= 1 pocket.
fn buildSyntheticCavityMmcif(allocator: Allocator) ![]u8 {
    var aw: std.Io.Writer.Allocating = .init(allocator);
    errdefer aw.deinit();
    const w = &aw.writer;
    try w.writeAll(
        \\data_SYNTH_CAVITY
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\
    );

    // Dense two-layer ellipsoidal bowl (inner semi-axes 5.0 x 4.5 x 6.6 A, mouth at +z)
    // grouped into 6-atom residues so lining residue counts stay realistic (~15-30 residues).
    const res_names = [_][]const u8{ "LEU", "VAL", "PHE", "ALA", "SER", "ASP", "TRP", "ILE" };
    const elem_syms = [_][]const u8{ "N", "C", "C", "O", "C", "C" };
    const atom_names = [_][]const u8{ "N", "CA", "C", "O", "CB", "CG" };

    var atom_id: u32 = 1;
    var kept_idx: usize = 0;
    const shells = [_]struct { ax: f64, ay: f64, az: f64, n: usize, z_cut: f64 }{
        .{ .ax = 5.0, .ay = 4.5, .az = 6.6, .n = 110, .z_cut = 4.6 },
        .{ .ax = 7.4, .ay = 6.9, .az = 9.0, .n = 160, .z_cut = 6.2 },
    };
    const golden_angle = std.math.pi * (3.0 - @sqrt(5.0));

    for (shells, 0..) |sh, si| {
        for (0..sh.n) |k| {
            const kf: f64 = @floatFromInt(k);
            const nf: f64 = @floatFromInt(sh.n);
            const y_u = 1.0 - (kf + 0.5) * (2.0 / nf);
            const rad_xy = @sqrt(@max(0.0, 1.0 - y_u * y_u));
            const theta = golden_angle * kf;
            const jitter = 1.0 + 0.06 * @sin(kf * 2.3 + @as(f64, @floatFromInt(si)));
            const x = sh.ax * jitter * @cos(theta) * rad_xy;
            const y = sh.ay * jitter * @sin(theta) * rad_xy;
            const z = sh.az * jitter * y_u;
            if (z > sh.z_cut) continue; // pocket mouth opening

            const res_seq: i32 = @intCast(kept_idx / 6 + 1);
            const within = kept_idx % 6;
            const comp = res_names[@intCast(@mod(res_seq - 1, @as(i32, res_names.len)))];
            const el = elem_syms[within];
            const an = atom_names[within];
            try w.print(
                "ATOM {d} {s} {s} . {s} A {d} X {d} ? {d:.3} {d:.3} {d:.3} 18.50 1\n",
                .{ atom_id, el, an, comp, res_seq, res_seq + 100, x, y, z },
            );
            atom_id += 1;
            kept_idx += 1;
        }
    }
    return aw.toOwnedSlice();
}

test "PocketViews: BinaryCIF round-trip preserves dual label/auth IDs" {
    const alloc = std.testing.allocator;
    const cif_data =
        \\data_BCIF_DUAL
        \\loop_
        \\_atom_site.group_PDB
        \\_atom_site.id
        \\_atom_site.type_symbol
        \\_atom_site.label_atom_id
        \\_atom_site.label_alt_id
        \\_atom_site.label_comp_id
        \\_atom_site.label_asym_id
        \\_atom_site.label_seq_id
        \\_atom_site.auth_asym_id
        \\_atom_site.auth_seq_id
        \\_atom_site.pdbx_PDB_ins_code
        \\_atom_site.Cartn_x
        \\_atom_site.Cartn_y
        \\_atom_site.Cartn_z
        \\_atom_site.B_iso_or_equiv
        \\_atom_site.pdbx_PDB_model_num
        \\ATOM 1 C CA . ALA A 7 Z 207 B 1.0 2.0 3.0 15.0 1
        \\HETATM 2 C C1 . LIG L . Z 901 ? 8.0 8.0 8.0 12.0 1
        \\
    ;
    var cif_doc = try commons.io.cif_parser.Document.parse(alloc, cif_data);
    defer cif_doc.deinit();

    var arena = std.heap.ArenaAllocator.init(alloc);
    defer arena.deinit();
    const aa = arena.allocator();
    const b0 = cif_doc.blocks[0];
    const cats = try aa.alloc(commons.io.bcif.Category, b0.categories.len);
    for (b0.categories, 0..) |c, ci| {
        const cols = try aa.alloc(commons.io.bcif.Column, c.items.len);
        for (c.items, 0..) |item_name, col_i| {
            const vals = try aa.alloc(commons.io.bcif.Value, c.row_count);
            for (0..c.row_count) |r| {
                const cell = c.cell(r, col_i);
                if (!cell.quoted and cell.text.len == 1 and cell.text[0] == '?') {
                    vals[r] = .{ .text = "", .kind = .unknown };
                } else if (!cell.quoted and cell.text.len == 1 and cell.text[0] == '.') {
                    vals[r] = .{ .text = "", .kind = .not_applicable };
                } else {
                    vals[r] = .{ .text = cell.text, .kind = .present };
                }
            }
            cols[col_i] = .{ .name = item_name, .values = vals };
        }
        cats[ci] = .{ .name = c.name, .columns = cols };
    }
    const blocks = try aa.alloc(commons.io.bcif.DataBlock, 1);
    blocks[0] = .{ .name = b0.name, .categories = cats };
    const bcif_bytes = try commons.io.bcif.encode(alloc, .{ .arena = arena, .blocks = blocks });
    defer alloc.free(bcif_bytes);

    var s = try structure_mod.parseBytes(alloc, "dual.bcif", bcif_bytes, .{ .skip_water = true });
    defer s.deinit();
    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();

    const dv = views.detectionView();
    const sv = views.sasaView();
    try std.testing.expect(views.coords_borrowed);
    try std.testing.expectEqual(@as(usize, 1), dv.atomCount());
    try std.testing.expectEqual(@as(usize, 2), sv.atomCount());
    try std.testing.expectEqualStrings("A", dv.label_asym_id[0]);
    try std.testing.expectEqual(@as(i32, 7), dv.label_seq_id[0]);
    try std.testing.expectEqualStrings("Z", dv.auth_asym_id[0]);
    try std.testing.expectEqual(@as(i32, 207), dv.auth_seq_id[0]);
    try std.testing.expectEqual(@as(u8, 'B'), dv.ins_code[0]);
    try std.testing.expectEqualStrings("L", sv.label_asym_id[1]);
    try std.testing.expectEqual(zpocket.model.structure_view.null_seq_id, sv.label_seq_id[1]);
    try std.testing.expectEqualStrings("Z", sv.auth_asym_id[1]);
    try std.testing.expectEqual(@as(i32, 901), sv.auth_seq_id[1]);
}

test "PocketViews + zpocket v0.2 multi-algo, calibrated auto scorer, and modern exports" {
    const alloc = std.testing.allocator;
    const cif_bytes = try buildSyntheticCavityMmcif(alloc);
    defer alloc.free(cif_bytes);

    var s = try structure_mod.parseBytes(alloc, "synth_cavity.cif", cif_bytes, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();
    try std.testing.expect(views.coords_borrowed);

    const methods = [_]zpocket.model.DetectorKind{
        .alpha_sphere,
        .castp,
        .topofield,
        .consensus,
    };

    for (methods) |method| {
        const params = zpocket.PipelineParams{
            .detector = method,
            .scorer = zpocket.model.params.defaultScorerForDetector(method),
            .castp = .{ .compute_tunnels = (method == .castp) },
            .n_threads = 1,
        };
        var res = try zpocket.detectPockets(alloc, views.detectionView(), views.sasaView(), params);
        defer res.deinit();

        try std.testing.expectEqual(method, res.detector);
        try std.testing.expectEqual(zpocket.model.ScorerKind.calibrated, res.scorer);
        try std.testing.expect(res.pockets.len >= 1);

        // Verify JSON output parses cleanly.
        var json_aw: std.Io.Writer.Allocating = .init(alloc);
        defer json_aw.deinit();
        try zpocket.io.json.writeDetectionResult(&json_aw.writer, &res);
        var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_aw.written(), .{});
        defer parsed.deinit();
        try std.testing.expectEqualStrings(method.name(), parsed.value.object.get("detector").?.string);
        try std.testing.expectEqualStrings("calibrated", parsed.value.object.get("scorer").?.string);

        // Smoke-test all modern exports on alpha_sphere (verifying Parquet, mmCIF, BCIF, Vina, Boltz, MVSJ).
        if (method == .alpha_sphere) {
            // Parquet
            const rows = try alloc.alloc(zpocket.io.table.PocketRow, res.pockets.len);
            defer alloc.free(rows);
            for (res.pockets, rows) |p, *dst| {
                dst.* = zpocket.io.table.rowFromPocket("SYNTH_CAVITY", 0, p, res.scorer.name());
            }
            var pq_aw: std.Io.Writer.Allocating = .init(alloc);
            defer pq_aw.deinit();
            try zpocket.io.table.writeParquet(alloc, &pq_aw.writer, rows);
            var pf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
            defer pf.deinit();
            try std.testing.expectEqual(res.pockets.len, pf.numRows());

            // mmCIF & BinaryCIF
            var cif_aw: std.Io.Writer.Allocating = .init(alloc);
            defer cif_aw.deinit();
            try zpocket.io.struct_out.writeMmcif(&cif_aw.writer, "SYNTH_CAVITY", &res);
            try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_zpocket_site.id") != null);
            try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_zpocket_residue.label_asym_id") != null);

            const bcif_bytes = try zpocket.io.struct_out.encodeBcif(alloc, "SYNTH_CAVITY", &res);
            defer alloc.free(bcif_bytes);
            try std.testing.expect(commons.io.bcif.looksLike(bcif_bytes));

            // Vina box
            var vina_aw: std.Io.Writer.Allocating = .init(alloc);
            defer vina_aw.deinit();
            try zpocket.io.adapters.writeVinaBox(&vina_aw.writer, res.pockets[0], 4.0);
            try std.testing.expect(std.mem.indexOf(u8, vina_aw.written(), "center_x = ") != null);
            try std.testing.expect(std.mem.indexOf(u8, vina_aw.written(), "size_x = ") != null);

            // Boltz-2 YAML (must emit label_asym_id = A, label_seq_id <= N, NOT auth X/100+!)
            var boltz_aw: std.Io.Writer.Allocating = .init(alloc);
            defer boltz_aw.deinit();
            try zpocket.io.adapters.writeBoltzPocketYaml(&boltz_aw.writer, res.pockets[0], "L");
            try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "binder: L") != null);
            try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "- [A, ") != null);

            // MolViewSpec JSON (.mvsj)
            var mvsj_aw: std.Io.Writer.Allocating = .init(alloc);
            defer mvsj_aw.deinit();
            try zpocket.io.adapters.writeMolViewSpec(&mvsj_aw.writer, "synth_cavity.cif", "mmcif", res.pockets, 5);
            var mvsj_parsed = try std.json.parseFromSlice(std.json.Value, alloc, mvsj_aw.written(), .{});
            defer mvsj_parsed.deinit();
            try std.testing.expect(mvsj_parsed.value.object.get("root") != null);
        }
    }
}

test "PocketViews + zpocket.dyn end-to-end (NMA ensemble, ranking, PRS, and exports)" {
    const alloc = std.testing.allocator;
    const cif_bytes = try buildSyntheticCavityMmcif(alloc);
    defer alloc.free(cif_bytes);

    var s = try structure_mod.parseBytes(alloc, "synth_cavity.cif", cif_bytes, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();
    try std.testing.expect(views.coords_borrowed);

    const dp: zpocket.dyn.DynParams = .{
        .ensemble = .{
            .enm_kind = .auto,
            .rtb_threshold = 600,
            .n_modes = 3,
            .rmsd = 1.5,
            .n_samples = 7,
            .device = .cpu,
        },
        .pipeline = .{
            .detector = .alpha_sphere,
            .scorer = .calibrated,
        },
        .track = .{
            .compute_volume_maps = true,
            .volume_grid_spacing = 1.5,
            .n_threads = 2,
        },
        .score = .{
            .rank_mode = .hybrid,
        },
    };

    var res = try zpocket.dyn.runDyn(alloc, views.detectionView(), dp);
    defer res.deinit();

    // --enm auto resolves to pfanm for N <= 600 residues and preserves exact intra-residue bonds.
    try std.testing.expectEqual(zpocket.dyn.EnmKind.pfanm, res.ensemble.enm_kind);
    try std.testing.expectEqual(@as(usize, 7), res.ensemble.frames.len);
    try std.testing.expect(res.tracks().len >= 1);
    try std.testing.expect(res.residues().len > 0);

    for (res.ensemble.frames) |*fr| {
        const bond_err = zpocket.dyn.ensemble.maxIntraResidueBondError(views.detectionView(), &res.ensemble.res_map, fr);
        try std.testing.expect(bond_err < 1e-12);
    }

    for (res.tracks(), 0..) |t, ti| {
        try std.testing.expect(t.hybrid_score >= @max(0.0, t.score_apo));
        try std.testing.expect(t.cryptic_score >= 0.0);
        try std.testing.expect(t.allosteric_score >= 0.0);
        try std.testing.expect(std.math.isFinite(t.allosteric_effectiveness) and t.allosteric_effectiveness >= 0.0);
        try std.testing.expect(std.math.isFinite(t.allosteric_sensitivity) and t.allosteric_sensitivity >= 0.0);
        if (ti > 0) {
            try std.testing.expect(res.tracks()[ti - 1].hybrid_score >= t.hybrid_score);
        }
    }

    // JSON export
    var json_aw: std.Io.Writer.Allocating = .init(alloc);
    defer json_aw.deinit();
    try zpocket.apps.dyn.writeDynJson(&json_aw.writer, "SYNTH_CAVITY", &res, dp);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("pfanm", parsed.value.object.get("enm").?.string);
    try std.testing.expectEqualStrings("hybrid", parsed.value.object.get("rank_mode").?.string);
    try std.testing.expect(parsed.value.object.get("tracks").?.array.items.len == res.tracks().len);
    try std.testing.expect(parsed.value.object.get("residues").?.array.items.len == res.residues().len);

    // JSONL export
    var jsonl_aw: std.Io.Writer.Allocating = .init(alloc);
    defer jsonl_aw.deinit();
    try zpocket.apps.dyn.writeDynJsonl(&jsonl_aw.writer, "SYNTH_CAVITY", &res);
    try std.testing.expect(jsonl_aw.written().len > 0);

    // Snappy Parquet export
    var pq_aw: std.Io.Writer.Allocating = .init(alloc);
    defer pq_aw.deinit();
    try zpocket.apps.dyn.writeDynParquet(alloc, &pq_aw.writer, "SYNTH_CAVITY", res.tracks());
    var pf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
    defer pf.deinit();
    try std.testing.expectEqual(res.tracks().len, pf.numRows());

    // Volumetric MRC2014 openness & cryptic gain maps
    const vm = res.tracking.volume_maps.?;
    var mrc_aw: std.Io.Writer.Allocating = .init(alloc);
    defer mrc_aw.deinit();
    try zpocket.io.volume_out.writeScalarGridMrc(
        alloc,
        &mrc_aw.writer,
        vm.grid.nx,
        vm.grid.ny,
        vm.grid.nz,
        .{ @floatCast(vm.grid.origin[0]), @floatCast(vm.grid.origin[1]), @floatCast(vm.grid.origin[2]) },
        @floatCast(vm.grid.spacing),
        vm.openness_freq,
    );
    try std.testing.expect(mrc_aw.written().len > 1024);

    // Opened-conformation mmCIF, Vina box, and Boltz-2 YAML (must keep label_asym_id = A!)
    const sel_track = res.tracks()[0];
    const sel_frame = res.bestOpenedFrame(0);
    var sel_pocket = res.bestPocketCandidate(0);
    sel_pocket.id = sel_track.id;

    var cif_aw: std.Io.Writer.Allocating = .init(alloc);
    defer cif_aw.deinit();
    try zpocket.apps.dyn.writeOpenedMmcif(&cif_aw.writer, "SYNTH_CAVITY", views.detectionView(), sel_frame, sel_track);
    try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_zpocket_dyn_meta.track_id") != null);
    try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_atom_site.Cartn_x") != null);

    var vina_aw: std.Io.Writer.Allocating = .init(alloc);
    defer vina_aw.deinit();
    try zpocket.io.adapters.writeVinaBox(&vina_aw.writer, sel_pocket, 4.0);
    try std.testing.expect(std.mem.indexOf(u8, vina_aw.written(), "center_x = ") != null);

    var boltz_aw: std.Io.Writer.Allocating = .init(alloc);
    defer boltz_aw.deinit();
    try zpocket.io.adapters.writeBoltzPocketYaml(&boltz_aw.writer, sel_pocket, "L");
    try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "binder: L") != null);
    try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "- [A, ") != null);
}

test "PocketViews + zpocket.inflate end-to-end (ProbeInflate, ablations, and exports)" {
    const alloc = std.testing.allocator;
    const cif_bytes = try buildSyntheticCavityMmcif(alloc);
    defer alloc.free(cif_bytes);

    var s = try structure_mod.parseBytes(alloc, "synth_cavity.cif", cif_bytes, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();
    try std.testing.expect(views.coords_borrowed);

    const ip: zpocket.inflate.InflateParams = .{
        .enm_kind = .auto,
        .rtb_threshold = 600,
        .n_modes = 8,
        .target_dr = 1.5,
        .ablation = .full,
        .leverage_weight = .thermal,
        .top_inflate_loci = 8,
        .device = .cpu,
        .n_threads = 2,
        .compute_opened_conformation = true,
        .compute_volume_map = true,
        .volume_grid_spacing = 1.5,
    };

    var res = try zpocket.inflate.runInflate(alloc, views.detectionView(), ip);
    defer res.deinit();

    // --enm auto resolves to pfanm for N <= 600 residues and produces ranked inflatable sites.
    try std.testing.expectEqual(zpocket.inflate.EnmKind.pfanm, res.enm_kind);
    try std.testing.expectEqual(zpocket.inflate.AblationMode.full, res.ablation);
    try std.testing.expectEqual(zpocket.inflate.LeverageWeighting.thermal, res.leverage_weight);
    try std.testing.expect(res.sites.len >= 1);
    try std.testing.expect(res.residues.len > 0);

    for (res.sites, 0..) |st, si| {
        try std.testing.expect(std.math.isFinite(st.inflate_score) and st.inflate_score > 0.0 and st.inflate_score < 1.0);
        if (si > 0) {
            try std.testing.expect(res.sites[si - 1].inflate_score >= st.inflate_score);
        }
    }

    // JSON export
    var json_aw: std.Io.Writer.Allocating = .init(alloc);
    defer json_aw.deinit();
    try zpocket.apps.inflate.writeInflateJson(&json_aw.writer, "SYNTH_CAVITY", &res, ip);
    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("pfanm", parsed.value.object.get("enm").?.string);
    try std.testing.expectEqualStrings("full", parsed.value.object.get("ablation").?.string);
    try std.testing.expectEqualStrings("thermal", parsed.value.object.get("leverage_weight").?.string);
    try std.testing.expectEqual(res.sites.len, parsed.value.object.get("sites").?.array.items.len);
    try std.testing.expectEqual(res.residues.len, parsed.value.object.get("residues").?.array.items.len);

    // JSONL export
    var jsonl_aw: std.Io.Writer.Allocating = .init(alloc);
    defer jsonl_aw.deinit();
    try zpocket.apps.inflate.writeInflateJsonl(&jsonl_aw.writer, "SYNTH_CAVITY", &res);
    try std.testing.expect(jsonl_aw.written().len > 0);

    // Snappy Parquet export
    var pq_aw: std.Io.Writer.Allocating = .init(alloc);
    defer pq_aw.deinit();
    try zpocket.apps.inflate.writeInflateParquet(alloc, &pq_aw.writer, "SYNTH_CAVITY", res.sites);
    var pf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
    defer pf.deinit();
    try std.testing.expectEqual(res.sites.len, pf.numRows());

    // Volumetric MRC2014 inflate density map
    const vm = res.volume_map.?;
    var mrc_aw: std.Io.Writer.Allocating = .init(alloc);
    defer mrc_aw.deinit();
    try zpocket.io.volume_out.writeScalarGridMrc(
        alloc,
        &mrc_aw.writer,
        vm.grid.nx,
        vm.grid.ny,
        vm.grid.nz,
        .{ @floatCast(vm.grid.origin[0]), @floatCast(vm.grid.origin[1]), @floatCast(vm.grid.origin[2]) },
        @floatCast(vm.grid.spacing),
        vm.inflate_density,
    );
    try std.testing.expect(mrc_aw.written().len > 1024);

    // Opened-conformation mmCIF, Vina box, and Boltz-2 YAML (must keep label_asym_id = A!)
    const sel_site = &res.sites[0];
    const pk = sel_site.toPocketCandidate();

    var cif_aw: std.Io.Writer.Allocating = .init(alloc);
    defer cif_aw.deinit();
    try zpocket.apps.inflate.writeOpenedInflateMmcif(&cif_aw.writer, "SYNTH_CAVITY", views.detectionView(), &res.top_opened.?, sel_site.*);
    try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_zpocket_inflate_meta.site_id") != null);
    try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_atom_site.Cartn_x") != null);

    var vina_aw: std.Io.Writer.Allocating = .init(alloc);
    defer vina_aw.deinit();
    try zpocket.io.adapters.writeVinaBox(&vina_aw.writer, pk, 4.0);
    try std.testing.expect(std.mem.indexOf(u8, vina_aw.written(), "center_x = ") != null);

    var boltz_aw: std.Io.Writer.Allocating = .init(alloc);
    defer boltz_aw.deinit();
    try zpocket.io.adapters.writeBoltzPocketYaml(&boltz_aw.writer, pk, "L");
    try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "binder: L") != null);
    try std.testing.expect(std.mem.indexOf(u8, boltz_aw.written(), "- [A, ") != null);

    // Ablation + unit leverage weighting smoke check.
    var ip_lrt = ip;
    ip_lrt.ablation = .lrt;
    ip_lrt.leverage_weight = .unit;
    ip_lrt.compute_volume_map = false;
    ip_lrt.compute_opened_conformation = false;
    var res_lrt = try zpocket.inflate.runInflate(alloc, views.detectionView(), ip_lrt);
    defer res_lrt.deinit();
    try std.testing.expectEqual(zpocket.inflate.AblationMode.lrt, res_lrt.ablation);
    try std.testing.expectEqual(zpocket.inflate.LeverageWeighting.unit, res_lrt.leverage_weight);
}

test "PocketViews + zpocket.sasrank end-to-end (ligand, cryptic, pocket --method sasrank, determinism, exports)" {
    const alloc = std.testing.allocator;
    const cif_bytes = try buildSyntheticCavityMmcif(alloc);
    defer alloc.free(cif_bytes);

    var s = try structure_mod.parseBytes(alloc, "synth_cavity.cif", cif_bytes, .{ .skip_water = true });
    defer s.deinit();

    var views = try PocketViews.fromStructure(alloc, &s, .{});
    defer views.deinit();
    try std.testing.expect(views.coords_borrowed);

    // 1. Unified `zbiokit pocket --method sasrank` path via `zpocket.detectPockets`.
    const det_method = zpocket.model.DetectorKind.fromString("sasrank").?;
    try std.testing.expectEqual(zpocket.model.DetectorKind.sasrank, det_method);
    const det_scorer = zpocket.model.params.defaultScorerForDetector(det_method);
    try std.testing.expectEqual(zpocket.model.ScorerKind.sasrank, det_scorer);
    var det_res = try zpocket.detectPockets(alloc, views.detectionView(), views.sasaView(), .{
        .detector = det_method,
        .scorer = det_scorer,
        .n_threads = 1,
    });
    defer det_res.deinit();
    try std.testing.expectEqual(zpocket.model.DetectorKind.sasrank, det_res.detector);
    try std.testing.expectEqual(zpocket.model.ScorerKind.sasrank, det_res.scorer);

    // 2. Direct `zpocket.sasrank.runSasRank` with ligand profile: 1-thread vs 2-thread bit-identical JSON.
    var lig_t1 = try zpocket.sasrank.runSasRank(alloc, views.detectionView(), views.sasaView(), .{
        .profile = .ligand,
        .enable_physics = false,
        .n_threads = 1,
    });
    defer lig_t1.deinit();

    var lig_t2 = try zpocket.sasrank.runSasRank(alloc, views.detectionView(), views.sasaView(), .{
        .profile = .ligand,
        .enable_physics = false,
        .n_threads = 2,
    });
    defer lig_t2.deinit();

    try std.testing.expectEqual(zpocket.sasrank.Profile.ligand, lig_t1.profile);
    try std.testing.expect(!lig_t1.physics_enabled);
    try std.testing.expect(lig_t1.n_sas_points > 0);
    try std.testing.expect(lig_t1.residues.len > 0);

    var json_t1: std.Io.Writer.Allocating = .init(alloc);
    defer json_t1.deinit();
    try zpocket.apps.sasrank.writeSasRankJson(&json_t1.writer, "SYNTH_CAVITY", &lig_t1);

    var json_t2: std.Io.Writer.Allocating = .init(alloc);
    defer json_t2.deinit();
    try zpocket.apps.sasrank.writeSasRankJson(&json_t2.writer, "SYNTH_CAVITY", &lig_t2);

    try std.testing.expectEqualStrings(json_t1.written(), json_t2.written());

    var parsed = try std.json.parseFromSlice(std.json.Value, alloc, json_t1.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("sasrank", parsed.value.object.get("detector").?.string);
    try std.testing.expectEqualStrings("ligand", parsed.value.object.get("profile").?.string);
    try std.testing.expectEqual(lig_t1.pockets.len, parsed.value.object.get("pockets").?.array.items.len);
    try std.testing.expectEqual(lig_t1.residues.len, parsed.value.object.get("residues").?.array.items.len);

    // JSONL, Parquet, mmCIF & BinaryCIF exports round-trip cleanly.
    var jsonl_aw: std.Io.Writer.Allocating = .init(alloc);
    defer jsonl_aw.deinit();
    try zpocket.apps.sasrank.writeSasRankJsonl(&jsonl_aw.writer, "SYNTH_CAVITY", &lig_t1);

    var pq_aw: std.Io.Writer.Allocating = .init(alloc);
    defer pq_aw.deinit();
    try zpocket.apps.sasrank.writeSasRankParquet(alloc, &pq_aw.writer, "SYNTH_CAVITY", &lig_t1);
    var pf = try commons.io.parquet.ParquetFile.openSlice(alloc, pq_aw.written());
    defer pf.deinit();
    try std.testing.expectEqual(lig_t1.pockets.len, pf.numRows());

    const det_view = lig_t1.asDetectionResult();
    var cif_aw: std.Io.Writer.Allocating = .init(alloc);
    defer cif_aw.deinit();
    try zpocket.io.struct_out.writeMmcif(&cif_aw.writer, "SYNTH_CAVITY", &det_view);
    try std.testing.expect(std.mem.indexOf(u8, cif_aw.written(), "_zpocket_meta.detector") != null);

    const bcif_bytes = try zpocket.io.struct_out.encodeBcif(alloc, "SYNTH_CAVITY", &det_view);
    defer alloc.free(bcif_bytes);
    try std.testing.expect(commons.io.bcif.looksLike(bcif_bytes));

    // 3. Cryptic-static profile end-to-end + determinism check.
    var cryp_s1 = try zpocket.sasrank.runSasRank(alloc, views.detectionView(), views.sasaView(), .{
        .profile = .cryptic,
        .enable_physics = false,
        .n_threads = 1,
    });
    defer cryp_s1.deinit();

    var cryp_s2 = try zpocket.sasrank.runSasRank(alloc, views.detectionView(), views.sasaView(), .{
        .profile = .cryptic,
        .enable_physics = false,
        .n_threads = 2,
    });
    defer cryp_s2.deinit();

    try std.testing.expectEqual(zpocket.sasrank.Profile.cryptic, cryp_s1.profile);
    try std.testing.expect(!cryp_s1.physics_enabled);
    try std.testing.expectEqual(cryp_s1.n_sas_points, cryp_s2.n_sas_points);
    try std.testing.expectEqual(cryp_s1.pockets.len, cryp_s2.pockets.len);
    for (cryp_s1.point_probs, cryp_s2.point_probs) |p1, p2| {
        try std.testing.expect(std.math.isFinite(p1) and p1 > 0.0 and p1 < 1.0);
        try std.testing.expectEqual(p1, p2);
    }

    // 4. Cryptic-physics profile end-to-end check (CPU ENM + Top8000 rotamer channels).
    var cryp_p = try zpocket.sasrank.runSasRank(alloc, views.detectionView(), views.sasaView(), .{
        .profile = .cryptic,
        .enable_physics = true,
        .device = .cpu,
        .n_threads = 2,
    });
    defer cryp_p.deinit();

    try std.testing.expectEqual(zpocket.sasrank.Profile.cryptic, cryp_p.profile);
    try std.testing.expect(cryp_p.physics_enabled);
    try std.testing.expectEqual(cryp_s1.n_sas_points, cryp_p.n_sas_points);
    for (cryp_p.point_probs) |p| {
        try std.testing.expect(std.math.isFinite(p) and p > 0.0 and p < 1.0);
    }
}
