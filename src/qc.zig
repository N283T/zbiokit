//! Flagship single-parse multi-threaded QC Hub (`zbiokit qc`).
//!
//! Parses each structure file ONCE into `Structure`, evaluates DSSP, Ramachandran,
//! cis-peptides, bond/angle z-scores, clashscore, total SASA & interface BSA (`zsasa`),
//! interface H-bonds/salt-bridges, and (with `--ref`) RMSD, TM-score, GDT_TS, lDDT-Cα,
//! and DockQ v2 — emitting JSONL, CSV, or Apache Parquet (via `zbiokit_commons.io.parquet`).

const std = @import("std");
const Allocator = std.mem.Allocator;
const commons = @import("zbiokit_commons");
const structure_mod = @import("structure.zig");
const dssp = @import("dssp.zig");
const geom = @import("geom.zig");
const contact = @import("contact.zig");
const clash = @import("clash.zig");
const rotamer = @import("rotamer.zig");
const interface = @import("interface.zig");
const align_mod = @import("align.zig");

pub const OutputFormat = enum {
    jsonl,
    csv,
    parquet,
};

pub const QcConfig = struct {
    n_threads: usize = 0,
    sasa_points: u32 = 100,
    probe_radius: f64 = 1.4,
    skip_water: bool = true,
    with_h: bool = false,
    ph: ?f32 = null,
    ref_struct: ?*const structure_mod.Structure = null,
};

pub const QcRecord = struct {
    name: []const u8,
    n_chains: i32 = 0,
    n_residues: i32 = 0,
    n_atoms: i32 = 0,
    n_heavy_atoms: i32 = 0,
    mean_bfactor: f64 = 0.0,
    dssp_helix_pct: f64 = 0.0,
    dssp_sheet_pct: f64 = 0.0,
    dssp_coil_pct: f64 = 0.0,
    rama_favored_pct: f64 = 0.0,
    rama_outlier_pct: f64 = 0.0,
    cis_peptides: i32 = 0,
    n_clashes: i32 = 0,
    clashscore: f64 = 0.0,
    worst_clash_overlap: f64 = 0.0,
    rotamer_eval: i32 = 0,
    rotamer_favored_pct: f64 = 0.0,
    rotamer_allowed_pct: f64 = 0.0,
    rotamer_outlier_pct: f64 = 0.0,
    molprobity_score: f64 = 0.0,
    total_sasa: f64 = 0.0,
    interface_bsa: f64 = 0.0,
    interface_hbonds: i32 = 0,
    interface_salt_bridges: i32 = 0,
    // Optional reference-comparison metrics
    ca_rmsd: ?f64 = null,
    tm_score: ?f64 = null,
    gdt_ts: ?f64 = null,
    lddt_ca: ?f64 = null,
    dockq: ?f64 = null,
    ok: bool = true,
    err_msg: ?[]const u8 = null,
};

pub fn evaluateStructure(allocator: Allocator, name: []const u8, s: *const structure_mod.Structure, cfg: QcConfig) !QcRecord {
    var d = try dssp.calculate(allocator, s, .{});
    defer d.deinit();
    var g = try geom.calculate(allocator, s, .{});
    defer g.deinit();

    var rot = try rotamer.evaluateFromGeom(allocator, &g);
    defer rot.deinit();

    var h_struct_opt: ?structure_mod.Structure = null;
    defer if (h_struct_opt) |*hs| hs.deinit();
    if (cfg.with_h) {
        h_struct_opt = try contact.protonateInMemory(allocator, s, cfg.ph, true);
    }

    var cl = if (h_struct_opt) |*hs|
        try clash.evaluate(allocator, hs, .{ .overlap_cutoff = 0.4, .with_h = true, .ph = cfg.ph }, true)
    else
        try clash.compute(allocator, s, .{ .overlap_cutoff = 0.4, .with_h = false });
    defer cl.deinit();
    const iface = try interface.analyzeOptions(allocator, s, cfg.sasa_points, cfg.probe_radius, false, null);
    var ihb_count: usize = iface.interactions.hbonds;
    if (h_struct_opt) |*hs| {
        if (iface.n_chains >= 2) {
            var inter_h = try contact.detectInteractionsWithH(allocator, hs, .inter_chain);
            defer inter_h.deinit();
            ihb_count = inter_h.counts.hbonds;
        }
    }

    const rama_fav = g.summary.ramaFavoredPct();
    const rota_out = rot.summary.outlierPct();
    const mp_score = rotamer.molprobityScore(cl.clashscore, rama_fav, rota_out);

    var rec = QcRecord{
        .name = try allocator.dupe(u8, name),
        .n_chains = @intCast(s.chainCount()),
        .n_residues = @intCast(s.proteinResidueCount()),
        .n_atoms = @intCast(s.atomCount()),
        .n_heavy_atoms = @intCast(s.heavyAtomCount()),
        .mean_bfactor = s.meanBfactor(),
        .dssp_helix_pct = d.stats.helixFraction() * 100.0,
        .dssp_sheet_pct = d.stats.sheetFraction() * 100.0,
        .dssp_coil_pct = d.stats.coilFraction() * 100.0,
        .rama_favored_pct = rama_fav,
        .rama_outlier_pct = g.summary.ramaOutlierPct(),
        .cis_peptides = @intCast(g.summary.n_cis_peptides),
        .n_clashes = @intCast(cl.clashes.len),
        .clashscore = cl.clashscore,
        .worst_clash_overlap = cl.worst_overlap,
        .rotamer_eval = @intCast(rot.summary.n_evaluated),
        .rotamer_favored_pct = rot.summary.favoredPct(),
        .rotamer_allowed_pct = rot.summary.allowedPct(),
        .rotamer_outlier_pct = rota_out,
        .molprobity_score = mp_score,
        .total_sasa = iface.total_sasa,
        .interface_bsa = iface.bsa,
        .interface_hbonds = @intCast(ihb_count),
        .interface_salt_bridges = @intCast(iface.interactions.salt_bridges),
    };

    if (cfg.ref_struct) |ref_s| {
        if (align_mod.compareStructures(allocator, ref_s, s, false)) |aln| {
            rec.ca_rmsd = aln.ca_rmsd;
            rec.tm_score = aln.tm_score;
            rec.gdt_ts = aln.gdt_ts;
            rec.lddt_ca = aln.lddt_ca;
            if (aln.dockq) |dq| rec.dockq = dq.dockq;
        } else |_| {}
    }

    return rec;
}

pub fn freeRecords(allocator: Allocator, records: []QcRecord) void {
    for (records) |r| {
        allocator.free(r.name);
        if (r.err_msg) |m| allocator.free(m);
    }
    allocator.free(records);
}

/// Evaluate a list of structure file paths in parallel using LPT scheduling (`zbiokit_commons.thread`).
pub fn evaluateFiles(
    allocator: Allocator,
    io: std.Io,
    paths: []const []const u8,
    cfg: QcConfig,
) ![]QcRecord {
    const records = try allocator.alloc(QcRecord, paths.len);
    errdefer allocator.free(records);
    for (records, paths) |*r, p| {
        r.* = .{ .name = p, .ok = false };
    }

    // Weight by file size for LPT scheduling so huge complexes start first.
    const weights = try allocator.alloc(u64, paths.len);
    defer allocator.free(weights);
    for (paths, 0..) |p, i| {
        const st = std.Io.Dir.cwd().statFile(io, p, .{}) catch {
            weights[i] = 1;
            continue;
        };
        weights[i] = @intCast(@max(@as(u64, 1), st.size));
    }

    const order = try commons.thread.lptOrder(allocator, weights);
    defer allocator.free(order);

    const n_threads = commons.thread.resolveThreadCount(cfg.n_threads, paths.len, 1);
    const Ctx = struct {
        alloc: Allocator,
        io: std.Io,
        paths: []const []const u8,
        order: []const usize,
        cfg: QcConfig,
        records: []QcRecord,
        next_idx: std.atomic.Value(usize) = std.atomic.Value(usize).init(0),

        fn worker(self: *@This()) void {
            while (true) {
                const pos = self.next_idx.fetchAdd(1, .monotonic);
                if (pos >= self.order.len) break;
                const i = self.order[pos];
                const path = self.paths[i];
                const base = std.fs.path.basename(path);
                var s = structure_mod.parseFile(self.alloc, self.io, path, .{
                    .skip_water = self.cfg.skip_water,
                }) catch |err| {
                    self.records[i] = .{
                        .name = self.alloc.dupe(u8, base) catch base,
                        .ok = false,
                        .err_msg = self.alloc.dupe(u8, @errorName(err)) catch null,
                    };
                    continue;
                };
                defer s.deinit();
                const rec = evaluateStructure(self.alloc, base, &s, self.cfg) catch |err| {
                    self.records[i] = .{
                        .name = self.alloc.dupe(u8, base) catch base,
                        .ok = false,
                        .err_msg = self.alloc.dupe(u8, @errorName(err)) catch null,
                    };
                    continue;
                };
                self.records[i] = rec;
            }
        }
    };

    var ctx = Ctx{
        .alloc = allocator,
        .io = io,
        .paths = paths,
        .order = order,
        .cfg = cfg,
        .records = records,
    };

    if (n_threads <= 1 or paths.len <= 1) {
        ctx.worker();
    } else {
        const threads = try allocator.alloc(std.Thread, n_threads - 1);
        defer allocator.free(threads);
        var spawned: usize = 0;
        for (0..n_threads - 1) |ti| {
            threads[ti] = std.Thread.spawn(.{}, Ctx.worker, .{&ctx}) catch break;
            spawned += 1;
        }
        ctx.worker();
        for (threads[0..spawned]) |t| t.join();
    }

    return records;
}

pub fn writeJsonl(writer: *std.Io.Writer, records: []const QcRecord) !void {
    for (records) |r| {
        try writer.print("{{\"name\":\"{s}\",\"ok\":{s},\"n_chains\":{d},\"n_residues\":{d},\"n_atoms\":{d},\"n_heavy_atoms\":{d},\"mean_bfactor\":{d:.4},\"dssp_helix_pct\":{d:.2},\"dssp_sheet_pct\":{d:.2},\"dssp_coil_pct\":{d:.2},\"rama_favored_pct\":{d:.2},\"rama_outlier_pct\":{d:.2},\"cis_peptides\":{d},\"n_clashes\":{d},\"clashscore\":{d:.2},\"worst_clash_overlap\":{d:.4},\"rotamer_eval\":{d},\"rotamer_favored_pct\":{d:.2},\"rotamer_allowed_pct\":{d:.2},\"rotamer_outlier_pct\":{d:.2},\"molprobity_score\":{d:.4},\"total_sasa\":{d:.2},\"interface_bsa\":{d:.2},\"interface_hbonds\":{d},\"interface_salt_bridges\":{d}", .{
            r.name,
            if (r.ok) "true" else "false",
            r.n_chains,
            r.n_residues,
            r.n_atoms,
            r.n_heavy_atoms,
            r.mean_bfactor,
            r.dssp_helix_pct,
            r.dssp_sheet_pct,
            r.dssp_coil_pct,
            r.rama_favored_pct,
            r.rama_outlier_pct,
            r.cis_peptides,
            r.n_clashes,
            r.clashscore,
            r.worst_clash_overlap,
            r.rotamer_eval,
            r.rotamer_favored_pct,
            r.rotamer_allowed_pct,
            r.rotamer_outlier_pct,
            r.molprobity_score,
            r.total_sasa,
            r.interface_bsa,
            r.interface_hbonds,
            r.interface_salt_bridges,
        });
        if (r.ca_rmsd) |v| try writer.print(",\"ca_rmsd\":{d:.4}", .{v}) else try writer.writeAll(",\"ca_rmsd\":null");
        if (r.tm_score) |v| try writer.print(",\"tm_score\":{d:.5}", .{v}) else try writer.writeAll(",\"tm_score\":null");
        if (r.gdt_ts) |v| try writer.print(",\"gdt_ts\":{d:.5}", .{v}) else try writer.writeAll(",\"gdt_ts\":null");
        if (r.lddt_ca) |v| try writer.print(",\"lddt_ca\":{d:.5}", .{v}) else try writer.writeAll(",\"lddt_ca\":null");
        if (r.dockq) |v| try writer.print(",\"dockq\":{d:.5}", .{v}) else try writer.writeAll(",\"dockq\":null");
        try writer.writeAll("}\n");
    }
}

pub fn writeCsv(writer: *std.Io.Writer, records: []const QcRecord) !void {
    try writer.writeAll("name,ok,n_chains,n_residues,n_atoms,n_heavy_atoms,mean_bfactor,dssp_helix_pct,dssp_sheet_pct,dssp_coil_pct,rama_favored_pct,rama_outlier_pct,cis_peptides,n_clashes,clashscore,worst_clash_overlap,rotamer_eval,rotamer_favored_pct,rotamer_allowed_pct,rotamer_outlier_pct,molprobity_score,total_sasa,interface_bsa,interface_hbonds,interface_salt_bridges,ca_rmsd,tm_score,gdt_ts,lddt_ca,dockq\n");
    for (records) |r| {
        try writer.print("{s},{s},{d},{d},{d},{d},{d:.4},{d:.2},{d:.2},{d:.2},{d:.2},{d:.2},{d},{d},{d:.2},{d:.4},{d},{d:.2},{d:.2},{d:.2},{d:.4},{d:.2},{d:.2},{d},{d},", .{
            r.name,
            if (r.ok) "true" else "false",
            r.n_chains,
            r.n_residues,
            r.n_atoms,
            r.n_heavy_atoms,
            r.mean_bfactor,
            r.dssp_helix_pct,
            r.dssp_sheet_pct,
            r.dssp_coil_pct,
            r.rama_favored_pct,
            r.rama_outlier_pct,
            r.cis_peptides,
            r.n_clashes,
            r.clashscore,
            r.worst_clash_overlap,
            r.rotamer_eval,
            r.rotamer_favored_pct,
            r.rotamer_allowed_pct,
            r.rotamer_outlier_pct,
            r.molprobity_score,
            r.total_sasa,
            r.interface_bsa,
            r.interface_hbonds,
            r.interface_salt_bridges,
        });
        if (r.ca_rmsd) |v| try writer.print("{d:.4},", .{v}) else try writer.writeAll(",");
        if (r.tm_score) |v| try writer.print("{d:.5},", .{v}) else try writer.writeAll(",");
        if (r.gdt_ts) |v| try writer.print("{d:.5},", .{v}) else try writer.writeAll(",");
        if (r.lddt_ca) |v| try writer.print("{d:.5},", .{v}) else try writer.writeAll(",");
        if (r.dockq) |v| try writer.print("{d:.5}\n", .{v}) else try writer.writeAll("\n");
    }
}

pub fn writeParquet(allocator: Allocator, writer: *std.Io.Writer, records: []const QcRecord) !void {
    const n = records.len;
    const names = try allocator.alloc([]const u8, n);
    defer allocator.free(names);
    const oks = try allocator.alloc(bool, n);
    defer allocator.free(oks);
    const n_chains = try allocator.alloc(i32, n);
    defer allocator.free(n_chains);
    const n_residues = try allocator.alloc(i32, n);
    defer allocator.free(n_residues);
    const n_atoms = try allocator.alloc(i32, n);
    defer allocator.free(n_atoms);
    const n_heavy = try allocator.alloc(i32, n);
    defer allocator.free(n_heavy);
    const bfac = try allocator.alloc(f64, n);
    defer allocator.free(bfac);
    const h_pct = try allocator.alloc(f64, n);
    defer allocator.free(h_pct);
    const e_pct = try allocator.alloc(f64, n);
    defer allocator.free(e_pct);
    const c_pct = try allocator.alloc(f64, n);
    defer allocator.free(c_pct);
    const rf_pct = try allocator.alloc(f64, n);
    defer allocator.free(rf_pct);
    const ro_pct = try allocator.alloc(f64, n);
    defer allocator.free(ro_pct);
    const cis = try allocator.alloc(i32, n);
    defer allocator.free(cis);
    const n_clashes = try allocator.alloc(i32, n);
    defer allocator.free(n_clashes);
    const clash_sc = try allocator.alloc(f64, n);
    defer allocator.free(clash_sc);
    const worst_ov = try allocator.alloc(f64, n);
    defer allocator.free(worst_ov);
    const rot_eval = try allocator.alloc(i32, n);
    defer allocator.free(rot_eval);
    const rot_fav = try allocator.alloc(f64, n);
    defer allocator.free(rot_fav);
    const rot_all = try allocator.alloc(f64, n);
    defer allocator.free(rot_all);
    const rot_out = try allocator.alloc(f64, n);
    defer allocator.free(rot_out);
    const mp_sc = try allocator.alloc(f64, n);
    defer allocator.free(mp_sc);
    const sasa = try allocator.alloc(f64, n);
    defer allocator.free(sasa);
    const bsa = try allocator.alloc(f64, n);
    defer allocator.free(bsa);
    const ihb = try allocator.alloc(i32, n);
    defer allocator.free(ihb);
    const isb = try allocator.alloc(i32, n);
    defer allocator.free(isb);
    const rmsd = try allocator.alloc(f64, n);
    defer allocator.free(rmsd);
    const rmsd_v = try allocator.alloc(bool, n);
    defer allocator.free(rmsd_v);
    const tm = try allocator.alloc(f64, n);
    defer allocator.free(tm);
    const tm_v = try allocator.alloc(bool, n);
    defer allocator.free(tm_v);
    const gdt = try allocator.alloc(f64, n);
    defer allocator.free(gdt);
    const gdt_v = try allocator.alloc(bool, n);
    defer allocator.free(gdt_v);
    const lddt = try allocator.alloc(f64, n);
    defer allocator.free(lddt);
    const lddt_v = try allocator.alloc(bool, n);
    defer allocator.free(lddt_v);
    const dq = try allocator.alloc(f64, n);
    defer allocator.free(dq);
    const dq_v = try allocator.alloc(bool, n);
    defer allocator.free(dq_v);

    for (records, 0..) |r, i| {
        names[i] = r.name;
        oks[i] = r.ok;
        n_chains[i] = r.n_chains;
        n_residues[i] = r.n_residues;
        n_atoms[i] = r.n_atoms;
        n_heavy[i] = r.n_heavy_atoms;
        bfac[i] = r.mean_bfactor;
        h_pct[i] = r.dssp_helix_pct;
        e_pct[i] = r.dssp_sheet_pct;
        c_pct[i] = r.dssp_coil_pct;
        rf_pct[i] = r.rama_favored_pct;
        ro_pct[i] = r.rama_outlier_pct;
        cis[i] = r.cis_peptides;
        n_clashes[i] = r.n_clashes;
        clash_sc[i] = r.clashscore;
        worst_ov[i] = r.worst_clash_overlap;
        rot_eval[i] = r.rotamer_eval;
        rot_fav[i] = r.rotamer_favored_pct;
        rot_all[i] = r.rotamer_allowed_pct;
        rot_out[i] = r.rotamer_outlier_pct;
        mp_sc[i] = r.molprobity_score;
        sasa[i] = r.total_sasa;
        bsa[i] = r.interface_bsa;
        ihb[i] = r.interface_hbonds;
        isb[i] = r.interface_salt_bridges;
        rmsd_v[i] = r.ca_rmsd != null;
        rmsd[i] = r.ca_rmsd orelse 0.0;
        tm_v[i] = r.tm_score != null;
        tm[i] = r.tm_score orelse 0.0;
        gdt_v[i] = r.gdt_ts != null;
        gdt[i] = r.gdt_ts orelse 0.0;
        lddt_v[i] = r.lddt_ca != null;
        lddt[i] = r.lddt_ca orelse 0.0;
        dq_v[i] = r.dockq != null;
        dq[i] = r.dockq orelse 0.0;
    }

    const pw = commons.io.parquet.writer;
    const cols = [_]pw.ColumnSpec{
        .{ .name = "name", .values = .{ .string = names } },
        .{ .name = "ok", .values = .{ .boolean = oks } },
        .{ .name = "n_chains", .values = .{ .int32 = n_chains } },
        .{ .name = "n_residues", .values = .{ .int32 = n_residues } },
        .{ .name = "n_atoms", .values = .{ .int32 = n_atoms } },
        .{ .name = "n_heavy_atoms", .values = .{ .int32 = n_heavy } },
        .{ .name = "mean_bfactor", .values = .{ .double = bfac } },
        .{ .name = "dssp_helix_pct", .values = .{ .double = h_pct } },
        .{ .name = "dssp_sheet_pct", .values = .{ .double = e_pct } },
        .{ .name = "dssp_coil_pct", .values = .{ .double = c_pct } },
        .{ .name = "rama_favored_pct", .values = .{ .double = rf_pct } },
        .{ .name = "rama_outlier_pct", .values = .{ .double = ro_pct } },
        .{ .name = "cis_peptides", .values = .{ .int32 = cis } },
        .{ .name = "n_clashes", .values = .{ .int32 = n_clashes } },
        .{ .name = "clashscore", .values = .{ .double = clash_sc } },
        .{ .name = "worst_clash_overlap", .values = .{ .double = worst_ov } },
        .{ .name = "rotamer_eval", .values = .{ .int32 = rot_eval } },
        .{ .name = "rotamer_favored_pct", .values = .{ .double = rot_fav } },
        .{ .name = "rotamer_allowed_pct", .values = .{ .double = rot_all } },
        .{ .name = "rotamer_outlier_pct", .values = .{ .double = rot_out } },
        .{ .name = "molprobity_score", .values = .{ .double = mp_sc } },
        .{ .name = "total_sasa", .values = .{ .double = sasa } },
        .{ .name = "interface_bsa", .values = .{ .double = bsa } },
        .{ .name = "interface_hbonds", .values = .{ .int32 = ihb } },
        .{ .name = "interface_salt_bridges", .values = .{ .int32 = isb } },
        .{ .name = "ca_rmsd", .values = .{ .double = rmsd }, .validity = rmsd_v },
        .{ .name = "tm_score", .values = .{ .double = tm }, .validity = tm_v },
        .{ .name = "gdt_ts", .values = .{ .double = gdt }, .validity = gdt_v },
        .{ .name = "lddt_ca", .values = .{ .double = lddt }, .validity = lddt_v },
        .{ .name = "dockq", .values = .{ .double = dq }, .validity = dq_v },
    };

    try commons.io.parquet.writeTable(allocator, writer, &cols, .{
        .codec = .snappy,
        .created_by = "zbiokit 0.2.0",
    });
}
