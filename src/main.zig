//! Unified `zbiokit` CLI — single-parse structural analysis, QC, and preparation suite.

const std = @import("std");
const Allocator = std.mem.Allocator;
const zbiokit = @import("zbiokit");
const commons = @import("zbiokit_commons");
const zsasa = @import("zsasa");
const zsurf = @import("zsurf");
const zhyd = @import("zhyd");
const zpocket = @import("zpocket");
const zfixer = @import("zfixer");
const z3di = zbiokit.fold3di;
const zgbsa = zbiokit.gbsa;
const build_options = @import("zbiokit_options");

const usage =
    \\zbiokit {s} — Unified downstream structural biology CLI
    \\
    \\Usage:
    \\  zbiokit <subcommand> [options]
    \\
    \\Core Single-Parse Subcommands:
    \\  dssp       --input <file|dir> [--batch] [--json]
    \\  align      --ref <file> --model <file> [--method kabsch|via|lol] [--multichain|--rna|--dna] [--superpose <out>] [--plddt-mask auto|on|off] [--all-atom] [--json]
    \\  ipsae      <structure> <pae.json|.npz> [--plddt <file.npz>] [--pae-cutoff 10.0] [--dist-cutoff 15.0] [--contact-cutoff 5.0] [--contacts-only] [--json]
    \\  geom       --input <file|dir> [--chain C] [--res-start N] [--res-end M] [--batch] [--summary] [--json]
    \\  contact    --input <file> [--mode atom|residue|interactions|clash] [--cutoff 4.5] [--scope inter_residue|inter_chain|all] [--with-h|--protonate] [--ph P] [--json]
    \\  clash      --input <file> [--cutoff 0.4] [--top 20] [--with-h|--protonate] [--ph P] [--json]
    \\  rotamer    --input <file> [--chain C] [--outliers-only] [--json]
    \\  interface  --input <file> [--points 100] [--probe 1.4] [--with-h|--protonate] [--ph P] [--json]
    \\  qc         --input <file|dir> [--ref <file>] [--out <file>] [--format jsonl|csv|parquet] [--threads N] [--points 100] [--with-h|--protonate] [--ph P]
    \\  catalog    <file.bcif[.gz]> | --batch <dir> | --manifest <file> [--out <events.jsonl>] [--diffs-out <diffs.jsonl>] [--errors-out <errors.jsonl>] [--threads N] [--cutoff 4.5] [--outer-cutoff 6.0] [--peptide-max-res 25] [--fail-fast]
    \\
    \\Delegated Commons Subcommands:
    \\  prep       --input <in.cif[.gz]> --out <out.cif[.gz]> [--assembly first|canonical|asym|<id>]
    \\  bcif       encode --input <in.cif> --out <out.bcif> | decode --input <in.bcif> --out <out.cif>
    \\
    \\Library-Linked Single-Source-of-Truth Subcommands:
    \\  sasa       --input <file> [--points 100] [--probe 1.4] [--json]
    \\  surf       --input <file> [--probe 1.4] [--cell 0.2] [--threads N] [--mesh <out.ply|.obj|.glb>] [--mesh-step 0.3] [--hydrogens] [--water] [--json]
    \\  hyd        --input <file> --out <file> [--ph 7.0] [--no-opt]
    \\  pocket     --input <file> [--dynamic|--inflate] [--method alpha_sphere|castp|ligsite|pocketpicker|ghecom|kvfinder|autosite|sitemap|qsitefinder|topofield|sasrank|consensus]
    \\             [--scorer auto|calibrated|fpocket|sitemap|autosite|geometric|druggability|energy|topofield|sasrank] [--tunnels] [--top N] [--threads N]
    \\             [--json|--jsonl] [--csv <path>] [--parquet <path>] [--cif <path>] [--bcif <path>]
    \\             [--export-vina <path>] [--export-boltz <path>] [--export-mvsj <path>]
    \\  dynpocket  --input <file> [--enm auto|pfanm|anm|rtb] [--modes K] [--rmsd A] [--samples N]
    \\             [--rank hybrid|max|cryptic|allosteric] [--method <name>] [--scorer <name>]
    \\             [--device auto|metal|cuda|cpu] [--threads N] [--json|--jsonl] [--parquet <path>]
    \\             [--mrc-freq <path>] [--mrc-cryptic <path>] [--export-opened-cif <path>]
    \\             [--export-vina <path>] [--export-boltz <path>]
    \\  inflate    --input <file> [--enm auto|pfanm|anm|rtb] [--modes K] [--target-dr A]
    \\             [--ablation full|seeds|lrt|mechanics|rotamer] [--leverage-weight thermal|unit]
    \\             [--max-inflate-loci N] [--device auto|metal|cuda|cpu] [--threads N]
    \\             [--json|--jsonl] [--parquet <path>] [--mrc-inflate <path>]
    \\             [--export-opened-cif <path>] [--export-vina <path>] [--export-boltz <path>]
    \\  sasrank    <structure> [--profile ligand|cryptic|cryptic-static|cryptic-physics] [--physics]
    \\             [--model <path.json>] [--point-threshold <f64>] [--top N] [--threads N]
    \\             [--format table|json|jsonl|csv] [--json|--jsonl] [--csv <path>] [--parquet <path>]
    \\             [--out-cif <path>] [--bcif <path>] [--export-vina <path>] [--export-boltz <path>] [--export-mvsj <path>]
    \\  pocket-profile <structure> [--mode denovo|ligand|residues|both] [--cutoff 4.5] [--cutoff2 6.0] [--local-shell <A>]
    \\             [--method alpha_sphere|topofield|sasrank|castp|consensus] [--top N]
    \\             [--ligand-file <cif|pdb|sdf>] [--ligand-chain <C> --ligand-resseq <N>] [--ligand-asym <ID> [--ligand-comp <C>]] [--model <N>]
    \\             [--residues <A:42,A:45,...>] [--batch <manifest.jsonl>]
    \\             [--with-nma] [--with-gbsa] [--with-pka] [--with-surf] [--with-3di] [--3di-weights <dir>]
    \\             [--with-sasrank|--no-sasrank] [--with-inflate] [--with-interaction] [--with-ligand] [--all-axes] [--threads N]
    \\             [--format json|jsonl|csv|parquet] [--json|--jsonl] [--out <path>] [--csv <path>] [--parquet <path>]
    \\             [--export-fgw-cloud <path.csv|.jsonl>] [--export-fgw-dir <dir>]
    \\  fixer      --input <file> --out <file> [--ph 7.0] [--no-hydrogens]
    \\  pka        --input <file> [--json]   (requires -Dpropka=true)
    \\
;

fn printUsage(w: *std.Io.Writer) !void {
    try w.print(usage, .{build_options.version});
    try w.flush();
}

fn isStructureFile(name: []const u8) bool {
    const base = commons.io.compress.stripExtension(name);
    return std.ascii.endsWithIgnoreCase(base, ".pdb") or
        std.ascii.endsWithIgnoreCase(base, ".ent") or
        std.ascii.endsWithIgnoreCase(base, ".cif") or
        std.ascii.endsWithIgnoreCase(base, ".mmcif") or
        std.ascii.endsWithIgnoreCase(base, ".bcif");
}

fn collectInputs(allocator: Allocator, io: std.Io, input: []const u8) ![][]const u8 {
    const st = std.Io.Dir.cwd().statFile(io, input, .{}) catch {
        var one = try allocator.alloc([]const u8, 1);
        one[0] = try allocator.dupe(u8, input);
        return one;
    };
    if (st.kind != .directory) {
        var one = try allocator.alloc([]const u8, 1);
        one[0] = try allocator.dupe(u8, input);
        return one;
    }

    var dir = try std.Io.Dir.cwd().openDir(io, input, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var list: std.ArrayList([]const u8) = .empty;
    errdefer {
        for (list.items) |p| allocator.free(p);
        list.deinit(allocator);
    }
    while (try it.next(io)) |entry| {
        if (entry.kind != .file and entry.kind != .sym_link) continue;
        if (!isStructureFile(entry.name)) continue;
        const full = try std.fs.path.join(allocator, &.{ input, entry.name });
        if (entry.kind == .sym_link) {
            const est = std.Io.Dir.cwd().statFile(io, full, .{}) catch {
                allocator.free(full);
                continue;
            };
            if (est.kind != .file) {
                allocator.free(full);
                continue;
            }
        }
        try list.append(allocator, full);
    }
    std.mem.sort([]const u8, list.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.lessThan(u8, a, b);
        }
    }.lt);
    return list.toOwnedSlice(allocator);
}

fn freeInputs(allocator: Allocator, paths: [][]const u8) void {
    for (paths) |p| allocator.free(p);
    allocator.free(paths);
}

fn argVal(args: []const []const u8, i: *usize) ![]const u8 {
    if (i.* + 1 >= args.len) return error.MissingArgValue;
    i.* += 1;
    return args[i.*];
}

pub fn main(init: std.process.Init) !void {
    const allocator = init.gpa;
    const io = init.io;

    const args = try init.minimal.args.toSlice(init.arena.allocator());
    var stdout_buf: [64 * 1024]u8 = undefined;
    var stdout_fw = std.Io.File.stdout().writerStreaming(io, &stdout_buf);
    const out = &stdout_fw.interface;
    defer out.flush() catch {};

    var stderr_buf: [8 * 1024]u8 = undefined;
    var stderr_fw = std.Io.File.stderr().writerStreaming(io, &stderr_buf);
    const errw = &stderr_fw.interface;
    defer errw.flush() catch {};

    if (args.len < 2 or std.mem.eql(u8, args[1], "-h") or std.mem.eql(u8, args[1], "--help")) {
        try printUsage(out);
        return;
    }
    if (std.mem.eql(u8, args[1], "--version") or std.mem.eql(u8, args[1], "-V")) {
        try out.print("zbiokit {s} (propka={s})\n", .{ build_options.version, if (build_options.propka) "on" else "off" });
        return;
    }

    const cmd = args[1];
    const sub = args[2..];

    if (std.mem.eql(u8, cmd, "dssp")) {
        try cmdDssp(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "align")) {
        try cmdAlign(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "ipsae")) {
        try cmdIpsae(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "geom")) {
        try cmdGeom(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "contact")) {
        try cmdContact(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "clash")) {
        try cmdClash(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "rotamer")) {
        try cmdRotamer(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "interface")) {
        try cmdInterface(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "qc")) {
        try cmdQc(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "catalog")) {
        try cmdCatalog(allocator, io, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "prep")) {
        try cmdPrep(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "bcif")) {
        try cmdBcif(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "sasa")) {
        try cmdSasa(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "surf")) {
        try cmdSurf(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "hyd")) {
        try cmdHyd(allocator, sub, out);
    } else if (std.mem.eql(u8, cmd, "pocket")) {
        try cmdPocket(allocator, io, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "dynpocket")) {
        try cmdDynPocket(allocator, io, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "inflate")) {
        try cmdInflate(allocator, io, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "sasrank")) {
        try cmdSasRank(allocator, io, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "pocket-profile")) {
        try cmdPocketProfile(allocator, io, init.environ_map, sub, out, errw);
    } else if (std.mem.eql(u8, cmd, "fixer")) {
        try cmdFixer(allocator, io, sub, out);
    } else if (std.mem.eql(u8, cmd, "pka")) {
        try cmdPka(allocator, io, sub, out, errw);
    } else {
        try errw.print("Unknown subcommand: {s}\n", .{cmd});
        try printUsage(errw);
        return error.UnknownSubcommand;
    }
}

fn cmdDssp(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var json = false;
    var batch = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (std.mem.eql(u8, args[i], "--batch")) {
            batch = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    const paths = try collectInputs(allocator, io, in_path);
    defer freeInputs(allocator, paths);

    for (paths) |p| {
        var s = try zbiokit.structure.parseFile(allocator, io, p, .{});
        defer s.deinit();
        var d = try zbiokit.dssp.calculate(allocator, &s, .{});
        defer d.deinit();
        const ss_str = try d.stateStringC(allocator);
        defer allocator.free(ss_str);

        if (json) {
            try out.print("{{\"file\":\"{s}\",\"residues\":{d},\"hbonds\":{d},\"chain_breaks\":{d},\"helix_pct\":{d:.2},\"sheet_pct\":{d:.2},\"coil_pct\":{d:.2},\"dssp\":\"{s}\"}}\n", .{
                std.fs.path.basename(p),
                d.stats.total_residues,
                d.stats.hbond_count,
                d.stats.chain_breaks,
                d.stats.helixFraction() * 100.0,
                d.stats.sheetFraction() * 100.0,
                d.stats.coilFraction() * 100.0,
                ss_str,
            });
        } else if (batch or paths.len > 1) {
            try out.print("{s}\tres={d}\tH={d:.1}%\tE={d:.1}%\tC={d:.1}%\thbonds={d}\n", .{
                std.fs.path.basename(p),
                d.stats.total_residues,
                d.stats.helixFraction() * 100.0,
                d.stats.sheetFraction() * 100.0,
                d.stats.coilFraction() * 100.0,
                d.stats.hbond_count,
            });
        } else {
            try out.print("file: {s}\nresidues: {d} (chain_breaks={d}, hbonds={d})\n", .{
                std.fs.path.basename(p),
                d.stats.total_residues,
                d.stats.chain_breaks,
                d.stats.hbond_count,
            });
            try out.print("H={d} G={d} I={d} E={d} B={d} T={d} S={d} P={d} C={d}\n", .{
                d.stats.getCount(.alpha_helix),
                d.stats.getCount(.helix_3),
                d.stats.getCount(.helix_5),
                d.stats.getCount(.strand),
                d.stats.getCount(.beta_bridge),
                d.stats.getCount(.turn),
                d.stats.getCount(.bend),
                d.stats.getCount(.helix_pp2),
                d.stats.getCount(.loop),
            });
            try out.print("{s}\n", .{ss_str});
        }
    }
}

fn cmdAlign(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var ref_path: ?[]const u8 = null;
    var mod_path: ?[]const u8 = null;
    var method: []const u8 = "kabsch";
    var superpose_out: ?[]const u8 = null;
    var q_chain: ?[]const u8 = null;
    var t_chain: ?[]const u8 = null;
    var force_mask: ?bool = null;
    var auto_mask: bool = true;
    var all_atom = false;
    var json = false;
    var us_multichain = false;
    var us_rna = false;
    var us_dna = false;
    var force_greedy = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--ref") or std.mem.eql(u8, args[i], "-r")) {
            ref_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--model") or std.mem.eql(u8, args[i], "-m")) {
            mod_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--method")) {
            method = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--superpose")) {
            superpose_out = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--query-chain")) {
            q_chain = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--target-chain")) {
            t_chain = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--multichain")) {
            us_multichain = true;
        } else if (std.mem.eql(u8, args[i], "--rna")) {
            us_rna = true;
        } else if (std.mem.eql(u8, args[i], "--dna")) {
            us_dna = true;
        } else if (std.mem.eql(u8, args[i], "--greedy")) {
            force_greedy = true;
        } else if (std.mem.eql(u8, args[i], "--plddt-mask")) {
            const mv = try argVal(args, &i);
            if (std.mem.eql(u8, mv, "on") or std.mem.eql(u8, mv, "true")) {
                force_mask = true;
            } else if (std.mem.eql(u8, mv, "off") or std.mem.eql(u8, mv, "false")) {
                force_mask = false;
                auto_mask = false;
            } else {
                force_mask = null;
                auto_mask = true;
            }
        } else if (std.mem.eql(u8, args[i], "--all-atom")) {
            all_atom = true;
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (ref_path == null) {
            ref_path = args[i];
        } else if (mod_path == null) {
            mod_path = args[i];
        }
    }
    const rp = ref_path orelse return error.MissingRef;
    const mp = mod_path orelse return error.MissingModel;

    var ref_s = try zbiokit.structure.parseFile(allocator, io, rp, .{ .skip_water = true });
    defer ref_s.deinit();
    var mod_s = try zbiokit.structure.parseFile(allocator, io, mp, .{ .skip_water = true });
    defer mod_s.deinit();

    if (us_multichain or us_rna or us_dna) {
        const mode: zbiokit.usalign.Mode = if (us_rna) .rna else if (us_dna) .dna else .multichain;
        var ur = try zbiokit.usalign.alignMultichain(allocator, &ref_s, &mod_s, .{
            .mode = mode,
            .force_greedy = force_greedy,
            .ref_chain = q_chain,
            .model_chain = t_chain,
        });
        defer ur.deinit();

        if (superpose_out) |sop| {
            const f = try std.Io.Dir.cwd().createFile(io, sop, .{});
            defer f.close(io);
            var fbuf: [64 * 1024]u8 = undefined;
            var fw = f.writerStreaming(io, &fbuf);
            const as_cif = std.ascii.endsWithIgnoreCase(sop, ".cif") or std.ascii.endsWithIgnoreCase(sop, ".mmcif");
            try zbiokit.via_align.writeSuperposed(&fw.interface, &ref_s, &mod_s, ur.transform, as_cif);
            try fw.interface.flush();
        }

        if (json) {
            try out.print("{{\"method\":\"usalign\",\"mode\":\"{s}\",\"is_nucleic\":{s},\"assignment\":\"{s}\",\"tm_score\":{d:.8},\"tm_score_model\":{d:.8},\"d0\":{d:.8},\"d0_model\":{d:.8},\"rmsd\":{d:.8},\"n_aligned\":{d},\"n_ref_res\":{d},\"n_model_res\":{d},\"n_ref_chains\":{d},\"n_model_chains\":{d},\"rotation\":[[{d:.8},{d:.8},{d:.8}],[{d:.8},{d:.8},{d:.8}],[{d:.8},{d:.8},{d:.8}]],\"translation\":[{d:.8},{d:.8},{d:.8}],\"chain_pairs\":[", .{
                @tagName(mode),
                if (ur.is_nucleic) "true" else "false",
                ur.assignment_method.label(),
                ur.tm_score,
                ur.tm_score_model,
                ur.d0,
                ur.d0_model,
                ur.rmsd,
                ur.n_aligned,
                ur.n_ref_res,
                ur.n_model_res,
                ur.n_ref_chains,
                ur.n_model_chains,
                ur.transform.rotation[0][0],
                ur.transform.rotation[0][1],
                ur.transform.rotation[0][2],
                ur.transform.rotation[1][0],
                ur.transform.rotation[1][1],
                ur.transform.rotation[1][2],
                ur.transform.rotation[2][0],
                ur.transform.rotation[2][1],
                ur.transform.rotation[2][2],
                ur.transform.translation[0],
                ur.transform.translation[1],
                ur.transform.translation[2],
            });
            for (ur.chain_pairs, 0..) |cp, idx| {
                if (idx > 0) try out.writeByte(',');
                try out.print("{{\"ref_chain\":\"{s}\",\"model_chain\":\"{s}\",\"kind\":\"{s}\",\"ref_len\":{d},\"model_len\":{d},\"n_aligned\":{d},\"pair_tm_score\":{d:.8},\"pair_rmsd\":{d:.8}}}", .{
                    cp.ref_chain_id,
                    cp.model_chain_id,
                    cp.kind.label(),
                    cp.ref_len,
                    cp.model_len,
                    cp.n_aligned,
                    cp.pair_tm_score,
                    cp.pair_rmsd,
                });
            }
            try out.writeAll("]}\n");
        } else {
            try out.print("method=usalign mode={s} nucleic={s} assign={s} tm_ref={d:.5} (d0={d:.4}) tm_model={d:.5} rmsd={d:.4} A aligned={d}/{d} chains={d}->{d}\n", .{
                @tagName(mode),
                if (ur.is_nucleic) "true" else "false",
                ur.assignment_method.label(),
                ur.tm_score,
                ur.d0,
                ur.tm_score_model,
                ur.rmsd,
                ur.n_aligned,
                ur.n_ref_res,
                ur.n_ref_chains,
                ur.n_model_chains,
            });
            for (ur.chain_pairs) |cp| {
                try out.print("  chain {s} <-> {s} ({s}) aligned={d} pair_tm={d:.5} pair_rmsd={d:.4} A\n", .{
                    cp.ref_chain_id, cp.model_chain_id, cp.kind.label(), cp.n_aligned, cp.pair_tm_score, cp.pair_rmsd,
                });
            }
        }
        return;
    }

    if (std.mem.eql(u8, method, "via")) {
        var r = try zbiokit.via_align.alignStructures(allocator, &ref_s, &mod_s, .{
            .auto_plddt_mask = auto_mask,
            .force_plddt_mask = force_mask,
            .query_chain = q_chain,
            .target_chain = t_chain,
        });
        defer r.deinit();

        if (superpose_out) |sop| {
            const f = try std.Io.Dir.cwd().createFile(io, sop, .{});
            defer f.close(io);
            var fbuf: [64 * 1024]u8 = undefined;
            var fw = f.writerStreaming(io, &fbuf);
            const as_cif = std.ascii.endsWithIgnoreCase(sop, ".cif") or std.ascii.endsWithIgnoreCase(sop, ".mmcif");
            try zbiokit.via_align.writeSuperposed(&fw.interface, &ref_s, &mod_s, r.transform, as_cif);
            try fw.interface.flush();
        }

        if (json) {
            try out.print("{{\"method\":\"via\",\"z_score\":{d:.4},\"dali_s\":{d:.2},\"expected_m\":{d:.2},\"n_aligned\":{d},\"n_core\":{d},\"rmsd_ca\":{d:.4},\"core_rmsd_ca\":{d:.4},\"tm_score\":{d:.5},\"seq_id\":{d:.4},\"q_len\":{d},\"t_len\":{d},\"q_kept\":{d},\"t_kept\":{d},\"ranges\":[", .{
                r.z_score, r.dali_s, r.expected_m, r.n_aligned, r.n_core, r.rmsd_ca, r.core_rmsd_ca, r.tm_score, r.seq_id, r.q_len, r.t_len, r.q_kept_len, r.t_kept_len,
            });
            for (r.ranges, 0..) |rg, idx| {
                if (idx > 0) try out.writeByte(',');
                try out.print("{{\"q_start\":{d},\"q_end\":{d},\"t_start\":{d},\"t_end\":{d},\"len\":{d}}}", .{ rg.q_start, rg.q_end, rg.t_start, rg.t_end, rg.length });
            }
            try out.writeAll("]}\n");
        } else {
            try out.print("method=via z_score={d:.2} dali_s={d:.1} n_aligned={d} rmsd={d:.3} A core={d} (rmsd={d:.3} A) tm={d:.4} seq_id={d:.3} q={d}({d}) t={d}({d})\n", .{
                r.z_score, r.dali_s, r.n_aligned, r.rmsd_ca, r.n_core, r.core_rmsd_ca, r.tm_score, r.seq_id, r.q_len, r.q_kept_len, r.t_len, r.t_kept_len,
            });
            try out.writeAll("ranges:");
            for (r.ranges) |rg| {
                try out.print(" {d}-{d}:{d}-{d}", .{ rg.q_start, rg.q_end, rg.t_start, rg.t_end });
            }
            try out.writeByte('\n');
        }
        return;
    }

    if (std.mem.eql(u8, method, "lol")) {
        var r = try zbiokit.lol_align.alignStructures(allocator, &ref_s, &mod_s, .{
            .query_chain = q_chain,
            .target_chain = t_chain,
        });
        defer r.deinit();

        if (superpose_out) |sop| {
            const f = try std.Io.Dir.cwd().createFile(io, sop, .{});
            defer f.close(io);
            var fbuf: [64 * 1024]u8 = undefined;
            var fw = f.writerStreaming(io, &fbuf);
            const as_cif = std.ascii.endsWithIgnoreCase(sop, ".cif") or std.ascii.endsWithIgnoreCase(sop, ".mmcif");
            try zbiokit.via_align.writeSuperposed(&fw.interface, &ref_s, &mod_s, r.transform, as_cif);
            try fw.interface.flush();
        }

        if (json) {
            try out.print("{{\"method\":\"lol\",\"lol_score\":{d:.4},\"lol_norm\":{d:.4},\"n_aligned\":{d},\"rmsd_ca\":{d:.4},\"tm_score\":{d:.5},\"seq_id\":{d:.4},\"q_len\":{d},\"t_len\":{d},\"pruned_seeds\":{d},\"ranges\":[", .{
                r.lol_score, r.lol_norm, r.n_aligned, r.rmsd_ca, r.tm_score, r.seq_id, r.q_len, r.t_len, r.pruned_seeds,
            });
            for (r.ranges, 0..) |rg, idx| {
                if (idx > 0) try out.writeByte(',');
                try out.print("{{\"q_start\":{d},\"q_end\":{d},\"t_start\":{d},\"t_end\":{d},\"len\":{d}}}", .{ rg.q_start, rg.q_end, rg.t_start, rg.t_end, rg.length });
            }
            try out.writeAll("]}\n");
        } else {
            try out.print("method=lol lol_score={d:.2} lol_norm={d:.3} n_aligned={d} rmsd={d:.3} A tm={d:.4} seq_id={d:.3} q={d} t={d} pruned_seeds={d}\n", .{
                r.lol_score, r.lol_norm, r.n_aligned, r.rmsd_ca, r.tm_score, r.seq_id, r.q_len, r.t_len, r.pruned_seeds,
            });
        }
        return;
    }

    const a = try zbiokit.align_mod.compareStructures(allocator, &ref_s, &mod_s, all_atom);

    if (json) {
        try out.print("{{\"matched\":{d},\"ref_res\":{d},\"model_res\":{d},\"ca_rmsd\":{d:.6},\"tm_score\":{d:.6},\"tm_d0\":{d:.6},\"gdt_ts\":{d:.6},\"gdt_ha\":{d:.6},\"lddt_ca\":{d:.6}", .{
            a.n_matched_res,
            a.n_ref_res,
            a.n_model_res,
            a.ca_rmsd,
            a.tm_score,
            a.tm_d0,
            a.gdt_ts,
            a.gdt_ha,
            a.lddt_ca,
        });
        if (a.backbone_rmsd) |v| try out.print(",\"backbone_rmsd\":{d:.6}", .{v}) else try out.writeAll(",\"backbone_rmsd\":null");
        if (a.all_atom_rmsd) |v| try out.print(",\"all_atom_rmsd\":{d:.6}", .{v}) else try out.writeAll(",\"all_atom_rmsd\":null");
        if (a.lddt_all_atom) |v| try out.print(",\"lddt_all_atom\":{d:.6}", .{v}) else try out.writeAll(",\"lddt_all_atom\":null");
        if (a.dockq) |dq| {
            try out.print(",\"dockq\":{{\"dockq\":{d:.6},\"fnat\":{d:.6},\"irmsd\":{d:.6},\"lrmsd\":{d:.6},\"native_contacts\":{d},\"common_contacts\":{d},\"interface_residues\":{d}}}", .{
                dq.dockq, dq.fnat, dq.irmsd, dq.lrmsd, dq.native_contacts, dq.common_contacts, dq.interface_residues,
            });
        } else {
            try out.writeAll(",\"dockq\":null");
        }
        try out.writeAll("}\n");
    } else {
        try out.print("matched={d}/{d} ca_rmsd={d:.4} A", .{ a.n_matched_res, a.n_ref_res, a.ca_rmsd });
        if (a.backbone_rmsd) |v| try out.print(" bb_rmsd={d:.4} A", .{v});
        if (a.all_atom_rmsd) |v| try out.print(" aa_rmsd={d:.4} A", .{v});
        try out.print("\ntm_score={d:.5} (d0={d:.4}) gdt_ts={d:.5} gdt_ha={d:.5} lddt_ca={d:.5}", .{ a.tm_score, a.tm_d0, a.gdt_ts, a.gdt_ha, a.lddt_ca });
        if (a.lddt_all_atom) |v| try out.print(" lddt_aa={d:.5}", .{v});
        try out.writeByte('\n');
        if (a.dockq) |dq| {
            try out.print("dockq={d:.5} fnat={d:.5} ({d}/{d}) irmsd={d:.4} A lrmsd={d:.4} A iface_res={d}\n", .{
                dq.dockq, dq.fnat, dq.common_contacts, dq.native_contacts, dq.irmsd, dq.lrmsd, dq.interface_residues,
            });
        }
    }
}

fn cmdGeom(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var chain: ?[]const u8 = null;
    var res_start: ?i32 = null;
    var res_end: ?i32 = null;
    var json = false;
    var summary_only = false;
    var batch = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--chain")) {
            chain = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--res-start")) {
            res_start = try std.fmt.parseInt(i32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--res-end")) {
            res_end = try std.fmt.parseInt(i32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (std.mem.eql(u8, args[i], "--summary")) {
            summary_only = true;
        } else if (std.mem.eql(u8, args[i], "--batch")) {
            batch = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    const paths = try collectInputs(allocator, io, in_path);
    defer freeInputs(allocator, paths);

    for (paths) |p| {
        var s = try zbiokit.structure.parseFile(allocator, io, p, .{});
        defer s.deinit();
        var g = try zbiokit.geom.calculate(allocator, &s, .{
            .chain = chain,
            .res_start = res_start,
            .res_end = res_end,
        });
        defer g.deinit();

        if (json) {
            try out.print("{{\"file\":\"{s}\",\"n_residues\":{d},\"rama_eval\":{d},\"rama_favored_pct\":{d:.2},\"rama_outlier_pct\":{d:.2},\"cis_peptides\":{d},\"cis_non_pro\":{d},\"bond_outliers\":{d},\"angle_outliers\":{d},\"chirality_outliers\":{d},\"rmsz_bonds\":{d:.4},\"rmsz_angles\":{d:.4}", .{
                std.fs.path.basename(p),
                g.summary.n_residues,
                g.summary.n_rama_eval,
                g.summary.ramaFavoredPct(),
                g.summary.ramaOutlierPct(),
                g.summary.n_cis_peptides,
                g.summary.n_cis_non_pro,
                g.summary.n_bond_outliers,
                g.summary.n_angle_outliers,
                g.summary.n_chirality_outliers,
                g.summary.rmsz_bonds,
                g.summary.rmsz_angles,
            });
            if (!summary_only and !batch and paths.len == 1) {
                try out.writeAll(",\"residues\":[");
                for (g.residues, 0..) |r, idx| {
                    if (idx > 0) try out.writeByte(',');
                    try out.print("{{\"chain\":\"{s}\",\"seq\":{d},\"ins\":\"{s}\",\"comp\":\"{s}\",\"rama\":\"{s}\"", .{
                        s.chainName(r.chain_idx), r.seq_id, if (r.ins_code != 0) &[_]u8{r.ins_code} else "", r.comp_id, @tagName(r.rama_region),
                    });
                    if (r.phi) |v| try out.print(",\"phi\":{d:.4}", .{v}) else try out.writeAll(",\"phi\":null");
                    if (r.psi) |v| try out.print(",\"psi\":{d:.4}", .{v}) else try out.writeAll(",\"psi\":null");
                    if (r.omega) |v| try out.print(",\"omega\":{d:.4}", .{v}) else try out.writeAll(",\"omega\":null");
                    if (r.chi1) |v| try out.print(",\"chi1\":{d:.4}", .{v}) else try out.writeAll(",\"chi1\":null");
                    if (r.chi2) |v| try out.print(",\"chi2\":{d:.4}", .{v}) else try out.writeAll(",\"chi2\":null");
                    if (r.chi3) |v| try out.print(",\"chi3\":{d:.4}", .{v}) else try out.writeAll(",\"chi3\":null");
                    if (r.chi4) |v| try out.print(",\"chi4\":{d:.4}", .{v}) else try out.writeAll(",\"chi4\":null");
                    try out.writeByte('}');
                }
                try out.writeByte(']');
            }
            try out.writeAll("}\n");
        } else {
            try out.print("{s}: res={d} rama_fav={d:.1}% rama_out={d:.1}% cis={d} (non_pro={d}) bond_out={d} angle_out={d} chir_out={d} rmsz_b={d:.3} rmsz_a={d:.3}\n", .{
                std.fs.path.basename(p),
                g.summary.n_residues,
                g.summary.ramaFavoredPct(),
                g.summary.ramaOutlierPct(),
                g.summary.n_cis_peptides,
                g.summary.n_cis_non_pro,
                g.summary.n_bond_outliers,
                g.summary.n_angle_outliers,
                g.summary.n_chirality_outliers,
                g.summary.rmsz_bonds,
                g.summary.rmsz_angles,
            });
        }
    }
}

fn cmdContact(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var mode: []const u8 = "interactions";
    var cutoff: f64 = 4.5;
    var scope: zbiokit.contact.Scope = .inter_residue;
    var with_h = false;
    var ph: ?f32 = null;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--mode")) {
            mode = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--cutoff")) {
            cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--scope")) {
            const sv = try argVal(args, &i);
            if (std.mem.eql(u8, sv, "inter_chain")) scope = .inter_chain else if (std.mem.eql(u8, sv, "all")) scope = .all else scope = .inter_residue;
        } else if (std.mem.eql(u8, args[i], "--with-h") or std.mem.eql(u8, args[i], "--protonate")) {
            with_h = true;
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();

    var hs_opt: ?zbiokit.structure.Structure = null;
    defer if (hs_opt) |*hs| hs.deinit();
    if (with_h and (std.mem.eql(u8, mode, "clash") or std.mem.eql(u8, mode, "interactions"))) {
        hs_opt = try zbiokit.contact.protonateInMemory(allocator, &s, ph, true);
    }

    if (std.mem.eql(u8, mode, "atom")) {
        const ac = try zbiokit.contact.atomContacts(allocator, &s, cutoff, scope, true);
        defer allocator.free(ac);
        if (json) {
            try out.print("{{\"mode\":\"atom\",\"cutoff\":{d:.2},\"count\":{d}}}\n", .{ cutoff, ac.len });
        } else {
            try out.print("atom_contacts={d} (cutoff={d:.2} A)\n", .{ ac.len, cutoff });
        }
    } else if (std.mem.eql(u8, mode, "residue")) {
        const rc = try zbiokit.contact.residueContacts(allocator, &s, cutoff, scope, true);
        defer allocator.free(rc);
        if (json) {
            try out.print("{{\"mode\":\"residue\",\"cutoff\":{d:.2},\"count\":{d}}}\n", .{ cutoff, rc.len });
        } else {
            try out.print("residue_contacts={d} (cutoff={d:.2} A)\n", .{ rc.len, cutoff });
        }
    } else if (std.mem.eql(u8, mode, "clash")) {
        var cl = if (hs_opt) |*hs|
            try zbiokit.contact.clashscoreWithH(allocator, hs, 0.4)
        else
            try zbiokit.contact.clashscore(allocator, &s, 0.4, true);
        defer cl.deinit();
        if (json) {
            try out.print("{{\"mode\":\"clash\",\"with_h\":{s},\"n_clashes\":{d},\"n_atoms_eval\":{d},\"clashscore\":{d:.4}}}\n", .{ if (with_h) "true" else "false", cl.clashes.len, cl.n_atoms_eval, cl.clashscore });
        } else {
            try out.print("clashes={d} n_atoms={d} clashscore={d:.2} (with_h={s})\n", .{ cl.clashes.len, cl.n_atoms_eval, cl.clashscore, if (with_h) "true" else "false" });
        }
    } else {
        var inter = if (hs_opt) |*hs|
            try zbiokit.contact.detectInteractionsWithH(allocator, hs, scope)
        else
            try zbiokit.contact.detectInteractions(allocator, &s, scope);
        defer inter.deinit();
        const c = inter.counts;
        if (json) {
            try out.print("{{\"mode\":\"interactions\",\"with_h\":{s},\"hbonds\":{d},\"salt_bridges\":{d},\"pi_stacking\":{d},\"hydrophobic\":{d},\"metal_coord\":{d}}}\n", .{ if (with_h) "true" else "false", c.hbonds, c.salt_bridges, c.pi_stacking, c.hydrophobic, c.metal_coord });
        } else {
            try out.print("hbonds={d} salt_bridges={d} pi_stacking={d} hydrophobic={d} metal_coord={d} (with_h={s})\n", .{ c.hbonds, c.salt_bridges, c.pi_stacking, c.hydrophobic, c.metal_coord, if (with_h) "true" else "false" });
        }
    }
}

fn cmdClash(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var cutoff: f64 = 0.4;
    var top_k: usize = 20;
    var with_h = false;
    var ph: ?f32 = null;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--cutoff")) {
            cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--top")) {
            top_k = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--with-h") or std.mem.eql(u8, args[i], "--protonate")) {
            with_h = true;
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();

    var eval_s: *const zbiokit.structure.Structure = &s;
    var hs_opt: ?zbiokit.structure.Structure = null;
    defer if (hs_opt) |*hs| hs.deinit();
    var has_h = false;
    if (with_h) {
        hs_opt = try zbiokit.contact.protonateInMemory(allocator, &s, ph, true);
        eval_s = &hs_opt.?;
        has_h = true;
    } else {
        for (0..s.atomCount()) |ai| {
            if (zbiokit.structure.isHydrogenElement(s.atomElement(ai))) {
                has_h = true;
                break;
            }
        }
    }

    var rep = try zbiokit.clash.evaluate(allocator, eval_s, .{
        .overlap_cutoff = cutoff,
        .with_h = with_h,
        .ph = ph,
    }, has_h);
    defer rep.deinit();

    const show = @min(top_k, rep.clashes.len);
    if (json) {
        try out.print(
            "{{\"file\":\"{s}\",\"with_h\":{s},\"cutoff\":{d:.2},\"n_atoms_eval\":{d},\"n_heavy_atoms\":{d},\"n_h_atoms\":{d},\"n_clashes\":{d},\"clashscore\":{d:.4},\"worst_overlap\":{d:.4},\"n_excluded_bonded\":{d},\"n_hbond_exempt\":{d},\"clashes\":[",
            .{
                std.fs.path.basename(in_path),
                if (rep.with_h) "true" else "false",
                rep.overlap_cutoff,
                rep.n_atoms_eval,
                rep.n_heavy_atoms,
                rep.n_h_atoms,
                rep.clashes.len,
                rep.clashscore,
                rep.worst_overlap,
                rep.n_excluded_bonded,
                rep.n_hbond_exempt,
            },
        );
        for (rep.clashes[0..show], 0..) |cl, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.print(
                "{{\"chain_a\":\"{s}\",\"seq_a\":{d},\"comp_a\":\"{s}\",\"atom_a\":\"{s}\",\"elem_a\":\"{s}\",\"chain_b\":\"{s}\",\"seq_b\":{d},\"comp_b\":\"{s}\",\"atom_b\":\"{s}\",\"elem_b\":\"{s}\",\"distance\":{d:.4},\"vdw_sum\":{d:.4},\"overlap\":{d:.4}}}",
                .{
                    eval_s.resChainId(cl.res_a),
                    eval_s.res_seq_id[cl.res_a],
                    eval_s.resCompId(cl.res_a),
                    eval_s.atomName(cl.atom_a),
                    eval_s.atomElement(cl.atom_a),
                    eval_s.resChainId(cl.res_b),
                    eval_s.res_seq_id[cl.res_b],
                    eval_s.resCompId(cl.res_b),
                    eval_s.atomName(cl.atom_b),
                    eval_s.atomElement(cl.atom_b),
                    cl.distance,
                    cl.vdw_sum,
                    cl.overlap,
                },
            );
        }
        try out.writeAll("]}\n");
    } else {
        try out.print(
            "{s}: clashes={d} n_atoms={d} (heavy={d}, h={d}) clashscore={d:.2} worst_overlap={d:.3} A (with_h={s}, bonded_excl={d}, hbond_exempt={d})\n",
            .{
                std.fs.path.basename(in_path),
                rep.clashes.len,
                rep.n_atoms_eval,
                rep.n_heavy_atoms,
                rep.n_h_atoms,
                rep.clashscore,
                rep.worst_overlap,
                if (rep.with_h) "true" else "false",
                rep.n_excluded_bonded,
                rep.n_hbond_exempt,
            },
        );
        for (rep.clashes[0..show]) |cl| {
            try out.print(
                "  {s}:{s}{d}.{s} -- {s}:{s}{d}.{s}  d={d:.3} A  vdw={d:.2} A  overlap={d:.3} A\n",
                .{
                    eval_s.resChainId(cl.res_a),
                    eval_s.resCompId(cl.res_a),
                    eval_s.res_seq_id[cl.res_a],
                    eval_s.atomName(cl.atom_a),
                    eval_s.resChainId(cl.res_b),
                    eval_s.resCompId(cl.res_b),
                    eval_s.res_seq_id[cl.res_b],
                    eval_s.atomName(cl.atom_b),
                    cl.distance,
                    cl.vdw_sum,
                    cl.overlap,
                },
            );
        }
    }
}

fn cmdRotamer(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var chain: ?[]const u8 = null;
    var outliers_only = false;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--chain")) {
            chain = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--outliers-only")) {
            outliers_only = true;
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    var r = try zbiokit.rotamer.calculate(allocator, &s, .{ .chain = chain });
    defer r.deinit();

    if (json) {
        try out.print(
            "{{\"file\":\"{s}\",\"n_evaluated\":{d},\"n_favored\":{d},\"n_allowed\":{d},\"n_outlier\":{d},\"favored_pct\":{d:.2},\"allowed_pct\":{d:.2},\"outlier_pct\":{d:.2},\"residues\":[",
            .{
                std.fs.path.basename(in_path),
                r.summary.n_evaluated,
                r.summary.n_favored,
                r.summary.n_allowed,
                r.summary.n_outlier,
                r.summary.favoredPct(),
                r.summary.allowedPct(),
                r.summary.outlierPct(),
            },
        );
        var first = true;
        for (r.residues) |rr| {
            if (rr.region == .na) continue;
            if (outliers_only and rr.region != .outlier) continue;
            if (!first) try out.writeByte(',');
            first = false;
            try out.print(
                "{{\"chain\":\"{s}\",\"seq\":{d},\"comp\":\"{s}\",\"region\":\"{s}\",\"mode\":\"{s}\"",
                .{ s.chainName(rr.chain_idx), rr.seq_id, rr.comp_id, @tagName(rr.region), rr.nearest_mode },
            );
            if (rr.chi1) |v| try out.print(",\"chi1\":{d:.2}", .{v}) else try out.writeAll(",\"chi1\":null");
            if (rr.chi2) |v| try out.print(",\"chi2\":{d:.2}", .{v}) else try out.writeAll(",\"chi2\":null");
            if (rr.distance_sd) |v| try out.print(",\"distance_sd\":{d:.3}", .{v}) else try out.writeAll(",\"distance_sd\":null");
            try out.writeByte('}');
        }
        try out.writeAll("]}\n");
    } else {
        try out.print(
            "{s}: eval={d} favored={d} ({d:.1}%) allowed={d} ({d:.1}%) outlier={d} ({d:.1}%)\n",
            .{
                std.fs.path.basename(in_path),
                r.summary.n_evaluated,
                r.summary.n_favored,
                r.summary.favoredPct(),
                r.summary.n_allowed,
                r.summary.allowedPct(),
                r.summary.n_outlier,
                r.summary.outlierPct(),
            },
        );
        if (outliers_only) {
            for (r.residues) |rr| {
                if (rr.region != .outlier) continue;
                try out.print("  OUTLIER {s}:{s}{d} mode={s} sd={d:.2}\n", .{
                    s.chainName(rr.chain_idx),
                    rr.comp_id,
                    rr.seq_id,
                    rr.nearest_mode,
                    rr.distance_sd orelse 0.0,
                });
            }
        }
    }
}

fn cmdInterface(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var points: u32 = 100;
    var probe: f64 = 1.4;
    var with_h = false;
    var ph: ?f32 = null;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--points")) {
            points = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--probe")) {
            probe = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--with-h") or std.mem.eql(u8, args[i], "--protonate")) {
            with_h = true;
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    const res = try zbiokit.interface.analyzeOptions(allocator, &s, points, probe, with_h, ph);
    if (json) {
        try out.print("{{\"file\":\"{s}\",\"n_chains\":{d},\"total_sasa\":{d:.2},\"sum_monomer_sasa\":{d:.2},\"bsa\":{d:.2},\"interface_residues\":{d},\"interface_contacts\":{d},\"hbonds\":{d},\"salt_bridges\":{d},\"pi_stacking\":{d},\"hydrophobic\":{d},\"metal_coord\":{d}}}\n", .{
            std.fs.path.basename(in_path),
            res.n_chains,
            res.total_sasa,
            res.sum_monomer_sasa,
            res.bsa,
            res.n_interface_residues,
            res.n_interface_contacts,
            res.interactions.hbonds,
            res.interactions.salt_bridges,
            res.interactions.pi_stacking,
            res.interactions.hydrophobic,
            res.interactions.metal_coord,
        });
    } else {
        try out.print("{s}: chains={d} total_sasa={d:.2} A^2 bsa={d:.2} A^2 iface_res={d} contacts={d} hbonds={d} salt={d} pi={d} hydroph={d} metal={d}\n", .{
            std.fs.path.basename(in_path),
            res.n_chains,
            res.total_sasa,
            res.bsa,
            res.n_interface_residues,
            res.n_interface_contacts,
            res.interactions.hbonds,
            res.interactions.salt_bridges,
            res.interactions.pi_stacking,
            res.interactions.hydrophobic,
            res.interactions.metal_coord,
        });
    }
}

fn cmdQc(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var ref_path: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var fmt: ?zbiokit.qc.OutputFormat = null;
    var threads: usize = 0;
    var points: u32 = 100;
    var with_h = false;
    var ph: ?f32 = null;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--ref") or std.mem.eql(u8, args[i], "-r")) {
            ref_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--out") or std.mem.eql(u8, args[i], "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--format") or std.mem.eql(u8, args[i], "-f")) {
            const fv = try argVal(args, &i);
            if (std.mem.eql(u8, fv, "csv")) fmt = .csv else if (std.mem.eql(u8, fv, "parquet") or std.mem.eql(u8, fv, "pq")) fmt = .parquet else fmt = .jsonl;
        } else if (std.mem.eql(u8, args[i], "--threads") or std.mem.eql(u8, args[i], "-j")) {
            threads = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--points")) {
            points = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--with-h") or std.mem.eql(u8, args[i], "--protonate")) {
            with_h = true;
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    const out_fmt: zbiokit.qc.OutputFormat = fmt orelse blk: {
        if (out_path) |op| {
            if (std.ascii.endsWithIgnoreCase(op, ".parquet") or std.ascii.endsWithIgnoreCase(op, ".pq")) break :blk .parquet;
            if (std.ascii.endsWithIgnoreCase(op, ".csv")) break :blk .csv;
        }
        break :blk .jsonl;
    };

    var ref_opt: ?zbiokit.structure.Structure = null;
    defer if (ref_opt) |*rs| rs.deinit();
    if (ref_path) |rp| {
        ref_opt = try zbiokit.structure.parseFile(allocator, io, rp, .{ .skip_water = true });
    }

    const paths = try collectInputs(allocator, io, in_path);
    defer freeInputs(allocator, paths);

    const records = try zbiokit.qc.evaluateFiles(allocator, io, paths, .{
        .n_threads = threads,
        .sasa_points = points,
        .with_h = with_h,
        .ph = ph,
        .ref_struct = if (ref_opt) |*rs| rs else null,
    });
    defer zbiokit.qc.freeRecords(allocator, records);

    if (out_path) |op| {
        const f = try std.Io.Dir.cwd().createFile(io, op, .{});
        defer f.close(io);
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &fbuf);
        switch (out_fmt) {
            .jsonl => try zbiokit.qc.writeJsonl(&fw.interface, records),
            .csv => try zbiokit.qc.writeCsv(&fw.interface, records),
            .parquet => try zbiokit.qc.writeParquet(allocator, &fw.interface, records),
        }
        try fw.interface.flush();
        try out.print("wrote {d} records to {s} ({s})\n", .{ records.len, op, @tagName(out_fmt) });
    } else {
        switch (out_fmt) {
            .jsonl => try zbiokit.qc.writeJsonl(out, records),
            .csv => try zbiokit.qc.writeCsv(out, records),
            .parquet => try zbiokit.qc.writeParquet(allocator, out, records),
        }
    }
}

fn cmdPrep(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var asm_sel: commons.prep.AssemblySelection = .first;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--out") or std.mem.eql(u8, args[i], "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--assembly")) {
            const av = try argVal(args, &i);
            if (std.mem.eql(u8, av, "asym") or std.mem.eql(u8, av, "asymmetric_unit")) {
                asm_sel = .asymmetric_unit;
            } else if (std.mem.eql(u8, av, "canonical")) {
                asm_sel = .canonical;
            } else if (std.mem.eql(u8, av, "first")) {
                asm_sel = .first;
            } else {
                asm_sel = .{ .by_id = av };
            }
        }
    }
    const in_path = input orelse return error.MissingInput;
    const op = out_path orelse return error.MissingOutput;
    const text = try commons.io.compress.readFileMaybeCompressed(allocator, io, in_path, 512 * 1024 * 1024);
    defer allocator.free(text);
    var ens = try commons.prep.prepareMmcifEnsemble(allocator, text, .{ .assembly = asm_sel });
    defer ens.deinit();

    const f = try std.Io.Dir.cwd().createFile(io, op, .{});
    defer f.close(io);
    var fbuf: [64 * 1024]u8 = undefined;
    var fw = f.writerStreaming(io, &fbuf);
    if (commons.io.compress.gzip.hasExtension(op)) {
        var aw: std.Io.Writer.Allocating = .init(allocator);
        defer aw.deinit();
        try commons.prep.writeEnsembleMmcif(&aw.writer, &ens);
        const gz = try commons.io.compress.gzip.compressSlice(allocator, aw.written(), .default);
        defer allocator.free(gz);
        try fw.interface.writeAll(gz);
    } else {
        try commons.prep.writeEnsembleMmcif(&fw.interface, &ens);
    }
    try fw.interface.flush();
    try out.print("prep: {d} conformer(s) written to {s}\n", .{ ens.conformers.len, op });
}

fn cmdBcif(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    if (args.len < 1) return error.MissingBcifAction;
    const action = args[0];
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var i: usize = 1;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--out") or std.mem.eql(u8, args[i], "-o")) {
            out_path = try argVal(args, &i);
        }
    }
    const in_path = input orelse return error.MissingInput;
    const op = out_path orelse return error.MissingOutput;

    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, in_path, 512 * 1024 * 1024);
    defer allocator.free(raw);

    if (std.mem.eql(u8, action, "encode")) {
        // Build a minimal BinaryCIF document from parsed Structure atom_site.
        var s = try zbiokit.structure.parseBytes(allocator, in_path, raw, .{});
        defer s.deinit();
        var arena = std.heap.ArenaAllocator.init(allocator);
        defer arena.deinit();
        const aa = arena.allocator();
        const n = s.atomCount();
        const v_grp = try aa.alloc(commons.io.bcif.Value, n);
        const v_id = try aa.alloc(commons.io.bcif.Value, n);
        const v_sym = try aa.alloc(commons.io.bcif.Value, n);
        const v_atm = try aa.alloc(commons.io.bcif.Value, n);
        const v_cmp = try aa.alloc(commons.io.bcif.Value, n);
        const v_ch = try aa.alloc(commons.io.bcif.Value, n);
        const v_seq = try aa.alloc(commons.io.bcif.Value, n);
        const v_x = try aa.alloc(commons.io.bcif.Value, n);
        const v_y = try aa.alloc(commons.io.bcif.Value, n);
        const v_z = try aa.alloc(commons.io.bcif.Value, n);
        const v_occ = try aa.alloc(commons.io.bcif.Value, n);
        const v_bf = try aa.alloc(commons.io.bcif.Value, n);
        const v_mod = try aa.alloc(commons.io.bcif.Value, n);

        for (0..n) |k| {
            const r = s.atom_res[k];
            v_grp[k] = .{ .text = if (s.atom_is_hetatm[k]) "HETATM" else "ATOM" };
            v_id[k] = .{ .text = try std.fmt.allocPrint(aa, "{d}", .{s.serial[k]}) };
            v_sym[k] = .{ .text = s.atomElement(k) };
            v_atm[k] = .{ .text = s.atomName(k) };
            v_cmp[k] = .{ .text = s.resCompId(r) };
            v_ch[k] = .{ .text = s.resChainId(r) };
            v_seq[k] = .{ .text = try std.fmt.allocPrint(aa, "{d}", .{s.res_seq_id[r]}) };
            v_x[k] = .{ .text = try std.fmt.allocPrint(aa, "{d:.3}", .{s.x[k]}) };
            v_y[k] = .{ .text = try std.fmt.allocPrint(aa, "{d:.3}", .{s.y[k]}) };
            v_z[k] = .{ .text = try std.fmt.allocPrint(aa, "{d:.3}", .{s.z[k]}) };
            v_occ[k] = .{ .text = try std.fmt.allocPrint(aa, "{d:.2}", .{s.occupancy[k]}) };
            v_bf[k] = .{ .text = try std.fmt.allocPrint(aa, "{d:.2}", .{s.bfactor[k]}) };
            v_mod[k] = .{ .text = "1" };
        }
        const cols = [_]commons.io.bcif.Column{
            .{ .name = "group_PDB", .values = v_grp },
            .{ .name = "id", .values = v_id },
            .{ .name = "type_symbol", .values = v_sym },
            .{ .name = "label_atom_id", .values = v_atm },
            .{ .name = "label_comp_id", .values = v_cmp },
            .{ .name = "label_asym_id", .values = v_ch },
            .{ .name = "label_seq_id", .values = v_seq },
            .{ .name = "Cartn_x", .values = v_x },
            .{ .name = "Cartn_y", .values = v_y },
            .{ .name = "Cartn_z", .values = v_z },
            .{ .name = "occupancy", .values = v_occ },
            .{ .name = "B_iso_or_equiv", .values = v_bf },
            .{ .name = "pdbx_PDB_model_num", .values = v_mod },
        };
        const cats = [_]commons.io.bcif.Category{.{ .name = "atom_site", .columns = &cols }};
        const blocks = [_]commons.io.bcif.DataBlock{.{ .name = "ZB", .categories = &cats }};
        const encoded = try commons.io.bcif.encode(allocator, .{ .arena = arena, .blocks = &blocks });
        defer allocator.free(encoded);

        const f = try std.Io.Dir.cwd().createFile(io, op, .{});
        defer f.close(io);
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &fbuf);
        try fw.interface.writeAll(encoded);
        try fw.interface.flush();
        try out.print("bcif encode: {d} atoms -> {d} bytes ({s})\n", .{ n, encoded.len, op });
    } else if (std.mem.eql(u8, action, "decode")) {
        var doc = try commons.io.bcif.parse(allocator, raw);
        defer doc.deinit();
        const f = try std.Io.Dir.cwd().createFile(io, op, .{});
        defer f.close(io);
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &fbuf);
        const w = &fw.interface;
        for (doc.blocks) |blk| {
            try w.print("data_{s}\n#\n", .{blk.name});
            for (blk.categories) |cat| {
                if (cat.columns.len == 0) continue;
                try w.writeAll("loop_\n");
                for (cat.columns) |col| try w.print("_{s}.{s}\n", .{ cat.name, col.name });
                for (0..cat.rowCount()) |r| {
                    for (cat.columns, 0..) |col, ci| {
                        if (ci > 0) try w.writeByte(' ');
                        const v = col.values[r];
                        switch (v.kind) {
                            .not_applicable => try w.writeByte('.'),
                            .unknown => try w.writeByte('?'),
                            .present => try w.writeAll(if (v.text.len > 0) v.text else "."),
                        }
                    }
                    try w.writeByte('\n');
                }
                try w.writeAll("#\n");
            }
        }
        try fw.interface.flush();
        try out.print("bcif decode: {d} block(s) -> {s}\n", .{ doc.blocks.len, op });
    } else {
        return error.InvalidBcifAction;
    }
}

fn cmdSasa(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var points: u32 = 100;
    var probe: f64 = 1.4;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--points")) {
            points = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--probe")) {
            probe = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    const total = try zbiokit.interface.computeSasaTotal(allocator, &s, null, points, probe);
    if (json) {
        try out.print("{{\"file\":\"{s}\",\"total_sasa\":{d:.4},\"points\":{d},\"probe\":{d:.2}}}\n", .{ std.fs.path.basename(in_path), total, points, probe });
    } else {
        try out.print("total_sasa={d:.2} A^2 (zsasa Shrake-Rupley, points={d}, probe={d:.2})\n", .{ total, points, probe });
    }
}

fn cmdSurf(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var probe: f64 = 1.4;
    var cell: f64 = 0.2;
    var threads: usize = 0;
    var mesh_path: ?[]const u8 = null;
    var mesh_step: f64 = 0.3;
    var keep_h = false;
    var keep_water = false;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--probe") or std.mem.eql(u8, args[i], "-p")) {
            probe = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--cell")) {
            cell = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--threads") or std.mem.eql(u8, args[i], "-t")) {
            threads = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, args[i], "--mesh")) {
            mesh_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--mesh-step")) {
            mesh_step = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--hydrogens")) {
            keep_h = true;
        } else if (std.mem.eql(u8, args[i], "--water")) {
            keep_water = true;
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = !keep_water });
    defer s.deinit();

    var centers: std.ArrayList(zsurf.geom.Vec3) = .empty;
    defer centers.deinit(allocator);
    var radii: std.ArrayList(f64) = .empty;
    defer radii.deinit(allocator);

    for (0..s.atomCount()) |k| {
        const e = s.atomElement(k);
        var elem2: [2]u8 = .{ ' ', ' ' };
        if (e.len >= 1) elem2[0] = e[0];
        if (e.len >= 2) elem2[1] = e[1];
        if (!keep_h and zsurf.ztopo.radii.isHydrogen(elem2)) continue;
        const rad = zsurf.ztopo.radii.vdwRadius(elem2);
        try centers.append(allocator, s.atomPos(k));
        try radii.append(allocator, rad.radius);
    }

    var res = try zsurf.compute(allocator, centers.items, radii.items, probe, .{
        .cell = cell,
        .threads = threads,
    });
    defer res.deinit(allocator);

    if (json) {
        try out.print(
            "{{\"file\":\"{s}\",\"atoms\":{d},\"probe\":{d:.2},\"ses_area\":{d:.4},\"ses_volume\":{d:.4},\"sas_area\":{d:.4},\"sas_volume\":{d:.4},\"convex_area\":{d:.4},\"toroidal_area\":{d:.4},\"reentrant_area\":{d:.4}}}\n",
            .{
                std.fs.path.basename(in_path),
                centers.items.len,
                probe,
                res.area,
                res.volume,
                res.sas_area,
                res.sas_volume,
                res.convex_area,
                res.toroidal_area,
                res.reentrant_area,
            },
        );
    } else {
        try out.print(
            "atoms={d} probe={d:.2} ses_area={d:.4} ses_volume={d:.4} sas_area={d:.4} sas_volume={d:.4} convex={d:.4} toroidal={d:.4} reentrant={d:.4}\n",
            .{
                centers.items.len,
                probe,
                res.area,
                res.volume,
                res.sas_area,
                res.sas_volume,
                res.convex_area,
                res.toroidal_area,
                res.reentrant_area,
            },
        );
    }

    if (mesh_path) |mp| {
        var sk = try zsurf.skeleton.build(allocator, centers.items, radii.items, probe);
        defer sk.deinit(allocator);
        var fld = try zsurf.field.Field.init(allocator, &sk);
        defer fld.deinit(allocator);
        var m = try zsurf.mesh.buildWithOptions(allocator, &fld, probe, mesh_step, .{ .threads = threads });
        defer m.deinit(allocator);
        const file = try std.Io.Dir.cwd().createFile(io, mp, .{});
        defer file.close(io);
        var fbuf: [64 * 1024]u8 = undefined;
        var fw = file.writerStreaming(io, &fbuf);
        try m.write(allocator, &fw.interface, zsurf.mesh.formatOf(mp));
        try fw.interface.flush();
    }
}

fn cmdHyd(allocator: Allocator, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var ph: ?f32 = null;
    var no_opt = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--out") or std.mem.eql(u8, args[i], "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--no-opt")) {
            no_opt = true;
        }
    }
    const in_path = input orelse return error.MissingInput;
    const res = try zhyd.run.processFile(allocator, .{
        .input_path = in_path,
        .output_path = out_path,
        .ph = ph,
        .no_opt = no_opt,
        .format = zhyd.run.detectFormat(in_path),
        .quiet = true,
    });
    try out.print("zhyd: placed={d} residues={d} movers={d}\n", .{ res.n_placed, res.n_residues, res.n_movers });
}

const pocket_usage =
    \\Usage: zbiokit pocket --input <file> [options]
    \\
    \\Options:
    \\  -i, --input <file>        Input structure (.pdb, .cif, .mmcif, .bcif [+ .gz/.zst/.lz4])
    \\  --dynamic                 Route to NMA-driven dynamic, cryptic & allosteric engine (same as `zbiokit dynpocket`)
    \\  --inflate                 Route to ProbeInflate directed-LRT + rotamer cryptic engine (same as `zbiokit inflate`)
    \\  --method <name>           Detector: alpha_sphere (default), castp, ligsite, pocketpicker,
    \\                            ghecom, kvfinder, autosite, sitemap, qsitefinder, topofield, sasrank, consensus
    \\  --scorer <name>           Scorer: auto (default -> calibrated/zscore, sasrank for sasrank), calibrated,
    \\                            fpocket, sitemap, autosite, geometric, druggability, energy, topofield, sasrank
    \\  --tunnels                 Compute Voronoi dual-graph exit tunnels (CAVER/MOLE) in castp
    \\  --top <N>                 Max pockets in text summary (default: 10) / MVSJ export (default: 5)
    \\  --threads <N>             Worker threads for descriptors (default: CPU count)
    \\  --json                    Write full zpocket v0.2 JSON to stdout
    \\  --jsonl                   Write single-line JSONL record to stdout
    \\  --csv <path>              Write 29-column pocket summary CSV table
    \\  --parquet <path>          Write Snappy-compressed Apache Parquet table
    \\  --cif <path>              Write mmCIF site annotations (_zpocket_site/_residue/_point)
    \\  --bcif <path>             Write BinaryCIF 0.3.0 site annotations
    \\  --export-vina <path>      Write AutoDock Vina / GNINA box config for top pocket (+4 A padding)
    \\  --export-boltz <path>     Write Boltz-2 pocket constraints YAML for top pocket
    \\  --export-mvsj <path>      Write MolViewSpec JSON (.mvsj) for Mol* visualization
    \\  -h, --help                Show this help message
    \\
;

fn mvsjFormatForPath(path: []const u8) []const u8 {
    const base = commons.io.compress.stripExtension(path);
    if (std.ascii.endsWithIgnoreCase(base, ".bcif")) return "bcif";
    if (std.ascii.endsWithIgnoreCase(base, ".cif") or std.ascii.endsWithIgnoreCase(base, ".mmcif")) return "mmcif";
    return "pdb";
}

fn cmdPocket(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer, errw: *std.Io.Writer) !void {
    for (args) |arg| {
        if (std.mem.eql(u8, arg, "--dynamic")) {
            return cmdDynPocket(allocator, io, args, out, errw);
        }
        if (std.mem.eql(u8, arg, "--inflate")) {
            return cmdInflate(allocator, io, args, out, errw);
        }
    }

    var input: ?[]const u8 = null;
    var top_k_opt: ?usize = null;
    var n_threads: u32 = 0;
    var emit_json = false;
    var emit_jsonl = false;
    var csv_path: ?[]const u8 = null;
    var parquet_path: ?[]const u8 = null;
    var cif_path: ?[]const u8 = null;
    var bcif_path: ?[]const u8 = null;
    var vina_path: ?[]const u8 = null;
    var boltz_path: ?[]const u8 = null;
    var mvsj_path: ?[]const u8 = null;
    var scorer_explicit = false;
    var params = zpocket.PipelineParams{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try out.writeAll(pocket_usage);
            return;
        } else if (std.mem.eql(u8, arg, "--input") or std.mem.eql(u8, arg, "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--method")) {
            const v = try argVal(args, &i);
            params.detector = zpocket.model.DetectorKind.fromString(v) orelse {
                try errw.print("error: unknown --method '{s}' (expected alpha_sphere, castp, ligsite, pocketpicker, ghecom, kvfinder, autosite, sitemap, qsitefinder, topofield, sasrank, consensus)\n", .{v});
                return error.InvalidMethod;
            };
            if (!scorer_explicit) params.scorer = zpocket.model.params.defaultScorerForDetector(params.detector);
        } else if (std.mem.eql(u8, arg, "--scorer")) {
            const v = try argVal(args, &i);
            if (zpocket.cli.isAutoScorer(v)) {
                scorer_explicit = false;
                params.scorer = zpocket.model.params.defaultScorerForDetector(params.detector);
            } else {
                params.scorer = zpocket.model.ScorerKind.fromString(v) orelse {
                    try errw.print("error: unknown --scorer '{s}' (expected auto, calibrated, fpocket, sitemap, autosite, geometric, druggability, energy, topofield, sasrank)\n", .{v});
                    return error.InvalidScorer;
                };
                scorer_explicit = true;
            }
        } else if (std.mem.eql(u8, arg, "--tunnels")) {
            params.castp.compute_tunnels = true;
        } else if (std.mem.eql(u8, arg, "--top")) {
            top_k_opt = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            n_threads = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
        } else if (std.mem.eql(u8, arg, "--jsonl")) {
            emit_jsonl = true;
        } else if (std.mem.eql(u8, arg, "--csv")) {
            csv_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--parquet")) {
            parquet_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--cif")) {
            cif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--bcif")) {
            bcif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-vina")) {
            vina_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-boltz")) {
            boltz_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-mvsj")) {
            mvsj_path = try argVal(args, &i);
        } else if (arg.len > 0 and arg[0] == '-') {
            try errw.print("error: unknown pocket option '{s}'\n", .{arg});
            return error.UnknownOption;
        } else if (input == null) {
            input = arg;
        } else {
            try errw.print("error: unexpected positional argument '{s}'\n", .{arg});
            return error.UnexpectedArgument;
        }
    }

    const in_path = input orelse return error.MissingInput;
    if (!scorer_explicit) {
        params.scorer = zpocket.model.params.defaultScorerForDetector(params.detector);
    }
    params.n_threads = if (n_threads == 0) @intCast(std.Thread.getCpuCount() catch 1) else n_threads;
    try params.validate();

    const timer = zpocket.cli.Timer.start(io);
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    var views = try zbiokit.pocket_view.PocketViews.fromStructure(allocator, &s, .{});
    defer views.deinit();

    var res = try zpocket.detectPockets(allocator, views.detectionView(), views.sasaView(), params);
    defer res.deinit();
    const elapsed_ms = timer.elapsedMs();
    const entry_id = zpocket.io.loader.extractEntryId(in_path);

    // Primary stdout output (--json, --jsonl, or human-readable summary).
    if (emit_json) {
        try zpocket.io.json.writeDetectionResult(out, &res);
    } else if (emit_jsonl) {
        try zpocket.io.json.writeBatchLine(out, in_path, &res, elapsed_ms);
    } else {
        const show = @min(top_k_opt orelse 10, res.pockets.len);
        try out.print("zpocket ({s}/{s}): detected {d} pocket(s)\n", .{
            res.detector.name(),
            res.scorer.name(),
            res.pockets.len,
        });
        for (res.pockets[0..show], 0..) |p, idx| {
            const vol: f64 = if (p.descriptors) |d| d.volume else 0.0;
            const rank: usize = if (p.id > 0) p.id else idx + 1;
            try out.print("  #{d}: score={d:.3} drug_score={d:.3} vol={d:.1} A^3 elems={d} res={d}", .{
                rank,
                p.score,
                p.drug_score,
                vol,
                p.geometry.elementCount(),
                p.lining_residues.len,
            });
            if (p.tunnels.len > 0) {
                try out.print(" tunnels={d}(bn={d:.2}A)", .{ p.tunnels.len, p.tunnels[0].bottleneck_radius });
            }
            if (p.consensus_detectors > 0) {
                try out.print(" votes={d}", .{p.consensus_detectors});
            }
            try out.writeByte('\n');
        }
    }

    // Optional tabular & structured file exports.
    if (csv_path) |cp| {
        const f = try std.Io.Dir.cwd().createFile(io, cp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.table.writeCsvHeader(&fw.interface);
        for (res.pockets) |p| {
            try zpocket.io.table.writeCsvRow(&fw.interface, zpocket.io.table.rowFromPocket(entry_id, 0, p, res.scorer.name()));
        }
        try fw.interface.flush();
    }
    if (parquet_path) |pp| {
        const rows = try allocator.alloc(zpocket.io.table.PocketRow, res.pockets.len);
        defer allocator.free(rows);
        for (res.pockets, rows) |p, *dst| {
            dst.* = zpocket.io.table.rowFromPocket(entry_id, 0, p, res.scorer.name());
        }
        const f = try std.Io.Dir.cwd().createFile(io, pp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.table.writeParquet(allocator, &fw.interface, rows);
        try fw.interface.flush();
    }
    if (cif_path) |cp| {
        const f = try std.Io.Dir.cwd().createFile(io, cp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.struct_out.writeMmcif(&fw.interface, entry_id, &res);
        try fw.interface.flush();
    }
    if (bcif_path) |bp| {
        const bcif_bytes = try zpocket.io.struct_out.encodeBcif(allocator, entry_id, &res);
        defer allocator.free(bcif_bytes);
        const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try fw.interface.writeAll(bcif_bytes);
        try fw.interface.flush();
    }

    // Optional downstream adapter exports.
    if (vina_path) |vp| {
        if (res.pockets.len > 0) {
            const f = try std.Io.Dir.cwd().createFile(io, vp, .{});
            defer f.close(io);
            var buf: [4096]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeVinaBox(&fw.interface, res.pockets[0], 4.0);
            try fw.interface.flush();
        }
    }
    if (boltz_path) |bp| {
        if (res.pockets.len > 0) {
            const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
            defer f.close(io);
            var buf: [16384]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeBoltzPocketYaml(&fw.interface, res.pockets[0], "L");
            try fw.interface.flush();
        }
    }
    if (mvsj_path) |mp| {
        const f = try std.Io.Dir.cwd().createFile(io, mp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.adapters.writeMolViewSpec(&fw.interface, in_path, mvsjFormatForPath(in_path), res.pockets, top_k_opt orelse 5);
        try fw.interface.flush();
    }
}

const dynpocket_usage =
    \\Usage: zbiokit dynpocket --input <file> [options]
    \\       zbiokit pocket --dynamic --input <file> [options]
    \\
    \\  Physics-based NMA-driven dynamic, cryptic & allosteric pocket engine
    \\  (zero-copy StructureView -> zpocket.dyn + znma PRS/LRT).
    \\
    \\Options:
    \\  -i, --input <file>        Input structure (.pdb, .cif, .mmcif, .bcif [+ .gz/.zst/.lz4])
    \\  --enm <kind>              Elastic network model: auto (default: pfanm <= 600 res,
    \\                            rtb > 600 res), pfanm, anm, rtb
    \\  --rtb-threshold <N>       Residue count threshold for --enm auto -> rtb (default: 600)
    \\  --modes <K>               Lowest non-trivial NMA modes to sample (default: 8)
    \\  --rmsd <A>                Target C-alpha excursion RMSD in A (default: 2.0)
    \\  --samples <N>             Total ensemble frames incl. apo frame 0 (default: 1 + 2*K)
    \\  --rank <mode>             Track ranking: hybrid (default: apo + cryptic), max,
    \\                            cryptic, allosteric (0.8*max + 0.2*norm_prs_eff)
    \\  --allosteric-min-dist <A> Min centroid distance for distal PRS couplings (default: 8.0)
    \\  --method <name>           Pocket detector: alpha_sphere (default), topofield, castp,
    \\                            ghecom, kvfinder, ligsite, pocketpicker, sitemap, autosite, qsitefinder
    \\  --scorer <name>           Scorer: auto (default -> calibrated/zscore), calibrated, fpocket,
    \\                            sitemap, autosite, topofield, geometric, druggability, energy
    \\  --device <dev>            NMA compute device: auto (default), metal, cuda, cpu
    \\  --threads <N>             Worker threads for ensemble pocket tracking (default: CPU count)
    \\  --grid-spacing <A>        Voxel spacing for --mrc-freq/--mrc-cryptic (default: 1.0)
    \\  --track <id>              1-based track ID for --export-* (default: 1)
    \\  --top <N>                 Max tracks in text summary (default: 10)
    \\  -o, --out, --output <p>   Write primary output to file (default: stdout)
    \\  --json                    Write full zpocket dyn JSON report
    \\  --jsonl                   Write newline-delimited JSON (one record per dynamic track)
    \\  --parquet <path>          Write Snappy-compressed Apache Parquet table of dynamic tracks
    \\  --mrc-freq <path>         Write 3D openness frequency map (.mrc or .dx)
    \\  --mrc-cryptic <path>      Write 3D cryptic opening gain map (.mrc or .dx)
    \\  --export-opened-cif <p>   Export exact NMA-opened all-atom mmCIF for selected track
    \\  --export-vina <path>      Write AutoDock Vina / GNINA box config for opened pocket (+4 A)
    \\  --export-boltz <path>     Write Boltz-2 pocket constraints YAML for opened pocket
    \\  -h, --help                Show this help message
    \\
;

fn writeDynVolumetricMap(
    allocator: Allocator,
    io: std.Io,
    path: []const u8,
    grid: zpocket.geom.voxel_grid.VoxelGrid,
    values: []const f32,
) !void {
    const f = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer f.close(io);
    var buf: [65536]u8 = undefined;
    var fw = f.writerStreaming(io, &buf);
    if (std.ascii.endsWithIgnoreCase(path, ".dx")) {
        try zpocket.io.volume_out.writeScalarGridDx(allocator, &fw.interface, grid.nx, grid.ny, grid.nz, grid.origin, grid.spacing, values);
    } else {
        try zpocket.io.volume_out.writeScalarGridMrc(
            allocator,
            &fw.interface,
            grid.nx,
            grid.ny,
            grid.nz,
            .{ @floatCast(grid.origin[0]), @floatCast(grid.origin[1]), @floatCast(grid.origin[2]) },
            @floatCast(grid.spacing),
            values,
        );
    }
    try fw.interface.flush();
}

fn cmdDynPocket(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer, errw: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var parquet_path: ?[]const u8 = null;
    var mrc_freq_path: ?[]const u8 = null;
    var mrc_cryptic_path: ?[]const u8 = null;
    var opened_cif_path: ?[]const u8 = null;
    var vina_path: ?[]const u8 = null;
    var boltz_path: ?[]const u8 = null;
    var emit_json = false;
    var emit_jsonl = false;
    var scorer_explicit = false;
    var samples_explicit = false;
    var top_k_opt: ?usize = null;
    var selected_track_id: u32 = 1;
    var n_threads: u32 = 0;

    var dp: zpocket.dyn.DynParams = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try out.writeAll(dynpocket_usage);
            return;
        } else if (std.mem.eql(u8, arg, "--dynamic")) {
            continue;
        } else if (std.mem.eql(u8, arg, "--input") or std.mem.eql(u8, arg, "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "--output")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--enm")) {
            const v = try argVal(args, &i);
            dp.ensemble.enm_kind = zpocket.dyn.EnmKind.fromString(v) orelse {
                try errw.print("error: unknown --enm '{s}' (expected auto, pfanm, anm, or rtb)\n", .{v});
                return error.InvalidEnm;
            };
        } else if (std.mem.eql(u8, arg, "--rtb-threshold")) {
            dp.ensemble.rtb_threshold = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (dp.ensemble.rtb_threshold == 0) return error.InvalidRtbThreshold;
        } else if (std.mem.eql(u8, arg, "--modes")) {
            dp.ensemble.n_modes = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (dp.ensemble.n_modes == 0) return error.InvalidModes;
        } else if (std.mem.eql(u8, arg, "--rmsd")) {
            dp.ensemble.rmsd = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--samples")) {
            dp.ensemble.n_samples = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (dp.ensemble.n_samples == 0) return error.InvalidSamples;
            samples_explicit = true;
        } else if (std.mem.eql(u8, arg, "--rank")) {
            const v = try argVal(args, &i);
            dp.score.rank_mode = zpocket.dyn.TrackRankMode.fromString(v) orelse {
                try errw.print("error: unknown --rank '{s}' (expected hybrid, max, cryptic, or allosteric)\n", .{v});
                return error.InvalidRankMode;
            };
        } else if (std.mem.eql(u8, arg, "--allosteric-min-dist")) {
            dp.score.allosteric_min_dist = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--method")) {
            const v = try argVal(args, &i);
            dp.pipeline.detector = zpocket.model.DetectorKind.fromString(v) orelse {
                try errw.print("error: unknown --method '{s}'\n", .{v});
                return error.InvalidMethod;
            };
            if (!scorer_explicit) dp.pipeline.scorer = zpocket.model.params.defaultScorerForDetector(dp.pipeline.detector);
        } else if (std.mem.eql(u8, arg, "--scorer")) {
            const v = try argVal(args, &i);
            if (zpocket.cli.isAutoScorer(v)) {
                scorer_explicit = false;
                dp.pipeline.scorer = zpocket.model.params.defaultScorerForDetector(dp.pipeline.detector);
            } else {
                dp.pipeline.scorer = zpocket.model.ScorerKind.fromString(v) orelse {
                    try errw.print("error: unknown --scorer '{s}'\n", .{v});
                    return error.InvalidScorer;
                };
                scorer_explicit = true;
            }
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try argVal(args, &i);
            dp.ensemble.device = zpocket.dyn.DeviceKind.parse(v) orelse {
                try errw.print("error: unknown --device '{s}' (expected auto, metal, cuda, or cpu)\n", .{v});
                return error.InvalidDevice;
            };
        } else if (std.mem.eql(u8, arg, "--threads")) {
            n_threads = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (n_threads == 0) return error.InvalidThreads;
        } else if (std.mem.eql(u8, arg, "--grid-spacing")) {
            dp.track.volume_grid_spacing = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--track")) {
            selected_track_id = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (selected_track_id == 0) return error.InvalidTrackId;
        } else if (std.mem.eql(u8, arg, "--top")) {
            top_k_opt = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            emit_jsonl = false;
        } else if (std.mem.eql(u8, arg, "--jsonl")) {
            emit_jsonl = true;
            emit_json = false;
        } else if (std.mem.eql(u8, arg, "--parquet")) {
            parquet_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--mrc-freq")) {
            mrc_freq_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--mrc-cryptic")) {
            mrc_cryptic_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-opened-cif")) {
            opened_cif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-vina")) {
            vina_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-boltz")) {
            boltz_path = try argVal(args, &i);
        } else if (arg.len > 0 and arg[0] == '-') {
            try errw.print("error: unknown dynpocket option '{s}'\n", .{arg});
            return error.UnknownOption;
        } else if (input == null) {
            input = arg;
        } else {
            try errw.print("error: unexpected positional argument '{s}'\n", .{arg});
            return error.UnexpectedArgument;
        }
    }

    const in_path = input orelse return error.MissingInput;
    if (!scorer_explicit) {
        dp.pipeline.scorer = zpocket.model.params.defaultScorerForDetector(dp.pipeline.detector);
    }
    if (!samples_explicit) {
        dp.ensemble.n_samples = 1 + 2 * dp.ensemble.n_modes;
    }
    dp.track.n_threads = if (n_threads == 0) @intCast(std.Thread.getCpuCount() catch 1) else n_threads;
    dp.track.compute_volume_maps = (mrc_freq_path != null or mrc_cryptic_path != null);
    try dp.validate();

    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    var views = try zbiokit.pocket_view.PocketViews.fromStructure(allocator, &s, .{});
    defer views.deinit();

    var res = try zpocket.dyn.runDyn(allocator, views.detectionView(), dp);
    defer res.deinit();
    const entry_id = zpocket.io.loader.extractEntryId(in_path);

    // 1. Primary output (--json, --jsonl, or human-readable summary).
    {
        var out_file: ?std.Io.File = null;
        defer if (out_file) |f| f.close(io);
        if (out_path) |op| out_file = try std.Io.Dir.cwd().createFile(io, op, .{});
        var file_buf: [65536]u8 = undefined;
        var fw = if (out_file) |f| f.writerStreaming(io, &file_buf) else undefined;
        const w: *std.Io.Writer = if (out_file != null) &fw.interface else out;

        if (emit_json) {
            try zpocket.apps.dyn.writeDynJson(w, entry_id, &res, dp);
        } else if (emit_jsonl) {
            try zpocket.apps.dyn.writeDynJsonl(w, entry_id, &res);
        } else {
            const show = @min(top_k_opt orelse 10, res.tracks().len);
            try w.print("zpocket dyn ({s}/{s}/{s}/{s}, frames={d}, device={s}): tracked {d} dynamic pocket(s)\n", .{
                res.ensemble.enm_kind.name(),
                res.scored.rank_mode.name(),
                dp.pipeline.detector.name(),
                dp.pipeline.scorer.name(),
                res.ensemble.frames.len,
                res.ensemble.device_used.name(),
                res.tracks().len,
            });
            for (res.tracks()[0..show]) |t| {
                try w.print(
                    "  #{d}: hybrid={d:.3} cryptic={d:.3} allo={d:.3} score={d:.3}->{d:.3} vol={d:.1}->{d:.1} A^3 p_open={d:.2} prs_eff={d:.3} distal={d}\n",
                    .{
                        t.id,
                        t.hybrid_score,
                        t.cryptic_score,
                        t.allosteric_score,
                        t.score_apo,
                        t.score_max,
                        t.vol_apo,
                        t.vol_max,
                        t.boltzmann_p_open,
                        t.allosteric_effectiveness,
                        t.allosteric_couplings.len,
                    },
                );
            }
        }
        if (out_file != null) try w.flush();
    }

    // 2. Optional Parquet table.
    if (parquet_path) |pp| {
        const f = try std.Io.Dir.cwd().createFile(io, pp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.apps.dyn.writeDynParquet(allocator, &fw.interface, entry_id, res.tracks());
        try fw.interface.flush();
    }

    // 3. Optional 3D openness frequency & cryptic gain volumetric maps (.mrc / .dx).
    if (res.tracking.volume_maps) |vm| {
        if (mrc_freq_path) |fp| {
            try writeDynVolumetricMap(allocator, io, fp, vm.grid, vm.openness_freq);
        }
        if (mrc_cryptic_path) |cp| {
            try writeDynVolumetricMap(allocator, io, cp, vm.grid, vm.cryptic_gain);
        }
    }

    // 4. Optional opened-conformation mmCIF, Vina box, and Boltz-2 YAML exports.
    const want_track_export = opened_cif_path != null or vina_path != null or boltz_path != null;
    if (want_track_export and res.tracks().len > 0) {
        const track_idx: usize = @min(@as(usize, selected_track_id - 1), res.tracks().len - 1);
        const sel_track = res.tracks()[track_idx];
        const sel_pocket = res.bestPocketCandidate(track_idx);
        const sel_frame = res.bestOpenedFrame(track_idx);

        if (opened_cif_path) |ocp| {
            const f = try std.Io.Dir.cwd().createFile(io, ocp, .{});
            defer f.close(io);
            var buf: [65536]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.apps.dyn.writeOpenedMmcif(&fw.interface, entry_id, views.detectionView(), sel_frame, sel_track);
            try fw.interface.flush();
        }
        if (vina_path) |vp| {
            const f = try std.Io.Dir.cwd().createFile(io, vp, .{});
            defer f.close(io);
            var buf: [4096]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            var pk_copy = sel_pocket;
            pk_copy.id = sel_track.id;
            try zpocket.io.adapters.writeVinaBox(&fw.interface, pk_copy, 4.0);
            try fw.interface.flush();
        }
        if (boltz_path) |bp| {
            const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
            defer f.close(io);
            var buf: [16384]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            var pk_copy = sel_pocket;
            pk_copy.id = sel_track.id;
            pk_copy.score = sel_track.score_max;
            try zpocket.io.adapters.writeBoltzPocketYaml(&fw.interface, pk_copy, "L");
            try fw.interface.flush();
        }
    }
}

const inflate_usage =
    \\Usage: zbiokit inflate --input <file> [options]
    \\       zbiokit pocket --inflate --input <file> [options]
    \\
    \\  ProbeInflate: Single-Shot Directed-LRT + Mechanics + Zero-MD Top8000
    \\  Side-Chain Rotamer Gate Cryptic Pocket Engine
    \\  (zero-copy StructureView -> zpocket.inflate + znma.mechanics).
    \\
    \\Options:
    \\  -i, --input <file>        Input structure (.pdb, .cif, .mmcif, .bcif [+ .gz/.zst/.lz4])
    \\  --enm <kind>              Elastic network model: auto (default: pfanm <= 600 res,
    \\                            rtb > 600 res), pfanm, anm, rtb
    \\  --rtb-threshold <N>       Residue count threshold for --enm auto -> rtb (default: 600)
    \\  --modes <K>               Lowest non-trivial modes for Leverage/DPA (default: 10)
    \\  --target-dr <A>           Target Directed-LRT radial opening in A (default: 1.5)
    \\  --ablation <mode>         Ablation mode: full (default), seeds, lrt, mechanics, rotamer
    \\  --leverage-weight <w>     Binding leverage mode weighting: thermal (default) or unit
    \\  --max-inflate-loci <N>    Top pre-ranked loci for single-shot physical inflation (default: 32)
    \\  --device <dev>            NMA compute device: auto (default), metal, cuda, cpu
    \\  --threads <N>             Worker threads for parallel locus inflation (default: CPU count)
    \\  --grid-spacing <A>        Voxel spacing for --mrc-inflate (default: 1.0)
    \\  --site <id>               1-based site ID for --export-vina/--export-boltz (default: 1)
    \\  --top <N>                 Max sites in text summary (default: 10)
    \\  -o, --out, --output <p>   Write primary output to file (default: stdout)
    \\  --json                    Write full zpocket inflate JSON report
    \\  --jsonl                   Write newline-delimited JSON (one record per site)
    \\  --parquet <path>          Write Snappy-compressed Apache Parquet table of ranked sites
    \\  --mrc-inflate <path>      Write 3D volumetric inflate_score density map (.mrc or .dx)
    \\  --export-opened-cif <p>   Export exact single-shot LRT+Rotamer opened mmCIF (top site)
    \\  --export-vina <path>      Write AutoDock Vina / GNINA box config (+4 A padding)
    \\  --export-boltz <path>     Write Boltz-2 pocket constraints YAML
    \\  -h, --help                Show this help message
    \\
;

fn cmdInflate(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer, errw: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var parquet_path: ?[]const u8 = null;
    var mrc_inflate_path: ?[]const u8 = null;
    var opened_cif_path: ?[]const u8 = null;
    var vina_path: ?[]const u8 = null;
    var boltz_path: ?[]const u8 = null;
    var emit_json = false;
    var emit_jsonl = false;
    var top_k_opt: ?usize = null;
    var selected_site_id: u32 = 1;
    var n_threads: u32 = 0;

    var ip: zpocket.inflate.InflateParams = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try out.writeAll(inflate_usage);
            return;
        } else if (std.mem.eql(u8, arg, "--inflate")) {
            continue;
        } else if (std.mem.eql(u8, arg, "--input") or std.mem.eql(u8, arg, "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "--output")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--enm")) {
            const v = try argVal(args, &i);
            ip.enm_kind = zpocket.inflate.EnmKind.fromString(v) orelse {
                try errw.print("error: unknown --enm '{s}' (expected auto, pfanm, anm, or rtb)\n", .{v});
                return error.InvalidEnm;
            };
        } else if (std.mem.eql(u8, arg, "--rtb-threshold")) {
            ip.rtb_threshold = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (ip.rtb_threshold == 0) return error.InvalidRtbThreshold;
        } else if (std.mem.eql(u8, arg, "--modes")) {
            ip.n_modes = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (ip.n_modes == 0) return error.InvalidModes;
        } else if (std.mem.eql(u8, arg, "--target-dr")) {
            ip.target_dr = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--ablation")) {
            const v = try argVal(args, &i);
            ip.ablation = zpocket.inflate.AblationMode.fromString(v) orelse {
                try errw.print("error: unknown --ablation '{s}' (expected full, seeds, lrt, mechanics, or rotamer)\n", .{v});
                return error.InvalidAblation;
            };
        } else if (std.mem.eql(u8, arg, "--leverage-weight")) {
            const v = try argVal(args, &i);
            ip.leverage_weight = zpocket.inflate.LeverageWeighting.parse(v) orelse {
                try errw.print("error: unknown --leverage-weight '{s}' (expected thermal or unit)\n", .{v});
                return error.InvalidLeverageWeight;
            };
        } else if (std.mem.eql(u8, arg, "--max-inflate-loci")) {
            ip.top_inflate_loci = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try argVal(args, &i);
            ip.device = zpocket.inflate.DeviceKind.parse(v) orelse {
                try errw.print("error: unknown --device '{s}' (expected auto, metal, cuda, or cpu)\n", .{v});
                return error.InvalidDevice;
            };
        } else if (std.mem.eql(u8, arg, "--threads")) {
            n_threads = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (n_threads == 0) return error.InvalidThreads;
        } else if (std.mem.eql(u8, arg, "--grid-spacing")) {
            ip.volume_grid_spacing = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--site")) {
            selected_site_id = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (selected_site_id == 0) return error.InvalidSiteId;
        } else if (std.mem.eql(u8, arg, "--top")) {
            top_k_opt = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--json")) {
            emit_json = true;
            emit_jsonl = false;
        } else if (std.mem.eql(u8, arg, "--jsonl")) {
            emit_jsonl = true;
            emit_json = false;
        } else if (std.mem.eql(u8, arg, "--parquet")) {
            parquet_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--mrc-inflate")) {
            mrc_inflate_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-opened-cif")) {
            opened_cif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-vina")) {
            vina_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-boltz")) {
            boltz_path = try argVal(args, &i);
        } else if (arg.len > 0 and arg[0] == '-') {
            try errw.print("error: unknown inflate option '{s}'\n", .{arg});
            return error.UnknownOption;
        } else if (input == null) {
            input = arg;
        } else {
            try errw.print("error: unexpected positional argument '{s}'\n", .{arg});
            return error.UnexpectedArgument;
        }
    }

    const in_path = input orelse return error.MissingInput;
    ip.n_threads = if (n_threads == 0) @intCast(std.Thread.getCpuCount() catch 1) else n_threads;
    ip.compute_volume_map = (mrc_inflate_path != null);
    ip.compute_opened_conformation = (opened_cif_path != null);
    try ip.validate();

    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    var views = try zbiokit.pocket_view.PocketViews.fromStructure(allocator, &s, .{});
    defer views.deinit();

    var res = try zpocket.inflate.runInflate(allocator, views.detectionView(), ip);
    defer res.deinit();
    const entry_id = zpocket.io.loader.extractEntryId(in_path);

    // 1. Primary output (--json, --jsonl, or human-readable summary).
    {
        var out_file: ?std.Io.File = null;
        defer if (out_file) |f| f.close(io);
        if (out_path) |op| out_file = try std.Io.Dir.cwd().createFile(io, op, .{});
        var file_buf: [65536]u8 = undefined;
        var fw = if (out_file) |f| f.writerStreaming(io, &file_buf) else undefined;
        const w: *std.Io.Writer = if (out_file != null) &fw.interface else out;

        if (emit_json) {
            try zpocket.apps.inflate.writeInflateJson(w, entry_id, &res, ip);
        } else if (emit_jsonl) {
            try zpocket.apps.inflate.writeInflateJsonl(w, entry_id, &res);
        } else {
            const show = @min(top_k_opt orelse 10, res.sites.len);
            try w.print("zpocket inflate ({s}/{s}/{s}, res={d}, modes={d}, device={s}): ranked {d} site(s)\n", .{
                res.enm_kind.name(),
                res.ablation.name(),
                res.leverage_weight.name(),
                res.n_residues,
                res.n_modes_solved,
                res.device_used.name(),
                res.sites.len,
            });
            for (res.sites[0..show]) |st| {
                try w.print(
                    "  #{d}: inflate={d:.3} lrt={d:.3} lev={d:.3} dpa={d:.3} rot={d:.3} hydro={d:.3} dv={d:.1} A^3 gates={d} res={d}\n",
                    .{
                        st.id,
                        st.inflate_score,
                        st.lrt_score,
                        st.leverage_score,
                        st.dpa_score,
                        st.rotamer_score,
                        st.hydro_gain_score,
                        st.dv_total,
                        st.rotamer_patch.n_moves,
                        st.lining_residues.len,
                    },
                );
            }
        }
        if (out_file != null) try w.flush();
    }

    // 2. Optional Parquet table.
    if (parquet_path) |pp| {
        const f = try std.Io.Dir.cwd().createFile(io, pp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.apps.inflate.writeInflateParquet(allocator, &fw.interface, entry_id, res.sites);
        try fw.interface.flush();
    }

    // 3. Optional 3D volumetric `--mrc-inflate` density map (.mrc or .dx).
    if (res.volume_map) |vm| {
        if (mrc_inflate_path) |mp| {
            try writeDynVolumetricMap(allocator, io, mp, vm.grid, vm.inflate_density);
        }
    }

    // 4. Optional opened-conformation mmCIF, Vina box, and Boltz-2 YAML exports.
    if (res.sites.len > 0) {
        if (opened_cif_path) |ocp| {
            if (res.top_opened) |*op| {
                const f = try std.Io.Dir.cwd().createFile(io, ocp, .{});
                defer f.close(io);
                var buf: [65536]u8 = undefined;
                var fw = f.writerStreaming(io, &buf);
                try zpocket.apps.inflate.writeOpenedInflateMmcif(&fw.interface, entry_id, views.detectionView(), op, res.sites[0]);
                try fw.interface.flush();
            }
        }
        const site_idx: usize = @min(@as(usize, selected_site_id - 1), res.sites.len - 1);
        const sel_site = &res.sites[site_idx];
        const pk = sel_site.toPocketCandidate();
        if (vina_path) |vp| {
            const f = try std.Io.Dir.cwd().createFile(io, vp, .{});
            defer f.close(io);
            var buf: [4096]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeVinaBox(&fw.interface, pk, 4.0);
            try fw.interface.flush();
        }
        if (boltz_path) |bp| {
            const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
            defer f.close(io);
            var buf: [16384]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeBoltzPocketYaml(&fw.interface, pk, "L");
            try fw.interface.flush();
        }
    }
}

const sasrank_usage =
    \\Usage: zbiokit sasrank <structure> [options]
    \\       zbiokit sasrank --input <file> [options]
    \\
    \\  SASRank: Pure-Zig Segmentation-Free SAS-Point + Flat-Array GBDT (+ Optional
    \\  Verified Physics) Pocket & Cryptic-Site Engine
    \\  (zero-copy StructureView -> zpocket.sasrank).
    \\
    \\Options:
    \\  -i, --input <file>        Input structure (.pdb, .cif, .mmcif, .bcif [+ .gz/.zst/.lz4])
    \\  --profile <name>          Embedded model: ligand (default), cryptic, cryptic-static, cryptic-physics
    \\  --physics                 Enable 6 verified ENM/PRS/MSF/Top8000 rotamer physics channels
    \\  --no-physics              Force static 34-feature mode (physics channels zeroed)
    \\  --model <path.json>       Load runtime GBDT JSON model (zpocket_gbdt_v1 or LightGBM dump)
    \\  --point-threshold <f64>   Min SAS-point probability for clustering (default: model / 0.35)
    \\  --cluster-dist <A>        Single-linkage clustering distance in A (default: 3.0)
    \\  --min-points <N>          Min positive SAS points per pocket cluster (default: 3)
    \\  --points-per-atom <N>     Fibonacci sphere samples per heavy atom (default: 24)
    \\  --lining-dist <A>         Lining heavy-atom cutoff from cluster points in A (default: 4.0)
    \\  --no-descriptors          Skip unified pocket descriptors & NRDLD zdrug
    \\  --enm <kind>              ENM for --physics: auto (default), pfanm, anm, rtb
    \\  --device <dev>            NMA device for --physics: auto (default), metal, cuda, cpu
    \\  --top <N>                 Max pockets in table summary (default: 10) / MVSJ export (default: 5)
    \\  --threads <N>             Worker threads (default: CPU count)
    \\  --format <fmt>            Primary output format: table (default), json, jsonl, csv
    \\  -o, --out, --output <p>   Write primary output to file (default: stdout)
    \\  --json                    Alias for --format json
    \\  --jsonl                   Alias for --format jsonl
    \\  --csv <path>              Write pocket summary CSV table
    \\  --parquet <path>          Write Snappy-compressed Apache Parquet table
    \\  --out-cif, --cif <path>   Write clean mmCIF site annotations (_zpocket_site/_residue/_point)
    \\  --bcif <path>             Write BinaryCIF 0.3.0 site annotations
    \\  --export-vina <path>      Write AutoDock Vina / GNINA box config for top pocket (+4 A padding)
    \\  --export-boltz <path>     Write Boltz-2 pocket constraints YAML for top pocket
    \\  --export-mvsj <path>      Write MolViewSpec JSON (.mvsj) for Mol* visualization
    \\  -h, --help                Show this help message
    \\
;

const SasRankFormat = enum { table, json, jsonl, csv };

fn cmdSasRank(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer, errw: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var model_path: ?[]const u8 = null;
    var csv_path: ?[]const u8 = null;
    var parquet_path: ?[]const u8 = null;
    var cif_path: ?[]const u8 = null;
    var bcif_path: ?[]const u8 = null;
    var vina_path: ?[]const u8 = null;
    var boltz_path: ?[]const u8 = null;
    var mvsj_path: ?[]const u8 = null;
    var fmt: SasRankFormat = .table;
    var fmt_explicit = false;
    var top_k_opt: ?usize = null;
    var n_threads: u32 = 0;
    var physics_explicit = false;

    var rp: zpocket.sasrank.RunParams = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (std.mem.eql(u8, arg, "-h") or std.mem.eql(u8, arg, "--help")) {
            try out.writeAll(sasrank_usage);
            return;
        } else if (std.mem.eql(u8, arg, "--input") or std.mem.eql(u8, arg, "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "-o") or std.mem.eql(u8, arg, "--out") or std.mem.eql(u8, arg, "--output")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--profile")) {
            const v = try argVal(args, &i);
            if (std.ascii.eqlIgnoreCase(v, "cryptic-static") or std.ascii.eqlIgnoreCase(v, "cryptic_static")) {
                rp.profile = .cryptic;
                if (!physics_explicit) rp.enable_physics = false;
            } else if (std.ascii.eqlIgnoreCase(v, "cryptic-physics") or std.ascii.eqlIgnoreCase(v, "cryptic_physics")) {
                rp.profile = .cryptic;
                rp.enable_physics = true;
                physics_explicit = true;
            } else {
                rp.profile = zpocket.sasrank.Profile.fromString(v) orelse {
                    try errw.print("error: unknown --profile '{s}' (expected ligand, cryptic, cryptic-static, or cryptic-physics)\n", .{v});
                    return error.InvalidProfile;
                };
            }
        } else if (std.mem.eql(u8, arg, "--physics")) {
            rp.enable_physics = true;
            physics_explicit = true;
        } else if (std.mem.eql(u8, arg, "--no-physics")) {
            rp.enable_physics = false;
            physics_explicit = true;
        } else if (std.mem.eql(u8, arg, "--model")) {
            model_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--point-threshold")) {
            rp.point_threshold = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--cluster-dist")) {
            rp.cluster_distance = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--min-points")) {
            rp.min_cluster_points = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (rp.min_cluster_points == 0) return error.InvalidMinPoints;
        } else if (std.mem.eql(u8, arg, "--points-per-atom")) {
            rp.points_per_atom = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (rp.points_per_atom == 0) return error.InvalidPointsPerAtom;
        } else if (std.mem.eql(u8, arg, "--lining-dist")) {
            rp.lining_distance = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, arg, "--no-descriptors")) {
            rp.compute_descriptors = false;
        } else if (std.mem.eql(u8, arg, "--enm")) {
            const v = try argVal(args, &i);
            rp.enm_kind = zpocket.inflate.EnmKind.fromString(v) orelse {
                try errw.print("error: unknown --enm '{s}' (expected auto, pfanm, anm, or rtb)\n", .{v});
                return error.InvalidEnm;
            };
        } else if (std.mem.eql(u8, arg, "--device")) {
            const v = try argVal(args, &i);
            rp.device = zpocket.inflate.DeviceKind.parse(v) orelse {
                try errw.print("error: unknown --device '{s}' (expected auto, metal, cuda, or cpu)\n", .{v});
                return error.InvalidDevice;
            };
        } else if (std.mem.eql(u8, arg, "--top")) {
            top_k_opt = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, arg, "--threads")) {
            n_threads = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
            if (n_threads == 0) return error.InvalidThreads;
        } else if (std.mem.eql(u8, arg, "--format")) {
            const v = try argVal(args, &i);
            if (std.ascii.eqlIgnoreCase(v, "table")) {
                fmt = .table;
            } else if (std.ascii.eqlIgnoreCase(v, "json")) {
                fmt = .json;
            } else if (std.ascii.eqlIgnoreCase(v, "jsonl")) {
                fmt = .jsonl;
            } else if (std.ascii.eqlIgnoreCase(v, "csv")) {
                fmt = .csv;
            } else {
                try errw.print("error: unknown --format '{s}' (expected table, json, jsonl, or csv)\n", .{v});
                return error.InvalidFormat;
            }
            fmt_explicit = true;
        } else if (std.mem.eql(u8, arg, "--json")) {
            fmt = .json;
            fmt_explicit = true;
        } else if (std.mem.eql(u8, arg, "--jsonl")) {
            fmt = .jsonl;
            fmt_explicit = true;
        } else if (std.mem.eql(u8, arg, "--csv")) {
            csv_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--parquet")) {
            parquet_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--out-cif") or std.mem.eql(u8, arg, "--cif")) {
            cif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--bcif")) {
            bcif_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-vina")) {
            vina_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-boltz")) {
            boltz_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, arg, "--export-mvsj")) {
            mvsj_path = try argVal(args, &i);
        } else if (arg.len > 0 and arg[0] == '-') {
            try errw.print("error: unknown sasrank option '{s}'\n", .{arg});
            return error.UnknownOption;
        } else if (input == null) {
            input = arg;
        } else {
            try errw.print("error: unexpected positional argument '{s}'\n", .{arg});
            return error.UnexpectedArgument;
        }
    }

    const in_path = input orelse return error.MissingInput;
    rp.n_threads = if (n_threads == 0) @intCast(std.Thread.getCpuCount() catch 1) else n_threads;

    var owned_model: ?zpocket.sasrank.gbdt.OwnedModel = null;
    defer if (owned_model) |*om| om.deinit();
    if (model_path) |mp| {
        owned_model = try zpocket.sasrank.gbdt.loadJsonFile(allocator, io, mp);
        rp.external_model = owned_model.?.view();
        if (!physics_explicit and owned_model.?.use_physics) {
            rp.enable_physics = true;
        }
    }

    try rp.validate();

    if (!fmt_explicit) {
        if (out_path) |op| {
            if (std.ascii.endsWithIgnoreCase(op, ".json")) {
                fmt = .json;
            } else if (std.ascii.endsWithIgnoreCase(op, ".jsonl")) {
                fmt = .jsonl;
            } else if (std.ascii.endsWithIgnoreCase(op, ".csv")) {
                fmt = .csv;
            }
        }
    }

    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    var views = try zbiokit.pocket_view.PocketViews.fromStructure(allocator, &s, .{});
    defer views.deinit();

    var res = try zpocket.sasrank.runSasRank(allocator, views.detectionView(), views.sasaView(), rp);
    defer res.deinit();
    const entry_id = zpocket.io.loader.extractEntryId(in_path);
    const det_view = res.asDetectionResult();

    // 1. Primary output (table, json, jsonl, or csv to stdout or -o/--out).
    {
        var out_file: ?std.Io.File = null;
        defer if (out_file) |f| f.close(io);
        if (out_path) |op| out_file = try std.Io.Dir.cwd().createFile(io, op, .{});
        var file_buf: [65536]u8 = undefined;
        var fw = if (out_file) |f| f.writerStreaming(io, &file_buf) else undefined;
        const w: *std.Io.Writer = if (out_file != null) &fw.interface else out;

        switch (fmt) {
            .json => try zpocket.apps.sasrank.writeSasRankJson(w, entry_id, &res),
            .jsonl => try zpocket.apps.sasrank.writeSasRankJsonl(w, entry_id, &res),
            .csv => {
                try zpocket.io.table.writeCsvHeader(w);
                for (res.pockets) |p| {
                    try zpocket.io.table.writeCsvRow(w, zpocket.io.table.rowFromPocket(entry_id, 0, p, "sasrank"));
                }
            },
            .table => {
                const show = @min(top_k_opt orelse 10, res.pockets.len);
                try w.print("zpocket sasrank ({s}, model={s}, physics={s}, sas_pts={d}, pos_pts={d}): ranked {d} pocket(s)\n", .{
                    res.profile.name(),
                    res.model_name,
                    if (res.physics_enabled) "on" else "off",
                    res.n_sas_points,
                    res.n_positive_points,
                    res.pockets.len,
                });
                for (res.pockets[0..show], res.cluster_stats[0..show], 0..) |p, st, idx| {
                    const vol: f64 = if (p.descriptors) |d| d.volume else 0.0;
                    const rank: usize = if (p.id > 0) p.id else idx + 1;
                    try w.print(
                        "  #{d}: score={d:.3} mean_p={d:.3} max_p={d:.3} pts={d} drug_score={d:.3} vol={d:.1} A^3 res={d}\n",
                        .{ rank, p.score, st.mean_prob, st.max_prob, st.n_points, p.drug_score, vol, p.lining_residues.len },
                    );
                }
            },
        }
        if (out_file != null) try w.flush();
    }

    // 2. Optional secondary exports (CSV, Parquet, mmCIF, BinaryCIF, Vina, Boltz-2, MolViewSpec).
    if (csv_path) |cp| {
        const f = try std.Io.Dir.cwd().createFile(io, cp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.table.writeCsvHeader(&fw.interface);
        for (res.pockets) |p| {
            try zpocket.io.table.writeCsvRow(&fw.interface, zpocket.io.table.rowFromPocket(entry_id, 0, p, "sasrank"));
        }
        try fw.interface.flush();
    }
    if (parquet_path) |pp| {
        const f = try std.Io.Dir.cwd().createFile(io, pp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.apps.sasrank.writeSasRankParquet(allocator, &fw.interface, entry_id, &res);
        try fw.interface.flush();
    }
    if (cif_path) |cp| {
        const f = try std.Io.Dir.cwd().createFile(io, cp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.struct_out.writeMmcif(&fw.interface, entry_id, &det_view);
        try fw.interface.flush();
    }
    if (bcif_path) |bp| {
        const bcif_bytes = try zpocket.io.struct_out.encodeBcif(allocator, entry_id, &det_view);
        defer allocator.free(bcif_bytes);
        const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try fw.interface.writeAll(bcif_bytes);
        try fw.interface.flush();
    }
    if (vina_path) |vp| {
        if (res.pockets.len > 0) {
            const f = try std.Io.Dir.cwd().createFile(io, vp, .{});
            defer f.close(io);
            var buf: [4096]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeVinaBox(&fw.interface, res.pockets[0], 4.0);
            try fw.interface.flush();
        }
    }
    if (boltz_path) |bp| {
        if (res.pockets.len > 0) {
            const f = try std.Io.Dir.cwd().createFile(io, bp, .{});
            defer f.close(io);
            var buf: [16384]u8 = undefined;
            var fw = f.writerStreaming(io, &buf);
            try zpocket.io.adapters.writeBoltzPocketYaml(&fw.interface, res.pockets[0], "L");
            try fw.interface.flush();
        }
    }
    if (mvsj_path) |mp| {
        const f = try std.Io.Dir.cwd().createFile(io, mp, .{});
        defer f.close(io);
        var buf: [65536]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try zpocket.io.adapters.writeMolViewSpec(&fw.interface, in_path, mvsjFormatForPath(in_path), res.pockets, top_k_opt orelse 5);
        try fw.interface.flush();
    }
}

fn cmdPocketProfile(
    allocator: Allocator,
    io: std.Io,
    environ: *const std.process.Environ.Map,
    args: []const []const u8,
    out: *std.Io.Writer,
    errw: *std.Io.Writer,
) !void {
    const pp = zbiokit.pocket_profile;
    var input: ?[]const u8 = null;
    var batch_path: ?[]const u8 = null;
    var ligand_file: ?[]const u8 = null;
    var ligand_chain: ?[]const u8 = null;
    var ligand_resseq: ?i32 = null;
    var ligand_asym: ?[]const u8 = null;
    var ligand_comp: ?[]const u8 = null;
    var model_num: ?i32 = null;
    var residues_str: ?[]const u8 = null;
    var pocket_id_opt: ?[]const u8 = null;
    var pocket_class_opt: ?[]const u8 = null;

    var mode_explicit = false;
    var opts: pp.ProfileOptions = .{};
    var weights_dir_opt: ?[]const u8 = null;
    var all_axes = false;

    var format: pp.OutputFormat = .json;
    var out_path: ?[]const u8 = null;
    var csv_path: ?[]const u8 = null;
    var parquet_path: ?[]const u8 = null;
    var fgw_cloud_path: ?[]const u8 = null;
    var fgw_dir_path: ?[]const u8 = null;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try out.writeAll(
                \\Usage:
                \\  zbiokit pocket-profile <structure> [options]
                \\  zbiokit pocket-profile --batch <manifest.jsonl> [options]
                \\
                \\Single-parse 3-layer (Pocket / Interaction / Ligand) multi-physics pocket profiling engine.
                \\
                \\Target & Mode Options:
                \\  --mode denovo|ligand|residues|both   Profiling mode (auto-inferred from inputs)
                \\  --cutoff <A>                         Primary ligand lining cutoff (default: 4.5)
                \\  --cutoff2 <A>                        Optional secondary lining cutoff (e.g. 6.0)
                \\  --cutoffs <c1,c2>                    Dual ligand lining cutoffs (e.g. 4.5,6.0)
                \\  --local-shell <A>                    Complete-residue local-shell radius (default: 0 = full;
                \\                                       e.g. 25.0 runs local axes on 25 A shell + uncut-complex NMA)
                \\  --ligand-file <cif|pdb|sdf>          External ligand coordinates file
                \\  --ligand-chain <C> --ligand-resseq <N>  In-complex ligand selection by chain + resseq
                \\  --ligand-asym <ID> [--ligand-comp <C>]  In-complex ligand selection by label_asym_id (+ comp_id)
                \\  --model <N>                          Select specific conformer model number (default: first)
                \\  --residues <A:42,A:45,...>           Explicit lining residue specification
                \\  --method <detector>                  De-novo detector (default: alpha_sphere)
                \\  --top <N>                            Max de-novo pockets to profile (default: 5)
                \\  --batch <manifest.jsonl>             LPT parallel batch profiling (Atlas & catalog events.jsonl)
                \\  --pocket-id <id> --pocket-class <c>  Metadata tags for single-structure runs
                \\
                \\Physics Axis & Layer Options:
                \\  --with-nma                           Axis 5: ENM mechanics/PRS/MSF (raw + Z-score + rank; uncut)
                \\  --with-gbsa                          Axis 4: OBC2 Born radii & polar desolvation strain
                \\  --with-pka                           Axis 4: PROPKA 3.5.1 |ΔpKa| (requires -Dpropka=true)
                \\  --with-surf                          Axis 3: zsurf SES convex/toroidal/reentrant fractions
                \\  --with-3di [--3di-weights <dir>]     Axis 7: Foldseek 3Di entropy & 20-state histogram
                \\  --with-sasrank | --no-sasrank        Axis 6: SASRank ligand/cryptic scores (default: on)
                \\  --sasrank-physics                    Enable 6 physics channels in SASRank features
                \\  --with-inflate                       Axis 6: ProbeInflate LRT/rotamer-gate gain
                \\  --with-interaction                   Layer 2: Complex BSA, non-covalent contacts, ternary PPI
                \\  --with-ligand                        Layer 3: Bound ligand zchem descriptors & 3D shape (NPR)
                \\  --no-topo | --no-tunnels             Disable Axis 2 discrete-flow / Voronoi tunnels
                \\  --all-axes                           Enable all available pocket axes + interaction + ligand layers
                \\  --device auto|metal|cuda|cpu         Compute device for zgbsa and znma
                \\  --threads <N>                        Worker threads (bit-identical determinism)
                \\
                \\Output & FGW Cloud Export:
                \\  --format json|jsonl|csv|parquet      Primary output format (default: json)
                \\  --json | --jsonl                     Shorthand format selectors
                \\  --out <path>                         Write primary output to file
                \\  --csv <path> --parquet <path>        Additional tabular / Snappy Parquet outputs
                \\  --export-fgw-cloud <path.csv|.jsonl> Export boundary-free SAS point cloud for zot fgw
                \\  --export-fgw-dir <dir>               Export per-pocket <pocket_id>.csv in batch mode
                \\  --fgw-max-points <N>                 Max SAS points per FGW cloud (default: 128)
                \\
            );
            return;
        } else if (std.mem.eql(u8, a, "--input") or std.mem.eql(u8, a, "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--batch")) {
            batch_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--mode")) {
            const v = try argVal(args, &i);
            opts.mode = pp.Mode.parse(v) orelse {
                try errw.print("Unknown --mode: {s} (expected denovo|ligand|residues|both)\n", .{v});
                return error.InvalidArgument;
            };
            mode_explicit = true;
        } else if (std.mem.eql(u8, a, "--cutoff")) {
            opts.cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, a, "--cutoff2")) {
            opts.secondary_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, a, "--cutoffs")) {
            const v = try argVal(args, &i);
            var it = std.mem.tokenizeScalar(u8, v, ',');
            if (it.next()) |c1| opts.cutoff = try std.fmt.parseFloat(f64, c1);
            if (it.next()) |c2| opts.secondary_cutoff = try std.fmt.parseFloat(f64, c2);
        } else if (std.mem.eql(u8, a, "--method")) {
            const v = try argVal(args, &i);
            opts.denovo_method = zpocket.model.DetectorKind.fromString(v) orelse {
                try errw.print("Unknown --method: {s}\n", .{v});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--top")) {
            opts.top_n = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--ligand-file")) {
            ligand_file = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-chain")) {
            ligand_chain = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-resseq")) {
            ligand_resseq = try std.fmt.parseInt(i32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--ligand-asym")) {
            ligand_asym = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--ligand-comp")) {
            ligand_comp = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--model")) {
            model_num = try std.fmt.parseInt(i32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--local-shell")) {
            opts.local_shell_radius = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, a, "--residues")) {
            residues_str = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--pocket-id")) {
            pocket_id_opt = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--pocket-class")) {
            pocket_class_opt = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--with-nma")) {
            opts.with_nma = true;
        } else if (std.mem.eql(u8, a, "--with-gbsa")) {
            opts.with_gbsa = true;
        } else if (std.mem.eql(u8, a, "--with-pka")) {
            opts.with_pka = true;
        } else if (std.mem.eql(u8, a, "--with-surf")) {
            opts.with_surf = true;
        } else if (std.mem.eql(u8, a, "--with-3di")) {
            opts.with_3di = true;
        } else if (std.mem.eql(u8, a, "--3di-weights")) {
            weights_dir_opt = try argVal(args, &i);
            opts.with_3di = true;
        } else if (std.mem.eql(u8, a, "--with-sasrank")) {
            opts.with_sasrank = true;
        } else if (std.mem.eql(u8, a, "--no-sasrank")) {
            opts.with_sasrank = false;
        } else if (std.mem.eql(u8, a, "--sasrank-physics")) {
            opts.sasrank_physics = true;
            opts.with_sasrank = true;
        } else if (std.mem.eql(u8, a, "--with-inflate")) {
            opts.with_inflate = true;
        } else if (std.mem.eql(u8, a, "--with-interaction")) {
            opts.with_interaction = true;
        } else if (std.mem.eql(u8, a, "--with-ligand")) {
            opts.with_ligand = true;
        } else if (std.mem.eql(u8, a, "--no-topo")) {
            opts.with_topo = false;
            opts.with_tunnels = false;
        } else if (std.mem.eql(u8, a, "--no-tunnels")) {
            opts.with_tunnels = false;
        } else if (std.mem.eql(u8, a, "--all-axes")) {
            all_axes = true;
            opts.with_topo = true;
            opts.with_tunnels = true;
            opts.with_nma = true;
            opts.with_gbsa = true;
            opts.with_surf = true;
            opts.with_sasrank = true;
            opts.with_inflate = true;
            opts.with_3di = true;
            opts.with_interaction = true;
            opts.with_ligand = true;
            if (build_options.propka) opts.with_pka = true;
        } else if (std.mem.eql(u8, a, "--device")) {
            const v = try argVal(args, &i);
            opts.gbsa_device = zgbsa.obc2.DeviceMode.parse(v) orelse return error.InvalidArgument;
            opts.nma_device = zpocket.dyn.DeviceKind.parse(v) orelse return error.InvalidArgument;
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-t")) {
            opts.n_threads = try std.fmt.parseInt(u32, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--format")) {
            const v = try argVal(args, &i);
            format = pp.OutputFormat.parse(v) orelse {
                try errw.print("Unknown --format: {s} (expected json|jsonl|csv|parquet)\n", .{v});
                return error.InvalidArgument;
            };
        } else if (std.mem.eql(u8, a, "--json")) {
            format = .json;
        } else if (std.mem.eql(u8, a, "--jsonl")) {
            format = .jsonl;
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--csv")) {
            csv_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--parquet")) {
            parquet_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--export-fgw-cloud")) {
            fgw_cloud_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--export-fgw-dir")) {
            fgw_dir_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--fgw-max-points")) {
            opts.fgw_max_points = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (input == null and batch_path == null) {
            input = a;
        } else {
            try errw.print("Unknown pocket-profile option: {s}\n", .{a});
            return error.InvalidArgument;
        }
    }

    if (opts.with_pka and !build_options.propka) {
        try errw.writeAll("warning: --with-pka requested, but zbiokit was built without -Dpropka=true (LGPL-2.1 zpropka); PROPKA fields will be null.\n");
        opts.with_pka = false;
    }

    // Load Foldseek 3Di weights once if requested.
    var loaded_3di: ?z3di.model_params.ModelParams = null;
    if (opts.with_3di) {
        const wdir: []u8 = if (weights_dir_opt) |wd|
            try allocator.dupe(u8, wd)
        else
            z3di.model_params.defaultWeightsDir(allocator, environ) catch try allocator.dupe(u8, "");
        defer allocator.free(wdir);

        if (wdir.len > 0) {
            loaded_3di = z3di.model_params.loadFromDir(allocator, io, wdir) catch |err| blk: {
                if (!all_axes) {
                    try errw.print("warning: could not load 3Di weights from '{s}' ({any}); 3Di fields will be null.\n", .{ wdir, err });
                }
                break :blk null;
            };
        }
        if (loaded_3di) |*m| {
            opts.weights_3di = &m.encoder;
        } else {
            opts.with_3di = false;
        }
    }

    // Execute either batch manifest mode or single-structure mode.
    const profiles = if (batch_path) |bp| blk: {
        break :blk try pp.runBatchManifest(allocator, io, bp, opts, fgw_dir_path);
    } else blk: {
        const in_path = input orelse return error.MissingInput;

        if (!mode_explicit) {
            if (ligand_file != null or ligand_asym != null or (ligand_chain != null and ligand_resseq != null)) {
                opts.mode = .ligand;
            } else if (residues_str != null) {
                opts.mode = .residues;
            } else {
                opts.mode = .denovo;
            }
        }

        var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{
            .include_hetatm = true,
            .skip_water = !opts.with_interaction,
            .model_num = model_num,
        });
        defer s.deinit();

        var lig_data: ?pp.LigandData = null;
        defer if (lig_data) |*ld| ld.deinit();
        if (ligand_file) |lf| {
            lig_data = try pp.loadLigandDataFile(allocator, io, lf);
        } else if (ligand_asym) |la| {
            lig_data = try pp.extractLigandDataByAsym(allocator, &s, la, ligand_comp, null);
        } else if (ligand_chain != null and ligand_resseq != null) {
            lig_data = try pp.extractLigandDataFromStructure(allocator, &s, ligand_chain.?, ligand_resseq.?);
        }

        var res_specs: []zpocket.describe.region.ResidueSpec = &.{};
        defer if (res_specs.len > 0) allocator.free(res_specs);
        if (residues_str) |rs| {
            res_specs = try pp.parseResidueList(allocator, rs);
        }

        const stem = std.fs.path.stem(commons.io.compress.stripExtension(in_path));
        break :blk try pp.profileStructure(allocator, io, &s, .{
            .entry_id = stem,
            .pocket_id = pocket_id_opt orelse stem,
            .pocket_class = pocket_class_opt orelse "",
            .ligand_coords = if (lig_data) |*ld| ld.coords else &.{},
            .ligand_data = if (lig_data) |*ld| ld else null,
            .residues = res_specs,
        }, opts, fgw_cloud_path);
    };
    defer {
        for (profiles) |*p| p.deinit();
        allocator.free(profiles);
    }

    // Secondary explicit file outputs (--csv, --parquet).
    if (csv_path) |cp| {
        const f = try std.Io.Dir.cwd().createFile(io, cp, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try pp.writeCsv(&fw.interface, profiles);
        try fw.interface.flush();
    }
    if (parquet_path) |pq| {
        const f = try std.Io.Dir.cwd().createFile(io, pq, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        try pp.writeParquet(allocator, &fw.interface, profiles);
        try fw.interface.flush();
    }

    // Primary output (--out or stdout).
    if (out_path) |op| {
        const eff_fmt: pp.OutputFormat = if (std.ascii.endsWithIgnoreCase(op, ".parquet"))
            .parquet
        else if (std.ascii.endsWithIgnoreCase(op, ".csv"))
            .csv
        else if (std.ascii.endsWithIgnoreCase(op, ".jsonl") or std.ascii.endsWithIgnoreCase(op, ".ndjson"))
            .jsonl
        else
            format;

        const f = try std.Io.Dir.cwd().createFile(io, op, .{});
        defer f.close(io);
        var buf: [64 * 1024]u8 = undefined;
        var fw = f.writerStreaming(io, &buf);
        switch (eff_fmt) {
            .json => try pp.writeJson(&fw.interface, profiles),
            .jsonl => try pp.writeJsonl(&fw.interface, profiles),
            .csv => try pp.writeCsv(&fw.interface, profiles),
            .parquet => try pp.writeParquet(allocator, &fw.interface, profiles),
        }
        try fw.interface.flush();
    } else if (csv_path == null and parquet_path == null) {
        switch (format) {
            .json => try pp.writeJson(out, profiles),
            .jsonl => try pp.writeJsonl(out, profiles),
            .csv => try pp.writeCsv(out, profiles),
            .parquet => try pp.writeParquet(allocator, out, profiles),
        }
    }
}

fn cmdFixer(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var input: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var ph: f32 = 7.0;
    var add_h = true;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--out") or std.mem.eql(u8, args[i], "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--ph")) {
            ph = try std.fmt.parseFloat(f32, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--no-hydrogens")) {
            add_h = false;
        }
    }
    const in_path = input orelse return error.MissingInput;
    const op = out_path orelse return error.MissingOutput;
    const raw = try commons.io.compress.readFileMaybeCompressed(allocator, io, in_path, 512 * 1024 * 1024);
    defer allocator.free(raw);
    const is_pdb = std.ascii.endsWithIgnoreCase(commons.io.compress.stripExtension(in_path), ".pdb") or
        std.ascii.endsWithIgnoreCase(commons.io.compress.stripExtension(in_path), ".ent");
    var res = try zfixer.fixer.fixBufferWithIo(allocator, io, raw, is_pdb, .{
        .ph = ph,
        .add_hydrogens = add_h,
        .quiet = true,
    });
    defer res.model.deinit();
    defer res.report.deinit();

    const f = try std.Io.Dir.cwd().createFile(io, op, .{});
    defer f.close(io);
    var fbuf: [64 * 1024]u8 = undefined;
    var fw = f.writerStreaming(io, &fbuf);
    if (std.ascii.endsWithIgnoreCase(op, ".pdb")) {
        try zfixer.writer.writePdb(&fw.interface, &res.model, res.report.disulfides, res.report.solvent.box);
    } else {
        try zfixer.writer.writeCif(&fw.interface, &res.model, res.report.disulfides, res.report.solvent.box);
    }
    try fw.interface.flush();

    try out.print("zfixer: residues={d} atoms={d} added_heavy={d} added_h={d} disulfides={d}\n", .{
        res.report.n_final_residues,
        res.report.n_final_atoms,
        res.report.n_missing_heavy_atoms_added,
        res.report.n_hydrogens_added,
        res.report.n_disulfides,
    });
}

fn cmdPka(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer, errw: *std.Io.Writer) !void {
    if (!build_options.propka) {
        try errw.writeAll("pka subcommand requires building with -Dpropka=true (LGPL-2.1 zpropka).\n");
        return error.PropkaDisabled;
    }
    const zpropka = @import("zpropka");
    var input: ?[]const u8 = null;
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--input") or std.mem.eql(u8, args[i], "-i")) {
            input = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (input == null) {
            input = args[i];
        }
    }
    const in_path = input orelse return error.MissingInput;
    var s = try zbiokit.structure.parseFile(allocator, io, in_path, .{ .skip_water = true });
    defer s.deinit();
    const pdb_bytes = try s.toPdbBytes(allocator);
    defer allocator.free(pdb_bytes);

    var params = try zpropka.Parameters.loadDefault(allocator);
    defer params.deinit();
    var mc = try zpropka.runPdb(allocator, &params, pdb_bytes, std.fs.path.basename(in_path), .{});
    defer mc.deinit();
    if (json) {
        try zpropka.json_output.writeJson(out, mc, std.fs.path.basename(in_path));
    } else {
        try zpropka.output.writeSummarySection(out, mc, "1A");
    }
}

fn cmdIpsae(allocator: Allocator, io: std.Io, args: []const []const u8, out: *std.Io.Writer) !void {
    var struct_path: ?[]const u8 = null;
    var pae_path: ?[]const u8 = null;
    var plddt_path: ?[]const u8 = null;
    var opts: zbiokit.ipsae.Options = .{};
    var json = false;
    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        if (std.mem.eql(u8, args[i], "--structure") or std.mem.eql(u8, args[i], "-s")) {
            struct_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--pae") or std.mem.eql(u8, args[i], "-p")) {
            pae_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--plddt")) {
            plddt_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, args[i], "--pae-cutoff")) {
            opts.pae_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--dist-cutoff")) {
            opts.dist_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--contact-cutoff")) {
            opts.contact_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, args[i], "--contacts-only")) {
            opts.all_pairs = false;
        } else if (std.mem.eql(u8, args[i], "--json")) {
            json = true;
        } else if (struct_path == null) {
            struct_path = args[i];
        } else if (pae_path == null) {
            pae_path = args[i];
        }
    }
    const sp = struct_path orelse return error.MissingInput;
    const pp = pae_path orelse return error.MissingPaeFile;

    var res = try zbiokit.ipsae.scoreFiles(allocator, io, sp, pp, plddt_path, opts);
    defer res.deinit();

    if (json) {
        try out.print("{{\"n_tokens\":{d},\"pae_dim\":{d},\"pae_cutoff\":{d:.4},\"dist_cutoff\":{d:.4},\"ipsae\":{d:.8},\"ipsae_d0dom\":{d:.8},\"ipsae_d0chn\":{d:.8},\"iptm_d0chn\":{d:.8},\"pdockq\":{d:.8},\"pdockq2\":{d:.8},\"lis\":{d:.8},\"ipsae2_max\":{d:.8},\"ipsae2_ligand_max\":", .{
            res.n_tokens,
            res.pae_dim,
            opts.pae_cutoff,
            opts.dist_cutoff,
            res.ipsae,
            res.ipsae_d0dom,
            res.ipsae_d0chn,
            res.iptm_d0chn,
            res.pdockq,
            res.pdockq2,
            res.lis,
            res.ipsae2_max,
        });
        if (res.ipsae2_ligand_max) |lv| {
            try out.print("{d:.8}", .{lv});
        } else {
            try out.writeAll("null");
        }
        try out.writeAll(",\"v4_pairs\":[");
        for (res.v4_pairs, 0..) |pm, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.print("{{\"chain_a\":\"{s}\",\"chain_b\":\"{s}\",\"is_nucleic_pair\":{s},\"ipsae\":{d:.8},\"ipsae_ab\":{d:.8},\"ipsae_ba\":{d:.8},\"ipsae_d0dom\":{d:.8},\"ipsae_d0chn\":{d:.8},\"iptm_d0chn\":{d:.8},\"pdockq\":{d:.8},\"pdockq2\":{d:.8},\"lis\":{d:.8},\"lis_max\":{d:.8},\"n0chn\":{d},\"n0dom\":{d},\"n0res\":{d},\"d0res\":{d:.8},\"valid_pairs\":{d},\"dist_valid_pairs\":{d}}}", .{
                pm.chain_a_name,
                pm.chain_b_name,
                if (pm.is_nucleic_pair) "true" else "false",
                pm.ipsae,
                pm.ipsae_ab,
                pm.ipsae_ba,
                pm.ipsae_d0dom,
                pm.ipsae_d0chn,
                pm.iptm_d0chn,
                pm.pdockq,
                pm.pdockq2,
                pm.lis,
                pm.lis_max,
                pm.n0chn,
                pm.n0dom,
                pm.n0res,
                pm.d0res,
                pm.valid_pairs,
                pm.dist_valid_pairs,
            });
        }
        try out.writeAll("],\"v2_pairs\":[");
        for (res.v2_pairs, 0..) |pm, idx| {
            if (idx > 0) try out.writeByte(',');
            try out.print("{{\"chain1\":\"{s}\",\"chain2\":\"{s}\",\"type1\":\"{s}\",\"type2\":\"{s}\",\"ipsae\":{d:.8},\"ipsae12\":{d:.8},\"ipsae21\":{d:.8},\"source\":\"{s}\",\"n0_12\":{d},\"n0_21\":{d},\"d0_12\":{d:.8},\"d0_21\":{d:.8},\"cutoff12_applied\":{s},\"cutoff21_applied\":{s},\"in_contact\":{s}}}", .{
                pm.chain1_name,
                pm.chain2_name,
                pm.type1.label(),
                pm.type2.label(),
                pm.ipsae,
                pm.ipsae12,
                pm.ipsae21,
                if (pm.source_is_12) "ipsae12" else "ipsae21",
                pm.n0_12,
                pm.n0_21,
                pm.d0_12,
                pm.d0_21,
                if (pm.cutoff12_applied) "true" else "false",
                if (pm.cutoff21_applied) "true" else "false",
                if (pm.in_contact) "true" else "false",
            });
        }
        try out.writeAll("]}\n");
    } else {
        try out.print("tokens={d} pae_cut={d:.1} dist_cut={d:.1} ipsae={d:.6} d0dom={d:.6} d0chn={d:.6} iptm_d0chn={d:.6} pDockQ={d:.4} pDockQ2={d:.4} LIS={d:.4}", .{
            res.n_tokens,
            opts.pae_cutoff,
            opts.dist_cutoff,
            res.ipsae,
            res.ipsae_d0dom,
            res.ipsae_d0chn,
            res.iptm_d0chn,
            res.pdockq,
            res.pdockq2,
            res.lis,
        });
        if (res.ipsae2_ligand_max) |lv| try out.print(" ipsae2_lig={d:.6}", .{lv});
        try out.writeByte('\n');
        for (res.v4_pairs) |pm| {
            try out.print("  [v4] {s}-{s} nuc={s} ipsae={d:.6} (ab={d:.6}, ba={d:.6}) dom={d:.6} chn={d:.6} iptm={d:.6} pDQ={d:.4} pDQ2={d:.4} LIS={d:.4}\n", .{
                pm.chain_a_name,
                pm.chain_b_name,
                if (pm.is_nucleic_pair) "true" else "false",
                pm.ipsae,
                pm.ipsae_ab,
                pm.ipsae_ba,
                pm.ipsae_d0dom,
                pm.ipsae_d0chn,
                pm.iptm_d0chn,
                pm.pdockq,
                pm.pdockq2,
                pm.lis,
            });
        }
        for (res.v2_pairs) |pm| {
            try out.print("  [v2] {s}({s})-{s}({s}) ipsae2={d:.6} (12={d:.6} d0={d:.2} cut={s}, 21={d:.6} d0={d:.2} cut={s})\n", .{
                pm.chain1_name,
                pm.type1.label(),
                pm.chain2_name,
                pm.type2.label(),
                pm.ipsae,
                pm.ipsae12,
                pm.d0_12,
                if (pm.cutoff12_applied) "on" else "none",
                pm.ipsae21,
                pm.d0_21,
                if (pm.cutoff21_applied) "on" else "none",
            });
        }
    }
}

fn cmdCatalog(
    allocator: Allocator,
    io: std.Io,
    args: []const []const u8,
    out: *std.Io.Writer,
    errw: *std.Io.Writer,
) !void {
    const bc = zbiokit.bind_catalog;
    var input_file: ?[]const u8 = null;
    var batch_dir: ?[]const u8 = null;
    var manifest_file: ?[]const u8 = null;
    var out_path: ?[]const u8 = null;
    var diffs_path: ?[]const u8 = null;
    var errors_path: ?[]const u8 = null;
    var cfg: bc.CatalogConfig = .{};

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const a = args[i];
        if (std.mem.eql(u8, a, "-h") or std.mem.eql(u8, a, "--help")) {
            try out.writeAll(
                \\Usage:
                \\  zbiokit catalog <file.bcif[.gz]> [options]
                \\  zbiokit catalog --batch <dir> [options]
                \\  zbiokit catalog --manifest <paths.txt> [options]
                \\
                \\Options:
                \\  --input, -i <file>         Single canonical zprep .bcif[.gz] input
                \\  --batch <dir>              Recursively scan all .bcif[.gz] files under <dir>
                \\  --manifest <file>          Scan paths listed one per line in <file>
                \\  --out, -o <events.jsonl>   Output JSONL file for binding events (default: stdout)
                \\  --diffs-out <diffs.jsonl>  Optional JSONL file for multi-conformer diff events
                \\  --errors-out <err.jsonl>   Optional JSONL file for failed entries
                \\  --threads, -j <N>          Worker threads (0 = auto)
                \\  --cutoff <f64>             Primary contact cutoff in Angstroms (default: 4.5)
                \\  --outer-cutoff <f64>       Outer lining cutoff in Angstroms (default: 6.0)
                \\  --peptide-max-res <N>      Max polymer residues classified as peptide ligand (default: 25)
                \\  --fail-fast                Abort batch immediately on first file error
                \\
            );
            return;
        } else if (std.mem.eql(u8, a, "--input") or std.mem.eql(u8, a, "-i")) {
            input_file = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--batch")) {
            batch_dir = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--manifest")) {
            manifest_file = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--out") or std.mem.eql(u8, a, "-o")) {
            out_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--diffs-out")) {
            diffs_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--errors-out")) {
            errors_path = try argVal(args, &i);
        } else if (std.mem.eql(u8, a, "--threads") or std.mem.eql(u8, a, "-j")) {
            cfg.threads = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--cutoff")) {
            cfg.contact_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, a, "--outer-cutoff")) {
            cfg.outer_cutoff = try std.fmt.parseFloat(f64, try argVal(args, &i));
        } else if (std.mem.eql(u8, a, "--peptide-max-res")) {
            cfg.peptide_max_res = try std.fmt.parseInt(usize, try argVal(args, &i), 10);
        } else if (std.mem.eql(u8, a, "--fail-fast")) {
            cfg.fail_fast = true;
        } else if (input_file == null and batch_dir == null and manifest_file == null and !std.mem.startsWith(u8, a, "-")) {
            input_file = a;
        } else {
            try errw.print("Unknown catalog option: {s}\n", .{a});
            return error.InvalidArgument;
        }
    }

    var out_file: ?std.Io.File = null;
    defer if (out_file) |f| f.close(io);
    var out_buf: [256 * 1024]u8 = undefined;
    var out_fw: std.Io.File.Writer = undefined;
    const ev_writer: *std.Io.Writer = if (out_path) |p| blk: {
        out_file = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        out_fw = out_file.?.writerStreaming(io, &out_buf);
        break :blk &out_fw.interface;
    } else out;
    defer if (out_file != null) {
        out_fw.interface.flush() catch {};
    };

    var diff_file: ?std.Io.File = null;
    defer if (diff_file) |f| f.close(io);
    var diff_buf: [128 * 1024]u8 = undefined;
    var diff_fw: std.Io.File.Writer = undefined;
    const df_writer: ?*std.Io.Writer = if (diffs_path) |p| blk: {
        diff_file = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        diff_fw = diff_file.?.writerStreaming(io, &diff_buf);
        break :blk &diff_fw.interface;
    } else null;
    defer if (diff_file != null) {
        diff_fw.interface.flush() catch {};
    };

    var err_file: ?std.Io.File = null;
    defer if (err_file) |f| f.close(io);
    var err_buf: [32 * 1024]u8 = undefined;
    var err_fw: std.Io.File.Writer = undefined;
    const er_writer: ?*std.Io.Writer = if (errors_path) |p| blk: {
        err_file = try std.Io.Dir.cwd().createFile(io, p, .{ .truncate = true });
        err_fw = err_file.?.writerStreaming(io, &err_buf);
        break :blk &err_fw.interface;
    } else null;
    defer if (err_file != null) {
        err_fw.interface.flush() catch {};
    };

    if (batch_dir != null or manifest_file != null) {
        const items = if (batch_dir) |d|
            try bc.collectBcifFiles(allocator, io, d)
        else
            try bc.collectManifestFiles(allocator, io, manifest_file.?);
        defer bc.freeInputFiles(allocator, items);

        const stats = try bc.runBatch(allocator, io, items, cfg, ev_writer, df_writer, er_writer);
        try errw.print("catalog: files={d} ok={d} failed={d} events={d} conformer_diff_events={d}\n", .{
            stats.total_files,
            stats.succeeded,
            stats.failed,
            stats.total_events,
            stats.total_diff_events,
        });
        return;
    }

    const in_path = input_file orelse return error.MissingInput;
    const st_file = std.Io.Dir.cwd().statFile(io, in_path, .{}) catch null;
    if (st_file != null and st_file.?.kind == .directory) {
        const items = try bc.collectBcifFiles(allocator, io, in_path);
        defer bc.freeInputFiles(allocator, items);
        const stats = try bc.runBatch(allocator, io, items, cfg, ev_writer, df_writer, er_writer);
        try errw.print("catalog: files={d} ok={d} failed={d} events={d} conformer_diff_events={d}\n", .{
            stats.total_files,
            stats.succeeded,
            stats.failed,
            stats.total_events,
            stats.total_diff_events,
        });
        return;
    }

    var ev_buf: std.Io.Writer.Allocating = .init(allocator);
    defer ev_buf.deinit();
    var df_buf: std.Io.Writer.Allocating = .init(allocator);
    defer df_buf.deinit();

    const stats = try bc.scanBcifFile(allocator, io, in_path, cfg, &ev_buf, if (df_writer != null) &df_buf else null);
    try ev_writer.writeAll(ev_buf.written());
    if (df_writer) |dw| try dw.writeAll(df_buf.written());
    try errw.print("catalog: models={d} events={d} conformer_diff_events={d}\n", .{
        stats.n_models,
        stats.n_events,
        stats.n_diff_events,
    });
}
