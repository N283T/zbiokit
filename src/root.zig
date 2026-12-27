//! zbiokit — Unified downstream structural analysis & preparation library and CLI.
//!
//! Fine-grained modules (all operating directly on the single-parse `Structure`):
//! - `structure`: Single-parse residue-indexed SoA reader for PDB/mmCIF/BinaryCIF (+ gz/zst/lz4)
//! - `dssp`: 8-state DSSP + PPII secondary structure and Kabsch-Sander H-bond energies
//! - `align`: Kabsch RMSD, TM-score, GDT_TS/HA, lDDT-Cα/all-atom, DockQ v2
//! - `usalign`: US-align / MM-align multi-chain & RNA/DNA alignment (Hungarian assignment)
//! - `ipsae`: Standalone Dunbrack `ipSAE` (v4) & `ipSAE2` (incl. ligand mode), `pDockQ`, `pDockQ2`, `LIS`
//! - `geom`: φ/ψ/ω, χ1–χ4, Ramachandran, cis-peptides, Engh-Huber bond/angle z-scores, Cα chirality
//! - `contact`: Spatial-grid atom/residue contacts, H-bonds, salt bridges, π-stacking, hydrophobic, metal, clashscore
//! - `clash`: MolProbity-style all-atom steric clashscore (1-2/1-3/1-4 & H-bond exclusions, optional `zhyd`)
//! - `rotamer`: Clean-room Lovell/Top8000-style χ1/χ2 rotamer validation & MolProbity composite quality index
//! - `interface`: BSA (via `zsasa`) and inter-chain interaction summary
//! - `qc`: Single-parse LPT multi-threaded batch QC hub (JSONL/CSV/Parquet)
//! - `prep`: Delegated biological assembly / cleaning pipeline (`zbiokit_commons.prep`)
//! - `bcif`: Delegated BinaryCIF 0.3.x codec (`zbiokit_commons.io.bcif`)
//!
//! Single-source-of-truth library re-exports:
//! - `sasa` (`zsasa`), `surf` (`zsurf`), `hyd` (`zhyd`), `pocket` (`zpocket`), `fixer` (`zfixer`), `chem` (`zchem`),
//!   and optional `propka` (`zpropka`, when built with `-Dpropka=true`).

const build_options = @import("zbiokit_options");
const commons = @import("zbiokit_commons");

pub const version = build_options.version;
pub const has_propka = build_options.propka;

pub const structure = @import("structure.zig");
pub const dssp = @import("dssp.zig");
pub const align_mod = @import("align.zig");
pub const usalign = @import("usalign.zig");
pub const ipsae = @import("ipsae.zig");
pub const via_align = @import("via_align.zig");
pub const lol_align = @import("lol_align.zig");
pub const rama8000 = @import("rama8000.zig");
pub const geom = @import("geom.zig");
pub const contact = @import("contact.zig");
pub const clash = @import("clash.zig");
pub const rotamer = @import("rotamer.zig");
pub const interface = @import("interface.zig");
pub const qc = @import("qc.zig");
pub const pocket_view = @import("pocket_view.zig");
pub const pocket_profile = @import("pocket_profile.zig");
pub const bind_catalog = @import("bind_catalog.zig");

pub const prep = commons.prep;
pub const bcif = commons.io.bcif;

pub const sasa = @import("zsasa");
pub const surf = @import("zsurf");
pub const hyd = @import("zhyd");
pub const pocket = @import("zpocket");
pub const fixer = @import("zfixer");
pub const chem = @import("zchem");
pub const gbsa = @import("zgbsa");
pub const fold3di = @import("z3di");
pub const propka = if (build_options.propka) @import("zpropka") else struct {};

test {
    _ = structure;
    _ = dssp;
    _ = align_mod;
    _ = usalign;
    _ = ipsae;
    _ = via_align;
    _ = lol_align;
    _ = rama8000;
    _ = geom;
    _ = contact;
    _ = clash;
    _ = rotamer;
    _ = interface;
    _ = qc;
    _ = pocket_view;
    _ = pocket_profile;
    _ = bind_catalog;
}

test "zsurf re-export computes 2-sphere SES" {
    const std = @import("std");
    const centers = [_]surf.geom.Vec3{
        .{ 0.0, 0.0, 0.0 },
        .{ 2.0, 0.0, 0.0 },
    };
    const radii = [_]f64{ 1.7, 1.7 };
    var res = try surf.compute(std.testing.allocator, &centers, &radii, 1.4, .{});
    defer res.deinit(std.testing.allocator);
    try std.testing.expect(std.math.isFinite(res.area) and res.area > 0.0);
    try std.testing.expect(std.math.isFinite(res.volume) and res.volume > 0.0);
    try std.testing.expect(res.sas_area >= res.area);
}
