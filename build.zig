const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    const with_propka = b.option(
        bool,
        "propka",
        "Enable PROPKA 3.5.1 pKa engine via zpropka/zhyd (LGPL-2.1; default off)",
    ) orelse false;

    const options = b.addOptions();
    options.addOption([]const u8, "name", "zbiokit");
    options.addOption([]const u8, "version", "0.3.0");
    options.addOption(bool, "propka", with_propka);
    const options_mod = options.createModule();

    const commons_dep = b.dependency("zbiokit_commons", .{
        .target = target,
        .optimize = optimize,
    });
    const commons_mod = commons_dep.module("zbiokit_commons");

    const zsasa_dep = b.dependency("zsasa", .{
        .target = target,
        .optimize = optimize,
    });
    const zsasa_mod = zsasa_dep.module("zsasa");

    const zhyd_dep = b.dependency("zhyd", .{
        .target = target,
        .optimize = optimize,
        .propka = with_propka,
    });
    const zhyd_mod = zhyd_dep.module("zhyd");

    const zpocket_dep = b.dependency("zpocket", .{
        .target = target,
        .optimize = optimize,
    });
    const zpocket_mod = zpocket_dep.module("zpocket");

    const zfixer_dep = b.dependency("zfixer", .{
        .target = target,
        .optimize = optimize,
        .propka = with_propka,
    });
    const zfixer_mod = zfixer_dep.module("zfixer");

    const zchem_dep = b.dependency("zchem", .{
        .target = target,
        .optimize = optimize,
    });
    const zchem_mod = zchem_dep.module("zchem");

    const zsurf_dep = b.dependency("zsurf", .{
        .target = target,
        .optimize = optimize,
    });
    const zsurf_mod = zsurf_dep.module("zsurf");

    const zgbsa_dep = b.dependency("zgbsa", .{
        .target = target,
        .optimize = optimize,
    });
    const zgbsa_mod = zgbsa_dep.module("zgbsa");

    const z3di_dep = b.dependency("z3di", .{
        .target = target,
        .optimize = optimize,
    });
    const z3di_mod = z3di_dep.module("z3di");

    const lib_mod = b.addModule("zbiokit", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
        .optimize = optimize,
        .imports = &.{
            .{ .name = "zbiokit_commons", .module = commons_mod },
            .{ .name = "zsasa", .module = zsasa_mod },
            .{ .name = "zhyd", .module = zhyd_mod },
            .{ .name = "zpocket", .module = zpocket_mod },
            .{ .name = "zfixer", .module = zfixer_mod },
            .{ .name = "zchem", .module = zchem_mod },
            .{ .name = "zsurf", .module = zsurf_mod },
            .{ .name = "zgbsa", .module = zgbsa_mod },
            .{ .name = "z3di", .module = z3di_mod },
            .{ .name = "zbiokit_options", .module = options_mod },
        },
    });
    if (with_propka) {
        if (b.lazyDependency("zpropka", .{ .target = target, .optimize = optimize })) |dep| {
            lib_mod.addImport("zpropka", dep.module("zpropka"));
        }
    }

    const exe = b.addExecutable(.{
        .name = "zbiokit",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/main.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{
                .{ .name = "zbiokit", .module = lib_mod },
                .{ .name = "zbiokit_commons", .module = commons_mod },
                .{ .name = "zsasa", .module = zsasa_mod },
                .{ .name = "zhyd", .module = zhyd_mod },
                .{ .name = "zpocket", .module = zpocket_mod },
                .{ .name = "zfixer", .module = zfixer_mod },
                .{ .name = "zchem", .module = zchem_mod },
                .{ .name = "zsurf", .module = zsurf_mod },
                .{ .name = "zbiokit_options", .module = options_mod },
            },
        }),
    });
    if (with_propka) {
        if (b.lazyDependency("zpropka", .{ .target = target, .optimize = optimize })) |dep| {
            exe.root_module.addImport("zpropka", dep.module("zpropka"));
        }
    }
    b.installArtifact(exe);

    const run_cmd = b.addRunArtifact(exe);
    run_cmd.step.dependOn(b.getInstallStep());
    run_cmd.addPassthruArgs();
    b.step("run", "Run zbiokit CLI").dependOn(&run_cmd.step);

    const test_step = b.step("test", "Run all unit tests");
    const lib_tests = b.addTest(.{ .root_module = lib_mod });
    test_step.dependOn(&b.addRunArtifact(lib_tests).step);
    test_step.dependOn(&exe.step);
}
