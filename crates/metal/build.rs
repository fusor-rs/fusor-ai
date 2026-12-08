use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=metal/bridge.m");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR must be set by Cargo"));
    let obj_path = out_dir.join("bridge.o");
    let lib_path = out_dir.join("libfusor_metal_bridge.a");

    let status = Command::new("xcrun")
        .args([
            "clang",
            "-c",
            "-fobjc-arc",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-mmacosx-version-min=11.0",
            "metal/bridge.m",
            "-o",
        ])
        .arg(&obj_path)
        .status()
        .expect("failed to invoke xcrun clang for metal/bridge.m");
    assert!(
        status.success(),
        "Objective-C compilation of metal/bridge.m failed"
    );

    let status = Command::new("ar")
        .args(["rcs"])
        .arg(&lib_path)
        .arg(&obj_path)
        .status()
        .expect("failed to invoke ar for libfusor_metal_bridge.a");
    assert!(status.success(), "archiving libfusor_metal_bridge.a failed");

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=fusor_metal_bridge");
    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
