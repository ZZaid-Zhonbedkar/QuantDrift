use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn run(command: &mut Command) {
    let status = command
        .status()
        .expect("failed to start native build command");
    assert!(status.success(), "native build command failed: {status}");
}

fn main() {
    println!("cargo:rerun-if-changed=kernel");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("OUT_DIR is required"));
    let objects = ["qdrift_kernel", "quant_i8", "matmul_f32", "residual"];

    for name in objects {
        let source = format!("kernel/{name}.c");
        let object = out.join(format!("{name}.o"));
        let mut cc = Command::new("cc");
        cc.args(["-std=c11", "-O3", "-Wall", "-Wextra", "-fPIC", "-c"])
            .arg(&source)
            .arg("-o")
            .arg(&object);
        run(&mut cc);
    }

    let archive = out.join("libqdrift_kernel.a");
    let mut ar = Command::new("ar");
    ar.arg("crus").arg(&archive);
    for name in objects {
        ar.arg(out.join(format!("{name}.o")));
    }
    run(&mut ar);
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=qdrift_kernel");
    println!("cargo:rustc-link-lib=m");

    // Keep the output directory materialized on platforms whose `ar` is lazy.
    let _ = fs::metadata(archive).expect("native archive was not created");
}
