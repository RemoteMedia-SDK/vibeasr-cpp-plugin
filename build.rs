//! Build the VibeASR C shim and link the prebuilt VibeASR.cpp / llama.cpp
//! static archives into `libvibeasr_cpp_plugin.so`.
//!
//! Why a shim: upstream VibeASR.cpp only exports `vae.h` (the speech tokenizer)
//! plus two header-only C++ helpers; the full "PCM in, text out" pipeline lives
//! inside `demo/asr_infer.cpp` / `src/asr_server.cpp` `main()`. `csrc/` lifts
//! that into a C ABI, and this script compiles it together with upstream's
//! `src/vae.cpp` (which upstream also compiles per-executable rather than
//! shipping as a library).
//!
//! Why bindgen: `vibeasr_params` is passed by value across FFI; reading the
//! real header keeps the Rust mirror exact.
//!
//! Linkage: static only. VibeASR's BitNet I2_S kernels are compiled into
//! `libggml.a`, so a static link yields one relocatable `.so` with no sidecar
//! `libllama.so`/`libggml*.so` and no `$ORIGIN/../lib` RPATH — which is what a
//! portable `.rmpkg` bundle wants.
//!
//! Source-tree discovery, in order:
//!   * `VIBEASR_DIR`      — the VibeASR.cpp checkout (default `../vibeasr.cpp`)
//!   * `VIBEASR_BUILD_DIR`— a configured/built tree (default `<dir>/build-static`)
//!
//! Configure the C++ side with:
//! ```text
//! cmake -B build-static -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
//!       -DGGML_BACKEND_DL=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON
//! cmake --build build-static -j
//! ```
//!
//! ## GGML backend accelerators
//! VibeASR.cpp forwards `VIBEASR_GGML_{CUDA,METAL,VULKAN,HIPBLAS}` options down
//! to the embedded ggml submodule. Enable one at configure time, e.g. the
//! Apple Metal VAE-encoder backend:
//! ```text
//! cmake -B build-static -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
//!       -DGGML_BACKEND_DL=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
//!       -DVIBEASR_GGML_METAL=ON
//! cmake --build build-static -j
//! ```
//!
//! Scope: a backend only accelerates the **VAE encoder** half of the pipeline.
//! The BitNet I2_S LM kernels are CPU-only by design (RTF < 1 on low-resource
//! CPUs is the model's whole point), so `use_gpu` stays a VAE-only knob on the
//! Rust side and no backend moves the LM onto the GPU.

use std::path::{Path, PathBuf};

fn main() {
    let manifest = PathBuf::from(
        std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR set by cargo"),
    );

    let vibeasr_dir = match std::env::var("VIBEASR_DIR") {
        Ok(v) => PathBuf::from(v),
        Err(_) => manifest
            .parent()
            .expect("plugin under a parent")
            .join("vibeasr.cpp"),
    };
    let build_dir = match std::env::var("VIBEASR_BUILD_DIR") {
        Ok(v) => PathBuf::from(v),
        Err(_) => vibeasr_dir.join("build-static"),
    };

    if !vibeasr_dir.join("src").join("vae.cpp").exists() {
        panic!(
            "VibeASR.cpp sources not found under {}\n\
             Clone it (`git clone --recursive https://github.com/microsoft/VibeASR.cpp.git`) \
             or set VIBEASR_DIR.",
            vibeasr_dir.display()
        );
    }

    let llama = vibeasr_dir.join("3rdparty").join("llama.cpp");
    let includes = [
        manifest.join("csrc"),
        vibeasr_dir.join("src"),
        vibeasr_dir.join("include"),
        vibeasr_dir.join("utils"),
        llama.join("include"),
        llama.join("ggml").join("include"),
        llama.join("common"),
    ];

    // ---- bindgen over the shim header ------------------------------------
    let header = manifest.join("csrc").join("vibeasr_api.h");
    let bindings = bindgen::Builder::default()
        .header(header.to_str().unwrap())
        .allowlist_function("vibeasr_.*")
        .allowlist_type("vibeasr_.*")
        .generate_comments(false)
        .prepend_enum_name(false)
        .generate()
        .expect("bindgen failed to generate VibeASR bindings");

    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    bindings
        .write_to_file(out.join("vibeasr_bindings.rs"))
        .expect("couldn't write vibeasr_bindings.rs");

    // ---- compile the shim + upstream vae.cpp -----------------------------
    let mut cc = cc::Build::new();
    cc.cpp(true)
        .std("c++17")
        .flag_if_supported("-fpermissive")
        .flag_if_supported("-Wno-unused-function")
        .flag_if_supported("-Wno-unused-variable")
        .file(manifest.join("csrc").join("vibeasr_api.cpp"))
        .file(vibeasr_dir.join("src").join("vae.cpp"));
    for inc in &includes {
        cc.include(inc);
    }
    cc.compile("vibeasr_shim");

    // ---- link the prebuilt archives --------------------------------------
    emit_static_link(&build_dir);

    println!("cargo:rerun-if-env-changed=VIBEASR_DIR");
    println!("cargo:rerun-if-env-changed=VIBEASR_BUILD_DIR");
    println!("cargo:rerun-if-changed={}", header.display());
    println!(
        "cargo:rerun-if-changed={}",
        manifest.join("csrc").join("vibeasr_api.cpp").display()
    );
}

/// Link order matters for a static link: dependents before dependencies
/// (`common` -> `llama` -> `ggml`), C++ runtime last.
fn emit_static_link(build_dir: &Path) {
    let search_dirs = [
        build_dir.join("3rdparty").join("llama.cpp").join("src"),
        build_dir.join("3rdparty").join("llama.cpp").join("common"),
        build_dir
            .join("3rdparty")
            .join("llama.cpp")
            .join("ggml")
            .join("src"),
        build_dir.to_path_buf(),
    ];

    if !search_dirs.iter().any(|d| d.join("libllama.a").exists()) {
        panic!(
            "static libllama.a not found under {}\n\
             Build VibeASR.cpp first:\n  \
             cmake -B {} -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \\\n    \
             -DGGML_BACKEND_DL=OFF -DCMAKE_POSITION_INDEPENDENT_CODE=ON\n  \
             cmake --build {} -j",
            build_dir.display(),
            build_dir.display(),
            build_dir.display()
        );
    }

    for dir in &search_dirs {
        if dir.exists() {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
    }

    for name in ["common", "llama", "ggml"] {
        if search_dirs
            .iter()
            .any(|d| d.join(format!("lib{name}.a")).exists())
        {
            println!("cargo:rustc-link-lib=static={name}");
        }
    }

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    match target_os.as_str() {
        "macos" | "ios" => {
            println!("cargo:rustc-link-lib=dylib=c++");
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        "windows" => {}
        _ => {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=m");
            println!("cargo:rustc-link-lib=dylib=gomp");
        }
    }
}
