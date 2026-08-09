//! End-to-end smoke test: dlopen the built `libvibeasr_cpp_plugin.so` exactly
//! the way the RemoteMedia host does, create a `VibeAsrCpp` node, and run a WAV
//! fixture through the single-shot `process` path.
//!
//! Requires the quantized models. Skipped (passes trivially) unless
//! `VIBEASR_VAE_MODEL`, `VIBEASR_LM_MODEL` and `VIBEASR_TEST_WAV` are all set:
//!
//! ```text
//! VIBEASR_VAE_MODEL=.../vibeasr-vae-encoder-i8_s.gguf \
//! VIBEASR_LM_MODEL=.../vibeasr-lm-i2_s-embed-q6_k.gguf \
//! VIBEASR_TEST_WAV=.../speech.wav \
//!   cargo test --release --test vibeasr_smoke -- --nocapture
//! ```

use std::path::{Path, PathBuf};

use abi_stable::library::RootModule;
use abi_stable::std_types::{RErr, ROk, RString, RVec};
use remotemedia_plugin_sdk::types::RuntimeData;
use remotemedia_plugin_sdk::NodePluginRef;

fn plugin_path() -> PathBuf {
    // target/release/libvibeasr_cpp_plugin.so, from target/release/deps/<test>
    let mut p = std::env::current_exe().expect("test exe path");
    p.pop();
    if p.ends_with("deps") {
        p.pop();
    }
    p.join("libvibeasr_cpp_plugin.so")
}

/// Minimal 16-bit PCM WAV reader — avoids pulling a decoding crate into a
/// dependency-isolated plugin's dev-deps.
fn read_wav(path: &Path) -> (Vec<f32>, u32, u32) {
    let bytes = std::fs::read(path).expect("read wav");
    assert_eq!(&bytes[0..4], b"RIFF", "not a RIFF file");
    assert_eq!(&bytes[8..12], b"WAVE", "not a WAVE file");

    let mut pos = 12;
    let (mut channels, mut sample_rate, mut bits) = (1u32, 16_000u32, 16u32);
    let mut samples = Vec::new();

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body = &bytes[pos + 8..(pos + 8 + size).min(bytes.len())];
        match id {
            b"fmt " => {
                channels = u16::from_le_bytes(body[2..4].try_into().unwrap()) as u32;
                sample_rate = u32::from_le_bytes(body[4..8].try_into().unwrap());
                bits = u16::from_le_bytes(body[14..16].try_into().unwrap()) as u32;
            }
            b"data" => {
                assert_eq!(bits, 16, "only 16-bit PCM fixtures are supported");
                samples = body
                    .chunks_exact(2)
                    .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
                    .collect();
            }
            _ => {}
        }
        pos += 8 + size + (size & 1);
    }
    (samples, sample_rate, channels)
}

#[test]
fn vibeasr_plugin_transcribes_wav() {
    let (Ok(vae), Ok(lm), Ok(wav)) = (
        std::env::var("VIBEASR_VAE_MODEL"),
        std::env::var("VIBEASR_LM_MODEL"),
        std::env::var("VIBEASR_TEST_WAV"),
    ) else {
        eprintln!("skipping: set VIBEASR_VAE_MODEL, VIBEASR_LM_MODEL and VIBEASR_TEST_WAV to run");
        return;
    };

    let so = plugin_path();
    let root =
        NodePluginRef::load_from_file(&so).unwrap_or_else(|e| panic!("load {}: {e}", so.display()));

    // `list_factories` is a raw fn-pointer FIELD on the root module, so it is
    // read then invoked: `root.list_factories()()`.
    let factories = root.list_factories()();
    let factory = factories
        .iter()
        .find(|f| f.node_type().as_str() == "VibeAsrCpp")
        .expect("VibeAsrCpp factory missing from plugin");

    let params = serde_json::json!({
        "vae_model_path": vae,
        "lm_model_path": lm,
        "threads": 4,
        "greedy": true,
    })
    .to_string();

    // `create` returns an RResult synchronously — do NOT `.into_result()`.
    let node = match factory.create(RString::from(params)) {
        ROk(n) => n,
        RErr(e) => panic!("create VibeAsrCpp: {e}"),
    };

    match futures::executor::block_on(
        node.initialize(RString::from("smoke"), RString::from("vibeasr")),
    ) {
        ROk(()) => {}
        RErr(e) => panic!("initialize: {e}"),
    }

    let (samples, sample_rate, channels) = read_wav(Path::new(&wav));
    assert!(!samples.is_empty(), "fixture decoded to zero samples");

    let input = RuntimeData::Audio {
        samples: samples.into(),
        sample_rate,
        channels,
        timestamp_us: None,
        arrival_ts_us: None,
        stream_id: None,
        metadata: Default::default(),
    };
    let bytes = rmp_serde::to_vec_named(&input).expect("encode input");

    let out = match futures::executor::block_on(node.process(RVec::from(bytes))) {
        ROk(v) => v,
        RErr(e) => panic!("process: {e}"),
    };
    let decoded: RuntimeData = rmp_serde::from_slice(out.as_slice()).expect("decode output");

    let RuntimeData::Json(value) = decoded else {
        panic!("expected RuntimeData::Json output");
    };
    let text = value["text"].as_str().unwrap_or_default();
    println!("VibeASR transcript: {text:?}");
    assert!(!text.trim().is_empty(), "empty transcript");
}
