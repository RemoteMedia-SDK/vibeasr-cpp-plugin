//! VibeASR.cpp RemoteMedia SDK plugin (dependency-isolated, Path 3).
//!
//! Wraps microsoft/VibeASR.cpp — the inference runtime for
//! **VibeVoice-ASR-BitNet** (an I8_S-quantized VAE speech tokenizer feeding an
//! I2_S BitNet Qwen2.5-1.5B LM) — as a loadable `AsyncStreamingNode` that also
//! implements the shared [`remotemedia_plugin_sdk::traits::stt::Whisper`] STT
//! contract, exactly like the sibling `whisper-cpp-plugin`. Downstream
//! consumers therefore cannot tell the two backends apart on the wire.
//!
//! The C++ side is built separately in `../vibeasr.cpp` and linked statically
//! through a small C shim (`csrc/vibeasr_api.{h,cpp}`); see `build.rs`.
//!
//! # Wire contract
//! * **input**: `RuntimeData::Audio` — f32 PCM, any rate/channel count.
//! * **streaming input**: feed audio chunks; send `RuntimeData::Json { "type":
//!   "flush" }` to finalize.
//! * **output (single-shot `process`)**: `RuntimeData::Json` —
//!   `{ "text": <full>, "language": <code>, "segments": [ { "text", "start",
//!   "end" } ] }` (times in seconds).
//! * **output (streaming `process_streaming`)**: one `RuntimeData::Json` per
//!   `TranscriptEvent` (`type` = partial/correction/final).
//!
//! # Rate handling (the one real difference from whisper.cpp)
//! whisper.cpp works at 16 kHz; VibeASR's VAE tokenizer expects **24 kHz** with
//! a 3200-sample compression ratio. The shared `WhisperStreamingState`
//! normalizes everything to 16 kHz internally (`WHISPER_SAMPLE_RATE`), so
//! [`VibeAsrCpp::decode_window`] resamples the 16 kHz window back up to the
//! model rate before handing it to the C shim. Single-shot `process()` skips
//! the round-trip and resamples the input directly to 24 kHz.
//!
//! # Timestamps
//! VibeASR's `text` prompt format emits a plain transcript with no per-segment
//! timings, so a decoded window becomes one `DecodedSegment` spanning the whole
//! window. That is all the shared partial-result state machine needs (it splits
//! on words). Use `"prompt_format": "json"` if you want the model itself to
//! emit Start/End/Speaker/Content keys in the text.
//!
//! # Backend
//! The BitNet I2_S kernels are CPU-only (that is the entire point of the
//! model — RTF < 1 on low-resource CPUs), so there is no GPU knob for the LM.
//! `use_gpu` only affects the VAE encoder.

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::Arc;

use async_trait::async_trait;
use parking_lot::Mutex;
use remotemedia_plugin_sdk::abi_stable::sabi_trait::TD_Opaque;
use remotemedia_plugin_sdk::abi_stable::std_types::{RErr, ROk, RResult, RString};
use remotemedia_plugin_sdk::adapter::StreamingNodeFfiAdapter;
use remotemedia_plugin_sdk::traits::runtime_context::InitializeContextRead;
use remotemedia_plugin_sdk::traits::streaming::AsyncStreamingNode;
use remotemedia_plugin_sdk::traits::stt::{
    DecodedSegment, Whisper, WhisperConfig, WhisperStreamingState, WHISPER_SAMPLE_RATE,
};
use remotemedia_plugin_sdk::types::{Error, RuntimeData};
use remotemedia_plugin_sdk::{FfiNodeBox, FfiNodeFactory, FfiNode_TO};
use rubato::{
    Resampler as RubatoResampler, SincFixedIn, SincInterpolationParameters, SincInterpolationType,
    WindowFunction,
};

use crate::vibeasr_bind::*;

mod vibeasr_bind;

/// Native input rate of the VibeVoice VAE speech tokenizer.
const VIBEASR_SAMPLE_RATE: u32 = 24_000;

const ERR_BUF: usize = 512;

// ---------------------------------------------------------------------------
// Raw-context holder. `vibeasr_context_t` owns a llama_context and a VAE
// context, neither of which is Send/Sync, and concurrent decode on one context
// is unsafe. Serialize all access behind a Mutex.
// ---------------------------------------------------------------------------
struct CtxHolder(Mutex<Option<*mut vibeasr_context>>);

// Safety: every use goes through the Mutex, so only one thread ever drives the
// underlying llama/VAE contexts at a time.
unsafe impl Send for CtxHolder {}
unsafe impl Sync for CtxHolder {}

/// Everything the C shim needs at init time.
#[derive(Clone)]
struct ModelParams {
    vae_model_path: String,
    lm_model_path: String,
    threads: i32,
    n_ctx: i32,
    n_batch: i32,
    max_tokens: i32,
    compress_ratio: i32,
    greedy: bool,
    temperature: f32,
    top_p: f32,
    use_gpu: bool,
}

impl CtxHolder {
    fn new() -> Self {
        CtxHolder(Mutex::new(None))
    }

    /// Load both models. Idempotent — returns early if already loaded.
    fn load(&self, p: &ModelParams) -> Result<(), String> {
        let mut guard = self.0.lock();
        if guard.is_some() {
            return Ok(());
        }

        let vae = CString::new(p.vae_model_path.as_str())
            .map_err(|_| "vae_model_path contained a NUL byte".to_string())?;
        let lm = CString::new(p.lm_model_path.as_str())
            .map_err(|_| "lm_model_path contained a NUL byte".to_string())?;

        let mut params = unsafe { vibeasr_default_params() };
        params.vae_model_path = vae.as_ptr();
        params.lm_model_path = lm.as_ptr();
        params.n_threads = p.threads;
        params.n_ctx = p.n_ctx;
        params.n_batch = p.n_batch;
        params.max_tokens = p.max_tokens;
        params.target_sample_rate = VIBEASR_SAMPLE_RATE as i32;
        params.compress_ratio = p.compress_ratio;
        params.greedy = p.greedy;
        params.temperature = p.temperature;
        params.top_p = p.top_p;
        params.use_gpu = p.use_gpu;

        let mut err = [0 as c_char; ERR_BUF];
        let ctx = unsafe { vibeasr_init(params, err.as_mut_ptr(), ERR_BUF) };
        if ctx.is_null() {
            return Err(format!("vibeasr_init failed: {}", cstr_or(&err, "unknown")));
        }
        *guard = Some(ctx);
        Ok(())
    }

    /// Transcribe mono f32 PCM already at [`VIBEASR_SAMPLE_RATE`].
    fn transcribe(
        &self,
        pcm: &[f32],
        context_info: Option<&str>,
        prompt_format: &str,
    ) -> Result<String, String> {
        let ctx = {
            let g = self.0.lock();
            match *g {
                Some(c) => c,
                None => return Err("vibeasr context not loaded".to_string()),
            }
        };

        // Energy gate: never spend a full LM decode on (near-)silence. Speech
        // RMS is ~1e-2..1e-1, so 1e-3 only trips on true silence and cannot
        // clip real speech. Without it the LM happily hallucinates text for a
        // silent window.
        if is_silence(pcm, 1e-3) {
            return Ok(String::new());
        }

        let ctx_cstr = context_info
            .filter(|s| !s.is_empty())
            .map(|s| CString::new(s).map_err(|_| "context_info had NUL".to_string()))
            .transpose()?;
        let fmt_cstr =
            CString::new(prompt_format).map_err(|_| "prompt_format had NUL".to_string())?;

        let mut out: *mut c_char = std::ptr::null_mut();
        let mut err = [0 as c_char; ERR_BUF];

        // Serialize the actual call: one decode at a time per context.
        let _guard = self.0.lock();
        let rc = unsafe {
            vibeasr_transcribe(
                ctx,
                pcm.as_ptr(),
                pcm.len() as i32,
                ctx_cstr.as_ref().map_or(std::ptr::null(), |c| c.as_ptr()),
                fmt_cstr.as_ptr(),
                &mut out,
                err.as_mut_ptr(),
                ERR_BUF,
            )
        };
        if rc != 0 {
            return Err(format!(
                "vibeasr_transcribe failed ({rc}): {}",
                cstr_or(&err, "unknown")
            ));
        }
        if out.is_null() {
            return Ok(String::new());
        }
        let text = unsafe { CStr::from_ptr(out) }
            .to_string_lossy()
            .into_owned();
        unsafe { vibeasr_free_string(out) };
        Ok(text.trim().to_string())
    }
}

impl Drop for CtxHolder {
    fn drop(&mut self) {
        if let Some(ctx) = self.0.get_mut().take() {
            unsafe { vibeasr_free(ctx) };
        }
    }
}

fn cstr_or(buf: &[c_char], fallback: &str) -> String {
    if buf[0] == 0 {
        return fallback.to_string();
    }
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

// ---------------------------------------------------------------------------
// VibeAsrCpp node
// ---------------------------------------------------------------------------

pub struct VibeAsrCpp {
    model: ModelParams,
    language: Option<String>,
    /// Hotword / prompt-context string — VibeASR's analogue of whisper.cpp's
    /// `initial_prompt`, injected into the chat prompt as "extra info".
    context_info: Option<String>,
    /// `"text"` (plain transcript) or `"json"` (Start/End/Speaker/Content).
    prompt_format: String,
    streaming_cfg: WhisperConfig,
    ctx: Arc<CtxHolder>,
    /// Partial-result accumulator shared with the `Whisper` trait impl.
    state: Mutex<WhisperStreamingState>,
}

impl VibeAsrCpp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        model: ModelParams,
        language: Option<String>,
        context_info: Option<String>,
        prompt_format: String,
        streaming_cfg: WhisperConfig,
    ) -> Self {
        Self {
            model,
            language,
            context_info,
            prompt_format,
            streaming_cfg,
            ctx: Arc::new(CtxHolder::new()),
            state: Mutex::new(WhisperStreamingState::default()),
        }
    }
}

#[async_trait]
impl AsyncStreamingNode for VibeAsrCpp {
    fn node_type(&self) -> &str {
        "VibeAsrCpp"
    }

    async fn initialize(&self, _ctx: &dyn InitializeContextRead) -> Result<(), Error> {
        self.ctx.load(&self.model).map_err(Error::Execution)
    }

    async fn process(&self, data: RuntimeData) -> Result<RuntimeData, Error> {
        let (samples, sample_rate, channels) = match data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                ..
            } => (samples.into_vec(), sample_rate, channels),
            other => {
                return Err(Error::InvalidData(format!(
                    "VibeAsrCpp expects RuntimeData::Audio, got {}",
                    runtime_data_kind(&other)
                )));
            }
        };

        if samples.is_empty() {
            return Err(Error::InvalidData("VibeAsrCpp got empty audio".to_string()));
        }

        let pcm = normalize_to_mono(&samples, sample_rate, channels, VIBEASR_SAMPLE_RATE);
        let duration = pcm.len() as f64 / VIBEASR_SAMPLE_RATE as f64;

        let text = self
            .ctx
            .transcribe(&pcm, self.context_info.as_deref(), &self.prompt_format)
            .map_err(Error::Execution)?;

        // VibeASR emits no per-segment timings in `text` mode; report the whole
        // utterance as one segment so the JSON shape matches the whisper node.
        let segments: Vec<serde_json::Value> = if text.is_empty() {
            Vec::new()
        } else {
            vec![serde_json::json!({ "text": text, "start": 0.0, "end": duration })]
        };

        Ok(RuntimeData::Json(serde_json::json!({
            "text": text,
            "language": self.language.clone().unwrap_or_else(|| "auto".to_string()),
            "segments": segments,
        })))
    }

    async fn process_streaming<F>(
        &self,
        data: RuntimeData,
        _session_id: Option<String>,
        mut callback: F,
    ) -> Result<usize, Error>
    where
        F: FnMut(RuntimeData) -> Result<(), Error> + Send,
    {
        // Flush sentinel: finalize the current hypothesis.
        if let RuntimeData::Json(value) = &data {
            let is_flush = value
                .get("type")
                .or_else(|| value.get("command"))
                .and_then(|v| v.as_str())
                == Some("flush");
            if is_flush {
                let final_event = {
                    let mut st = self.state.lock();
                    self.finalize(&mut st)?
                };
                if let Some(event) = final_event {
                    callback(RuntimeData::Json(serde_json::to_value(event).map_err(
                        |e| Error::Execution(format!("serialize transcript event: {e}")),
                    )?))?;
                    return Ok(1);
                }
                return Ok(0);
            }
        }

        let (samples, sample_rate, channels) = match data {
            RuntimeData::Audio {
                samples,
                sample_rate,
                channels,
                ..
            } => (samples.into_vec(), sample_rate, channels),
            // Pass through unexpected data types (e.g. control messages).
            other => {
                callback(other)?;
                return Ok(1);
            }
        };

        let events = {
            let mut st = self.state.lock();
            self.stream_audio(&mut st, &samples, sample_rate, channels)?
        };

        let mut count = 0;
        for event in events {
            callback(RuntimeData::Json(serde_json::to_value(event).map_err(
                |e| Error::Execution(format!("serialize transcript event: {e}")),
            )?))?;
            count += 1;
        }
        Ok(count)
    }
}

/// [`Whisper`] STT contract — the plugin reuses the shared partial-result state
/// machine verbatim; only `decode_window` is backend-specific.
impl Whisper for VibeAsrCpp {
    fn config(&self) -> WhisperConfig {
        self.streaming_cfg.clone()
    }

    fn decode_window(&self, samples: &[f32]) -> Result<Vec<DecodedSegment>, Error> {
        // The shared state machine hands us 16 kHz mono; VibeASR's VAE wants
        // 24 kHz, so resample up before inference. This hop is unavoidable
        // inside the node — a manifest-level `FastResampleNode` can't remove it,
        // because `WhisperStreamingState` renormalizes to 16 kHz internally.
        let pcm = resample(samples, WHISPER_SAMPLE_RATE, VIBEASR_SAMPLE_RATE);
        let text = self
            .ctx
            .transcribe(&pcm, self.context_info.as_deref(), &self.prompt_format)
            .map_err(Error::Execution)?;
        if text.is_empty() {
            return Ok(Vec::new());
        }
        let end_ms = (samples.len() as u64 * 1000) / WHISPER_SAMPLE_RATE as u64;
        Ok(vec![DecodedSegment {
            text,
            start_ms: 0,
            end_ms,
        }])
    }
}

/// Downmix interleaved multi-channel f32 PCM to mono by averaging channels,
/// then resample to `target_hz` if needed.
///
/// Prefer putting a `FastResampleNode` in front of this node in the manifest —
/// that is the pipeline's real resampler and it keeps streaming state across
/// chunks. This helper only exists so the node is still correct when handed
/// raw audio directly (single-shot `process`, tests, non-pipeline callers).
pub(crate) fn normalize_to_mono(
    samples: &[f32],
    sample_rate: u32,
    channels: u32,
    target_hz: u32,
) -> Vec<f32> {
    let ch = channels as usize;
    let mono = if ch <= 1 {
        samples.to_vec()
    } else {
        samples
            .chunks(ch)
            .map(|frame| frame.iter().sum::<f32>() / frame.len() as f32)
            .collect()
    };
    resample(&mono, sample_rate, target_hz)
}

/// One-shot sinc resample of mono f32 PCM via `rubato` — the same crate and
/// version `remotemedia-sdk-base`'s `FastResampleNode` uses, so quality matches
/// the pipeline resampler rather than being a hand-rolled approximation.
///
/// A dependency-isolated plugin can't call `FastResampleNode` itself (that
/// would pull `remotemedia-sdk-base`, and with it `remotemedia-core`, into the
/// plugin's cargo graph and defeat the isolation). Depending on `rubato`
/// directly is the isolation-preserving equivalent.
fn resample(input: &[f32], from_hz: u32, to_hz: u32) -> Vec<f32> {
    if from_hz == to_hz || from_hz == 0 || to_hz == 0 || input.is_empty() {
        return input.to_vec();
    }

    let params = SincInterpolationParameters {
        sinc_len: 256,
        f_cutoff: 0.95,
        interpolation: SincInterpolationType::Linear,
        oversampling_factor: 256,
        window: WindowFunction::BlackmanHarris2,
    };

    // Whole-utterance conversion: one call, no streaming state to carry.
    let mut resampler = match SincFixedIn::<f32>::new(
        to_hz as f64 / from_hz as f64,
        2.0,
        params,
        input.len(),
        1,
    ) {
        Ok(r) => r,
        // Degenerate ratio/length — pass the audio through untouched rather
        // than failing the whole decode.
        Err(_) => return input.to_vec(),
    };

    match resampler.process(&[input.to_vec()], None) {
        Ok(mut out) if !out.is_empty() => out.remove(0),
        _ => input.to_vec(),
    }
}

pub(crate) fn runtime_data_kind(d: &RuntimeData) -> &'static str {
    match d {
        RuntimeData::Audio { .. } => "Audio",
        RuntimeData::Video { .. } => "Video",
        RuntimeData::Image { .. } => "Image",
        RuntimeData::Json(_) => "Json",
        RuntimeData::Binary(_) => "Binary",
        RuntimeData::Text(_) => "Text",
        _ => "Other",
    }
}

/// Energy gate so (near-)silent windows never reach the LM decoder.
fn is_silence(pcm: &[f32], threshold: f32) -> bool {
    if pcm.is_empty() {
        return true;
    }
    let rms = (pcm.iter().map(|s| s * s).sum::<f32>() / pcm.len() as f32).sqrt();
    rms < threshold
}

// ---------------------------------------------------------------------------
// Factory
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct VibeAsrCppFactory;

impl FfiNodeFactory for VibeAsrCppFactory {
    fn node_type(&self) -> RString {
        RString::from("VibeAsrCpp")
    }

    fn create(&self, params: RString) -> RResult<FfiNodeBox, RString> {
        let params: serde_json::Value =
            serde_json::from_str(params.as_str()).unwrap_or(serde_json::json!({}));

        let vae_model_path = match params.get("vae_model_path").and_then(|v| v.as_str()) {
            Some(p) => p.to_string(),
            None => return RErr(RString::from("VibeAsrCpp params missing 'vae_model_path'")),
        };
        let lm_model_path = match params.get("lm_model_path").and_then(|v| v.as_str()) {
            Some(p) => p.to_string(),
            None => return RErr(RString::from("VibeAsrCpp params missing 'lm_model_path'")),
        };

        let model = ModelParams {
            vae_model_path,
            lm_model_path,
            threads: params.get("threads").and_then(|v| v.as_i64()).unwrap_or(4) as i32,
            n_ctx: params
                .get("n_ctx")
                .and_then(|v| v.as_i64())
                .unwrap_or(16_384) as i32,
            n_batch: params
                .get("n_batch")
                .and_then(|v| v.as_i64())
                .unwrap_or(2048) as i32,
            max_tokens: params
                .get("max_tokens")
                .and_then(|v| v.as_i64())
                .unwrap_or(16_384) as i32,
            compress_ratio: params
                .get("compress_ratio")
                .and_then(|v| v.as_i64())
                .unwrap_or(3200) as i32,
            greedy: params
                .get("greedy")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            temperature: params
                .get("temperature")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.7) as f32,
            top_p: params.get("top_p").and_then(|v| v.as_f64()).unwrap_or(0.9) as f32,
            // VAE only; the BitNet LM is CPU-only by design.
            use_gpu: params
                .get("use_gpu")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };

        let language = params
            .get("language")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        // Accept `initial_prompt` as an alias so pipelines can swap this node
        // for `WhisperCpp` without rewriting their config.
        let context_info = params
            .get("context_info")
            .or_else(|| params.get("initial_prompt"))
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let prompt_format = params
            .get("prompt_format")
            .and_then(|v| v.as_str())
            .unwrap_or("text")
            .to_string();
        if prompt_format != "text" && prompt_format != "json" {
            return RErr(RString::from(format!(
                "VibeAsrCpp prompt_format must be 'text' or 'json', got '{prompt_format}'"
            )));
        }

        let mut streaming_cfg = WhisperConfig {
            language: language.clone().unwrap_or_else(|| "auto".to_string()),
            task: "transcribe".to_string(),
            ..Default::default()
        };
        if let Some(v) = params.get("streaming").and_then(|v| v.as_bool()) {
            streaming_cfg.streaming = v;
        }
        if let Some(v) = params
            .get("streaming_decode_interval_ms")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_decode_interval_ms = v as u32;
        }
        if let Some(v) = params.get("streaming_overlap_ms").and_then(|v| v.as_u64()) {
            streaming_cfg.streaming_overlap_ms = v as u32;
        }
        if let Some(v) = params
            .get("streaming_max_window_ms")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_max_window_ms = v as u32;
        }
        if let Some(v) = params
            .get("streaming_agreement_updates")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_agreement_updates = v as usize;
        }
        if let Some(v) = params
            .get("streaming_trailing_guard_words")
            .and_then(|v| v.as_u64())
        {
            streaming_cfg.streaming_trailing_guard_words = v as usize;
        }
        if let Err(e) = streaming_cfg.validate() {
            return RErr(RString::from(format!("VibeAsrCpp config invalid: {e}")));
        }

        ROk(FfiNode_TO::from_value(
            StreamingNodeFfiAdapter::new(VibeAsrCpp::new(
                model,
                language,
                context_info,
                prompt_format,
                streaming_cfg,
            )),
            TD_Opaque,
        ))
    }
}

remotemedia_plugin_sdk::plugin_export!(VibeAsrCppFactory);
