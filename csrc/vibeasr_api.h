// Minimal C API over the VibeASR.cpp pipeline (VAE encoder + BitNet LM).
//
// Upstream VibeASR.cpp only ships `vae.h` (the tokenizer half) plus two
// header-only C++ helpers (`utils/prompt_builder.h`, `utils/audio_io.h`) that
// are stitched together inside `demo/asr_infer.cpp` / `src/asr_server.cpp`
// `main()`. There is no library-level entry point for "PCM in, text out", so
// this shim reproduces that pipeline behind a stable C ABI that the Rust
// plugin can bindgen + link statically.
//
// Everything here is CPU-only and mirrors upstream defaults:
//   * audio is expected as mono f32 at `target_sample_rate` (24 kHz default),
//   * `compress_ratio` (3200) frames the speech-pad region,
//   * the LM is prefilled segmented (text | VAE embeddings | text) and decoded
//     autoregressively until <|im_end|> / <|endoftext|>.
#ifndef VIBEASR_API_H
#define VIBEASR_API_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct vibeasr_context vibeasr_context_t;

struct vibeasr_params {
    const char * vae_model_path;  // required
    const char * lm_model_path;   // required
    int32_t n_threads;            // default 4
    int32_t n_ctx;                // default 16384
    int32_t n_batch;              // default 2048
    int32_t max_tokens;           // default 16384
    int32_t target_sample_rate;   // default 24000
    int32_t compress_ratio;       // default 3200
    bool    greedy;               // default false (top-k/top-p sampling)
    float   temperature;          // default 0.7
    float   top_p;                // default 0.9
    bool    use_gpu;              // VAE only; the LM stays on CPU (BitNet kernels)
};

struct vibeasr_params vibeasr_default_params(void);

// Load both models. Returns NULL on failure; `err` (optional, size `err_len`)
// receives a NUL-terminated reason.
vibeasr_context_t * vibeasr_init(struct vibeasr_params params, char * err, size_t err_len);

void vibeasr_free(vibeasr_context_t * ctx);

// Transcribe mono f32 PCM at `params.target_sample_rate`.
//
// `context_info` (nullable) is the hotword / prompt-context string — the
// VibeASR equivalent of whisper.cpp's `initial_prompt`.
// `prompt_format` is "text" (plain transcript) or "json" (Start/End/Speaker/
// Content keys); NULL means "text".
//
// On success returns 0 and sets `*out_text` to a heap string owned by the
// caller (free with `vibeasr_free_string`). On failure returns non-zero and
// fills `err`.
int32_t vibeasr_transcribe(
    vibeasr_context_t * ctx,
    const float * pcm,
    int32_t n_samples,
    const char * context_info,
    const char * prompt_format,
    char ** out_text,
    char * err,
    size_t err_len);

void vibeasr_free_string(char * s);

#ifdef __cplusplus
}
#endif

#endif  // VIBEASR_API_H
