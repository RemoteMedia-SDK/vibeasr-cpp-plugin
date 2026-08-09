// Implementation of the VibeASR C shim. See vibeasr_api.h for the rationale.
//
// This is a faithful reduction of VibeASR.cpp's `src/asr_server.cpp`
// `process_chunk()` to a library call: the stdin/stdout line protocol and the
// file-loading step are dropped (the Rust plugin already has PCM in memory).

#include "vibeasr_api.h"

#include "vae.h"
#include "llama.h"
#include "ggml.h"

#include "prompt_builder.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct vibeasr_context {
    vibeasr_params  params;
    vae_model_t *   vae_model = nullptr;
    vae_context_t * vae_ctx   = nullptr;
    llama_model *   lm_model  = nullptr;
    llama_context * lm_ctx    = nullptr;
};

static void set_err(char * err, size_t err_len, const char * msg) {
    if (!err || err_len == 0) {
        return;
    }
    std::snprintf(err, err_len, "%s", msg);
}

extern "C" struct vibeasr_params vibeasr_default_params(void) {
    struct vibeasr_params p;
    p.vae_model_path      = nullptr;
    p.lm_model_path       = nullptr;
    p.n_threads           = 4;
    p.n_ctx               = 16384;
    p.n_batch             = 2048;
    p.max_tokens          = 16384;
    p.target_sample_rate  = 24000;
    p.compress_ratio      = 3200;
    p.greedy              = false;
    p.temperature         = 0.7f;
    p.top_p               = 0.9f;
    p.use_gpu             = false;
    return p;
}

extern "C" vibeasr_context_t * vibeasr_init(struct vibeasr_params params, char * err, size_t err_len) {
    if (!params.vae_model_path || !params.lm_model_path) {
        set_err(err, err_len, "vae_model_path and lm_model_path are required");
        return nullptr;
    }

    auto * ctx = new vibeasr_context();
    ctx->params = params;

    // --- VAE tokenizer -----------------------------------------------------
    struct vae_model_params vae_mparams = vae_model_default_params();
    vae_mparams.n_threads = params.n_threads;
    vae_mparams.use_gpu   = params.use_gpu;

    ctx->vae_model = vae_load_model_from_file(params.vae_model_path, vae_mparams);
    if (!ctx->vae_model) {
        set_err(err, err_len, "failed to load VAE model");
        delete ctx;
        return nullptr;
    }

    struct vae_context_params vae_cparams = vae_context_default_params();
    vae_cparams.n_threads = params.n_threads;
    ctx->vae_ctx = vae_new_context_with_model(ctx->vae_model, vae_cparams);
    if (!ctx->vae_ctx) {
        set_err(err, err_len, "failed to create VAE context");
        vae_free_model(ctx->vae_model);
        delete ctx;
        return nullptr;
    }

    // --- BitNet LM ---------------------------------------------------------
    llama_backend_init();
    llama_numa_init(GGML_NUMA_STRATEGY_DISABLED);
    // Silence llama.cpp's chatter; the plugin surfaces its own errors.
    llama_log_set([](enum ggml_log_level, const char *, void *) {}, nullptr);

    llama_model_params lm_mparams = llama_model_default_params();
    lm_mparams.n_gpu_layers = 0;  // I2_S BitNet kernels are CPU-only
#ifdef _WIN32
    lm_mparams.use_mmap = false;
#endif

    ctx->lm_model = llama_load_model_from_file(params.lm_model_path, lm_mparams);
    if (!ctx->lm_model) {
        set_err(err, err_len, "failed to load LM model");
        vae_free(ctx->vae_ctx);
        vae_free_model(ctx->vae_model);
        delete ctx;
        return nullptr;
    }

    llama_context_params lm_cparams = llama_context_default_params();
    lm_cparams.n_ctx           = params.n_ctx;
    lm_cparams.n_batch         = params.n_batch;
    lm_cparams.n_threads       = params.n_threads;
    lm_cparams.n_threads_batch = params.n_threads;

    ctx->lm_ctx = llama_new_context_with_model(ctx->lm_model, lm_cparams);
    if (!ctx->lm_ctx) {
        set_err(err, err_len, "failed to create LM context");
        llama_free_model(ctx->lm_model);
        vae_free(ctx->vae_ctx);
        vae_free_model(ctx->vae_model);
        delete ctx;
        return nullptr;
    }

    return ctx;
}

extern "C" void vibeasr_free(vibeasr_context_t * ctx) {
    if (!ctx) {
        return;
    }
    if (ctx->lm_ctx)    llama_free(ctx->lm_ctx);
    if (ctx->lm_model)  llama_free_model(ctx->lm_model);
    if (ctx->vae_ctx)   vae_free(ctx->vae_ctx);
    if (ctx->vae_model) vae_free_model(ctx->vae_model);
    llama_backend_free();
    delete ctx;
}

extern "C" void vibeasr_free_string(char * s) {
    std::free(s);
}

extern "C" int32_t vibeasr_transcribe(
    vibeasr_context_t * ctx,
    const float * pcm,
    int32_t n_samples,
    const char * context_info,
    const char * prompt_format,
    char ** out_text,
    char * err,
    size_t err_len) {

    if (!ctx || !pcm || n_samples <= 0 || !out_text) {
        set_err(err, err_len, "invalid arguments to vibeasr_transcribe");
        return -1;
    }
    *out_text = nullptr;

    const auto & params = ctx->params;

    const int acoustic_dim = vae_model_acoustic_dim(ctx->vae_model);
    const int semantic_dim = vae_model_semantic_dim(ctx->vae_model);
    const int32_t expected_frames =
        (n_samples + params.compress_ratio - 1) / params.compress_ratio;

    // --- VAE encode (acoustic + semantic) ----------------------------------
    std::vector<float> acoustic(static_cast<size_t>(expected_frames) * acoustic_dim);
    float acoustic_ms = 0.0f;
    int32_t acoustic_frames = vae_encode_acoustic_with_timing(
        ctx->vae_ctx, pcm, n_samples, acoustic.data(), &acoustic_ms);
    if (acoustic_frames < 0) {
        set_err(err, err_len, "VAE acoustic encoding failed");
        return -2;
    }
    acoustic.resize(static_cast<size_t>(acoustic_frames) * acoustic_dim);

    std::vector<float> semantic(static_cast<size_t>(expected_frames) * semantic_dim);
    float semantic_ms = 0.0f;
    int32_t semantic_frames = vae_encode_semantic_with_timing(
        ctx->vae_ctx, pcm, n_samples, semantic.data(), &semantic_ms);
    if (semantic_frames < 0) {
        set_err(err, err_len, "VAE semantic encoding failed");
        return -3;
    }
    semantic.resize(static_cast<size_t>(semantic_frames) * semantic_dim);

    const int n_frames = std::min(acoustic_frames, semantic_frames);

    // --- Prompt ------------------------------------------------------------
    const float duration_sec =
        static_cast<float>(n_samples) / static_cast<float>(params.target_sample_rate);
    const std::string ctx_info = context_info ? context_info : "";
    const std::string fmt      = prompt_format ? prompt_format : "text";

    prompt_builder::PromptTokens prompt = prompt_builder::build_prompt(
        ctx->lm_model, n_samples, params.compress_ratio, duration_sec, ctx_info, fmt);
    if (prompt.tokens.empty()) {
        set_err(err, err_len, "failed to build prompt");
        return -4;
    }
    const int n_prompt_tokens = static_cast<int>(prompt.tokens.size());

    // Each call is an independent utterance.
    llama_kv_cache_clear(ctx->lm_ctx);

    const int pos = prompt_builder::prefill_segmented(
        ctx->lm_model, ctx->lm_ctx, prompt,
        acoustic.data(), acoustic_dim,
        semantic.data(), semantic_dim,
        n_frames, params.n_batch);
    if (pos < 0) {
        set_err(err, err_len, "segmented prefill failed");
        return -5;
    }

    // --- Sampler -----------------------------------------------------------
    llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.greedy) {
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(smpl, llama_sampler_init_top_k(40));
        llama_sampler_chain_add(smpl, llama_sampler_init_top_p(params.top_p, 1));
        llama_sampler_chain_add(smpl, llama_sampler_init_temp(params.temperature));
        llama_sampler_chain_add(smpl, llama_sampler_init_dist(42));
    }

    const llama_token EOG_IM_END    = 151645;
    const llama_token EOG_ENDOFTEXT = 151643;
    const llama_token im_start_id   = 151644;

    // --- Autoregressive decode --------------------------------------------
    std::vector<llama_token> generated;
    int cur_pos   = n_prompt_tokens;
    int n_decoded = 0;

    llama_token new_token = llama_sampler_sample(smpl, ctx->lm_ctx, -1);
    llama_sampler_accept(smpl, new_token);
    generated.push_back(new_token);
    n_decoded++;

    while (n_decoded < params.max_tokens) {
        if (new_token == EOG_IM_END || new_token == EOG_ENDOFTEXT) {
            break;
        }
        llama_batch batch = llama_batch_get_one(&new_token, 1, cur_pos, 0);
        if (llama_decode(ctx->lm_ctx, batch) != 0) {
            break;
        }
        cur_pos++;
        new_token = llama_sampler_sample(smpl, ctx->lm_ctx, -1);
        llama_sampler_accept(smpl, new_token);
        generated.push_back(new_token);
        n_decoded++;
    }

    llama_sampler_free(smpl);

    // --- Strip the assistant header and the EOG token ----------------------
    int content_start = 0;
    if (generated.size() >= 3 && generated[0] == im_start_id) {
        content_start = 1;
        std::string piece = prompt_builder::token_to_piece(ctx->lm_model, generated[1], true);
        if (piece == "assistant") {
            content_start = 2;
            if (content_start < static_cast<int>(generated.size())) {
                piece = prompt_builder::token_to_piece(ctx->lm_model, generated[content_start], true);
                if (piece == "\n") {
                    content_start = 3;
                }
            }
        }
    }
    int content_end = static_cast<int>(generated.size());
    if (content_end > content_start) {
        const llama_token last = generated[content_end - 1];
        if (last == EOG_IM_END || last == EOG_ENDOFTEXT) {
            content_end--;
        }
    }

    std::string text;
    if (content_end > content_start) {
        std::vector<llama_token> content(generated.begin() + content_start,
                                         generated.begin() + content_end);
        text = prompt_builder::detokenize(ctx->lm_model, content, false);
    }

    char * buf = static_cast<char *>(std::malloc(text.size() + 1));
    if (!buf) {
        set_err(err, err_len, "out of memory");
        return -6;
    }
    std::memcpy(buf, text.c_str(), text.size() + 1);
    *out_text = buf;
    return 0;
}
