#pragma once

#include "brosoundml/audio.h"

#include <brotensor/tensor.h>

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace brosoundml {

// ─── YuE2-3B (song generation: lyrics + style -> score -> semantic -> latents) ─
//
// YuE2 (m-a-p, 2026) is one AR–NAR Mixture-of-Transformers backbone: every
// layer carries two attention projections and two MLPs, an AR path (causal,
// KV cached, next-token over a 184704-way vocabulary) and a NAR path (flow
// matching over 64-dim acoustic latents). Shape: Qwen3-like, 2048 hidden,
// 28 layers, GQA 16/8, head_dim 128, q/k RMSNorm, RoPE theta 1e6, SwiGLU 6144,
// 24576 context. Weights are BF16 (CC BY-NC 4.0, data shipped with
// attribution). Pipeline — the order brosoundml drives it, matching the
// reference yue2 package (protocol "yue2-native-v1"):
//
//   1. Plan        (cot = Full / Melody) AR sampling of an ABC score after
//                  [EOD] instruction+[Tags]style+[Lyrics]lyrics [ABC_START].
//                  Skipped when an ABC is supplied or cot = Off.
//   2. Semantic    AR sampling of codec tokens (25 Hz, 32768 codes) after the
//                  plan prefix [... ABC_END MUSIC_START], with optional CFG
//                  against a negative prefix (instruction only + same ABC).
//   3. Synthesize  NAR flow matching: the AR prefix (prompt + codec tokens)
//                  is prefilled once per chunk on the AR path, then a
//                  midpoint ODE (ode_steps) integrates noise -> latents on the
//                  NAR path, attending to that cached prefix.
//   4. Decode      NOT in this module. The YuE2 VAE (yue2_vae.h) turns the
//                  latents into 48 kHz stereo; a binding chains on_latents
//                  into its streaming decoder.
//
// ── Contract with the VAE / binding (do not change without telling them) ──
//   * Latents are frame-major float[frames * 64], i.e. [frame][channel], at
//     25 Hz, already in VAE-input space: exactly what the VAE decoder eats
//     (the reference passes NAR output to vae.decode with no scale/shift).
//   * on_latents emits only FINAL frames: frame0 starts at 0, is monotonic
//     and contiguous across calls, and no frame is ever re-emitted.
//   * on_done fires exactly once per generate() that reached synthesis or
//     was cancelled/failed after starting — after the last on_latents — so a
//     streaming decoder knows to flush its held-back halo. `cancelled` /
//     `error` say why it ended early.
//   * generate() never touches the VAE.

enum class Yue2Cot { Off, Melody, Full };

// Weights the AR decode (one token per forward: plan and semantic sampling)
// reads. Decode is weight-bandwidth bound, so its speed is the bytes per
// token. Bf16 = the checkpoint's. Int8 / Fp8 = weight-only quantised copies,
// one FP32 scale per output row (INT8 symmetric +-127, or FP8 E4M3), of every
// layer's AR q/k/v/o/gate/up/down and of lm_head; activations, accumulation
// and everything else stay as in Bf16. The NAR path and the VAE always use
// the BF16 weights. With Int8 / Fp8 the AR path's BF16 originals are dropped
// once quantised (keep_bf16_ar = false, the default): prefill dequantizes one
// matrix at a time into a shared scratch, so it runs on the same weights the
// decode reads, and the model holds ~3.5 GB less than with both copies.
// Int8 by default (ABC plan ~1.6x faster); Bf16 is the reference-parity
// choice, the one to pass when comparing with the PyTorch model.
enum class Yue2ArWeights { Bf16, Int8, Fp8 };

struct Yue2LoadOptions {
    Yue2ArWeights ar_weights = Yue2ArWeights::Int8;
    bool keep_bf16_ar = false;   // keep the BF16 AR weights beside the quantised copies (prefill reads them)
};

// One AR stage's sampling (protocol.Sampling). Defaults are the semantic
// stage's; Yue2Params::abc_sampling defaults to the ABC preset.
struct Yue2Sampling {
    float temperature        = 1.0f;   // 0 = greedy
    float top_p              = 0.95f;
    int   top_k              = 100;
    float repetition_penalty = 1.2f;   // windowed, sign-aware (logit<0 ? *a : /a)
    int   penalty_window     = 50;     // 1..100 most recent tokens
    int   min_tokens         = 200;    // end token masked before this
    int   max_tokens         = 9000;
    // Not protocol: after `end_bias_after` tokens (0 = never) the end
    // token's logit gains `end_bias_per_token` per token past it, so a song
    // that has outrun its plan ends (Yue2Params::semantic_length_guard).
    int   end_bias_after     = 0;
    float end_bias_per_token = 0.0f;
};

enum class Yue2Stage { Plan, Semantic, Synthesize };

// ── Residual-stream steering + capture (interpretability seam) ──────────────
// Both act on the residual stream AFTER a decoder layer (its MLP add — the
// stream layer + 1 reads), on the AR path (plan / semantic stages) and the
// NAR path (synthesis). Empty = off; when off the forward is unchanged and
// pays nothing. Like QwenTtsSampling::voice_steer, a delta is plain host
// floats of hidden_size (2048) width.
struct Yue2Steer {
    bool nar = false;          // false: AR path, true: NAR path
    int  layer = 0;            // 0 .. 27
    // hidden floats: added at every position. rows * hidden floats with
    // per_position: row r is added at position pos0 + r (AR: absolute token
    // position in the stage's sequence; NAR: absolute latent frame), rows
    // outside a forward's positions are ignored.
    std::vector<float> delta;
    float scale = 1.0f;
    bool  per_position = false;
    int   pos0 = 0;
    bool  plan = true, semantic = true;   // AR stages it applies to
};

struct Yue2Capture {
    std::vector<int> layers;              // AR + NAR layers to report (empty = off)
    bool plan = true, semantic = true;    // AR stages reported (branch 0 = conditional)
    // NAR velocity evaluations to report, counted per chunk/window from 0
    // (2 per ODE step: step s = evals 2s, 2s+1). Empty = no NAR capture.
    std::vector<int> nar_evals;
};

// One captured residual block (pointer valid during the callback only).
struct Yue2Hidden {
    Yue2Stage stage = Yue2Stage::Plan;
    int layer = 0;
    int pos0 = 0;          // AR: first token position; NAR: first latent frame
    int rows = 0;          // positions in `data`
    int hidden = 0;        // floats per row
    int nar_eval = -1;     // NAR: velocity evaluation within its chunk
    const float* data = nullptr;   // rows * hidden, FP32
};

struct Yue2Params {
    std::string style;                 // "[Tags]" text (ignored when tag_embeds is non-empty)
    // Optional continuous [Tags] embedding block: K * 2048 FP32 floats (1 <= K <= 64).
    // Injected directly into the [Tags] token slots right after embed_tokens before
    // layer 0 on the conditional branch (plan, semantic, and NAR prefill), leaving
    // generated ABC and codec tokens unperturbed.
    std::vector<float> tag_embeds;
    std::string lyrics;                // "[Lyrics]" text (sections like [verse])
    Yue2Cot     cot  = Yue2Cot::Full;
    std::string abc;                   // non-empty: use this score, skip planning
    std::uint64_t seed = 831001;       // each AR stage reseeds with it; NAR noise too
    float cfg_scale = -1.0f;           // < 0: protocol default (1.0 Full/Melody, 1.01 Off)

    Yue2Sampling abc_sampling{0.7f, 0.9f, 30, 1.005f, 100, 32, 4096};
    Yue2Sampling semantic_sampling{};

    // Speculative ABC planning: each decode forward also verifies up to this
    // many draft tokens copied from earlier in the prompt + score (prompt
    // lookup: what followed the latest earlier match of the last few tokens),
    // accepted by standard speculative sampling, so the plan's distribution
    // is exactly the one-token sampler's (a seed draws a different plan from
    // the one-token path's, though; greedy is the same plan). 0 = off (the
    // one-token path), at most 7; 5 by default. CUDA or the CPU.
    int abc_draft_tokens = 5;

    int ode_steps = 32;                // midpoint steps per chunk
    // NAR chunking. 0 = the protocol's chunks (chunk_ranges over the 24576
    // context: in practice one chunk per song, so latents arrive only after
    // all semantic tokens). > 0 = streaming mode: synthesize each window of
    // this many frames as soon as its semantic tokens exist (a quality /
    // latency trade-off; see docs).
    int nar_chunk_frames = 0;

    bool run_semantic   = true;        // false: stop after the plan
    bool run_synthesize = true;        // false: stop after semantic tokens

    std::vector<Yue2Steer> steer;      // residual-stream steering (empty = off)
    Yue2Capture capture;               // residual capture -> Yue2Callbacks::on_hidden

    // Reuse the semantic stage's KV cache for synthesis instead of prefilling
    // prompt + codec again (generate() only; protocol chunks and the prompt
    // part of streaming windows). Same weights and positions, so the K/V
    // differ from a fresh prefill only by kernel rounding.
    bool reuse_prefix_kv = true;

    // Song length guard (not protocol). The plan's length is estimated from
    // its ABC (the vocal voice's bars, M: and Q:; normal songs end within
    // ~1.03x of it). Past 1.15x the end token's logit gains 0.04 per token
    // (+1 a second), and the song is cut at 1.5x (at least + 20 s): a song a
    // strong semantic steer keeps from ending (|scale| >= 3 ran to 9000
    // tokens) ends instead. Songs that end on their own are unchanged. No
    // effect without an ABC (cot = Off) or with semantic_sampling's own
    // end_bias_after set.
    bool semantic_length_guard = true;

    // Test seam: uniforms for the AR token draws (one per sampled token, in
    // order; plan first, then semantic) replacing the seeded generator, and
    // the NAR noise (frames * 64) replacing the seed's torch CPU draw.
    std::vector<double> test_uniforms;
    std::vector<float>  test_noise;
};

// Stage results, also the seams a lab drives stage by stage.
struct Yue2Plan {
    std::string          abc;          // empty for cot = Off
    std::vector<int32_t> abc_ids;
    std::vector<int32_t> prefix;       // token prefix for the semantic stage
    bool truncated = false;            // hit max_tokens without ABC_END
};

struct Yue2Timing {
    double plan_seconds = 0, semantic_seconds = 0, synth_seconds = 0;
    double plan_ttft = 0, semantic_ttft = 0;     // first token after prefill
    int    plan_tokens = 0, semantic_tokens = 0;
    double plan_tps = 0, semantic_tps = 0;
    int    plan_forwards = 0;            // decode forwards of the plan (< tokens with drafts)
    // generate() only: wall time from the call to the first on_latents, and
    // the NAR seconds spent per second of audio synthesized.
    double first_latent_seconds = 0;
    double nar_seconds_per_audio_second = 0;
};

struct Yue2Result {
    Yue2Plan             plan;
    std::vector<int32_t> semantic;     // codec ids 0..32767 (CODEC_OFFSET removed)
    bool                 semantic_truncated = false;
    std::vector<float>   latents;      // frames * 64, frame-major
    int                  frames = 0;
    Yue2Timing           timing;
    bool                 cancelled = false;
};

// ── Editing a song (yue2_edit.cpp) ──────────────────────────────────────────
// A song is its semantic tokens and its latents, both one per frame (25 fps),
// so an edit is two steps: splice() makes the new tokens, inpaint() the new
// latents for the frames that changed, every other frame's kept.
//
// splice: the song is A + M + B (+ C). A is kept (fed as the song's opening:
// it is what the model has heard), M is sampled new for exactly
// `middle_frames`, B is kept and must follow M, C is sampled on until the song
// ends. Several Ms are drawn (seeds seed, seed + 1, ...) and each is scored by
// how likely the model finds B's opening after it (B's first score_frames,
// teacher-forced): the one B follows best is kept. Every editing move is one:
//   regenerate a span     A = song[0, a), M = b - a frames, B = song[b, T)
//   cut a span out        A = song[0, a), M = 0 (or a short bridge), B = song[b, T)
//   extend / "like this"  A = a clip, M = 0, no B, continue: a song from it
//   a clip in a new song  no A, M = where it goes, B = the clip, continue
struct Yue2Splice {
    std::vector<int32_t> before;       // A: codec ids (0..32767)
    std::vector<int32_t> after;        // B: codec ids (may be empty)
    int  middle_frames = 0;            // M's length (0 = A then B directly)
    int  candidates = 4;               // Ms drawn (1 with no B to score them by, or M = 0)
    int  score_frames = 125;           // B's frames scored (5 s)
    bool continue_after = false;       // sample C after A + M + B until the song ends
};

struct Yue2SpliceResult {
    std::vector<int32_t> semantic;     // A + M + B (+ C)
    int middle0 = 0;                   // M = [middle0, after0)
    int after0 = 0;                    // B = [after0, after0 + B), C after it
    int chosen = 0;                    // the M kept
    std::vector<float> scores;         // per M: mean NLL of B's scored frames (nats; lower = B follows better)
    std::vector<std::vector<int32_t>> middles;   // every M drawn, by candidate
    bool truncated = false;            // C hit the token budget without ending
    bool cancelled = false;            // cancel() stopped it (semantic then holds nothing)
};

struct Yue2Callbacks {
    // Residual blocks requested by Yue2Params::capture. Yue2Hidden::data is
    // valid only during the call; copy what you keep.
    std::function<void(const Yue2Hidden&)> on_hidden;
    // ABC text as it is sampled (UTF-8 pieces; may split a code point only at
    // token boundaries the tokenizer produces — the binding buffers).
    std::function<void(const std::string& piece, int32_t token)> on_abc;
    // Each sampled codec id (0..32767), in order.
    std::function<void(int32_t code)> on_semantic;
    // Final latent frames [frame0, frame0 + frames), frame-major * 64.
    std::function<void(int frame0, int frames, const float* data)> on_latents;
    // Progress within a stage: tokens so far / budget, or ODE steps done /
    // total over all chunks.
    std::function<void(Yue2Stage stage, int done, int total)> on_progress;
    // Exactly once, last. `error` empty unless generate() is about to throw.
    std::function<void(bool cancelled, const std::string& error)> on_done;
};

// Unsupervised PCA basis of YuE2-3B's model.embed_tokens.weight (yue2_directions.cpp).
struct Yue2EmbedBasis {
    int hidden = 2048;
    int default_slots = 12;
    float target_rms = 0.0f;
    std::vector<float> mean;                  // 2048
    std::vector<std::vector<float>> pcs;      // 8 x 2048 unit PCs
    static const Yue2EmbedBasis& builtin_ref();
};

class Yue2 {
public:
    Yue2();
    ~Yue2();
    Yue2(Yue2&&) noexcept;
    Yue2& operator=(Yue2&&) noexcept;
    Yue2(const Yue2&) = delete;
    Yue2& operator=(const Yue2&) = delete;

    // config.json, model.safetensors and qwen.tiktoken from `model_dir`
    // (the YuE2-3B folder), weights on `device`. Throws std::runtime_error.
    void load(const std::string& model_dir,
              brotensor::Device device = brotensor::Device::CUDA,
              const Yue2LoadOptions& options = {});

    // The whole pipeline up to latents (see Yue2Params::run_*). `cancel` is
    // polled per token and per ODE step; a cancel returns what exists with
    // result.cancelled set (and fires on_done(true, "")).
    Yue2Result generate(const Yue2Params& params,
                        const Yue2Callbacks& callbacks = {},
                        const CancelCheck& cancel = {}) const;

    // Stage seams, for a lab that edits between stages (e.g. edit the ABC,
    // re-roll semantic with a new seed, re-synthesize with other ode_steps).
    Yue2Plan plan(const Yue2Params& params, const Yue2Callbacks& callbacks = {},
                  const CancelCheck& cancel = {}) const;
    std::vector<int32_t> semantic(const Yue2Params& params, const Yue2Plan& plan,
                                  const Yue2Callbacks& callbacks = {},
                                  const CancelCheck& cancel = {},
                                  bool* truncated = nullptr) const;
    // plan() and semantic() never fire on_done; synthesize() fires on_latents
    // per chunk/window and then on_done exactly once (also on cancel, and with
    // the error before it throws), as generate() does.
    std::vector<float> synthesize(const Yue2Params& params, const Yue2Plan& plan,
                                  const std::vector<int32_t>& semantic,
                                  const Yue2Callbacks& callbacks = {},
                                  const CancelCheck& cancel = {}) const;

    // Editing (see Yue2Splice). splice() samples with the plan's semantic
    // prefix and p's semantic sampling, CFG and steers; on_semantic reports
    // every token it samples (all candidates), on_progress tokens done / the
    // M + score budget (C counts on past it).
    Yue2SpliceResult splice(const Yue2Params& params, const Yue2Plan& plan, const Yue2Splice& splice,
                            const Yue2Callbacks& callbacks = {}, const CancelCheck& cancel = {}) const;
    // Re-synthesize latent frames [a, b) of a song whose other frames are
    // kept: `latents` holds all semantic.size() frames (frame-major * 64;
    // those in [a, b) are ignored) and comes back with [a, b) solved. Each
    // window is inpainted between the kept frames around it, with enough of
    // them (up to 1000 frames a window) that a short span solves at the
    // loudness a whole song does; a span over 975 frames is tiled. Noise is
    // p.seed's. on_progress counts ODE steps; on_latents / on_done are not called.
    std::vector<float> inpaint(const Yue2Params& params, const Yue2Plan& plan, const std::vector<int32_t>& semantic,
                               std::vector<float> latents, int a, int b, const Yue2Callbacks& callbacks = {},
                               const CancelCheck& cancel = {}) const;

    std::vector<int32_t> tokenize(const std::string& text) const;
    std::string detokenize(const std::vector<int32_t>& ids) const;
    // Direct embedding-layer lookup helpers for continuous [Tags] conditioning:
    // embed_tags encodes `text` and returns `slots` x 2048 FP32 rows (resampled/tiled
    // from its token embeddings; slots <= 0 returns natural token length).
    std::vector<float> embed_tags(const std::string& text, int slots = 12) const;
    // embed_codecs subsamples `slots` codec ids (0..32767), looks up their rows in
    // embed_tokens (+ CODEC_OFFSET), and RMS-matches each row to target_rms.
    std::vector<float> embed_codecs(const std::vector<int32_t>& codec_ids, int slots = 12) const;

    bool loaded() const;
    brotensor::Device device() const;

    static constexpr int kHiddenDim = 2048;
    static constexpr int kLatentDim = 64;
    static constexpr int kFrameRate = 25;

private:
    friend class Yue2Stream;   // yue2_stream.h drives the stages directly
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace brosoundml
