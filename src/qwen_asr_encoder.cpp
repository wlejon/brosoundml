#include "qwen_asr_encoder.h"

#include "mel_slaney.h"
#include "qwen_tts_device.h"   // qtd:: device-neutral helpers (model-agnostic)
#include "weight_upload.h"

#include <brotensor/detail/cpu/thread_pool.h>
#include <brotensor/ops.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace brosoundml {

namespace {

namespace bt = brotensor;
namespace sf = brotensor::safetensors;

[[noreturn]] void fail(const std::string& msg) {
    throw std::runtime_error("brosoundml: QwenAsrEncoder: " + msg);
}

template <typename Source>
const sf::TensorView& need(const Source& f, const std::string& name) {
    const sf::TensorView* v = f.find(name);
    if (!v) fail("missing tensor '" + name + "'");
    return *v;
}

// Upload a weight to FP32 on `dev` (BF16 on disk, widened on the device).
template <typename Source>
bt::Tensor up(const Source& f, const std::string& name, int rows, int cols,
              bt::Device dev) {
    return weights::upload_fp32(need(f, name), rows, cols, dev, name);
}
template <typename Source>
bt::Tensor up_vec(const Source& f, const std::string& name, int n,
                  bt::Device dev) {
    return up(f, name, n, 1, dev);
}

// Output length of one 3x3 / stride-2 / pad-1 conv axis: (n - 1)/2 + 1.
int conv_len(int n) { return (n - 1) / 2 + 1; }

// Tokens after the 3-conv stem for an n-frame chunk (time axis).
int tokens_after_stem(int n) { return conv_len(conv_len(conv_len(n))); }

constexpr int kNFft      = 400;
constexpr int kHopLength = 160;
constexpr int kNBins     = kNFft / 2 + 1;   // 201

template <typename Source>
void load_encoder_impl(QwenAsrEncoder& self, const Source& f, const QwenAsrConfig& cfg,
                       bt::Device dev) {
    self.num_mel_bins   = cfg.num_mel_bins;
    self.d_model        = cfg.d_model;
    self.num_layers     = cfg.encoder_layers;
    self.num_heads      = cfg.encoder_attention_heads;
    self.ffn_dim        = cfg.encoder_ffn_dim;
    self.output_dim     = cfg.output_dim;
    self.conv_hidden    = cfg.downsample_hidden_size;
    self.n_window       = cfg.n_window;
    self.n_window_infer = cfg.n_window_infer;

    if (self.num_mel_bins <= 0 || self.d_model <= 0 || self.num_layers <= 0 || self.n_window <= 0)
        fail("config not parsed (zero dims)");
    if (self.d_model % self.num_heads != 0)
        fail("d_model not divisible by encoder_attention_heads");
    if (self.n_window_infer % (self.n_window * 2) != 0)
        fail("n_window_infer not a multiple of the conv chunk size");

    // ── mel tables (host-resident, closed-form) ──
    {
        std::vector<float> fb =
            melslaney::build_filterbank(self.num_mel_bins, kNFft, cfg.sample_rate);
        self.mel_filters = bt::Tensor::zeros_on(bt::Device::CPU, self.num_mel_bins, kNBins,
                                                bt::Dtype::FP32);
        std::memcpy(self.mel_filters.host_f32_mut(), fb.data(),
                    fb.size() * sizeof(float));
        self.mel_filters_T = bt::Tensor::zeros_on(bt::Device::CPU, kNBins, self.num_mel_bins,
                                                  bt::Dtype::FP32);
        {
            float* dst = self.mel_filters_T.host_f32_mut();
            for (int m = 0; m < self.num_mel_bins; ++m) {
                for (int k = 0; k < kNBins; ++k) {
                    dst[static_cast<std::size_t>(k) * self.num_mel_bins + m] =
                        fb[static_cast<std::size_t>(m) * kNBins + k];
                }
            }
        }
        std::vector<float> hw = melslaney::build_hann_window(kNFft);
        self.hann_window = bt::Tensor::zeros_on(bt::Device::CPU, 1, kNFft,
                                                bt::Dtype::FP32);
        std::memcpy(self.hann_window.host_f32_mut(), hw.data(),
                    hw.size() * sizeof(float));
    }

    // ── conv stem ──
    const std::string P = "thinker.audio_tower.";
    self.conv1_w = up(f, P + "conv2d1.weight", self.conv_hidden, 1 * 3 * 3, dev);
    self.conv1_b = up_vec(f, P + "conv2d1.bias", self.conv_hidden, dev);
    self.conv2_w = up(f, P + "conv2d2.weight", self.conv_hidden, self.conv_hidden * 3 * 3, dev);
    self.conv2_b = up_vec(f, P + "conv2d2.bias", self.conv_hidden, dev);
    self.conv3_w = up(f, P + "conv2d3.weight", self.conv_hidden, self.conv_hidden * 3 * 3, dev);
    self.conv3_b = up_vec(f, P + "conv2d3.bias", self.conv_hidden, dev);

    // conv_out is a bias-free Linear(conv_hidden*freq_out -> d_model) over the
    // (t, c*f) flatten of the stem output. Row-major (d_model, c*f) coincides
    // with OIHW (d_model, conv_hidden, freq_out, 1), so the same buffer drives
    // a full-height conv2d and the flatten never leaves the device.
    const int freq_out = tokens_after_stem(self.num_mel_bins);   // 128 -> 16
    self.conv_out_w = up(f, P + "conv_out.weight", self.d_model, self.conv_hidden * freq_out, dev);

    // ── transformer stack ──
    self.layers.clear();
    self.layers.resize(static_cast<std::size_t>(self.num_layers));
    for (int i = 0; i < self.num_layers; ++i) {
        const std::string L = P + "layers." + std::to_string(i) + ".";
        QwenAsrEncoderLayer& el = self.layers[static_cast<std::size_t>(i)];
        el.ln1_w = up_vec(f, L + "self_attn_layer_norm.weight", self.d_model, dev);
        el.ln1_b = up_vec(f, L + "self_attn_layer_norm.bias", self.d_model, dev);
        el.qw = up(f, L + "self_attn.q_proj.weight", self.d_model, self.d_model, dev);
        el.qb = up_vec(f, L + "self_attn.q_proj.bias", self.d_model, dev);
        el.kw = up(f, L + "self_attn.k_proj.weight", self.d_model, self.d_model, dev);
        el.kb = up_vec(f, L + "self_attn.k_proj.bias", self.d_model, dev);
        el.vw = up(f, L + "self_attn.v_proj.weight", self.d_model, self.d_model, dev);
        el.vb = up_vec(f, L + "self_attn.v_proj.bias", self.d_model, dev);
        el.ow = up(f, L + "self_attn.out_proj.weight", self.d_model, self.d_model, dev);
        el.ob = up_vec(f, L + "self_attn.out_proj.bias", self.d_model, dev);
        el.ln2_w = up_vec(f, L + "final_layer_norm.weight", self.d_model, dev);
        el.ln2_b = up_vec(f, L + "final_layer_norm.bias", self.d_model, dev);
        el.fc1_w = up(f, L + "fc1.weight", self.ffn_dim, self.d_model, dev);
        el.fc1_b = up_vec(f, L + "fc1.bias", self.ffn_dim, dev);
        el.fc2_w = up(f, L + "fc2.weight", self.d_model, self.ffn_dim, dev);
        el.fc2_b = up_vec(f, L + "fc2.bias", self.d_model, dev);
    }
    self.ln_post_w = up_vec(f, P + "ln_post.weight", self.d_model, dev);
    self.ln_post_b = up_vec(f, P + "ln_post.bias", self.d_model, dev);
    self.proj1_w = up(f, P + "proj1.weight", self.d_model, self.d_model, dev);
    self.proj1_b = up_vec(f, P + "proj1.bias", self.d_model, dev);
    self.proj2_w = up(f, P + "proj2.weight", self.output_dim, self.d_model, dev);
    self.proj2_b = up_vec(f, P + "proj2.bias", self.output_dim, dev);

    // ── per-chunk sinusoidal positions (sin | cos halves, Whisper-style) ──
    {
        const int max_tokens = tokens_after_stem(self.n_window * 2);   // 100 -> 13
        const int half = self.d_model / 2;
        const double lti = std::log(10000.0) / (half - 1);
        std::vector<float> pe(static_cast<std::size_t>(max_tokens) * self.d_model);
        for (int t = 0; t < max_tokens; ++t) {
            for (int i = 0; i < half; ++i) {
                const double ang = t * std::exp(-lti * i);
                pe[static_cast<std::size_t>(t) * self.d_model + i] =
                    static_cast<float>(std::sin(ang));
                pe[static_cast<std::size_t>(t) * self.d_model + half + i] =
                    static_cast<float>(std::cos(ang));
            }
        }
        self.pos_table = bt::Tensor::from_host_on(dev, pe.data(), max_tokens, self.d_model);
    }
}

}  // namespace

void QwenAsrEncoder::load(const sf::File& f, const QwenAsrConfig& cfg,
                          bt::Device dev) {
    load_encoder_impl(*this, f, cfg, dev);
}

void QwenAsrEncoder::load(const SafeTensorsShardSet& shards, const QwenAsrConfig& cfg,
                          bt::Device dev) {
    load_encoder_impl(*this, shards, cfg, dev);
}


void QwenAsrEncoder::use_half(bt::Dtype dt) {
    if (dt != bt::Dtype::FP16 && dt != bt::Dtype::BF16) fail("use_half: dtype must be FP16 or BF16");
    if (proj2_w.device == bt::Device::CPU) fail("use_half: the CPU backend is FP32-only");
    auto narrow = [dt](bt::Tensor& t) {
        bt::Tensor n;
        bt::cast(t, n, dt);
        t = std::move(n);
    };
    for (bt::Tensor* t : {&conv1_w, &conv1_b, &conv2_w, &conv2_b, &conv3_w, &conv3_b, &conv_out_w, &ln_post_w,
                          &ln_post_b, &proj1_w, &proj1_b, &proj2_w, &proj2_b, &pos_table})
        narrow(*t);
    for (QwenAsrEncoderLayer& el : layers) {
        for (bt::Tensor* t : {&el.ln1_w, &el.ln1_b, &el.qw, &el.qb, &el.kw, &el.kb, &el.vw, &el.vb, &el.ow, &el.ob,
                              &el.ln2_w, &el.ln2_b, &el.fc1_w, &el.fc1_b, &el.fc2_w, &el.fc2_b})
            narrow(*t);
    }
}

std::vector<float> QwenAsrEncoder::log_mel(const AudioBuffer& audio,
                                           int& frames_out) const {
    if (mel_filters.rows == 0) fail("load() not called");
    if (audio.sample_rate != 16000) {
        fail("audio sample_rate " + std::to_string(audio.sample_rate) +
             " != the model's required 16000");
    }
    const int L = static_cast<int>(audio.samples.size());
    if (L < kHopLength) fail("audio shorter than one mel hop (10 ms)");

    bt::DeviceScope cpu(bt::Device::CPU);

    // STFT (center=True, reflect-pad): 1 + L/hop frames; the last frame is
    // dropped (WhisperFeatureExtractor's `stft[..., :-1]`) — no 30 s padding,
    // the encoder consumes the true frame count.
    bt::Tensor signal = bt::Tensor::from_host_on(bt::Device::CPU,
                                                 audio.samples.data(), 1, L);
    bt::Tensor spec;
    bt::stft(signal, hann_window, /*N=*/1, kNFft, kHopLength, kNFft,
             /*center=*/true, /*normalized=*/false, spec);
    const int frames = spec.rows - 1;
    if (frames < 1) fail("stft produced no frames");

    // Power spectrum over the kept frames.
    bt::Tensor power = bt::Tensor::zeros_on(bt::Device::CPU, frames, kNBins,
                                            bt::Dtype::FP32);
    {
        const float* sd = spec.host_f32();
        float*       pd = power.host_f32_mut();
        constexpr int kChunk = 128;
        const std::size_t n_chunks = static_cast<std::size_t>((frames + kChunk - 1) / kChunk);
        bt::detail::cpu::parallel_for(n_chunks, [&](std::size_t ci) {
            const int fr0 = static_cast<int>(ci) * kChunk;
            const int fr1 = std::min(frames, fr0 + kChunk);
            for (int fr = fr0; fr < fr1; ++fr) {
                const float* src = sd + static_cast<std::size_t>(fr) * 2 * kNBins;
                float*       dst = pd + static_cast<std::size_t>(fr) * kNBins;
                for (int k = 0; k < kNBins; ++k) {
                    const float re = src[2 * k + 0];
                    const float im = src[2 * k + 1];
                    dst[k] = re * re + im * im;
                }
            }
        });
    }

    // Mel projection: (frames, 201) @ (201, n_mels) -> frame-major (frames,
    // n_mels), the layout the chunk assembly below wants.
    bt::Tensor mel_ft;
    if (mel_filters_T.rows == kNBins && mel_filters_T.cols == num_mel_bins) {
        bt::matmul(power, mel_filters_T, mel_ft);
    } else {
        bt::Tensor fb_T = bt::Tensor::zeros_on(bt::Device::CPU, kNBins,
                                               num_mel_bins, bt::Dtype::FP32);
        const float* src = mel_filters.host_f32();
        float*       dst = fb_T.host_f32_mut();
        for (int m = 0; m < num_mel_bins; ++m)
            for (int k = 0; k < kNBins; ++k)
                dst[static_cast<std::size_t>(k) * num_mel_bins + m] =
                    src[static_cast<std::size_t>(m) * kNBins + k];
        bt::matmul(power, fb_T, mel_ft);
    }

    // log10 with clamp, whole-utterance dynamic-range clamp, (x+4)/4.
    const std::size_t total =
        static_cast<std::size_t>(frames) * num_mel_bins;
    std::vector<float> out(total);
    const float* md = mel_ft.host_f32();
    constexpr std::size_t kElemChunk = 4096;
    const std::size_t n_elem_chunks = (total + kElemChunk - 1) / kElemChunk;
    bt::detail::cpu::parallel_for(n_elem_chunks, [&](std::size_t ci) {
        const std::size_t i0 = ci * kElemChunk;
        const std::size_t i1 = std::min(total, i0 + kElemChunk);
        for (std::size_t i = i0; i < i1; ++i) {
            out[i] = std::log10(std::max(md[i], 1e-10f));
        }
    });
    float global_max = -1e30f;
    for (std::size_t i = 0; i < total; ++i) {
        if (out[i] > global_max) global_max = out[i];
    }
    const float floor_v = global_max - 8.0f;
    bt::detail::cpu::parallel_for(n_elem_chunks, [&](std::size_t ci) {
        const std::size_t i0 = ci * kElemChunk;
        const std::size_t i1 = std::min(total, i0 + kElemChunk);
        for (std::size_t i = i0; i < i1; ++i) {
            out[i] = (std::max(out[i], floor_v) + 4.0f) * 0.25f;
        }
    });

    frames_out = frames;
    return out;
}

void QwenAsrEncoder::forward(const AudioBuffer& audio, bt::Tensor& out, int layers_run) const {
    const bt::Device dev = proj2_w.device;
    bt::DeviceScope scope(dev);

    int frames = 0;
    const std::vector<float> mel = log_mel(audio, frames);   // (frames, n_mels)

    // ── per-chunk conv stem, all chunks batched as N ──
    // Chunks are n_window*2 = 100 mel frames; a partial tail is zero-padded to
    // the batch max (upstream pad_sequence) and its dead tokens dropped after
    // the conv. With a single short chunk the "max" is its own length.
    const int chunk_frames = n_window * 2;
    const int n_chunks = (frames + chunk_frames - 1) / chunk_frames;
    const int tail_len = frames - (n_chunks - 1) * chunk_frames;
    const int chunk_w  = std::min(frames, chunk_frames);
    const int t_out    = tokens_after_stem(chunk_w);    // tokens per padded chunk
    const int n_valid  = (n_chunks - 1) * t_out + tokens_after_stem(tail_len);

    // Host-assemble (n_chunks, 1*n_mels*chunk_w) NCHW slabs: H=mel, W=time.
    bt::Tensor x;
    {
        std::vector<float> slab(static_cast<std::size_t>(n_chunks) *
                                    num_mel_bins * chunk_w,
                                0.0f);
        for (int c = 0; c < n_chunks; ++c) {
            const int start = c * chunk_frames;
            const int len   = std::min(chunk_frames, frames - start);
            float* row = slab.data() +
                         static_cast<std::size_t>(c) * num_mel_bins * chunk_w;
            for (int t = 0; t < len; ++t)
                for (int m = 0; m < num_mel_bins; ++m)
                    row[static_cast<std::size_t>(m) * chunk_w + t] =
                        mel[static_cast<std::size_t>(start + t) * num_mel_bins + m];
        }
        x = bt::Tensor::from_host_on(dev, slab.data(), n_chunks,
                                     num_mel_bins * chunk_w);
    }
    const bt::Dtype dt = proj2_w.dtype;   // FP32, or 16-bit after use_half()
    const bool half = dt != bt::Dtype::FP32;
    if (half) {
        bt::Tensor xh;
        bt::cast(x, xh, dt);
        x = std::move(xh);
    }

    // 3x (3x3, stride 2, pad 1) + exact GELU. H: n_mels -> n_mels/8 (rounded
    // up per layer); W: chunk_w -> t_out.
    int H = num_mel_bins, W = chunk_w;
    bt::Tensor y;
    bt::conv2d_forward(x, conv1_w, &conv1_b, n_chunks, 1, H, W,
                       conv_hidden, 3, 3, 2, 2, 1, 1, 1, 1, y);
    H = conv_len(H); W = conv_len(W);
    bt::gelu_exact_forward(y, y);
    bt::conv2d_forward(y, conv2_w, &conv2_b, n_chunks, conv_hidden, H, W,
                       conv_hidden, 3, 3, 2, 2, 1, 1, 1, 1, x);
    H = conv_len(H); W = conv_len(W);
    bt::gelu_exact_forward(x, x);
    bt::conv2d_forward(x, conv3_w, &conv3_b, n_chunks, conv_hidden, H, W,
                       conv_hidden, 3, 3, 2, 2, 1, 1, 1, 1, y);
    H = conv_len(H); W = conv_len(W);
    bt::gelu_exact_forward(y, y);

    // conv_out as a full-height (H x 1) conv: (n_chunks, d_model*1*W), then
    // NCHW -> sequence gives rows ordered (chunk, t) — the concatenated token
    // stream — with no host round-trip.
    bt::conv2d_forward(y, conv_out_w, nullptr, n_chunks, conv_hidden, H, W,
                       d_model, H, 1, 1, 1, 0, 0, 1, 1, x);
    bt::Tensor hs;
    bt::nchw_to_sequence(x, n_chunks, d_model, 1, W, hs);   // (n_chunks*W, d_model)

    // ── per-chunk sinusoidal positions (each chunk restarts at 0) ──
    {
        std::vector<std::int32_t> idx(static_cast<std::size_t>(n_chunks) * t_out);
        for (int c = 0; c < n_chunks; ++c)
            for (int t = 0; t < t_out; ++t)
                idx[static_cast<std::size_t>(c) * t_out + t] = t;
        bt::Tensor pos = qtd::gather_rows(pos_table, idx);
        bt::add_inplace_batched(hs, pos);
    }

    // Drop the tail chunk's dead (zero-pad-born) tokens: the valid rows are a
    // contiguous prefix, so a view re-lengths the token stream in place.
    bt::Tensor valid = bt::Tensor::view(dev, hs.data, n_valid, d_model, dt);

    // ── block-diagonal attention windows ──
    // n_window_infer mel frames per window => t_out * (n_window_infer /
    // chunk_frames) tokens; the last window keeps the remainder.
    const int window_tokens = t_out * (n_window_infer / chunk_frames);
    std::vector<std::int32_t> cu;
    cu.push_back(0);
    for (int p = window_tokens; p < n_valid; p += window_tokens)
        cu.push_back(p);
    cu.push_back(n_valid);
    const int n_windows = static_cast<int>(cu.size()) - 1;
    const int max_seqlen = std::min(window_tokens, n_valid);
    bt::Tensor cu_dev = qtd::upload_idx(dev, cu.data(),
                                        static_cast<int>(cu.size()));
    const auto* cu_ptr = static_cast<const std::int32_t*>(cu_dev.data);

    // ── transformer stack (pre-LN, bidirectional windowed MHA, GELU FFN) ──
    // FP32: plain linears + separate GELU / residual passes (the transcribe
    // parity path). 16-bit: the same math with bias + GELU and the residual
    // add fused into the tensor-core GEMM's epilogue.
    auto lin = [&](const bt::Tensor& W, const bt::Tensor& b, const bt::Tensor& X, bool gelu, bt::Tensor& Y) {
        if (half) {
            bt::linear_forward_batched_ex(W, &b, X, gelu ? bt::kLinearActGeluExact : bt::kLinearActNone,
                                          bt::kLinearEpiStore, nullptr, Y);
            return;
        }
        qtd::linear(W, &b, X, Y);
        if (gelu) bt::gelu_exact_forward(Y, Y);
    };
    auto lin_residual = [&](const bt::Tensor& W, const bt::Tensor& b, const bt::Tensor& X, bt::Tensor& resid) {
        if (half) {
            bt::linear_forward_batched_ex(W, &b, X, bt::kLinearActNone, bt::kLinearEpiAccumulate, nullptr, resid);
            return;
        }
        bt::Tensor y;
        qtd::linear(W, &b, X, y);
        bt::add_inplace_batched(resid, y);
    };
    const int head_dim = d_model / num_heads;
    constexpr float kLnEps = 1e-5f;   // nn.LayerNorm default
    const int stop = layers_run < 0 ? static_cast<int>(layers.size())
                                    : std::min(layers_run, static_cast<int>(layers.size()));
    for (int li = 0; li < stop; ++li) {
        const QwenAsrEncoderLayer& el = layers[static_cast<std::size_t>(li)];
        bt::Tensor normed;
        bt::layernorm_forward_inference_batched(valid, el.ln1_w, el.ln1_b,
                                                normed, kLnEps);
        bt::Tensor q, k, v;
        lin(el.qw, el.qb, normed, false, q);
        lin(el.kw, el.kb, normed, false, k);
        lin(el.vw, el.vb, normed, false, v);
        bt::Tensor ctx;
        bt::flash_attention_varlen_forward(q, k, v, cu_ptr, cu_ptr, n_windows,
                                           max_seqlen, max_seqlen, num_heads,
                                           head_dim, /*causal=*/false, ctx);
        lin_residual(el.ow, el.ob, ctx, valid);

        bt::Tensor n2;
        bt::layernorm_forward_inference_batched(valid, el.ln2_w, el.ln2_b,
                                                n2, kLnEps);
        bt::Tensor h1;
        lin(el.fc1_w, el.fc1_b, n2, true, h1);
        lin_residual(el.fc2_w, el.fc2_b, h1, valid);
    }

    // A tap inside the stack: the residual stream as it stands (a view into
    // hs, so copied out).
    if (layers_run >= 0) {
        if (half) bt::cast(valid, out, bt::Dtype::FP32);
        else out = valid.clone();
        return;
    }

    // ── final norm + projector into the decoder width ──
    bt::Tensor post;
    bt::layernorm_forward_inference_batched(valid, ln_post_w, ln_post_b,
                                            post, kLnEps);
    bt::Tensor p1;
    lin(proj1_w, proj1_b, post, true, p1);
    if (!half) {
        lin(proj2_w, proj2_b, p1, false, out);   // (n_valid, output_dim)
        return;
    }
    bt::Tensor o16;
    lin(proj2_w, proj2_b, p1, false, o16);
    bt::cast(o16, out, bt::Dtype::FP32);
}

}  // namespace brosoundml
