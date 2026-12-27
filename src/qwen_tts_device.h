#pragma once

// Shared device-neutral helpers for the Qwen3-TTS modules (Talker, Code
// Predictor, codec). Each helper composes brotensor ops so a module runs on
// whatever device its weights live on. Weights are uploaded FP32 on every
// backend — brotensor's matmul / rms_norm / rope_apply / silu all have FP32
// CUDA kernels — so the CUDA path stays bit-close to the CPU path. FP16 is used
// only inside flash attention (the one attention op with no FP32 GPU kernel),
// cast in and out the way whisper/kokoro do; the KV cache itself stays FP32.

#include <brotensor/ops.h>
#include <brotensor/runtime.h>
#include <brotensor/detail/dispatch.h>
#include <brotensor/tensor.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <list>
#include <mutex>
#include <utility>
#include <vector>

namespace brosoundml {
namespace qtd {

namespace bt = brotensor;

// Upload host int32 indices to a device INT32 buffer. embedding_lookup_forward
// reads d_idx as a *device* pointer on CUDA, so a host vector cannot be passed
// straight through; on CPU this just holds the host copy.
inline bt::Tensor upload_idx(bt::Device dev, const std::int32_t* h, int n) {
    bt::Tensor t = bt::Tensor::empty_on(dev, n, 1, bt::Dtype::INT32);
    if (n == 0) return t;
    if (dev == bt::Device::CPU) {
        std::memcpy(t.data, h, static_cast<std::size_t>(n) * sizeof(std::int32_t));
    } else {
        bt::detail::alloc_for(dev).memcpy_h2d(
            t.data, h, static_cast<std::size_t>(n) * sizeof(std::int32_t), dev.index);
    }
    return t;
}

// Gather rows of `W` (V,D) by `idx` -> (idx.size(), D), device-neutral.
inline bt::Tensor gather_rows(const bt::Tensor& W,
                              const std::vector<std::int32_t>& idx) {
    bt::Tensor out = bt::Tensor::empty_on(W.device, 0, 0, W.dtype);
    const int B = static_cast<int>(idx.size());
    if (W.device == bt::Device::CPU) {
        bt::embedding_lookup_forward(W, idx.data(), B, out);
    } else {
        bt::Tensor di = upload_idx(W.device, idx.data(), B);
        bt::embedding_lookup_forward(
            W, static_cast<const std::int32_t*>(di.data), B, out);
    }
    return out;
}

// Gather rows of `W` (V,D) by an on-device INT32 index tensor `idx` (M,1) ->
// (M, D). Routes through brotensor::gather_rows (the Tensor-Idx variant), so the
// index never leaves the device — the AR-decode hot path feeds an argmax/sample
// result straight back into the next embedding lookup with no host round-trip.
inline bt::Tensor gather_rows(const bt::Tensor& W, const bt::Tensor& idx) {
    bt::Tensor out = bt::Tensor::empty_on(W.device, 0, 0, W.dtype);
    bt::gather_rows(W, idx, out);
    return out;
}

// A cached all-zero bias for the bias-less linear path. linear_forward_batched
// requires a bias, but the projections in the transformer loops have none — and
// the AR loop calls linear ~700×/frame, so allocating + memset-zeroing a fresh
// bias each time is ~700 needless ops/frame. The zero bias is constant per
// (device, width, dtype), so it is built once and kept for the life of the
// process, shared by all threads: a captured graph holds its address, and
// outlives the worker thread that recorded it. Never destroyed, so nothing is
// freed after the device at exit.
inline const bt::Tensor& zero_bias(bt::Device dev, int rows, bt::Dtype dt) {
    struct Entry { bt::Device dev; int rows; bt::Dtype dt; bt::Tensor t; };
    struct Cache { std::mutex mu; std::list<Entry> entries; };   // list: references stay valid
    static Cache& cache = *new Cache();
    std::lock_guard<std::mutex> lk(cache.mu);
    for (Entry& e : cache.entries)
        if (e.dev == dev && e.rows == rows && e.dt == dt) return e.t;
    // Uploaded, not memset on this thread's stream: whole for every thread.
    const std::vector<float> zeros(static_cast<std::size_t>(rows), 0.0f);
    bt::Tensor t = bt::Tensor::from_host_on(dev, zeros.data(), rows, 1);
    if (dt != bt::Dtype::FP32) t = bt::Tensor::zeros_on(dev, rows, 1, dt);
    cache.entries.push_back(Entry{dev, rows, dt, std::move(t)});
    return cache.entries.back().t;
}

// Y = X @ W^T (+ bias). A null bias uses a cached zero bias on W's device.
// The bias is always FP32: linear_forward_batched takes FP32 bias/X/Y with W
// stored FP32 or 16-bit (the BF16 weight mode), never a 16-bit bias.
inline void linear(const bt::Tensor& W, const bt::Tensor* bias,
                   const bt::Tensor& X, bt::Tensor& Y) {
    const bt::Tensor& b =
        bias ? *bias : zero_bias(W.device, W.rows, bt::Dtype::FP32);
    bt::linear_forward_batched(W, b, X, Y);
}

// Narrow a linear weight back to the checkpoint's native BF16 (exact: the
// load-time FP32 widening is lossless, so round-to-nearest restores the
// on-disk bits). Only weights consumed by linear() take this path — biases,
// norms and embeddings stay FP32, as do all activations and the KV cache.
inline bt::Tensor narrow_bf16(bt::Tensor t, bool enable) {
    if (!enable) return t;
    bt::Tensor n;
    bt::cast(t, n, bt::Dtype::BF16);
    return n;
}

// Per-head RMSNorm over head_dim. X (n, heads*hd) viewed as (n*heads, hd),
// normalized with gamma (hd,1), reshaped back into Y (n, heads*hd).
inline void head_rms_norm(const bt::Tensor& X, int n, int heads, int hd,
                          const bt::Tensor& gamma, float eps, bt::Tensor& Y) {
    bt::Tensor xv = bt::Tensor::view(X.device, X.data, n * heads, hd, X.dtype);
    bt::rms_norm_forward(xv, gamma, eps, Y);   // (n*heads, hd)
    Y.rows = n;
    Y.cols = heads * hd;                       // same buffer, reshaped
}

// GQA K/V no longer needs a host-side expansion: flash_attention_windowed_forward
// reads the n_kv (grouped) heads directly and maps each query head to its KV
// group internally. The cache therefore stores the n_kv heads (half the memory
// and copy traffic of the expanded form).

// Fused FP32 causal attention over pre-projected Q (Lq,D), K/V (Lk,D) with
// `num_heads` heads of `head_dim`. Routed through flash_attention_windowed_forward
// (window <= 0 => unbounded causal) on both backends — FP32 on CPU and CUDA, so
// the GPU path matches CPU (and upstream) to float round-off. The windowed op
// places the Lq queries at the last Lq positions of the length-Lk causal
// sequence, which covers both regimes the AR loop needs with no per-call
// cu_seqlens upload (the old varlen path's two synchronous host->device copies
// per attention serialized the pipeline):
//   - prefill: Lq == Lk, query r attends [0, r].
//   - decode:  Lq == 1, the single query attends the whole valid cache.
// `causal` is implied by the windowed op; the parameter is kept for call-site
// clarity and is unused (Lq < Lk already encodes the decode case).
inline void flash_attn(const bt::Tensor& Q, const bt::Tensor& K,
                       const bt::Tensor& V, int num_heads, int head_dim,
                       bool /*causal*/, bt::Tensor& O) {
    (void)head_dim;
    bt::flash_attention_windowed_forward(Q, K, V, /*d_mask=*/nullptr, num_heads,
                                         /*window=*/0, O);
}

// flash_attn over a FIXED-capacity K/V buffer with a (Lk) valid-key mask —
// the captured-decode form: shapes (and so the compiled graph) never change
// while the valid length advances through the mask. Masked keys are skipped
// before the dot product and underflow to exact softmax zeros, so the output
// is bit-identical to flash_attn over only the valid rows (the unwritten tail
// must hold finite values — the zero-initialized cache does).
inline void flash_attn_masked(const bt::Tensor& Q, const bt::Tensor& K,
                              const bt::Tensor& V, const float* d_mask,
                              int num_heads, bt::Tensor& O) {
    bt::flash_attention_windowed_forward(Q, K, V, d_mask, num_heads,
                                         /*window=*/0, O);
}

// SwiGLU gate: g <- silu(g) * u, in place on g. Both (n, inter).
inline void swiglu(bt::Tensor& g, const bt::Tensor& u) {
    bt::silu_forward(g, g);
    bt::mul_inplace(g, u);
}

// Copy a tensor (any device/dtype) into a host FP32 buffer of t.size() floats.
inline void to_host(const bt::Tensor& t, float* out) {
    if (t.dtype == bt::Dtype::FP32) {
        if (t.device == bt::Device::CPU) {
            std::memcpy(out, t.host_f32(),
                        static_cast<std::size_t>(t.size()) * sizeof(float));
            return;
        }
        bt::Tensor c = t.to(bt::Device::CPU);
        std::memcpy(out, c.host_f32(),
                    static_cast<std::size_t>(c.size()) * sizeof(float));
        return;
    }
    bt::Tensor g = bt::Tensor::empty_on(t.device, t.rows, t.cols, bt::Dtype::FP32);
    bt::cast(t, g, bt::Dtype::FP32);
    bt::Tensor c = (g.device == bt::Device::CPU) ? std::move(g)
                                                 : g.to(bt::Device::CPU);
    std::memcpy(out, c.host_f32(),
                static_cast<std::size_t>(c.size()) * sizeof(float));
}

// Build interleaved-pair RoPE cos/sin tables (n, half) on `dev` for one rotary
// axis-position grid. pos[i] for table column i is pos_of(i); inv_freq[i] is
// the pair frequency. Tables are FP32 on every backend (rope_apply requires
// FP32 tables).
inline void build_rope_tables(bt::Device dev, int n, int half,
                              const std::vector<int>& pos_per_col_per_row,
                              const std::vector<float>& inv_freq,
                              bt::Tensor& cos_t, bt::Tensor& sin_t) {
    std::vector<float> cb(static_cast<std::size_t>(n) * half);
    std::vector<float> sb(static_cast<std::size_t>(n) * half);
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < half; ++i) {
            const float ang =
                static_cast<float>(pos_per_col_per_row[static_cast<std::size_t>(t) * half + i]) *
                inv_freq[i];
            cb[static_cast<std::size_t>(t) * half + i] = std::cos(ang);
            sb[static_cast<std::size_t>(t) * half + i] = std::sin(ang);
        }
    }
    cos_t = bt::Tensor::from_host_on(dev, cb.data(), n, half);
    sin_t = bt::Tensor::from_host_on(dev, sb.data(), n, half);
}

// Row-permutation indices that reorder each head's head_dim from the HF
// rotate-half layout (pair i = dims {i, i+half}) to brotensor rope_apply's
// adjacent-pair layout (pair i = dims {2i, 2i+1}). Applied to q/k projection
// rows and q/k_norm so adjacent-pair rope_apply reproduces HF rotate-half.
inline std::vector<std::int32_t> rotate_half_perm(int head_dim) {
    const int half = head_dim / 2;
    std::vector<std::int32_t> p(head_dim);
    for (int i = 0; i < half; ++i) {
        p[2 * i]     = i;
        p[2 * i + 1] = i + half;
    }
    return p;
}

// Expand a per-head permutation to full projection-row indices for `n_heads`
// heads of `head_dim` (row h*head_dim + j -> h*head_dim + perm[j]).
inline std::vector<std::int32_t> per_head_perm_rows(
    const std::vector<std::int32_t>& perm, int n_heads, int head_dim) {
    std::vector<std::int32_t> idx(static_cast<std::size_t>(n_heads) * head_dim);
    for (int h = 0; h < n_heads; ++h)
        for (int j = 0; j < head_dim; ++j)
            idx[static_cast<std::size_t>(h) * head_dim + j] =
                h * head_dim + perm[j];
    return idx;
}

}  // namespace qtd
}  // namespace brosoundml
