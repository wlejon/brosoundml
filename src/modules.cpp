#include "brosoundml/modules.h"

#include <brotensor/ops.h>
#include <brotensor/runtime.h>

#include <stdexcept>
#include <string>
#include <vector>

namespace brosoundml {

namespace bt = brotensor;

namespace {

[[noreturn]] void fail(const std::string& where, const std::string& msg) {
    throw std::runtime_error("brosoundml: " + where + ": " + msg);
}

}  // namespace

// ─── Linear ────────────────────────────────────────────────────────────────

void Linear::forward(const bt::Tensor& x, bt::Tensor& y) const {
    if (W.rows != out_features || W.cols != in_features) {
        fail("Linear::forward",
             "weight shape (" + std::to_string(W.rows) + "," +
             std::to_string(W.cols) + ") does not match (" +
             std::to_string(out_features) + "," +
             std::to_string(in_features) + ")");
    }
    if (b.rows != out_features || b.cols != 1) {
        fail("Linear::forward",
             "bias shape (" + std::to_string(b.rows) + "," +
             std::to_string(b.cols) + ") does not match (" +
             std::to_string(out_features) + ",1) — fill with zeros if a "
             "bias-less Linear is intended");
    }
    if (x.rows != in_features || x.cols != 1) {
        fail("Linear::forward",
             "input shape (" + std::to_string(x.rows) + "," +
             std::to_string(x.cols) + ") does not match (" +
             std::to_string(in_features) + ",1)");
    }
    bt::linear_forward(W, b, x, y);
}

void Linear::forward_batched(const bt::Tensor& X, bt::Tensor& Y) const {
    if (W.rows != out_features || W.cols != in_features) {
        fail("Linear::forward_batched",
             "weight shape mismatch with (out=" + std::to_string(out_features) +
             ", in=" + std::to_string(in_features) + ")");
    }
    if (b.rows != out_features || b.cols != 1) {
        fail("Linear::forward_batched", "bias shape mismatch — fill with zeros if no bias");
    }
    if (X.cols != in_features) {
        fail("Linear::forward_batched",
             "input cols=" + std::to_string(X.cols) + " != in_features=" +
             std::to_string(in_features));
    }
    bt::linear_forward_batched(W, b, X, Y);
}

// ─── LayerNorm ─────────────────────────────────────────────────────────────

void LayerNorm::forward(const bt::Tensor& X, bt::Tensor& Y) const {
    if (X.cols != features) {
        fail("LayerNorm::forward",
             "input cols=" + std::to_string(X.cols) + " != features=" +
             std::to_string(features));
    }
    if (gamma.rows != features || gamma.cols != 1 ||
        beta.rows  != features || beta.cols  != 1) {
        fail("LayerNorm::forward",
             "gamma/beta must be (" + std::to_string(features) + ",1)");
    }

    // brotensor::layernorm_forward_inference_batched normalises every row
    // independently in one device-dispatched op — no per-row dispatch, no
    // backward caches (xhat / mean / rstd) to allocate on the right device.
    bt::layernorm_forward_inference_batched(X, gamma, beta, Y, eps);
}

// ─── Conv1d ────────────────────────────────────────────────────────────────

void Conv1d::forward(const bt::Tensor& X, int N, int L, bt::Tensor& Y) const {
    const bt::Tensor* bias_ptr = (b.rows == out_channels && b.cols == 1) ? &b
                                                                        : nullptr;
    bt::conv1d(X, W, bias_ptr, N, in_channels, L, out_channels, kernel_size,
               stride, padding, dilation, groups, Y);
}

// ─── LSTM / BiLSTM (brotensor::lstm_forward) ───────────────────────────────

namespace {

void check_lstm_weights(const LSTMCellWeights& w, int input_size, int hidden,
                        const std::string& where) {
    const int four_h = 4 * hidden;
    auto expect = [&](const bt::Tensor& t, int r, int c, const char* name) {
        if (t.rows != r || t.cols != c) {
            fail(where, std::string(name) + " shape (" +
                 std::to_string(t.rows) + "," + std::to_string(t.cols) +
                 ") expected (" + std::to_string(r) + "," + std::to_string(c) + ")");
        }
    };
    expect(w.W_ih, four_h, input_size, "W_ih");
    expect(w.W_hh, four_h, hidden,     "W_hh");
    expect(w.b_ih, four_h, 1,          "b_ih");
    expect(w.b_hh, four_h, 1,          "b_hh");
}

}  // namespace

void LSTM::forward(const bt::Tensor& X, bt::Tensor& Y) const {
    if (X.cols != input_size) {
        fail("LSTM::forward",
             "input cols=" + std::to_string(X.cols) + " != input_size=" +
             std::to_string(input_size));
    }
    check_lstm_weights(cell, input_size, hidden_size, "LSTM::forward");
    // Allocate Y on X's device: a default-constructed out-param lives on CPU.
    Y = bt::Tensor::empty_on(X.device, X.rows, hidden_size, X.dtype);
    bt::lstm_forward(X, cell.W_ih, cell.W_hh, &cell.b_ih, &cell.b_hh,
                     nullptr, nullptr, nullptr, nullptr, Y);
}

void BiLSTM::forward(const bt::Tensor& X, bt::Tensor& Y) const {
    if (X.cols != input_size) {
        fail("BiLSTM::forward",
             "input cols=" + std::to_string(X.cols) + " != input_size=" +
             std::to_string(input_size));
    }
    check_lstm_weights(forward_cell, input_size, hidden_size, "BiLSTM::forward(fwd)");
    check_lstm_weights(reverse_cell, input_size, hidden_size, "BiLSTM::forward(rev)");
    Y = bt::Tensor::empty_on(X.device, X.rows, 2 * hidden_size, X.dtype);
    bt::lstm_forward(X, forward_cell.W_ih, forward_cell.W_hh, &forward_cell.b_ih, &forward_cell.b_hh,
                     &reverse_cell.W_ih, &reverse_cell.W_hh, &reverse_cell.b_ih, &reverse_cell.b_hh, Y);
}

// ─── Multi-head attention (CPU FP32, with Q/K/V/O biases) ─────────────────
//
// The core attention kernel: pre-projected Q (Lq, D), K (Lk, D), V (Lk, D),
// scaled dot-product softmax per head, context concat, then a biased linear
// projection through Wo. Used by both MHA::forward (self-attention) and
// CrossAttention::forward (cross-attention) — they differ only in how Q vs.
// K/V are projected at the boundary.

void mha_attention_fp32(const bt::Tensor& Q,
                        const bt::Tensor& K,
                        const bt::Tensor& V,
                        int num_heads,
                        const bt::Tensor& Wo,
                        const bt::Tensor& bo,
                        const float* d_mask,
                        bt::Tensor& out) {
    const int D = Q.cols;
    if (V.rows != K.rows || V.cols != D || K.cols != D) {
        fail("mha_attn", "Q/K/V shape mismatch");
    }
    if (D % num_heads != 0) {
        fail("mha_attn", "embed_dim " + std::to_string(D) +
             " not divisible by num_heads " + std::to_string(num_heads));
    }

    // brotensor::flash_attention_forward does the per-head scaled-dot-product
    // softmax + V-mix in one device-dispatched op. The CPU backend is FP32;
    // the CUDA backend requires FP16 (or BF16) Q/K/V/O. Mirror that split:
    // pass FP32 straight through on CPU, cast to FP16 for the flash core on
    // any non-CPU device, then cast the (Lq, D) output back to FP32 before
    // the Wo + bo projection. d_mask is FP32 either way.
    bt::Tensor ctx = bt::Tensor::empty_on(Q.device, Q.rows, D, Q.dtype);
    if (Q.device == bt::Device::CPU) {
        bt::flash_attention_forward(Q, K, V, d_mask, num_heads,
                                    /*causal=*/false, ctx);
    } else {
        bt::Tensor Qh = bt::Tensor::empty_on(Q.device, Q.rows, D, bt::Dtype::FP16);
        bt::Tensor Kh = bt::Tensor::empty_on(K.device, K.rows, D, bt::Dtype::FP16);
        bt::Tensor Vh = bt::Tensor::empty_on(V.device, V.rows, D, bt::Dtype::FP16);
        bt::cast(Q, Qh, bt::Dtype::FP16);
        bt::cast(K, Kh, bt::Dtype::FP16);
        bt::cast(V, Vh, bt::Dtype::FP16);
        bt::Tensor ctx_h = bt::Tensor::empty_on(Q.device, Q.rows, D, bt::Dtype::FP16);
        bt::flash_attention_forward(Qh, Kh, Vh, d_mask, num_heads,
                                    /*causal=*/false, ctx_h);
        bt::cast(ctx_h, ctx, bt::Dtype::FP32);
    }
    // Pre-allocate `out` on Q.device — default-constructed Tensor lives on
    // CPU and the CUDA linear_forward_batched does not migrate it.
    if (out.device != Q.device || out.rows != Q.rows || out.cols != D ||
        out.dtype != Q.dtype) {
        out = bt::Tensor::empty_on(Q.device, Q.rows, D, Q.dtype);
    }
    bt::linear_forward_batched(Wo, bo, ctx, out);
}

namespace {

void check_attn_inputs(const std::string& where,
                       const bt::Tensor& X, int expected_dim) {
    if (X.dtype != bt::Dtype::FP32) {
        fail(where, "currently FP32 only");
    }
    if (X.cols != expected_dim) {
        fail(where, "input cols=" + std::to_string(X.cols) +
             " != expected dim=" + std::to_string(expected_dim));
    }
}

}  // namespace

void MHA::forward(const bt::Tensor& X,
                  const float* d_mask,
                  bt::Tensor& out) const {
    const std::string where = "MHA::forward";
    check_attn_inputs(where, X, embed_dim);

    // Allocate projection outputs on X's device — see ada_in_1d / LSTM for
    // the same default-CPU pitfall.
    bt::Tensor Q = bt::Tensor::empty_on(X.device, X.rows, embed_dim, X.dtype);
    bt::Tensor K = bt::Tensor::empty_on(X.device, X.rows, embed_dim, X.dtype);
    bt::Tensor V = bt::Tensor::empty_on(X.device, X.rows, embed_dim, X.dtype);
    bt::linear_forward_batched(Wq, bq, X, Q);
    bt::linear_forward_batched(Wk, bk, X, K);
    bt::linear_forward_batched(Wv, bv, X, V);

    mha_attention_fp32(Q, K, V, num_heads, Wo, bo, d_mask, out);
}

void CrossAttention::forward(const bt::Tensor& X,
                             const bt::Tensor& Ctx,
                             const float* d_mask,
                             bt::Tensor& out) const {
    const std::string where = "CrossAttention::forward";
    check_attn_inputs(where, X, embed_dim);
    check_attn_inputs(where, Ctx, ctx_dim);

    bt::Tensor Q = bt::Tensor::empty_on(X.device,   X.rows,   embed_dim, X.dtype);
    bt::Tensor K = bt::Tensor::empty_on(Ctx.device, Ctx.rows, embed_dim, Ctx.dtype);
    bt::Tensor V = bt::Tensor::empty_on(Ctx.device, Ctx.rows, embed_dim, Ctx.dtype);
    bt::linear_forward_batched(Wq, bq, X,   Q);
    bt::linear_forward_batched(Wk, bk, Ctx, K);
    bt::linear_forward_batched(Wv, bv, Ctx, V);

    mha_attention_fp32(Q, K, V, num_heads, Wo, bo, d_mask, out);
}

// ─── AdaIN1D ───────────────────────────────────────────────────────────────

void ada_in_1d(const bt::Tensor& X,
               const bt::Tensor& scale,
               const bt::Tensor& shift,
               int N, int C, int L,
               bt::Tensor& Y) {
    if (X.rows != N || X.cols != C * L) {
        fail("ada_in_1d",
             "X shape (" + std::to_string(X.rows) + "," +
             std::to_string(X.cols) + ") != (" + std::to_string(N) + "," +
             std::to_string(C * L) + ")");
    }
    if (X.dtype != bt::Dtype::FP32) {
        fail("ada_in_1d", "currently FP32 only");
    }
    if ((scale.rows * scale.cols) != C || (shift.rows * shift.cols) != C) {
        fail("ada_in_1d", "scale/shift must hold C=" + std::to_string(C) +
             " elements (any (C,1) or (1,C) layout)");
    }

    // Instance norm = GroupNorm with num_groups == C, and group_norm_forward's
    // gamma/beta are already the per-channel affine — exactly ada_in_1d's
    // Y = X_norm*scale + shift contract. One fused pass; no transpose chain.
    // scale/shift may arrive as (1,C) row vectors; group_norm expects (C,1) —
    // same C contiguous elements, so view them at the right shape.
    bt::Tensor scale_c = bt::Tensor::view(scale.device, scale.data, C, 1, scale.dtype);
    bt::Tensor shift_c = bt::Tensor::view(shift.device, shift.data, C, 1, shift.dtype);
    if (Y.device != X.device) {
        Y = bt::Tensor::empty_on(X.device, 0, 0, bt::Dtype::FP32);
    }
    bt::group_norm_forward(X, scale_c, shift_c,
                           N, C, /*H=*/1, /*W=*/L,
                           /*num_groups=*/C, /*eps=*/1e-5f, Y);
}

}  // namespace brosoundml
