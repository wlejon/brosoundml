// Weight upload shared by the Whisper encoder and decoder loaders.
#pragma once

#include <brotensor/ops.h>
#include <brotensor/safetensors.h>
#include <brotensor/tensor.h>

#include "brosoundml/whisper_modules.h"

#include <cstdint>
#include <stdexcept>
#include <string>

namespace brosoundml::whisper_load {

namespace bt  = brotensor;
namespace stf = brotensor::safetensors;

// Target device of the uploads: each public load_from sets it from its own
// `device` parameter for the duration of the load.
inline thread_local bt::Device g_load_device = bt::Device::CPU;

[[noreturn]] inline void fail(const std::string& where, const std::string& msg) {
    throw std::runtime_error("brosoundml: " + where + ": " + msg);
}

// Uploads `key` as a (rows, cols) tensor on g_load_device. FP32, except a
// linear weight (`linear_weight`) on a GPU, which stays 16 bit (BF16 from a
// BF16 checkpoint, else FP16): linear_forward_batched reads it at half the
// bandwidth, accumulating in FP32 against the FP32 activations.
inline void upload(const stf::File& f, const std::string& key, int rows, int cols, bt::Tensor& dst,
                   const std::string& where, bool linear_weight = false) {
    const stf::TensorView* view = f.find(key);
    if (!view) fail(where, "missing safetensors key '" + key + "'");
    const std::int64_t n = view->numel();
    if (n != static_cast<std::int64_t>(rows) * cols) {
        fail(where, "tensor '" + key + "' has " + std::to_string(n) + " elements; expected " +
                        std::to_string(static_cast<std::int64_t>(rows) * cols));
    }
    if (view->dtype != stf::Dtype::F32 && view->dtype != stf::Dtype::F16 && view->dtype != stf::Dtype::BF16) {
        fail(where, "tensor '" + key + "' has unsupported dtype " + std::to_string(static_cast<int>(view->dtype)) +
                        " (need F32, F16, or BF16)");
    }
    const bt::Dtype want = !(linear_weight && g_load_device.is_gpu()) ? bt::Dtype::FP32
                           : view->dtype == stf::Dtype::BF16          ? bt::Dtype::BF16
                                                                      : bt::Dtype::FP16;
    stf::upload(*view, rows, cols, dst);  // at the checkpoint's dtype
    if (dst.device != g_load_device) dst = dst.to(g_load_device);
    if (dst.dtype != want) {
        bt::Tensor c;
        bt::cast(dst, c, want);
        dst = std::move(c);
    }
}

inline void load_linear(const stf::File& f, const std::string& prefix, int out_features, int in_features,
                        Linear& lin, const std::string& where) {
    lin.in_features = in_features;
    lin.out_features = out_features;
    upload(f, prefix + ".weight", out_features, in_features, lin.W, where, /*linear_weight=*/true);
    upload(f, prefix + ".bias", out_features, 1, lin.b, where);
}

inline void load_layernorm(const stf::File& f, const std::string& prefix, int features, float eps, LayerNorm& ln,
                           const std::string& where) {
    ln.features = features;
    ln.eps = eps;
    upload(f, prefix + ".weight", features, 1, ln.gamma, where);
    upload(f, prefix + ".bias", features, 1, ln.beta, where);
}

}  // namespace brosoundml::whisper_load
