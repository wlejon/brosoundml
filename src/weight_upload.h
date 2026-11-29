// Checkpoint weight upload to FP32 on a device, shared by the loaders.
#pragma once

#include <brotensor/runtime.h>
#include <brotensor/safetensors.h>
#include <brotensor/tensor.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace brosoundml::weights {

// Uploads `v` (F32 / F16 / BF16 on disk) as a (rows, cols) FP32 tensor on
// `dev`. On a GPU the checkpoint's bytes go up as they are and widen on the
// device (safetensors::upload_as); widening a BF16 checkpoint on the host
// first is a scalar loop and twice the bytes to copy. `name` labels errors.
inline brotensor::Tensor upload_fp32(const brotensor::safetensors::TensorView& v, int rows, int cols,
                                     brotensor::Device dev, const std::string& name) {
    namespace sf = brotensor::safetensors;
    if (v.dtype != sf::Dtype::F16 && v.dtype != sf::Dtype::F32 && v.dtype != sf::Dtype::BF16)
        throw std::runtime_error(name + " ('" + v.name + "'): expected F16, F32, or BF16");
    if (v.numel() != static_cast<std::int64_t>(rows) * cols)
        throw std::runtime_error(name + " ('" + v.name + "'): shape mismatch (expected " + std::to_string(rows) +
                                 "x" + std::to_string(cols) + ", got " + std::to_string(v.numel()) + " elements)");
    brotensor::Tensor t;
    brotensor::DeviceScope scope(dev);
    sf::upload_as(v, rows, cols, brotensor::Dtype::FP32, t);
    return t;
}

}  // namespace brosoundml::weights
