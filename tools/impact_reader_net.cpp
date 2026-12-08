// The impact reader's training network (impact_reader_net.h).

#include "impact_reader_net.h"

#include <brotensor/ops.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <cmath>
#include <random>

namespace impact_reader {

double gaussianNll(const float* out, const float* y, const char* mask, int B, int L, double beta, bool mseMean,
                   float* dOut) {
    double total = 0;
    long count = 0;
    const double inv = 1.0 / std::max(B, 1);
    for (int i = 0; i < B; ++i) {
        for (int l = 0; l < L; ++l) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            float* d = dOut + static_cast<size_t>(i) * 2 * L + 2 * static_cast<size_t>(l);
            if (!mask[k]) {
                d[0] = d[1] = 0;
                continue;
            }
            const float* o = out + static_cast<size_t>(i) * 2 * L + 2 * static_cast<size_t>(l);
            const double raw = o[1];
            const double lv = std::clamp(raw, static_cast<double>(kLogVarMin), static_cast<double>(kLogVarMax));
            const double r = static_cast<double>(o[0]) - y[k];
            const double ilv = std::exp(-lv);
            total += 0.5 * (lv + r * r * ilv);
            ++count;
            const double w = beta > 0 ? std::exp(beta * lv) : 1.0;
            d[0] = static_cast<float>(inv * (mseMean ? r : w * r * ilv));
            d[1] = (raw > kLogVarMin && raw < kLogVarMax) ? static_cast<float>(inv * w * 0.5 * (1.0 - r * r * ilv)) : 0.0f;
        }
    }
    return count ? total / static_cast<double>(count) : 0.0;
}

Net::Net(const NetConfig& cfg, bt::Device device) : dev_(device) {
    sizes_.push_back(kInputs);
    for (int h : cfg.hidden) sizes_.push_back(h);
    sizes_.push_back(2 * labelCount());
    std::mt19937_64 g(cfg.seed);
    const size_t n = sizes_.size() - 1;
    for (size_t i = 0; i < n; ++i) {
        const int in = sizes_[i], out = sizes_[i + 1];
        // He-uniform for the ReLU layers; the output layer starts small so the
        // first predictions sit near the label means with unit variance.
        const double limit = std::sqrt(6.0 / in) * (i + 1 == n ? 0.1 : 1.0);
        std::uniform_real_distribution<double> u(-limit, limit);
        std::vector<float> w(static_cast<size_t>(in) * out), b(static_cast<size_t>(out), 0.0f);
        for (float& v : w) v = static_cast<float>(u(g));
        W_.push_back(bt::Tensor::from_host_on(dev_, w.data(), out, in));
        b_.push_back(bt::Tensor::from_host_on(dev_, b.data(), out, 1));
        dW_.push_back(bt::Tensor::zeros_on(dev_, out, in));
        db_.push_back(bt::Tensor::zeros_on(dev_, out, 1));
        mW_.push_back(bt::Tensor::zeros_on(dev_, out, in));
        vW_.push_back(bt::Tensor::zeros_on(dev_, out, in));
        mb_.push_back(bt::Tensor::zeros_on(dev_, out, 1));
        vb_.push_back(bt::Tensor::zeros_on(dev_, out, 1));
    }
    // Scratch lives on the device; resize() keeps a tensor's device.
    for (size_t i = 0; i < n; ++i) {
        Z_.push_back(bt::Tensor::empty_on(dev_, 1, sizes_[i + 1], bt::Dtype::FP32));
        A_.push_back(bt::Tensor::empty_on(dev_, 1, sizes_[i + 1], bt::Dtype::FP32));
    }
    X_ = bt::Tensor::empty_on(dev_, 1, kInputs, bt::Dtype::FP32);
    dOut_ = bt::Tensor::empty_on(dev_, 1, sizes_.back(), bt::Dtype::FP32);
}

void Net::forwardDevice(const float* x, int B) {
    X_.resize(B, kInputs, bt::Dtype::FP32);
    X_.copy_from_host_raw(x, static_cast<size_t>(B) * kInputs * sizeof(float));
    const size_t n = W_.size();
    const bt::Tensor* in = &X_;
    for (size_t i = 0; i < n; ++i) {
        Z_[i].resize(B, sizes_[i + 1], bt::Dtype::FP32);
        bt::linear_forward_batched(W_[i], b_[i], *in, Z_[i]);
        if (i + 1 < n) {
            A_[i].resize(B, sizes_[i + 1], bt::Dtype::FP32);
            bt::relu_forward_batched(Z_[i], A_[i]);
            in = &A_[i];
        }
    }
}

void Net::forward(const float* x, int B, std::vector<float>& out, std::vector<float>* embed) {
    forwardDevice(x, B);
    bt::sync(dev_);
    const size_t n = W_.size();
    out.resize(static_cast<size_t>(B) * sizes_.back());
    Z_[n - 1].copy_to_host(out.data());
    if (embed) {
        embed->resize(static_cast<size_t>(B) * sizes_[n - 1]);
        A_[n - 2].copy_to_host(embed->data());
    }
}

double Net::trainStep(const float* x, const float* y, const char* mask, int B, float lr, double beta, bool mseMean) {
    std::vector<float> out, dOut(static_cast<size_t>(B) * sizes_.back());
    forward(x, B, out);
    const double loss = gaussianNll(out.data(), y, mask, B, labelCount(), beta, mseMean, dOut.data());
    dOut_.resize(B, sizes_.back(), bt::Dtype::FP32);
    dOut_.copy_from_host_raw(dOut.data(), dOut.size() * sizeof(float));

    const size_t n = W_.size();
    bt::Tensor dZ = dOut_;
    for (size_t i = n; i-- > 0;) {
        bt::Tensor dA = bt::Tensor::empty_on(dev_, B, sizes_[i], bt::Dtype::FP32);
        dW_[i].zero();
        db_[i].zero();
        const bt::Tensor& in = i == 0 ? X_ : A_[i - 1];
        bt::linear_backward_batched(W_[i], in, dZ, dA, dW_[i], db_[i]);
        if (i > 0) {
            bt::Tensor dZprev = bt::Tensor::empty_on(dev_, B, sizes_[i], bt::Dtype::FP32);
            bt::relu_backward_batched(Z_[i - 1], dA, dZprev);
            dZ = std::move(dZprev);
        }
    }
    ++step_;
    for (size_t i = 0; i < n; ++i) {
        bt::adam_step(W_[i], dW_[i], mW_[i], vW_[i], lr, 0.9f, 0.999f, 1e-8f, step_);
        bt::adam_step(b_[i], db_[i], mb_[i], vb_[i], lr, 0.9f, 0.999f, 1e-8f, step_);
    }
    return loss;
}

std::vector<std::vector<float>> Net::gradients() const {
    bt::sync(dev_);
    std::vector<std::vector<float>> g;
    for (size_t i = 0; i < W_.size(); ++i) {
        g.push_back(dW_[i].to_host_vector());
        g.push_back(db_[i].to_host_vector());
    }
    return g;
}

std::vector<std::vector<float>> Net::parameters() const {
    bt::sync(dev_);
    std::vector<std::vector<float>> p;
    for (size_t i = 0; i < W_.size(); ++i) {
        p.push_back(W_[i].to_host_vector());
        p.push_back(b_[i].to_host_vector());
    }
    return p;
}

void Net::setParameters(const std::vector<std::vector<float>>& p) {
    for (size_t i = 0; i < W_.size(); ++i) {
        W_[i] = bt::Tensor::from_host_on(dev_, p[2 * i].data(), sizes_[i + 1], sizes_[i]);
        b_[i] = bt::Tensor::from_host_on(dev_, p[2 * i + 1].data(), sizes_[i + 1], 1);
    }
}

void Net::exportTo(broaudio::reference::ImpactReader& r) const {
    r.layers = sizes_;
    r.weights.clear();
    r.biases.clear();
    const auto p = parameters();
    for (size_t i = 0; i < W_.size(); ++i) {
        r.weights.push_back(p[2 * i]);
        r.biases.push_back(p[2 * i + 1]);
    }
}

} // namespace impact_reader
