#pragma once
//
// The impact reader's network for training (tools/impact_reader_train.cpp):
// a multilayer perceptron on brotensor, ReLU hidden layers and a linear
// output with a mean and a log-variance per label, trained with Adam on a
// Gaussian negative log-likelihood. The loss and its gradient are computed on
// the host (the output is a few dozen values per row); the layers' forward and
// backward run on the chosen device. exportTo() fills the layer part of a
// broaudio ImpactReader, whose plain-C++ forward pass is the one that ships.

#include "impact_reader_data.h"

#include <broaudio/reference/reader.h>
#include <brotensor/tensor.h>

#include <cstdint>
#include <vector>

namespace impact_reader {

namespace bt = brotensor;

constexpr float kLogVarMin = -14.0f, kLogVarMax = 8.0f;  // as broaudio's reader clamps

// The loss over a batch and its gradient. out and dOut are B x 2L (mean then
// log-variance per label, standardised units); y is B x L standardised;
// mask B x L says which entries count. beta > 0 weights each entry by
// sigma^(2 beta) without differentiating the weight (beta-NLL), which keeps
// the means learning where the variance is large. mseMean: the mean's
// gradient is the plain squared error's (a warm-up). Returns the mean
// unweighted NLL over the counted entries; dOut is divided by B.
double gaussianNll(const float* out, const float* y, const char* mask, int B, int L, double beta, bool mseMean,
                   float* dOut);

struct NetConfig {
    std::vector<int> hidden = {256, 256, 128};
    uint64_t seed = 1;
};

class Net {
public:
    Net(const NetConfig& cfg, bt::Device device);

    const std::vector<int>& sizes() const { return sizes_; }

    // x: B x kInputs on the host. out: B x 2L; embed (optional): B x the last hidden size.
    void forward(const float* x, int B, std::vector<float>& out, std::vector<float>* embed = nullptr);

    // Forward, the loss (gaussianNll), backward and an Adam step at `lr`.
    double trainStep(const float* x, const float* y, const char* mask, int B, float lr, double beta, bool mseMean);

    // Gradients of the last trainStep (host copies), per layer: W then b.
    std::vector<std::vector<float>> gradients() const;
    // Parameters to and from the host, per layer: W then b.
    std::vector<std::vector<float>> parameters() const;
    void setParameters(const std::vector<std::vector<float>>& p);

    // Fills r.layers, r.weights and r.biases.
    void exportTo(broaudio::reference::ImpactReader& r) const;

private:
    void forwardDevice(const float* x, int B);

    bt::Device dev_;
    std::vector<int> sizes_;
    std::vector<bt::Tensor> W_, b_, dW_, db_, mW_, vW_, mb_, vb_;
    std::vector<bt::Tensor> Z_, A_;  // per layer: pre-activation and (hidden) post-activation
    bt::Tensor X_, dOut_;
    int step_ = 0;
};

} // namespace impact_reader
