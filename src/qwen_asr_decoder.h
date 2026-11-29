#pragma once

// Qwen3-ASR text decoder — the stock Qwen3 LLM backbone (28 layers for 0.6B)
// that autoregressively emits the transcript over a mixed text/audio
// embedding stream, with a separate lm_head over the text vocab.
//
// Internal to the qwen_asr target (not in the public include/ surface).
//
// It is brolm's generic decoder (brolm::hf::Model) loaded from the
// checkpoint's `thinker.model.*` / `thinker.lm_head` tensors: ASR position
// ids are identical across the three M-RoPE axes, which reduces to standard
// 1D RoPE, so nothing in it is Qwen3-ASR's own. The model's weights are
// read-only; each transcription or session runs on its own brolm::hf::State
// (KV cache + the captured single-token decode step).

#include "brosoundml/qwen_asr.h"

#include <brolm/hf.h>
#include <brotensor/safetensors.h>

#include <memory>
#include <vector>

namespace brosoundml {

// Load the decoder from the checkpoint's shards on the current default
// device (FP16 weights and activations on a GPU, FP32 on the CPU).
std::unique_ptr<brolm::hf::Model> load_qwen_asr_decoder(
    const std::vector<const brotensor::safetensors::File*>& shards, const QwenAsrConfig& cfg);

}  // namespace brosoundml
