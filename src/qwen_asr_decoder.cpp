#include "qwen_asr_decoder.h"

#include <sstream>
#include <string>

namespace brosoundml {

std::unique_ptr<brolm::hf::Model> load_qwen_asr_decoder(
    const std::vector<const brotensor::safetensors::File*>& shards, const QwenAsrConfig& cfg) {
    // The text config as the config.json brolm::hf reads.
    std::ostringstream o;
    o.precision(9);
    o << "{\"model_type\":\"qwen3\",\"architectures\":[\"Qwen3ForCausalLM\"]"
      << ",\"vocab_size\":" << cfg.vocab_size << ",\"hidden_size\":" << cfg.hidden_size
      << ",\"intermediate_size\":" << cfg.intermediate_size << ",\"num_hidden_layers\":" << cfg.num_hidden_layers
      << ",\"num_attention_heads\":" << cfg.num_attention_heads
      << ",\"num_key_value_heads\":" << cfg.num_key_value_heads << ",\"head_dim\":" << cfg.head_dim
      << ",\"rms_norm_eps\":" << cfg.rms_norm_eps << ",\"rope_theta\":" << cfg.rope_theta
      << ",\"tie_word_embeddings\":false}";
    brolm::hf::LoadOptions opts;
    opts.skip_prefixes = {"audio_tower."};
    return brolm::hf::Model::load(shards, o.str(), "thinker.", opts);
}

}  // namespace brosoundml
