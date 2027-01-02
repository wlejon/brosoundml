#pragma once

// bro.music's shared pieces: the model handles and the option / audio
// shapes native_soundml_music.cpp defines, for the stream binding
// (native_soundml_music_stream.cpp).

#include "host_soundml_internal.h"

#include <brosoundml/yue2.h>
#include <brosoundml/yue2_stream.h>
#include <brosoundml/yue2_vae.h>

#include <cstdint>
#include <memory>
#include <span>
#include <string>

namespace brosoundml::api::music {

struct HostYue2 {
    std::shared_ptr<brosoundml::Yue2> model;
    brotensor::Device device = brotensor::Device::CPU;
    std::string arWeights = "bf16";   // the AR decode weights it was loaded with
    ModelGate busy;
};

struct HostYue2Vae {
    std::shared_ptr<brosoundml::Yue2Vae> vae;
    brotensor::Device device = brotensor::Device::CPU;
    ModelGate busy;
};

struct AudioChunk {
    std::int64_t sample0 = 0;
    brosoundml::StereoAudio audio;
};

HostYue2* yue2Of(Value v);
HostYue2Vae* vaeOf(Value v);
void decorateYue2Vae(ObjectBuilder& b);

// Params common to every entry point; false + err on a shape error.
bool readParams(Value opts, brosoundml::Yue2Params& p, std::string& err);
// { samples (planar Float32Array), channels, frames, sampleRate }
// (makeStereo / readStereo live in native_soundml_music_separate.cpp)
Value makeStereo(const brosoundml::StereoAudio& a);
// { samples (planar), channels, sampleRate } or a mono Float32Array /
// { samples, sampleRate }; `default_rate` when no sampleRate is given.
bool readStereo(Value v, brosoundml::StereoAudio& out, std::string& err, int default_rate = 48000);
// { abc, abcIds (Int32Array), prefix (Int32Array), truncated }
Value makePlan(const brosoundml::Yue2Plan& plan);

// { abc, abcIds, prefix, truncated } -> Yue2Plan; false + err on a shape error.
bool readPlan(Value v, brosoundml::Yue2Plan& plan, std::string& err);

// model.splice(plan, opts) / model.inpaint(plan, semantic, latents, a, b, opts)
// -> AsyncHandle (native_soundml_music_edit.cpp)
Value yue2Splice(Value self, std::span<const Value> a);
Value yue2Inpaint(Value self, std::span<const Value> a);

// model.stream(opts) -> YuE2Stream (native_soundml_music_stream.cpp)
Value yue2Stream(Value self, std::span<const Value> a);
void installStreamClass();
// Knobs are flat in JS (energy, texture, percussion, one field per semantic
// axis); readKnobs leaves fields not given as they are.
void readKnobs(Value v, brosoundml::Yue2Knobs& k);
Value makeKnobs(const brosoundml::Yue2Knobs& k);

// model.endless(opts) -> YuE2Endless (native_soundml_music_endless.cpp), its
// events / stats as JS (native_soundml_music_endless_js.cpp), and
// bro.music.beat(audio, opts).
Value yue2Endless(Value self, std::span<const Value> a);
void installEndlessClass();
Value musicBeat(Value self, std::span<const Value> a);
// bro.music.loadSeparator(dir, opts?) -> Separator | AsyncHandle: HTDemucs
// source separation (native_soundml_music_separate.cpp).
Value loadSeparator(Value self, std::span<const Value> a);
void installSeparatorClass();
// bro.music.writeWav(path, audio, opts?): write planar stereo/mono audio as
// 16-bit, 24-bit PCM, or 32-bit float WAV.
Value musicWriteWav(Value self, std::span<const Value> a);
// { energy, texture, percussion, arrangement, density, timbre: { min, max } }: the clamps
// Yue2Knobs::clamp applies, as a stream's knobRanges and bro.music.knobRanges.
Value knobRanges();
// Continuous [Tags] embedding-layer helpers (native_soundml_music_stream.cpp).
bool readTagEmbeds(Value obj, std::vector<float>& out, std::string& err);
Value yue2EmbedTags(Value self, std::span<const Value> a);
Value yue2EmbedCodecs(Value self, std::span<const Value> a);
Value embedBasis();

}  // namespace brosoundml::api::music
