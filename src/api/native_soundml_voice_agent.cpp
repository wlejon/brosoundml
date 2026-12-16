#include "host_soundml_internal.h"
#include "soundml_stt_internal.h"
#include "soundml_tts_internal.h"
#include "soundml_listen_internal.h"
#include "brosoundml/voice_agent.h"
#include "brosoundml/whisper.h"
#include "brosoundml/kokoro.h"
#include "brosoundml/bc_resnet2d.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace brosoundml::api {

HostClass g_voiceAgentClass;
HostClass g_bcResnet2dClass;

struct HostBcResnet2d {
    std::shared_ptr<const BcResnet2d> model;
};

struct VoiceAgentEvent {
    enum class Type {
        StateChanged,
        SpeechStart,
        SpeechEnd,
        Transcript,
        ResponseText,
        AudioOutput,
        BargeIn,
        SttRequest,
        TextRequest
    };
    Type type;
    VoiceAgentState oldState = VoiceAgentState::Idle;
    VoiceAgentState newState = VoiceAgentState::Idle;
    std::vector<float> samples;
    std::string text;
    std::shared_ptr<std::promise<std::string>> promise;
};

struct VoiceAgentEventQueue {
    static constexpr size_t kCapacity = 512;
    std::mutex mtx;
    std::vector<VoiceAgentEvent> events;

    void push(VoiceAgentEvent ev) {
        std::lock_guard<std::mutex> lock(mtx);
        if (events.size() < kCapacity) {
            events.push_back(std::move(ev));
        } else if (ev.promise) {
            try { ev.promise->set_value(""); } catch (...) {}
        }
    }

    void drain(std::vector<VoiceAgentEvent>& out) {
        std::lock_guard<std::mutex> lock(mtx);
        out.swap(events);
        events.clear();
    }
};

struct HostVoiceAgent {
    std::shared_ptr<std::atomic<bool>> alive = std::make_shared<std::atomic<bool>>(true);
    std::atomic<std::thread::id> ownerThreadId;
    VoiceAgentEventQueue eventQueue;

    ev::Persistent onStateChangedCb;
    ev::Persistent onSpeechStartCb;
    ev::Persistent onSpeechEndCb;
    ev::Persistent onTranscriptCb;
    ev::Persistent onResponseTextCb;
    ev::Persistent onAudioOutputCb;
    ev::Persistent onBargeInCb;
    ev::Persistent textHandlerCb;
    ev::Persistent sttHandlerCb;
    ev::Persistent ttsHandlerCb;
    ev::Persistent tokenizerCb;
    ev::Persistent phonemizerCb;

    std::unique_ptr<VoiceAgent> agent;

    HostVoiceAgent();
    ~HostVoiceAgent();

    void clearCallbacks() {
        for (ev::Persistent* p : {&onStateChangedCb, &onSpeechStartCb, &onSpeechEndCb,
                                  &onTranscriptCb, &onResponseTextCb, &onAudioOutputCb,
                                  &onBargeInCb, &textHandlerCb, &sttHandlerCb,
                                  &ttsHandlerCb, &tokenizerCb, &phonemizerCb}) {
            *p = ev::Persistent();
        }
    }

    void queueEvent(VoiceAgentEvent ev);
    void drainEvents();
};

namespace {

std::mutex g_voiceAgentRegMtx;
std::vector<HostVoiceAgent*> g_activeVoiceAgents;

void registerVoiceAgent(HostVoiceAgent* h) {
    std::lock_guard<std::mutex> lock(g_voiceAgentRegMtx);
    g_activeVoiceAgents.push_back(h);
}

void unregisterVoiceAgent(HostVoiceAgent* h) {
    std::lock_guard<std::mutex> lock(g_voiceAgentRegMtx);
    auto it = std::find(g_activeVoiceAgents.begin(), g_activeVoiceAgents.end(), h);
    if (it != g_activeVoiceAgents.end()) {
        g_activeVoiceAgents.erase(it);
    }
}

bool isVoiceAgentActive(HostVoiceAgent* h) {
    std::lock_guard<std::mutex> lock(g_voiceAgentRegMtx);
    return std::find(g_activeVoiceAgents.begin(), g_activeVoiceAgents.end(), h) != g_activeVoiceAgents.end();
}

void cancelPendingEvents(VoiceAgentEventQueue& q) {
    std::vector<VoiceAgentEvent> batch;
    q.drain(batch);
    for (auto& ev : batch) {
        if (ev.promise) {
            try { ev.promise->set_value(""); } catch (...) {}
        }
    }
}

inline const char* voiceAgentStateToJs(VoiceAgentState s) {
    switch (s) {
        case VoiceAgentState::Idle:      return "idle";
        case VoiceAgentState::Listening: return "listening";
        case VoiceAgentState::Thinking:  return "thinking";
        case VoiceAgentState::Speaking:  return "speaking";
    }
    return "unknown";
}

}  // namespace

HostVoiceAgent::HostVoiceAgent() : ownerThreadId(std::this_thread::get_id()) {
    registerVoiceAgent(this);
}

HostVoiceAgent::~HostVoiceAgent() {
    alive->store(false, std::memory_order_release);
    unregisterVoiceAgent(this);
    cancelPendingEvents(eventQueue);
    agent.reset();
    cancelPendingEvents(eventQueue);
    clearCallbacks();
}

void HostVoiceAgent::queueEvent(VoiceAgentEvent ev) {
    if (!alive->load(std::memory_order_acquire)) {
        if (ev.promise) {
            try { ev.promise->set_value(""); } catch (...) {}
        }
        return;
    }
    eventQueue.push(std::move(ev));
    if (std::this_thread::get_id() == ownerThreadId.load(std::memory_order_relaxed)) {
        drainEvents();
    }
}

void HostVoiceAgent::drainEvents() {
    auto aliveFlag = alive;
    if (!aliveFlag || !aliveFlag->load(std::memory_order_acquire)) return;
    auto cur = std::this_thread::get_id();
    auto expected = ownerThreadId.load(std::memory_order_relaxed);
    if (expected != std::thread::id{} && cur != expected) return;
    std::vector<VoiceAgentEvent> batch;
    eventQueue.drain(batch);
    for (auto& ev : batch) {
        if (!aliveFlag->load(std::memory_order_acquire)) {
            if (ev.promise) {
                try { ev.promise->set_value(""); } catch (...) {}
            }
            continue;
        }
        switch (ev.type) {
            case VoiceAgentEvent::Type::StateChanged: {
                ev::Persistent cb(onStateChangedCb.get());
                if (ev::isFunction(cb.get())) {
                    ev::Persistent a0(ev::fromUtf8(voiceAgentStateToJs(ev.oldState)));
                    Value a1 = ev::fromUtf8(voiceAgentStateToJs(ev.newState));
                    callCallback2(cb.get(), a0.get(), a1);
                }
                break;
            }
            case VoiceAgentEvent::Type::SpeechStart: {
                ev::Persistent cb(onSpeechStartCb.get());
                if (ev::isFunction(cb.get())) callCallback(cb.get(), {});
                break;
            }
            case VoiceAgentEvent::Type::SpeechEnd: {
                ev::Persistent cb(onSpeechEndCb.get());
                if (ev::isFunction(cb.get())) callCallback1(cb.get(), makeFloat32Array(ev.samples));
                break;
            }
            case VoiceAgentEvent::Type::Transcript: {
                ev::Persistent cb(onTranscriptCb.get());
                if (ev::isFunction(cb.get())) callCallback1(cb.get(), ev::fromUtf8(ev.text));
                break;
            }
            case VoiceAgentEvent::Type::ResponseText: {
                ev::Persistent cb(onResponseTextCb.get());
                if (ev::isFunction(cb.get())) callCallback1(cb.get(), ev::fromUtf8(ev.text));
                break;
            }
            case VoiceAgentEvent::Type::AudioOutput: {
                ev::Persistent cb(onAudioOutputCb.get());
                if (ev::isFunction(cb.get())) callCallback1(cb.get(), makeFloat32Array(ev.samples));
                break;
            }
            case VoiceAgentEvent::Type::BargeIn: {
                ev::Persistent cb(onBargeInCb.get());
                if (ev::isFunction(cb.get())) callCallback(cb.get(), {});
                break;
            }
            case VoiceAgentEvent::Type::SttRequest:
                if (ev.promise) {
                    std::string result;
                    ev::Persistent cb(sttHandlerCb.get());
                    if (ev::isFunction(cb.get())) {
                        Value a0 = makeFloat32Array(ev.samples);
                        ev::CallResult r = ev::call(cb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
                        if (!r.thrown && ev::isString(r.value)) {
                            result = ev::toUtf8(r.value);
                        }
                    }
                    try { ev.promise->set_value(std::move(result)); } catch (...) {}
                }
                break;
            case VoiceAgentEvent::Type::TextRequest:
                if (ev.promise) {
                    std::string result;
                    ev::Persistent cb(textHandlerCb.get());
                    if (ev::isFunction(cb.get())) {
                        Value a0 = ev::fromUtf8(ev.text);
                        ev::CallResult r = ev::call(cb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
                        if (!r.thrown && ev::isString(r.value)) {
                            result = ev::toUtf8(r.value);
                        }
                    }
                    try { ev.promise->set_value(std::move(result)); } catch (...) {}
                }
                break;
        }
    }
}

void tickVoiceAgent() {
    std::vector<HostVoiceAgent*> agents;
    {
        std::lock_guard<std::mutex> lock(g_voiceAgentRegMtx);
        agents = g_activeVoiceAgents;
    }
    const auto curThread = std::this_thread::get_id();
    for (auto* a : agents) {
        if (!isVoiceAgentActive(a)) continue;
        if (a->ownerThreadId.load(std::memory_order_relaxed) == curThread) {
            a->drainEvents();
        }
    }
}

void cleanupVoiceAgent() {
    std::vector<HostVoiceAgent*> agents;
    {
        std::lock_guard<std::mutex> lock(g_voiceAgentRegMtx);
        agents.swap(g_activeVoiceAgents);
    }
    for (auto* a : agents) {
        if (!a) continue;
        a->alive->store(false, std::memory_order_release);
        cancelPendingEvents(a->eventQueue);
        a->agent.reset();
        cancelPendingEvents(a->eventQueue);
        a->clearCallbacks();
    }
}

namespace {

HostVoiceAgent* agentSelf(Value self) {
    if (!g_voiceAgentClass.isInstance(self)) return nullptr;
    return static_cast<HostVoiceAgent*>(g_voiceAgentClass.unwrap(self));
}

void wireAgentCallbacks(HostVoiceAgent* host) {
    host->agent->on_state_changed([host](VoiceAgentState old_s, VoiceAgentState new_s) {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::StateChanged;
        ev.oldState = old_s;
        ev.newState = new_s;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_speech_start([host]() {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::SpeechStart;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_speech_end([host](const AudioBuffer& utterance) {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::SpeechEnd;
        ev.samples = utterance.samples;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_transcript([host](const std::string& transcript) {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::Transcript;
        ev.text = transcript;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_response_text([host](const std::string& responseText) {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::ResponseText;
        ev.text = responseText;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_audio_output([host](const AudioBuffer& audio) {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::AudioOutput;
        ev.samples = audio.samples;
        host->queueEvent(std::move(ev));
    });

    host->agent->on_barge_in([host]() {
        VoiceAgentEvent ev;
        ev.type = VoiceAgentEvent::Type::BargeIn;
        host->queueEvent(std::move(ev));
    });
}

void attachSttHandler(HostVoiceAgent* h, Value fn) {
    if (ev::isUndefined(fn) || ev::isNull(fn)) {
        h->sttHandlerCb = ev::Persistent();
        h->agent->set_stt_handler(nullptr);
    } else if (ev::isFunction(fn)) {
        h->sttHandlerCb = ev::Persistent(fn);
        h->agent->set_stt_handler([h](const AudioBuffer& utterance) -> std::string {
            if (std::this_thread::get_id() == h->ownerThreadId.load(std::memory_order_relaxed)) {
                if (!ev::isFunction(h->sttHandlerCb.get())) return "";
                Value a0 = makeFloat32Array(utterance.samples);
                ev::CallResult r = ev::call(h->sttHandlerCb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
                if (!r.thrown && ev::isString(r.value)) {
                    return ev::toUtf8(r.value);
                }
                return "";
            }
            auto promise = std::make_shared<std::promise<std::string>>();
            auto future = promise->get_future();
            VoiceAgentEvent ev;
            ev.type = VoiceAgentEvent::Type::SttRequest;
            ev.samples = utterance.samples;
            ev.promise = promise;
            h->queueEvent(std::move(ev));
            if (future.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
                return future.get();
            }
            return "";
        });
    }
}

void attachTextHandler(HostVoiceAgent* h, Value fn) {
    if (ev::isUndefined(fn) || ev::isNull(fn)) {
        h->textHandlerCb = ev::Persistent();
        h->agent->set_text_handler(nullptr);
    } else if (ev::isFunction(fn)) {
        h->textHandlerCb = ev::Persistent(fn);
        h->agent->set_text_handler([h](const std::string& query) -> std::string {
            if (std::this_thread::get_id() == h->ownerThreadId.load(std::memory_order_relaxed)) {
                if (!ev::isFunction(h->textHandlerCb.get())) return "";
                Value a0 = ev::fromUtf8(query);
                ev::CallResult r = ev::call(h->textHandlerCb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
                if (!r.thrown && ev::isString(r.value)) {
                    return ev::toUtf8(r.value);
                }
                return "";
            }
            auto promise = std::make_shared<std::promise<std::string>>();
            auto future = promise->get_future();
            VoiceAgentEvent ev;
            ev.type = VoiceAgentEvent::Type::TextRequest;
            ev.text = query;
            ev.promise = promise;
            h->queueEvent(std::move(ev));
            if (future.wait_for(std::chrono::seconds(5)) == std::future_status::ready) {
                return future.get();
            }
            return "";
        });
    }
}

void attachTtsHandler(HostVoiceAgent* h, Value fn) {
    if (ev::isUndefined(fn) || ev::isNull(fn)) {
        h->ttsHandlerCb = ev::Persistent();
        h->agent->set_tts_handler(nullptr);
    } else if (ev::isFunction(fn)) {
        h->ttsHandlerCb = ev::Persistent(fn);
        h->agent->set_tts_handler([h](const std::string& text, VoiceAgent::TtsChunkCallback chunk_cb) {
            if (!ev::isFunction(h->ttsHandlerCb.get())) return;
            // emitChunk reaches chunk_cb only while this handler call is on
            // the stack: a script that keeps emitChunk and calls it later
            // gets a no-op, not a dangling reference.
            auto live = std::make_shared<const VoiceAgent::TtsChunkCallback*>(&chunk_cb);
            ev::Persistent emitCb(ev::makeFunction([live, h](Value, std::span<const Value> cArgs) -> Value {
                if (cArgs.empty() || !*live) return ev::undefined();
                AudioBuffer buf;
                buf.sample_rate = h->agent->config().tts_sample_rate;
                bool ok = false;
                if (ev::isObject(cArgs[0]) && !ev::isTypedArray(cArgs[0]) && hasProperty(cArgs[0], "samples")) {
                    buf.samples = readFloat32Array(ev::getProperty(cArgs[0], "samples"), &ok);
                    buf.sample_rate = getPropertyInt(cArgs[0], "sampleRate", buf.sample_rate);
                } else {
                    buf.samples = readFloat32Array(cArgs[0], &ok);
                }
                if (ok && !buf.samples.empty()) {
                    (**live)(buf);
                }
                return ev::undefined();
            }, 1));

            Value a0 = ev::fromUtf8(text);
            const Value callArgs[2] = {a0, emitCb.get()};
            ev::CallResult r = ev::call(h->ttsHandlerCb.get(), ev::undefined(), std::span<const Value>(callArgs, 2));
            *live = nullptr;
            if (!r.thrown && !ev::isUndefined(r.value) && !ev::isNull(r.value)) {
                bool ok = false;
                auto samples = readFloat32Array(r.value, &ok);
                if (ok && !samples.empty()) {
                    AudioBuffer buf;
                    buf.sample_rate = h->agent->config().tts_sample_rate;
                    buf.samples = std::move(samples);
                    chunk_cb(buf);
                }
            }
        });
    }
}

void attachTokenizer(HostVoiceAgent* h, Value fn) {
    if (ev::isUndefined(fn) || ev::isNull(fn)) {
        h->tokenizerCb = ev::Persistent();
        h->agent->set_stt_tokenizer(nullptr);
    } else if (g_whisperTokenizerClass.isInstance(fn)) {
        h->tokenizerCb = ev::Persistent(fn);
        auto* wt = static_cast<HostWhisperTokenizer*>(g_whisperTokenizerClass.unwrap(fn));
        if (wt && wt->tok) {
            auto* tok = wt->tok.get();
            h->agent->set_stt_tokenizer([tok](const std::vector<int32_t>& ids) {
                return tok->decode(ids, /*skip_special=*/true);
            });
        }
    } else if (g_parakeetTokenizerClass.isInstance(fn)) {
        h->tokenizerCb = ev::Persistent(fn);
        auto* pt = static_cast<HostParakeetTokenizer*>(g_parakeetTokenizerClass.unwrap(fn));
        if (pt && pt->tok) {
            auto* tok = pt->tok.get();
            h->agent->set_stt_tokenizer([tok](const std::vector<int32_t>& ids) {
                return tok->decode(ids);
            });
        }
    } else if (ev::isFunction(fn)) {
        h->tokenizerCb = ev::Persistent(fn);
        h->agent->set_stt_tokenizer([h](const std::vector<int32_t>& ids) -> std::string {
            if (!ev::isFunction(h->tokenizerCb.get())) return "";
            Value a0 = makeInt32Array(ids);
            ev::CallResult r = ev::call(h->tokenizerCb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
            if (!r.thrown && ev::isString(r.value)) {
                return ev::toUtf8(r.value);
            }
            return "";
        });
    }
}

void attachPhonemizer(HostVoiceAgent* h, Value fn) {
    if (ev::isUndefined(fn) || ev::isNull(fn)) {
        h->phonemizerCb = ev::Persistent();
        h->agent->set_phonemizer(VoiceAgent::PhonemeHandler{});
        h->agent->set_phonemizer(std::shared_ptr<g2p::Phonemizer>{});
    } else if (ev::isFunction(fn)) {
        h->phonemizerCb = ev::Persistent(fn);
        h->agent->set_phonemizer([h](const std::string& text) -> std::vector<int32_t> {
            if (!ev::isFunction(h->phonemizerCb.get())) return {};
            Value a0 = ev::fromUtf8(text);
            ev::CallResult r = ev::call(h->phonemizerCb.get(), ev::undefined(), std::span<const Value>(&a0, 1));
            if (!r.thrown && ev::isTypedArray(r.value)) {
                bool ok = false;
                return readInt32Array(r.value, &ok);
            }
            return {};
        });
    }
}

Value createVoiceAgentInstance(std::span<const Value> a) {
    VoiceAgentConfig cfg;
    ev::Persistent optsP(!a.empty() && ev::isObject(a[0]) ? a[0] : ev::undefined());
    if (ev::isObject(optsP.get())) {
        getIntOpt(optsP.get(), "sampleRate", cfg.sample_rate);
        getIntOpt(optsP.get(), "sample_rate", cfg.sample_rate);
        getIntOpt(optsP.get(), "ttsSampleRate", cfg.tts_sample_rate);
        getIntOpt(optsP.get(), "tts_sample_rate", cfg.tts_sample_rate);
        getFloatOpt(optsP.get(), "vadThreshold", cfg.vad_threshold);
        getFloatOpt(optsP.get(), "vad_threshold", cfg.vad_threshold);
        getFloatOpt(optsP.get(), "vadEnergyThreshold", cfg.vad_energy_threshold);
        getFloatOpt(optsP.get(), "vad_energy_threshold", cfg.vad_energy_threshold);
        getIntOpt(optsP.get(), "minSpeechFrames", cfg.min_speech_frames);
        getIntOpt(optsP.get(), "min_speech_frames", cfg.min_speech_frames);
        getIntOpt(optsP.get(), "silenceHangoverFrames", cfg.silence_hangover_frames);
        getIntOpt(optsP.get(), "silence_hangover_frames", cfg.silence_hangover_frames);
        getIntOpt(optsP.get(), "maxUtteranceFrames", cfg.max_utterance_frames);
        getIntOpt(optsP.get(), "max_utterance_frames", cfg.max_utterance_frames);
        getBoolOpt(optsP.get(), "enableBargeIn", cfg.enable_barge_in);
        getBoolOpt(optsP.get(), "enable_barge_in", cfg.enable_barge_in);
        getIntOpt(optsP.get(), "hopLength", cfg.hop_length);
        getIntOpt(optsP.get(), "hop_length", cfg.hop_length);
        getIntOpt(optsP.get(), "winLength", cfg.win_length);
        getIntOpt(optsP.get(), "win_length", cfg.win_length);
        getIntOpt(optsP.get(), "nMels", cfg.n_mels);
        getIntOpt(optsP.get(), "n_mels", cfg.n_mels);
    }

    auto host = std::make_unique<HostVoiceAgent>();
    std::string err;
    if (!runSoundmlCpp(err, [&] { host->agent = std::make_unique<VoiceAgent>(cfg); }))
        return ev::throwError("VoiceAgent: " + err);

    HostVoiceAgent* rawHost = host.get();
    wireAgentCallbacks(rawHost);

    if (ev::isObject(optsP.get())) {
        if (hasProperty(optsP.get(), "onStateChanged")) rawHost->onStateChangedCb = getFunctionOpt(optsP.get(), "onStateChanged");
        if (hasProperty(optsP.get(), "onSpeechStart")) rawHost->onSpeechStartCb = getFunctionOpt(optsP.get(), "onSpeechStart");
        if (hasProperty(optsP.get(), "onSpeechEnd")) rawHost->onSpeechEndCb = getFunctionOpt(optsP.get(), "onSpeechEnd");
        if (hasProperty(optsP.get(), "onTranscript")) rawHost->onTranscriptCb = getFunctionOpt(optsP.get(), "onTranscript");
        if (hasProperty(optsP.get(), "onResponseText")) rawHost->onResponseTextCb = getFunctionOpt(optsP.get(), "onResponseText");
        if (hasProperty(optsP.get(), "onAudioOutput")) rawHost->onAudioOutputCb = getFunctionOpt(optsP.get(), "onAudioOutput");
        if (hasProperty(optsP.get(), "onBargeIn")) rawHost->onBargeInCb = getFunctionOpt(optsP.get(), "onBargeIn");
        if (hasProperty(optsP.get(), "sttHandler")) attachSttHandler(rawHost, ev::getProperty(optsP.get(), "sttHandler"));
        if (hasProperty(optsP.get(), "textHandler")) attachTextHandler(rawHost, ev::getProperty(optsP.get(), "textHandler"));
        if (hasProperty(optsP.get(), "ttsHandler")) attachTtsHandler(rawHost, ev::getProperty(optsP.get(), "ttsHandler"));
        if (hasProperty(optsP.get(), "tokenizer")) attachTokenizer(rawHost, ev::getProperty(optsP.get(), "tokenizer"));
        if (hasProperty(optsP.get(), "sttTokenizer")) attachTokenizer(rawHost, ev::getProperty(optsP.get(), "sttTokenizer"));
        if (hasProperty(optsP.get(), "phonemizer")) attachPhonemizer(rawHost, ev::getProperty(optsP.get(), "phonemizer"));
    }

    return g_voiceAgentClass.createInstance(std::move(host));
}

Value ctorVoiceAgent(Value, std::span<const Value> a) {
    return createVoiceAgentInstance(a);
}

void decorateVoiceAgent(ObjectBuilder& b) {
    // ── Accessors ──
    b.accessor("state", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("state: not a VoiceAgent");
        return ev::fromUtf8(voiceAgentStateToJs(h->agent->state()));
    });

    b.accessor("lastVadScore", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("lastVadScore: not a VoiceAgent");
        return ev::fromDouble(h->agent->last_vad_score());
    });

    b.accessor("lastEnergy", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("lastEnergy: not a VoiceAgent");
        return ev::fromDouble(h->agent->last_energy());
    });

    b.accessor("utteranceFrameCount", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("utteranceFrameCount: not a VoiceAgent");
        return ev::fromDouble(h->agent->utterance_frame_count());
    });

    b.accessor("isIdle", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("isIdle: not a VoiceAgent");
        return ev::fromBool(h->agent->is_idle());
    });

    b.accessor("isListening", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("isListening: not a VoiceAgent");
        return ev::fromBool(h->agent->is_listening());
    });

    b.accessor("isThinking", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("isThinking: not a VoiceAgent");
        return ev::fromBool(h->agent->is_thinking());
    });

    b.accessor("isSpeaking", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("isSpeaking: not a VoiceAgent");
        return ev::fromBool(h->agent->is_speaking());
    });

    b.accessor("config", [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("config: not a VoiceAgent");
        const auto& c = h->agent->config();
        ObjectBuilder obj;
        obj.set("sampleRate", static_cast<double>(c.sample_rate));
        obj.set("ttsSampleRate", static_cast<double>(c.tts_sample_rate));
        obj.set("vadThreshold", static_cast<double>(c.vad_threshold));
        obj.set("vadEnergyThreshold", static_cast<double>(c.vad_energy_threshold));
        obj.set("minSpeechFrames", static_cast<double>(c.min_speech_frames));
        obj.set("silenceHangoverFrames", static_cast<double>(c.silence_hangover_frames));
        obj.set("maxUtteranceFrames", static_cast<double>(c.max_utterance_frames));
        obj.set("enableBargeIn", c.enable_barge_in);
        obj.set("hopLength", static_cast<double>(c.hop_length));
        obj.set("winLength", static_cast<double>(c.win_length));
        obj.set("nMels", static_cast<double>(c.n_mels));
        return obj.get();
    });

    // ── Methods ──
    b.def("pump", 0, [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("pump: not a VoiceAgent");
        h->ownerThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
        h->drainEvents();
        return ev::undefined();
    });

    b.def("feed", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("feed: not a VoiceAgent");
        if (a.empty()) return ev::throwTypeError("feed(samples): samples required");
        h->ownerThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
        // Always a copy: feed() fires the agent's callbacks synchronously on
        // this thread, which run JS and may move the typed array's store.
        if (ev::isObject(a[0]) && !ev::isTypedArray(a[0]) && hasProperty(a[0], "samples")) {
            Value samplesProp = ev::getProperty(a[0], "samples");
            bool ok = false;
            auto vec = readFloat32Array(samplesProp, &ok);
            if (ok) {
                h->agent->feed(vec.data(), static_cast<int>(vec.size()));
                h->drainEvents();
                return ev::undefined();
            }
        }
        bool ok = false;
        auto vec = readFloat32Array(a[0], &ok);
        if (!ok) return ev::throwTypeError("feed(samples): samples must be a Float32Array or number[]");
        h->agent->feed(vec.data(), static_cast<int>(vec.size()));
        h->drainEvents();
        return ev::undefined();
    });

    b.def("speak", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("speak: not a VoiceAgent");
        if (!isStringArg(a, 0)) return ev::throwTypeError("speak(text): text required");
        h->ownerThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
        h->agent->speak(strAt(a, 0));
        h->drainEvents();
        return ev::undefined();
    });

    b.def("interrupt", 0, [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("interrupt: not a VoiceAgent");
        h->ownerThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
        h->agent->interrupt();
        h->drainEvents();
        return ev::undefined();
    });

    b.def("reset", 0, [](Value self, std::span<const Value>) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("reset: not a VoiceAgent");
        h->ownerThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
        h->agent->reset();
        h->drainEvents();
        return ev::undefined();
    });

    // ── Model Attachments ──
    b.def("setVad", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setVad: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            h->agent->set_vad_model(nullptr);
            return self;
        }
        // Brand-checked only: a handle of another class is refused, never
        // reinterpreted.
        if (auto* w = static_cast<HostBcResnet2d*>(g_bcResnet2dClass.unwrap(a[0]))) {
            if (w->model) {
                h->agent->set_vad_model(w->model);
                return self;
            }
        }
        if (isStringArg(a, 0)) {
            const std::string path = resolvePath(strAt(a, 0));
            if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
            return callSoundmlOp("setVad: failed to load model: ", [&]() -> Value {
                auto net = std::make_shared<const BcResnet2d>(
                    BcResnet2d::load(path, autoDevice()));
                h->agent->set_vad_model(net);
                return self;
            });
        }
        return ev::throwTypeError("setVad(vadModel): valid BcResnet2d model required");
    });

    b.def("setWhisper", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setWhisper: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            h->agent->set_whisper(nullptr);
            return self;
        }
        std::shared_ptr<Whisper> whisper;
        if (auto* wm = static_cast<HostWhisperModel*>(g_whisperModelClass.unwrap(a[0]))) {
            whisper = wm->model;
        } else if (auto* ws = static_cast<HostWhisperSession*>(g_whisperSessionClass.unwrap(a[0]))) {
            whisper = ws->model;
        }
        if (!whisper) {
            return ev::throwTypeError("setWhisper(whisperModel): valid WhisperModel required");
        }
        h->agent->set_whisper(std::move(whisper));
        if (a.size() > 1 && !ev::isUndefined(a[1]) && !ev::isNull(a[1])) {
            attachTokenizer(h, a[1]);
        }
        return self;
    });

    b.def("setParakeet", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setParakeet: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            h->agent->set_parakeet(nullptr);
            return self;
        }
        std::shared_ptr<Parakeet> parakeet;
        if (auto* pm = static_cast<HostParakeetModel*>(g_parakeetModelClass.unwrap(a[0]))) {
            parakeet = pm->model;
        } else if (auto* ps = static_cast<HostParakeetSession*>(g_parakeetSessionClass.unwrap(a[0]))) {
            parakeet = ps->model;
        }
        if (!parakeet) {
            return ev::throwTypeError("setParakeet(parakeetModel): valid ParakeetModel required");
        }
        h->agent->set_parakeet(std::move(parakeet));
        if (a.size() > 1 && !ev::isUndefined(a[1]) && !ev::isNull(a[1])) {
            attachTokenizer(h, a[1]);
        }
        return self;
    });

    b.def("setKokoro", 3, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setKokoro: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            h->agent->set_kokoro(nullptr, {});
            return self;
        }
        std::shared_ptr<Kokoro> kokoro;
        if (auto* km = static_cast<HostKokoro*>(g_kokoroClass.unwrap(a[0]))) kokoro = km->model;
        if (!kokoro) {
            return ev::throwTypeError("setKokoro(kokoroModel, voice): valid KokoroModel required");
        }

        Voice voice;
        if (a.size() > 1 && !ev::isUndefined(a[1]) && !ev::isNull(a[1])) {
            if (auto* hv = static_cast<HostVoice*>(g_voiceClass.unwrap(a[1]))) {
                voice = hv->voice;
            } else if (isStringArg(a, 1)) {
                std::string vpath = resolvePath(strAt(a, 1));
                if (PathRefusal r = checkReadAccess({vpath})) return throwRefusal(r);
                std::string err;
                if (!runSoundmlCpp(err, [&] { voice = kokoro->load_voice(vpath); }))
                    return ev::throwError("setKokoro: failed to load voice: " + err);
            } else {
                return ev::throwTypeError("setKokoro: voice must be a Voice object or voice path string");
            }
        }
        h->agent->set_kokoro(std::move(kokoro), std::move(voice));
        if (a.size() > 2 && !ev::isUndefined(a[2]) && !ev::isNull(a[2])) {
            attachPhonemizer(h, a[2]);
        }
        return self;
    });

    b.def("setTokenizer", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setTokenizer: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachTokenizer(h, ev::undefined());
        } else {
            attachTokenizer(h, a[0]);
        }
        return self;
    });

    b.def("setSttTokenizer", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setSttTokenizer: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachTokenizer(h, ev::undefined());
        } else {
            attachTokenizer(h, a[0]);
        }
        return self;
    });

    b.def("setPhonemizer", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setPhonemizer: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachPhonemizer(h, ev::undefined());
        } else {
            attachPhonemizer(h, a[0]);
        }
        return self;
    });

    // ── Custom Handlers ──
    b.def("setSttHandler", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setSttHandler: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachSttHandler(h, ev::undefined());
        } else if (ev::isFunction(a[0])) {
            attachSttHandler(h, a[0]);
        } else {
            return ev::throwTypeError("setSttHandler(fn): argument must be a function");
        }
        return self;
    });

    b.def("setTextHandler", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setTextHandler: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachTextHandler(h, ev::undefined());
        } else if (ev::isFunction(a[0])) {
            attachTextHandler(h, a[0]);
        } else {
            return ev::throwTypeError("setTextHandler(fn): argument must be a function");
        }
        return self;
    });

    b.def("setTtsHandler", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* h = agentSelf(self);
        if (!h || !h->agent) return ev::throwTypeError("setTtsHandler: not a VoiceAgent");
        if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
            attachTtsHandler(h, ev::undefined());
        } else if (ev::isFunction(a[0])) {
            attachTtsHandler(h, a[0]);
        } else {
            return ev::throwTypeError("setTtsHandler(fn): argument must be a function");
        }
        return self;
    });

    // ── Callback Setters ──
    auto makeSetter = [](const char* name, ev::Persistent HostVoiceAgent::*member) {
        return [name, member](Value self, std::span<const Value> a) -> Value {
            auto* h = agentSelf(self);
            if (!h || !h->agent) return ev::throwTypeError(std::string(name) + ": not a VoiceAgent");
            if (a.empty() || ev::isUndefined(a[0]) || ev::isNull(a[0])) {
                h->*member = ev::Persistent();
            } else if (ev::isFunction(a[0])) {
                h->*member = ev::Persistent(a[0]);
            } else {
                return ev::throwTypeError(std::string(name) + ": argument must be a function");
            }
            return self;
        };
    };

    b.def("onStateChanged", 1, makeSetter("onStateChanged", &HostVoiceAgent::onStateChangedCb));
    b.def("onSpeechStart",  1, makeSetter("onSpeechStart",  &HostVoiceAgent::onSpeechStartCb));
    b.def("onSpeechEnd",    1, makeSetter("onSpeechEnd",    &HostVoiceAgent::onSpeechEndCb));
    b.def("onTranscript",   1, makeSetter("onTranscript",   &HostVoiceAgent::onTranscriptCb));
    b.def("onResponseText", 1, makeSetter("onResponseText", &HostVoiceAgent::onResponseTextCb));
    b.def("onAudioOutput",  1, makeSetter("onAudioOutput",  &HostVoiceAgent::onAudioOutputCb));
    b.def("onBargeIn",      1, makeSetter("onBargeIn",      &HostVoiceAgent::onBargeInCb));
}

Value ctorBcResnet(Value, std::span<const Value> a) {
    if (a.empty()) return ev::throwTypeError("BcResnet2d: path or options required");
    {
        std::string _err;
        try {
        std::shared_ptr<const BcResnet2d> net;
        if (isStringArg(a, 0)) {
            std::string path = resolvePath(strAt(a, 0));
            if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
            brotensor::Device dev = autoDevice();
            if (a.size() > 1 && ev::isObject(a[1])) {
                std::string err;
                if (!parseDeviceOpt(a[1], dev, err)) return ev::throwTypeError("BcResnet2d: " + err);
            }
            net = std::make_shared<const BcResnet2d>(BcResnet2d::load(path, dev));
        } else if (isObjectArg(a, 0)) {
            ev::Persistent opts(a[0]);
            brotensor::Device dev = autoDevice();
            std::string err;
            if (!parseDeviceOpt(opts.get(), dev, err)) return ev::throwTypeError("BcResnet2d: " + err);
            if (hasProperty(opts.get(), "weights")) {
                std::string path = resolvePath(getPropertyString(opts.get(), "weights"));
                if (PathRefusal r = checkReadAccess({path})) return throwRefusal(r);
                net = std::make_shared<const BcResnet2d>(BcResnet2d::load(path, dev));
            } else {
                BcResnet2dConfig cfg;
                getIntOpt(opts.get(), "nMels", cfg.n_mels);
                getIntOpt(opts.get(), "n_mels", cfg.n_mels);
                net = std::make_shared<const BcResnet2d>(BcResnet2d::make(cfg, dev));
            }
        } else {
            return ev::throwTypeError("BcResnet2d: expected path string or config object");
        }
        auto hostVad = std::make_unique<HostBcResnet2d>();
        hostVad->model = std::move(net);
        return g_bcResnet2dClass.createInstance(std::move(hostVad));
    } catch (const std::exception& e) {
            _err = std::string("BcResnet2d: ") + e.what();
        }
        return ev::throwError(_err);
    }
}

void decorateBcResnet(ObjectBuilder& b) {
    b.accessor("loaded", [](Value self, std::span<const Value>) -> Value {
        auto* w = static_cast<HostBcResnet2d*>(g_bcResnet2dClass.unwrap(self));
        return ev::fromBool(w && w->model != nullptr);
    });
    b.accessor("device", [](Value self, std::span<const Value>) -> Value {
        auto* w = static_cast<HostBcResnet2d*>(g_bcResnet2dClass.unwrap(self));
        return ev::fromUtf8(w && w->model ? deviceName(w->model->device()) : "CPU");
    });
}

}  // namespace

void installVoiceAgent(ObjectBuilder& bro) {
    g_voiceAgentClass.install("VoiceAgent", 1, ctorVoiceAgent, decorateVoiceAgent, /*global=*/true);
    g_bcResnet2dClass.install("BcResnet2d", 1, ctorBcResnet, decorateBcResnet, /*global=*/true);

    // Rooted: bro.set allocates, and a raw Value would be stale after it.
    ObjectBuilder soundml(ev::getProperty(bro.get(), "soundml"));
    if (!ev::isObject(soundml.get())) {
        soundml.obj.set(ev::createObject());
        bro.set("soundml", soundml.get());
    }
    soundml.set("VoiceAgent", g_voiceAgentClass.constructor());
    soundml.set("BcResnet2d", g_bcResnet2dClass.constructor());

    auto createFn = [](Value, std::span<const Value> a) -> Value {
        return createVoiceAgentInstance(a);
    };
    bro.def("createVoiceAgent", 1, createFn);
    soundml.def("createVoiceAgent", 1, createFn);
}

}  // namespace brosoundml::api
