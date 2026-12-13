// bro.stt — Parakeet-TDT: the SentencePiece tokenizer (a HF tokenizer.json
// unigram, parsed by brolm::t5::Tokenizer), the model, and its decode
// sessions. Loaders live in native_soundml_stt.cpp.
#include "soundml_stt_internal.h"

namespace brosoundml::api {

namespace {

HostParakeetTokenizer* tokSelf(Value self) {
    return static_cast<HostParakeetTokenizer*>(g_parakeetTokenizerClass.unwrap(self));
}
HostParakeetModel* modelSelf(Value self) {
    return static_cast<HostParakeetModel*>(g_parakeetModelClass.unwrap(self));
}
HostParakeetSession* sessionSelf(Value self) {
    return static_cast<HostParakeetSession*>(g_parakeetSessionClass.unwrap(self));
}

// { tokenIds, tokenFrames, frameOffsets } — tokenFrames[i] is the encoder
// frame token i was emitted at (× frameSeconds for a start time). The doc
// spells the same array frameOffsets; both names answer.
Value makeParakeetResult(const std::vector<int32_t>& ids, const std::vector<int32_t>& frames) {
    ObjectBuilder res;
    {
        ev::Persistent v(makeInt32Array(ids));
        res.set("tokenIds", v.get());
    }
    {
        ev::Persistent v(makeInt32Array(frames));
        res.set("tokenFrames", v.get());
        res.set("frameOffsets", v.get());
    }
    return res.get();
}

void decorateParakeetTokenizer(ObjectBuilder& b) {
    b.accessor("loaded", [](Value self, std::span<const Value>) -> Value {
        auto* w = tokSelf(self);
        return ev::fromBool(w && w->tok != nullptr);
    });
    b.accessor("vocabCount", [](Value self, std::span<const Value>) -> Value {
        auto* w = tokSelf(self);
        return ev::fromDouble(w && w->tok ? static_cast<double>(w->tok->vocab_count()) : 0);
    });
    b.accessor("padId", [](Value self, std::span<const Value>) -> Value {
        auto* w = tokSelf(self);
        return ev::fromDouble(w && w->tok ? w->tok->pad_id() : -1);
    });
    b.accessor("eosId", [](Value self, std::span<const Value>) -> Value {
        auto* w = tokSelf(self);
        return ev::fromDouble(w && w->tok ? w->tok->eos_id() : -1);
    });
    b.accessor("unkId", [](Value self, std::span<const Value>) -> Value {
        auto* w = tokSelf(self);
        return ev::fromDouble(w && w->tok ? w->tok->unk_id() : -1);
    });
    // tokenize(text) / encode(text) -> Int32Array: unigram pieces, no eos/pad.
    auto tokenize = [](Value self, std::span<const Value> a) -> Value {
        auto* w = tokSelf(self);
        if (!w || !w->tok) return ev::throwTypeError("encode: not a ParakeetTokenizer");
        if (!isStringArg(a, 0)) return ev::throwTypeError("encode(text): text required");
        {
            std::string _err;
            try {
            return makeInt32Array(w->tok->tokenize(strAt(a, 0)));
        } catch (const std::exception& e) {
                _err = std::string("encode: ") + e.what();
            }
            return ev::throwError(_err);
        }
    };
    b.def("tokenize", 1, tokenize);
    b.def("encode", 1, tokenize);
    // decode(ids) -> string: ids outside the vocab (blank / pad) are skipped,
    // so the raw Parakeet id stream decodes directly.
    b.def("decode", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = tokSelf(self);
        if (!w || !w->tok) return ev::throwTypeError("decode: not a ParakeetTokenizer");
        bool ok = false;
        auto ids = readInt32Array(argAt(a, 0), &ok);
        if (!ok) return ev::throwTypeError("decode(ids): ids must be an Int32Array or number[]");
        {
            std::string _err;
            try {
            return ev::fromUtf8(w->tok->decode(ids));
        } catch (const std::exception& e) {
                _err = std::string("decode: ") + e.what();
            }
            return ev::throwError(_err);
        }
    });
}

struct ParakeetJob : SttJobBase {
    std::shared_ptr<brosoundml::Parakeet> model;
    brosoundml::ParakeetSession* session = nullptr;
    brotensor::Device device = brotensor::Device::CPU;
    ModelGate gate;
    std::vector<int32_t> tokenFrames;
};

brosoundml::Parakeet::Transcription runParakeet(ParakeetJob& job,
                                                const brosoundml::Parakeet::TranscribeOptions& o) {
    brotensor::DeviceScope scope(job.device);
    if (job.session) return job.model->transcribe(*job.session, job.audio, o);
    return job.model->transcribe(job.audio, o);
}

}  // namespace

bool readSpeechAligner(Value v, SpeechAligner& out, std::string& err) {
    out = SpeechAligner{};
    if (ev::isUndefined(v) || ev::isNull(v)) return true;
    ev::Persistent root(v);
    ev::Persistent modelVal(root.get());
    HostParakeetTokenizer* tok = nullptr;
    if (!g_parakeetModelClass.isInstance(modelVal.get())) {
        if (!ev::isObject(modelVal.get()) || ev::isFunction(modelVal.get())) {
            err = "align must be a ParakeetModel or { model, tokenizer? }";
            return false;
        }
        modelVal.set(ev::getProperty(root.get(), "model"));
        Value tv = ev::getProperty(root.get(), "tokenizer");
        if (g_parakeetTokenizerClass.isInstance(tv)) tok = tokSelf(tv);
        else if (!ev::isUndefined(tv) && !ev::isNull(tv)) {
            err = "align.tokenizer must be a ParakeetTokenizer";
            return false;
        }
    }
    if (!g_parakeetModelClass.isInstance(modelVal.get())) {
        err = "align.model must be a ParakeetModel";
        return false;
    }
    auto* m = modelSelf(modelVal.get());
    if (!m || !m->model || !m->model->loaded()) {
        err = "the align model is not loaded";
        return false;
    }
    out.model = m->model;
    out.tokenizer = tok && tok->tok ? tok->tok : m->tokenizer;
    out.device = m->device;
    out.gate = m->busy;
    if (!out.tokenizer) {
        err = "the align model has no tokenizer.json beside it; pass { model, tokenizer }";
        out = SpeechAligner{};
        return false;
    }
    return true;
}

brosoundml::WordAlignment runSpeechAligner(const SpeechAligner& a, const brosoundml::AudioBuffer& audio,
                                           const std::string& text) {
    brotensor::DeviceScope scope(a.device);
    return brosoundml::align_words(*a.model, *a.tokenizer, audio, text);
}

Value makeWordsArray(const std::vector<brosoundml::WordTiming>& words) {
    return hostArrayOf(words.size(), [&](size_t i) -> Value {
        ObjectBuilder w;
        w.set("text", words[i].text);
        w.set("start", ev::fromDouble(words[i].start));
        w.set("end", ev::fromDouble(words[i].end));
        return w.get();
    });
}

namespace {

Value makeAlignResult(const brosoundml::WordAlignment& al) {
    ObjectBuilder res;
    {
        ev::Persistent words(makeWordsArray(al.words));
        res.set("words", words.get());
    }
    res.set("logProb", ev::fromDouble(al.log_prob));
    return res.get();
}

// model.align(audio, text, opts?) -> { words, logProb } | AsyncHandle (opts.onDone)
Value parakeetAlign(Value self, std::span<const Value> a) {
    ev::Persistent selfRoot(self);
    auto* w = modelSelf(self);
    if (!w) return ev::throwTypeError("align: not a ParakeetModel");
    if (!w->model || !w->model->loaded()) return ev::throwError("align: model is not loaded");
    if (!hasArg(a, 0)) return ev::throwTypeError("align(audio, text, opts?): audio required");
    if (!isStringArg(a, 1)) return ev::throwTypeError("align(audio, text, opts?): text string required");
    struct Job {
        SpeechAligner aligner;
        brosoundml::AudioBuffer audio;
        std::string text;
        brosoundml::WordAlignment out;
        ev::Persistent onDone, self;
    };
    auto job = std::make_shared<Job>();
    std::string err;
    if (!readAudioBuffer(a[0], job->audio, err, w->model->config().sample_rate))
        return ev::throwTypeError("align: " + err);
    job->text = strAt(a, 1);
    ev::Persistent optsRoot(isObjectArg(a, 2) ? a[2] : ev::undefined());
    Value tv = ev::isObject(optsRoot.get()) ? ev::getProperty(optsRoot.get(), "tokenizer") : ev::undefined();
    ObjectBuilder spec;
    spec.set("model", selfRoot.get());
    if (!ev::isUndefined(tv)) spec.set("tokenizer", tv);
    ev::Persistent specRoot(spec.get());
    if (!readSpeechAligner(specRoot.get(), job->aligner, err)) return ev::throwTypeError("align: " + err);
    job->onDone = getFunctionOpt(optsRoot.get(), "onDone");
    if (!ev::isFunction(job->onDone.get())) {
        if (w->busy.isBusy()) return ev::throwError("align: an operation is already in flight on this model");
        {
            std::string _err;
            try {
            return makeAlignResult(runSpeechAligner(job->aligner, job->audio, job->text));
        } catch (const std::exception& e) {
                _err = std::string("align: ") + e.what();
            }
            return ev::throwError(_err);
        }
    }
    if (!w->busy.tryClaim()) return ev::throwError("align: an operation is already in flight on this model");
    job->self = ev::Persistent(selfRoot.get());
    auto work = [job](const std::atomic<bool>&) {
        job->out = runSpeechAligner(job->aligner, job->audio, job->text);
    };
    auto done = [job](bool cancelled, const std::string& error) {
        job->aligner.gate.release();
        ev::Persistent res(makeAlignResult(job->out));
        ev::Persistent info(makeDoneInfo(cancelled, error));
        callCallback2(job->onDone.get(), res.get(), info.get());
    };
    return launchAsyncJob(std::move(work), nullptr, std::move(done));
}

}  // namespace

Value parakeetTranscribe(Value modelVal, HostParakeetModel* model, HostParakeetSession* session,
                         std::span<const Value> args, const char* fn) {
    ev::Persistent modelRoot(modelVal);  // the reads below allocate
    const std::string pre = std::string(fn) + ": ";
    auto job = std::make_shared<ParakeetJob>();
    if (session) {
        job->model = session->model;
        job->session = &session->session;
        job->device = session->device;
        job->gate = session->busy;
    } else {
        job->model = model->model;
        job->device = model->device;
        job->gate = model->busy;
    }
    if (!job->model || !job->model->loaded()) return ev::throwError(pre + "model is not loaded");
    if (!hasArg(args, 0))
        return ev::throwTypeError(std::string(fn) + "(audio, opts?): audio required");
    std::string err;
    if (!readAudioBuffer(argAt(args, 0), job->audio, err, job->model->config().sample_rate))
        return ev::throwTypeError(pre + err);

    ev::Persistent optsRoot(isObjectArg(args, 1) ? args[1] : ev::undefined());
    getIntOpt(optsRoot.get(), "maxNewTokens", job->maxNew);
    job->onDone = getFunctionOpt(optsRoot.get(), "onDone");
    job->onToken = getFunctionOpt(optsRoot.get(), "onToken");
    job->hasOnToken = ev::isFunction(job->onToken.get());
    const bool async = ev::isFunction(job->onDone.get());

    if (job->gate.isBusy())
        return ev::throwError(pre + "an operation is already in flight on this model");

    if (!async) {
        brosoundml::Parakeet::TranscribeOptions o;
        o.max_new_tokens = job->maxNew;
        if (job->hasOnToken)
            o.on_token = [job](int32_t id) { callCallback1(job->onToken.get(), ev::fromDouble(id)); };
        {
            std::string _err;
            try {
            auto out = runParakeet(*job, o);
            return makeParakeetResult(out.token_ids, out.token_frames);
        } catch (const std::exception& e) {
                _err = pre + e.what();
            }
            return ev::throwError(_err);
        }
    }

    if (!job->gate.tryClaim())
        return ev::throwError(pre + "an operation is already in flight on this model");
    job->modelRef = ev::Persistent(modelRoot.get());
    if (job->hasOnToken) job->tokens.reserve(kSttTokenSlots);

    auto work = [job](const std::atomic<bool>& cancel) {
        brosoundml::Parakeet::TranscribeOptions o;
        o.max_new_tokens = job->maxNew;
        o.cancel = cancelCheckOf(cancel);
        if (job->hasOnToken) o.on_token = [job](int32_t id) { job->publishToken(id); };
        auto out = runParakeet(*job, o);
        job->tokenIds = std::move(out.token_ids);
        job->tokenFrames = std::move(out.token_frames);
    };
    auto poll = [job] { job->drainTokens(); };
    auto done = [job](bool cancelled, const std::string& error) {
        job->gate.release();
        ev::Persistent res(makeParakeetResult(job->tokenIds, job->tokenFrames));
        ev::Persistent info(makeDoneInfo(cancelled, error));
        callCallback2(job->onDone.get(), res.get(), info.get());
    };
    return launchAsyncJob(std::move(work), std::move(poll), std::move(done));
}

namespace {

void decorateParakeetModel(ObjectBuilder& b) {
    b.accessor("loaded", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromBool(w && w->model && w->model->loaded());
    });
    b.accessor("device", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromUtf8(w ? deviceName(w->device) : "CPU");
    });
    b.accessor("sampleRate", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromDouble(w && w->model ? w->model->config().sample_rate : 0);
    });
    b.accessor("vocabSize", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromDouble(w && w->model ? w->model->config().vocab_size : 0);
    });
    b.accessor("blankTokenId", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromDouble(w && w->model ? w->model->config().blank_token_id : -1);
    });
    b.accessor("frameSeconds", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        return ev::fromDouble(w && w->model ? w->model->config().frame_seconds() : 0.0);
    });
    b.def("transcribe", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* w = modelSelf(self);
        if (!w) return ev::throwTypeError("transcribe: not a ParakeetModel");
        return parakeetTranscribe(self, w, nullptr, a, "transcribe");
    });
    b.def("align", 3, parakeetAlign);
    b.accessor("tokenizer", [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        if (!w || !w->tokenizer) return ev::null();
        auto t = std::make_unique<HostParakeetTokenizer>();
        t->tok = w->tokenizer;
        return g_parakeetTokenizerClass.createInstance(std::move(t));
    });
    b.def("createSession", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = modelSelf(self);
        if (!w) return ev::throwTypeError("createSession: not a ParakeetModel");
        if (!w->model || !w->model->loaded()) return ev::throwError("createSession: model is not loaded");
        {
            std::string _err;
            try {
            brotensor::DeviceScope scope(w->device);
            auto sw = std::make_unique<HostParakeetSession>();
            sw->model = w->model;
            sw->busy = w->busy;
            sw->device = w->device;
            sw->session = w->model->make_session();
            return g_parakeetSessionClass.createInstance(std::move(sw));
        } catch (const std::exception& e) {
                _err = std::string("createSession: ") + e.what();
            }
            return ev::throwError(_err);
        }
    });
}

void decorateParakeetSession(ObjectBuilder& b) {
    b.accessor("loaded", [](Value self, std::span<const Value>) -> Value {
        auto* s = sessionSelf(self);
        return ev::fromBool(s && s->model && s->model->loaded());
    });
    b.def("transcribe", 2, [](Value self, std::span<const Value> a) -> Value {
        auto* s = sessionSelf(self);
        if (!s) return ev::throwTypeError("transcribe: not a ParakeetSession");
        return parakeetTranscribe(self, nullptr, s, a, "transcribe");
    });
    b.def("reset", 0, [](Value self, std::span<const Value>) -> Value {
        auto* s = sessionSelf(self);
        if (!s) return ev::throwTypeError("reset: not a ParakeetSession");
        if (s->busy.isBusy()) return ev::throwError("reset: a transcribe is in flight on this model");
        {
            bool _caught = false;
            std::string _err;
            try {
            brotensor::DeviceScope scope(s->device);
            s->model->reset(s->session);
        } catch (const std::exception& e) {
                _caught = true;
                _err = std::string("reset: ") + e.what();
            }
            if (_caught) return ev::throwError(_err);
        }
        return ev::undefined();
    });
}

}  // namespace

void installSttParakeetClasses() {
    g_parakeetTokenizerClass.install("ParakeetTokenizer", 0, nullptr, decorateParakeetTokenizer);
    g_parakeetSessionClass.install("ParakeetSession", 0, nullptr, decorateParakeetSession);
    g_parakeetModelClass.install("ParakeetModel", 0, nullptr, decorateParakeetModel);
}

} // namespace brosoundml::api
