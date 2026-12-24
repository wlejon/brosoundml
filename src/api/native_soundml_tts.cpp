// bro.tts — namespace: the loaders (sync, or async through opts.onReady /
// opts.onError), the English phonemizer, the generic synthesize /
// synthesizeStream / decodeFrom dispatch, and the class handles shared by
// native_soundml_tts_{kokoro,qwen,omnivoice,supertonic}.cpp.
//
// Loading is GPU by default (brotensor's default device: the registered CUDA,
// Metal or Vulkan GPU, else the CPU); opts.device picks explicitly and must be
// a string. OmniVoice refuses the CPU unless it is asked for by name: its LM
// is a full Qwen3-0.6B forward per diffusion step, and a silent CPU fallback
// would turn a ~1 s synthesis into minutes.
#include "soundml_tts_internal.h"
#include "soundml_loader.h"

#include <brosoundml/g2p/lexicon.h>
#include <brosoundml/g2p/pos_tagger.h>
#include <brosoundml/g2p/morphology.h>
#include <brosoundml/g2p/special_cases.h>
#include <brosoundml/g2p/phonemizer.h>
#include <brotensor/json.h>

#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace brosoundml::api {

HostClass g_kokoroClass;
HostClass g_voiceClass;
HostClass g_kokoroSessionClass;
HostClass g_qwenTtsClass;
HostClass g_qwenTtsSessionClass;
HostClass g_omniVoiceClass;
HostClass g_supertonicClass;
HostClass g_supertonicVoiceClass;
HostClass g_speakerEncoderClass;

namespace {

// The loaders share soundml_loader.h's prologue (modelLoaderArgs: path +
// device + whether opts.device was explicit, opts rooted) and runner
// (runModelLoader: sync or onReady/onError).
template <typename W>
Value runLoader(const char* fn, Value opts, const HostClass& cls,
                std::function<std::unique_ptr<W>()> build) {
    return runModelLoader<W>(fn, opts, cls, std::move(build));
}

bool loaderArgs(const char* fn, std::span<const Value> args, std::string& dir, brotensor::Device& dev,
                ev::Persistent& opts, bool* explicitDevice = nullptr) {
    return modelLoaderArgs(fn, args, dir, dev, opts, explicitDevice);
}

Value ttsInit(Value, std::span<const Value>) {
    {
        bool _caught = false;
        std::string _err;
        try {
        brotensor::init();
    } catch (const std::exception& e) {
            _caught = true;
            _err = std::string("bro.tts.init: ") + e.what();
        }
        if (_caught) return ev::throwError(_err);
    }
    return ev::undefined();
}

// bro.tts.loadKokoro(modelDir, opts?) -> KokoroModel | AsyncHandle
Value loadKokoro(Value, std::span<const Value> args) {
    std::string dir;
    brotensor::Device dev = brotensor::Device::CPU;
    ev::Persistent opts;
    if (!loaderArgs("loadKokoro", args, dir, dev, opts)) return ev::undefined();
    return runLoader<HostKokoro>("loadKokoro", opts.get(), g_kokoroClass, [dir, dev] {
        auto w = std::make_unique<HostKokoro>();
        w->device = dev;
        w->model = std::make_shared<brosoundml::Kokoro>();
        {
            brotensor::DeviceScope scope(dev);
            w->model->load(dir, dev);
        }
        logInfo(std::string("[tts] Kokoro loaded on ") + deviceName(dev));
        return w;
    });
}

// bro.tts.loadQwen(modelDir, opts?) -> QwenTtsModel | AsyncHandle
Value loadQwen(Value, std::span<const Value> args) {
    std::string dir;
    brotensor::Device dev = brotensor::Device::CPU;
    ev::Persistent opts;
    if (!loaderArgs("loadQwen", args, dir, dev, opts)) return ev::undefined();
    return runLoader<HostQwenTts>("loadQwen", opts.get(), g_qwenTtsClass, [dir, dev] {
        auto w = std::make_unique<HostQwenTts>();
        w->device = dev;
        w->model = std::make_shared<brosoundml::QwenTts>();
        {
            brotensor::DeviceScope scope(dev);
            w->model->load(dir, dev);
        }
        logInfo(std::string("[tts] Qwen3-TTS loaded on ") + deviceName(dev));
        return w;
    });
}

// bro.tts.loadOmniVoice(modelDir, opts?) -> OmniVoice | AsyncHandle
//   opts.device: GPU by default; the CPU only when named. opts.precision:
//   'bf16' (default on CUDA and Vulkan) | 'fp32' (default elsewhere). opts.decoderOnly:
//   skip the codec encoder + HuBERT (createPrompt / encodeAudio then throw).
Value loadOmniVoice(Value, std::span<const Value> args) {
    std::string dir;
    brotensor::Device dev = brotensor::Device::CPU;
    ev::Persistent opts;
    bool explicitDevice = false;
    if (!loaderArgs("loadOmniVoice", args, dir, dev, opts, &explicitDevice)) return ev::undefined();
    if (dev.type == brotensor::DeviceType::CPU && !explicitDevice)
        return ev::throwError("loadOmniVoice: no GPU backend is available (CUDA/Vulkan/Metal) and OmniVoice's "
                              "language model is not practical on the CPU; pass { device: 'cpu' } "
                              "to run it there anyway");
    // BF16 where the GPU runs it (Vulkan included: its matrix cores stage BF16
    // as FP16, and OmniVoice's LM stays inside that range — the same sentence
    // transcribes identically, at 4x the FP32 speed); FP32 on Metal / the CPU.
    auto precision = dev.type == brotensor::DeviceType::CUDA || dev.type == brotensor::DeviceType::VULKAN
                         ? brosoundml::OmniVoicePrecision::BF16
                         : brosoundml::OmniVoicePrecision::FP32;
    bool decoderOnly = false;
    if (ev::isObject(opts.get())) {
        Value pv = ev::getProperty(opts.get(), "precision");
        if (!ev::isUndefined(pv) && !ev::isNull(pv)) {
            const std::string prec = ev::isString(pv) ? ev::toUtf8(pv) : "";
            if (prec == "bf16") precision = brosoundml::OmniVoicePrecision::BF16;
            else if (prec == "fp32") precision = brosoundml::OmniVoicePrecision::FP32;
            else return ev::throwTypeError("loadOmniVoice: opts.precision must be 'fp32' or 'bf16'");
        }
        decoderOnly = getPropertyBool(opts.get(), "decoderOnly");
    }
    return runLoader<HostOmniVoice>("loadOmniVoice", opts.get(), g_omniVoiceClass, [dir, dev, precision, decoderOnly] {
        auto w = std::make_unique<HostOmniVoice>();
        w->device = dev;
        w->precision = precision;
        w->decoderOnly = decoderOnly;
        w->model = std::make_shared<brosoundml::OmniVoice>();
        {
            brotensor::DeviceScope scope(dev);
            w->model->load(dir, dev, precision, decoderOnly);
        }
        logInfo(std::string("[tts] OmniVoice loaded on ") + deviceName(dev) + " (" +
                (precision == brosoundml::OmniVoicePrecision::BF16 ? "bf16" : "fp32") +
                (decoderOnly ? ", codec decoder only)" : ")"));
        return w;
    });
}

// bro.tts.loadSupertonic(modelDir, opts?) -> SupertonicModel | AsyncHandle
Value loadSupertonic(Value, std::span<const Value> args) {
    std::string dir;
    brotensor::Device dev = brotensor::Device::CPU;
    ev::Persistent opts;
    if (!loaderArgs("loadSupertonic", args, dir, dev, opts)) return ev::undefined();
    return runLoader<HostSupertonic>("loadSupertonic", opts.get(), g_supertonicClass, [dir, dev] {
        auto w = std::make_unique<HostSupertonic>();
        w->device = dev;
        w->model = std::make_shared<brosoundml::Supertonic>();
        {
            brotensor::DeviceScope scope(dev);
            w->model->load(dir, dev);
        }
        logInfo(std::string("[tts] Supertonic loaded on ") + deviceName(dev));
        return w;
    });
}

// bro.tts.loadSpeakerEncoder(dir, opts?) -> SpeakerEncoder | AsyncHandle
//   The encoder places its conv stack on brotensor's default device (the
//   GPU when available); opts.device sets that default first.
Value loadSpeakerEncoder(Value, std::span<const Value> args) {
    std::string dir;
    brotensor::Device dev = brotensor::Device::CPU;
    ev::Persistent opts;
    if (!loaderArgs("loadSpeakerEncoder", args, dir, dev, opts)) return ev::undefined();
    return runLoader<HostSpeakerEncoder>("loadSpeakerEncoder", opts.get(), g_speakerEncoderClass, [dir, dev] {
        auto w = std::make_unique<HostSpeakerEncoder>();
        w->enc = std::make_shared<brosoundml::SpeakerEncoder>();
        {
            brotensor::DeviceScope scope(dev);
            w->enc->load(dir);
        }
        logInfo(std::string("[tts] speaker encoder loaded on ") + deviceName(dev));
        return w;
    });
}

// ── G2P (text -> Kokoro phoneme ids): a lazily built English phonemizer ──────
//
// Assets: the g2p lexicon and POS-tagger weights (brosoundml-data sibling)
// and a Kokoro config.json (for the phoneme vocab). Explicit setAssets()
// paths win; else the sibling layout rooted at setAssetRoot(); else the
// well-known sibling paths relative to the cwd.
struct PhonemizerState {
    std::unordered_map<std::string, int> vocab;
    std::unique_ptr<brosoundml::g2p::Lexicon> lexicon;
    std::unique_ptr<brosoundml::g2p::PosTagger> tagger;
    std::unique_ptr<brosoundml::g2p::Morphology> morphology;
    std::unique_ptr<brosoundml::g2p::SpecialCases> special;
    std::unique_ptr<brosoundml::g2p::PhonemeAdapter> adapter;
    std::unique_ptr<brosoundml::g2p::Phonemizer> phonemizer;
};

std::string g_assetRoot, g_lexiconPath, g_posPath, g_kokoroConfigPath;
std::unique_ptr<PhonemizerState> g_phonemizer;

bool fileExists(const std::string& p) {
    std::error_code ec;
    return std::filesystem::exists(p, ec);
}

std::string brosoundmlRoot() {
    if (!g_assetRoot.empty()) return g_assetRoot;
    for (const char* p : {"../brosoundml", "./brosoundml"})
        if (fileExists(std::string(p) + "/weights/kokoro/config.json")) return p;
    return "../brosoundml";
}

std::unordered_map<std::string, int> loadKokoroVocab(const std::string& configPath) {
    namespace j = brotensor::json;
    std::ifstream f(configPath, std::ios::binary);
    std::ostringstream os;
    os << f.rdbuf();
    const std::string text = os.str();
    if (text.empty()) throw std::runtime_error("config.json empty or unreadable: " + configPath);
    const j::Value root = j::parse(text);
    const j::Value* v = root.find("vocab");
    if (!v || !v->is_object()) throw std::runtime_error("config.json missing 'vocab' object: " + configPath);
    std::unordered_map<std::string, int> vocab;
    for (const auto& m : v->as_object()) vocab.emplace(m.first, static_cast<int>(m.second.as_number()));
    return vocab;
}

std::unique_ptr<PhonemizerState> buildPhonemizer() {
    const std::string repo = brosoundmlRoot();
    const std::string data = repo + "/../brosoundml-data";
    const std::string lexBin = !g_lexiconPath.empty() ? g_lexiconPath : data + "/g2p/lexicon_en_us.bin";
    const std::string posBin = !g_posPath.empty() ? g_posPath : data + "/pos_tagger/model.bin";
    const std::string kokCfg = !g_kokoroConfigPath.empty() ? g_kokoroConfigPath : repo + "/weights/kokoro/config.json";
    const char* hint = " (pass an explicit path via bro.tts.setAssets({...}) or a sibling root via bro.tts.setAssetRoot)";
    if (!fileExists(lexBin)) throw std::runtime_error("missing lexicon: " + lexBin + hint);
    if (!fileExists(posBin)) throw std::runtime_error("missing POS tagger weights: " + posBin + hint);
    if (!fileExists(kokCfg)) throw std::runtime_error("missing Kokoro config.json: " + kokCfg + hint);
    auto st = std::make_unique<PhonemizerState>();
    st->vocab = loadKokoroVocab(kokCfg);
    st->lexicon = std::make_unique<brosoundml::g2p::Lexicon>(brosoundml::g2p::Lexicon::load(lexBin));
    st->tagger = std::make_unique<brosoundml::g2p::PosTagger>(brosoundml::g2p::PosTagger::load(posBin));
    st->morphology = std::make_unique<brosoundml::g2p::Morphology>(*st->lexicon);
    st->special = std::make_unique<brosoundml::g2p::SpecialCases>(*st->lexicon);
    st->adapter = std::make_unique<brosoundml::g2p::PhonemeAdapter>(st->vocab);
    st->phonemizer = std::make_unique<brosoundml::g2p::Phonemizer>(*st->tagger, *st->lexicon, *st->morphology,
                                                                    *st->special, *st->adapter);
    return st;
}

// bro.tts.setAssetRoot(path): the brosoundml repo root; clears explicit paths.
Value setAssetRoot(Value, std::span<const Value> a) {
    if (!isStringArg(a, 0)) return ev::throwTypeError("setAssetRoot(path): path string required");
    const std::string root = resolvePath(strAt(a, 0));
    if (PathRefusal r = checkReadAccess({root})) return throwRefusal(r);
    g_assetRoot = root;
    g_lexiconPath.clear();
    g_posPath.clear();
    g_kokoroConfigPath.clear();
    g_phonemizer.reset();
    return ev::undefined();
}

// bro.tts.setAssets({ root?, lexicon?, posTagger? | pos?, kokoroConfig? })
Value setAssets(Value, std::span<const Value> a) {
    if (!isObjectArg(a, 0)) return ev::throwTypeError("setAssets(opts): options object required");
    ev::Persistent opts(a[0]);
    // Every path is read and asked about before any is kept: a refused one
    // leaves the assets as they were.
    auto read = [&](const char* key) {
        std::string s;
        getStrOpt(opts.get(), key, s);
        return s.empty() ? s : resolvePath(s);
    };
    const std::string root = read("root"), lexicon = read("lexicon"), posTagger = read("posTagger"),
                      pos = read("pos"), kokoroConfig = read("kokoroConfig");
    if (PathRefusal r = checkReadAccess({root, lexicon, posTagger, pos, kokoroConfig})) return throwRefusal(r);
    auto take = [](const std::string& s, std::string& dst) {
        if (!s.empty()) dst = s;
    };
    take(root, g_assetRoot);
    take(lexicon, g_lexiconPath);
    take(posTagger, g_posPath);
    take(pos, g_posPath);
    take(kokoroConfig, g_kokoroConfigPath);
    g_phonemizer.reset();
    return ev::undefined();
}

// The phonemizer built on first use, and what `use` makes of it and the text;
// missing assets are an Error that names them.
template <class Use>
Value withPhonemizer(const char* name, std::span<const Value> a, Use use) {
    if (!isStringArg(a, 0)) return ev::throwTypeError(std::string(name) + "(text): text required");
    std::string err;
    try {
        if (!g_phonemizer) {
            brotensor::init();
            g_phonemizer = buildPhonemizer();
        }
        return use(*g_phonemizer->phonemizer, strAt(a, 0));
    } catch (const std::exception& e) {
        err = std::string(name) + ": " + e.what();
    }
    return ev::throwError(err);
}

// bro.tts.phonemize(text) -> Int32Array of Kokoro ids (English; no language option yet)
Value phonemize(Value, std::span<const Value> a) {
    return withPhonemizer("phonemize", a, [](const auto& p, const std::string& text) { return makeInt32Array(p.phonemize(text)); });
}

// bro.tts.ipa(text) -> string: the same, before it is made into ids
Value ipa(Value, std::span<const Value> a) {
    return withPhonemizer("ipa", a, [](const auto& p, const std::string& text) { return ev::fromUtf8(p.phonemize_to_ipa(text)); });
}

// bro.tts.synthesize(model, ...) -> AsyncHandle, dispatched on the class:
//   Kokoro:     synthesize(kokoro, phonemeIds, voice, opts?)
//   QwenTts / Supertonic / OmniVoice: synthesize(model, text, opts?)
Value ttsSynthesize(Value, std::span<const Value> args) {
    if (args.size() < 1)
        return ev::throwTypeError("synthesize(model, ...): a Kokoro, QwenTts, Supertonic, or OmniVoice model is required");
    ev::Persistent modelRoot(args[0]);
    if (auto* q = unwrapTtsAs<HostQwenTts>(g_qwenTtsClass, modelRoot.get()))
        return qwenTtsSynthesizeAsync(modelRoot.get(), q, args);
    if (auto* s = unwrapTtsAs<HostSupertonic>(g_supertonicClass, modelRoot.get()))
        return supertonicSynthesizeAsync(modelRoot.get(), s, args);
    if (unwrapTtsAs<HostOmniVoice>(g_omniVoiceClass, modelRoot.get())) {
        if (args.size() < 2) return ev::throwTypeError("synthesize(omni, text, opts?): text string required");
        return omniVoiceLaunch(modelRoot.get(), args[1], hasArg(args, 2) ? args[2] : ev::undefined(), false);
    }
    if (auto* k = unwrapTtsAs<HostKokoro>(g_kokoroClass, modelRoot.get()))
        return kokoroSynthesizeAsync(modelRoot.get(), k, args);
    return ev::throwTypeError("synthesize: arg 0 must be a Kokoro, QwenTts, Supertonic, or OmniVoice");
}

// bro.tts.synthesizeStream(model, ...) -> AsyncHandle
//   QwenTts: synthesizeStream(qwen, text, opts?)              (chunks the AR tail)
//   Kokoro:  synthesizeStream(kokoro, phonemeChunks, voice, opts?) (chunks the input)
Value ttsSynthesizeStream(Value, std::span<const Value> args) {
    if (args.size() < 1)
        return ev::throwTypeError("synthesizeStream(model, ...): a Kokoro or QwenTts model is required");
    ev::Persistent modelRoot(args[0]);
    if (auto* q = unwrapTtsAs<HostQwenTts>(g_qwenTtsClass, modelRoot.get()))
        return qwenTtsSynthesizeStream(modelRoot.get(), q, args);
    if (auto* k = unwrapTtsAs<HostKokoro>(g_kokoroClass, modelRoot.get()))
        return kokoroSynthesizeStream(modelRoot.get(), k, args);
    return ev::throwTypeError("synthesizeStream: arg 0 must be a Kokoro or QwenTts");
}

// bro.tts.decodeFrom(kokoro, voice, asr, F0, N, nPhonemes, opts?) -> AsyncHandle
Value ttsDecodeFrom(Value, std::span<const Value> args) {
    ev::Persistent modelRoot(hasArg(args, 0) ? args[0] : ev::undefined());
    auto* k = unwrapTtsAs<HostKokoro>(g_kokoroClass, modelRoot.get());
    if (!k)
        return ev::throwTypeError("decodeFrom(kokoro, voice, asr, F0, N, nPhonemes, opts?): a Kokoro model is required");
    return kokoroDecodeFromAsync(modelRoot.get(), k, args);
}

}  // namespace

// The root bro.tts.setAssetRoot() set ("" when unset); bro.ear's CLAP loader
// looks for weights/clap under it first.
std::string ttsAssetRootOverride() { return g_assetRoot; }

void installTts(ObjectBuilder& bro) {
    installTtsKokoroClasses();
    installTtsQwenClasses();
    installTtsOmniVoiceClasses();
    installTtsSupertonicClasses();
    installTtsHiggsClasses();

    ObjectBuilder tts;
    tts.def("init", 0, ttsInit);
    tts.def("loadKokoro", 2, loadKokoro);
    tts.def("loadQwen", 2, loadQwen);
    tts.def("loadOmniVoice", 2, loadOmniVoice);
    tts.def("loadSupertonic", 2, loadSupertonic);
    tts.def("loadSpeakerEncoder", 2, loadSpeakerEncoder);
    tts.def("loadHiggsCodec", 2, loadHiggsCodec);
    tts.def("phonemize", 2, phonemize);
    tts.def("ipa", 1, ipa);
    tts.def("setAssetRoot", 1, setAssetRoot);
    tts.def("setAssets", 1, setAssets);
    tts.def("synthesize", 4, ttsSynthesize);
    tts.def("synthesizeStream", 4, ttsSynthesizeStream);
    tts.def("decodeFrom", 7, ttsDecodeFrom);

    // The class objects (not constructible from JS), for instanceof checks
    // and weights-free introspection of their prototypes.
    tts.set("KokoroModel", g_kokoroClass.constructor());
    tts.set("Voice", g_voiceClass.constructor());
    tts.set("KokoroSession", g_kokoroSessionClass.constructor());
    tts.set("QwenTtsModel", g_qwenTtsClass.constructor());
    tts.set("QwenTtsSession", g_qwenTtsSessionClass.constructor());
    tts.set("OmniVoice", g_omniVoiceClass.constructor());
    tts.set("SupertonicModel", g_supertonicClass.constructor());
    tts.set("SupertonicVoice", g_supertonicVoiceClass.constructor());
    tts.set("SpeakerEncoder", g_speakerEncoderClass.constructor());
    tts.set("HiggsCodec", g_higgsCodecClass.constructor());

    bro.set("tts", tts.get());
}

} // namespace brosoundml::api
