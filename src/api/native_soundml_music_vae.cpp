// bro.music YuE2 VAE bindings: vae.decode(latents, opts?) and
// vae.encode(audio, opts?), plus decorateYue2Vae.

#include "soundml_music_internal.h"
#include "soundml_async.h"

#include <brosoundml/yue2_stream.h>
#include <brosoundml/yue2_vae.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace brosoundml::api::music {

namespace {

// vae.decode(latents, opts?) -> { samples, channels, frames, sampleRate } (sync)
//                              | AsyncHandle (opts.onDone; opts.onChunk streams)
//   latents: frame-major Float32Array (frames * 64). opts.coreFrames /
//   haloFrames tile the decode (exact); opts.onChunk(chunk) receives audio in
//   order (chunk.sample0) as tiles finish, tiles growing from opts.firstFrames
//   (default 8) to coreFrames.
Value vaeDecode(Value self, std::span<const Value> a) {
    ev::Persistent selfRoot(self);
    auto* w = vaeOf(selfRoot.get());
    if (!w || !w->vae || !w->vae->loaded()) return ev::throwError("decode: VAE is not loaded");
    if (!hasArg(a, 0)) return ev::throwTypeError("decode(latents, opts?): latents Float32Array required");
    std::vector<float> lat = readFloat32Array(a[0]);
    const int D = w->vae->config().latent_dim;
    if (lat.empty() || lat.size() % static_cast<size_t>(D) != 0)
        return ev::throwTypeError("decode: latents.length must be a positive multiple of " + std::to_string(D));
    const int frames = static_cast<int>(lat.size() / static_cast<size_t>(D));
    ev::Persistent opts(isObjectArg(a, 1) ? a[1] : ev::undefined());
    int core = 0, halo = 0, first = 0;
    if (ev::isObject(opts.get())) {
        getIntOpt(opts.get(), "coreFrames", core);
        getIntOpt(opts.get(), "haloFrames", halo);
        getIntOpt(opts.get(), "firstFrames", first);
    }
    if (halo > 0 && halo < w->vae->required_halo(core))
        return ev::throwTypeError("decode: haloFrames is below the required halo (" +
                                  std::to_string(w->vae->required_halo(core)) + ")");
    ev::Persistent onDone = getFunctionOpt(opts.get(), "onDone");
    ev::Persistent onChunk = getFunctionOpt(opts.get(), "onChunk");
    ev::Persistent onProgress = getFunctionOpt(opts.get(), "onProgress");
    if (w->busy.isBusy()) return ev::throwError("decode: an operation is already in flight on this VAE");

    if (!ev::isFunction(onDone.get()) && !ev::isFunction(onChunk.get())) {
        return callSoundmlOp("decode: ", [&]() -> Value {
            brotensor::DeviceScope scope(w->device);
            return makeStereo(core > 0 ? w->vae->decode_tiled(lat.data(), frames, core, halo)
                                       : w->vae->decode(lat.data(), frames));
        });
    }

    struct Job {
        std::shared_ptr<brosoundml::Yue2Vae> vae;
        brotensor::Device device;
        ModelGate gate;
        std::vector<float> lat;
        int frames = 0, core = 0, halo = 0, first = 0;
        brosoundml::StereoAudio out;
        SpscSlots<AudioChunk> chunks;
        std::atomic<int> tilesDone{0}, tilesTotal{0};
        int tilesSeen = 0;
        bool streaming = false;
        ev::Persistent self, onDone, onChunk, onProgress;
    };
    auto job = std::make_shared<Job>();
    job->vae = w->vae;
    job->device = w->device;
    job->gate = w->busy;
    job->lat = std::move(lat);
    job->frames = frames;
    job->core = core;
    job->halo = halo;
    job->first = first;
    job->streaming = ev::isFunction(onChunk.get());
    job->self = ev::Persistent(selfRoot.get());
    job->onDone = onDone;
    job->onChunk = onChunk;
    job->onProgress = onProgress;
    if (job->streaming) job->chunks.reserve(static_cast<size_t>(frames) + 2);
    if (!w->busy.tryClaim()) return ev::throwError("decode: an operation is already in flight on this VAE");

    auto work = [job](const std::atomic<bool>& cancel) {
        brotensor::DeviceScope scope(job->device);
        if (job->streaming) {
            brosoundml::Yue2VaeStream stream(*job->vae, [&](const brosoundml::StereoAudio& c, std::int64_t s0) {
                job->chunks.emplace([&](AudioChunk& slot) { slot.sample0 = s0; slot.audio = c; });
            }, job->core, job->halo, job->first);
            // Push a first tile's worth at a time: tiles grow as they would
            // under live latents, and cancel is checked between them.
            const int step = job->first > 0 ? job->first : 8;
            for (int f = 0; f < job->frames && !cancel.load(); f += step) {
                const int n = std::min(step, job->frames - f);
                stream.push(f, n, job->lat.data() + static_cast<size_t>(f) * brosoundml::Yue2::kLatentDim);
            }
            if (!cancel.load()) stream.finish();
        } else {
            job->out = job->vae->decode_tiled(job->lat.data(), job->frames, job->core, job->halo,
                                              [&](int d, int t) {
                                                  job->tilesTotal.store(t);
                                                  job->tilesDone.store(d);
                                              },
                                              cancelCheckOf(cancel));
        }
    };
    auto poll = [job] {
        if (job->streaming) {
            job->chunks.drain([&](AudioChunk& c) {
                ev::Persistent ch(makeStereo(c.audio));
                ev::setProperty(ch.get(), "sample0", ev::fromDouble(static_cast<double>(c.sample0)));
                callCallback1(job->onChunk.get(), ch.get());
                std::vector<float>().swap(c.audio.samples);
            });
        } else if (ev::isFunction(job->onProgress.get())) {
            const int d = job->tilesDone.load();
            if (d != job->tilesSeen) {
                job->tilesSeen = d;
                ObjectBuilder o;
                o.set("done", ev::fromDouble(d));
                o.set("total", ev::fromDouble(job->tilesTotal.load()));
                ev::Persistent ob(o.get());
                callCallback1(job->onProgress.get(), ob.get());
            }
        }
    };
    auto done = [job](bool cancelled, const std::string& error) {
        job->gate.release();
        if (!ev::isFunction(job->onDone.get())) return;
        ev::Persistent result(job->streaming ? ev::undefined() : makeStereo(job->out));
        ev::Persistent info(makeDoneInfo(cancelled, error));
        callCallback2(job->onDone.get(), result.get(), info.get());
    };
    return launchAsyncJob(std::move(work), std::move(poll), std::move(done));
}

// vae.encode(audio, opts?) -> { latents, frames } (sync) | AsyncHandle (opts.onDone)
Value vaeEncode(Value self, std::span<const Value> a) {
    ev::Persistent selfRoot(self);
    auto* w = vaeOf(selfRoot.get());
    if (!w || !w->vae || !w->vae->loaded()) return ev::throwError("encode: VAE is not loaded");
    if (!w->vae->has_encoder()) return ev::throwError("encode: the VAE was loaded decoderOnly");
    if (!hasArg(a, 0)) return ev::throwTypeError("encode(audio, opts?): audio required");
    brosoundml::StereoAudio in;
    std::string err;
    if (!readStereo(a[0], in, err)) return ev::throwTypeError("encode: " + err);
    ev::Persistent opts(isObjectArg(a, 1) ? a[1] : ev::undefined());
    ev::Persistent onDone = getFunctionOpt(opts.get(), "onDone");
    if (w->busy.isBusy()) return ev::throwError("encode: an operation is already in flight on this VAE");

    auto makeResult = [](const std::vector<float>& lat, int frames) -> Value {
        ObjectBuilder o;
        {
            ev::Persistent l(makeFloat32Array(lat));
            o.set("latents", l.get());
        }
        o.set("frames", ev::fromDouble(frames));
        return o.get();
    };
    if (!ev::isFunction(onDone.get())) {
        {
            std::string _err;
            try {
                brotensor::DeviceScope scope(w->device);
                int frames = 0;
                std::vector<float> lat = w->vae->encode(in, &frames);
                return makeResult(lat, frames);
            } catch (const std::exception& e) {
                _err = std::string("encode: ") + e.what();
            }
            return ev::throwError(_err);
        }
    }
    struct Job {
        std::shared_ptr<brosoundml::Yue2Vae> vae;
        brotensor::Device device;
        ModelGate gate;
        brosoundml::StereoAudio in;
        std::vector<float> lat;
        int frames = 0;
        ev::Persistent self, onDone;
    };
    auto job = std::make_shared<Job>();
    job->vae = w->vae;
    job->device = w->device;
    job->gate = w->busy;
    job->in = std::move(in);
    job->self = ev::Persistent(selfRoot.get());
    job->onDone = onDone;
    if (!w->busy.tryClaim()) return ev::throwError("encode: an operation is already in flight on this VAE");
    auto work = [job](const std::atomic<bool>&) {
        brotensor::DeviceScope scope(job->device);
        job->lat = job->vae->encode(job->in, &job->frames);
    };
    auto done = [job, makeResult](bool cancelled, const std::string& error) {
        job->gate.release();
        ev::Persistent result(error.empty() && !cancelled ? makeResult(job->lat, job->frames) : ev::undefined());
        ev::Persistent info(makeDoneInfo(cancelled, error));
        callCallback2(job->onDone.get(), result.get(), info.get());
    };
    return launchAsyncJob(std::move(work), nullptr, std::move(done));
}

}  // namespace

void decorateYue2Vae(ObjectBuilder& b) {
    b.accessor("loaded", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromBool(w && w->vae && w->vae->loaded());
    });
    b.accessor("device", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromUtf8(w ? deviceName(w->device) : "CPU");
    });
    b.accessor("busy", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromBool(w && w->busy.isBusy());
    });
    b.accessor("hasEncoder", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromBool(w && w->vae && w->vae->has_encoder());
    });
    b.accessor("sampleRate", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromDouble(w && w->vae ? w->vae->config().sample_rate : 0);
    });
    b.accessor("channels", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromDouble(w && w->vae ? w->vae->config().channels : 0);
    });
    b.accessor("latentDim", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromDouble(w && w->vae ? w->vae->config().latent_dim : 0);
    });
    b.accessor("downsamplingRatio", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        return ev::fromDouble(w && w->vae ? w->vae->config().downsampling_ratio : 0);
    });
    b.accessor("frameRate", [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        if (!w || !w->vae || w->vae->config().downsampling_ratio <= 0) return ev::fromDouble(0);
        return ev::fromDouble(double(w->vae->config().sample_rate) / w->vae->config().downsampling_ratio);
    });
    b.def("requiredHalo", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = vaeOf(self);
        if (!w || !w->vae || !w->vae->loaded()) return ev::throwError("requiredHalo: VAE is not loaded");
        return ev::fromDouble(w->vae->required_halo(i32At(a, 0, 0)));
    });
    b.def("outputLength", 1, [](Value self, std::span<const Value> a) -> Value {
        auto* w = vaeOf(self);
        if (!w || !w->vae || !w->vae->loaded()) return ev::throwError("outputLength: VAE is not loaded");
        const int f = i32At(a, 0, 0);
        if (f <= 0) return ev::throwTypeError("outputLength(frames): frames must be positive");
        return ev::fromDouble(w->vae->output_length(f));
    });
    b.def("dispose", 0, [](Value self, std::span<const Value>) -> Value {
        auto* w = vaeOf(self);
        if (!w) return ev::throwTypeError("dispose: not a YuE2Vae");
        if (w->busy.isBusy()) return ev::throwError("dispose: the VAE is busy (a job or stream holds it)");
        w->vae.reset();
        return ev::undefined();
    });
    b.def("decode", 2, vaeDecode);
    b.def("encode", 2, vaeEncode);
}

}  // namespace brosoundml::api::music
