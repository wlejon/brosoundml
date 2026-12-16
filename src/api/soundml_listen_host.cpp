// The shared listening front-ends — see soundml_listen_host.h for the design.

#include "soundml_listen_host.h"

#include "api.h"
#include "host_soundml_internal.h"

#include <broaudio/capture_gate.h>
#include <broaudio/engine.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#endif

namespace brosoundml::api {

namespace {

// ── PCM ring ──────────────────────────────────────────────────────────────────
// Lock-free single-producer / single-consumer ring of audio samples.
// PRODUCER (real-time audio thread): the mic-tap or loopback callback copies
// samples in; it never touches the model, the GPU, or the heap. CONSUMER (the
// inference pump, or — headless — nothing: inline feeds bypass it): drains
// whatever has accumulated. Monotonic 64-bit positions; overflow (consumer
// stalled beyond the ring span) drops the newest samples. One ring per stream
// generation, held by shared_ptr and captured by the source callback, so a
// late callback after a rebuild writes into its own (now unread) ring rather
// than racing a freshly installed one.
struct PcmRing {
    explicit PcmRing(std::size_t cap) : buf(cap, 0.0f) {}

    std::vector<float>         buf;
    std::atomic<std::uint64_t> writePos{0};
    std::atomic<std::uint64_t> readPos{0};
    // Guards against concurrent JS + RT audio producer writes without locking
    // on RT audio threads (tryWrite drops if contended; JS write yields briefly).
    std::atomic<bool>          writerActive{false};

    void writeLocked(const float* s, int n) {
        const std::size_t cap = buf.size();
        if (cap == 0) return;
        const std::uint64_t w = writePos.load(std::memory_order_relaxed);
        const std::uint64_t r = readPos.load(std::memory_order_acquire);
        const std::uint64_t used = w - r;
        const std::size_t freeSpace = used >= cap ? 0 : (cap - static_cast<std::size_t>(used));
        const int toWrite = static_cast<int>(
            std::min(static_cast<std::size_t>(n), freeSpace));
        for (int i = 0; i < toWrite; ++i) {
            buf[(w + static_cast<std::uint64_t>(i)) % cap] = s[i];
        }
        writePos.store(w + static_cast<std::uint64_t>(toWrite), std::memory_order_release);
    }

    // Non-blocking producer write for real-time audio callbacks.
    void tryWrite(const float* s, int n) {
        if (!s || n <= 0) return;
        if (writerActive.exchange(true, std::memory_order_acquire)) return;
        writeLocked(s, n);
        writerActive.store(false, std::memory_order_release);
    }

    // Producer write for non-RT (JS / inline) callers.
    void write(const float* s, int n) {
        if (!s || n <= 0) return;
        while (writerActive.exchange(true, std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        writeLocked(s, n);
        writerActive.store(false, std::memory_order_release);
    }

    int read(std::vector<float>& out) {
        const std::size_t cap = buf.size();
        if (cap == 0) { out.clear(); return 0; }
        const std::uint64_t w = writePos.load(std::memory_order_acquire);
        const std::uint64_t r = readPos.load(std::memory_order_relaxed);
        std::size_t avail = static_cast<std::size_t>(w - r);
        if (avail > cap) avail = cap;
        out.resize(avail);
        for (std::size_t i = 0; i < avail; ++i) out[i] = buf[(r + i) % cap];
        readPos.store(r + static_cast<std::uint64_t>(avail), std::memory_order_release);
        return static_cast<int>(avail);
    }
};

// ── Stream retention ring ─────────────────────────────────────────────────────
// Captures the raw samples driving a stream (source-agnostic). Protected by
// `mu` because the inference worker thread writes via `write()` while the main
// thread may reconfigure/disable/read via `applyRetention()` / `readAudio()`.
// Never touched on real-time audio threads.
struct Retention {
    mutable std::mutex        mu;
    std::vector<float>        buf;            // ring; size == cap
    std::size_t               cap = 0;        // 0 = disabled
    int                       seconds = 0;
    int                       rate = 16000;
    int                       hop = 160;
    std::int64_t              written = 0;    // total samples ever written

    void configure(int secs, int rate_, int hop_) {
        std::lock_guard<std::mutex> lk(mu);
        rate = rate_ > 0 ? rate_ : 16000;
        hop  = hop_  > 0 ? hop_  : 160;
        constexpr int kMaxRetentionSeconds = 3600;
        seconds = secs > 0 ? std::min(secs, kMaxRetentionSeconds) : 0;
        cap = static_cast<std::size_t>(seconds) * static_cast<std::size_t>(rate);
        buf.assign(cap, 0.0f);
        written = 0;
    }
    void disable() {
        std::lock_guard<std::mutex> lk(mu);
        cap = 0; seconds = 0;
        buf.clear(); buf.shrink_to_fit();
        written = 0;
    }
    void restart() {                          // fresh stream: keep config, rewind
        std::lock_guard<std::mutex> lk(mu);
        if (cap) std::fill(buf.begin(), buf.end(), 0.0f);
        written = 0;
    }

    // Producer thread (inference pump or inline main thread). Append n samples.
    void write(const float* s, int n) {
        if (!s || n <= 0) return;
        std::lock_guard<std::mutex> lk(mu);
        if (cap == 0) return;
        std::size_t pos = static_cast<std::size_t>(written % static_cast<std::int64_t>(cap));
        std::size_t rem = static_cast<std::size_t>(n);
        const float* src = s;
        while (rem > 0) {
            const std::size_t chunk = std::min(rem, cap - pos);
            std::memcpy(&buf[pos], src, chunk * sizeof(float));
            src += chunk; pos += chunk; if (pos == cap) pos = 0; rem -= chunk;
        }
        written += n;
    }

    // Main thread. Copy absolute frame range [startFrame, endFrame] clamped to the held window.
    int readFrames(std::int64_t startFrame, std::int64_t endFrame, std::vector<float>& out) {
        out.clear();
        std::lock_guard<std::mutex> lk(mu);
        if (cap == 0 || hop <= 0) return 0;
        if (startFrame < 0) startFrame = 0;
        if (endFrame < startFrame) return 0;
        const std::int64_t h = static_cast<std::int64_t>(hop);
        if (startFrame > std::numeric_limits<std::int64_t>::max() / h) return 0;
        const std::int64_t a0 = startFrame * h;
        const std::int64_t maxEnd = (std::numeric_limits<std::int64_t>::max() / h) - 1;
        const std::int64_t b0 = (endFrame >= maxEnd)
            ? std::numeric_limits<std::int64_t>::max()
            : (endFrame + 1) * h;
        const std::int64_t lo = std::max<std::int64_t>(0, written - static_cast<std::int64_t>(cap));
        const std::int64_t a = std::max(a0, lo);
        const std::int64_t b = std::min(b0, written);
        if (b <= a) return 0;
        const std::int64_t span = std::min<std::int64_t>(b - a, std::numeric_limits<int>::max());
        const std::size_t count = static_cast<std::size_t>(span);
        out.resize(count);
        std::size_t pos = static_cast<std::size_t>(a % static_cast<std::int64_t>(cap));
        std::size_t rem = count, off = 0;
        while (rem > 0) {
            const std::size_t chunk = std::min(rem, cap - pos);
            std::memcpy(out.data() + off, &buf[pos], chunk * sizeof(float));
            off += chunk; pos += chunk; if (pos == cap) pos = 0; rem -= chunk;
        }
        return static_cast<int>(count);
    }

    std::int64_t streamFrame() const {
        std::lock_guard<std::mutex> lk(mu);
        return hop > 0 ? written / static_cast<std::int64_t>(hop) : 0;
    }
    ListenRetentionInfo snapshotInfo() const {
        std::lock_guard<std::mutex> lk(mu);
        ListenRetentionInfo info;
        info.active      = cap != 0;
        info.seconds     = seconds;
        info.rate        = rate;
        info.hop         = hop;
        info.streamFrame = hop > 0 ? written / static_cast<std::int64_t>(hop) : 0;
        const std::int64_t held = std::min<std::int64_t>(written, static_cast<std::int64_t>(cap));
        info.heldFrames  = hop > 0 ? held / static_cast<std::int64_t>(hop) : 0;
        return info;
    }
};

#if defined(__linux__)
class LinuxSystemLoopbackCapture {
public:
    ~LinuxSystemLoopbackCapture() { stop(); }

    bool start(int targetRate, std::function<void(const float*, int)> cb, std::string& err) {
        stop();
        if (targetRate <= 0) targetRate = 16000;

        int out_pipe[2] = {-1, -1};
        int err_pipe[2] = {-1, -1};
        if (::pipe(out_pipe) < 0 || ::pipe(err_pipe) < 0) {
            err = "system loopback capture failed to create IPC pipes";
            if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
            if (err_pipe[0] >= 0) { ::close(err_pipe[0]); ::close(err_pipe[1]); }
            return false;
        }

        char rateBuf[32];
        std::snprintf(rateBuf, sizeof(rateBuf), "%d", targetRate);

        pid_t pid = ::fork();
        if (pid < 0) {
            err = "system loopback capture failed to fork capture process";
            ::close(out_pipe[0]); ::close(out_pipe[1]);
            ::close(err_pipe[0]); ::close(err_pipe[1]);
            return false;
        }

        if (pid == 0) {
            ::close(out_pipe[0]);
            ::close(err_pipe[0]);
            ::dup2(out_pipe[1], STDOUT_FILENO);
            ::dup2(err_pipe[1], STDERR_FILENO);
            ::close(out_pipe[1]);
            ::close(err_pipe[1]);

            char* argv[] = {
                const_cast<char*>("parec"),
                const_cast<char*>("-d"),
                const_cast<char*>("@DEFAULT_MONITOR@"),
                const_cast<char*>("--rate"),
                rateBuf,
                const_cast<char*>("--channels=1"),
                const_cast<char*>("--format=float32le"),
                const_cast<char*>("--raw"),
                nullptr
            };
            ::execvp("parec", argv);

            // If parec is not found, try pw-record
            char* pwArgv[] = {
                const_cast<char*>("pw-record"),
                const_cast<char*>("--target"),
                const_cast<char*>("@DEFAULT_MONITOR@"),
                const_cast<char*>("--rate"),
                rateBuf,
                const_cast<char*>("--channels=1"),
                const_cast<char*>("--format=f32"),
                const_cast<char*>("-a"),
                const_cast<char*>("-"),
                nullptr
            };
            ::execvp("pw-record", pwArgv);
            ::_exit(127);
        }

        ::close(out_pipe[1]);
        ::close(err_pipe[1]);

        // Give the spawned process a brief moment to connect or fail fast
        ::usleep(50000);
        int status = 0;
        pid_t res = ::waitpid(pid, &status, WNOHANG);
        if (res == pid) {
            char errBuf[512] = {0};
            int n = static_cast<int>(::read(err_pipe[0], errBuf, sizeof(errBuf) - 1));
            ::close(out_pipe[0]);
            ::close(err_pipe[0]);

            std::string msg = (n > 0) ? std::string(errBuf, n) : "";
            while (!msg.empty() && (msg.back() == '\n' || msg.back() == '\r' || msg.back() == ' ')) {
                msg.pop_back();
            }

            if (WIFEXITED(status) && WEXITSTATUS(status) == 127) {
                err = "audio capture tools ('parec' or 'pw-record') not found on system; install pulseaudio-utils or pipewire";
            } else {
                err = "connection to PulseAudio/PipeWire sound server failed: " +
                      (msg.empty() ? "server not running or connection refused" : msg);
            }
            return false;
        }

        ::close(err_pipe[0]);
        childPid = pid;
        audioFd = out_pipe[0];
        running.store(true, std::memory_order_release);

        readerThread = std::thread([this, cb = std::move(cb)]() {
            std::vector<float> buffer(512);
            while (running.load(std::memory_order_relaxed)) {
                ssize_t nBytes = ::read(audioFd, buffer.data(), buffer.size() * sizeof(float));
                if (nBytes <= 0) break;
                size_t numSamples = static_cast<size_t>(nBytes) / sizeof(float);
                if (numSamples > 0) {
                    cb(buffer.data(), static_cast<int>(numSamples));
                }
            }
        });

        return true;
    }

    void stop() {
        if (!running.exchange(false, std::memory_order_acq_rel)) return;
        if (childPid > 0) {
            ::kill(childPid, SIGTERM);
            int status = 0;
            ::waitpid(childPid, &status, 0);
            childPid = -1;
        }
        if (audioFd >= 0) {
            ::close(audioFd);
            audioFd = -1;
        }
        if (readerThread.joinable()) {
            readerThread.join();
        }
    }

private:
    std::atomic<bool> running{false};
    pid_t childPid = -1;
    int audioFd = -1;
    std::thread readerThread;
};
#endif

constexpr std::uint32_t kInvalidPump = 0;

// The host took back the grant the stream's source records under
// (broaudio/capture_gate.h): the stream closes, and its refusal is kept for
// ListenStream.revoked. Main thread.
void revokeStream(StreamId id, const std::string& refusal);

// ── One independent listening pipeline ────────────────────────────────────────
struct ListenStream {
    StreamId     id = kInvalidStream;
    ListenSource source;
    bool         keepInfra = false;   // explicitly-opened streams hold their
                                      // source up across membership changes;
                                      // the default mic stream is tenant-gated.

    // Infra: created when the stream goes active, dropped when it goes idle.
    std::shared_ptr<brosoundml::ListenBus>     bus;
    std::shared_ptr<PcmRing>                   ring;
    std::uint32_t                              pumpId = kInvalidPump;
    broaudio::MicTapId     tapId  = broaudio::kInvalidMicTapId;          // mic source
    std::unique_ptr<broaudio::LoopbackCapture> loopback;                 // loopback source
#if defined(__linux__)
    std::unique_ptr<LinuxSystemLoopbackCapture> linuxLoopback;
    std::uint64_t linuxLoopbackHeld = 0;   // its hold under the capture holder
#endif

    // Members (main-thread copies used to build each generation's closure).
    std::shared_ptr<brosoundml::SensorHub>      hub;
    std::shared_ptr<brosoundml::PhonemeSpotter> spotter;
    std::shared_ptr<brosoundml::WakeWord>       wake;
    std::shared_ptr<brosoundml::GestureSpotter> gesture;
    brotensor::Device spotterDevice = brotensor::Device::CPU;
    brotensor::Device wakeDevice    = brotensor::Device::CPU;
    ListenSpotsFn     onSpots;
    ListenWakeFn      onWake;
    ListenGesturesFn  onGestures;

    std::shared_ptr<Retention> retention = std::make_shared<Retention>();
    int                        retentionSeconds = 0;

    brotensor::Device scopeDevice() const {
        return spotter ? spotterDevice : wakeDevice;
    }
    bool hasMember() const { return hub || spotter || wake || gesture; }
    bool wantActive() const { return hasMember() || keepInfra; }

    void removePumpIfAny() {
        const InferenceScheduler& sched = inferenceScheduler();
        if (pumpId != kInvalidPump && sched.removePump) sched.removePump(pumpId);
        pumpId = kInvalidPump;
    }

    // Bring up source + ring + bus. Throws on source failure.
    void ensureInfra() {
        if (bus) return;
        broaudio::Engine* audio = audioEngine();
        if (!audio) {
            throw std::runtime_error("listen host: audio engine not available");
        }
        // Every source is the user's audio (their microphone, or what their
        // machine plays), so each asks the host's capture gate first. The
        // Linux PipeWire loopback below opens its own stream, outside
        // broaudio's capture paths, so the check has to be here as well.
        const char* what = source.kind == ListenSource::Kind::Mic
                               ? "bro.listen microphone stream"
                               : "bro.listen loopback stream";
        if (std::string refused = broaudio::checkCaptureGate(what); !refused.empty()) {
            throw std::runtime_error("listen host: " + refused);
        }
        auto newBus = std::make_shared<brosoundml::ListenBus>();   // KWS recipe
        const int rate = newBus->sample_rate();
        auto newRing = std::make_shared<PcmRing>(
            static_cast<std::size_t>(rate) * 2u);
        auto ringRef = newRing;
        const StreamId sid = id;
        auto onRevoked = [sid](const std::string& refusal) { revokeStream(sid, refusal); };

        if (source.kind == ListenSource::Kind::Mic) {
            // One raw tap (no AGC — the PCEN front-end is loudness-robust and
            // the tier-0 level sensor needs absolute loudness). Callback only
            // writes the ring.
            broaudio::MicTapConfig tapCfg;
            tapCfg.targetRate  = rate;
            tapCfg.chunkFrames = 0;
            tapCfg.agc         = false;
            tapCfg.onRevoked   = onRevoked;
            const broaudio::MicTapId tap = audio->addMicTap(
                tapCfg,
                [ringRef](const float* s, int n) { ringRef->tryWrite(s, n); });
            if (tap == broaudio::kInvalidMicTapId) {
                throw std::runtime_error("listen host: addMicTap failed");
            }
            if (!audio->isMicCapturing()) audio->startMicCapture();
            tapId = tap;
        } else {
            // Render-side loopback.
#if defined(__linux__)
            if (source.kind == ListenSource::Kind::ProcessLoopback) {
                throw std::runtime_error("listen host: process-scoped loopback capture is not supported on Linux; use system loopback");
            }
#endif
            bool started = false;
            if (broaudio::LoopbackCapture::isSupported()) {
                broaudio::LoopbackConfig cfg;
                cfg.mode = (source.kind == ListenSource::Kind::SystemLoopback)
                               ? broaudio::LoopbackMode::SystemOutput
                           : source.exclude
                               ? broaudio::LoopbackMode::ProcessExclude
                               : broaudio::LoopbackMode::ProcessInclude;
                cfg.pid        = source.pid;
                cfg.targetRate = rate;
                cfg.mono       = true;   // channel-select reserved (source.channel)
                cfg.onRevoked  = onRevoked;
                auto cap = std::make_unique<broaudio::LoopbackCapture>();
                if (cap->start(cfg, [ringRef](const float* s, int n) { ringRef->tryWrite(s, n); })) {
                    loopback = std::move(cap);
                    started = true;
                }
            }
            if (!started) {
#if defined(__linux__)
                if (source.kind == ListenSource::Kind::SystemLoopback) {
                    auto cap = std::make_unique<LinuxSystemLoopbackCapture>();
                    std::string err;
                    if (!cap->start(rate, [ringRef](const float* s, int n) { ringRef->tryWrite(s, n); }, err)) {
                        throw std::runtime_error("listen host: system loopback capture failed on Linux: " +
                                                 (err.empty() ? "audio server connection failed" : err));
                    }
                    linuxLoopback = std::move(cap);
                    linuxLoopbackHeld = broaudio::holdCapture(what, onRevoked);
                    started = true;
                } else {
                    throw std::runtime_error("listen host: process-scoped loopback capture is not supported on Linux; use system loopback");
                }
#else
                throw std::runtime_error("listen host: loopback capture start failed (unsupported on this platform)");
#endif
            }
        }

        bus  = std::move(newBus);
        ring = std::move(newRing);

        if (retentionSeconds > 0) {
            retention->configure(retentionSeconds, bus->sample_rate(),
                                 bus->config().hop_length);
        }
    }

    void teardownInfra() {
        // Producer first, so no more samples enter the ring.
        broaudio::Engine* audio = existingAudioEngine();
        if (audio && tapId != broaudio::kInvalidMicTapId) {
            audio->removeMicTap(tapId);
        }
        tapId = broaudio::kInvalidMicTapId;
        if (loopback) { loopback->stop(); loopback.reset(); }
#if defined(__linux__)
        broaudio::releaseCapture(linuxLoopbackHeld);
        if (linuxLoopback) { linuxLoopback->stop(); linuxLoopback.reset(); }
#endif
        removePumpIfAny();
        ring.reset();
        bus.reset();
        // Stream gone: rewind retention so a fresh activation restarts at 0.
        retention->restart();
    }

    // Replace the inference pump with one for the CURRENT membership, or tear
    // the infra down when the stream went idle (no members and not pinned).
    void rebuildPump() {
        removePumpIfAny();
        if (!wantActive()) {
            teardownInfra();
            return;
        }
        ensureInfra();

        const InferenceScheduler& sched = inferenceScheduler();
        if (!sched.addPump) return;   // no worker: inline feeds only

        auto        ret      = retention;
        auto        rg       = ring;
        auto        b        = bus;
        auto        h        = hub;
        auto        sp       = spotter;
        auto        wk       = wake;
        auto        ge       = gesture;
        auto        device   = scopeDevice();
        auto        onS      = onSpots;
        auto        onW      = onWake;
        auto        onG      = onGestures;
        auto        scratch  = std::make_shared<std::vector<float>>();
        pumpId = sched.addPump(
            [ret, rg, b, h, sp, wk, ge, device, onS, onW, onG, scratch]() {
                const int n = rg->read(*scratch);
                if (n <= 0) return;
                const float* samples = scratch->data();
                ret->write(samples, n);   // retain raw stream (no-op if disabled)
                brosoundml::ListenFeedResult r;
                try {
                    brotensor::DeviceScope scope(device);
                    r = b->feed(samples, n, h.get(), sp.get(), wk.get(), ge.get());
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[ERROR] [listen] feed: %s\n", e.what());
                    return;
                }
                if (onS && !r.spots.empty()) onS(r.spots);
                if (onW && wk) onW(r.wake_fired);
                if (onG && !r.gestures.empty()) onG(r.gestures);
            });
    }

    brosoundml::ListenFeedResult feedInline(const float* samples, int n) {
        brosoundml::ListenFeedResult r;
        if (!bus) return r;
        retention->write(samples, n);
        brotensor::DeviceScope scope(scopeDevice());
        r = bus->feed(samples, n, hub.get(), spotter.get(), wake.get(),
                      gesture.get());
        if (onSpots && !r.spots.empty()) onSpots(r.spots);
        if (onWake && wake) onWake(r.wake_fired);
        if (onGestures && !r.gestures.empty()) onGestures(r.gestures);
        return r;
    }

    void applyRetention(int seconds) {
        retentionSeconds = seconds > 0 ? seconds : 0;
        if (!bus) return;                           // applied on the next activate
        if (retentionSeconds > 0) {
            retention->configure(retentionSeconds, bus->sample_rate(),
                                 bus->config().hop_length);
        } else {
            retention->disable();
        }
    }

    int readAudio(std::int64_t startFrame, std::int64_t endFrame,
                  std::vector<float>& out) {
        return retention->readFrames(startFrame, endFrame, out);
    }
};

// ── Manager: owns the streams (main thread only) ──────────────────────────────
struct Manager {
    std::vector<std::unique_ptr<ListenStream>> streams;
    StreamId nextId    = 1;
    StreamId defaultMic = kInvalidStream;

    ListenStream* find(StreamId id) {
        if (id == kInvalidStream) return nullptr;
        for (auto& s : streams) if (s->id == id) return s.get();
        return nullptr;
    }

    ListenStream* create(const ListenSource& src, bool keepInfra) {
        auto s = std::make_unique<ListenStream>();
        s->id          = nextId++;
        s->source      = src;
        s->keepInfra   = keepInfra;
        ListenStream* p = s.get();
        streams.push_back(std::move(s));
        return p;
    }

    void erase(StreamId id) {
        for (auto it = streams.begin(); it != streams.end(); ++it) {
            if ((*it)->id == id) {
                (*it)->teardownInfra();
                streams.erase(it);
                return;
            }
        }
    }

    // Create-or-get the shared microphone stream the global bindings target.
    ListenStream* ensureDefaultMic() {
        if (ListenStream* s = find(defaultMic)) return s;
        ListenStream* s = create(ListenSource{}, /*keepInfra*/ false);
        defaultMic = s->id;
        return s;
    }
};

Manager g_mgr;

// Streams closed because their grant was taken back, and why.
std::mutex g_revokedMu;
std::map<StreamId, std::string> g_revoked;

void revokeStream(StreamId id, const std::string& refusal) {
    if (!g_mgr.find(id)) return;
    std::fprintf(stderr, "[WARN] [listen] stream %u closed: %s\n", static_cast<unsigned>(id), refusal.c_str());
    {
        std::lock_guard<std::mutex> lk(g_revokedMu);
        g_revoked[id] = refusal;
    }
    if (id == g_mgr.defaultMic) g_mgr.defaultMic = kInvalidStream;
    g_mgr.erase(id);
}

}  // namespace

std::string listenHostRevoked(StreamId id) {
    std::lock_guard<std::mutex> lk(g_revokedMu);
    auto it = g_revoked.find(id);
    return it == g_revoked.end() ? std::string() : it->second;
}

// ─── Host lifecycle ─────────────────────────────────────────────────────────

void shutdownListenHost() {
    for (auto& s : g_mgr.streams) s->teardownInfra();
    g_mgr.streams.clear();
    g_mgr.defaultMic = kInvalidStream;
}

bool listenHostAudioAvailable() { return audioEngineOffered(); }

bool listenHostThreaded() {
    const InferenceScheduler& sched = inferenceScheduler();
    return sched.addPump && sched.threaded && sched.threaded();
}

bool listenHostMicCapturing() {
    broaudio::Engine* audio = existingAudioEngine();
    return audio && audio->isMicCapturing();
}

// ─── Streams ───────────────────────────────────────────────────────────────

StreamId listenHostOpen(const ListenSource& src, std::string* outError) {
    if (!audioEngine()) {
        if (outError) *outError = "audio engine not available";
        return kInvalidStream;
    }
    if (src.kind != ListenSource::Kind::Mic &&
        !listenHostLoopbackSupported()) {
        if (outError) *outError = "loopback capture not supported on this platform";
        return kInvalidStream;
    }
    ListenStream* s = g_mgr.create(src, /*keepInfra*/ true);
    try {
        s->ensureInfra();   // start the source immediately
        s->rebuildPump();   // run the (member-less) feed so audio flows + retains
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] [listen] open: %s\n", e.what());
        if (outError) *outError = e.what();
        g_mgr.erase(s->id);
        return kInvalidStream;
    }
    return s->id;
}

void listenHostClose(StreamId id) {
    if (id == g_mgr.defaultMic) g_mgr.defaultMic = kInvalidStream;
    g_mgr.erase(id);
}

bool listenHostValid(StreamId id) { return g_mgr.find(id) != nullptr; }

StreamId listenHostDefaultMicId() { return g_mgr.ensureDefaultMic()->id; }

bool listenHostLoopbackSupported() {
#if defined(__linux__)
    return true;
#else
    return broaudio::LoopbackCapture::isSupported();
#endif
}

std::vector<broaudio::AudioProcess> listenHostEnumerateApps() {
    return broaudio::LoopbackCapture::enumerateProcesses();
}

// ─── Per-stream member attach / detach ───────────────────────────────────────

void listenStreamSetHub(StreamId id, std::shared_ptr<brosoundml::SensorHub> hub) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return;
    if (hub) { s->ensureInfra(); s->bus->check_compatible(*hub); }
    s->hub = std::move(hub);
    s->rebuildPump();
}

void listenStreamSetSpotter(StreamId id,
                            std::shared_ptr<brosoundml::PhonemeSpotter> spotter,
                            brotensor::Device device, ListenSpotsFn onSpots) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return;
    if (spotter) { s->ensureInfra(); s->bus->check_compatible(*spotter); }
    s->spotter       = std::move(spotter);
    s->spotterDevice = device;
    s->onSpots       = std::move(onSpots);
    s->rebuildPump();
}

void listenStreamSetWake(StreamId id, std::shared_ptr<brosoundml::WakeWord> wake,
                         brotensor::Device device, ListenWakeFn onWake) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return;
    if (wake) { s->ensureInfra(); s->bus->check_compatible(*wake); }
    s->wake       = std::move(wake);
    s->wakeDevice = device;
    s->onWake     = std::move(onWake);
    s->rebuildPump();
}

void listenStreamSetGesture(StreamId id,
                            std::shared_ptr<brosoundml::GestureSpotter> gesture,
                            ListenGesturesFn onGestures) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return;
    // The gesture spotter rides the SensorHub's per-frame snapshot — no model
    // device, no front-end of its own. Compatibility is implicit.
    if (gesture) s->ensureInfra();
    s->gesture    = std::move(gesture);
    s->onGestures = std::move(onGestures);
    s->rebuildPump();
}

bool listenStreamTapStats(StreamId id, broaudio::MicTapStats& out) {
    ListenStream* s = g_mgr.find(id);
    broaudio::Engine* audio = existingAudioEngine();
    if (!s || !audio || s->tapId == broaudio::kInvalidMicTapId) return false;
    out = audio->getMicTapStats(s->tapId);
    return true;
}

void listenStreamWriteRing(StreamId id, const float* samples, int n) {
    ListenStream* s = g_mgr.find(id);
    if (s && s->ring) s->ring->write(samples, n);
}

brosoundml::ListenFeedResult listenStreamFeedInline(StreamId id,
                                                    const float* samples, int n) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return {};
    return s->feedInline(samples, n);
}

brosoundml::ListenFeedResult listenStreamFeed(StreamId id,
                                              const float* samples, int n) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return {};
    // Threaded: hand the samples to the live ring; the inference worker drains
    // it and delivers any events through the attached members' callbacks.
    if (listenHostThreaded()) {
        if (s->ring) s->ring->write(samples, n);
        return {};
    }
    // Headless / no worker: run the bus now on this thread for every member.
    return s->feedInline(samples, n);
}

void listenStreamSetRetention(StreamId id, int seconds) {
    if (ListenStream* s = g_mgr.find(id)) s->applyRetention(seconds);
}

std::int64_t listenStreamFrame(StreamId id) {
    ListenStream* s = g_mgr.find(id);
    return s ? s->retention->streamFrame() : 0;
}

int listenStreamReadAudio(StreamId id, std::int64_t startFrame,
                          std::int64_t endFrame, std::vector<float>& out) {
    ListenStream* s = g_mgr.find(id);
    if (!s) { out.clear(); return 0; }
    return s->readAudio(startFrame, endFrame, out);
}

ListenRetentionInfo listenStreamRetentionInfo(StreamId id) {
    ListenStream* s = g_mgr.find(id);
    if (!s) return ListenRetentionInfo{};
    return s->retention->snapshotInfo();
}

}  // namespace brosoundml::api
