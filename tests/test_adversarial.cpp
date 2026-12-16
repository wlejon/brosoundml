#include "brosoundml/audio.h"
#include "brosoundml/gesture_spotter.h"
#include "brosoundml/listen_bus.h"
#include "brosoundml/mel.h"
#include "brosoundml/phoneme_spotter.h"
#include "brosoundml/rave.h"
#include "brosoundml/sensor_hub.h"
#include "brosoundml/voice_agent.h"
#include "brosoundml/wake.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* what) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_fails;
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* what) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (expected throw): %s\n", what);
        ++g_fails;
    } catch (const std::exception&) {
    }
}

void test_wav_and_audio_adversarial() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "brosoundml_adv_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto write_bytes = [](const fs::path& p, const std::string& s) {
        std::ofstream f(p, std::ios::binary);
        f.write(s.data(), static_cast<std::streamsize>(s.size()));
    };

    // Corrupt / truncated WAV headers
    const fs::path empty_wav = tmp / "empty.wav";
    write_bytes(empty_wav, "");
    expect_throws([&] { (void)brosoundml::read_wav(empty_wav.string()); }, "read_wav empty");

    const fs::path short_wav = tmp / "short.wav";
    write_bytes(short_wav, "RIFF\x24\x00\x00\x00WAVE");
    expect_throws([&] { (void)brosoundml::read_wav(short_wav.string()); }, "read_wav truncated");

    const fs::path bad_magic = tmp / "bad.wav";
    write_bytes(bad_magic, std::string(64, 'X'));
    expect_throws([&] { (void)brosoundml::read_wav(bad_magic.string()); }, "read_wav bad magic");

    // RIFF/WAVE with absurd chunk size (0xFFFFFFFF)
    {
        std::string w(64, '\0');
        std::memcpy(&w[0], "RIFF", 4);
        std::memcpy(&w[8], "WAVE", 4);
        std::memcpy(&w[12], "fmt ", 4);
        uint32_t huge = 0xFFFFFFFFu;
        std::memcpy(&w[16], &huge, 4);
        const fs::path huge_chunk = tmp / "huge_chunk.wav";
        write_bytes(huge_chunk, w);
        expect_throws([&] { (void)brosoundml::read_wav(huge_chunk.string()); }, "read_wav huge chunk");
    }

    // AudioBuffer with 0-length, NaN, +Inf, -Inf
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    {
        brosoundml::AudioBuffer empty;
        empty.sample_rate = 16000;
        check(empty.duration_seconds() == 0.0, "empty duration");
        check(empty.peak() == 0.0f && empty.rms() == 0.0f, "empty peak/rms");
        empty.normalize(0.9f);
        auto r0 = brosoundml::resample(empty, 24000);
        check(r0.samples.empty() && r0.sample_rate == 24000, "resample empty");

        brosoundml::AudioBuffer bad;
        bad.sample_rate = 16000;
        bad.samples = {nan, inf, -inf, 0.5f, -0.25f};
        check(std::isfinite(bad.peak()) && std::fabs(bad.peak() - 0.5f) < 1e-6f, "peak ignores NaN/Inf");
        check(std::isfinite(bad.rms()), "rms ignores NaN/Inf");
        const fs::path round = tmp / "nan_round.wav";
        bad.write_wav(round.string());
        auto back = brosoundml::read_wav(round.string());
        check(back.samples.size() == 5, "nan/inf wav round-trip length");
        for (float s : back.samples) check(std::isfinite(s), "wav round-trip finite");
        bad.normalize(0.8f);
        for (float s : bad.samples) check(std::isfinite(s), "normalize sanitizes NaN/Inf");
    }

    // Extreme sample rates
    {
        brosoundml::AudioBuffer a;
        a.sample_rate = 16000;
        a.samples = {0.1f, 0.2f, 0.3f, 0.4f};
        expect_throws([&] { (void)brosoundml::resample(a, 0); }, "resample rate=0");
        expect_throws([&] { (void)brosoundml::resample(a, -16000); }, "resample rate<0");
        expect_throws([&] { (void)brosoundml::resample(a, 2000000); }, "resample rate>1M");
        a.sample_rate = 0;
        expect_throws([&] { (void)brosoundml::resample(a, 16000); }, "resample in_rate=0");
    }

    fs::remove_all(tmp, ec);
}

void test_mel_sensor_listen_boundaries_and_nan() {
    // Invalid MelConfig
    {
        brosoundml::MelConfig c;
        c.sample_rate = 0;
        expect_throws([&] { brosoundml::MelFrontend m(c); }, "mel sr=0");
        c = brosoundml::MelConfig{};
        c.win_length = c.n_fft + 16;
        expect_throws([&] { brosoundml::MelFrontend m(c); }, "mel win>nfft");
        c = brosoundml::MelConfig{};
        c.fmin = 1000.0f;
        c.fmax = 500.0f;
        expect_throws([&] { brosoundml::MelFrontend m(c); }, "mel fmin>fmax");
    }

    // NaN / Inf / 0-length / partial-frame underrun in MelFrontend (Log + PCEN)
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (auto comp : {brosoundml::MelCompression::Log, brosoundml::MelCompression::PCEN}) {
        brosoundml::MelConfig cfg;
        cfg.compression = comp;
        brosoundml::MelFrontend mel(cfg, brotensor::Device::CPU);
        brotensor::Tensor out;
        expect_throws([&] { mel.consume(nullptr, 10, out); }, "mel null with n>0");
        expect_throws([&] { mel.consume(nullptr, -1, out); }, "mel n<0");
        check(mel.consume(nullptr, 0, out) == 0, "mel n=0 no-op");

        // Feed 1 sample at a time until frame boundary
        float one = 0.01f;
        int total_frames = 0;
        for (int i = 0; i < cfg.win_length - 1; ++i) {
            total_frames += mel.consume(&one, 1, out);
        }
        check(total_frames == 0, "mel underrun emits 0 frames");
        total_frames += mel.consume(&one, 1, out);
        check(total_frames == 1, "mel boundary emits 1 frame");

        // Inject NaN/Inf chunk, then clean chunk — PCEN smoother must stay finite
        std::vector<float> toxic(static_cast<std::size_t>(cfg.hop_length) * 2, nan);
        toxic[0] = inf;
        toxic[1] = -inf;
        mel.consume(toxic.data(), static_cast<int>(toxic.size()), out);
        std::vector<float> clean(static_cast<std::size_t>(cfg.hop_length) * 2, 0.1f);
        mel.consume(clean.data(), static_cast<int>(clean.size()), out);
        auto host = out.to_host_vector();
        for (float v : host) check(std::isfinite(v), "mel output finite after NaN/Inf");
    }

    // SensorHub with bad tonal fmin/fmax & NaN audio
    {
        brosoundml::SensorHubConfig scfg;
        scfg.tonal_fmin_hz = 0.0f;
        scfg.tonal_fmax_hz = -5.0f;
        brosoundml::SensorHub hub(scfg);
        std::vector<float> buf(1024, nan);
        buf[10] = inf;
        hub.feed(buf.data(), static_cast<int>(buf.size()));
        auto snap = hub.snapshot();
        check(std::isfinite(snap.rms) && std::isfinite(snap.db) && std::isfinite(snap.flux),
              "sensor hub stays finite on NaN/Inf and bad tonal config");
        hub.reset();
        check(hub.snapshot().frames == 0, "sensor hub reset clears frames");
    }
}

void test_corrupt_models() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "brosoundml_bad_models";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    const fs::path bad_file = tmp / "corrupt.bin";
    {
        std::ofstream f(bad_file, std::ios::binary);
        f << "\xff\xff\xff\xff\xff\xff\xff\xff{corrupt";
    }
    expect_throws([&] {
        brosoundml::Rave rave;
        rave.load(tmp.string());
    }, "rave corrupt dir");
    expect_throws([&] {
        brosoundml::WakeWord ww;
        ww.load(bad_file.string());
    }, "wake corrupt file");
    expect_throws([&] {
        brosoundml::PhonemeSpotter ps;
        ps.load(bad_file.string());
    }, "phoneme_spotter corrupt file");

    fs::remove_all(tmp, ec);
}

void test_tsan_rt_seqlock_and_concurrency() {
    // 1. Lock-free SensorHub seqlock under concurrent producer + 4 readers (TSan target!)
    brosoundml::SensorHub hub;
    std::atomic<bool> stop{false};
    std::atomic<int> bad_reads{0};
    std::vector<std::thread> readers;
    for (int r = 0; r < 4; ++r) {
        readers.emplace_back([&] {
            while (!stop.load(std::memory_order_acquire)) {
                auto s = hub.snapshot();
                if (!std::isfinite(s.rms) || !std::isfinite(s.db) || s.frames < 0) {
                    bad_reads.fetch_add(1, std::memory_order_relaxed);
                }
            }
        });
    }

    std::vector<float> chunk(160);
    for (int iter = 0; iter < 60; ++iter) {
        for (int i = 0; i < 160; ++i) {
            chunk[static_cast<std::size_t>(i)] =
                0.25f * std::sin(0.05f * static_cast<float>(iter * 160 + i));
        }
        hub.feed(chunk.data(), static_cast<int>(chunk.size()));
        if (iter == 30) hub.reset();
    }
    stop.store(true, std::memory_order_release);
    for (auto& th : readers) th.join();
    check(bad_reads.load() == 0, "concurrent SensorHub seqlock reads valid");

    // 2. Concurrent resample + VoiceAgent create/feed/reset/destroy lifecycles
    std::atomic<int> ok{0};
    std::vector<std::thread> workers;
    for (int w = 0; w < 4; ++w) {
        workers.emplace_back([&, w] {
            brosoundml::AudioBuffer a;
            a.sample_rate = 16000;
            a.samples.assign(400, 0.1f * static_cast<float>(w + 1));
            auto b = brosoundml::resample(a, 24000);
            brosoundml::VoiceAgentConfig vc;
            brosoundml::VoiceAgent va(vc);
            va.feed(a.samples.data(), static_cast<int>(a.samples.size()));
            va.reset();
            if (!b.samples.empty()) ok.fetch_add(1, std::memory_order_relaxed);
        });
    }
    for (auto& th : workers) th.join();
    check(ok.load() == 4, "concurrent resample and VoiceAgent lifecycle ok");
}

}  // namespace

int main() {
    test_wav_and_audio_adversarial();
    test_mel_sensor_listen_boundaries_and_nan();
    test_corrupt_models();
    test_tsan_rt_seqlock_and_concurrency();
    if (g_fails == 0) {
        std::printf("PASS: brosoundml_test_adversarial\n");
        return 0;
    }
    std::fprintf(stderr, "FAIL: brosoundml_test_adversarial (%d failures)\n", g_fails);
    return 1;
}
