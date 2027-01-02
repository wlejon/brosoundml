#include "brosoundml/phoneme_data.h"
#include "phoneme_data_internal.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace brosoundml {

using detail::fail;
using detail::framing_n_frames;
using detail::r_i32;
using detail::r_u32;
using detail::remaining_file_bytes;
using detail::w_i32;
using detail::w_u32;

// ─── D. Validation ──────────────────────────────────────────────────────────

namespace {

void pcm_stats(const std::vector<int16_t>& pcm, float& out_peak, float& out_rms) {
    out_peak = 0.0f;
    out_rms  = 0.0f;
    if (pcm.empty()) return;
    double sq = 0.0;
    for (std::int16_t s : pcm) {
        const float v = static_cast<float>(s) / 32767.0f;
        const float a = std::fabs(v);
        if (a > out_peak) out_peak = a;
        sq += static_cast<double>(v) * v;
    }
    out_rms = static_cast<float>(std::sqrt(sq / static_cast<double>(pcm.size())));
}

}  // namespace

PhonemeDatasetReport validate_phoneme_dataset(
    const PhonemeDataset& ds, const PhonemeValidationConfig& cfg) {
    PhonemeDatasetReport r;
    const int K = ds.class_map.num_classes;
    r.per_class_frames.assign(static_cast<std::size_t>(std::max(0, K)), 0);
    r.total_clips = static_cast<int>(ds.clips.size());
    if (ds.header.sample_rate != cfg.expected_sample_rate)
        r.sample_rate_mismatch = 1;

    std::vector<float> peaks, rmses;
    peaks.reserve(ds.clips.size());
    rmses.reserve(ds.clips.size());

    for (const auto& clip : ds.clips) {
        const int n_samples = static_cast<int>(clip.pcm.size());
        const int n_frames  = static_cast<int>(clip.labels.size());
        const int expect = framing_n_frames(n_samples, ds.header.win_length,
                                            ds.header.hop_length);
        if (n_frames != expect) ++r.length_mismatch_clips;
        if (n_samples == 0 || n_frames == 0) ++r.empty_clips;

        for (std::int16_t lbl : clip.labels) {
            r.total_frames += 1;
            if (lbl < 0 || lbl >= K) {
                ++r.label_out_of_range;
                continue;
            }
            if (lbl == ds.class_map.silence_class()) ++r.silence_frames;
            r.per_class_frames[static_cast<std::size_t>(lbl)] += 1;
        }

        float pk = 0.0f, rm = 0.0f;
        pcm_stats(clip.pcm, pk, rm);
        peaks.push_back(pk);
        rmses.push_back(rm);
        ++r.decoded_clips;
    }

    if (!peaks.empty()) {
        float pmin = peaks[0], pmax = peaks[0]; double psum = 0.0;
        float rmin = rmses[0], rmax = rmses[0]; double rsum = 0.0;
        for (std::size_t i = 0; i < peaks.size(); ++i) {
            const float p = peaks[i], q = rmses[i];
            if (p < pmin) pmin = p; if (p > pmax) pmax = p;
            if (q < rmin) rmin = q; if (q > rmax) rmax = q;
            psum += p; rsum += q;
        }
        const double n = static_cast<double>(peaks.size());
        const double pmean = psum / n, rmean = rsum / n;
        double pvar = 0.0, rvar = 0.0;
        for (std::size_t i = 0; i < peaks.size(); ++i) {
            const double dp = peaks[i] - pmean, dq = rmses[i] - rmean;
            pvar += dp * dp; rvar += dq * dq;
        }
        pvar /= n; rvar /= n;
        r.peak_min = pmin; r.peak_max = pmax;
        r.peak_mean = static_cast<float>(pmean);
        r.peak_std  = static_cast<float>(std::sqrt(pvar));
        r.rms_min = rmin; r.rms_max = rmax;
        r.rms_mean = static_cast<float>(rmean);
        r.rms_std  = static_cast<float>(std::sqrt(rvar));
    }

    return r;
}

bool report_passes(const PhonemeDatasetReport& r, const PhonemeClassMap& cm,
                   const PhonemeValidationConfig& cfg, std::string* reason) {
    auto set = [&](const std::string& s) { if (reason) *reason = s; };

    if (r.total_clips == 0) { set("dataset is empty"); return false; }
    if (r.sample_rate_mismatch > 0) {
        set("sample-rate mismatch (expected " +
            std::to_string(cfg.expected_sample_rate) + ")");
        return false;
    }
    if (r.length_mismatch_clips > 0) {
        set("frame-count invariant violated in " +
            std::to_string(r.length_mismatch_clips) + " clip(s)");
        return false;
    }
    if (r.empty_clips > 0) {
        set("empty clips: " + std::to_string(r.empty_clips));
        return false;
    }
    if (r.label_out_of_range > 0) {
        set("labels out of range: " + std::to_string(r.label_out_of_range));
        return false;
    }

    // Per-class minimum coverage — scoped to classes that can actually appear:
    // the silence class and any class that owns ids. Structurally-empty named
    // classes are skipped (they legitimately never appear).
    const int K = cm.num_classes;
    for (int c = 0; c < K; ++c) {
        const bool can_appear =
            (c == cm.silence_class()) ||
            !cm.class_to_ids[static_cast<std::size_t>(c)].empty();
        if (!can_appear) continue;
        const long long got =
            (c < static_cast<int>(r.per_class_frames.size()))
                ? r.per_class_frames[static_cast<std::size_t>(c)] : 0;
        if (got < cfg.min_frames_per_class) {
            set("class '" + cm.class_names[static_cast<std::size_t>(c)] +
                "' has " + std::to_string(got) + " frames (< " +
                std::to_string(cfg.min_frames_per_class) + ")");
            return false;
        }
    }

    if (r.total_frames > 0) {
        const double sil_frac = static_cast<double>(r.silence_frames) /
                                static_cast<double>(r.total_frames);
        if (sil_frac > cfg.max_silence_fraction) {
            char buf[160];
            std::snprintf(buf, sizeof(buf),
                "silence fraction %.4f exceeds max %.4f",
                sil_frac, static_cast<double>(cfg.max_silence_fraction));
            set(buf);
            return false;
        }
    }

    if (reason) reason->clear();
    return true;
}

void print_report(const PhonemeDatasetReport& r, const PhonemeClassMap& cm,
                  std::FILE* out) {
    std::fprintf(out, "phoneme dataset report\n");
    std::fprintf(out, "  total clips:          %d\n", r.total_clips);
    std::fprintf(out, "  decoded clips:        %d\n", r.decoded_clips);
    std::fprintf(out, "  length mismatch:      %d\n", r.length_mismatch_clips);
    std::fprintf(out, "  empty clips:          %d\n", r.empty_clips);
    std::fprintf(out, "  label out of range:   %d\n", r.label_out_of_range);
    std::fprintf(out, "  sample-rate mismatch: %d\n", r.sample_rate_mismatch);
    std::fprintf(out, "  total frames:         %lld\n", r.total_frames);
    const double sil_frac = r.total_frames > 0
        ? static_cast<double>(r.silence_frames) /
          static_cast<double>(r.total_frames) : 0.0;
    std::fprintf(out, "  silence frames:       %lld (%.4f)\n",
                 r.silence_frames, sil_frac);
    std::fprintf(out, "  peak: min=%.4f mean=%.4f max=%.4f std=%.4f\n",
                 static_cast<double>(r.peak_min),
                 static_cast<double>(r.peak_mean),
                 static_cast<double>(r.peak_max),
                 static_cast<double>(r.peak_std));
    std::fprintf(out, "  rms : min=%.4f mean=%.4f max=%.4f std=%.4f\n",
                 static_cast<double>(r.rms_min),
                 static_cast<double>(r.rms_mean),
                 static_cast<double>(r.rms_max),
                 static_cast<double>(r.rms_std));
    std::fprintf(out, "  per-class frames:\n");
    const int K = cm.num_classes;
    for (int c = 0; c < K; ++c) {
        const long long got =
            (c < static_cast<int>(r.per_class_frames.size()))
                ? r.per_class_frames[static_cast<std::size_t>(c)] : 0;
        const char* name = (c < static_cast<int>(cm.class_names.size()))
            ? cm.class_names[static_cast<std::size_t>(c)].c_str() : "?";
        std::fprintf(out, "    %3d %-8s %lld\n", c, name, got);
    }
}

// ─── E. BPMC mel-feature cache ──────────────────────────────────────────────

PhonemeMelCacheWriter::PhonemeMelCacheWriter(const std::string& path,
                                             const PhonemeDatasetHeader& header,
                                             std::uint32_t compression,
                                             const PhonemeClassMap& class_map)
    : path_(path), header_(header) {
    if (header_.n_mels <= 0)
        fail("PhonemeMelCacheWriter::PhonemeMelCacheWriter",
             "n_mels must be positive");
    std::FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path.c_str(), "wb") != 0) f = nullptr;
#else
    f = std::fopen(path.c_str(), "wb");
#endif
    if (!f) fail("PhonemeMelCacheWriter::PhonemeMelCacheWriter",
                 "cannot open '" + path + "' for write");
    fp_ = f;

    w_u32(f, kMagicBPMC);
    w_u32(f, kBPMCVersion);
    w_u32(f, static_cast<std::uint32_t>(header_.sample_rate));
    w_u32(f, static_cast<std::uint32_t>(header_.n_fft));
    w_u32(f, static_cast<std::uint32_t>(header_.win_length));
    w_u32(f, static_cast<std::uint32_t>(header_.hop_length));
    w_u32(f, static_cast<std::uint32_t>(header_.n_mels));
    w_u32(f, compression);
    write_classmap(f, class_map);
    clip_count_pos_ = std::ftell(f);
    w_u32(f, 0u);   // clip_count placeholder, patched by finalize()
}

PhonemeMelCacheWriter::~PhonemeMelCacheWriter() {
    try { finalize(); } catch (...) { /* never throw from a destructor */ }
    if (fp_) {
        std::fclose(static_cast<std::FILE*>(fp_));
        fp_ = nullptr;
    }
}

void PhonemeMelCacheWriter::append(const std::vector<float>& mel,
                                   const std::vector<int16_t>& labels) {
    if (!fp_ || finalized_)
        fail("PhonemeMelCacheWriter::append", "writer is closed");
    std::FILE* f = static_cast<std::FILE*>(fp_);

    const std::size_t n_frames = labels.size();
    if (mel.size() != static_cast<std::size_t>(header_.n_mels) * n_frames)
        fail("PhonemeMelCacheWriter::append",
             "mel size " + std::to_string(mel.size()) + " != n_mels(" +
             std::to_string(header_.n_mels) + ") * n_frames(" +
             std::to_string(n_frames) + ")");

    w_i32(f, static_cast<std::int32_t>(n_frames));
    if (!mel.empty() &&
        std::fwrite(mel.data(), sizeof(float), mel.size(), f) != mel.size())
        fail("PhonemeMelCacheWriter::append", "short write (mel)");
    if (n_frames &&
        std::fwrite(labels.data(), sizeof(int16_t), n_frames, f) != n_frames)
        fail("PhonemeMelCacheWriter::append", "short write (labels)");
    ++clips_;
}

void PhonemeMelCacheWriter::finalize() {
    if (finalized_ || !fp_) return;
    std::FILE* f = static_cast<std::FILE*>(fp_);
    if (std::fflush(f) != 0)
        fail("PhonemeMelCacheWriter::finalize", "flush failed");
    if (std::fseek(f, clip_count_pos_, SEEK_SET) != 0)
        fail("PhonemeMelCacheWriter::finalize", "seek to clip count failed");
    w_u32(f, static_cast<std::uint32_t>(clips_));
    if (std::fflush(f) != 0)
        fail("PhonemeMelCacheWriter::finalize", "flush after patch failed");
    finalized_ = true;
}

PhonemeMelCache read_phoneme_melcache(const std::string& path) {
    std::FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path.c_str(), "rb") != 0) f = nullptr;
#else
    f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) fail("read_phoneme_melcache", "cannot open '" + path + "'");

    PhonemeMelCache mc;
    try {
        const std::uint32_t magic = r_u32(f, "read_phoneme_melcache");
        if (magic != kMagicBPMC)
            fail("read_phoneme_melcache", "bad magic (not a BPMC file)");
        const std::uint32_t version = r_u32(f, "read_phoneme_melcache");
        if (version != kBPMCVersion)
            fail("read_phoneme_melcache",
                 "unsupported version " + std::to_string(version));
        mc.header.sample_rate = static_cast<int>(r_u32(f, "read_phoneme_melcache"));
        mc.header.n_fft       = static_cast<int>(r_u32(f, "read_phoneme_melcache"));
        mc.header.win_length  = static_cast<int>(r_u32(f, "read_phoneme_melcache"));
        mc.header.hop_length  = static_cast<int>(r_u32(f, "read_phoneme_melcache"));
        mc.header.n_mels      = static_cast<int>(r_u32(f, "read_phoneme_melcache"));
        mc.compression        = r_u32(f, "read_phoneme_melcache");
        if (mc.header.n_mels <= 0)
            fail("read_phoneme_melcache", "non-positive n_mels");
        mc.class_map = read_classmap(f);
        const std::uint32_t clip_count = r_u32(f, "read_phoneme_melcache");
        // Each clip stores at least n_frames (4B).
        std::uint64_t rem = remaining_file_bytes(f);
        if (static_cast<std::uint64_t>(clip_count) > rem / 4)
            fail("read_phoneme_melcache", "clip_count exceeds remaining file size");

        mc.clips.reserve(clip_count);
        for (std::uint32_t c = 0; c < clip_count; ++c) {
            PhonemeMelClip clip;
            if (rem < 4) fail("read_phoneme_melcache", "truncated n_frames");
            const std::int32_t n_frames = r_i32(f, "read_phoneme_melcache");
            rem -= 4;
            if (n_frames < 0)
                fail("read_phoneme_melcache", "negative n_frames");
            const std::uint64_t per_frame =
                static_cast<std::uint64_t>(mc.header.n_mels) * sizeof(float) + sizeof(int16_t);
            if (per_frame == 0 || static_cast<std::uint64_t>(n_frames) > rem / per_frame)
                fail("read_phoneme_melcache", "mel payload exceeds remaining file size");
            const std::size_t mel_n =
                static_cast<std::size_t>(mc.header.n_mels) *
                static_cast<std::size_t>(n_frames);
            clip.mel.resize(mel_n);
            if (mel_n &&
                std::fread(clip.mel.data(), sizeof(float), mel_n, f) != mel_n)
                fail("read_phoneme_melcache", "truncated mel payload");
            clip.labels.resize(static_cast<std::size_t>(n_frames));
            if (n_frames &&
                std::fread(clip.labels.data(), sizeof(int16_t),
                           static_cast<std::size_t>(n_frames), f) !=
                static_cast<std::size_t>(n_frames))
                fail("read_phoneme_melcache", "truncated label payload");
            rem -= static_cast<std::uint64_t>(n_frames) * per_frame;
            mc.clips.push_back(std::move(clip));
        }
    } catch (...) {
        std::fclose(f);
        throw;
    }
    std::fclose(f);
    return mc;
}

std::uint32_t peek_dataset_magic(const std::string& path) {
    std::FILE* f = nullptr;
#if defined(_MSC_VER)
    if (fopen_s(&f, path.c_str(), "rb") != 0) f = nullptr;
#else
    f = std::fopen(path.c_str(), "rb");
#endif
    if (!f) return 0;
    std::uint32_t magic = 0;
    if (std::fread(&magic, sizeof(magic), 1, f) != 1) magic = 0;
    std::fclose(f);
    return magic;
}

}  // namespace brosoundml
