// Yue2Stream: saves, in-memory song/take snapshots, live energy ramp, and
// targeted skip promotion. See yue2_stream.h / yue2_stream_impl.h.

#include "yue2_stream_impl.h"

#include <algorithm>
#include <cmath>
#include <exception>

namespace brosoundml {

using namespace yue2;

std::shared_ptr<const Yue2StreamTake> Yue2Stream::Impl::make_take(const Song& s, int frames) const {
    auto t = std::make_shared<Yue2StreamTake>();
    t->plan = s.plan;
    t->params = s.req.params;
    const int D = Yue2::kLatentDim;
    const int lat = std::min(s.lat_valid, static_cast<int>(s.lat.size() / D));
    const int n = std::max(0, std::min({frames, static_cast<int>(s.codec.size()), lat}));
    t->semantic.assign(s.codec.begin(), s.codec.begin() + n);
    t->latents.assign(s.lat.begin(), s.lat.begin() + static_cast<std::size_t>(n) * D);
    t->energy.resize(n);
    for (int f = 0; f < n; ++f) t->energy[f] = f < static_cast<int>(s.off.size()) ? s.off[f] : s.off_tail;
    return t;
}

void Yue2Stream::Impl::save_song(int index, const std::string& path, int bits) {
    Yue2StreamEvent e{Yue2StreamEvent::Kind::Saved};
    e.song = index;
    e.value = -1;
    const std::vector<float>* L = nullptr;
    const std::vector<float>* Rc = nullptr;
    std::size_t n = 0;
    bool whole = false;
    for (auto& sp : songs) {
        const Song& s = *sp;
        if (s.index != index || s.dropped || s.failed) continue;
        e.tag = s.req.tag;
        // What is decoded under the current latents, to its length once known.
        n = std::min<std::size_t>(s.L.size(), static_cast<std::size_t>(s.dec_frame) * R);
        if (s.length() >= 0) n = std::min<std::size_t>(n, static_cast<std::size_t>(s.length()));
        whole = s.limit < 0 && s.built();
        L = &s.L;
        Rc = &s.R;
        e.take = make_take(s, static_cast<int>((n + R - 1) / R));
    }
    for (const auto& p : played)
        if (p.index == index) {
            e.tag = p.tag;
            n = p.L.size();
            whole = true;   // as it played (a preview ends at its preview)
            L = &p.L;
            Rc = &p.R;
            e.take = p.take;
        }
    if (!L) {
        e.text = "song " + std::to_string(index) + " is not held (played too long ago, dropped, or unknown)";
    } else if (n == 0) {
        e.text = "song " + std::to_string(index) + " has no audio yet";
    } else {
        StereoAudio a;
        a.frames = static_cast<int>(n);
        a.samples.resize(2 * n);
        std::copy_n(L->begin(), n, a.samples.begin());
        std::copy_n(Rc->begin(), n, a.samples.begin() + static_cast<std::ptrdiff_t>(n));
        try {
            a.write_wav(path, bits);
            e.text = path;
            e.frames = a.frames;
            e.seconds = double(n) / 48000.0;
            e.value = whole ? 1 : 0;
        } catch (const std::exception& ex) {
            e.text = ex.what();
        }
    }
    event(e);
}

bool Yue2Stream::Impl::step_saves() {
    for (auto it = save_pending.begin(); it != save_pending.end(); ++it) {
        const int index = it->index;
        Song* s = nullptr;
        for (auto& sp : songs)
            if (sp->index == index) s = sp.get();
        if (s && !s->dropped && !s->failed) {
            if (!s->complete()) continue;   // still building: its build completes it
            if (s->dec_frame < s->frames()) {
                if (decode_tile(*s, 100, true)) return true;
                continue;                   // cut by a skip: written once it has played
            }
        }
        // Complete and decoded, played (its audio held), or gone: write what there is.
        const std::string path = it->path;
        const int bits = it->bits;
        save_pending.erase(it);
        save_song(index, path, bits);
        return true;
    }
    return false;
}

void Yue2Stream::Impl::apply_live_energy(float energy) {
    Yue2Knobs k = knobs;
    k.energy = energy;
    k = Yue2Knobs::clamp(k, opt.directions);
    const float prev = knobs.energy;
    knobs.energy = k.energy;
    // Update the currently playing song from the emit frontier onward with a
    // 0.5 s (12-frame) ramp; decode_tile() re-decodes with a 20 ms crossfade.
    if (Song* p = playing(); p && !p->dropped && !p->failed && p->planned) {
        const int ef = std::max(0, emitted_frame(*p));
        constexpr int kRamp = 12;
        const float from = ef > 0 && ef - 1 < static_cast<int>(p->off.size()) ? p->off[ef - 1] : p->off_tail;
        const int need = std::max<int>(static_cast<int>(p->off.size()), std::max(p->lat_extent, ef + kRamp));
        {
            std::lock_guard<std::mutex> lk(data_mu);
            if (static_cast<int>(p->off.size()) < need) p->off.resize(need, p->off_tail);
            for (int f = ef; f < need; ++f) {
                const int into = f - ef;
                const float w = into >= kRamp - 1 ? 1.0f : static_cast<float>(into + 1) / static_cast<float>(kRamp);
                p->off[f] = from + (k.energy - from) * w;
            }
            p->off_tail = k.energy;
        }
        invalidate_audio(*p, ef);
    }
    // Also update any unplanned queued song that did not specify per-song knobs.
    for (auto& sp : songs) {
        Song& s = *sp;
        if (!s.planned && !s.req.knobs.has_value()) s.off_tail = k.energy;
    }
    if (k.energy != prev) {
        Yue2StreamEvent e{Yue2StreamEvent::Kind::Knobs};
        e.text = "energy";
        e.sample = emitted;
        event(e);
    }
}

bool Yue2Stream::Impl::promote_for_skip(int target) {
    if (target < 0) return true;
    Song* p = playing();
    if (!p) return false;
    if (p->index == target) return false;   // already playing
    std::size_t p_pos = songs.size(), t_pos = songs.size();
    for (std::size_t i = 0; i < songs.size(); ++i) {
        if (songs[i].get() == p) p_pos = i;
        if (songs[i]->index == target && !songs[i]->dropped && !songs[i]->failed) t_pos = i;
    }
    if (p_pos >= songs.size() || t_pos >= songs.size() || t_pos <= p_pos) return false;
    if (on_air(*songs[t_pos])) return false;
    if (t_pos != p_pos + 1) {
        std::lock_guard<std::mutex> lk(data_mu);
        auto item = std::move(songs[t_pos]);
        songs.erase(songs.begin() + static_cast<std::ptrdiff_t>(t_pos));
        songs.insert(songs.begin() + static_cast<std::ptrdiff_t>(p_pos + 1), std::move(item));
    }
    unplace_after(p);
    return true;
}

std::optional<StereoAudio> Yue2Stream::Impl::get_song_audio(int index) const {
    std::lock_guard<std::mutex> lk(data_mu);
    for (const auto& sp : songs) {
        const Song& s = *sp;
        if (s.index != index || s.dropped || s.failed) continue;
        std::size_t n = std::min<std::size_t>(s.L.size(), static_cast<std::size_t>(s.dec_frame) * R);
        if (s.length() >= 0) n = std::min<std::size_t>(n, static_cast<std::size_t>(s.length()));
        if (n == 0) return std::nullopt;
        StereoAudio a;
        a.frames = static_cast<int>(n);
        a.channels = 2;
        a.sample_rate = 48000;
        a.samples.resize(2 * n);
        std::copy_n(s.L.begin(), n, a.samples.begin());
        std::copy_n(s.R.begin(), n, a.samples.begin() + static_cast<std::ptrdiff_t>(n));
        return a;
    }
    for (const auto& p : played) {
        if (p.index != index) continue;
        const std::size_t n = p.L.size();
        if (n == 0) return std::nullopt;
        StereoAudio a;
        a.frames = static_cast<int>(n);
        a.channels = 2;
        a.sample_rate = 48000;
        a.samples.resize(2 * n);
        std::copy_n(p.L.begin(), n, a.samples.begin());
        std::copy_n(p.R.begin(), n, a.samples.begin() + static_cast<std::ptrdiff_t>(n));
        return a;
    }
    return std::nullopt;
}

std::shared_ptr<const Yue2StreamTake> Yue2Stream::Impl::get_song_take(int index) const {
    std::lock_guard<std::mutex> lk(data_mu);
    for (const auto& sp : songs) {
        const Song& s = *sp;
        if (s.index != index || s.dropped || s.failed || !s.planned) continue;
        const int frames = s.frames() >= 0 ? s.frames() : s.lat_valid;
        return make_take(s, frames);
    }
    for (const auto& p : played) {
        if (p.index == index) return p.take;
    }
    return nullptr;
}

}  // namespace brosoundml
