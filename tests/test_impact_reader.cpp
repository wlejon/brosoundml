// The impact reader trainer's pieces (tools/impact_reader_*): the Gaussian
// NLL gradient against finite differences; the network's backward pass
// against finite differences of its forward; the exported layers and the
// input standardisation giving broaudio's plain-C++ reader the same numbers;
// and each feature-space perturbation (noise floor, spectral tilt, a later
// onset) against the same perturbation done to a simulated drop's audio and
// measured with impactFeatures(); a clean and a heard bank split together,
// a heard row's level never trusted. No weights or banks needed.

#include "impact_reader_data.h"
#include "impact_reader_net.h"

#include <broaudio/reference/impact.h>
#include <broaudio/reference/reader.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

using namespace impact_reader;

static int failures = 0;
#define CHECK(cond, msg)                                    \
    do {                                                    \
        if (!(cond)) {                                      \
            std::fprintf(stderr, "FAIL: %s\n", (msg));      \
            ++failures;                                     \
        }                                                   \
    } while (0)

namespace {

void fft(std::vector<std::complex<double>>& a, bool inverse) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = 2 * 3.141592653589793 / static_cast<double>(len) * (inverse ? 1 : -1);
        const std::complex<double> wl(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> w(1);
            for (size_t k = 0; k < len / 2; ++k) {
                const auto u = a[i + k], v = a[i + k + len / 2] * w;
                a[i + k] = u + v;
                a[i + k + len / 2] = u - v;
                w *= wl;
            }
        }
    }
    if (inverse) {
        for (auto& x : a) x /= static_cast<double>(n);
    }
}

// RMS difference over the cells either grid holds above -60 dB.
double gridRms(const std::vector<float>& a, const float* b) {
    double s = 0;
    int n = 0;
    for (int c = 0; c < kCells; ++c) {
        if (a[static_cast<size_t>(c)] < -60 && b[c] < -60) continue;
        const double d = a[static_cast<size_t>(c)] - b[c];
        s += d * d;
        ++n;
    }
    return n ? std::sqrt(s / n) : 0;
}

void testNllGradient() {
    const int B = 3, L = labelCount();
    std::mt19937_64 g(3);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<float> out(static_cast<size_t>(B) * 2 * L), y(static_cast<size_t>(B) * L), d(out.size()), tmp(out.size());
    std::vector<char> mask(y.size(), 1);
    for (float& v : out) v = 0.5f * n(g);
    for (float& v : y) v = n(g);
    mask[1] = 0;
    int counted = 0;
    for (char m : mask) counted += m;
    gaussianNll(out.data(), y.data(), mask.data(), B, L, 0, false, d.data());
    double worst = 0;
    for (size_t k = 0; k < out.size(); ++k) {
        const float h = 1e-3f, keep = out[k];
        out[k] = keep + h;
        const double up = gaussianNll(out.data(), y.data(), mask.data(), B, L, 0, false, tmp.data());
        out[k] = keep - h;
        const double dn = gaussianNll(out.data(), y.data(), mask.data(), B, L, 0, false, tmp.data());
        out[k] = keep;
        // gaussianNll averages over the counted entries; dOut is per batch row.
        const double fd = (up - dn) / (2 * h) * counted / B;
        worst = std::max(worst, std::fabs(fd - d[k]));
    }
    std::printf("nll gradient: worst finite-difference error %.2e\n", worst);
    CHECK(worst < 2e-3, "nll gradient matches finite differences");
}

void testNetGradientAndExport() {
    NetConfig cfg;
    cfg.hidden = {16, 8};
    cfg.seed = 9;
    Net net(cfg, bt::Device::CPU);
    const int B = 4, L = labelCount();
    std::mt19937_64 g(4);
    std::normal_distribution<float> n(0.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(B) * kInputs), y(static_cast<size_t>(B) * L);
    std::vector<char> mask(y.size(), 1);
    for (float& v : x) v = n(g);
    for (float& v : y) v = n(g);
    const auto p0 = net.parameters();
    net.trainStep(x.data(), y.data(), mask.data(), B, 0.0f, 0, false);  // lr 0: gradients only
    const auto grads = net.gradients();
    auto loss = [&](const std::vector<std::vector<float>>& p) {
        net.setParameters(p);
        std::vector<float> out, d(static_cast<size_t>(B) * 2 * L);
        net.forward(x.data(), B, out);
        return gaussianNll(out.data(), y.data(), mask.data(), B, L, 0, false, d.data()) * L;  // = sum / B
    };
    double worst = 0, scale = 0;
    std::mt19937_64 pick(5);
    for (size_t t = 0; t < p0.size(); ++t) {
        for (int trial = 0; trial < 6; ++trial) {
            const size_t k = std::uniform_int_distribution<size_t>(0, p0[t].size() - 1)(pick);
            auto p = p0;
            const float h = 1e-2f;
            p[t][k] = p0[t][k] + h;
            const double up = loss(p);
            p[t][k] = p0[t][k] - h;
            const double dn = loss(p);
            const double fd = (up - dn) / (2 * h);
            worst = std::max(worst, std::fabs(fd - grads[t][k]));
            scale = std::max(scale, std::fabs(fd));
        }
    }
    std::printf("network gradient: worst error %.2e (largest gradient %.2e)\n", worst, scale);
    CHECK(worst < 2e-2 * std::max(scale, 1e-3), "network backward matches finite differences");

    // The exported layers through broaudio's forward pass.
    net.setParameters(p0);
    broaudio::reference::ImpactReader r;
    net.exportTo(r);
    std::vector<float> out, embed;
    net.forward(x.data(), B, out, &embed);
    double diff = 0;
    for (int i = 0; i < B; ++i) {
        std::vector<float> o(static_cast<size_t>(2 * L)), e(8);
        broaudio::reference::readerForward(r, x.data() + static_cast<size_t>(i) * kInputs, o.data(), e.data());
        for (int k = 0; k < 2 * L; ++k) diff = std::max(diff, static_cast<double>(std::fabs(o[static_cast<size_t>(k)] - out[static_cast<size_t>(i) * 2 * L + k])));
        for (int k = 0; k < 8; ++k) diff = std::max(diff, static_cast<double>(std::fabs(e[static_cast<size_t>(k)] - embed[static_cast<size_t>(i) * 8 + k])));
    }
    std::printf("exported forward: worst difference %.2e\n", diff);
    CHECK(diff < 1e-4, "broaudio's forward pass reproduces the trained network");

    // The trainer's input standardisation is the reader's.
    Dataset d;
    d.n = 2;
    d.grid.resize(2 * kCells);
    for (float& v : d.grid) v = -80.0f * std::uniform_real_distribution<float>(0, 1)(g);
    d.level = {-20.0f, 3.0f};
    const InputNorm in = inputNorm(d);
    r.inputMean = in.mean;
    r.inputSd = in.sd;
    broaudio::reference::ImpactFeatures f;
    f.grid.assign(d.grid.begin(), d.grid.begin() + kCells);
    f.levelDb = d.level[0];
    f.ok = true;
    for (bool trusted : {false, true}) {
        std::vector<float> a(kInputs), b(kInputs);
        makeInput(in, d.grid.data(), d.level[0], trusted, a.data());
        broaudio::reference::readerInput(r, f, trusted, b.data());
        double m = 0;
        for (int k = 0; k < kInputs; ++k) m = std::max(m, static_cast<double>(std::fabs(a[static_cast<size_t>(k)] - b[static_cast<size_t>(k)])));
        CHECK(m < 1e-5, "makeInput matches broaudio's readerInput");
    }
}

// Feature-space against audio-domain perturbation, as dB rms over the cells:
// {perturbed in feature space, left unperturbed}, each against the features
// of the perturbed audio.
struct Match {
    double noise[2], tilt[2], early[2], late[2];
};

Match matchPerturbations(const std::vector<float>& clean, int rate) {
    namespace ref = broaudio::reference;
    Match out{};
    const ref::ImpactFeatures f0 = ref::impactFeatures(clean.data(), clean.size(), rate);
    CHECK(f0.ok, "the drop has features");

    // Noise floor. The grid's largest cell in absolute terms, from the level.
    {
        double sum = 0;
        for (float v : f0.grid) sum += std::pow(10.0, v / 10.0);
        const double maxDb = f0.levelDb - 10 * std::log10(sum);
        const double sigma = std::pow(10.0, (maxDb - 50) / 20) * std::sqrt(rate / 2.0 / 1000.0 / 0.01);  // -50 dB per unit cell
        std::mt19937_64 g(8);
        std::normal_distribution<double> n(0.0, sigma);
        std::vector<float> noisy = clean;
        for (float& s : noisy) s += static_cast<float>(n(g));
        const ref::ImpactFeatures fa = ref::impactFeatures(noisy.data(), noisy.size(), rate);
        std::vector<float> grid = f0.grid;
        noiseGrid(grid.data(), -50.0);
        out.noise[0] = gridRms(fa.grid, grid.data());
        out.noise[1] = gridRms(fa.grid, f0.grid.data());
    }
    // Spectral tilt, +3 dB per octave about 1 kHz (flat outside the grid's
    // bands), as a causal minimum-phase filter (from the folded cepstrum of
    // its log magnitude) so it moves no energy ahead of the onset.
    {
        size_t n = 1;
        while (n < 2 * clean.size()) n <<= 1;
        std::vector<std::complex<double>> c(n);
        for (size_t k = 0; k < n; ++k) {
            const size_t m = std::min(k, n - k);
            const double hz = std::clamp(static_cast<double>(m) * rate / static_cast<double>(n), 70.0, 15500.0);
            c[k] = 3.0 * std::log2(hz / 1000.0) / 20.0 * std::log(10.0);  // ln |H|
        }
        fft(c, true);
        for (size_t k = 1; k < n / 2; ++k) {
            c[k] *= 2.0;
            c[n - k] = 0;
        }
        fft(c, false);
        std::vector<std::complex<double>> a(n);
        for (size_t i = 0; i < clean.size(); ++i) a[i] = clean[i];
        fft(a, false);
        for (size_t k = 0; k < n; ++k) a[k] *= std::exp(c[k]);
        fft(a, true);
        std::vector<float> tilted(clean.size());
        for (size_t i = 0; i < tilted.size(); ++i) tilted[i] = static_cast<float>(a[i].real());
        const ref::ImpactFeatures fa = ref::impactFeatures(tilted.data(), tilted.size(), rate);
        std::vector<float> grid = f0.grid;
        tiltGrid(grid.data(), 3.0);
        out.tilt[0] = gridRms(fa.grid, grid.data());
        out.tilt[1] = gridRms(fa.grid, f0.grid.data());
    }
    // A later onset: the first 0.5 ms of the impact gated away, as a soft attack would read.
    {
        float peak = 0;
        for (float s : clean) peak = std::max(peak, std::fabs(s));
        size_t onset = 0;
        while (onset < clean.size() && std::fabs(clean[onset]) < 0.01f * peak) ++onset;
        const size_t gate = onset + static_cast<size_t>(0.0005 * rate);
        std::vector<float> late = clean;
        for (size_t i = 0; i < gate && i < late.size(); ++i) late[i] = 0;
        size_t onset2 = gate;
        while (onset2 < late.size() && std::fabs(late[onset2]) < 0.01f * peak) ++onset2;
        const double shiftMs = 1e3 * static_cast<double>(onset2 - onset) / rate;
        const ref::ImpactFeatures fa = ref::impactFeatures(late.data(), late.size(), rate);
        std::vector<float> grid = f0.grid;
        shiftOnsetGrid(grid.data(), shiftMs);
        out.late[0] = gridRms(fa.grid, grid.data());
        out.late[1] = gridRms(fa.grid, f0.grid.data());
    }
    // An earlier onset: a one-sample blip at 2% of the peak 1 ms ahead of the
    // impact, which the onset detector takes for the start.
    {
        float peak = 0;
        for (float s : clean) peak = std::max(peak, std::fabs(s));
        size_t onset = 0;
        while (onset < clean.size() && std::fabs(clean[onset]) < 0.01f * peak) ++onset;
        const size_t lead = static_cast<size_t>(0.001 * rate);
        std::vector<float> early(lead, 0.0f);
        early.insert(early.end(), clean.begin(), clean.end());
        early[onset] = 0.02f * peak;
        const ref::ImpactFeatures fa = ref::impactFeatures(early.data(), early.size(), rate);
        std::vector<float> grid = f0.grid;
        shiftOnsetGrid(grid.data(), -1.0);
        out.early[0] = gridRms(fa.grid, grid.data());
        out.early[1] = gridRms(fa.grid, f0.grid.data());
    }
    return out;
}

// On a click (the contact's broadband pulse, little ringing) and on a ringing
// drop. The tilt is only checked on the click: a ringing drop's grid is one
// mode leaking across the bands through the short frames, which a filter
// scales as a whole (renormalised away) rather than band by band.
void testAugmentationAgainstAudio() {
    namespace ref = broaudio::reference;
    ref::BankPrior prior;
    for (int kind = 0; kind < 2; ++kind) {
        ref::ImpactReference r;
        bool found = false;
        for (int i = 0; i < 400 && !found; ++i) {
            ref::SphereDrop d;
            float labels[ref::kLabelCount];
            if (!ref::drawDrop(prior, 77, i, d, labels) || !ref::sphereDrop(d, r)) continue;
            const double ring = 1.0 - r.rigidEnergyShare;
            found = kind == 0 ? ring < 0.02 : ring > 0.5;
        }
        CHECK(found, kind == 0 ? "a click-like drop simulates" : "a ringing drop simulates");
        if (!found) continue;
        const Match m = matchPerturbations(r.pressure, r.sampleRate);
        const char* name = kind == 0 ? "click" : "ringing";
        std::printf("%-7s noise %.2f (unperturbed %.2f)  tilt %.2f (%.2f)  onset 1 ms early %.2f (%.2f)  "
                    "0.5 ms late %.2f (%.2f) dB rms\n",
                    name, m.noise[0], m.noise[1], m.tilt[0], m.tilt[1], m.early[0], m.early[1], m.late[0], m.late[1]);
        CHECK(m.noise[0] < 0.5 * m.noise[1], "noiseGrid tracks noise added to the audio");
        CHECK(m.early[0] < 0.5 * m.early[1], "shiftOnsetGrid tracks an earlier onset");
        if (kind == 0) CHECK(m.tilt[0] < 0.5 * m.tilt[1], "tiltGrid tracks a tilted click");
        // Gating a click's first half millisecond takes the click itself, so the late onset is checked on the ring.
        if (kind == 1) CHECK(m.late[0] < m.late[1], "shiftOnsetGrid moves the grid toward a later onset's");
    }
}

// A clean bank and its heard bank split together: the same share of each, the
// heard flag kept, and a heard row's level never trusted (nor counted in the
// level's standardisation).
void testHeardSplit() {
    const int L = labelCount();
    auto make = [&](int n, bool heard, float level) {
        Dataset d;
        d.n = n;
        d.grid.assign(static_cast<size_t>(n) * kCells, -40.0f);
        d.level.assign(static_cast<size_t>(n), level);
        d.labels.assign(static_cast<size_t>(n) * L, 0.0f);
        d.valid.assign(static_cast<size_t>(n) * L, 1);
        d.heard.assign(static_cast<size_t>(n), heard ? 1 : 0);
        return d;
    };
    const std::vector<Dataset> parts = {make(20, false, 10.0f), make(60, true, -50.0f)};
    const Dataset head = shareOf(parts, 0, 0.75), tail = shareOf(parts, 0.75, 1);
    CHECK(head.n == 15 + 45 && tail.n == 5 + 15, "shareOf takes the same share of each bank");
    CHECK(!head.heard[14] && head.heard[15] && tail.heard[19], "shareOf keeps the heard flag");
    CHECK(levelUsable(head, 0, true) && !levelUsable(head, 15, true) && !levelUsable(head, 0, false),
          "a heard row's level is never trusted");
    CHECK(std::fabs(inputNorm(head).mean[kCells] - 10.0f) < 1e-4, "the level's standardisation skips heard rows");
    CHECK(strideRows(head, 6).n == 6 && strideRows(head, 6).heard[0] == 0 && strideRows(head, 6).heard[5] == 1,
          "strideRows spreads over every bank");
}

} // namespace

int main() {
    bt::init();
    testNllGradient();
    testNetGradientAndExport();
    testAugmentationAgainstAudio();
    testHeardSplit();
    bt::shutdown();
    if (failures) {
        std::fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    std::printf("ok\n");
    return 0;
}
