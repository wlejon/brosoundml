// brosoundml_impact_reader eval and read (see impact_reader_train.cpp): the
// reader against the nearest-neighbour bank baseline on held-out drops, the
// misfit score on held-out drops and on sounds no drop makes, and the reader
// on audio files.

#include "impact_reader_eval.h"

#include <broaudio/ear/ear.h>
#include <broaudio/reference/impact.h>
#include <broaudio/reference/reader.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace impact_reader;

namespace {

const char* opt(int argc, char** argv, const char* name, const char* fallback) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    }
    return fallback;
}

const char* labelNameAt(int l) { return ref::labelName(readerLabels()[static_cast<size_t>(l)].bankLabel); }

void printTable(const char* title, const std::vector<LabelScore>& nn, const std::vector<LabelScore>& net, bool level) {
    std::printf("%s\n  %-14s %8s %8s %8s %8s %7s\n", title, "label", "NN rmse", "net rmse", "NN cov", "net cov", "rows");
    for (int l = 0; l < labelCount(); ++l) {
        if (readerLabels()[static_cast<size_t>(l)].needsLevel != level) continue;
        const LabelScore& a = nn[static_cast<size_t>(l)];
        const LabelScore& b = net[static_cast<size_t>(l)];
        std::printf("  %-14s %8.4f %8.4f %7.1f%% %7.1f%% %7d\n", labelNameAt(l), a.rmse, b.rmse, 100 * a.coverage,
                    100 * b.coverage, b.count);
    }
}

void printDeciles(const char* title, std::vector<float> v) {
    std::sort(v.begin(), v.end());
    std::printf("%s misfit percentile deciles:", title);
    for (int q = 1; q < 10; ++q) std::printf(" %.0f", v[static_cast<size_t>(q * (v.size() - 1) / 10)]);
    int high = 0;
    for (float x : v) high += x >= 99.0f;
    std::printf("  (>= 99: %.1f%%)\n", 100.0 * high / static_cast<double>(v.size()));
}

ref::ImpactFeatures featuresOf(const std::vector<float>& pcm, int rate) {
    return ref::impactFeatures(pcm.data(), pcm.size(), rate);
}

// Sounds to check the misfit against: drops, drops heard through listening
// chains, drops with a bounce or clipped, and things no drop makes.
void probes(const ref::ImpactReader& r) {
    std::vector<std::pair<std::string, std::vector<float>>> clips;
    const int rate = 48000;
    ref::BankPrior prior;
    std::vector<std::pair<std::string, std::vector<float>>> heard;
    for (int i = 0; i < 4; ++i) {
        ref::SphereDrop d;
        float labels[ref::kLabelCount];
        ref::ImpactReference out;
        if (!ref::drawDrop(prior, 99991, i, d, labels) || !ref::sphereDrop(d, out)) continue;
        clips.push_back({"drop " + std::to_string(i), out.pressure});
        const ref::HeardChain chain = ref::drawChain(ref::ChainPrior{}, 99991, i);
        std::vector<float> pcm = ref::hear(chain, out.pressure.data(), out.pressure.size(), out.sampleRate);
        if (chain.outputRate != rate) {
            broaudio::ear::Clip c;
            c.samples = std::move(pcm);
            c.sampleRate = chain.outputRate;
            pcm = broaudio::ear::resampled(c, rate).samples;
        }
        heard.push_back({"drop " + std::to_string(i) + " heard through a chain", std::move(pcm)});
        std::vector<float> two = out.pressure;
        two.resize(two.size() + rate / 4, 0.0f);
        const size_t lag = static_cast<size_t>(0.12 * rate);
        for (size_t k = 0; k < out.pressure.size(); ++k) two[k + lag] += 0.6f * out.pressure[k];
        clips.push_back({"drop " + std::to_string(i) + " + a bounce 120 ms later", two});
        std::vector<float> clipped = out.pressure;
        float peak = 0;
        for (float s : clipped) peak = std::max(peak, std::fabs(s));
        for (float& s : clipped) s = std::clamp(s, -0.05f * peak, 0.05f * peak);
        clips.push_back({"drop " + std::to_string(i) + " hard-clipped 26 dB", clipped});
    }
    for (auto& h : heard) clips.push_back(std::move(h));
    std::mt19937_64 g(5);
    std::normal_distribution<float> n(0.0f, 0.1f);
    std::vector<float> noise(static_cast<size_t>(0.4 * rate));
    for (float& s : noise) s = n(g);
    clips.push_back({"white noise 0.4 s", noise});
    for (double hz : {220.0, 1000.0, 5000.0}) {
        std::vector<float> tone(static_cast<size_t>(0.5 * rate));
        for (size_t k = 0; k < tone.size(); ++k) tone[k] = 0.1f * static_cast<float>(std::sin(2 * 3.141592653589793 * hz * static_cast<double>(k) / rate));
        clips.push_back({"steady tone " + std::to_string(static_cast<int>(hz)) + " Hz", tone});
    }
    std::vector<float> burst(static_cast<size_t>(0.5 * rate), 0.0f);
    for (size_t k = 0; k < burst.size(); ++k) {
        burst[k] = n(g) * static_cast<float>(std::exp(-static_cast<double>(k) / (0.05 * rate)));
    }
    clips.push_back({"noise burst, 50 ms decay", burst});
    std::printf("misfit on probes:\n");
    for (const auto& [name, pcm] : clips) {
        const ref::ImpactReading rd = ref::readImpact(r, featuresOf(pcm, rate), false);
        std::printf("  %-36s %5.1f\n", name.c_str(), rd.misfitPercentile);
    }
}

} // namespace

int cmdEval(int argc, char** argv) {
    if (argc < 5) return 2;
    std::string err;
    ref::ImpactReader r;
    Dataset bank, held;
    if (!ref::loadImpactReader(argv[2], r, &err) || !loadDataset(argv[3], bank, &err) || !loadDataset(argv[4], held, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int queries = std::atoi(opt(argc, argv, "--queries", "10000"));
    const int k = std::atoi(opt(argc, argv, "--k", "10"));
    const double lw = std::atof(opt(argc, argv, "--level-weight", "1"));
    const int threads = std::atoi(opt(argc, argv, "--threads", "8"));
    const Dataset report = sliceDataset(held, held.n / 2, std::min(held.n, held.n / 2 + queries));
    std::printf("reader %s; nearest-neighbour bank %d drops (k %d, level weight %g); %d held-out report drops\n",
                argv[2], bank.n, k, lw, report.n);
    const auto t0 = std::chrono::steady_clock::now();

    const std::vector<char> none(static_cast<size_t>(report.n), 0), all(static_cast<size_t>(report.n), 1);
    AugmentConfig aug;
    aug.levelTrustedShare = 1.0;  // every row gets its level error; the untrusted passes ignore the level
    std::vector<char> augTrusted;
    const Dataset game = augmentDataset(report, aug, 11, augTrusted, threads);

    for (int pass = 0; pass < 2; ++pass) {
        const Dataset& q = pass == 0 ? report : game;
        const char* name = pass == 0 ? "clean held-out drops" : "held-out drops perturbed as game audio";
        const Estimates nn0 = predictNearest(bank, q, k, 0, threads);
        const Estimates net0 = predictReader(r, q, none, threads);
        printTable((std::string(name) + ", level not trusted").c_str(), score(nn0, q), score(net0, q), false);
        const Estimates nn1 = predictNearest(bank, q, k, lw, threads);
        const Estimates net1 = predictReader(r, q, all, threads);
        printTable((std::string(name) + ", level trusted").c_str(), score(nn1, q), score(net1, q), true);
        printTable((std::string(name) + ", level trusted, the other labels").c_str(), score(nn1, q), score(net1, q),
                   false);
        printDeciles(name, net0.misfit);
        std::fflush(stdout);
    }
    if (const char* heardPath = opt(argc, argv, "--heard", nullptr)) {
        // Drops heard through listening chains: their level is never trusted.
        Dataset heard;
        if (!loadDataset(heardPath, heard, &err)) {
            std::fprintf(stderr, "%s\n", err.c_str());
            return 1;
        }
        const Dataset q = sliceDataset(heard, heard.n / 2, std::min(heard.n, heard.n / 2 + queries));
        const std::vector<char> untrusted(static_cast<size_t>(q.n), 0);
        const Estimates nn = predictNearest(bank, q, k, 0, threads);
        const Estimates net = predictReader(r, q, untrusted, threads);
        printTable(("held-out drops heard through listening chains (" + std::to_string(q.n) + "), level not trusted").c_str(),
                   score(nn, q), score(net, q), false);
        printDeciles("held-out heard drops", net.misfit);
        std::fflush(stdout);
    }
    probes(r);
    std::printf("eval took %.0f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return 0;
}

int cmdRead(int argc, char** argv) {
    std::string err;
    ref::ImpactReader r;
    if (!ref::loadImpactReader(argv[2], r, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    bool trusted = false;
    for (int i = 3; i < argc; ++i) trusted = trusted || !std::strcmp(argv[i], "--level-trusted");
    for (int i = 3; i < argc; ++i) {
        if (argv[i][0] == '-') continue;
        broaudio::ear::Clip c;
        if (!broaudio::ear::loadClip(argv[i], c, &err)) {
            std::printf("%s: %s\n", argv[i], err.c_str());
            continue;
        }
        const ref::ImpactReading rd = ref::readImpact(r, featuresOf(c.samples, c.sampleRate), trusted);
        std::printf("%s\n%s  (misfit parts: embedding %.1f, input residual %.1f)\n", argv[i], rd.text.c_str(),
                    ref::tablePercentile(r.misfitTable, rd.embedDistance), ref::tablePercentile(r.inputTable, rd.inputResidual));
    }
    return 0;
}
