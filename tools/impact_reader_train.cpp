// brosoundml_impact_reader: trains, evaluates and runs broaudio's impact
// reader (broaudio/reference/reader.h), a small network that reads an impact
// sound's features as the physics of the sphere drop that would have made it,
// with a spread per quantity and a misfit score.
//
//   brosoundml_impact_reader stats <bank>
//   brosoundml_impact_reader train <train.bank> <heldout.bank> <out.reader>
//       [--hidden 256,256,128] [--epochs 40] [--batch 512] [--lr 1e-3] [--beta 0.5]
//       [--warmup-epochs 2] [--val-share 0.05] [--clean-share 0.5] [--seed 1] [--threads 8] [--half]
//       [--device auto] [--components 48] [--shrink 0.01]
//   brosoundml_impact_reader calibrate <reader> <train.bank> <heldout.bank> [--threads 8] [--components 48]
//       [--shrink 0.01]
//   brosoundml_impact_reader eval <reader> <train.bank> <heldout.bank> [--queries 10000] [--k 10]
//       [--level-weight 1] [--threads 8] [--heard <heldout_heard.bank>]
//   brosoundml_impact_reader read <reader> <clip>... [--level-trusted]
//
// --components and --shrink set how the misfit is fitted: the input principal
// components kept, and how far the embedding covariance is shrunk toward a
// scaled identity. read prints each clip's two misfit parts as well.
//
// Banks come from broaudio_reference_bank generate; where a bank is named, a
// comma-separated list may be given instead (a clean bank and the heard bank
// generate --heard wrote beside it). train holds out the last --val-share
// rows of each training bank to pick the best epoch, and uses the first half
// of each held-out bank to calibrate the intervals and the misfit table; eval
// reports on the second halves only, clean and heard banks apart. With heard
// banks, each epoch repeats the clean rows (each time perturbed afresh) so
// they make up about --clean-share of it.

#include "impact_reader_eval.h"
#include "impact_reader_net.h"
#include "tool_device.h"

#include <broaudio/ear/ear.h>
#include <broaudio/reference/reader.h>
#include <brotensor/runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using namespace impact_reader;

namespace {

const char* opt(int argc, char** argv, const char* name, const char* fallback) {
    for (int i = 2; i + 1 < argc; ++i) {
        if (!std::strcmp(argv[i], name)) return argv[i + 1];
    }
    return fallback;
}

bool flag(int argc, char** argv, const char* name) {
    for (int i = 2; i < argc; ++i) {
        if (!std::strcmp(argv[i], name)) return true;
    }
    return false;
}

std::vector<std::string> positional(int argc, char** argv) {
    static const char* const kFlags[] = {"--half", "--level-trusted"};
    std::vector<std::string> out;
    for (int i = 2; i < argc; ++i) {
        if (argv[i][0] == '-' && argv[i][1] == '-') {
            bool bare = false;
            for (const char* f : kFlags) bare = bare || !std::strcmp(argv[i], f);
            if (!bare) ++i;
            continue;
        }
        out.push_back(argv[i]);
    }
    return out;
}

double seconds(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

const char* labelNameAt(int l) { return ref::labelName(readerLabels()[static_cast<size_t>(l)].bankLabel); }

int usage() {
    std::fprintf(stderr,
                 "usage:\n"
                 "  brosoundml_impact_reader stats <bank>\n"
                 "  brosoundml_impact_reader train <train.bank> <heldout.bank> <out.reader> [--hidden 256,256,128]\n"
                 "      [--epochs 40] [--batch 512] [--lr 1e-3] [--beta 0.5] [--warmup-epochs 2] [--val-share 0.05]\n"
                 "      [--clean-share 0.5] [--seed 1] [--threads 8] [--half] [--device %s]\n"
                 "      [--components 48] [--shrink 0.01]\n"
                 "  brosoundml_impact_reader calibrate <reader> <train.bank> <heldout.bank> [--threads 8]\n"
                 "      [--components 48] [--shrink 0.01]\n"
                 "  brosoundml_impact_reader eval <reader> <train.bank> <heldout.bank> [--queries 10000] [--k 10]\n"
                 "      [--level-weight 1] [--threads 8] [--heard <heldout_heard.bank>]\n"
                 "  brosoundml_impact_reader read <reader> <clip>... [--level-trusted]\n"
                 "  (a bank given for training or calibration may be a comma-separated list)\n",
                 brosoundml_tool::kDeviceChoices);
    return 2;
}

int cmdStats(const std::string& path) {
    Dataset d;
    std::string err;
    if (!loadDataset(path, d, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const int L = labelCount();
    std::printf("%d drops\n", d.n);
    for (int l = 0; l < L; ++l) {
        std::vector<float> v;
        for (int i = 0; i < d.n; ++i) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            if (d.valid[k]) v.push_back(d.labels[k]);
        }
        std::sort(v.begin(), v.end());
        if (v.empty()) continue;
        auto q = [&](double p) { return v[static_cast<size_t>(p * static_cast<double>(v.size() - 1))]; };
        int lo = 0, hi = 0;
        for (float x : v) {
            lo += x <= v.front() + 1e-6f;
            hi += x >= v.back() - 1e-6f;
        }
        std::printf("  %-14s valid %6zu  min %8.3f  p10 %8.3f  p50 %8.3f  p90 %8.3f  max %8.3f  (at min %d, at max %d)\n",
                    labelNameAt(l), v.size(), v.front(), q(0.1), q(0.5), q(0.9), v.back(), lo, hi);
    }
    std::vector<float> lv(d.level);
    std::sort(lv.begin(), lv.end());
    std::printf("  level dB       min %.1f  p50 %.1f  max %.1f\n", lv.front(), lv[lv.size() / 2], lv.back());
    return 0;
}

struct Batch {
    std::vector<float> x, y;
    std::vector<char> mask;
};

// Rows idx[from .. from+B) of `d`, augmented (seeded by `seed` and the row), as network inputs.
void makeBatch(const Dataset& d, const InputNorm& in, const LabelNorm& ln, const AugmentConfig& aug,
               const std::vector<int>& idx, int from, int B, uint64_t seed, int threads, Batch& b) {
    const int L = labelCount();
    b.x.resize(static_cast<size_t>(B) * kInputs);
    b.y.resize(static_cast<size_t>(B) * L);
    b.mask.resize(static_cast<size_t>(B) * L);
    auto row = [&](int r) {
        const int i = idx[static_cast<size_t>(from + r)];
        float grid[kCells];
        std::copy_n(d.grid.data() + static_cast<size_t>(i) * kCells, kCells, grid);
        // Seeded by the row and its place in the epoch: a row drawn twice is perturbed twice.
        std::mt19937_64 g(seed ^ (0xD1B54A32D192ED03ull * static_cast<uint64_t>(i + 1)) ^
                          (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(from + r + 1)));
        double off = 0;
        const bool trusted = augmentDatasetRow(d, i, grid, g, aug, &off);
        makeInput(in, grid, d.level[static_cast<size_t>(i)] + static_cast<float>(off), trusted,
                  b.x.data() + static_cast<size_t>(r) * kInputs);
        for (int l = 0; l < L; ++l) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            const size_t o = static_cast<size_t>(r) * L + static_cast<size_t>(l);
            b.y[o] = (toModel(l, d.labels[k]) - ln.mean[static_cast<size_t>(l)]) / ln.sd[static_cast<size_t>(l)];
            b.mask[o] = d.valid[k] && (!readerLabels()[static_cast<size_t>(l)].needsLevel || trusted) ? 1 : 0;
        }
    };
    std::vector<std::thread> pool;
    const int T = std::max(1, std::min(threads, B));
    for (int t = 0; t < T; ++t) {
        pool.emplace_back([&, t] {
            for (int r = t; r < B; r += T) row(r);
        });
    }
    for (auto& th : pool) th.join();
}

// How the misfit is fitted: --components input principal components, the
// embedding covariance shrunk --shrink of the way toward a scaled identity.
struct MisfitOptions {
    int components = 48;
    double shrink = 0.01;
};

MisfitOptions misfitOptions(int argc, char** argv) {
    MisfitOptions m;
    m.components = std::atoi(opt(argc, argv, "--components", "48"));
    m.shrink = std::atof(opt(argc, argv, "--shrink", "0.01"));
    return m;
}

// Fits what the reader needs beside its layers and writes it to `path`: the
// embedding statistics and input principal components on augmented training
// rows (spread over every bank given); the interval scales and misfit tables
// on the first half of each held-out bank, augmented.
int calibrate(ref::ImpactReader& r, const Dataset& train, const std::vector<Dataset>& held, const AugmentConfig& aug,
              int threads, const MisfitOptions& misfit, const std::string& path) {
    std::vector<char> trusted;
    const Dataset embedRows = augmentDataset(strideRows(train, 60000), aug, 5, trusted, threads);
    fitEmbedding(r, embedRows, trusted, threads, misfit.shrink);
    const int components = misfit.components;
    fitInputComponents(r, embedRows, trusted, components, threads);
    const Dataset calib = augmentDataset(shareOf(held, 0, 0.5), aug, 7, trusted, threads);
    calibrateIntervals(r, calib, trusted, threads);
    fitMisfitTable(r, calib, trusted, threads);
    std::printf("interval scales:");
    for (int l = 0; l < labelCount(); ++l) std::printf(" %s %.2f", labelNameAt(l), r.intervalScale[static_cast<size_t>(l)]);
    std::printf("\n");
    std::string err;
    if (!ref::saveImpactReader(r, path, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::printf("wrote %s\n", path.c_str());
    return 0;
}

int cmdTrain(int argc, char** argv) {
    const auto pos = positional(argc, argv);
    if (pos.size() < 3) return usage();
    NetConfig cfg;
    cfg.hidden.clear();
    {
        std::stringstream s(opt(argc, argv, "--hidden", "256,256,128"));
        for (std::string t; std::getline(s, t, ',');) cfg.hidden.push_back(std::atoi(t.c_str()));
    }
    cfg.seed = std::strtoull(opt(argc, argv, "--seed", "1"), nullptr, 10);
    const int epochs = std::atoi(opt(argc, argv, "--epochs", "40"));
    const int B = std::atoi(opt(argc, argv, "--batch", "512"));
    const float lrMax = static_cast<float>(std::atof(opt(argc, argv, "--lr", "1e-3")));
    const double beta = std::atof(opt(argc, argv, "--beta", "0.5"));
    const int warmupEpochs = std::atoi(opt(argc, argv, "--warmup-epochs", "2"));
    const double valShare = std::atof(opt(argc, argv, "--val-share", "0.05"));
    const double cleanShare = std::atof(opt(argc, argv, "--clean-share", "0.5"));
    const int threads = std::atoi(opt(argc, argv, "--threads", "8"));

    brotensor::init();
    brotensor::Device dev;
    std::string err;
    if (!brosoundml_tool::resolve_device(opt(argc, argv, "--device", "auto"), dev, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    std::vector<Dataset> all, held;
    if (!loadDatasets(pos[0], all, &err) || !loadDatasets(pos[1], held, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    const Dataset train = shareOf(all, 0, 1 - valShare);
    const Dataset val = shareOf(all, 1 - valShare, 1);
    all.clear();
    const InputNorm in = inputNorm(train);
    const LabelNorm ln = labelNorm(train);
    const AugmentConfig aug;
    int heardRows = 0, heldRows = 0;
    for (char h : train.heard) heardRows += h;
    for (const Dataset& d : held) heldRows += d.n;
    std::printf("train %d (%d heard), val %d, held-out %d drops; %s; layers %d", train.n, heardRows, val.n, heldRows,
                brosoundml_tool::device_name(dev), kInputs);
    for (int h : cfg.hidden) std::printf("-%d", h);
    std::printf("-%d\n", 2 * labelCount());

    Net net(cfg, dev);
    // An epoch: every heard row once and every clean row `reps` times, so that
    // clean rows make up about --clean-share of it.
    const int cleanRows = train.n - heardRows;
    int reps = 1;
    if (heardRows > 0 && cleanRows > 0 && cleanShare > 0 && cleanShare < 1) {
        reps = std::max(1, static_cast<int>(std::lround(cleanShare / (1 - cleanShare) * heardRows / cleanRows)));
    }
    std::vector<int> idx;
    for (int i = 0; i < train.n; ++i) {
        for (int k = 0; k < (isHeard(train, i) ? 1 : reps); ++k) idx.push_back(i);
    }
    std::printf("an epoch: %zu rows (clean rows x%d)\n", idx.size(), reps);
    std::vector<int> valIdx(static_cast<size_t>(val.n));
    std::iota(valIdx.begin(), valIdx.end(), 0);
    std::mt19937_64 shuffle(cfg.seed * 7 + 1);
    const int steps = static_cast<int>(idx.size()) / B;
    const long total = static_cast<long>(steps) * epochs;
    const long warmSteps = std::min<long>(500, total / 20);
    double bestVal = 1e300;
    int bestEpoch = -1;
    std::vector<std::vector<float>> best;
    const auto t0 = std::chrono::steady_clock::now();
    Batch b;
    long step = 0;
    for (int ep = 0; ep < epochs; ++ep) {
        std::shuffle(idx.begin(), idx.end(), shuffle);
        double sum = 0;
        for (int s = 0; s < steps; ++s, ++step) {
            makeBatch(train, in, ln, aug, idx, s * B, B, cfg.seed * 1000003ull + static_cast<uint64_t>(ep), threads, b);
            const double frac = static_cast<double>(step) / static_cast<double>(total);
            float lr = static_cast<float>(2e-5 + 0.5 * (lrMax - 2e-5) * (1 + std::cos(3.141592653589793 * frac)));
            if (step < warmSteps) lr *= static_cast<float>(step + 1) / static_cast<float>(warmSteps);
            sum += net.trainStep(b.x.data(), b.y.data(), b.mask.data(), B, lr, beta, ep < warmupEpochs);
        }
        // Validation: the same augmented rows every epoch.
        double nll = 0;
        std::vector<double> se(static_cast<size_t>(labelCount()), 0.0);
        std::vector<int> cnt(static_cast<size_t>(labelCount()), 0);
        int chunks = 0;
        for (int from = 0; from < val.n; from += B, ++chunks) {
            const int nb = std::min(B, val.n - from);
            makeBatch(val, in, ln, aug, valIdx, from, nb, 424242, threads, b);
            std::vector<float> out, dOut(static_cast<size_t>(nb) * 2 * labelCount());
            net.forward(b.x.data(), nb, out);
            nll += gaussianNll(out.data(), b.y.data(), b.mask.data(), nb, labelCount(), 0, false, dOut.data());
            for (int r = 0; r < nb; ++r) {
                for (int l = 0; l < labelCount(); ++l) {
                    const size_t o = static_cast<size_t>(r) * labelCount() + static_cast<size_t>(l);
                    if (!b.mask[o]) continue;
                    const double e = out[static_cast<size_t>(r) * 2 * labelCount() + 2 * static_cast<size_t>(l)] - b.y[o];
                    se[static_cast<size_t>(l)] += e * e;
                    ++cnt[static_cast<size_t>(l)];
                }
            }
        }
        nll /= std::max(chunks, 1);
        std::printf("epoch %3d  train %.4f  val nll %.4f  val rmse/sd", ep + 1, sum / steps, nll);
        for (int l = 0; l < labelCount(); ++l) {
            std::printf(" %.3f", std::sqrt(se[static_cast<size_t>(l)] / std::max(cnt[static_cast<size_t>(l)], 1)));
        }
        std::printf("  %.0fs\n", seconds(t0));
        std::fflush(stdout);
        if (ep >= warmupEpochs && nll < bestVal) {
            bestVal = nll;
            bestEpoch = ep + 1;
            best = net.parameters();
        }
    }
    if (!best.empty()) net.setParameters(best);
    std::printf("best epoch %d (val nll %.4f); trained in %.0f s\n", bestEpoch, bestVal, seconds(t0));

    ref::ImpactReader r;
    net.exportTo(r);
    for (const LabelSpec& s : readerLabels()) {
        r.labels.push_back(ref::labelName(s.bankLabel));
        r.needsLevel.push_back(s.needsLevel ? 1 : 0);
        r.logit.push_back(s.logit ? 1 : 0);
    }
    r.inputMean = in.mean;
    r.inputSd = in.sd;
    r.labelMean = ln.mean;
    r.labelSd = ln.sd;
    r.intervalScale.assign(static_cast<size_t>(labelCount()), 1.0f);
    r.halfWeights = flag(argc, argv, "--half");
    const size_t D = static_cast<size_t>(cfg.hidden.back());
    r.embedMean.assign(D, 0.0f);  // fitted below
    r.embedPrecision.assign(D * D, 0.0f);
    // Round-trip through the file format so calibration sees the stored (maybe half) weights.
    if (!ref::saveImpactReader(r, pos[2], &err) || !ref::loadImpactReader(pos[2], r, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    return calibrate(r, train, held, aug, threads, misfitOptions(argc, argv), pos[2]);
}

// `calibrate <reader> <train.bank> <heldout.bank>`: the calibration step of
// train on an already trained reader (the training bank's first 95% as in train).
int cmdCalibrate(int argc, char** argv) {
    const auto pos = positional(argc, argv);
    if (pos.size() < 3) return usage();
    const int threads = std::atoi(opt(argc, argv, "--threads", "8"));
    std::string err;
    ref::ImpactReader r;
    std::vector<Dataset> all, held;
    if (!ref::loadImpactReader(pos[0], r, &err) || !loadDatasets(pos[1], all, &err) || !loadDatasets(pos[2], held, &err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return 1;
    }
    r.intervalScale.assign(static_cast<size_t>(labelCount()), 1.0f);
    return calibrate(r, shareOf(all, 0, 0.95), held, AugmentConfig{}, threads, misfitOptions(argc, argv), pos[0]);
}

} // namespace

int cmdEval(int argc, char** argv);
int cmdRead(int argc, char** argv);

int main(int argc, char** argv) {
    if (argc < 3) return usage();
    const std::string cmd = argv[1];
    int rc = 2;
    if (cmd == "stats") rc = cmdStats(argv[2]);
    else if (cmd == "train") rc = cmdTrain(argc, argv);
    else if (cmd == "calibrate") rc = cmdCalibrate(argc, argv);
    else if (cmd == "eval") rc = cmdEval(argc, argv);
    else if (cmd == "read") rc = cmdRead(argc, argv);
    else return usage();
    brotensor::shutdown();
    return rc;
}
