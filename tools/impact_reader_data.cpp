// Data and feature-space augmentation for the impact reader trainer
// (impact_reader_data.h).

#include "impact_reader_data.h"

#include <algorithm>
#include <cmath>

namespace impact_reader {

const double kBandEdgesHz[kBands + 1] = {0,    100,  200,  300,  400,  510,  630,  770,  920,
                                         1080, 1270, 1480, 1720, 2000, 2320, 2700, 3150, 3700,
                                         4400, 5300, 6400, 7700, 9500, 12000, 15500};
const double kFrameEdgesMs[kFrames + 1] = {0, 0.5, 1, 2, 3, 5, 8, 12, 18, 27, 40, 60, 90, 135, 200, 300, 450};

namespace {

// The bank writes log(1e6) as the lowest mode of a drop with no modes found.
constexpr float kNoModeLog = 13.0f;

double toLinear(float db) { return std::pow(10.0, db / 10.0); }

void fromLinear(const double* e, float* grid) {
    double mx = 0;
    for (int c = 0; c < kCells; ++c) mx = std::max(mx, e[c]);
    if (!(mx > 0)) {
        std::fill(grid, grid + kCells, kFloorDb);
        return;
    }
    for (int c = 0; c < kCells; ++c) {
        const double db = 10.0 * std::log10(e[c] / mx + 1e-300);
        grid[c] = static_cast<float>(std::max(db, static_cast<double>(kFloorDb)));
    }
}

} // namespace

const std::vector<LabelSpec>& readerLabels() {
    static const std::vector<LabelSpec> labels = {
        {ref::kLogLowestMode, false, false}, {ref::kLogContact, false, false},  {ref::kLogRadius, false, false},
        {ref::kLogWaveSpeed, false, false},  {ref::kLogLoss, false, false},     {ref::kLogYoung, false, false},
        {ref::kLogMass, false, false},       {ref::kRestitution, false, true},  {ref::kModalShare, false, true},
        {ref::kLogSpeed, true, false},       {ref::kLogEnergy, true, false},
    };
    return labels;
}

int labelCount() { return static_cast<int>(readerLabels().size()); }

float toModel(int label, float v) {
    if (!readerLabels()[static_cast<size_t>(label)].logit) return v;
    const double p = std::clamp(static_cast<double>(v), 1e-4, 1.0 - 1e-4);
    return static_cast<float>(std::log(p / (1.0 - p)));
}

bool loadDataset(const std::string& path, Dataset& out, std::string* error) {
    ref::Bank bank;
    if (!ref::loadBank(path, bank, error)) return false;
    const int L = labelCount();
    out = Dataset{};
    out.n = static_cast<int>(bank.entries.size());
    out.grid.resize(static_cast<size_t>(out.n) * kCells);
    out.level.resize(static_cast<size_t>(out.n));
    out.labels.resize(static_cast<size_t>(out.n) * L);
    out.valid.resize(static_cast<size_t>(out.n) * L);
    out.heard.assign(static_cast<size_t>(out.n), bank.heard ? 1 : 0);
    for (int i = 0; i < out.n; ++i) {
        const ref::BankEntry& e = bank.entries[static_cast<size_t>(i)];
        std::copy(e.features.grid.begin(), e.features.grid.end(), out.grid.begin() + static_cast<ptrdiff_t>(i) * kCells);
        out.level[static_cast<size_t>(i)] = static_cast<float>(e.features.levelDb);
        for (int l = 0; l < L; ++l) {
            const int b = readerLabels()[static_cast<size_t>(l)].bankLabel;
            const float v = e.labels[b];
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            out.labels[k] = v;
            out.valid[k] = std::isfinite(v) && !(b == ref::kLogLowestMode && v > kNoModeLog) ? 1 : 0;
        }
    }
    return true;
}

Dataset sliceDataset(const Dataset& d, int from, int to) {
    const int L = labelCount();
    from = std::clamp(from, 0, d.n);
    to = std::clamp(to, from, d.n);
    Dataset s;
    s.n = to - from;
    s.grid.assign(d.grid.begin() + static_cast<ptrdiff_t>(from) * kCells, d.grid.begin() + static_cast<ptrdiff_t>(to) * kCells);
    s.level.assign(d.level.begin() + from, d.level.begin() + to);
    s.labels.assign(d.labels.begin() + static_cast<ptrdiff_t>(from) * L, d.labels.begin() + static_cast<ptrdiff_t>(to) * L);
    s.valid.assign(d.valid.begin() + static_cast<ptrdiff_t>(from) * L, d.valid.begin() + static_cast<ptrdiff_t>(to) * L);
    s.heard.assign(d.heard.begin() + from, d.heard.begin() + to);
    return s;
}

bool loadDatasets(const std::string& paths, std::vector<Dataset>& out, std::string* error) {
    out.clear();
    size_t a = 0;
    while (a <= paths.size()) {
        const size_t b = std::min(paths.find(',', a), paths.size());
        if (b > a) {
            out.emplace_back();
            if (!loadDataset(paths.substr(a, b - a), out.back(), error)) return false;
        }
        a = b + 1;
    }
    if (out.empty() && error) *error = "no bank given";
    return !out.empty();
}

Dataset concatDatasets(const std::vector<Dataset>& parts) {
    Dataset s;
    for (const Dataset& d : parts) {
        s.n += d.n;
        s.grid.insert(s.grid.end(), d.grid.begin(), d.grid.end());
        s.level.insert(s.level.end(), d.level.begin(), d.level.end());
        s.labels.insert(s.labels.end(), d.labels.begin(), d.labels.end());
        s.valid.insert(s.valid.end(), d.valid.begin(), d.valid.end());
        s.heard.insert(s.heard.end(), d.heard.begin(), d.heard.end());
    }
    return s;
}

Dataset strideRows(const Dataset& d, int count) {
    if (count >= d.n) return d;
    std::vector<Dataset> rows;
    for (int k = 0; k < count; ++k) {
        const int i = static_cast<int>(static_cast<long long>(k) * d.n / count);
        rows.push_back(sliceDataset(d, i, i + 1));
    }
    return concatDatasets(rows);
}

Dataset shareOf(const std::vector<Dataset>& parts, double fromShare, double toShare) {
    std::vector<Dataset> cut;
    for (const Dataset& d : parts) {
        cut.push_back(sliceDataset(d, static_cast<int>(d.n * fromShare), static_cast<int>(d.n * toShare)));
    }
    return concatDatasets(cut);
}

void renormaliseGrid(float* grid) {
    double e[kCells];
    for (int c = 0; c < kCells; ++c) e[c] = toLinear(grid[c]);
    fromLinear(e, grid);
}

void tiltGrid(float* grid, double dbPerOctave) {
    for (int b = 0; b < kBands; ++b) {
        const double lo = std::max(kBandEdgesHz[b], 50.0);
        const double fc = std::sqrt(lo * kBandEdgesHz[b + 1]);
        const float add = static_cast<float>(dbPerOctave * std::log2(fc / 1000.0));
        for (int w = 0; w < kFrames; ++w) {
            float& g = grid[w * kBands + b];
            if (g > kFloorDb) g += add;
        }
    }
    renormaliseGrid(grid);
}

void noiseGrid(float* grid, double noiseDb) {
    double e[kCells];
    const double unit = toLinear(static_cast<float>(noiseDb));
    for (int w = 0; w < kFrames; ++w) {
        const double durRel = (kFrameEdgesMs[w + 1] - kFrameEdgesMs[w]) / 10.0;
        for (int b = 0; b < kBands; ++b) {
            const double bwRel = (kBandEdgesHz[b + 1] - kBandEdgesHz[b]) / 1000.0;
            const int c = w * kBands + b;
            e[c] = toLinear(grid[c]) + unit * durRel * bwRel;
        }
    }
    fromLinear(e, grid);
}

void shiftOnsetGrid(float* grid, double ms) {
    double e[kCells];
    for (int b = 0; b < kBands; ++b) {
        // Cumulative energy at the frame edges; constant power within a frame,
        // zero before the grid and the last frame's power after it.
        double cum[kFrames + 1];
        cum[0] = 0;
        for (int w = 0; w < kFrames; ++w) cum[w + 1] = cum[w] + toLinear(grid[w * kBands + b]);
        const double tailRate = toLinear(grid[(kFrames - 1) * kBands + b]) /
                                (kFrameEdgesMs[kFrames] - kFrameEdgesMs[kFrames - 1]);
        auto at = [&](double t) {
            if (t <= 0) return 0.0;
            if (t >= kFrameEdgesMs[kFrames]) return cum[kFrames] + tailRate * (t - kFrameEdgesMs[kFrames]);
            int w = 0;
            while (kFrameEdgesMs[w + 1] < t) ++w;
            const double f = (t - kFrameEdgesMs[w]) / (kFrameEdgesMs[w + 1] - kFrameEdgesMs[w]);
            return cum[w] + f * (cum[w + 1] - cum[w]);
        };
        for (int w = 0; w < kFrames; ++w) {
            double v = at(kFrameEdgesMs[w + 1] + ms) - at(kFrameEdgesMs[w] + ms);
            // A later onset: what came before the new onset's 1 ms lead-in was too quiet to count.
            if (ms > 0 && kFrameEdgesMs[w + 1] <= 1.0) v = 0;
            e[w * kBands + b] = std::max(v, 0.0);
        }
    }
    fromLinear(e, grid);
}

bool augmentRow(float* grid, std::mt19937_64& rng, const AugmentConfig& cfg, double* levelOffsetDb) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> nrm(0.0, 1.0);
    const bool trusted = u(rng) < cfg.levelTrustedShare;
    *levelOffsetDb = trusted ? cfg.levelJitterDb * nrm(rng) : 0.0;
    if (u(rng) < cfg.cleanShare) return trusted;
    if (u(rng) < cfg.onsetShare) shiftOnsetGrid(grid, cfg.onsetMinMs + u(rng) * (cfg.onsetMaxMs - cfg.onsetMinMs));
    if (u(rng) < cfg.tiltShare) tiltGrid(grid, (2.0 * u(rng) - 1.0) * cfg.tiltMaxDbPerOctave);
    if (u(rng) < cfg.noiseShare) noiseGrid(grid, cfg.noiseMinDb + u(rng) * (cfg.noiseMaxDb - cfg.noiseMinDb));
    return trusted;
}

bool augmentDatasetRow(const Dataset& d, int i, float* grid, std::mt19937_64& rng, const AugmentConfig& cfg,
                       double* levelOffsetDb) {
    if (isHeard(d, i)) {
        *levelOffsetDb = 0;
        return false;
    }
    return augmentRow(grid, rng, cfg, levelOffsetDb);
}

InputNorm inputNorm(const Dataset& d) {
    InputNorm n;
    n.mean.assign(kInputs, 0.0f);
    n.sd.assign(kInputs, 1.0f);
    for (int c = 0; c <= kCells; ++c) {
        double s = 0, s2 = 0;
        int cnt = 0;
        for (int i = 0; i < d.n; ++i) {
            if (c == kCells && !d.heard.empty() && d.heard[static_cast<size_t>(i)]) continue;
            const double v = c < kCells ? d.grid[static_cast<size_t>(i) * kCells + c] : d.level[static_cast<size_t>(i)];
            s += v;
            s2 += v * v;
            ++cnt;
        }
        const double m = s / std::max(cnt, 1);
        const double var = s2 / std::max(cnt, 1) - m * m;
        n.mean[static_cast<size_t>(c)] = static_cast<float>(m);
        n.sd[static_cast<size_t>(c)] = static_cast<float>(std::sqrt(std::max(var, 1e-4)));
    }
    return n;
}

void makeInput(const InputNorm& norm, const float* grid, float level, bool levelTrusted, float* x) {
    for (int c = 0; c < kCells; ++c) x[c] = (grid[c] - norm.mean[static_cast<size_t>(c)]) / norm.sd[static_cast<size_t>(c)];
    x[kCells] = levelTrusted ? static_cast<float>((static_cast<double>(level) - norm.mean[kCells]) / norm.sd[kCells]) : 0.0f;
    x[kCells + 1] = levelTrusted ? 1.0f : 0.0f;
}

LabelNorm labelNorm(const Dataset& d) {
    const int L = labelCount();
    LabelNorm n;
    n.mean.assign(static_cast<size_t>(L), 0.0f);
    n.sd.assign(static_cast<size_t>(L), 1.0f);
    for (int l = 0; l < L; ++l) {
        double s = 0, s2 = 0;
        int cnt = 0;
        for (int i = 0; i < d.n; ++i) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            if (!d.valid[k]) continue;
            const double v = toModel(l, d.labels[k]);
            s += v;
            s2 += v * v;
            ++cnt;
        }
        const double m = s / std::max(cnt, 1);
        n.mean[static_cast<size_t>(l)] = static_cast<float>(m);
        n.sd[static_cast<size_t>(l)] = static_cast<float>(std::sqrt(std::max(s2 / std::max(cnt, 1) - m * m, 1e-8)));
    }
    return n;
}

} // namespace impact_reader
