// Calibration and evaluation for the impact reader trainer (impact_reader_eval.h).

#include "impact_reader_eval.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <thread>

namespace impact_reader {

namespace {

constexpr double kZ80 = 1.2815515655446004;

template <class F>
void parallelFor(int n, int threads, F&& fn) {
    std::atomic<int> next{0};
    auto work = [&] {
        for (int i; (i = next++) < n;) fn(i);
    };
    std::vector<std::thread> pool;
    for (int t = 1; t < std::max(threads, 1); ++t) pool.emplace_back(work);
    work();
    for (auto& th : pool) th.join();
}

ref::ImpactFeatures featuresOf(const Dataset& d, int i) {
    ref::ImpactFeatures f;
    f.grid.assign(d.grid.begin() + static_cast<ptrdiff_t>(i) * kCells, d.grid.begin() + static_cast<ptrdiff_t>(i + 1) * kCells);
    f.levelDb = d.level[static_cast<size_t>(i)];
    f.ok = true;
    return f;
}

// As broaudio's bank query: linear interpolation between order statistics.
double percentile(std::vector<double> v, double q) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    const double pos = q * static_cast<double>(v.size() - 1);
    const size_t i = static_cast<size_t>(pos);
    const double f = pos - static_cast<double>(i);
    return i + 1 < v.size() ? v[i] * (1 - f) + v[i + 1] * f : v[i];
}

// Inverse of a symmetric positive-definite matrix (Gauss-Jordan, partial pivoting).
std::vector<double> invert(std::vector<double> a, int n) {
    std::vector<double> inv(static_cast<size_t>(n) * n, 0.0);
    for (int i = 0; i < n; ++i) inv[static_cast<size_t>(i) * n + i] = 1.0;
    for (int c = 0; c < n; ++c) {
        int p = c;
        for (int r = c + 1; r < n; ++r) {
            if (std::fabs(a[static_cast<size_t>(r) * n + c]) > std::fabs(a[static_cast<size_t>(p) * n + c])) p = r;
        }
        for (int k = 0; k < n; ++k) {
            std::swap(a[static_cast<size_t>(c) * n + k], a[static_cast<size_t>(p) * n + k]);
            std::swap(inv[static_cast<size_t>(c) * n + k], inv[static_cast<size_t>(p) * n + k]);
        }
        const double d = a[static_cast<size_t>(c) * n + c];
        for (int k = 0; k < n; ++k) {
            a[static_cast<size_t>(c) * n + k] /= d;
            inv[static_cast<size_t>(c) * n + k] /= d;
        }
        for (int r = 0; r < n; ++r) {
            if (r == c) continue;
            const double m = a[static_cast<size_t>(r) * n + c];
            if (m == 0) continue;
            for (int k = 0; k < n; ++k) {
                a[static_cast<size_t>(r) * n + k] -= m * a[static_cast<size_t>(c) * n + k];
                inv[static_cast<size_t>(r) * n + k] -= m * inv[static_cast<size_t>(c) * n + k];
            }
        }
    }
    return inv;
}

std::vector<float> embeddings(const ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted,
                              int threads) {
    const size_t D = static_cast<size_t>(r.layers[r.layers.size() - 2]);
    std::vector<float> e(static_cast<size_t>(d.n) * D);
    parallelFor(d.n, threads, [&](int i) {
        std::vector<float> x(static_cast<size_t>(r.layers.front())), y(static_cast<size_t>(r.layers.back()));
        ref::readerInput(r, featuresOf(d, i), trusted[static_cast<size_t>(i)] != 0, x.data());
        ref::readerForward(r, x.data(), y.data(), e.data() + static_cast<size_t>(i) * D);
    });
    return e;
}

} // namespace

Dataset augmentDataset(const Dataset& d, const AugmentConfig& cfg, uint64_t seed, std::vector<char>& trusted,
                       int threads) {
    Dataset a = d;
    trusted.assign(static_cast<size_t>(d.n), 0);
    parallelFor(d.n, threads, [&](int i) {
        std::mt19937_64 g(seed ^ (0x9E3779B97F4A7C15ull * static_cast<uint64_t>(i + 1)));
        double off = 0;
        const bool drawn = augmentRow(a.grid.data() + static_cast<size_t>(i) * kCells, g, cfg, &off);
        trusted[static_cast<size_t>(i)] = levelUsable(d, i, drawn) ? 1 : 0;
        a.level[static_cast<size_t>(i)] += static_cast<float>(off);
    });
    return a;
}

Estimates predictReader(const ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int threads) {
    const int L = labelCount();
    Estimates e;
    e.n = d.n;
    const size_t cells = static_cast<size_t>(d.n) * L;
    e.mean.resize(cells);
    e.low.resize(cells);
    e.high.resize(cells);
    e.sd.resize(cells);
    e.misfit.resize(static_cast<size_t>(d.n));
    parallelFor(d.n, threads, [&](int i) {
        const ref::ImpactReading rd = ref::readImpact(r, featuresOf(d, i), trusted[static_cast<size_t>(i)] != 0);
        for (int l = 0; l < L; ++l) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            const ref::ImpactEstimate& est = rd.labels[static_cast<size_t>(l)];
            e.mean[k] = static_cast<float>(est.mean);
            e.low[k] = static_cast<float>(est.low);
            e.high[k] = static_cast<float>(est.high);
            e.sd[k] = static_cast<float>(est.sd);
        }
        e.misfit[static_cast<size_t>(i)] = static_cast<float>(rd.misfitPercentile);
    });
    return e;
}

Estimates predictNearest(const Dataset& bank, const Dataset& q, int k, double levelWeight, int threads) {
    const int L = labelCount();
    Estimates e;
    e.n = q.n;
    const size_t cells = static_cast<size_t>(q.n) * L;
    e.mean.resize(cells);
    e.low.resize(cells);
    e.high.resize(cells);
    e.sd.assign(cells, 0.0f);
    e.misfit.assign(static_cast<size_t>(q.n), 0.0f);
    parallelFor(q.n, threads, [&](int i) {
        const float* a = q.grid.data() + static_cast<size_t>(i) * kCells;
        std::vector<std::pair<float, int>> d(static_cast<size_t>(bank.n));
        for (int j = 0; j < bank.n; ++j) {
            const float* b = bank.grid.data() + static_cast<size_t>(j) * kCells;
            float s = 0;
            for (int c = 0; c < kCells; ++c) {
                const float x = a[c] - b[c];
                s += x * x;
            }
            double dist = s / kCells;
            if (levelWeight > 0) {
                const double l = static_cast<double>(q.level[static_cast<size_t>(i)]) - bank.level[static_cast<size_t>(j)];
                dist += levelWeight * l * l;
            }
            d[static_cast<size_t>(j)] = {static_cast<float>(dist), j};
        }
        const size_t kk = std::min(d.size(), static_cast<size_t>(k));
        std::partial_sort(d.begin(), d.begin() + static_cast<ptrdiff_t>(kk), d.end());
        for (int l = 0; l < L; ++l) {
            std::vector<double> v;
            for (size_t m = 0; m < kk; ++m) {
                const size_t idx = static_cast<size_t>(d[m].second) * L + static_cast<size_t>(l);
                if (bank.valid[idx]) v.push_back(bank.labels[idx]);
            }
            const size_t o = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            e.mean[o] = static_cast<float>(percentile(v, 0.5));
            e.low[o] = static_cast<float>(percentile(v, 0.1));
            e.high[o] = static_cast<float>(percentile(v, 0.9));
        }
    });
    return e;
}

void calibrateIntervals(ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int threads) {
    const int L = labelCount();
    r.intervalScale.assign(static_cast<size_t>(L), 1.0f);
    const Estimates e = predictReader(r, d, trusted, threads);
    for (int l = 0; l < L; ++l) {
        const bool level = readerLabels()[static_cast<size_t>(l)].needsLevel;
        std::vector<double> z;
        for (int i = 0; i < d.n; ++i) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            if (!d.valid[k] || (level && !trusted[static_cast<size_t>(i)]) || !(e.sd[k] > 0)) continue;
            z.push_back(std::fabs(toModel(l, d.labels[k]) - toModel(l, e.mean[k])) / e.sd[k]);
        }
        if (!z.empty()) r.intervalScale[static_cast<size_t>(l)] = static_cast<float>(percentile(z, 0.8) / kZ80);
    }
}

void fitEmbedding(ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int threads) {
    const int D = r.layers[r.layers.size() - 2];
    const std::vector<float> e = embeddings(r, d, trusted, threads);
    std::vector<double> mean(static_cast<size_t>(D), 0.0), cov(static_cast<size_t>(D) * D, 0.0);
    for (int i = 0; i < d.n; ++i) {
        for (int a = 0; a < D; ++a) mean[static_cast<size_t>(a)] += e[static_cast<size_t>(i) * D + a];
    }
    for (double& m : mean) m /= std::max(d.n, 1);
    std::vector<double> c(static_cast<size_t>(D));
    for (int i = 0; i < d.n; ++i) {
        for (int a = 0; a < D; ++a) c[static_cast<size_t>(a)] = e[static_cast<size_t>(i) * D + a] - mean[static_cast<size_t>(a)];
        for (int a = 0; a < D; ++a) {
            for (int b = a; b < D; ++b) cov[static_cast<size_t>(a) * D + b] += c[static_cast<size_t>(a)] * c[static_cast<size_t>(b)];
        }
    }
    double trace = 0;
    for (int a = 0; a < D; ++a) {
        for (int b = a; b < D; ++b) {
            const double v = cov[static_cast<size_t>(a) * D + b] / std::max(d.n - 1, 1);
            cov[static_cast<size_t>(a) * D + b] = cov[static_cast<size_t>(b) * D + a] = v;
        }
        trace += cov[static_cast<size_t>(a) * D + a];
    }
    // Shrink toward a scaled identity so dead or nearly constant units stay invertible.
    const double lambda = 0.01, ridge = lambda * trace / D + 1e-9;
    for (int a = 0; a < D; ++a) {
        for (int b = 0; b < D; ++b) cov[static_cast<size_t>(a) * D + b] *= 1.0 - lambda;
        cov[static_cast<size_t>(a) * D + a] += ridge;
    }
    const std::vector<double> inv = invert(cov, D);
    r.embedMean.assign(mean.begin(), mean.end());
    r.embedPrecision.assign(inv.begin(), inv.end());
}

void fitInputComponents(ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int components,
                        int threads) {
    const size_t in = static_cast<size_t>(r.layers.front()), C = kCells;
    std::vector<float> x(static_cast<size_t>(d.n) * in);
    parallelFor(d.n, threads, [&](int i) {
        ref::readerInput(r, featuresOf(d, i), trusted[static_cast<size_t>(i)] != 0, x.data() + static_cast<size_t>(i) * in);
    });
    std::vector<double> mean(C, 0.0), cov(C * C, 0.0);
    for (int i = 0; i < d.n; ++i) {
        for (size_t a = 0; a < C; ++a) mean[a] += x[static_cast<size_t>(i) * in + a];
    }
    for (double& m : mean) m /= std::max(d.n, 1);
    // Covariance of the grid part, rows accumulated in parallel blocks of columns.
    parallelFor(static_cast<int>(C), threads, [&](int a) {
        for (int i = 0; i < d.n; ++i) {
            const float* row = x.data() + static_cast<size_t>(i) * in;
            const double da = row[a] - mean[static_cast<size_t>(a)];
            for (size_t b = static_cast<size_t>(a); b < C; ++b) cov[static_cast<size_t>(a) * C + b] += da * (row[b] - mean[b]);
        }
    });
    for (size_t a = 0; a < C; ++a) {
        for (size_t b = a; b < C; ++b) cov[b * C + a] = cov[a * C + b];
    }
    // Leading eigenvectors by orthogonal (subspace) iteration.
    const size_t K = static_cast<size_t>(std::clamp(components, 1, static_cast<int>(C)));
    std::vector<double> Q(K * C), Z(K * C);
    std::mt19937_64 g(17);
    std::normal_distribution<double> nrm(0.0, 1.0);
    for (double& v : Q) v = nrm(g);
    auto orthonormalise = [&](std::vector<double>& M) {
        for (size_t k = 0; k < K; ++k) {
            double* v = M.data() + k * C;
            for (size_t j = 0; j < k; ++j) {
                const double* u = M.data() + j * C;
                double dot = 0;
                for (size_t c = 0; c < C; ++c) dot += u[c] * v[c];
                for (size_t c = 0; c < C; ++c) v[c] -= dot * u[c];
            }
            double nn = 0;
            for (size_t c = 0; c < C; ++c) nn += v[c] * v[c];
            nn = std::sqrt(std::max(nn, 1e-300));
            for (size_t c = 0; c < C; ++c) v[c] /= nn;
        }
    };
    orthonormalise(Q);
    for (int it = 0; it < 200; ++it) {
        parallelFor(static_cast<int>(K), threads, [&](int k) {
            const double* q = Q.data() + static_cast<size_t>(k) * C;
            double* z = Z.data() + static_cast<size_t>(k) * C;
            for (size_t a = 0; a < C; ++a) {
                double s = 0;
                for (size_t b = 0; b < C; ++b) s += cov[a * C + b] * q[b];
                z[a] = s;
            }
        });
        orthonormalise(Z);
        Q.swap(Z);
    }
    r.inputComponents = static_cast<int>(K);
    r.inputCenter.assign(in, 0.0f);
    for (size_t c = 0; c < C; ++c) r.inputCenter[c] = static_cast<float>(mean[c]);
    r.inputBasis.assign(K * in, 0.0f);
    for (size_t k = 0; k < K; ++k) {
        for (size_t c = 0; c < C; ++c) r.inputBasis[k * in + c] = static_cast<float>(Q[k * C + c]);
    }
}

void fitMisfitTable(ref::ImpactReader& r, const Dataset& d, const std::vector<char>& trusted, int threads, int entries) {
    const size_t D = r.embedMean.size(), in = static_cast<size_t>(r.layers.front());
    std::vector<double> dist(static_cast<size_t>(d.n)), resid(static_cast<size_t>(d.n));
    parallelFor(d.n, threads, [&](int i) {
        std::vector<float> x(in), y(static_cast<size_t>(r.layers.back())), e(D);
        ref::readerInput(r, featuresOf(d, i), trusted[static_cast<size_t>(i)] != 0, x.data());
        ref::readerForward(r, x.data(), y.data(), e.data());
        dist[static_cast<size_t>(i)] = ref::readerEmbedDistance(r, e.data());
        resid[static_cast<size_t>(i)] = ref::readerInputResidual(r, x.data());
    });
    auto table = [&](const std::vector<double>& v) {
        std::vector<float> t;
        for (int q = 0; q < entries; ++q) t.push_back(static_cast<float>(percentile(v, (q + 0.5) / entries)));
        return t;
    };
    r.misfitTable = table(dist);
    r.inputTable = table(resid);
    std::vector<double> worst(static_cast<size_t>(d.n));
    for (size_t i = 0; i < worst.size(); ++i) {
        worst[i] = std::max(ref::tablePercentile(r.misfitTable, dist[i]), ref::tablePercentile(r.inputTable, resid[i]));
    }
    r.combinedTable = table(worst);
}

std::vector<LabelScore> score(const Estimates& e, const Dataset& t, const std::vector<char>* levelRows) {
    const int L = labelCount();
    std::vector<LabelScore> out(static_cast<size_t>(L));
    for (int l = 0; l < L; ++l) {
        const bool level = readerLabels()[static_cast<size_t>(l)].needsLevel;
        double se = 0;
        int in = 0, n = 0;
        for (int i = 0; i < t.n; ++i) {
            const size_t k = static_cast<size_t>(i) * L + static_cast<size_t>(l);
            if (!t.valid[k] || (level && levelRows && !(*levelRows)[static_cast<size_t>(i)])) continue;
            const double r = static_cast<double>(e.mean[k]) - t.labels[k];
            se += r * r;
            in += t.labels[k] >= e.low[k] && t.labels[k] <= e.high[k] ? 1 : 0;
            ++n;
        }
        LabelScore& s = out[static_cast<size_t>(l)];
        s.count = n;
        s.rmse = n ? std::sqrt(se / n) : 0;
        s.coverage = n ? static_cast<double>(in) / n : 0;
    }
    return out;
}

} // namespace impact_reader
