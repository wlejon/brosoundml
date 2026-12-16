#if defined(_MSC_VER)
#  define _CRT_SECURE_NO_WARNINGS 1
#endif

#include "phoneme_model_internal.h"
#if !defined(_WIN32)
#include <sys/types.h>
#endif

namespace brosoundml {
namespace {
// ─── Binary format ('BPM1') ─────────────────────────────────────────────────
constexpr std::uint32_t kMagic   = 0x314D5042u;   // 'B''P''M''1'
constexpr std::uint32_t kVersion = 1u;

struct Reader {
    std::FILE* fp = nullptr; std::string path; std::uint64_t total_bytes = 0;
    ~Reader() { if (fp) std::fclose(fp); }
    void open(const std::string& p) {
        path = p; fp = std::fopen(p.c_str(), "rb");
        if (!fp) fail("phoneme_model::load", "could not open '" + p + "'");
#if defined(_WIN32)
        if (_fseeki64(fp, 0, SEEK_END) == 0) {
            const std::int64_t end = _ftelli64(fp);
            total_bytes = end > 0 ? static_cast<std::uint64_t>(end) : 0u;
            _fseeki64(fp, 0, SEEK_SET);
        }
#else
        if (fseeko(fp, 0, SEEK_END) == 0) {
            const off_t end = ftello(fp);
            total_bytes = end > 0 ? static_cast<std::uint64_t>(end) : 0u;
            fseeko(fp, 0, SEEK_SET);
        }
#endif
    }
    std::uint64_t remaining() const {
        if (!fp) return 0;
#if defined(_WIN32)
        const std::int64_t pos = _ftelli64(fp);
#else
        const off_t pos = ftello(fp);
#endif
        if (pos < 0 || static_cast<std::uint64_t>(pos) > total_bytes) return 0;
        return total_bytes - static_cast<std::uint64_t>(pos);
    }
    void rd(void* d, std::size_t n) {
        if (std::fread(d, 1, n, fp) != n)
            fail("phoneme_model::load", "unexpected EOF in '" + path + "'");
    }
    std::uint32_t u32() { std::uint32_t v; rd(&v, 4); return v; }
    std::uint16_t u16() { std::uint16_t v; rd(&v, 2); return v; }
    std::uint8_t  u8 () { std::uint8_t  v; rd(&v, 1); return v; }
    float         f32() { float v; rd(&v, 4); return v; }
    std::string   str(std::size_t n) {
        if (n > remaining()) fail("phoneme_model::load", "string extends past EOF in '" + path + "'");
        std::string s(n, '\0'); rd(s.data(), n); return s;
    }
};
struct Writer {
    std::FILE* fp = nullptr; std::string path;
    ~Writer() { if (fp) std::fclose(fp); }
    void open(const std::string& p) {
        path = p; fp = std::fopen(p.c_str(), "wb");
        if (!fp) fail("phoneme_model::save", "could not open '" + p + "'");
    }
    void wr(const void* s, std::size_t n) {
        if (std::fwrite(s, 1, n, fp) != n)
            fail("phoneme_model::save", "short write to '" + path + "'");
    }
    void u32(std::uint32_t v) { wr(&v, 4); }
    void u16(std::uint16_t v) { wr(&v, 2); }
    void u8 (std::uint8_t  v) { wr(&v, 1); }
    void f32(float v)         { wr(&v, 4); }
};

void write_tensor(Writer& w, const std::string& name, const bt::Tensor& t) {
    bt::Tensor host = t.to(bt::Device::CPU);
    if (host.dtype != bt::Dtype::FP32) fail("phoneme_model::save", "non-FP32 tensor");
    w.u16(static_cast<std::uint16_t>(name.size()));
    w.wr(name.data(), name.size());
    w.u32(static_cast<std::uint32_t>(host.rows));
    w.u32(static_cast<std::uint32_t>(host.cols));
    w.wr(host.host_f32(), static_cast<std::size_t>(host.size()) * sizeof(float));
}

bt::Tensor read_tensor(Reader& r, const std::string& want, int rows, int cols,
                       bt::Device dev) {
    const std::uint16_t nl = r.u16();
    const std::string name = r.str(nl);
    const int rr = static_cast<int>(r.u32());
    const int cc = static_cast<int>(r.u32());
    if (name != want)
        fail("phoneme_model::load", "expected '" + want + "' got '" + name + "'");
    if (rr != rows || cc != cols || rr < 0 || cc < 0)
        fail("phoneme_model::load", "tensor '" + name + "' shape mismatch");
    const std::uint64_t nbytes =
        static_cast<std::uint64_t>(rr) * static_cast<std::uint64_t>(cc) * sizeof(float);
    if (nbytes > r.remaining())
        fail("phoneme_model::load", "tensor '" + name + "' extends past EOF");
    std::vector<float> buf(static_cast<std::size_t>(rr) * static_cast<std::size_t>(cc));
    r.rd(buf.data(), buf.size() * sizeof(float));
    return bt::Tensor::from_host_on(bt::Device::CPU, buf.data(), rr, cc).to(dev);
}

}  // namespace

// ─── Public surface ───────────────────────────────────────────────────────────

PhonemeNet::PhonemeNet() : impl_(std::make_unique<Impl>()) {}
PhonemeNet::~PhonemeNet() = default;
PhonemeNet::PhonemeNet(PhonemeNet&&) noexcept = default;
PhonemeNet& PhonemeNet::operator=(PhonemeNet&&) noexcept = default;

PhonemeNet PhonemeNet::make(const PhonemeNetConfig& cfg,
                            const PhonemeClassMap& class_map, bt::Device device) {
    if (class_map.num_classes <= 0)
        fail("PhonemeNet::make", "class map has no classes (K <= 0)");
    PhonemeNet m;
    m.impl_->cfg = cfg;
    m.impl_->cfg.num_classes = class_map.num_classes;
    m.impl_->class_map = class_map;
    m.impl_->class_map.rebuild_inverse();
    m.impl_->device = device;
    m.impl_->fused = false;
    m.impl_->build();
    return m;
}

const PhonemeNetConfig& PhonemeNet::config()    const { return impl_->cfg; }
const PhonemeClassMap&  PhonemeNet::class_map() const { return impl_->class_map; }
bt::Device              PhonemeNet::device()    const { return impl_->device; }
bool                    PhonemeNet::fused()     const { return impl_->fused; }
int PhonemeNet::receptive_field_frames() const { return impl_->rf_frames(); }

int PhonemeNet::param_count() const {
    int n = 0;
    auto conv = [](const Conv2dLayer& c) { return c.Cout * (c.Cin / c.groups) * c.kH * c.kW + c.Cout; };
    auto bn = [&](const BatchNorm2d& b) { return impl_->fused ? 0 : 2 * b.channels; };
    n += conv(impl_->stem) + bn(impl_->bn_stem);
    for (auto& blk : impl_->blocks) {
        if (blk.is_transition) { n += conv(blk.pw_in) + bn(blk.bn_in); n += conv(blk.res) + bn(blk.bn_res); }
        n += conv(blk.f2) + bn(blk.bn_f2);
        n += conv(blk.f1) + bn(blk.bn_f1) + conv(blk.pw_f1);
    }
    n += conv(impl_->head);
    return n;
}

void PhonemeNet::forward(const bt::Tensor& feats, bt::Tensor& out_logits) const {
    impl_->forward_core(feats, /*state=*/nullptr, out_logits);
}

// ── Multi-stream session API ──
PhonemeSession PhonemeNet::make_session() const {
    return impl_->alloc_state();
}

void PhonemeNet::forward_streaming(PhonemeSession& state,
                                   const bt::Tensor& new_feats,
                                   bt::Tensor& out_logits) const {
    impl_->check_state(state);
    impl_->forward_core(new_feats, &state, out_logits);
}

void PhonemeNet::reset(PhonemeSession& state) const {
    Impl::zero_state(state);
}

// ── Legacy single-stream API over the internally-owned session ──
void PhonemeNet::reset_streaming_state() { Impl::zero_state(impl_->owned_state); }

void PhonemeNet::forward_streaming(const bt::Tensor& new_feats, bt::Tensor& out) {
    impl_->forward_core(new_feats, &impl_->owned_state, out);
}

// ─── BN fold ──────────────────────────────────────────────────────────────────
namespace {
void fuse_one(Conv2dLayer& c, BatchNorm2d& bn) {
    if (!bn.present) return;
    const bt::Device tgt = c.W.device;
    bt::Tensor Wh = c.W.to(bt::Device::CPU), bh = c.b.to(bt::Device::CPU);
    bt::Tensor gh = bn.gamma.to(bt::Device::CPU), eh = bn.beta.to(bt::Device::CPU);
    bt::Tensor mh = bn.mean.to(bt::Device::CPU), vh = bn.var.to(bt::Device::CPU);
    const int C = c.Cout, row = Wh.cols;
    float* W = Wh.host_f32_mut(); float* B = bh.host_f32_mut();
    const float* g = gh.host_f32(); const float* be = eh.host_f32();
    const float* m = mh.host_f32(); const float* v = vh.host_f32();
    for (int co = 0; co < C; ++co) {
        const float a = g[co] / std::sqrt(v[co] + bn.eps);
        for (int j = 0; j < row; ++j) W[co * row + j] *= a;
        B[co] = (B[co] - m[co]) * a + be[co];
    }
    c.W = Wh.to(tgt); c.b = bh.to(tgt);
    bn.present = false;
    bn.gamma = bt::Tensor{}; bn.beta = bt::Tensor{};
    bn.mean = bt::Tensor{}; bn.var = bt::Tensor{};
}
}  // namespace

void PhonemeNet::fuse_bn() {
    if (impl_->fused) return;
    fuse_one(impl_->stem, impl_->bn_stem);
    for (auto& blk : impl_->blocks) {
        if (blk.is_transition) { fuse_one(blk.pw_in, blk.bn_in); fuse_one(blk.res, blk.bn_res); }
        fuse_one(blk.f2, blk.bn_f2);
        fuse_one(blk.f1, blk.bn_f1);
    }
    impl_->fused = true;
}

// ─── Weights I/O ────────────────────────────────────────────────────────────
namespace {
void for_each_tensor(PhonemeNet::Impl& m, bool include_bn,
                     std::vector<std::pair<std::string, bt::Tensor*>>& out) {
    auto add = [&](const std::string& n, bt::Tensor& t) { out.push_back({n, &t}); };
    auto add_conv = [&](const std::string& p, Conv2dLayer& c) {
        add(p + ".W", c.W); add(p + ".b", c.b);
    };
    auto add_bn = [&](const std::string& p, BatchNorm2d& bn) {
        if (!include_bn || !bn.present) return;
        add(p + ".gamma", bn.gamma); add(p + ".beta", bn.beta);
        add(p + ".mean", bn.mean);   add(p + ".var", bn.var);
    };
    add_conv("stem", m.stem); add_bn("bn_stem", m.bn_stem);
    for (std::size_t i = 0; i < m.blocks.size(); ++i) {
        BCBlock& blk = m.blocks[i];
        const std::string p = "blk" + std::to_string(i);
        if (blk.is_transition) { add_conv(p + ".pw_in", blk.pw_in); add_bn(p + ".bn_in", blk.bn_in); }
        add_conv(p + ".f2", blk.f2); add_bn(p + ".bn_f2", blk.bn_f2);
        add_conv(p + ".f1", blk.f1); add_bn(p + ".bn_f1", blk.bn_f1);
        add_conv(p + ".pw_f1", blk.pw_f1);
        if (blk.is_transition) { add_conv(p + ".res", blk.res); add_bn(p + ".bn_res", blk.bn_res); }
    }
    add_conv("head", m.head);
}
}  // namespace

void PhonemeNet::save(const std::string& path, bool fused) const {
    if (fused && !impl_->fused) fail("PhonemeNet::save", "fuse_bn() has not run");
    if (!fused && impl_->fused) fail("PhonemeNet::save", "BN already fused");
    Writer w; w.open(path);
    w.u32(kMagic); w.u32(kVersion);
    const auto& c = impl_->cfg;
    // Front-end framing params.
    w.u32(c.sample_rate); w.u32(c.n_fft); w.u32(c.win_length); w.u32(c.hop_length);
    // Trunk hyperparameters.
    w.u32(c.n_mels); w.u32(c.c_stem); w.u32(c.stem_kf); w.u32(c.stem_kt); w.u32(c.stem_sf);
    for (int s = 0; s < PhonemeNetConfig::n_stages; ++s) {
        w.u32(c.c[s]); w.u32(c.fstride[s]); w.u32(c.tdil[s]); w.u32(c.n_blocks[s]);
    }
    w.u32(c.dw_kf); w.u32(c.dw_kt); w.u32(c.ssn_subbands); w.f32(c.bn_eps);
    w.u32(static_cast<std::uint32_t>(c.num_classes));
    w.u8(fused ? 1u : 0u);
    // Embedded class map.
    write_classmap(w.fp, impl_->class_map);
    // Weights.
    std::vector<std::pair<std::string, bt::Tensor*>> ts;
    for_each_tensor(*impl_, /*include_bn=*/!fused, ts);
    w.u32(static_cast<std::uint32_t>(ts.size()));
    for (auto& [n, t] : ts) write_tensor(w, n, *t);
}

PhonemeNet PhonemeNet::load(const std::string& path, bt::Device device) {
    Reader r; r.open(path);
    if (r.u32() != kMagic)   fail("PhonemeNet::load", "bad magic");
    if (r.u32() != kVersion) fail("PhonemeNet::load", "unsupported version");
    PhonemeNetConfig c;
    c.sample_rate = (int)r.u32(); c.n_fft = (int)r.u32();
    c.win_length = (int)r.u32(); c.hop_length = (int)r.u32();
    c.n_mels = (int)r.u32(); c.c_stem = (int)r.u32(); c.stem_kf = (int)r.u32();
    c.stem_kt = (int)r.u32(); c.stem_sf = (int)r.u32();
    for (int s = 0; s < PhonemeNetConfig::n_stages; ++s) {
        c.c[s] = (int)r.u32(); c.fstride[s] = (int)r.u32();
        c.tdil[s] = (int)r.u32(); c.n_blocks[s] = (int)r.u32();
    }
    c.dw_kf = (int)r.u32(); c.dw_kt = (int)r.u32(); c.ssn_subbands = (int)r.u32();
    c.bn_eps = r.f32();
    c.num_classes = (int)r.u32();
    const bool on_disk_fused = (r.u8() != 0u);
    PhonemeClassMap cm = read_classmap(r.fp);
    if (cm.num_classes != c.num_classes)
        fail("PhonemeNet::load", "class-map K mismatch with header");
    const std::uint32_t num = r.u32();

    // Validate header dimensions and expected weight payload against remaining
    // file bytes before PhonemeNet::make() allocates tensors.
    auto check_range = [](int v, int lo, int hi, const char* name) {
        if (v < lo || v > hi) fail("PhonemeNet::load", std::string("invalid header ") + name);
    };
    check_range(c.sample_rate, 1, 1000000, "sample_rate");
    check_range(c.n_fft, 1, 65536, "n_fft");
    check_range(c.win_length, 1, c.n_fft, "win_length");
    check_range(c.hop_length, 1, c.win_length, "hop_length");
    check_range(c.n_mels, 1, 4096, "n_mels");
    check_range(c.c_stem, 1, 8192, "c_stem");
    check_range(c.stem_kf, 1, 64, "stem_kf");
    check_range(c.stem_kt, 1, 64, "stem_kt");
    check_range(c.stem_sf, 1, 64, "stem_sf");
    check_range(c.dw_kf, 1, 64, "dw_kf");
    check_range(c.dw_kt, 1, 64, "dw_kt");
    check_range(c.ssn_subbands, 1, 256, "ssn_subbands");
    check_range(c.num_classes, 1, 65536, "num_classes");

    const std::uint64_t rem = r.remaining();
    std::uint64_t expected_tensors = on_disk_fused ? 2u : 6u;
    std::uint64_t expected_floats =
        static_cast<std::uint64_t>(c.c_stem) * c.stem_kf * c.stem_kt + c.c_stem +
        (on_disk_fused ? 0u : 4u * static_cast<std::uint64_t>(c.c_stem));
    int cin = c.c_stem;
    int Hin = (c.n_mels + 2 * ((c.stem_kf - 1) / 2) - c.stem_kf) / c.stem_sf + 1;
    if (Hin <= 0) fail("PhonemeNet::load", "non-positive stem frequency height");
    for (int s = 0; s < PhonemeNetConfig::n_stages; ++s) {
        check_range(c.c[s], 1, 8192, "stage channels");
        check_range(c.fstride[s], 1, 64, "stage fstride");
        check_range(c.tdil[s], 1, 1024, "stage tdil");
        check_range(c.n_blocks[s], 0, 256, "stage n_blocks");
        for (int bidx = 0; bidx < c.n_blocks[s]; ++bidx) {
            const bool transition = (bidx == 0);
            const std::uint64_t co = static_cast<std::uint64_t>(c.c[s]);
            const std::uint64_t ci = static_cast<std::uint64_t>(transition ? cin : c.c[s]);
            const int fsf = transition ? c.fstride[s] : 1;
            const int pf = (c.dw_kf - 1) / 2;
            Hin = (Hin + 2 * pf - c.dw_kf) / fsf + 1;
            if (Hin <= 0) fail("PhonemeNet::load", "non-positive block frequency height");
            expected_tensors += transition ? (on_disk_fused ? 10u : 26u) : (on_disk_fused ? 6u : 14u);
            if (transition) {
                expected_floats += 2u * (co * ci + co);
                if (!on_disk_fused) expected_floats += 8u * co;
            }
            expected_floats += co * c.dw_kf + co + co * c.dw_kt + co + co * co + co;
            if (!on_disk_fused) expected_floats += 8u * co;
            cin = c.c[s];
        }
    }
    expected_tensors += 2u;  // head W, b
    expected_floats += static_cast<std::uint64_t>(c.num_classes) * cin + c.num_classes;
    if (expected_tensors != num)
        fail("PhonemeNet::load", "tensor count mismatch");
    const std::uint64_t min_bytes = expected_floats * sizeof(float) + expected_tensors * 10u;
    if (min_bytes > rem)
        fail("PhonemeNet::load", "checkpoint truncated for declared architecture");

    PhonemeNet m = PhonemeNet::make(c, cm, device);
    m.impl_->fused = on_disk_fused;
    if (on_disk_fused) {
        auto clr = [](BatchNorm2d& bn) {
            bn.present = false; bn.gamma = bt::Tensor{}; bn.beta = bt::Tensor{};
            bn.mean = bt::Tensor{}; bn.var = bt::Tensor{};
        };
        clr(m.impl_->bn_stem);
        for (auto& blk : m.impl_->blocks) {
            if (blk.is_transition) { clr(blk.bn_in); clr(blk.bn_res); }
            clr(blk.bn_f2); clr(blk.bn_f1);
        }
    }
    std::vector<std::pair<std::string, bt::Tensor*>> ts;
    for_each_tensor(*m.impl_, /*include_bn=*/!on_disk_fused, ts);
    if (ts.size() != num)
        fail("PhonemeNet::load", "tensor count mismatch");
    for (auto& [n, t] : ts) *t = read_tensor(r, n, t->rows, t->cols, device);
    return m;
}


}  // namespace brosoundml
