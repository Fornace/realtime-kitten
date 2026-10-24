// HiFT vocoder (mel -> 24 kHz waveform) for the kitten-tts-2 student decoder.
//
// Structure is a direct transcription of the frozen HiFTNet generator: f0
// predictor -> harmonic sine source -> 3 up/fusion stages -> conv_post ->
// 16-point iSTFT. Weights are exported by scripts/export_hift_weights.py.
//
// The conv stack runs on the Metal GPU through MLX. The 16-point STFT/iSTFT and
// the sine source are scalar CPU code: they are ~0.1% of the arithmetic, and
// keeping them scalar is what makes the streaming source phase continuous
// across chunk boundaries (a GPU-side cumsum cannot carry that state cheaply).

#include "hift.h"

#include <mlx/fast.h>
#include <mlx/mlx.h>
#include <functional>
#include <map>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;
using mx::array;

namespace vocoder {

namespace {

constexpr int kNfft = 16;
constexpr int kHop = 4;
constexpr int kBins = kNfft / 2 + 1;   // 9
constexpr int kHarm = 9;               // 8 harmonics + fundamental
constexpr float kSampleRate = 24000.0f;
constexpr float kSineAmp = 0.1f;
constexpr float kNoiseStd = 0.003f;

struct Weight {
  array w = array(0.0f);   // conv/transposed conv weight in MLX layout [O,K,I]
  array b = array(0.0f);   // [O]
};

// MLX conv1d is channels-last: x [N,T,C], weight [C_out,K,C_in].
array conv(const array& x, const array& w, const array& b, int pad, int dil = 1,
           int stride = 1) {
  array y = mx::conv1d(x, w, stride, pad, dil, 1);
  return mx::add(y, mx::reshape(mx::astype(b, x.dtype()), {1, 1, -1}));
}

// PyTorch ConvTranspose1d(weight [in,out,K]) -> MLX [out,K,in].
array transpose_weight(const array& w) {
  return mx::transpose(w, {1, 2, 0});
}

// Snake activation: x + inv * sin(x*alpha)^2, five elementwise ops as written and
// called 18 times per resblock. Compiled into one kernel: 15 -> 3 us per call.
array snake(const array& x, const array& alpha, const array& inv, int channels) {
  static std::map<int, std::function<std::vector<array>(const std::vector<array>&)>> cache;
  auto it = cache.find(channels);
  if (it == cache.end())
    it = cache
             .emplace(channels,
                      mx::compile([channels](const std::vector<array>& in) {
                        array a = mx::reshape(in[1], {1, 1, channels});
                        array i = mx::reshape(in[2], {1, 1, channels});
                        array s = mx::sin(mx::multiply(in[0], a));
                        return std::vector<array>{
                            mx::add(in[0], mx::multiply(i, mx::multiply(s, s)))};
                      }))
             .first;
  return it->second({x, mx::astype(alpha, x.dtype()), mx::astype(inv, x.dtype())})[0];
}

// ------------------------------------------------------- fused convolution
// y[t, o] = sum_{k, c} x[t + k*dil - pad, c] * w[o, k, c] + b[o], then an
// optional snake activation and an optional residual, in one dispatch.
//
// MLX's conv1d costs 15.2 us at [240,64] k=3 and 34.3 us at [1920,128] k=3 for
// 0.6-1.4 us of arithmetic: it lowers to unfold + GEMM. The vocoder's 54
// resblock convs are ~1 ms of that, and this kernel replaces the conv, the bias
// add and the snake (three dispatches, 20-37 us) with one.
struct ConvKey {
  int T, cin, cout, ks, dil, pad, snake, resid, dt;
  bool operator<(const ConvKey& o) const {
    if (T != o.T) return T < o.T;
    if (cin != o.cin) return cin < o.cin;
    if (cout != o.cout) return cout < o.cout;
    if (ks != o.ks) return ks < o.ks;
    if (dil != o.dil) return dil < o.dil;
    if (pad != o.pad) return pad < o.pad;
    if (snake != o.snake) return snake < o.snake;
    if (resid != o.resid) return resid < o.resid;
    return dt < o.dt;
  }
};

std::string conv_src(const ConvKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, CIN = __CIN__, COUT = __COUT__;
  constexpr int KS = __KS__, DIL = __DIL__, PAD = __PAD__;
  constexpr int SNAKE = __SNAKE__, RESID = __RESID__;
  const int gid = thread_position_in_grid.x;
  const int t = gid / COUT;
  const int o = gid - t * COUT;
  if (t >= TT) return;
  float acc = float(k_b[o]);
  const int wbase = o * (KS * CIN);
  for (int k = 0; k < KS; ++k) {
    const int ts = t + k * DIL - PAD;
    if (ts < 0 || ts >= TT) continue;
    const int xbase = ts * CIN;
    const int wrow = wbase + k * CIN;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int c = 0;
    for (; c + 3 < CIN; c += 4) {
      a0 += float(k_x[xbase + c + 0]) * float(k_w[wrow + c + 0]);
      a1 += float(k_x[xbase + c + 1]) * float(k_w[wrow + c + 1]);
      a2 += float(k_x[xbase + c + 2]) * float(k_w[wrow + c + 2]);
      a3 += float(k_x[xbase + c + 3]) * float(k_w[wrow + c + 3]);
    }
    for (; c < CIN; ++c) a0 += float(k_x[xbase + c]) * float(k_w[wrow + c]);
    acc += (a0 + a1) + (a2 + a3);
  }
  if (SNAKE) {
    const float sv = sin(acc * float(k_alpha[o]));
    acc = acc + float(k_inv[o]) * sv * sv;
  }
  if (RESID) acc += float(k_xres[gid]);
  k_out[gid] = __TY__(acc);
)";
  auto sub = [&s](const std::string& k, const std::string& v) {
    for (size_t i = s.find(k); i != std::string::npos; i = s.find(k, i + v.size()))
      s.replace(i, k.size(), v);
  };
  sub("__TT__", std::to_string(c.T));
  sub("__CIN__", std::to_string(c.cin));
  sub("__COUT__", std::to_string(c.cout));
  sub("__KS__", std::to_string(c.ks));
  sub("__DIL__", std::to_string(c.dil));
  sub("__PAD__", std::to_string(c.pad));
  sub("__SNAKE__", std::to_string(c.snake));
  sub("__RESID__", std::to_string(c.resid));
  sub("__TY__", ty);
  return s;
}

// x [1,T,cin] channels-last, w [cout, ks, cin]; alpha/inv only used when snake.
array conv_fused(const array& x, const array& w, const array& b, const array& alpha,
                 const array& inv, int pad, int dil, const array* resid, bool snake_on) {
  const int T = x.shape(1), cin = x.shape(2), cout = w.shape(0), ks = w.shape(1);
  static std::map<ConvKey, mx::fast::CustomKernelFunction> cache;
  ConvKey key{T, cin, cout, ks, dil, pad, int(snake_on), resid ? 1 : 0,
              int(x.dtype() == mx::float16 ? 0 : 1)};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = x.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_conv_t" + std::to_string(T) + "_" + std::to_string(cin) + "_" +
                       std::to_string(cout) + "_k" + std::to_string(ks) + "d" +
                       std::to_string(dil) + "p" + std::to_string(pad) + "_" +
                       std::to_string(key.snake) + std::to_string(key.resid) + "_" + ty;
    it = cache
             .emplace(key, mx::fast::metal_kernel(
                               name, {"k_x", "k_w", "k_b", "k_alpha", "k_inv", "k_xres"},
                               {"k_out"}, conv_src(key, ty), "", true, false))
             .first;
  }
  static std::map<std::pair<int, int>, array> zeros;
  auto z = [&](int n) {
    auto zi = zeros.find({n, key.dt});
    if (zi == zeros.end())
      zi = zeros.emplace(std::pair<int, int>{n, key.dt}, mx::zeros({n}, x.dtype())).first;
    return zi->second;
  };
  const array& a = snake_on ? alpha : z(cout);
  const array& i2 = snake_on ? inv : z(cout);
  const array& r = resid ? *resid : z(T * cout);
  const long threads = long(T) * long(cout);
  return it->second({x, w, b, a, i2, r}, {{1, T, cout}}, {x.dtype()},
                    {int(((threads + 127) / 128) * 128), 1, 1}, {128, 1, 1}, {},
                    std::nullopt, false, mx::default_stream(mx::Device::gpu))[0];
}

inline array leaky(const array& x, float slope) {
  return mx::maximum(x, mx::multiply(x, array(slope, x.dtype())));
}

inline float window_hann(int n) {
  return 0.5f - 0.5f * std::cos(2.0f * float(M_PI) * float(n) / float(kNfft));
}

struct DftTables {
  float cos_t[kBins][kNfft];
  float sin_t[kBins][kNfft];
  DftTables() {
    for (int k = 0; k < kBins; ++k) {
      for (int n = 0; n < kNfft; ++n) {
        double th = 2.0 * M_PI * double(k) * double(n) / double(kNfft);
        cos_t[k][n] = float(std::cos(th));
        sin_t[k][n] = float(std::sin(th));
      }
    }
  }
};

const DftTables& tables() {
  static DftTables t;
  return t;
}

// torch.stft(center=False, onesided, window=hann): [C, L] -> real/imag [Bins, F]
void stft_16(const std::vector<float>& x, int frames,
             std::vector<float>& re, std::vector<float>& im) {
  const DftTables& t = tables();
  re.assign(size_t(kBins) * frames, 0.0f);
  im.assign(size_t(kBins) * frames, 0.0f);
  for (int f = 0; f < frames; ++f) {
    float buf[kNfft];
    for (int n = 0; n < kNfft; ++n) buf[n] = x[size_t(f) * kHop + n] * window_hann(n);
    for (int k = 0; k < kBins; ++k) {
      float s = 0.0f, c = 0.0f;
      for (int n = 0; n < kNfft; ++n) {
        s += buf[n] * t.sin_t[k][n];
        c += buf[n] * t.cos_t[k][n];
      }
      re[size_t(k) * frames + f] = c;
      im[size_t(k) * frames + f] = -s;
    }
  }
}

// torch.istft(center=True, hop=4, n_fft=16): [Bins, F] -> hop*(F-1) samples.
void istft_16(const std::vector<float>& re, const std::vector<float>& im,
              int frames, std::vector<float>& out) {
  const int len = kHop * (frames - 1) + kNfft;
  std::vector<double> acc(len, 0.0), den(len, 0.0);
  for (int n = 0; n < kNfft; ++n) den[n] = 0.0;
  for (int f = 0; f < frames; ++f) {
    // inverse DFT of the conjugate-symmetric spectrum
    float buf[kNfft];
    for (int n = 0; n < kNfft; ++n) {
      double s = 0.0;
      for (int k = 0; k < kBins; ++k) {
        double th = 2.0 * M_PI * double(k) * double(n) / double(kNfft);
        double c = re[size_t(k) * frames + f], si = im[size_t(k) * frames + f];
        double w = (k == 0 || k == kNfft / 2) ? 1.0 : 2.0;
        s += w * (c * std::cos(th) - si * std::sin(th));
      }
      buf[n] = float(s / double(kNfft));
    }
    for (int n = 0; n < kNfft; ++n) {
      double w = window_hann(n);
      acc[size_t(f) * kHop + n] += double(buf[n]) * w;
      den[size_t(f) * kHop + n] += w * w;
    }
  }
  out.assign(size_t(kHop) * (frames - 1), 0.0f);
  const int offset = kNfft / 2;
  for (int i = 0; i < len - kNfft; ++i) {
    double d = den[i + offset];
    out[size_t(i)] = float(d != 0.0 ? acc[i + offset] / d : 0.0);
  }
}

std::vector<float> to_vec(const array& a) {
  array c = mx::contiguous(mx::astype(a, mx::float32));
  mx::eval(c);
  std::vector<float> v(c.size());
  std::memcpy(v.data(), c.data<float>(), sizeof(float) * v.size());
  return v;
}

array from_vec(const std::vector<float>& v, std::vector<int> shape) {
  mx::Shape sh(shape.begin(), shape.end());
  return array(v.data(), std::move(sh), mx::float32);
}

mx::Dtype dtype_of(const std::string& name) {
  if (name == "f16" || name == "fp16") return mx::float16;
  if (name == "bf16") return mx::bfloat16;
  return mx::float32;
}

}  // namespace

struct HiFT::Impl {
  mx::Dtype dt = mx::float32;        // compute dtype
  mx::Dtype file_dt = mx::float32;   // dtype the blob is stored in
  std::string dtype_name = "f32";
  std::map<std::string, std::vector<float>> raw;
  std::map<std::string, std::vector<int>> shape;
  Weight f0[5], cls, lin, pre, post;
  struct Stage {
    Weight up, dn;
    Weight sr[6];
    Weight r[3][6];
    std::vector<array> sr_alpha, sr_inv;
    std::vector<std::vector<array>> r_alpha, r_inv;
    Stage() {
      sr_alpha.assign(6, array(0.0f));
      sr_inv.assign(6, array(0.0f));
      r_alpha.assign(3, std::vector<array>(6, array(0.0f)));
      r_inv.assign(3, std::vector<array>(6, array(0.0f)));
    }
  };
  std::vector<Stage> st;
  array trim_fade = array(0.0f);
  std::vector<float> trim_fade_v;

  array arr(const std::string& n) const {
    auto it = raw.find(n);
    if (it == raw.end()) throw std::runtime_error("missing weight " + n);
    array a = from_vec(it->second, shape.at(n));
    if (dt != mx::float32) a = mx::astype(a, dt);
    return a;
  }
  void load(const std::string& bin, const std::string& manifest,
            const std::string& dtype_override) {
    std::ifstream f(manifest);
    if (!f) throw std::runtime_error("cannot open " + manifest);
    std::string name, line;
    std::vector<std::pair<std::string, std::vector<int>>> order;
    while (std::getline(f, line)) {
      if (line.empty()) continue;
      std::istringstream ss(line);
      ss >> name;
      if (name == "@dtype") {
        ss >> dtype_name;
        dt = dtype_of(dtype_name);
        continue;
      }
      if (name == "@arch" || name == "@norm_input") continue;
      std::vector<int> s;
      int d;
      while (ss >> d) s.push_back(d);
      order.emplace_back(name, s);
    }
    file_dt = dt;
    if (!dtype_override.empty()) {
      dtype_name = dtype_override;
      dt = dtype_of(dtype_override);
    }
    std::ifstream bf(bin, std::ios::binary);
    if (!bf) throw std::runtime_error("cannot open " + bin);
    for (auto& [n, s] : order) {
      size_t numel = 1;
      for (int d : s) numel *= size_t(d);
      std::vector<float> v(numel);
      if (file_dt == mx::float32) {
        bf.read(reinterpret_cast<char*>(v.data()), long(sizeof(float) * numel));
        if (!bf) throw std::runtime_error("short read for " + n);
      } else {
        std::vector<uint16_t> h(numel);
        bf.read(reinterpret_cast<char*>(h.data()), long(2 * numel));
        if (!bf) throw std::runtime_error("short read for " + n);
        if (file_dt == mx::float16) {
          for (size_t i = 0; i < numel; ++i) {
            mx::float16_t hv;
            std::memcpy(&hv, &h[i], 2);
            v[i] = float(hv);
          }
        } else {
          for (size_t i = 0; i < numel; ++i) {
            uint32_t u = uint32_t(h[i]) << 16;
            std::memcpy(&v[i], &u, 4);
          }
        }
      }
      raw[n] = std::move(v);
      shape[n] = s;
    }
    bind();
    raw.clear();
    shape.clear();
  }

  Weight mk(const std::string& n, bool transposed = false) {
    array w = arr(n + ".w");
    if (transposed) w = transpose_weight(w);
    else w = mx::transpose(w, {0, 2, 1});  // [O,I,K] -> [O,K,I]
    mx::eval(w);
    array b = arr(n + ".b");
    mx::eval(b);
    return Weight{w, b};
  }

  void bind() {
    for (int i = 0; i < 5; ++i) f0[i] = mk("f0.c" + std::to_string(i));
    array cw = mx::transpose(arr("f0.cls.w"), {1, 0});
    mx::eval(cw);
    cls = Weight{cw, arr("f0.cls.b")};
    array lw = mx::transpose(arr("src.lin.w"), {1, 0});
    mx::eval(lw);
    lin = Weight{lw, arr("src.lin.b")};
    st.assign(3, Stage());
    pre = mk("pre");
    post = mk("post");
    for (int s = 0; s < 3; ++s) {
      std::string p = "s" + std::to_string(s);
      st[s].up = mk(p + ".up", true);
      st[s].dn = mk(p + ".dn");
      for (int k = 0; k < 6; ++k) {
        st[s].sr[k] = mk(p + ".sr" + std::to_string(k));
        st[s].sr_alpha[k] = arr(p + ".sr" + std::to_string(k) + ".a");
        st[s].sr_inv[k] = arr(p + ".sr" + std::to_string(k) + ".i");
      }
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 6; ++k) {
          std::string q = p + ".r" + std::to_string(j) + "c" + std::to_string(k);
          st[s].r[j][k] = mk(q);
          st[s].r_alpha[j][k] = arr(q + ".a");
          st[s].r_inv[j][k] = arr(q + ".i");
        }
      }
    }
    // trim fade: 960 samples, second half a raised cosine from 0 to 1
    const int n_trim = 480;
    trim_fade_v.assign(2 * n_trim, 0.0f);
    for (int i = 0; i < n_trim; ++i) {
      float c = std::cos((float(M_PI) * (1.0f - float(i) / float(n_trim - 1))));
      trim_fade_v[n_trim + i] = 0.5f * (c + 1.0f);
    }
    trim_fade = from_vec(trim_fade_v, {2 * n_trim});
  }

  int si_dbg(const array& sa, int s) {
    static const int kDn[3] = {15, 3, 1};
    static const int kDnPad[3] = {7, 1, 0};
    array t = conv(sa, st[s].dn.w, st[s].dn.b, kDnPad[s], 1, kDn[s]);
    return t.shape()[1];
  }

  // One resblock: 3 x (snake -> conv(dil) -> snake -> conv(1)) with residual.
  //
  // The fused path folds a convolution with its bias, its snake and the residual
  // into one dispatch (three per step instead of five). It wins while the
  // sequence is short and loses once it is long: every thread re-reads the
  // [k, cin] weight column of its output channel, so the weight traffic grows
  // with the number of positions. The gate below is the measured crossover
  // (T*channels, see the numbers there); MLX's unfold+GEMM takes over above it.
  array resblock(const array& x, const Weight* c, const std::vector<array>& alpha,
                 const std::vector<array>& inv, int channels) {
    static const int kDil[3] = {1, 3, 5};
    // 50000 is the measured optimum: on the whole vocoder, 2 mel frames
    // 4.68 -> 2.38 ms, 20 frames 6.27 -> 5.98 ms, 36 frames 8.10 -> 8.11 ms.
    const long span = long(x.shape(1)) * long(channels);
    const bool fused = span <= 50000;
    array h = x;
    for (int k = 0; k < 3; ++k) {
      int kk = c[2 * k].w.shape(1);
      int pad = (kk * kDil[k] - kDil[k]) / 2;
      if (fused) {
        array t = conv_fused(snake(h, alpha[2 * k], inv[2 * k], channels), c[2 * k].w,
                             c[2 * k].b, alpha[2 * k + 1], inv[2 * k + 1], pad, kDil[k],
                             nullptr, true);
        h = conv_fused(t, c[2 * k + 1].w, c[2 * k + 1].b, alpha[2 * k], inv[2 * k],
                       c[2 * k + 1].w.shape(1) / 2, 1, &h, false);
        continue;
      }
      array t = snake(h, alpha[2 * k], inv[2 * k], channels);
      t = conv(t, c[2 * k].w, c[2 * k].b, pad, kDil[k]);
      t = snake(t, alpha[2 * k + 1], inv[2 * k + 1], channels);
      t = conv(t, c[2 * k + 1].w, c[2 * k + 1].b, c[2 * k + 1].w.shape(1) / 2);
      h = mx::add(t, h);
    }
    return h;
  }

  // Source generator. Carries the harmonic phase so consecutive chunks are
  // continuous: `phase_acc` holds the fractional cumsum, `prev` the last
  // source sample for the STFT overlap.
  void source(const array& mel_in, int frames, const std::vector<float>& noise,
              std::vector<float>& s_stft_out, std::vector<float>& phase_acc,
              std::vector<float>& uv_state, const float* phase_rand) {
    // f0 predictor
    array x = mel_in;
    for (int i = 0; i < 5; ++i) {
      x = conv(x, f0[i].w, f0[i].b, 1);
      // ELU(alpha=1): x if x > 0 else exp(x) - 1, as one compiled kernel
      static auto elu = mx::compile([](const std::vector<array>& in) {
        return std::vector<array>{
            mx::add(mx::maximum(in[0], array(0.0f, in[0].dtype())),
                    mx::minimum(mx::expm1(in[0]), array(0.0f, in[0].dtype())))};
      });
      x = elu({x})[0];
    }
    array f0a = mx::abs(
        mx::squeeze(mx::add(mx::matmul(x, cls.w), cls.b), -1));
    std::vector<float> f0v = to_vec(f0a);           // [frames]
    const int L = frames * 480;
    std::vector<float> ups((size_t(L)));
    for (int t = 0; t < frames; ++t)
      for (int r = 0; r < 480; ++r) ups[size_t(t) * 480 + r] = f0v[size_t(t)];

    // harmonic phase accumulation (float32, sequential, as torch.cumsum)
    if (phase_acc.size() != size_t(kHarm)) phase_acc.assign(kHarm, 0.0f);
    std::vector<float> theta((size_t(kHarm) * L));
    for (int h = 0; h < kHarm; ++h) {
      float acc = phase_acc[size_t(h)];
      float inc = float(h + 1) / kSampleRate;
      for (int i = 0; i < L; ++i) {
        acc = std::fmod(acc + ups[size_t(i)] * inc, 1.0f);
        theta[size_t(h) * L + i] = acc;
      }
      phase_acc[size_t(h)] = acc;
    }
    std::vector<float> uv((size_t(L)));
    for (int i = 0; i < L; ++i) uv[size_t(i)] = ups[size_t(i)] > 10.0f ? 1.0f : 0.0f;

    // src[9, L] = sine * uv + noise_amp * noise
    std::vector<float> src((size_t(kHarm) * L));
    for (int h = 0; h < kHarm; ++h) {
      float ph = h == 0 ? 0.0f : (phase_rand ? phase_rand[h] * 2.0f * float(M_PI) -
                                                       float(M_PI) : 0.0f);
      for (int i = 0; i < L; ++i) {
        float th = theta[size_t(h) * L + i];
        float u = uv[size_t(i)];
        float s = kSineAmp * std::sin(2.0f * float(M_PI) * th + ph);
        float amp = u * kNoiseStd + (1.0f - u) * (kSineAmp / 3.0f);
        src[size_t(h) * L + i] = s * u + amp * noise[size_t(h) * L + i];
      }
    }
    array srca = from_vec(src, {1, kHarm, L});
    array t = mx::transpose(srca, {0, 2, 1});            // [1,L,9]
    if (dt != mx::float32) t = mx::astype(t, dt);
    t = mx::tanh(mx::add(mx::matmul(t, lin.w), lin.b));
    std::vector<float> s = to_vec(mx::squeeze(t, -1));   // [L]
    if (getenv("HIFT_DUMP")) {
      std::fprintf(stderr, "f0=%.4f src[0]=%.4f noise[0]=%.4f s[0]=%.4f s[mid]=%.4f\n",
                   f0v[0], src[0], noise[0], s[0], s[s.size() / 2]);
    }

    // reflect pad (8, 8) then 16-point STFT, hop 4
    std::vector<float> padded(size_t(L) + 2 * 8);
    for (int i = 0; i < 8; ++i) padded[size_t(i)] = s[size_t(8 - i)];
    for (int i = 0; i < L; ++i) padded[size_t(8 + i)] = s[size_t(i)];
    for (int i = 0; i < 8; ++i) padded[size_t(8 + L + i)] = s[size_t(L - 2 - i)];
    int sframes = 1 + (int(padded.size()) - kNfft) / kHop;
    std::vector<float> re, im;
    stft_16(padded, sframes, re, im);
    s_stft_out.assign(size_t(2 * kBins) * sframes, 0.0f);
    for (int k = 0; k < kBins; ++k)
      for (int f = 0; f < sframes; ++f) {
        s_stft_out[size_t(k) * sframes + f] = re[size_t(k) * sframes + f];
        s_stft_out[size_t(kBins + k) * sframes + f] = im[size_t(k) * sframes + f];
      }
    (void)uv_state;
  }

  std::vector<float> decode(const std::vector<float>& mel, int frames,
                            const std::vector<float>& phase_rand,
                            const std::vector<float>& noise, bool apply_fade,
                            std::vector<float>* stream) {
    std::vector<float> phase_acc_local, uv;
    std::vector<float>& phase_acc = stream ? *stream : phase_acc_local;
    std::vector<float> s_stft;
    // input mel is channel-major [80, frames]; MLX conv is channels-last
    array melc = mx::transpose(from_vec(mel, {1, 80, frames}), {0, 2, 1});
    if (dt != mx::float32) melc = mx::astype(melc, dt);
    source(melc, frames, noise, s_stft, phase_acc, uv, phase_rand.data());
    int L = frames * 480;
    int sfd = 1 + (L + 2 * 8 - kNfft) / kHop;
    if (getenv("HIFT_DUMP")) {
      std::ofstream df(std::string(getenv("HIFT_DUMP")) + "_sstft.f32", std::ios::binary);
      df.write(reinterpret_cast<const char*>(s_stft.data()),
               std::streamsize(s_stft.size() * sizeof(float)));
      std::fprintf(stderr, "dumped s_stft [%d x %d]\n", 2 * kBins, sfd);
    }
    array sa = mx::transpose(from_vec(s_stft, {1, 2 * kBins, sfd}), {0, 2, 1});
    if (dt != mx::float32) sa = mx::astype(sa, dt);

    static const int kUp[3] = {8, 5, 3};
    static const int kUpPad[3] = {4, 3, 2};
    static const int kDn[3] = {15, 3, 1};
    static const int kDnPad[3] = {7, 1, 0};
    static const int kCh[3] = {256, 128, 64};

    array x = conv(melc, pre.w, pre.b, 3);
    for (int s = 0; s < 3; ++s) {
      x = leaky(x, 0.1f);
      x = mx::conv_transpose1d(x, st[s].up.w, kUp[s], kUpPad[s]);
      x = mx::add(x, mx::reshape(mx::astype(st[s].up.b, x.dtype()), {1, 1, -1}));
      if (s == 2) {
        // reflection pad (1, 0) along time
        mx::Shape sh = x.shape();
        // ReflectionPad1d((1, 0)): prepend x[1]
        array b = mx::slice(x, {0, 1, 0}, {sh[0], 2, sh[2]});
        x = mx::concatenate({b, x}, 1);
      }
      if (getenv("HIFT_DEBUG")) {
        mx::Shape xs_ = x.shape();
        auto sd = si_dbg(sa, s);
        std::fprintf(stderr, "stage%d x=[%d] si=[%d]\n", s, xs_[1], sd);
      }
      array si = conv(sa, st[s].dn.w, st[s].dn.b, kDnPad[s], 1, kDn[s]);
      si = resblock(si, st[s].sr, st[s].sr_alpha, st[s].sr_inv, kCh[s]);
      x = mx::add(x, si);
      array acc = resblock(x, st[s].r[0], st[s].r_alpha[0], st[s].r_inv[0], kCh[s]);
      for (int j = 1; j < 3; ++j) {
        acc = mx::add(
            acc, resblock(x, st[s].r[j], st[s].r_alpha[j], st[s].r_inv[j], kCh[s]));
      }
      x = mx::multiply(acc, array(1.0f / 3.0f, x.dtype()));
    }
    x = leaky(x, 0.01f);
    x = conv(x, post.w, post.b, 3);
    mx::Shape sh = x.shape();
    int T = sh[1];   // channels-last: [1, T, 18]
    std::vector<float> xs = to_vec(x);   // [1,T,18]
    if (getenv("HIFT_DUMP")) {
      std::ofstream df(std::string(getenv("HIFT_DUMP")) + "_post.f32", std::ios::binary);
      df.write(reinterpret_cast<const char*>(xs.data()),
               std::streamsize(xs.size() * sizeof(float)));
      std::fprintf(stderr, "post [%d frames x 18]\n", T);
    }
    std::vector<float> re(size_t(kBins) * T), im(size_t(kBins) * T);
    for (int k = 0; k < kBins; ++k)
      for (int t = 0; t < T; ++t) {
        float mag = std::exp(xs[size_t(t) * 2 * kBins + k]);
        mag = std::min(mag, 100.0f);
        float ph = std::sin(xs[size_t(t) * 2 * kBins + kBins + k]);
        re[size_t(k) * T + t] = mag * std::cos(ph);
        im[size_t(k) * T + t] = mag * std::sin(ph);
      }
    std::vector<float> wav;
    istft_16(re, im, T, wav);
    for (auto& v : wav) v = std::fmin(0.99f, std::fmax(-0.99f, v));
    if (apply_fade) {
      int k = std::min(int(trim_fade_v.size()), int(wav.size()));
      for (int i = 0; i < k; ++i) wav[size_t(i)] *= trim_fade_v[size_t(i)];
    }
    return wav;
  }
};

const std::string& HiFT::dtype() const { return impl_->dtype_name; }

HiFT::HiFT() : impl_(new Impl) {}
HiFT::~HiFT() { delete impl_; }

HiFT* HiFT::load(const std::string& bin, const std::string& manifest,
                 const std::string& dtype) {
  auto* h = new HiFT;
  h->impl_->load(bin, manifest, dtype);
  return h;
}

std::vector<float> HiFT::decode(const std::vector<float>& mel, int frames,
                                const std::vector<float>& phase_rand,
                                const std::vector<float>& noise, bool fade,
                                std::vector<float>* stream) {
  return impl_->decode(mel, frames, phase_rand, noise, fade, stream);
}

}  // namespace vocoder
