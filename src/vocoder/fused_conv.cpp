// See fused_conv.h. One thread per output element, no shared staging: at the
// sizes this model uses the tensors are smaller than the launch.
#include "fused_conv.h"

#include <mlx/fast.h>

#include <cstdio>
#include <map>
#include <string>
#include <utility>

namespace mx = mlx::core;
using mx::array;

namespace vocoder {
namespace {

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
array conv_fused_impl(const array& x, const array& w, const array& b,
                      const array& alpha, const array& inv, int pad, int dil,
                      const array* resid, bool snake_on) {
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


}  // namespace

array conv_fused(const array& x, const array& w, const array& b, const array& alpha,
                 const array& inv, int pad, int dil, const array* resid,
                 bool snake_on) {
  return conv_fused_impl(x, w, b, alpha, inv, pad, dil, resid, snake_on);
}

// ------------------------------------------------ causal conv + norm + Mish
namespace {
// The estimator's CausalBlock1D is conv -> LayerNorm(over the channels of one
// time step) -> Mish; the resnet that holds it adds a constant (this resnet's
// own time-embedding projection) after the Mish, and its residual is a third
// convolution. As separate MLX ops that is a zero concat, the conv1d, a bias
// add, the layer_norm, the Mish, the add, and a whole second conv for the
// residual: 10 dispatches per resnet block. Here one threadgroup owns one time
// step and all of its output channels, so the LayerNorm reduction is a warp
// reduction plus one barrier, and all of it is one dispatch.
struct LmKey {
  int T, cin, cout, ks, dil, rk, rcin, rdil, shift, resid, dt;
  bool operator<(const LmKey& o) const {
    if (T != o.T) return T < o.T;
    if (cin != o.cin) return cin < o.cin;
    if (cout != o.cout) return cout < o.cout;
    if (rcin != o.rcin) return rcin < o.rcin;
    if (ks != o.ks) return ks < o.ks;
    if (dil != o.dil) return dil < o.dil;
    if (rk != o.rk) return rk < o.rk;
    if (rdil != o.rdil) return rdil < o.rdil;
    if (shift != o.shift) return shift < o.shift;
    if (resid != o.resid) return resid < o.resid;
    return dt < o.dt;
  }
};

std::string lm_src(const LmKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, CIN = __CIN__, COUT = __COUT__;
  constexpr int KS = __KS__, DIL = __DIL__, PAD = (KS - 1) * DIL;
  // The residual convolution reads its own input tensor, so its channel count
  // is not the main convolution's (the down/up resnets go 320->176 and 352->176).
  constexpr int RK = __RK__, RIN = __RIN__, RDIL = __RDIL__, RPAD = (RK - 1) * RDIL;
  constexpr int SHIFT = __SHIFT__, RESID = __RESID__;
  constexpr int W = 128;
  constexpr int NO = (COUT + W - 1) / W;
  const int t = thread_position_in_grid.x / W;
  const int tid = thread_position_in_grid.x - t * W;
  threadgroup float sh_sum[W / 32];
  threadgroup float sh_sq[W / 32];
  if (t >= TT) return;
  float val[NO];
  float psum = 0.f, psq = 0.f;
  for (int oi = 0; oi < NO; ++oi) {
    const int o = tid + oi * W;
    float acc = 0.f;
    if (o < COUT) {
      acc = float(k_b[o]);
      // Weight layout is [ks, cin, cout]: the 32 lanes of a warp hold 32
      // consecutive output channels, so each (k, c) load is one coalesced cache
      // line for the whole warp. With the conv's native [cout, ks, cin] layout
      // every lane reads a different line 1 KB apart, which was most of this
      // kernel's cost.
      for (int k = 0; k < KS; ++k) {
        const int ts = t + k * DIL - PAD;
        if (ts < 0) continue;  // causal: only the start can fall outside
        const int xbase = ts * CIN;
        const int wbase = k * (CIN * COUT) + o;
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int c = 0;
        for (; c + 3 < CIN; c += 4) {
          a0 += float(k_x[xbase + c + 0]) * float(k_w[wbase + (c + 0) * COUT]);
          a1 += float(k_x[xbase + c + 1]) * float(k_w[wbase + (c + 1) * COUT]);
          a2 += float(k_x[xbase + c + 2]) * float(k_w[wbase + (c + 2) * COUT]);
          a3 += float(k_x[xbase + c + 3]) * float(k_w[wbase + (c + 3) * COUT]);
        }
        for (; c < CIN; ++c)
          a0 += float(k_x[xbase + c]) * float(k_w[wbase + c * COUT]);
        acc += (a0 + a1) + (a2 + a3);
      }
    }
    val[oi] = acc;
    psum += acc;
    psq += acc * acc;
  }
  // One SIMD-group reduction per warp, one warp-leader write, one barrier: the
  // statistics are over all output channels of this time step.
  const float ws = simd_sum(psum), wq = simd_sum(psq);
  if (tid % 32 == 0) {
    sh_sum[tid / 32] = ws;
    sh_sq[tid / 32] = wq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f, totq = 0.f;
  for (int i = 0; i < W / 32; ++i) {
    tot += sh_sum[i];
    totq += sh_sq[i];
  }
  const float mean = tot / float(COUT);
  const float rstd = rsqrt(totq / float(COUT) - mean * mean + __EPS__);
  for (int oi = 0; oi < NO; ++oi) {
    const int o = tid + oi * W;
    if (o >= COUT) continue;
    float y = (val[oi] - mean) * rstd * float(k_lnw[o]) + float(k_lnb[o]);
    const float sp = y > 20.f ? y : log(1.f + exp(y));  // softplus
    y = y * tanh(sp);                                   // Mish
    if (SHIFT) y += float(k_shift[o]);
    if (RESID) {
      float ra = float(k_rb[o]);
      for (int k = 0; k < RK; ++k) {
        const int ts = t + k * RDIL - RPAD;
        if (ts < 0) continue;
        const int xbase = ts * RIN;
        const int wbase = k * (RIN * COUT) + o;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        int c = 0;
        for (; c + 3 < RIN; c += 4) {
          s0 += float(k_rx[xbase + c + 0]) * float(k_rw[wbase + (c + 0) * COUT]);
          s1 += float(k_rx[xbase + c + 1]) * float(k_rw[wbase + (c + 1) * COUT]);
          s2 += float(k_rx[xbase + c + 2]) * float(k_rw[wbase + (c + 2) * COUT]);
          s3 += float(k_rx[xbase + c + 3]) * float(k_rw[wbase + (c + 3) * COUT]);
        }
        for (; c < RIN; ++c)
          s0 += float(k_rx[xbase + c]) * float(k_rw[wbase + c * COUT]);
        ra += (s0 + s1) + (s2 + s3);
      }
      y += ra;
    }
    k_out[t * COUT + o] = __TY__(y);
  }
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
  sub("__RK__", std::to_string(c.rk));
  sub("__RIN__", std::to_string(c.rcin));
  sub("__RDIL__", std::to_string(c.rdil));
  sub("__SHIFT__", std::to_string(c.shift));
  sub("__RESID__", std::to_string(c.resid));
  sub("__TY__", ty);
  char e[32];
  std::snprintf(e, sizeof e, "%.9ef", c.dt == 2 ? 1e-12f : 1e-5f);
  sub("__EPS__", e);
  return s;
}

array conv_ln_mish_impl(const array& x, const array& w, const array& b,
                        const array& lnw, const array& lnb, const array* shift,
                        float eps, const array* rx, const array* rw,
                        const array* rb, int rdil) {
  // Weight layout: [ks, cin, cout] (transposed at load, see flow.cpp).
  const int T = x.shape(1), ks = w.shape(0), cin = w.shape(1), cout = w.shape(2);
  const bool resid = rw != nullptr;
  const int rk = resid ? rw->shape(0) : 0;
  const int rcin = resid ? rx->shape(2) : 0;
  static std::map<LmKey, mx::fast::CustomKernelFunction> cache;
  LmKey key{T, cin, cout, ks, 1, rk, rcin, resid ? rdil : 1, shift ? 1 : 0,
            resid ? 1 : 0, eps < 1e-8f ? 2 : 1};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = x.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_lm_t" + std::to_string(T) + "_" + std::to_string(cin) +
                       "_" + std::to_string(cout) + "_k" + std::to_string(ks) + "d" +
                       std::to_string(1) + "r" + std::to_string(rk) + "_" +
                       std::to_string(rcin) + "d" + std::to_string(key.rdil) + "_" +
                       std::to_string(key.shift) +
                       std::to_string(key.resid) + "_" + ty;
    it = cache
             .emplace(key, mx::fast::metal_kernel(
                               name,
                               {"k_x", "k_w", "k_b", "k_lnw", "k_lnb", "k_shift",
                                "k_rx", "k_rw", "k_rb"},
                               {"k_out"}, lm_src(key, ty), "", true, false))
             .first;
  }
  static std::map<std::pair<int, int>, array> zeros;
  auto z = [&](int n) {
    auto zi = zeros.find({n, key.dt});
    if (zi == zeros.end())
      zi = zeros.emplace(std::pair<int, int>{n, key.dt}, mx::zeros({n}, x.dtype())).first;
    return zi->second;
  };
  const array& sh = shift ? *shift : z(cout);
  const array& rx_ = resid ? *rx : z(1);
  const array& rw_ = resid ? *rw : z(1);
  const array& rb_ = resid && rb ? *rb : z(cout);
  return it->second({x, w, b, lnw, lnb, sh, rx_, rw_, rb_}, {{1, T, cout}}, {x.dtype()},
                    {T * 128, 1, 1}, {128, 1, 1}, {}, std::nullopt, false,
                    mx::default_stream(mx::Device::gpu))[0];
}

// ------------------------------------------------------ LayerNorm + Mish
// y[t,o] = mish(ln(x + bias))[t,o] + shift[o] + resid[t,o], one dispatch, one
// threadgroup per time step. This is the tail of a CausalBlock1D; it is split
// out so the convolution in front of it can stay MLX's conv1d (unfold + GEMM),
// which parallelises better than a per-time-step kernel at these shapes
// (measured: see the README's resnet table).
struct NmKey {
  int T, c, shift, resid, dt;
  bool operator<(const NmKey& o) const {
    if (T != o.T) return T < o.T;
    if (c != o.c) return c < o.c;
    if (shift != o.shift) return shift < o.shift;
    if (resid != o.resid) return resid < o.resid;
    return dt < o.dt;
  }
};

std::string nm_src(const NmKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, C = __C__;
  constexpr int SHIFT = __SHIFT__, RESID = __RESID__;
  constexpr int W = 128;
  constexpr int NO = (C + W - 1) / W;
  const int t = thread_position_in_grid.x / W;
  const int tid = thread_position_in_grid.x - t * W;
  threadgroup float sh_sum[W / 32];
  threadgroup float sh_sq[W / 32];
  threadgroup float sh_mean[1];
  threadgroup float sh_rstd[1];
  if (t >= TT) return;
  float val[NO];
  float psum = 0.f, psq = 0.f;
  for (int oi = 0; oi < NO; ++oi) {
    const int o = tid + oi * W;
    const float v = (o < C) ? float(k_x[t * C + o]) + float(k_b[o]) : 0.f;
    val[oi] = v;
    psum += v;
    psq += v * v;
  }
  const float ws = simd_sum(psum), wq = simd_sum(psq);
  if (tid % 32 == 0) {
    sh_sum[tid / 32] = ws;
    sh_sq[tid / 32] = wq;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f, totq = 0.f;
  for (int i = 0; i < W / 32; ++i) {
    tot += sh_sum[i];
    totq += sh_sq[i];
  }
  const float mean = tot / float(C);
  if (tid == 0) {
    sh_mean[0] = mean;
    sh_rstd[0] = rsqrt(totq / float(C) - mean * mean + __EPS__);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float mu = sh_mean[0], rs = sh_rstd[0];
  for (int oi = 0; oi < NO; ++oi) {
    const int o = tid + oi * W;
    if (o >= C) continue;
    float y = (val[oi] - mu) * rs * float(k_lnw[o]) + float(k_lnb[o]);
    const float sp = y > 20.f ? y : log(1.f + exp(y));
    y = y * tanh(sp);
    if (SHIFT) y += float(k_shift[o]);
    if (RESID) y += float(k_resid[t * C + o]);
    k_out[t * C + o] = __TY__(y);
  }
)";
  auto sub = [&s](const std::string& k, const std::string& v) {
    for (size_t i = s.find(k); i != std::string::npos; i = s.find(k, i + v.size()))
      s.replace(i, k.size(), v);
  };
  sub("__TT__", std::to_string(c.T));
  sub("__C__", std::to_string(c.c));
  sub("__SHIFT__", std::to_string(c.shift));
  sub("__RESID__", std::to_string(c.resid));
  sub("__TY__", ty);
  char e[32];
  std::snprintf(e, sizeof e, "%.9ef", c.dt == 2 ? 1e-12f : 1e-5f);
  sub("__EPS__", e);
  return s;
}

array norm_mish_impl(const array& x, const array& b, const array& lnw, const array& lnb,
                     const array* shift, float eps, const array* resid) {
  const int T = x.shape(1), C = x.shape(2);
  static std::map<NmKey, mx::fast::CustomKernelFunction> cache;
  NmKey key{T, C, shift ? 1 : 0, resid ? 1 : 0, eps < 1e-8f ? 2 : 1};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = x.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_nm_t" + std::to_string(T) + "_c" + std::to_string(C) + "_" +
                       std::to_string(key.shift) + std::to_string(key.resid) + "_" + ty;
    it = cache
             .emplace(key, mx::fast::metal_kernel(
                               name, {"k_x", "k_b", "k_lnw", "k_lnb", "k_shift", "k_resid"},
                               {"k_out"}, nm_src(key, ty), "", true, false))
             .first;
  }
  static std::map<std::pair<int, int>, array> zeros;
  auto z = [&](int n) {
    auto zi = zeros.find({n, key.dt});
    if (zi == zeros.end())
      zi = zeros.emplace(std::pair<int, int>{n, key.dt}, mx::zeros({n}, x.dtype())).first;
    return zi->second;
  };
  const array& sh = shift ? *shift : z(C);
  const array& rs = resid ? *resid : z(T * C);
  return it->second({x, b, lnw, lnb, sh, rs}, {{1, T, C}}, {x.dtype()}, {T * 128, 1, 1},
                    {128, 1, 1}, {}, std::nullopt, false,
                    mx::default_stream(mx::Device::gpu))[0];
}

}  // namespace

array conv_ln_mish(const array& x, const array& w, const array& b, const array& lnw,
                   const array& lnb, const array* shift, float eps, const array* rx,
                   const array* rw, const array* rb, int rdil) {
  return conv_ln_mish_impl(x, w, b, lnw, lnb, shift, eps, rx, rw, rb, rdil);
}

array norm_mish(const array& x, const array& b, const array& lnw, const array& lnb,
                const array* shift, float eps, const array* resid) {
  return norm_mish_impl(x, b, lnw, lnb, shift, eps, resid);
}

}  // namespace vocoder
