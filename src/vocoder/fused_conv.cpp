// See fused_conv.h. One thread per output element, no shared staging: at the
// sizes this model uses the tensors are smaller than the launch.
#include "fused_conv.h"

#include <mlx/fast.h>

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

}  // namespace vocoder
