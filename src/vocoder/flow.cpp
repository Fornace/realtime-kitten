// student_w4 MeanFlow: audio tokens -> 80-bin mel (MLX / Metal).
//
// See flow.h for the structure. Every weight is stored by the name the released
// archive gives it, so binding is checkable against
// scripts/export_flow_weights.py without a translation table.
//
// Layouts: MLX conv1d wants channels-last ([1, T, C]) and a [C_out, k, C_in]
// weight, matmul wants [in, out]. The loader transposes once; the forward pass
// is channels-last throughout and only transposes the final mel.

#include "flow.h"

#include "fused_conv.h"

#include <mlx/fast.h>
#include <mlx/mlx.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace mx = mlx::core;
using mx::array;

namespace vocoder {
namespace {

// LayerNorm epsilons, straight from the module definitions.
constexpr float kEpsConformer = 1e-12f;  // ConformerEncoderLayer norms
constexpr float kEpsEmbed = 1e-5f;       // LinearNoSubsampling, after_norm
constexpr float kEpsEstimator = 1e-5f;   // CausalBlock1D, transformer norms

// ---------------------------------------------------------------- primitives

struct Linear {
  array w = array(0.0f);  // [in, out]
  array b = array(0.0f);  // [out]
  bool has_bias = false;
};

struct Conv {
  array w = array(0.0f);  // [out, k, in]
  array b = array(0.0f);  // [out]
  int k = 1;
  int dil = 1;
};

mx::Dtype dtype_of(const std::string& name) {
  if (name == "f32") return mx::float32;
  if (name == "f16") return mx::float16;
  if (name == "bf16") return mx::bfloat16;
  throw std::runtime_error("unknown dtype " + name);
}

size_t dtype_size(mx::Dtype t) {
  switch (t) {
    case mx::float32: return 4;
    case mx::float16: return 2;
    case mx::bfloat16: return 2;
    default: throw std::runtime_error("unsupported dtype in weights");
  }
}

// BitNet 8-bit per-row activation quantiser (inference value of the STE).
array q8(const array& x) {
  mx::Dtype dt = x.dtype();
  array amax = mx::max(mx::abs(x), std::vector<int>{-1}, true);
  array scale = mx::divide(array(127.0f, dt),
                          mx::maximum(amax, array(1e-5f, dt)));
  array q = mx::round(mx::multiply(x, scale));
  q = mx::clip(q, array(-128.0f, dt), array(127.0f, dt));
  return mx::divide(q, scale);
}

inline array act(const array& x, bool quant) { return quant ? q8(x) : x; }

// x @ W + bias: the bias rides along in addmm as a stride-0 broadcast operand,
// so the projection and its bias are one dispatch instead of two.
inline array linear(const array& x, const Linear& L, bool quant) {
  array a = act(x, quant);
  if (!L.has_bias) return mx::matmul(a, L.w);
  mx::Shape cs = a.shape();
  cs.back() = L.b.shape(0);
  return mx::addmm(mx::broadcast_to(L.b, cs), a, L.w);
}

// x + linear(y): addmm keeps the residual and the projection in one kernel.
inline array linear_residual(const array& x, const array& y, const Linear& L,
                             bool quant) {
  array r = mx::addmm(x, act(y, quant), L.w);
  return L.has_bias ? mx::add(r, L.b) : r;
}

inline array ln(const array& x, const array& w, const array& b, float eps) {
  return mx::fast::layer_norm(x, w, b, eps);
}

// -------------------------------------------------------------- fused GEMM
// Activation applied to the projection output inside the fused kernel. GELU is
// what the estimator's transformer blocks use, SiLU is what the encoder's FF
// block uses; both are one dispatch instead of a three-to-five op chain.
enum FuseAct { kActNone = 0, kActGelu = 1, kActSilu = 2 };

// One Metal kernel for (normalise -> projection -> bias [+activation]
// [+residual]), which is what every projection in this model is. Measured
// against the same work as separate MLX ops at T=18, fp16, warm:
//
//   176->1056 (+ln)          17.0 -> 10.8 us
//   176->704  (+ln +gelu)    26.3 -> 10.5 us
//   352->176  (+residual)    17.2 ->  8.8 us
//   704->176  (+residual)    18.0 -> 12.9 us
//
// One thread per output, no shared staging: at these sizes the tensors are
// smaller than the launch, so a tiled GEMM's barriers cost more than the
// arithmetic (measured 2.9 us per k-block of staging + barrier). Only the
// normalisation statistics need shared memory, and one barrier.
struct FuseKey {
  int T, K, N, rt, ln, act, resid, dt;
  bool operator<(const FuseKey& o) const {
    if (T != o.T) return T < o.T;
    if (K != o.K) return K < o.K;
    if (N != o.N) return N < o.N;
    if (rt != o.rt) return rt < o.rt;
    if (ln != o.ln) return ln < o.ln;
    if (act != o.act) return act < o.act;
    if (resid != o.resid) return resid < o.resid;
    return dt < o.dt;
  }
};

std::string fuse_src(const FuseKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, KK = __KK__, NN = __NN__;
  constexpr int RT = __RT__;
  const int LN = __LN__, ACT = __ACT__, RESID = __RESID__;
  const int gid = thread_position_in_grid.x;
  // A threadgroup can touch up to 2*RT rows (two row groups when NN is not a
  // multiple of 128), so allow for 4.
  threadgroup float sh_mean[4];
  threadgroup float sh_rstd[4];
  threadgroup float sh_sum[4];
  threadgroup float sh_sq[4];
  // Exact-erf GELU: MSL has no erf, so Abramowitz-Stegun 7.1.26, |err| < 1.5e-7.
  auto gelu_of = [](float v) {
    const float z = v * 0.70710678118654752f;
    const float t = 1.f / (1.f + 0.3275911f * fabs(z));
    const float p = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    float e = 1.f - p * exp(-z * z);
    if (z < 0.f) e = -e;
    return 0.5f * v * (1.f + e);
  };
  const int wg = gid / 128;   // threadgroup index
  const int tid = gid - wg * 128;
  // A threadgroup covers one row of the output, or two when NN is not a
  // multiple of 128. It walks each needed row together - KK/128 values per
  // thread - instead of putting KK sequential loads on TT threads of every
  // block, which was most of this kernel's cost.
  const int r0 = RT * ((wg * 128) / NN);
  int r1 = RT * ((wg * 128 + 127) / NN) + (RT - 1);
  if (r1 > TT - 1) r1 = TT - 1;
  if (LN) {
    for (int rr = r0; rr <= r1; ++rr) {
      float ps = 0.f, pq = 0.f;
      for (int k = tid; k < KK; k += 128) {
        const float v = float(k_x[rr * KK + k]);
        ps += v;
        pq += v * v;
      }
      const float ws = simd_sum(ps), wq = simd_sum(pq);
      if (tid % 32 == 0) {
        sh_sum[tid / 32] = ws;
        sh_sq[tid / 32] = wq;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      float tot = 0.f, totq = 0.f;
      for (int i = 0; i < 4; ++i) {
        tot += sh_sum[i];
        totq += sh_sq[i];
      }
      const float mean = tot / float(KK);
      if (tid == 0) {
        sh_mean[rr - r0] = mean;
        sh_rstd[rr - r0] = rsqrt(totq / float(KK) - mean * mean + __EPS__);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }
  // One thread per output: the tensors are smaller than the launch, so a tiled
  // GEMM's staging and barriers cost more than the arithmetic. Each thread
  // walks the whole K with four independent accumulators.
  const int rowb = gid / NN;
  const int col = gid - rowb * NN;
  if (rowb * RT >= TT) return;
  // RT rows share every weight load: the traffic is what a projection costs, so
  // two rows halve it. The accumulators stay in registers with independent
  // chains, one per row and two per row for the k unrolling.
  float acc[RT];
  for (int t = 0; t < RT; ++t) acc[t] = float(k_bias[col]);
  int k = 0;
  for (; k + 1 < KK; k += 2) {
    const float w0 = float(k_w[(k + 0) * NN + col]);
    const float w1 = float(k_w[(k + 1) * NN + col]);
    for (int t = 0; t < RT; ++t) {
      const int row = rowb * RT + t;
      const float mu = LN ? sh_mean[row - r0] : 0.f;
      const float rs = LN ? sh_rstd[row - r0] : 1.f;
      const int rk = row * KK + k;
      float v0 = float(k_x[rk + 0]);
      float v1 = float(k_x[rk + 1]);
      if (LN) {
        v0 = (v0 - mu) * rs * float(k_lnw[k + 0]) + float(k_lnb[k + 0]);
        v1 = (v1 - mu) * rs * float(k_lnw[k + 1]) + float(k_lnb[k + 1]);
      }
      acc[t] += v0 * w0 + v1 * w1;
    }
  }
  for (; k < KK; ++k) {
    const float w = float(k_w[k * NN + col]);
    for (int t = 0; t < RT; ++t) {
      const int row = rowb * RT + t;
      const float mu = LN ? sh_mean[row - r0] : 0.f;
      const float rs = LN ? sh_rstd[row - r0] : 1.f;
      float v = float(k_x[row * KK + k]);
      if (LN) v = (v - mu) * rs * float(k_lnw[k]) + float(k_lnb[k]);
      acc[t] += v * w;
    }
  }
  for (int t = 0; t < RT; ++t) {
    const int row = rowb * RT + t;
    float v = acc[t];
    if (RESID) v += float(k_resid[row * NN + col]);
    if (ACT == 1) v = gelu_of(v);
    if (ACT == 2) v = v / (1.f + exp(-v));
    out[row * NN + col] = __TY__(v);
  }
)";
  auto sub = [&s](const std::string& k, const std::string& v) {
    for (size_t i = s.find(k); i != std::string::npos; i = s.find(k, i + v.size()))
      s.replace(i, k.size(), v);
  };
  sub("__TT__", std::to_string(c.T));
  sub("__KK__", std::to_string(c.K));
  sub("__NN__", std::to_string(c.N));
  sub("__RT__", std::to_string(c.rt));
  sub("__LN__", std::to_string(c.ln));
  sub("__ACT__", std::to_string(c.act));
  sub("__RESID__", std::to_string(c.resid));
  char e[32];
  std::snprintf(e, sizeof e, "%.9ef", c.ln == 2 ? 1e-12f : 1e-5f);
  sub("__EPS__", e);
  sub("__TY__", ty);
  return s;
}

// x [T, K] (fp16/fp32) -> [T, N]; lnw/lnb may be null; resid may be null.
bool verbose() {
  static const bool v = std::getenv("FLOW_VERBOSE") != nullptr;
  return v;
}

// FLOW_NOFUSE=1 forces every fused projection/attention/conv back to the plain
// MLX op path, which is what the fused kernels are checked against.
bool nofuse() {
  static const bool v = std::getenv("FLOW_NOFUSE") != nullptr;
  return v;
}

// FLOW_RT selects how many output rows each thread of the fused projection
// kernel accumulates (1 or 2). Two rows halve the weight traffic - a projection
// re-reads its weight matrix once per row - but measured 13% slower on the whole
// chunk (7.86 vs 8.89 ms): at T=18 the kernel is latency-bound, not
// bandwidth-bound, and the extra accumulators cost more than the traffic.
int rows_per_thread() {
  static const int v = [] {
    const char* e = std::getenv("FLOW_RT");
    return e ? std::atoi(e) : 1;
  }();
  return v;
}

// FLOW_MLX_CONV=1 routes the estimator's causal convolutions through MLX's
// conv1d (unfold + GEMM) with norm_mish behind it, instead of the single-dispatch
// conv_ln_mish. Both are measured; see the README's resnet table.
bool mlx_conv() {
  static const bool v = std::getenv("FLOW_MLX_CONV") != nullptr;
  return v;
}

// FLOW_ATTN_MAX overrides the time-step gate of the hand-written attention
// kernels (see tblock), for measuring the crossover.
int attn_max_default(int fallback) {
  static const int v = [fallback]() {
    const char* e = std::getenv("FLOW_ATTN_MAX");
    return e ? std::atoi(e) : fallback;
  }();
  return v;
}

array fused_gemm(const array& x, const array* lnw, const array* lnb, const Linear& L,
                 const array* resid, int act, float eps) {
  const int T = x.shape(0), K = x.shape(1), N = L.w.shape(1);
  const bool is_ln = lnw != nullptr;
  // Two rows per thread halve the weight traffic; odd row counts fall back to
  // one row per thread so the grid stays a plain T x N rectangle.
  const bool rt2 = rows_per_thread() >= 2 && (T % 2) == 0;
  static std::map<FuseKey, mx::fast::CustomKernelFunction> cache;
  FuseKey key{T, K, N, rt2 ? 2 : 1, is_ln ? (eps < 1e-8f ? 2 : 1) : 0, act,
              resid ? 1 : 0, int(x.dtype() == mx::float16 ? 0 : 1)};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = x.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_fuse_t" + std::to_string(T) + "_k" + std::to_string(K) +
                       "_n" + std::to_string(N) + "_" + std::to_string(key.rt) +
                       std::to_string(key.ln) + std::to_string(key.act) +
                       std::to_string(key.resid) + "_" + ty;
    const std::string src = fuse_src(key, ty);
    if (const char* dump = std::getenv("FLOW_DUMP_KERNEL")) {
      std::ofstream f(dump, std::ios::app);
      f << "// name " << name << "\n" << src << "\n";
    }
    it = cache
             .emplace(key, mx::fast::metal_kernel(
                               name, {"k_x", "k_lnw", "k_lnb", "k_w", "k_bias", "k_resid"}, {"out"},
                               src, "", true, false))
             .first;
  }
  static array one = mx::zeros({1}, mx::float16);
  static array one32 = mx::zeros({1}, mx::float32);
  static std::map<std::pair<int, int>, array> zeros;  // (N, dtype) -> zeros
  const array& d = x.dtype() == mx::float16 ? one : one32;
  // MLX declares a size-1 array as a scalar kernel argument, so every operand
  // the kernel indexes has to be a real vector.
  array bias = L.b;
  if (!L.has_bias || L.b.size() < N) {
    auto zi = zeros.find({N, key.dt});
    if (zi == zeros.end())
      zi = zeros.emplace(std::pair<int, int>{N, key.dt},
                         mx::zeros({N}, x.dtype())).first;
    bias = zi->second;
  }
  const long threads = rt2 ? long(T / 2) * long(N) : long(T) * long(N);
  array out = it->second({x, is_ln ? *lnw : d, is_ln ? *lnb : d, L.w, bias,
                          resid ? *resid : d},
                         {{T, N}}, {x.dtype()},
                         {int(((threads + 127) / 128) * 128), 1, 1}, {128, 1, 1}, {},
                         std::nullopt, verbose(),
                         mx::default_stream(mx::Device::gpu))[0];
  return out;
}

// ------------------------------------------------------------ fused attention
// softmax(q k^T) v over this block's heads, then the output projection and the
// residual, in one dispatch. q|k|v arrive concatenated from the fused
// projection, so this also removes the three column slices. One thread per
// (head, row) for the attention; the whole block in one threadgroup because
// every row of the output projection needs every row of the attention result.
struct AttnKey {
  int T, H, dk, C, dt;
  bool operator<(const AttnKey& o) const {
    if (T != o.T) return T < o.T;
    if (H != o.H) return H < o.H;
    if (dk != o.dk) return dk < o.dk;
    if (C != o.C) return C < o.C;
    return dt < o.dt;
  }
};

std::string attn_src(const AttnKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, HH = __HH__, DK = __DK__;
  constexpr int AW = HH * DK;
  constexpr int QKV = 3 * AW;
  const int gid = thread_position_in_grid.x;
  const int lane = gid % 32;
  const int warp = gid / 32;
  const int h = warp / TT;
  const int r = warp - h * TT;
  if (h >= HH || r >= TT) return;
  const int qoff = h * DK;
  const int koff = AW + h * DK;
  const int voff = 2 * AW + h * DK;
  const int qbase = r * QKV + qoff;
  const int mya = lane < DK ? lane : -1;
  const int myb = lane + 32 < DK ? lane + 32 : -1;
  // Three passes over the keys, each one SIMD-group reduction: the max, the
  // normaliser, then the weighted sum. Recomputing the score costs two
  // multiply-adds per lane, far less than staging a [T] row per warp.
  float mx = -1e30f;
  for (int j = 0; j < TT; ++j) {
    const int kb = j * QKV + koff;
    float p = 0.f;
    if (mya >= 0) p += float(k_qkv[qbase + mya]) * float(k_qkv[kb + mya]);
    if (myb >= 0) p += float(k_qkv[qbase + myb]) * float(k_qkv[kb + myb]);
    mx = max(mx, simd_sum(p));
  }
  float sum = 0.f;
  for (int j = 0; j < TT; ++j) {
    const int kb = j * QKV + koff;
    float p = 0.f;
    if (mya >= 0) p += float(k_qkv[qbase + mya]) * float(k_qkv[kb + mya]);
    if (myb >= 0) p += float(k_qkv[qbase + myb]) * float(k_qkv[kb + myb]);
    sum += exp(simd_sum(p) - mx);
  }
  const float inv = 1.f / sum;
  float a0 = 0.f, a1 = 0.f;
  for (int j = 0; j < TT; ++j) {
    const int kb = j * QKV + koff;
    float p = 0.f;
    if (mya >= 0) p += float(k_qkv[qbase + mya]) * float(k_qkv[kb + mya]);
    if (myb >= 0) p += float(k_qkv[qbase + myb]) * float(k_qkv[kb + myb]);
    const float pj = exp(simd_sum(p) - mx) * inv;
    const int vb = j * QKV + voff;
    if (mya >= 0) a0 += pj * float(k_qkv[vb + mya]);
    if (myb >= 0) a1 += pj * float(k_qkv[vb + myb]);
  }
  const int obase = r * AW + qoff;
  if (mya >= 0) k_out[obase + mya] = __TY__(a0);
  if (myb >= 0) k_out[obase + myb] = __TY__(a1);
)";
  auto sub = [&s](const std::string& k, const std::string& v) {
    for (size_t i = s.find(k); i != std::string::npos; i = s.find(k, i + v.size()))
      s.replace(i, k.size(), v);
  };
  sub("__TT__", std::to_string(c.T));
  sub("__HH__", std::to_string(c.H));
  sub("__DK__", std::to_string(c.dk));
  sub("__TY__", ty);
  return s;
}

// qkv [T, 3*H*dk] -> softmax(q k^T / sqrt(dk)) v as [T, H*dk]. The output
// projection stays a separate multi-threadgroup dispatch: one threadgroup
// cannot pull a [H*dk, C] weight matrix out of L2 fast enough (measured: the
// projection inside this kernel cost more than the MLX ops it replaced).
array fused_attn(const array& qkv, int heads, int dk) {
  const int T = qkv.shape(0);
  static std::map<AttnKey, mx::fast::CustomKernelFunction> cache;
  AttnKey key{T, heads, dk, 0, int(qkv.dtype() == mx::float16 ? 0 : 1)};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = qkv.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_attn_t" + std::to_string(T) + "_h" + std::to_string(heads) +
                       "_d" + std::to_string(dk) + "_" + ty;
    it = cache
             .emplace(key, mx::fast::metal_kernel(name, {"k_qkv"}, {"k_out"},
                                                 attn_src(key, ty), "", true, false))
             .first;
  }
  // One warp per (head, row), 32 lanes splitting the head dimension.
  const long warps = long(heads) * long(T);
  return it->second({qkv}, {{T, heads * dk}}, {qkv.dtype()},
                    {int(((warps * 32 + 127) / 128) * 128), 1, 1}, {128, 1, 1}, {},
                    std::nullopt, false, mx::default_stream(mx::Device::gpu))[0];
}

// -------------------------------------------------- fused conformer attention
// Relative-position attention over this layer's heads, in one dispatch:
//
//   y[i] = softmax_j( (q_i+u_h).k_j + (q_i+v_h).p[(T-1)+j-i] ) . v_j
//
// Row (T-1)+j-i is exactly what the Conformer's rel_shift picks out of the
// projected position table (see the rel_shift derivation in the README), so the
// shift, the two score matmuls, the softmax and the weighted sum all leave the
// graph. One warp per (head, row) with the head dimension split over the lanes,
// like fused_attn, plus the relative-position dot.
struct EncAttnKey {
  int T, H, dk, dt;
  bool operator<(const EncAttnKey& o) const {
    if (T != o.T) return T < o.T;
    if (H != o.H) return H < o.H;
    if (dk != o.dk) return dk < o.dk;
    return dt < o.dt;
  }
};

std::string enc_attn_src(const EncAttnKey& c, const char* ty) {
  std::string s = R"(
  constexpr int TT = __TT__, HH = __HH__, DK = __DK__;
  constexpr int CC = HH * DK;
  constexpr int QKV = 3 * CC;
  const int gid = thread_position_in_grid.x;
  const int lane = gid % 32;
  const int warp = gid / 32;
  const int h = warp / TT;
  const int i = warp - h * TT;
  if (h >= HH || i >= TT) return;
  const int da = lane < DK ? lane : -1;
  const int db = lane + 32 < DK ? lane + 32 : -1;
  const int qrow = i * QKV + h * DK;
  const int hoff = h * DK;
  float qa = 0.f, qb = 0.f;
  if (da >= 0) qa = float(k_qkv[qrow + da]);
  if (db >= 0) qb = float(k_qkv[qrow + db]);
  // pos_bias_u is the first half of k_uv, pos_bias_v the second.
  float ua = 0.f, ub = 0.f, va = 0.f, vb = 0.f;
  if (da >= 0) {
    ua = float(k_uv[hoff + da]);
    va = float(k_uv[CC + hoff + da]);
  }
  if (db >= 0) {
    ub = float(k_uv[hoff + db]);
    vb = float(k_uv[CC + hoff + db]);
  }
  // Scores stay in registers: recomputing the two dots of a key in a third pass
  // would cost more than the TT floats of private storage. One SIMD-group
  // reduction per key.
  float sc[TT];
  float mx = -1e30f;
  for (int j = 0; j < TT; ++j) {
    const int krow = j * QKV + CC + hoff;
    const int prow = (TT - 1 + j - i) * CC + hoff;
    float acc = 0.f;
    if (da >= 0)
      acc += (qa + ua) * float(k_qkv[krow + da]) + (qa + va) * float(k_pos[prow + da]);
    if (db >= 0)
      acc += (qb + ub) * float(k_qkv[krow + db]) + (qb + vb) * float(k_pos[prow + db]);
    const float v = simd_sum(acc);
    sc[j] = v;
    mx = max(mx, v);
  }
  float sum = 0.f;
  for (int j = 0; j < TT; ++j) sum += exp(sc[j] - mx);
  const float inv = 1.f / sum;
  float oa = 0.f, ob = 0.f;
  for (int j = 0; j < TT; ++j) {
    const float pj = exp(sc[j] - mx) * inv;
    const int vrow = j * QKV + 2 * CC + hoff;
    if (da >= 0) oa += pj * float(k_qkv[vrow + da]);
    if (db >= 0) ob += pj * float(k_qkv[vrow + db]);
  }
  const int orow = i * CC + hoff;
  if (da >= 0) k_out[orow + da] = __TY__(oa);
  if (db >= 0) k_out[orow + db] = __TY__(ob);
)";
  auto sub = [&s](const std::string& k, const std::string& v) {
    for (size_t i = s.find(k); i != std::string::npos; i = s.find(k, i + v.size()))
      s.replace(i, k.size(), v);
  };
  sub("__TT__", std::to_string(c.T));
  sub("__HH__", std::to_string(c.H));
  sub("__DK__", std::to_string(c.dk));
  sub("__TY__", ty);
  return s;
}

// qkv [T, 3C] -> attention output [T, C]. pos is the projected relative-position
// table [2T-1, C]; uv is [pos_bias_u, pos_bias_v] flattened, [2C].
array fused_enc_attn(const array& qkv, const array& pos, const array& uv, int heads,
                     int dk) {
  const int T = qkv.shape(0);
  static std::map<EncAttnKey, mx::fast::CustomKernelFunction> cache;
  EncAttnKey key{T, heads, dk, int(qkv.dtype() == mx::float16 ? 0 : 1)};
  auto it = cache.find(key);
  if (it == cache.end()) {
    const char* ty = qkv.dtype() == mx::float16 ? "half" : "float";
    std::string name = "voc_encattn_t" + std::to_string(T) + "_h" +
                       std::to_string(heads) + "_d" + std::to_string(dk) + "_" + ty;
    it = cache
             .emplace(key, mx::fast::metal_kernel(name, {"k_qkv", "k_pos", "k_uv"},
                                                 {"k_out"}, enc_attn_src(key, ty), "",
                                                 true, false))
             .first;
  }
  const long warps = long(heads) * long(T);
  return it->second({qkv, pos, uv}, {{T, heads * dk}}, {qkv.dtype()},
                    {int(((warps * 32 + 127) / 128) * 128), 1, 1}, {128, 1, 1}, {},
                    std::nullopt, false, mx::default_stream(mx::Device::gpu))[0];
}

// Length-preserving convolution in one dispatch: the kernel writes one output
// per input position, so it covers symmetric padding (2*pad == (k-1)*dil) and
// left-only causal padding (pad == (k-1)*dil), plus k == 1. MLX's path needs a
// zero concat, the conv1d and a bias add (four dispatches for a causal conv).
// A valid (unpadded) convolution of length T-span is NOT covered. With the
// BitNet activation quantisers on there is nothing to fold, so the generic path
// stays.
bool can_fuse_conv(const Conv& c, int pad, mx::Dtype dt, int T) {
  if (dt != mx::float16 || nofuse() || T > 32) return false;
  const int span = (c.k - 1) * c.dil;
  return pad == span || 2 * pad == span;
}

array conv_causal(const array& x, const Conv& c, bool quant) {
  int pad = (c.k - 1) * c.dil;
  if (!quant && can_fuse_conv(c, pad, x.dtype(), x.shape(1)))
    return conv_fused(x, c.w, c.b, c.b, c.b, pad, c.dil, nullptr, false);
  array in = act(x, quant);
  if (pad > 0) {
    array z = mx::zeros({in.shape(0), pad, in.shape(2)}, in.dtype());
    in = mx::concatenate({z, in}, 1);
  }
  return mx::add(mx::conv1d(in, c.w, 1, 0, c.dil, 1), c.b);
}

// plain conv1d (symmetric or no padding), quantised like BitConv1d.
array conv_plain(const array& x, const Conv& c, int pad, bool quant) {
  if (!quant && can_fuse_conv(c, pad, x.dtype(), x.shape(1)))
    return conv_fused(x, c.w, c.b, c.b, c.b, pad, c.dil, nullptr, false);
  return mx::add(mx::conv1d(act(x, quant), c.w, 1, pad, c.dil, 1), c.b);
}

// Elementwise chains cost one dispatch each unless they are compiled, and at
// these tensor sizes the dispatch dominates: gelu is 5 ops (17 us) as a chain
// and 3 us compiled, silu 3 -> 1, mish 3 -> 1.
template <typename F>
std::function<std::vector<array>(const std::vector<array>&)> compiled(F f) {
  return mx::compile([f](const std::vector<array>& in) {
    return std::vector<array>{f(in[0])};
  });
}

inline array gelu_chain(const array& x) {  // exact erf GELU, as torch's default
  return mx::multiply(
      mx::multiply(x, array(0.5f, x.dtype())),
      mx::add(array(1.0f, x.dtype()),
              mx::erf(mx::multiply(x, array(0.70710678118654752f, x.dtype())))));
}

inline array silu_chain(const array& x) { return mx::multiply(x, mx::sigmoid(x)); }

inline array mish_chain(const array& x) {  // x * tanh(softplus(x))
  return mx::multiply(x, mx::tanh(mx::logaddexp(x, array(0.0f, x.dtype()))));
}

inline array gelu(const array& x) {
  static auto fn = compiled(gelu_chain);
  return fn({x})[0];
}

inline array silu(const array& x) {
  static auto fn = compiled(silu_chain);
  return fn({x})[0];
}

inline array mish(const array& x) {
  static auto fn = compiled(mish_chain);
  return fn({x})[0];
}

// softmax(Q K^T * scale [+ bias]) V over [1, heads, T, d]. MLX's fused attention
// kernel only accepts head dims of 64/72/80/96/128/192/256, and this model's are
// 46 (encoder) and 44 (estimator), so the generic path is the path.
// `scale` is folded into the query projection at load time, so this is just
// softmax(q k^T [+ bias]) v.
inline array sdpa(const array& q, const array& k, const array& v,
                  const array* bias = nullptr) {
  array s = mx::matmul(q, mx::transpose(k, {0, 1, 3, 2}));
  if (bias) s = mx::add(s, *bias);
  return mx::matmul(mx::softmax(s, -1), v);
}

inline array leaky(const array& x, float slope) {
  static auto fn = compiled([slope](const array& a) {
    return mx::add(mx::maximum(a, array(0.0f, a.dtype())),
                   mx::multiply(mx::minimum(a, array(0.0f, a.dtype())),
                                array(slope, a.dtype())));
  });
  return fn({x})[0];
}

// ESPnet relative-position table, [2*size-1, dim], offset 0. Row j holds the
// position size-1-j: rows 0..size-1 count down through the positive offsets and
// rows size..2*size-2 are 0, -1, ... -(size-1). The frozen module builds the
// same table (EspnetRelPositionalEncoding.extend_pe: flip(pe_positive) followed
// by pe_negative[1:]), and the attention uses rows up to 2*size-2, so the
// negative half is on the used path.
std::vector<float> rel_pos_table(int size, int dim) {
  std::vector<float> pe(size_t(2 * size - 1) * size_t(dim));
  const float step = float(-(std::log(10000.0) / double(dim)));
  for (int j = 0; j < 2 * size - 1; ++j) {
    const float p = float(size - 1 - j);
    float* row = &pe[size_t(j) * dim];
    for (int c = 0; c < dim / 2; ++c) {
      float div = std::exp(float(2 * c) * step);
      row[2 * c] = std::sin(p * div);
      row[2 * c + 1] = std::cos(p * div);
    }
  }
  return pe;
}

// Base-2 Sobol-free normal draws: xoshiro256** + Box-Muller, enough for the
// CFM's initial noise and reproducible from a seed.
struct Rng {
  uint64_t s[4];
  explicit Rng(uint64_t seed) {
    for (int i = 0; i < 4; ++i) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      s[i] = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() {  // (0,1)
    return (double(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0);
  }
  float normal() {
    double u1 = uniform(), u2 = uniform();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2));
  }
};

// Opt-in stage profile (FLOW_PROFILE=1): forces one sync per section, so the
// absolute numbers include ~0.1 ms of measurement overhead per section; the
// split between sections is what it is for.
struct Prof {
  bool on = false;
  std::map<std::string, double> ms;
  std::map<std::string, int> n;
  std::vector<std::pair<std::string, std::chrono::high_resolution_clock::time_point>> open;
  Prof() { on = getenv("FLOW_PROFILE") != nullptr; }
  void begin(const std::string& k) {
    if (!on) return;
    open.emplace_back(k, std::chrono::high_resolution_clock::now());
  }
  void end(const array& a) {
    if (!on || open.empty()) return;
    mx::eval(a);
    auto t1 = std::chrono::high_resolution_clock::now();
    double dt = std::chrono::duration<double, std::milli>(t1 - open.back().second).count();
    ms[open.back().first] += dt;
    n[open.back().first] += 1;
    open.pop_back();
  }
  void report() {
    if (!on) return;
    for (auto& [k, v] : ms)
      std::fprintf(stderr, "  %-16s %7.2f ms  (%d calls)\n", k.c_str(), v, n[k]);
  }
};

// ---------------------------------------------------------------- layer groups

// MLX arrays have no default constructor, so every array member gets one.
inline array zero() { return array(0.0f); }

struct EncLayer {
  // q|k|v in one wide projection: the three MatMuls become one dispatch (see
  // bind_enc_layer, which also folds the attention scale into q).
  Linear qkv;
  Linear o, pos;
  array pos_uv = zero();  // [2*C]: pos_bias_u then pos_bias_v, both scaled
  array n1w = zero(), n1b = zero(), n2w = zero(), n2b = zero();
  Linear w1, w2;
  // linear_pos applied to pe(T): a pure function of T, so the projection (one
  // MatMuls over the 2T-1 position rows) is computed once per length and kept.
  std::map<int, array> pos_cache;
};

struct TBlock {
  Linear qkv, o, f1, f2;  // q|k|v is one wide projection (see bind_tblock)
  array n1w = zero(), n1b = zero(), n3w = zero(), n3b = zero();
};

struct Resnet {
  Conv c1, c2, res;
  // c1/c2 weights in [ks, cin, cout], which is what conv_ln_mish reads: the
  // native [cout, ks, cin] layout makes the 32 lanes of a warp read 32 cache
  // lines 1 KB apart (see fused_conv.cpp).
  array c1t = zero(), c2t = zero(), rest = zero();
  Linear mlp;  // projects mish(temb) for THIS resnet (see build_constants)
  array shift = zero();  // [ch] = linear(mish(temb), mlp): a load-time constant
  array n1w = zero(), n1b = zero(), n2w = zero(), n2b = zero();
};

struct MidBlock {
  Resnet r;
  std::vector<TBlock> tb;
};

struct FlowImpl {
  FlowConfig cfg;
  FlowOptions opts;
  std::string file_dtype = "f32";
  mx::Dtype file_dt = mx::float32;  // dtype the blob is stored in
  mx::Dtype dt = mx::float32;       // dtype the forward runs in
  bool quant = false;

  // raw blobs, kept only during load
  std::vector<char> blob;
  struct Entry {
    std::vector<int> shape;
    size_t offset = 0;
  };
  std::map<std::string, Entry> index;

  // encoder
  Linear spk;                          // spk_embed_affine_layer
  array emb = zero();                  // input_embedding.weight [vocab, dim]
  Linear enc_in;                       // encoder.embed.out.0
  array enc_in_w = zero(), enc_in_b = zero();
  Conv pl1, pl2;          // pre_lookahead conv1 (k=4), conv2 (k=3)
  std::vector<EncLayer> enc, up_enc;
  Conv up_conv;           // encoder.up_layer.conv, k=5
  Linear up_in;           // encoder.up_embed.out.0
  array up_in_w = zero(), up_in_b = zero();
  array after_w = zero(), after_b = zero();
  Linear proj;            // encoder_proj

  // estimator
  Linear tm1, tm2, tmix;  // time_mlp.linear_1/2, time_embed_mixer
  array temb = zero();      // [1,1,4*est_ch] time embedding (t=0, r=1)
  Resnet d0r;
  std::vector<TBlock> d0tb;
  Conv d0dn;
  std::vector<MidBlock> mid;
  Resnet upr;
  std::vector<TBlock> uptb;
  Conv updn;  // up_blocks.0.2: causal conv (single-stage estimator, no stride)
  Conv fb;                    // final_block.block.0
  array fb_t = zero();        // fb.w as [k, cin, cout]
  array fb_w = zero(), fb_b = zero();
  Conv fp;                    // final_proj: Conv1d(est_ch, n_mels, 1)

  Prof prof;

  // caches
  std::map<int, array> pe_cache;

  // ---------------------------------------------------------------- loading

  // Any stored dtype -> host float32, in file order.
  std::vector<float> read_f32(const Entry& e) {
    size_t numel = 1;
    for (int d : e.shape) numel *= size_t(d);
    std::vector<float> out(numel);
    const char* p = blob.data() + e.offset;
    if (file_dt == mx::float32) {
      std::memcpy(out.data(), p, numel * 4);
    } else if (file_dt == mx::float16) {
      const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
      for (size_t i = 0; i < numel; ++i) {
        mx::float16_t hv;
        std::memcpy(&hv, &h[i], 2);
        out[i] = float(hv);
      }
    } else {
      // bf16: the top 16 bits of a float32
      const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
      for (size_t i = 0; i < numel; ++i) {
        uint32_t u = uint32_t(h[i]) << 16;
        std::memcpy(&out[i], &u, 4);
      }
    }
    return out;
  }

  // Weight tensor reshaped to `shape`, converted to the compute dtype,
  // optionally transposed, materialised once.
  array tensor(const std::string& name, std::vector<int> shape,
               std::vector<int> perm = {}) {
    auto it = index.find(name);
    if (it == index.end()) throw std::runtime_error("missing weight " + name);
    const Entry& e = it->second;
    if (e.shape != shape) {
      std::string got, want;
      for (int d : e.shape) got += std::to_string(d) + " ";
      for (int d : shape) want += std::to_string(d) + " ";
      throw std::runtime_error("shape mismatch for " + name + ": file [" + got +
                               "] expected [" + want + "]");
    }
    std::vector<float> host = read_f32(e);
    array a = mx::array(host.data(), mx::Shape(shape.begin(), shape.end()),
                        mx::float32);
    if (dt != mx::float32) a = mx::astype(a, dt);
    if (!perm.empty()) a = mx::transpose(a, perm);
    a = mx::contiguous(a);
    mx::eval(a);
    return a;
  }

  Linear load_linear(const std::string& p) {
    Linear L;
    auto it = index.find(p + ".weight");
    if (it == index.end()) throw std::runtime_error("missing weight " + p);
    std::vector<int> sh = it->second.shape;
    if (sh.size() != 2) throw std::runtime_error("linear weight rank " + p);
    L.w = tensor(p + ".weight", sh, {1, 0});  // [out,in] -> [in,out]
    L.has_bias = index.count(p + ".bias") != 0;
    if (L.has_bias) L.b = tensor(p + ".bias", {sh[0]});
    return L;
  }

  Conv load_conv(const std::string& p, int dil = 1) {
    Conv c;
    auto it = index.find(p + ".weight");
    if (it == index.end()) throw std::runtime_error("missing weight " + p);
    std::vector<int> sh = it->second.shape;
    if (sh.size() != 3) throw std::runtime_error("conv weight rank " + p);
    c.k = sh[2];
    c.dil = dil;
    c.w = tensor(p + ".weight", sh, {0, 2, 1});  // [out,in,k] -> [out,k,in]
    c.b = tensor(p + ".bias", {sh[0]});
    return c;
  }

  void load(const std::string& bin, const std::string& manifest) {
    std::ifstream mf(manifest);
    if (!mf) throw std::runtime_error("cannot open " + manifest);
    std::string line;
    std::vector<std::pair<std::string, std::vector<int>>> order;
    while (std::getline(mf, line)) {
      if (line.empty()) continue;
      std::istringstream ss(line);
      std::string first;
      ss >> first;
      if (first == "@dtype") {
        ss >> file_dtype;
        continue;
      }
      if (first == "@arch" || first == "@norm_input") continue;  // parsed by caller
      std::vector<int> shape;
      int d;
      while (ss >> d) shape.push_back(d);
      order.emplace_back(first, shape);
    }
    file_dt = dtype_of(file_dtype);
    dt = dtype_of(opts.dtype.empty() ? file_dtype : opts.dtype);
    quant = opts.quant_acts;

    std::ifstream bf(bin, std::ios::binary | std::ios::ate);
    if (!bf) throw std::runtime_error("cannot open " + bin);
    size_t bytes = size_t(bf.tellg());
    bf.seekg(0);
    blob.resize(bytes);
    bf.read(blob.data(), std::streamsize(bytes));
    size_t off = 0, need = 0;
    for (auto& [n, s] : order) {
      size_t numel = 1;
      for (int d : s) numel *= size_t(d);
      need += numel * dtype_size(file_dt);
      if (need > bytes)
        throw std::runtime_error("short weight file at " + n);
      index[n] = Entry{s, off};
      off += numel * dtype_size(file_dt);
    }
    bind();
  }

  void bind();
  void build_constants();

  // ---------------------------------------------------------------- forward

  array pe(int size) {
    auto it = pe_cache.find(size);
    if (it != pe_cache.end()) return it->second;
    std::vector<float> t = rel_pos_table(size, cfg.enc_dim);
    array a = mx::array(t.data(), mx::Shape{2 * size - 1, cfg.enc_dim}, dt);
    mx::eval(a);
    pe_cache.emplace(size, a);
    return a;
  }

  // The projected relative-position table for this layer, cached per length.
  // linear_pos(pe(T)) is a pure function of T and the (static) weights, so it is
  // computed once per (layer, T) instead of on every call.
  array pos_proj(EncLayer& L, int T) {
    auto it = L.pos_cache.find(T);
    if (it != L.pos_cache.end()) return it->second;
    array pos = pe(T);  // [2T-1, C]
    array p = mx::reshape(linear(pos, L.pos, quant), {2 * T - 1, cfg.enc_dim});
    mx::eval(p);
    L.pos_cache.emplace(T, p);
    return p;
  }

  // One Conformer layer, as five dispatches: fused norm+q|k|v projection, fused
  // relative-position attention, fused residual+output projection, fused
  // norm+SiLU+w_1, fused residual+w_2. The plain-op version of the same layer
  // (FLOW_NOFUSE=1) is the reference it is checked against.
  array conformer(array x, int layer_i, std::vector<EncLayer>& layers, int heads,
                  int dk) {
    EncLayer& L = layers[size_t(layer_i)];
    const int T = x.shape(1), C = x.shape(2);
    if (!quant && x.dtype() == mx::float16 && !nofuse() && T <= 32) {
      array x2 = mx::reshape(x, {T, C});
      array qkv = fused_gemm(x2, &L.n1w, &L.n1b, L.qkv, nullptr, kActNone,
                             kEpsConformer);  // [T, 3C]
      array y = fused_enc_attn(qkv, pos_proj(L, T), L.pos_uv, heads, dk);
      array h = fused_gemm(y, nullptr, nullptr, L.o, &x2, kActNone, kEpsConformer);
      array g = fused_gemm(h, &L.n2w, &L.n2b, L.w1, nullptr, kActSilu, kEpsConformer);
      array out = fused_gemm(g, nullptr, nullptr, L.w2, &h, kActNone, kEpsConformer);
      return mx::reshape(out, {1, T, C});
    }
    const array& pos = pe(T);
    array r = ln(x, L.n1w, L.n1b, kEpsConformer);
    array q = mx::reshape(linear(r, L.qkv, quant), {1, T, 3, heads, dk});
    array qs = mx::slice(q, {0, 0, 0, 0, 0}, {1, T, 1, heads, dk});
    array ks = mx::slice(q, {0, 0, 1, 0, 0}, {1, T, 2, heads, dk});
    array vs = mx::slice(q, {0, 0, 2, 0, 0}, {1, T, 3, heads, dk});
    array k = mx::reshape(ks, {1, T, heads, dk});
    array v = mx::reshape(vs, {1, T, heads, dk});
    k = mx::transpose(k, {0, 2, 1, 3});
    v = mx::transpose(v, {0, 2, 1, 3});
    const int P = pos.shape(0);
    array p = mx::transpose(
        mx::reshape(linear(pos, L.pos, quant), {1, P, heads, dk}), {0, 2, 1, 3});
    array u = mx::reshape(mx::slice(L.pos_uv, {0}, {C}), {1, 1, heads, dk});
    array vv = mx::reshape(mx::slice(L.pos_uv, {C}, {2 * C}), {1, 1, heads, dk});
    array qm = mx::reshape(qs, {1, T, heads, dk});
    array qu = mx::transpose(mx::add(qm, u), {0, 2, 1, 3});  // [1,h,T,dk]
    array qv = mx::transpose(mx::add(qm, vv), {0, 2, 1, 3});
    array bd = mx::matmul(qv, mx::transpose(p, {0, 1, 3, 2}));  // [1,h,T,P]
    // rel_shift: pad one zero column, view as (P,T), drop the first row,
    // view back and keep the first T columns. bd[i][j] ends up as row
    // (T-1)+j-i of the position table, which is what fused_enc_attn indexes.
    {
      array z = mx::zeros({1, heads, T, 1}, dt);
      array xp = mx::concatenate({z, bd}, 3);          // [1,h,T,P+1]
      xp = mx::reshape(xp, {1, heads, P + 1, T});      // [1,h,P+1,T]
      xp = mx::slice(xp, {0, 0, 1, 0}, {1, heads, P + 1, T});
      xp = mx::reshape(xp, {1, heads, T, P});          // [1,h,T,P]
      bd = mx::slice(xp, {0, 0, 0, 0}, {1, heads, T, T});
    }
    // scores = (q_u k^T + q_v p^T) / sqrt(d_k); the 1/sqrt(d_k) is folded into
    // linear_q (weight and bias) and the two position biases at bind time.
    array y = sdpa(qu, k, v, &bd);  // [1,h,T,dk]
    y = mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {1, T, heads * dk});
    x = linear_residual(x, y, L.o, quant);
    r = ln(x, L.n2w, L.n2b, kEpsConformer);
    x = mx::add(x, linear(silu(linear(r, L.w1, quant)), L.w2, quant));
    return x;
  }

  array tblock(array x, const TBlock& B, int heads, int dk) {
    const int T = x.shape(1), C = x.shape(2);
    const int aw = heads * dk;  // attention width, not the model width
    // The fused kernel does float32/float16 accumulation; with the BitNet
    // activation quantisers on there is nothing to fold, so keep MLX's ops.
    const bool fuse = !quant && x.dtype() == mx::float16 && !nofuse() && T <= 32;
    array qkv = [&] {
      if (fuse) {
        array x2d = mx::reshape(x, {T, C});
        return mx::reshape(
            fused_gemm(x2d, &B.n1w, &B.n1b, B.qkv, nullptr, kActNone, kEpsEstimator),
            {1, T, 3 * aw});
      }
      return linear(ln(x, B.n1w, B.n1b, kEpsEstimator), B.qkv, quant);
    }();
    // The hand-written attention kernel keeps the score row in registers, which
    // wins while T is small and loses once the row spills. Measured on the whole
    // chunk (K=8, one to four tokens, fp16): T=18 7.34 vs 7.49 ms, T=20 7.35 vs
    // 7.47, T=22 7.40 vs 7.42, T=24 7.52 vs 7.28 - so MLX's tiled path takes
    // over above T=21. The projections stay fused either way.
    const int attn_max = attn_max_default(21);
    if (fuse && T <= attn_max) {
      array res = mx::reshape(x, {T, C});
      array att = fused_attn(mx::reshape(qkv, {T, 3 * aw}), heads, dk);
      x = mx::reshape(fused_gemm(att, nullptr, nullptr, B.o, &res, kActNone, kEpsEstimator),
                      {1, T, C});
      array h = mx::reshape(x, {T, C});
      array g = fused_gemm(h, &B.n3w, &B.n3b, B.f1, nullptr, kActGelu, kEpsEstimator);
      x = mx::reshape(fused_gemm(g, nullptr, nullptr, B.f2, &h, kActNone, kEpsEstimator),
                      {1, T, C});
      return x;
    }
    auto part = [&](int i) {
      return mx::transpose(
          mx::reshape(mx::slice(qkv, {0, 0, i * aw}, {1, T, (i + 1) * aw}),
                      {1, T, heads, dk}),
          {0, 2, 1, 3});
    };
    array q = part(0), k = part(1), v = part(2);
    array a = sdpa(q, k, v);
    array y = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {1, T, aw});
    x = linear_residual(x, y, B.o, quant);
    array r = ln(x, B.n3w, B.n3b, kEpsEstimator);
    x = linear_residual(x, gelu(linear(r, B.f1, quant)), B.f2, quant);
    return x;
  }

  array cblock(const array& x, const Conv& c, const array& w, const array& b) {
    return mish(ln(conv_causal(x, c, quant), w, b, kEpsEstimator));
  }

  // The estimator's resnet: conv -> LayerNorm -> Mish, plus the (constant) time
  // embedding on the first block only, and conv(x) as the residual. Folded into
  // three dispatches (see conv_norm_mish); the reference path here is
  //   mish(ln(conv_causal(x))); + temb; mish(ln(conv_causal())); + conv_causal(x)
  // A causal convolution without its bias, through MLX's conv1d: symmetric
  // padding of (k-1)*dil on both sides gives T + (k-1)*dil outputs of which the
  // first T are exactly the causal convolution, so the slice is a view. The
  // bias rides in norm_mish, which needs it before the LayerNorm anyway.
  array conv_causal_mx(const array& x, const Conv& c) {
    const int T = x.shape(1);
    const int pad = (c.k - 1) * c.dil;
    array y = mx::conv1d(x, c.w, 1, pad, c.dil, 1);
    return mx::slice(y, {0, 0, 0}, {1, T, c.w.shape(0)});
  }

  // The estimator's resnet, in two dispatches:
  //   h   = mish(ln(conv1(x))) + shift      (shift = this resnet's own
  //                                          linear(mish(temb), mlp), constant)
  //   out = mish(ln(conv2(h))) + conv3(x)
  // The plain-op path below is the reference it is checked against
  // (FLOW_NOFUSE=1).
  array resnet(const array& x, const Resnet& R) {
    if (!quant && x.dtype() == mx::float16 && !nofuse() && x.shape(1) <= 32) {
      if (mlx_conv()) {
        array h = norm_mish(conv_causal_mx(x, R.c1), R.c1.b, R.n1w, R.n1b, &R.shift,
                            kEpsEstimator);
        array rr = conv_causal_mx(x, R.res);
        rr = mx::add(rr, mx::reshape(R.res.b, {1, 1, cfg.est_ch}));
        return norm_mish(conv_causal_mx(h, R.c2), R.c2.b, R.n2w, R.n2b, nullptr,
                         kEpsEstimator, &rr);
      }
      array h = conv_ln_mish(x, R.c1t, R.c1.b, R.n1w, R.n1b, &R.shift, kEpsEstimator);
      return conv_ln_mish(h, R.c2t, R.c2.b, R.n2w, R.n2b, nullptr, kEpsEstimator, &x,
                          &R.rest, &R.res.b, R.res.dil);
    }
    array h = cblock(x, R.c1, R.n1w, R.n1b);
    h = mx::add(h, mx::reshape(R.shift, {1, 1, cfg.est_ch}));
    h = cblock(h, R.c2, R.n2w, R.n2b);
    return mx::add(h, conv_causal(x, R.res, quant));
  }

  array estimator(const array& x_in) {
    const int heads = cfg.est_heads, dk = cfg.est_head_dim;
    prof.begin("est resnet");
    array x = resnet(x_in, d0r);
    prof.end(x);
    prof.begin("est tblock");
    for (auto& b : d0tb) x = tblock(x, b, heads, dk);
    prof.end(x);
    array skip = x;
    x = conv_causal(x, d0dn, quant);
    for (auto& m : mid) {
      prof.begin("est resnet");
      x = resnet(x, m.r);
      prof.end(x);
      prof.begin("est tblock");
      for (auto& b : m.tb) x = tblock(x, b, heads, dk);
      prof.end(x);
    }
    x = mx::concatenate({x, skip}, 2);  // 2 * est_ch
    prof.begin("est resnet");
    x = resnet(x, upr);
    prof.end(x);
    prof.begin("est tblock");
    for (auto& b : uptb) x = tblock(x, b, heads, dk);
    prof.end(x);
    x = conv_causal(x, updn, quant);
    prof.begin("est tail");
    // mish(ln(conv_causal(x, fb))): one dispatch when the fused path is on
    x = (quant || x.dtype() != mx::float16 || nofuse() || x.shape(1) > 32)
            ? mish(ln(conv_causal(x, fb, quant), fb_w, fb_b, kEpsEstimator))
            : conv_ln_mish(x, fb_t, fb.b, fb_w, fb_b, nullptr, kEpsEstimator);
    x = conv_plain(x, fp, 0, false);  // 1x1 conv, never quantised
    prof.end(x);
    return x;
  }

  // tokens -> mu [1, T_all, 80] (channels-last)
  array encode(const array& ids, int n_tok) {
    const int C = cfg.enc_dim, heads = cfg.enc_heads, dk = C / heads;
    const float xscale = float(std::sqrt(double(C)));
    prof.begin("enc embed");
    array x = mx::take(emb, ids, 0);  // [n_tok, C]
    x = mx::reshape(x, {1, n_tok, C});
    x = mx::multiply(ln(linear(x, enc_in, quant), enc_in_w, enc_in_b, kEpsEmbed),
                     array(xscale, dt));
    // pre_lookahead: right pad 3 -> conv k=4 -> leaky -> left pad 2 -> conv k=3
    {
      array y = mx::concatenate(
          {x, mx::zeros({1, 3, C}, dt)}, 1);
      y = leaky(conv_plain(y, pl1, 0, quant), 0.01f);
      y = mx::concatenate({mx::zeros({1, 2, C}, dt), y}, 1);
      y = conv_plain(y, pl2, 0, quant);
      x = mx::add(y, x);
    }
    prof.end(x);
    prof.begin("enc conformer");
    for (int i = 0; i < int(enc.size()); ++i) x = conformer(x, i, enc, heads, dk);
    prof.end(x);
    // up_layer: nearest x2, left pad 4, conv k=5
    {
      array y = mx::reshape(
          mx::broadcast_to(mx::expand_dims(x, 2), {1, n_tok, 2, C}),
          {1, 2 * n_tok, C});
      y = mx::concatenate({mx::zeros({1, 4, C}, dt), y}, 1);
      x = conv_plain(y, up_conv, 0, quant);
      n_tok *= 2;
    }
    x = mx::multiply(
        ln(linear(x, up_in, quant), up_in_w, up_in_b, kEpsEmbed),
        array(xscale, dt));
    prof.begin("up conformer");
    for (int i = 0; i < int(up_enc.size()); ++i) x = conformer(x, i, up_enc, heads, dk);
    prof.end(x);
    x = ln(x, after_w, after_b, kEpsEmbed);
    return linear(x, proj, quant);  // [1, T_all, 80]
  }

  array run_graph(const std::vector<int>& tokens,
                  const std::vector<int>& prompt_token,
                  const std::vector<float>& prompt_feat, int prompt_frames,
                  const std::vector<float>& spks, const float* z, uint64_t seed,
                  bool all_frames);
  std::vector<float> to_host(const array& mel);
};

void bind_enc_layer(FlowImpl& F, EncLayer& L, const std::string& p) {
  // Fold 1/sqrt(d_k) into the query projection, both the weight and the bias,
  // because both are part of q before the scores are formed (the frozen module
  // divides the finished scores by sqrt(d_k)). pos_bias_u/v are scaled the same
  // way, as they are added to q.
  const float attn_scale =
      float(1.0 / std::sqrt(double(F.cfg.enc_dim / F.cfg.enc_heads)));
  const int C = F.cfg.enc_dim;
  Linear q = F.load_linear(p + ".self_attn.linear_q");
  q.w = mx::contiguous(mx::multiply(q.w, array(attn_scale, F.dt)));
  if (q.has_bias) q.b = mx::contiguous(mx::multiply(q.b, array(attn_scale, F.dt)));
  mx::eval(q.w, q.b);
  Linear k = F.load_linear(p + ".self_attn.linear_k");
  Linear v = F.load_linear(p + ".self_attn.linear_v");
  // One wide projection for q|k|v: one dispatch for the whole attention input.
  L.qkv.w = mx::concatenate({q.w, k.w, v.w}, 1);
  std::vector<array> bs{q.has_bias ? q.b : mx::zeros({C}, F.dt),
                        k.has_bias ? k.b : mx::zeros({C}, F.dt),
                        v.has_bias ? v.b : mx::zeros({C}, F.dt)};
  L.qkv.has_bias = true;
  L.qkv.b = mx::concatenate(bs, 0);
  mx::eval(L.qkv.w, L.qkv.b);
  L.o = F.load_linear(p + ".self_attn.linear_out");
  L.pos = F.load_linear(p + ".self_attn.linear_pos");
  const int heads = F.cfg.enc_heads, dk = C / heads;
  array u = mx::multiply(
      F.tensor(p + ".self_attn.pos_bias_u", {heads, dk}), array(attn_scale, F.dt));
  array vv = mx::multiply(
      F.tensor(p + ".self_attn.pos_bias_v", {heads, dk}), array(attn_scale, F.dt));
  L.pos_uv = mx::contiguous(mx::concatenate({mx::reshape(u, {C}), mx::reshape(vv, {C})}, 0));
  mx::eval(L.pos_uv);
  L.n1w = F.tensor(p + ".norm_mha.weight", {C});
  L.n1b = F.tensor(p + ".norm_mha.bias", {C});
  L.n2w = F.tensor(p + ".norm_ff.weight", {C});
  L.n2b = F.tensor(p + ".norm_ff.bias", {C});
  L.w1 = F.load_linear(p + ".feed_forward.w_1");
  L.w2 = F.load_linear(p + ".feed_forward.w_2");
}

void bind_tblock(FlowImpl& F, TBlock& B, const std::string& p) {
  // One wide projection for q|k|v. A [T,ch]x[ch,3ch] matmul costs almost the
  // same as three [T,ch]x[ch,ch] ones here (the dispatch dominates at T=18),
  // so this replaces three dispatches with one plus three column slices.
  Linear q = F.load_linear(p + ".attn1.to_q");
  const float attn_scale = float(1.0 / std::sqrt(double(F.cfg.est_head_dim)));
  q.w = mx::contiguous(mx::multiply(q.w, array(attn_scale, F.dt)));
  if (q.has_bias) q.b = mx::contiguous(mx::multiply(q.b, array(attn_scale, F.dt)));
  mx::eval(q.w, q.b);
  Linear k = F.load_linear(p + ".attn1.to_k");
  Linear v = F.load_linear(p + ".attn1.to_v");
  B.qkv.w = mx::concatenate({q.w, k.w, v.w}, 1);
  // The block's attention projections carry no bias of their own; the fused
  // kernel always takes one, so supply zeros where the model has none.
  const int aw = F.cfg.est_heads * F.cfg.est_head_dim;
  std::vector<array> bs;
  bs.push_back(q.has_bias ? q.b : mx::zeros({aw}, F.dt));
  bs.push_back(k.has_bias ? k.b : mx::zeros({aw}, F.dt));
  bs.push_back(v.has_bias ? v.b : mx::zeros({aw}, F.dt));
  B.qkv.has_bias = true;
  B.qkv.b = mx::concatenate(bs, 0);
  mx::eval(B.qkv.w, B.qkv.b);
  B.o = F.load_linear(p + ".attn1.to_out.0");
  B.f1 = F.load_linear(p + ".ff.net.0.proj");
  B.f2 = F.load_linear(p + ".ff.net.2");
  const int ch = F.cfg.est_ch;
  B.n1w = F.tensor(p + ".norm1.weight", {ch});
  B.n1b = F.tensor(p + ".norm1.bias", {ch});
  B.n3w = F.tensor(p + ".norm3.weight", {ch});
  B.n3b = F.tensor(p + ".norm3.bias", {ch});
}

void bind_resnet(FlowImpl& F, Resnet& R, const std::string& p, int cin, int ch) {
  R.c1 = F.load_conv(p + ".block1.block.0");
  R.n1w = F.tensor(p + ".block1.block.2.weight", {ch});
  R.n1b = F.tensor(p + ".block1.block.2.bias", {ch});
  R.c2 = F.load_conv(p + ".block2.block.0");
  R.n2w = F.tensor(p + ".block2.block.2.weight", {ch});
  R.n2b = F.tensor(p + ".block2.block.2.bias", {ch});
  R.mlp = F.load_linear(p + ".mlp.1");
  R.res = F.load_conv(p + ".res_conv");
  // [cout, k, cin] -> [k, cin, cout] for the fused conv + LayerNorm + Mish.
  R.c1t = mx::contiguous(mx::transpose(R.c1.w, {1, 2, 0}));
  R.c2t = mx::contiguous(mx::transpose(R.c2.w, {1, 2, 0}));
  R.rest = mx::contiguous(mx::transpose(R.res.w, {1, 2, 0}));
  mx::eval(R.c1t, R.c2t, R.rest);
  (void)cin;
}

void FlowImpl::bind() {
  const std::string E = "encoder.", D = "decoder.estimator.";
  spk = load_linear("spk_embed_affine_layer");
  emb = tensor("input_embedding.weight", {cfg.vocab, cfg.enc_dim});
  enc_in = load_linear(E + "embed.out.0");
  enc_in_w = tensor(E + "embed.out.1.weight", {cfg.enc_dim});
  enc_in_b = tensor(E + "embed.out.1.bias", {cfg.enc_dim});
  pl1 = load_conv(E + "pre_lookahead_layer.conv1");
  pl2 = load_conv(E + "pre_lookahead_layer.conv2");
  enc.resize(cfg.enc_blocks);
  for (int i = 0; i < cfg.enc_blocks; ++i)
    bind_enc_layer(*this, enc[i], E + "encoders." + std::to_string(i));
  up_conv = load_conv(E + "up_layer.conv");
  up_in = load_linear(E + "up_embed.out.0");
  up_in_w = tensor(E + "up_embed.out.1.weight", {cfg.enc_dim});
  up_in_b = tensor(E + "up_embed.out.1.bias", {cfg.enc_dim});
  up_enc.resize(cfg.enc_up_blocks);
  for (int i = 0; i < cfg.enc_up_blocks; ++i)
    bind_enc_layer(*this, up_enc[i], E + "up_encoders." + std::to_string(i));
  after_w = tensor(E + "after_norm.weight", {cfg.enc_dim});
  after_b = tensor(E + "after_norm.bias", {cfg.enc_dim});
  proj = load_linear("encoder_proj");  // top-level in the flow module

  const int ch = cfg.est_ch, in_ch = 4 * cfg.n_mels;
  tm1 = load_linear(D + "time_mlp.linear_1");
  tm2 = load_linear(D + "time_mlp.linear_2");
  tmix = load_linear(D + "time_embed_mixer");
  bind_resnet(*this, d0r, D + "down_blocks.0.0", in_ch, ch);
  d0tb.resize(cfg.est_blocks);
  for (int j = 0; j < cfg.est_blocks; ++j)
    bind_tblock(*this, d0tb[j], D + "down_blocks.0.1." + std::to_string(j));
  d0dn = load_conv(D + "down_blocks.0.2");
  mid.resize(cfg.est_mid);
  for (int i = 0; i < cfg.est_mid; ++i) {
    std::string p = D + "mid_blocks." + std::to_string(i) + ".";
    bind_resnet(*this, mid[i].r, p + "0", ch, ch);
    mid[i].tb.resize(cfg.est_blocks);
    for (int j = 0; j < cfg.est_blocks; ++j)
      bind_tblock(*this, mid[i].tb[j], p + "1." + std::to_string(j));
  }
  bind_resnet(*this, upr, D + "up_blocks.0.0", 2 * ch, ch);
  uptb.resize(cfg.est_blocks);
  for (int j = 0; j < cfg.est_blocks; ++j)
    bind_tblock(*this, uptb[j], D + "up_blocks.0.1." + std::to_string(j));
  updn = load_conv(D + "up_blocks.0.2");
  fb = load_conv(D + "final_block.block.0");
  fb_t = mx::contiguous(mx::transpose(fb.w, {1, 2, 0}));
  mx::eval(fb_t);
  fb_w = tensor(D + "final_block.block.2.weight", {ch});
  fb_b = tensor(D + "final_block.block.2.bias", {ch});
  fp = load_conv(D + "final_proj");

  build_constants();
  blob.clear();
  blob.shrink_to_fit();
  index.clear();
}

// Time embedding for the single meanflow step (t=0, r=1) and the per-resnet
// Mish->linear projection of it. Both are constants of the voice-independent
// graph, so they are computed once here instead of per chunk. Every resnet has
// its own mlp.1 weight, so every resnet gets its own shift vector.
void FlowImpl::build_constants() {
  const int dim = 4 * cfg.n_mels;  // SinusoidalPosEmb(in_channels)
  const int half = dim / 2;
  auto sinusoid = [&](float t) {
    std::vector<float> v(dim);
    double step = std::log(10000.0) / double(half - 1);
    for (int i = 0; i < half; ++i) {
      double div = std::exp(double(i) * -step);
      double arg = 1000.0 * double(t) * div;
      v[i] = float(std::sin(arg));
      v[half + i] = float(std::cos(arg));
    }
    return v;
  };
  std::vector<float> t0 = sinusoid(0.0f), t1 = sinusoid(1.0f);

  array a0 = act(mx::array(t0.data(), mx::Shape{1, dim}, dt), quant);
  array a1 = act(mx::array(t1.data(), mx::Shape{1, dim}, dt), quant);
  array e0 = silu(linear(a0, tm1, quant));
  array e1 = silu(linear(a1, tm1, quant));
  // linear_2 has a bias; add it once for both branches via the same op
  e0 = mx::add(mx::matmul(act(e0, quant), tm2.w), tm2.b);
  e1 = mx::add(mx::matmul(act(e1, quant), tm2.w), tm2.b);
  array mix = mx::concatenate({e0, e1}, 1);
  array temb_raw = linear(mix, tmix, quant);  // [1, 4*est_ch]
  temb = mx::reshape(temb_raw, {1, 1, 4 * cfg.est_ch});
  array mish_temb = mish(temb_raw);  // [1, 4*est_ch]
  // CausalBlock1D's LayerNorm has no bias term of its own, so the resnet adds
  // linear(mish(temb), mlp) after the Mish: a per-channel constant, one per
  // resnet: down_blocks.0.0, mid_blocks.<i>.0 and up_blocks.0.0.
  auto set_shift = [&](Resnet& R) {
    R.shift = mx::reshape(linear(mish_temb, R.mlp, quant), {cfg.est_ch});
    mx::eval(R.shift);
  };
  set_shift(d0r);
  for (auto& m : mid) set_shift(m.r);
  set_shift(upr);
  mx::eval(temb);
}

// tokens -> mel, as a GPU array [1, frames, n_mels] (channels-last). Nothing is
// evaluated, so the caller can keep the result on the GPU: the vocoder takes it
// straight from here instead of round-tripping through the host.
array FlowImpl::run_graph(const std::vector<int>& tokens,
                          const std::vector<int>& prompt_token,
                          const std::vector<float>& prompt_feat, int prompt_frames,
                          const std::vector<float>& spks, const float* z,
                          uint64_t seed, bool all_frames) {
  const int K = int(prompt_token.size());
  const int n = int(tokens.size());
  if (n <= 0) throw std::runtime_error("no tokens");
  for (int t : tokens)
    if (t < 0 || t >= cfg.vocab)
      throw std::runtime_error("token id out of range: " + std::to_string(t));
  for (int t : prompt_token)
    if (t < 0 || t >= cfg.vocab)
      throw std::runtime_error("prompt token id out of range: " + std::to_string(t));
  if (prompt_frames != 2 * K)
    throw std::runtime_error("prompt_feat frames must be 2 * prompt tokens");
  const int T_tok = K + n;
  const int T_all = 2 * T_tok;

  // token ids
  std::vector<int32_t> ids(static_cast<size_t>(T_tok));
  for (int i = 0; i < K; ++i) ids[size_t(i)] = int32_t(prompt_token[size_t(i)]);
  for (int i = 0; i < n; ++i) ids[size_t(K + i)] = int32_t(tokens[size_t(i)]);

  array ids_a(ids.data(), mx::Shape{T_tok}, mx::int32);
  array mu = encode(ids_a, T_tok);  // [1, T_all, 80]
  if (getenv("FLOW_DUMP")) {
    array c = mx::contiguous(mx::astype(mu, mx::float32));
    mx::eval(c);
    std::ofstream f(std::string(getenv("FLOW_DUMP")) + "_mu.f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(c.data<float>()),
            std::streamsize(c.size() * 4));
  }

  // conditioning: prompt frames then zeros for the generated frames
  array cond = mx::zeros({1, T_all, cfg.n_mels}, dt);
  {
    array pf(prompt_feat.data(), mx::Shape{1, prompt_frames, cfg.n_mels}, dt);
    cond = mx::concatenate({pf, mx::zeros({1, T_all - prompt_frames, cfg.n_mels}, dt)}, 1);
  }
  // speaker embedding broadcast over time
  array sp = mx::reshape(mx::array(spks.data(), mx::Shape{1, cfg.n_mels}, dt),
                         {1, 1, cfg.n_mels});
  sp = mx::broadcast_to(sp, {1, T_all, cfg.n_mels});

  // initial noise
  array x0 = zero();
  if (z) {
    x0 = mx::transpose(mx::reshape(mx::array(z, mx::Shape{cfg.n_mels, T_all}, dt),
                                   {1, cfg.n_mels, T_all}),
                       {0, 2, 1});
  } else {
    std::vector<float> noise(size_t(cfg.n_mels) * T_all);
    Rng rng(seed);
    for (auto& v : noise) v = rng.normal();
    x0 = mx::transpose(mx::reshape(mx::array(noise.data(),
                                             mx::Shape{cfg.n_mels, T_all}, dt),
                                   {1, cfg.n_mels, T_all}),
                       {0, 2, 1});
  }

  array est_in = mx::concatenate({x0, mu, sp, cond}, 2);  // 4 * 80 channels
  array dxdt = estimator(est_in);
  array mel = mx::add(x0, dxdt);  // one Euler step, t=0 -> r=1
  if (!all_frames) mel = mx::slice(mel, {0, prompt_frames, 0},
                                   {1, T_all, cfg.n_mels});
  if (getenv("FLOW_DUMP")) {
    array c = mx::contiguous(mx::astype(mel, mx::float32));
    mx::eval(c);
    std::ofstream f(std::string(getenv("FLOW_DUMP")) + "_mel.f32", std::ios::binary);
    f.write(reinterpret_cast<const char*>(c.data<float>()),
            std::streamsize(c.size() * 4));
  }
  prof.report();
  return mel;  // [1, frames, n_mels]
}

// One explicit host copy, for the callers that want the mel as float32.
std::vector<float> FlowImpl::to_host(const array& mel) {
  const int frames = mel.shape(1);
  array out = mx::contiguous(mx::astype(mx::transpose(mel, {0, 2, 1}), mx::float32));
  mx::eval(out);
  std::vector<float> result(size_t(cfg.n_mels) * frames);
  std::memcpy(result.data(), out.data<float>(), result.size() * 4);
  return result;
}

}  // namespace

struct Flow::Impl : FlowImpl {};

Flow::Flow() : impl_(new Impl) {}
Flow::~Flow() { delete impl_; }

Flow* Flow::load(const std::string& bin, const std::string& manifest,
                 const FlowOptions& opts) {
  auto* f = new Flow;
  f->impl_->opts = opts;
  // read @arch before the bindings so shapes are known
  {
    std::ifstream mf(manifest);
    if (!mf) throw std::runtime_error("cannot open " + manifest);
    std::string line;
    while (std::getline(mf, line)) {
      if (line.rfind("@arch ", 0) != 0) continue;
      int dim = 0, ff = 0, nb = 0, nub = 0, nh = 0, ch = 0, tb = 0, mid = 0,
          eh = 0, ehd = 0;
      const char* p = line.c_str();
      auto grab = [&](const char* key, int* out) {
        const char* q = std::strstr(p, key);
        if (q) *out = std::atoi(q + std::strlen(key));
      };
      grab("\"encoder_output_size\": ", &dim);
      grab("\"encoder_linear_units\": ", &ff);
      grab("\"encoder_num_blocks\": ", &nb);
      grab("\"encoder_num_up_blocks\": ", &nub);
      grab("\"encoder_attention_heads\": ", &nh);
      grab("\"estimator_channels\": ", &ch);
      grab("\"estimator_n_blocks\": ", &tb);
      grab("\"estimator_num_mid_blocks\": ", &mid);
      grab("\"estimator_num_heads\": ", &eh);
      grab("\"estimator_attention_head_dim\": ", &ehd);
      FlowConfig& c = f->impl_->cfg;
      if (dim) c.enc_dim = dim;
      if (ff) c.enc_ff = ff;
      if (nb) c.enc_blocks = nb;
      if (nub) c.enc_up_blocks = nub;
      if (nh) c.enc_heads = nh;
      if (ch) c.est_ch = ch;
      if (tb) c.est_blocks = tb;
      if (mid) c.est_mid = mid;
      if (eh) c.est_heads = eh;
      if (ehd) c.est_head_dim = ehd;
      break;
    }
  }
  f->impl_->load(bin, manifest);
  return f;
}

const FlowConfig& Flow::config() const { return impl_->cfg; }
const std::string& Flow::dtype() const { return impl_->file_dtype; }

std::vector<float> Flow::speaker(const std::vector<float>& xvec) {
  Impl& F = *impl_;
  if (int(xvec.size()) != F.cfg.xvec)
    throw std::runtime_error("x-vector must have " + std::to_string(F.cfg.xvec) +
                             " values");
  array e = mx::array(xvec.data(), mx::Shape(1, F.cfg.xvec), F.dt);
  // F.normalize(x, dim=1): x / ||x||
  array nrm = mx::sqrt(mx::sum(mx::multiply(e, e), std::vector<int>{-1}, true));
  e = mx::divide(e, nrm);
  // BitLinear-free: spk_embed_affine_layer is excluded from quantisation
  array y = mx::add(mx::matmul(e, F.spk.w), F.spk.b);
  array host = mx::contiguous(mx::astype(y, mx::float32));
  mx::eval(host);
  return std::vector<float>(host.data<float>(), host.data<float>() + F.cfg.n_mels);
}

array Flow::mel_array(const std::vector<int>& tokens,
                      const std::vector<int>& prompt_token,
                      const std::vector<float>& prompt_feat, int prompt_frames,
                      const std::vector<float>& spks, const float* z, uint64_t seed,
                      bool all_frames) {
  return impl_->run_graph(tokens, prompt_token, prompt_feat, prompt_frames, spks, z,
                          seed, all_frames);
}

std::vector<float> Flow::mel(const std::vector<int>& tokens,
                             const std::vector<int>& prompt_token,
                             const std::vector<float>& prompt_feat,
                             int prompt_frames, const std::vector<float>& spks,
                             const float* z, uint64_t seed) {
  return impl_->to_host(impl_->run_graph(tokens, prompt_token, prompt_feat,
                                         prompt_frames, spks, z, seed, false));
}

std::vector<float> Flow::mel_all(const std::vector<int>& tokens,
                                 const std::vector<int>& prompt_token,
                                 const std::vector<float>& prompt_feat,
                                 int prompt_frames, const std::vector<float>& spks,
                                 const float* z, uint64_t seed) {
  return impl_->to_host(impl_->run_graph(tokens, prompt_token, prompt_feat,
                                         prompt_frames, spks, z, seed, true));
}

}  // namespace vocoder
