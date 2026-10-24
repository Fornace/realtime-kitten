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

// conv1d with zero padding on the left only (the module's causal padding).
array conv_causal(const array& x, const Conv& c, bool quant) {
  array in = act(x, quant);
  int pad = (c.k - 1) * c.dil;
  if (pad > 0) {
    array z = mx::zeros({in.shape(0), pad, in.shape(2)}, in.dtype());
    in = mx::concatenate({z, in}, 1);
  }
  return mx::add(mx::conv1d(in, c.w, 1, 0, c.dil, 1), c.b);
}

// plain conv1d (symmetric or no padding), quantised like BitConv1d.
array conv_plain(const array& x, const Conv& c, int pad, bool quant) {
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

// ESPnet relative-position table, [2*size-1, dim], offset 0. Rows are the
// relative positions (size-1) ... -(size-1) as produced by the frozen module's
// 5000-long table slice.
std::vector<float> rel_pos_table(int size, int dim) {
  std::vector<float> pe(size_t(2 * size - 1) * size_t(dim));
  const float step = float(-(std::log(10000.0) / double(dim)));
  for (int j = 0; j < 2 * size - 1; ++j) {
    // row j: +p for j < size, -p for j >= size
    const float p = j < size ? float(size - 1 - j) : float(j - size + 1);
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
  Linear q, k, v, o, pos;
  array pos_u = zero(), pos_v = zero();  // [heads, d_k]
  array n1w = zero(), n1b = zero(), n2w = zero(), n2b = zero();
  Linear w1, w2;
};

struct TBlock {
  Linear qkv, o, f1, f2;  // q|k|v is one wide projection (see bind_tblock)
  array n1w = zero(), n1b = zero(), n3w = zero(), n3b = zero();
};

struct Resnet {
  Conv c1, c2, res;
  Linear mlp;  // Mish is applied to the (constant) time embedding at load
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
  array temb_mlp = zero();  // [1,1,est_ch] Mish -> linear, constant
  Resnet d0r;
  std::vector<TBlock> d0tb;
  Conv d0dn;
  std::vector<MidBlock> mid;
  Resnet upr;
  std::vector<TBlock> uptb;
  Conv updn;  // up_blocks.0.2: causal conv (single-stage estimator, no stride)
  Conv fb;                    // final_block.block.0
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

  array conformer(array x, const array& pos, const EncLayer& L, int heads,
                  int dk) {
    const int T = x.shape(1), C = x.shape(2);
    array r = ln(x, L.n1w, L.n1b, kEpsConformer);
    array q = mx::reshape(linear(r, L.q, quant), {1, T, heads, dk});
    array k = mx::transpose(mx::reshape(linear(r, L.k, quant), {1, T, heads, dk}),
                            {0, 2, 1, 3});
    array v = mx::transpose(mx::reshape(linear(r, L.v, quant), {1, T, heads, dk}),
                            {0, 2, 1, 3});
    const int P = pos.shape(0);
    array p = mx::transpose(
        mx::reshape(linear(pos, L.pos, quant), {1, P, heads, dk}), {0, 2, 1, 3});
    array qu = mx::transpose(mx::add(q, L.pos_u), {0, 2, 1, 3});  // [1,h,T,dk]
    array qv = mx::transpose(mx::add(q, L.pos_v), {0, 2, 1, 3});
    array ac = mx::matmul(qu, mx::transpose(k, {0, 1, 3, 2}));  // [1,h,T,T]
    array bd = mx::matmul(qv, mx::transpose(p, {0, 1, 3, 2}));  // [1,h,T,P]
    // rel_shift: pad one zero column, view as (P,T), drop the first row,
    // view back and keep the first T columns.
    {
      array z = mx::zeros({1, heads, T, 1}, dt);
      array xp = mx::concatenate({z, bd}, 3);          // [1,h,T,P+1]
      xp = mx::reshape(xp, {1, heads, P + 1, T});      // [1,h,P+1,T]
      xp = mx::slice(xp, {0, 0, 1, 0}, {1, heads, P + 1, T});
      xp = mx::reshape(xp, {1, heads, T, P});          // [1,h,T,P]
      bd = mx::slice(xp, {0, 0, 0, 0}, {1, heads, T, T});
    }
    // scores = (q_u k^T + q_v p^T) / sqrt(d_k); the 1/sqrt(d_k) is folded into
    // linear_q, pos_bias_u and pos_bias_v when the weights are bound.
    (void)ac;
    array y = sdpa(qu, k, v, &bd);  // [1,h,T,dk]
    y = mx::reshape(mx::transpose(y, {0, 2, 1, 3}), {1, T, heads * dk});
    x = linear_residual(x, y, L.o, quant);
    r = ln(x, L.n2w, L.n2b, kEpsConformer);
    x = mx::add(x, linear(silu(linear(r, L.w1, quant)), L.w2, quant));
    return x;
  }

  array tblock(array x, const TBlock& B, int heads, int dk) {
    const int T = x.shape(1), C = x.shape(2);
    array r = ln(x, B.n1w, B.n1b, kEpsEstimator);
    const int aw = heads * dk;            // attention width, not the model width
    array qkv = linear(r, B.qkv, quant);  // [1, T, 3 * aw]
    auto part = [&](int i) {
      return mx::transpose(
          mx::reshape(mx::slice(qkv, {0, 0, i * aw}, {1, T, (i + 1) * aw}),
                      {1, T, heads, dk}),
          {0, 2, 1, 3});
    };
    array q = part(0), k = part(1), v = part(2);
    array a = sdpa(q, k, v);
    array y = mx::reshape(mx::transpose(a, {0, 2, 1, 3}), {1, T, heads * dk});
    x = linear_residual(x, y, B.o, quant);
    r = ln(x, B.n3w, B.n3b, kEpsEstimator);
    x = linear_residual(x, gelu(linear(r, B.f1, quant)), B.f2, quant);
    return x;
  }

  array cblock(const array& x, const Conv& c, const array& w, const array& b) {
    return mish(ln(conv_causal(x, c, quant), w, b, kEpsEstimator));
  }

  array resnet(const array& x, const Resnet& R) {
    array h = cblock(x, R.c1, R.n1w, R.n1b);
    h = mx::add(h, temb_mlp);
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
    x = mish(ln(conv_causal(x, fb, quant), fb_w, fb_b, kEpsEstimator));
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
    array pos = pe(n_tok);
    prof.begin("enc conformer");
    for (auto& L : enc) x = conformer(x, pos, L, heads, dk);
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
    pos = pe(n_tok);
    prof.begin("up conformer");
    for (auto& L : up_enc) x = conformer(x, pos, L, heads, dk);
    prof.end(x);
    x = ln(x, after_w, after_b, kEpsEmbed);
    return linear(x, proj, quant);  // [1, T_all, 80]
  }

  std::vector<float> run(const std::vector<int>& tokens,
                         const std::vector<int>& prompt_token,
                         const std::vector<float>& prompt_feat, int prompt_frames,
                         const std::vector<float>& spks, const float* z,
                         uint64_t seed, bool all_frames);
};

void bind_enc_layer(FlowImpl& F, EncLayer& L, const std::string& p) {
  L.q = F.load_linear(p + ".self_attn.linear_q");
  // Fold 1/sqrt(d_k) into the query projection (and into the two relative
  // position biases it is added to), which removes a multiply per attention.
  const float attn_scale =
      float(1.0 / std::sqrt(double(F.cfg.enc_dim / F.cfg.enc_heads)));
  L.q.w = mx::contiguous(mx::multiply(L.q.w, array(attn_scale, F.dt)));
  mx::eval(L.q.w);
  L.k = F.load_linear(p + ".self_attn.linear_k");
  L.v = F.load_linear(p + ".self_attn.linear_v");
  L.o = F.load_linear(p + ".self_attn.linear_out");
  L.pos = F.load_linear(p + ".self_attn.linear_pos");
  L.pos_u = mx::contiguous(mx::multiply(
      F.tensor(p + ".self_attn.pos_bias_u",
               {F.cfg.enc_heads, F.cfg.enc_dim / F.cfg.enc_heads}),
      array(attn_scale, F.dt)));
  L.pos_v = mx::contiguous(mx::multiply(
      F.tensor(p + ".self_attn.pos_bias_v",
               {F.cfg.enc_heads, F.cfg.enc_dim / F.cfg.enc_heads}),
      array(attn_scale, F.dt)));
  mx::eval(L.pos_u, L.pos_v);
  L.n1w = F.tensor(p + ".norm_mha.weight", {F.cfg.enc_dim});
  L.n1b = F.tensor(p + ".norm_mha.bias", {F.cfg.enc_dim});
  L.n2w = F.tensor(p + ".norm_ff.weight", {F.cfg.enc_dim});
  L.n2b = F.tensor(p + ".norm_ff.bias", {F.cfg.enc_dim});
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
  std::vector<array> bs;
  if (q.has_bias) bs.push_back(q.b);
  if (k.has_bias) bs.push_back(k.b);
  if (v.has_bias) bs.push_back(v.b);
  B.qkv.has_bias = bs.size() == 3;
  if (B.qkv.has_bias) B.qkv.b = mx::concatenate(bs, 0);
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
  fb_w = tensor(D + "final_block.block.2.weight", {ch});
  fb_b = tensor(D + "final_block.block.2.bias", {ch});
  fp = load_conv(D + "final_proj");

  build_constants();
  blob.clear();
  blob.shrink_to_fit();
  index.clear();
}

// Time embedding for the single meanflow step (t=0, r=1) and the Mish->linear
// projection the resnets add to every position. Both are constants of the
// voice-independent graph, so they are computed once here instead of per chunk.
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
  temb_mlp = mx::reshape(linear(mish(temb_raw), d0r.mlp, quant), {1, 1, cfg.est_ch});
  mx::eval(temb, temb_mlp);
}

std::vector<float> FlowImpl::run(const std::vector<int>& tokens,
                                 const std::vector<int>& prompt_token,
                                 const std::vector<float>& prompt_feat,
                                 int prompt_frames,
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
  // channels-last -> [n_mels, frames]
  array out = mx::transpose(mel, {0, 2, 1});
  const int frames = out.shape(2);
  array host = mx::contiguous(mx::astype(out, mx::float32));
  mx::eval(host);
  prof.report();
  std::vector<float> result(size_t(cfg.n_mels) * frames);
  std::memcpy(result.data(), host.data<float>(), result.size() * 4);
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

std::vector<float> Flow::mel(const std::vector<int>& tokens,
                             const std::vector<int>& prompt_token,
                             const std::vector<float>& prompt_feat,
                             int prompt_frames, const std::vector<float>& spks,
                             const float* z, uint64_t seed) {
  return impl_->run(tokens, prompt_token, prompt_feat, prompt_frames, spks, z,
                    seed, false);
}

std::vector<float> Flow::mel_all(const std::vector<int>& tokens,
                                 const std::vector<int>& prompt_token,
                                 const std::vector<float>& prompt_feat,
                                 int prompt_frames, const std::vector<float>& spks,
                                 const float* z, uint64_t seed) {
  return impl_->run(tokens, prompt_token, prompt_feat, prompt_frames, spks, z,
                    seed, true);
}

}  // namespace vocoder
