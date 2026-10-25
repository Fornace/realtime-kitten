// KittenTTS 2 ternary speech LM: Metal 4.1 compute kernels.
//
// Weights stay packed as 2-bit trits: every 128-wide group is 64 uint32 words
// (code 0 -> -1, 1 -> 0, 2 -> +1) plus one scale. At load time the checkpoint's
// base-3 bytes are repacked into that form AND into a k-blocked tile layout,
// [row_block=128][kblock=64][row_in_block][4 words], so a warp reading one k-block
// across 32 consecutive rows touches 512 contiguous bytes instead of 32 strided
// 4-byte words. Scales are stored transposed, [group][row], in the bf16 the checkpoint
// ships, for the same reason.
//
// Activations are fp32. That is not a luxury here: this checkpoint's residual stream
// reaches ~6.6e5, outside fp16 range, which is why the published backend runs bf16.
// Accumulation is fp32 in the decode path; the prefill latency path (k_gemm_h2)
// accumulates fp16 pairs inside one 64-weight block before flushing to fp32
// (documented deviation, measured by test_lm), and k_gemm_f32 is the exact variant.
//
// Decode (one token) reads the 352 MB of packed weights once: 8 warps per
// threadgroup split K, one lane per output row, warp partials combined in threadgroup
// memory, and column-0 compact vectors are the only activations it publishes.
// Prefill (<= 16 tokens) reads them once too: one dispatch per matrix, 8 warps
// splitting K and meeting in threadgroup memory, each lane owning 2 rows x ncols
// columns so one 2-bit code feeds up to 16 multiply-accumulates.

#include <metal_stdlib>
using namespace metal;

constant uint kHidden = 2048;
// Activations in this checkpoint reach ~1e6, far outside half's 65504, so the fp16
// copies the fast prefill GEMM reads are stored divided by kActScale; the group
// scale is multiplied back when the fp16 accumulator flushes to fp32.
constant constexpr float kActScale = 1024.0f;

constant uint kCols = 16;      // padded column count of every 2-D activation buffer
constant uint kHeads = 16;
constant uint kKvHeads = 8;
constant uint kHeadDim = 128;

// ---------------------------------------------------------------------------
// helpers

inline float bf16_to_float(ushort bits) {
  return as_type<float>(uint(bits) << 16);
}

// flip a float into a monotonic uint so a threshold can be bisected
inline uint float_key(float v) {
  uint u = as_type<uint>(v);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

struct Rng {
  uint64_t state;
  uint next() {
    state += 0x9E3779B97F4A7C15ull;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    z = z ^ (z >> 31);
    return uint(z >> 32);
  }
  float uniform() { return float(next() >> 8) * (1.0f / 16777216.0f); }
};

// ---------------------------------------------------------------------------
// input embeddings

struct EmbedU {
  uint speaker;   // unused when the step buffer carries per-chunk flags
  uint from_gpu;  // 1: decode, token id from token_in; else ids from tokbuf[step]
};

// step buffer layout, one region per pipeline (decode / prefill):
//   [0]                step index, advanced once per token or per prefill chunk
//   [1 + step]         KV position of that step
//   [256 + step]       padded column count (multiple of 4) for that step
//   [512 + step]       real token count for that step
constant uint kStepIndex = 0;
constant uint kStepPos = 8;
constant uint kStepCols = 264;
constant uint kStepCount = 520;
constant uint kStepSpeaker = 776;

kernel void k_embed(device const EmbedU& u [[buffer(0)]],
                    device const ushort* embed [[buffer(1)]],
                    device const float* speaker [[buffer(2)]],
                    device float* out [[buffer(3)]],
                    device const uint* token_in [[buffer(4)]],
                    device const uint* tokbuf [[buffer(5)]],
                    device const uint* stepbuf [[buffer(6)]],
                    uint gid [[thread_position_in_grid]]) {
  uint row = gid / kCols;
  uint col = gid % kCols;
  if (row >= kHidden) return;
  uint step = stepbuf[kStepIndex];
  uint n = u.from_gpu ? 1u : stepbuf[kStepCount + step];
  bool is_speaker = (stepbuf[kStepSpeaker + step] != 0u);
  float v = 0.0f;
  if (col < n) {
    if (is_speaker && col == 0) {
      v = speaker[row];
    } else {
      uint id = u.from_gpu ? token_in[0] : tokbuf[step * kCols + col];
      v = bf16_to_float(embed[id * kHidden + row]);
    }
  }
  out[row * kCols + col] = v;
}

// ---------------------------------------------------------------------------
// RMSNorm over the hidden dimension: one threadgroup per column. Produces the fp32
// tile (prefill / residual readers), an fp16 copy (matmul inputs) and the compact
// column-0 vector the decode GEMV streams.

struct NormU {
  float eps;
  uint n;
  uint dec;  // 1: decode, the column-0 compact vector is the only consumer
  uint pad;
};

kernel void k_rmsnorm(device const NormU& u [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device const float* w [[buffer(2)]],
                      device float* y [[buffer(3)]],
                      device half* yh [[buffer(4)]],
                      device float* yc [[buffer(5)]],
                      uint col [[threadgroup_position_in_grid]],
                      uint tid [[thread_position_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      threadgroup float* sh [[threadgroup(0)]]) {
  // the column count comes from the dispatch grid; u.n is only informational
  const uint kThreads = 256;
  const uint per = kHidden / kThreads;  // 8 rows per thread
  float sum = 0.0f;
  for (uint i = 0; i < per; ++i) {
    float v = x[(tid * per + i) * kCols + col];
    sum += v * v;
  }
  sum = simd_sum(sum);
  if (lane == 0) sh[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float total = 0.0f;
  for (uint i = 0; i < kThreads / 32; ++i) total += sh[i];
  float rms = rsqrt(total / float(kHidden) + u.eps);
  if (u.dec) {
    // decode reads column 0 only: the compact vector is the whole output, and the
    // strided tile stores would touch one cache line per row for 8 KB of data
    for (uint i = 0; i < per; ++i) {
      uint r = tid * per + i;
      yc[r] = x[r * kCols + col] * rms * w[r];
    }
    return;
  }
  for (uint i = 0; i < per; ++i) {
    uint r = tid * per + i;
    float v = x[r * kCols + col] * rms * w[r];
    y[r * kCols + col] = v;
    yh[r * kCols + col] = half(v * (1.0f / kActScale));
    if (col == 0) yc[r] = v;
  }
}

// ---------------------------------------------------------------------------
// Single-token GEMV over packed ternary weights.
//
// Threadgroup = 256 threads = 8 warps. A warp covers 32 consecutive output rows and
// one eighth of K, so a warp instruction reads 512 contiguous bytes of weights while
// the eight warps stage different K ranges. Warp partials meet in threadgroup memory.

struct GemvU {
  uint nmat;
  uint residual;  // 1: add into the output of matrix 0 instead of storing
  uint rows[3];
  uint k[3];
  uint woff[3];
  uint soff[3];
};

kernel void k_gemv(device const GemvU& u [[buffer(0)]],
                   device const uint* W [[buffer(1)]],
                   device const ushort* S [[buffer(2)]],
                   device const float* x [[buffer(3)]],
                   device float* o0 [[buffer(4)]],
                   device float* o1 [[buffer(5)]],
                   device float* o2 [[buffer(6)]],
                   uint tgid [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]],
                   uint warp [[simdgroup_index_in_threadgroup]],
                   threadgroup float* sh [[threadgroup(0)]]) {
  uint row = tgid * 32u + lane;
  uint m = 0u;
  uint base = 0u;
  for (uint i = 0; i < u.nmat; ++i) {
    if (row < base + u.rows[i]) {
      m = i;
      break;
    }
    base += u.rows[i];
    m = i + 1u;
  }
  if (m >= u.nmat) return;

  uint r = row - base;
  const uint K = u.k[m];
  const uint kblocks = K >> 6;
  const uint tile = u.woff[m] + (r >> 7) * kblocks * 512u + (r & 127u) * 4u;
  device const uint* wrow = W + tile;
  device const ushort* srow = S + u.soff[m] + r;

  const uint per_warp = kblocks >> 3;
  uint kb = warp * per_warp;
  uint kb_end = min(kb + per_warp, kblocks);
  float acc = 0.0f;
  for (; kb < kb_end; ++kb) {
    uint4 w = *(device const uint4*)(wrow + kb * 512u);
    float sc = bf16_to_float(srow[(kb >> 1) * u.rows[m]]);
    device const float* xb = x + (kb << 6);
    // Code 0/1/2 converts to 0.0/1.0/2.0 and the -1 is taken once per k-block out of the
    // sum of x, which removes one float op per weight from the inner loop (measurably
    // the fastest exact mapping; an int->float plus a subtract per weight costs a few
    // percent of the whole decode step).
    // Four independent accumulators: one chain of 64 dependent FMAs would stall on its
    // own latency instead of the memory it is waiting for.
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    uint words[4] = {w.x, w.y, w.z, w.w};
    for (uint wi = 0; wi < 4; ++wi) {
      uint wd = words[wi];
      device const float4* xf = (device const float4*)(xb + wi * 16u);
      for (uint j = 0; j < 4; ++j) {
        float4 a = xf[j];
        b0 = fma(a.x, float(int(wd & 3u)), b0);
        b1 = fma(a.y, float(int((wd >> 2u) & 3u)), b1);
        b2 = fma(a.z, float(int((wd >> 4u) & 3u)), b2);
        b3 = fma(a.w, float(int((wd >> 6u) & 3u)), b3);
        wd >>= 8;
      }
    }
    // sum of the 64 x values of this k-block, two per lane, reduced across the warp
    float sx = simd_sum(xb[lane] + xb[32u + lane]);
    acc = fma(b0 + b1 + b2 + b3, sc, fma(-sx, sc, acc));
  }
  sh[warp * 32u + lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += sh[i * 32u + lane];
    if (m == 0) {
      if (u.residual) {
        o0[r * kCols] += total;
      } else {
        o0[r * kCols] = total;
      }
    } else if (m == 1) {
      o1[r * kCols] = total;
    } else {
      o2[r * kCols] = total;
    }
  }
}

// ---------------------------------------------------------------------------
// Per-head q/k RMSNorm + half-split RoPE + KV cache write.
//
// One simdgroup per (head, position): 32 lanes x 4 dims. RoPE pairs dim d with
// d + 64, which is lane ^ 16, so one simd_shuffle_xor moves the partner half.

struct RopeU {
  uint layer;
  uint cap;
  float eps;
  uint pad;
};

kernel void k_norm_rope_kv(device const RopeU& u [[buffer(0)]],
                           device float* q [[buffer(1)]],
                           device float* k [[buffer(2)]],
                           device float* v [[buffer(3)]],
                           device const float* qw [[buffer(4)]],
                           device const float* kw [[buffer(5)]],
                           device float* kv [[buffer(6)]],
                           device const float* freqs [[buffer(7)]],
                           device const uint* stepbuf [[buffer(8)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]],
                           threadgroup float* sh [[threadgroup(0)]]) {
  uint unit = tg.x * 4u + sg;  // 0..23: 16 q heads then 8 kv heads
  uint j = tg.y;
  uint step = stepbuf[kStepIndex];
  uint base_pos = stepbuf[kStepPos + step];
  bool is_q = unit < kHeads;
  uint head = is_q ? unit : unit - kHeads;
  device float* src = is_q ? q : k;
  device const float* nw = is_q ? qw : kw;
  uint row0 = head * kHeadDim + lane * 4u;

  float v0 = src[(row0 + 0) * kCols + j];
  float v1 = src[(row0 + 1) * kCols + j];
  float v2 = src[(row0 + 2) * kCols + j];
  float v3 = src[(row0 + 3) * kCols + j];
  float sum = simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
  float rms = rsqrt(sum / float(kHeadDim) + u.eps);
  // normalized head published through threadgroup memory: RoPE pairs dim d with
  // d + 64, which is lane ^ 16, and both halves must read pre-rotation values
  threadgroup float* mine = sh + sg * kHeadDim;
  // q_norm/k_norm are per-head weights of width kHeadDim, so they index by the
  // dimension inside the head, never by the row of the stacked projection
  uint nd = lane * 4u;
  mine[nd + 0u] = v0 * rms * nw[nd + 0u];
  mine[nd + 1u] = v1 * rms * nw[nd + 1u];
  mine[nd + 2u] = v2 * rms * nw[nd + 2u];
  mine[nd + 3u] = v3 * rms * nw[nd + 3u];
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float n0 = mine[lane * 4u + 0u];
  float n1 = mine[lane * 4u + 1u];
  float n2 = mine[lane * 4u + 2u];
  float n3 = mine[lane * 4u + 3u];
  uint partner = (lane ^ 16u) * 4u;
  float p0 = mine[partner + 0u];
  float p1 = mine[partner + 1u];
  float p2 = mine[partner + 2u];
  float p3 = mine[partner + 3u];

  uint fbase = (lane & 15u) * 4u;
  float pos = float(base_pos + j);
  bool lo = lane < 16u;
  float a0 = pos * freqs[fbase + 0u];
  float a1 = pos * freqs[fbase + 1u];
  float a2 = pos * freqs[fbase + 2u];
  float a3 = pos * freqs[fbase + 3u];
  float c0 = cos(a0), s0 = sin(a0);
  float c1 = cos(a1), s1 = sin(a1);
  float c2 = cos(a2), s2 = sin(a2);
  float c3 = cos(a3), s3 = sin(a3);
  float o0 = lo ? n0 * c0 - p0 * s0 : n0 * c0 + p0 * s0;
  float o1 = lo ? n1 * c1 - p1 * s1 : n1 * c1 + p1 * s1;
  float o2 = lo ? n2 * c2 - p2 * s2 : n2 * c2 + p2 * s2;
  float o3 = lo ? n3 * c3 - p3 * s3 : n3 * c3 + p3 * s3;

  src[(row0 + 0) * kCols + j] = o0;
  src[(row0 + 1) * kCols + j] = o1;
  src[(row0 + 2) * kCols + j] = o2;
  src[(row0 + 3) * kCols + j] = o3;
  if (is_q) return;

  uint pos_idx = base_pos + j;
  if (pos_idx >= u.cap) return;
  device float* kbase = kv + (uint(u.layer * 16u + head) * u.cap + pos_idx) * kHeadDim;
  device float* vbase = kv + (uint(u.layer * 16u + 8u + head) * u.cap + pos_idx) * kHeadDim;
  kbase[lane * 4u + 0u] = o0;
  kbase[lane * 4u + 1u] = o1;
  kbase[lane * 4u + 2u] = o2;
  kbase[lane * 4u + 3u] = o3;
  vbase[lane * 4u + 0u] = v[(row0 + 0) * kCols + j];
  vbase[lane * 4u + 1u] = v[(row0 + 1) * kCols + j];
  vbase[lane * 4u + 2u] = v[(row0 + 2) * kCols + j];
  vbase[lane * 4u + 3u] = v[(row0 + 3) * kCols + j];
}

// ---------------------------------------------------------------------------
// Attention: one simdgroup per (head, query position), 4 dims per lane, online
// softmax so every K/V entry is read once. Causal by construction: the query at
// position p walks keys 0..p, which for prefill includes the rows just written.

struct AttnU {
  uint layer;
  uint cap;
  float scale;
  uint dec;  // 1: decode, publish the compact column-0 vector only
};

kernel void k_attn(device const AttnU& u [[buffer(0)]],
                   device const float* q [[buffer(1)]],
                   device const float* kv [[buffer(2)]],
                   device float* out [[buffer(3)]],
                   device float* outc [[buffer(4)]],
                   device const uint* stepbuf [[buffer(5)]],
                   device half* outh [[buffer(6)]],
                   uint2 tg [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]]) {
  uint head = tg.x;
  uint j = tg.y;
  uint step = stepbuf[kStepIndex];
  uint pos = stepbuf[kStepPos + step] + j;
  if (pos >= u.cap) return;
  // grouped-query attention: two query heads share one KV head
  uint kv_head = head >> 1;
  uint row0 = head * kHeadDim + lane * 4u;
  float q0 = q[(row0 + 0) * kCols + j];
  float q1 = q[(row0 + 1) * kCols + j];
  float q2 = q[(row0 + 2) * kCols + j];
  float q3 = q[(row0 + 3) * kCols + j];

  device const float* kbase = kv + (uint(u.layer * 16u + kv_head) * u.cap) * kHeadDim;
  device const float* vbase = kv + (uint(u.layer * 16u + 8u + kv_head) * u.cap) * kHeadDim;
  float m = -1.0e30f;
  float l = 0.0f;
  float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  for (uint t = 0; t <= pos; ++t) {
    uint off = t * kHeadDim + lane * 4u;
    float dot = q0 * kbase[off + 0] + q1 * kbase[off + 1] + q2 * kbase[off + 2] +
                q3 * kbase[off + 3];
    float s = simd_sum(dot) * u.scale;
    float m_new = max(m, s);
    float corr = exp(m - m_new);
    float p = exp(s - m_new);
    l = l * corr + p;
    o0 = fma(p, vbase[off + 0], o0 * corr);
    o1 = fma(p, vbase[off + 1], o1 * corr);
    o2 = fma(p, vbase[off + 2], o2 * corr);
    o3 = fma(p, vbase[off + 3], o3 * corr);
    m = m_new;
  }
  float inv = 1.0f / l;
  if (u.dec) {
    // one query position: the strided tile stores cost a cache line per row, and
    // nothing downstream of decode reads them
    if (j == 0) {
      outc[row0 + 0] = o0 * inv;
      outc[row0 + 1] = o1 * inv;
      outc[row0 + 2] = o2 * inv;
      outc[row0 + 3] = o3 * inv;
    }
    return;
  }
  out[(row0 + 0) * kCols + j] = o0 * inv;
  out[(row0 + 1) * kCols + j] = o1 * inv;
  out[(row0 + 2) * kCols + j] = o2 * inv;
  out[(row0 + 3) * kCols + j] = o3 * inv;
  outh[(row0 + 0) * kCols + j] = half(o0 * inv * (1.0f / kActScale));
  outh[(row0 + 1) * kCols + j] = half(o1 * inv * (1.0f / kActScale));
  outh[(row0 + 2) * kCols + j] = half(o2 * inv * (1.0f / kActScale));
  outh[(row0 + 3) * kCols + j] = half(o3 * inv * (1.0f / kActScale));
  if (j == 0) {
    outc[row0 + 0] = o0 * inv;
    outc[row0 + 1] = o1 * inv;
    outc[row0 + 2] = o2 * inv;
    outc[row0 + 3] = o3 * inv;
  }
}

// ---------------------------------------------------------------------------
// SiLU(gate) * up, with the compact column-0 copy for the decode GEMV.

struct SiluU {
  uint rows;
};

kernel void k_silu_mul(device const SiluU& u [[buffer(0)]],
                       device const float* gate [[buffer(1)]],
                       device const float* up [[buffer(2)]],
                       device float* out [[buffer(3)]],
                       device half* outh [[buffer(4)]],
                       device float* outc [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
  uint row = gid / kCols;
  uint col = gid % kCols;
  if (row >= u.rows) return;
  uint idx = row * kCols + col;
  float g = gate[idx];
  float v = (g / (1.0f + exp(-g))) * up[idx];
  out[idx] = v;
  outh[idx] = half(v * (1.0f / kActScale));
  if (col == 0) outc[row] = v;
}

// Decode: one thread per row, one column, compact output only.
kernel void k_silu_mul_dec(device const SiluU& u [[buffer(0)]],
                           device const float* gate [[buffer(1)]],
                           device const float* up [[buffer(2)]],
                           device float* outc [[buffer(3)]],
                           uint gid [[thread_position_in_grid]]) {
  uint row = gid;
  if (row >= u.rows) return;
  uint idx = row * kCols;
  float g = gate[idx];
  outc[row] = (g / (1.0f + exp(-g))) * up[idx];
}

// ---------------------------------------------------------------------------
// Prefill GEMM over packed ternary weights: one dispatch per matrix.
//
// grid = (rows / 64, 1, 1); threadgroup = 256 threads = 8 warps.
//   * each lane owns 2 consecutive rows, so a warp instruction reads 1024 contiguous
//     bytes of one 128-row k-block tile with a register footprint small enough to keep
//     several threadgroups resident per core
//   * warp w accumulates one eighth of K, so the K-splits meet in threadgroup memory
//     instead of round-tripping partial sums through DRAM (and there is no k_reduce
//     dispatch at all)
//
// k_gemm_h2 accumulates fp16 pairs inside one 64-weight block and flushes to fp32 per
// block (about half the instructions, with a measured logit deviation reported by
// test_lm); k_gemm_f32 accumulates the whole K range in fp32.

struct GemmU {
  uint rows;
  uint k;
  uint kblocks;
  uint chunk;   // k-blocks per warp (an eighth of K)
  uint woff;
  uint soff;
  uint residual;
  uint pad;
};

constant uint kGemmWarps = 8;
constant uint kGemmRows = 32;       // rows per threadgroup
constant uint kGemmRowsPerLane = 1;

template <bool EXACT>
inline void gemm_fused(device const uint* W,
                       device const ushort* S,
                       device const float* xf,
                       device const half* xh,
                       device float* out,
                       device const float* residual,
                       device const GemmU& u,
                       uint ncols,
                       uint block,
                       uint lane,
                       uint warp,
                       threadgroup float* tile) {
  const uint local = lane * kGemmRowsPerLane;   // first row of this lane
  const uint rb = block >> 2;                   // 128-row tile holding this block
  const uint roff = (block & 3u) * kGemmRows + local;
  const uint row0 = block * kGemmRows + local;  // global row
  const uint np = EXACT ? (ncols / 4u) : (ncols / 2u);
  const uint kb0 = warp * u.chunk;
  const uint kb1 = kb0 + u.chunk;

  device const uint* wrow = W + u.woff + rb * u.kblocks * 512u + roff * 4u;
  device const ushort* srow = S + u.soff + row0;

  float accp[kGemmRowsPerLane][8][2];
#pragma unroll
  for (uint r = 0; r < kGemmRowsPerLane; ++r)
#pragma unroll
    for (uint p = 0; p < 8; ++p) {
      accp[r][p][0] = 0.0f;
      accp[r][p][1] = 0.0f;
    }

  for (uint kb = kb0; kb < kb1; ++kb) {
    uint4 w[kGemmRowsPerLane];
    device const uint* wtile = wrow + kb * 512u;
    uint g = (kb >> 1) * u.rows;
    float sc[kGemmRowsPerLane];
#pragma unroll
    for (uint r = 0; r < kGemmRowsPerLane; ++r) {
      w[r] = *(device const uint4*)(wtile + r * 4u);
      sc[r] = bf16_to_float(srow[g + r]);
    }

    // fp16 pairs: one half2 covers two columns of the same weight code
    half2 h[kGemmRowsPerLane][8];
#pragma unroll
    for (uint r = 0; r < kGemmRowsPerLane; ++r)
#pragma unroll
      for (uint p = 0; p < 8; ++p) h[r][p] = half2(0.0h);

    uint kk0 = kb << 6;
    for (uint wi = 0; wi < 4; ++wi) {
      uint d[kGemmRowsPerLane];
#pragma unroll
      for (uint r = 0; r < kGemmRowsPerLane; ++r) d[r] = w[r][wi];
      uint base = (kk0 + wi * 16u) * kCols;
      for (uint j = 0; j < 16; ++j, base += kCols) {
        if (EXACT) {
          float4 a[4];
#pragma unroll
          for (uint p = 0; p < 4; ++p) {
            a[p] = (p < np) ? *(device const float4*)(xf + base + p * 4u) : float4(0.0f);
          }
#pragma unroll
          for (uint r = 0; r < kGemmRowsPerLane; ++r) {
            float cw = (float(int(d[r] & 3u)) - 1.0f) * sc[r];
            d[r] >>= 2;
#pragma unroll
            for (uint p = 0; p < 4; ++p) {
              accp[r][p * 2u][0] = fma(a[p].x, cw, accp[r][p * 2u][0]);
              accp[r][p * 2u][1] = fma(a[p].y, cw, accp[r][p * 2u][1]);
              accp[r][p * 2u + 1u][0] = fma(a[p].z, cw, accp[r][p * 2u + 1u][0]);
              accp[r][p * 2u + 1u][1] = fma(a[p].w, cw, accp[r][p * 2u + 1u][1]);
            }
          }
        } else {
          // one 16-byte load covers 8 columns, so the whole padded row is 2 loads
          uint4 xl = *(device const uint4*)(xh + base);
          uint4 xr = *(device const uint4*)(xh + base + 8u);
          half2 a[8] = {as_type<half2>(xl.x), as_type<half2>(xl.y), as_type<half2>(xl.z),
                        as_type<half2>(xl.w), as_type<half2>(xr.x), as_type<half2>(xr.y),
                        as_type<half2>(xr.z), as_type<half2>(xr.w)};
#pragma unroll
          for (uint r = 0; r < kGemmRowsPerLane; ++r) {
            half cw = half(float(int(d[r] & 3u)) - 1.0f);
            d[r] >>= 2;
            half2 cc = half2(cw, cw);
#pragma unroll
            for (uint p = 0; p < 8; ++p) h[r][p] += a[p] * cc;
          }
        }
      }
    }
    if (!EXACT) {
#pragma unroll
      for (uint r = 0; r < kGemmRowsPerLane; ++r) {
        float s = sc[r] * kActScale;
#pragma unroll
        for (uint p = 0; p < 8; ++p) {
          float2 v = float2(h[r][p]);
          accp[r][p][0] = fma(v.x, s, accp[r][p][0]);
          accp[r][p][1] = fma(v.y, s, accp[r][p][1]);
        }
      }
    }
  }

  // K-split reduction in threadgroup memory: warp 0 stores its partial, warps 1..7 add
  // theirs in turn, and the last warp writes the finished tile out.
  if (warp == 0) {
#pragma unroll
    for (uint r = 0; r < kGemmRowsPerLane; ++r) {
      uint idx = (local + r) * kCols;
#pragma unroll
      for (uint p = 0; p < 8; ++p) {
        tile[idx + p * 2u + 0u] = accp[r][p][0];
        tile[idx + p * 2u + 1u] = accp[r][p][1];
      }
    }
  }
  for (uint stage = 1; stage < kGemmWarps; ++stage) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp == stage) {
#pragma unroll
      for (uint r = 0; r < kGemmRowsPerLane; ++r) {
        uint idx = (local + r) * kCols;
#pragma unroll
        for (uint p = 0; p < 8; ++p) {
          tile[idx + p * 2u + 0u] += accp[r][p][0];
          tile[idx + p * 2u + 1u] += accp[r][p][1];
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == kGemmWarps - 1u) {
#pragma unroll
    for (uint r = 0; r < kGemmRowsPerLane; ++r) {
      // the reduction tile is block-local; the residual and the output are global
      uint idx = (local + r) * kCols;
      uint gidx = (block * kGemmRows + local + r) * kCols;
#pragma unroll
      for (uint p = 0; p < 8; ++p) {
        float v0 = tile[idx + p * 2u + 0u];
        float v1 = tile[idx + p * 2u + 1u];
        if (u.residual) {
          v0 += residual[gidx + p * 2u + 0u];
          v1 += residual[gidx + p * 2u + 1u];
        }
        out[gidx + p * 2u + 0u] = v0;
        out[gidx + p * 2u + 1u] = v1;
      }
    }
  }
}

kernel void k_gemm_h2(device const GemmU& u [[buffer(0)]],
                      device const uint* W [[buffer(1)]],
                      device const ushort* S [[buffer(2)]],
                      device const float* xf [[buffer(3)]],
                      device const half* xh [[buffer(4)]],
                      device float* out [[buffer(5)]],
                      device const float* residual [[buffer(6)]],
                      device const uint* stepbuf [[buffer(7)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint warp [[simdgroup_index_in_threadgroup]],
                      threadgroup float* tile [[threadgroup(0)]]) {
  uint ncols = stepbuf[kStepCols + stepbuf[kStepIndex]];
  gemm_fused<false>(W, S, xf, xh, out, residual, u, ncols, tgid, lane, warp, tile);
}

kernel void k_gemm_f32(device const GemmU& u [[buffer(0)]],
                       device const uint* W [[buffer(1)]],
                       device const ushort* S [[buffer(2)]],
                       device const float* xf [[buffer(3)]],
                       device const half* xh [[buffer(4)]],
                       device float* out [[buffer(5)]],
                       device const float* residual [[buffer(6)]],
                       const device uint* stepbuf [[buffer(7)]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint warp [[simdgroup_index_in_threadgroup]],
                       threadgroup float* tile [[threadgroup(0)]]) {
  uint ncols = stepbuf[kStepCols + stepbuf[kStepIndex]];
  gemm_fused<true>(W, S, xf, xh, out, residual, u, ncols, tgid, lane, warp, tile);
}

// ---------------------------------------------------------------------------
// Copy one column of a prefill tile into a vector: only the last position's hidden
// state produces logits.

struct ExtractU {
  uint rows;
  uint col;
};

kernel void k_extract_col(device const ExtractU& u [[buffer(0)]],
                          device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],
                          uint gid [[thread_position_in_grid]]) {
  if (gid >= u.rows) return;
  out[gid] = x[gid * kCols + u.col];
}

// ---------------------------------------------------------------------------
// lm_head over the active speech/control slice: 6572 rows x 2048 bf16 weights.
// One lane per output row, 8 warps splitting K, partials in threadgroup memory.

struct LmU {
  uint rows;
  uint k;
};

kernel void k_lm_head(device const LmU& u [[buffer(0)]],
                      device const float* x [[buffer(1)]],
                      device const ushort* head [[buffer(2)]],
                      device float* logits [[buffer(3)]],
                      uint tgid [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],
                      uint warp [[simdgroup_index_in_threadgroup]],
                      threadgroup float* sh [[threadgroup(0)]]) {
  uint row = tgid * 32u + lane;
  float acc = 0.0f;
  if (row < u.rows) {
    device const ushort* wrow = head + (uint64_t)row * u.k;
    uint per = u.k >> 3;
    uint k1 = min(warp * per + per, u.k);
    for (uint k = warp * per; k < k1; k += 4u) {
      ushort4 b = *(device const ushort4*)(wrow + k);
      float4 a = *(device const float4*)(x + k);
      acc = fma(a.x, bf16_to_float(b.x), acc);
      acc = fma(a.y, bf16_to_float(b.y), acc);
      acc = fma(a.z, bf16_to_float(b.z), acc);
      acc = fma(a.w, bf16_to_float(b.w), acc);
    }
  }
  sh[warp * 32u + lane] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp == 0 && row < u.rows) {
    float total = 0.0f;
    for (uint i = 0; i < 8; ++i) total += sh[i * 32u + lane];
    logits[row] = total;
  }
}

// ---------------------------------------------------------------------------
// Sampling, stage 1: penalties, temperature, exact top-k threshold, candidate gather.
//
// KittenTTS 2 decodes over this 6,572-token slice, so top-k/top-p act on the slice.
// The k-th largest value is found by bisecting its monotonic uint key (exact, no
// sorting pass over the slice), then everything above it is gathered and ties fill
// the remaining places.

struct SampleU {
  uint slice_start;
  uint rows;
  float temperature;
  float top_p;
  float min_p;
  float penalty;
  float run_penalty;
  uint top_k;
  uint run_grace;
  uint audio_lo;
  uint audio_hi;
  uint window;
  uint exempt0;
  uint exempt1;
  uint ring;
};

constant uint kStateLast = 0;
constant uint kStateRun = 1;
constant uint kStateGen = 2;
constant uint kStateStop = 3;
constant uint kStateRingPos = 4;
constant uint kStateRng = 5;
constant uint kStateRing = 8;   // 64 generated-token slots, ring
constant uint kRingMask = 63;

kernel void k_sample_prep(device const SampleU& u [[buffer(0)]],
                          device float* logits [[buffer(1)]],
                          device uint* state [[buffer(2)]],
                          device uint* candIdx [[buffer(3)]],
                          device float* candVal [[buffer(4)]],
                          device uint* count_out [[buffer(5)]],
                          uint tid [[thread_position_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          threadgroup uint* shu [[threadgroup(0)]]) {
  const uint kThreads = 512;
  uint last = state[kStateLast];
  uint run = state[kStateRun];
  uint gen = state[kStateGen];

  if (tid == 0 && last >= u.audio_lo && last < u.audio_hi && run >= u.run_grace) {
    logits[last - u.slice_start] -= float(run - u.run_grace + 1) * u.run_penalty;
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  uint nwin = min(gen, u.window);
  uint rp = state[kStateRingPos];
  if (tid < nwin) {
    // state[kStateRingPos] is the slot of the most recent token, so the window is
    // slots rp-nwin+1 .. rp. Reading it one slot low would leave the just-drawn
    // token unpenalised and pull in a stale slot from before the window.
    uint slot = (rp + kRingMask + 2u - nwin + tid) & kRingMask;
    uint t = state[kStateRing + slot];
    if (t != u.exempt0 && t != u.exempt1) {
      bool dup = false;
      for (uint k = 0; k < tid; ++k) {
        uint s2 = (rp + kRingMask + 2u - nwin + k) & kRingMask;
        if (state[kStateRing + s2] == t) {
          dup = true;
          break;
        }
      }
      if (!dup) {
        uint j = t - u.slice_start;
        if (j < u.rows) {
          float v = logits[j];
          logits[j] = (v < 0.0f) ? v * u.penalty : v / u.penalty;
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  for (uint i = tid; i < u.rows; i += kThreads) logits[i] /= u.temperature;
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

  uint k = min(u.top_k, u.rows);
  uint threshold_key = 0u;
  if (k < u.rows) {
    uint lo = 0u, hi = 0xFFFFFFFFu;
    while (lo < hi) {
      // (hi - lo + 1) overflows when lo = 0 and hi = 0xFFFFFFFF
      uint mid = lo + ((hi - lo) >> 1) + 1u;
      uint cnt = 0u;
      for (uint i = tid; i < u.rows; i += kThreads) {
        if (float_key(logits[i]) >= mid) ++cnt;
      }
      cnt = simd_sum(cnt);
      if (lane == 0) shu[1 + sg] = cnt;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (tid == 0) {
        uint total = 0u;
        for (uint i = 0; i < kThreads / 32; ++i) total += shu[1 + i];
        shu[0] = (total >= k) ? 1u : 0u;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      uint verdict = shu[0];
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (verdict) lo = mid; else hi = mid - 1u;
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threshold_key = lo;
  }

  if (tid == 0) shu[0] = 0u;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint i = tid; i < u.rows; i += kThreads) {
    if (float_key(logits[i]) > threshold_key) {
      uint slot = atomic_fetch_add_explicit((threadgroup atomic_uint*)&shu[0], 1u,
                                            memory_order_relaxed);
      candIdx[slot] = i;
      candVal[slot] = logits[i];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = shu[0];
  uint remaining = (k > above) ? k - above : 0u;
  for (uint i = tid; i < u.rows; i += kThreads) {
    if (float_key(logits[i]) == threshold_key) {
      uint slot = atomic_fetch_add_explicit((threadgroup atomic_uint*)&shu[0], 1u,
                                            memory_order_relaxed);
      if (slot - above < remaining) {
        candIdx[slot] = i;
        candVal[slot] = logits[i];
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) count_out[0] = k;
}

// ---------------------------------------------------------------------------
// Sampling, stage 2: sort the (<= 128) candidates ascending, then walk them from the
// top applying top_p and min_p in the reference order, and draw one token.

struct DrawU {
  uint count;
  float top_p;
  float min_p;
  uint speech_end;
  uint stop;
  uint slice_start;
};

constant uint kDrawN = 128;

kernel void k_sample_draw(device const DrawU& u [[buffer(0)]],
                          device const uint* candIdx [[buffer(1)]],
                          device const float* candVal [[buffer(2)]],
                          device uint* state [[buffer(3)]],
                          device uint* out_token [[buffer(4)]],
                          uint tid [[thread_position_in_threadgroup]],
                          threadgroup float* shv [[threadgroup(0)]],
                          threadgroup uint* shi [[threadgroup(1)]]) {
  if (tid < kDrawN) {
    shv[tid] = (tid < u.count) ? candVal[tid] : -1.0e30f;
    shi[tid] = (tid < u.count) ? candIdx[tid] : 0u;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // bitonic sort, ascending
  for (uint size = 2; size <= kDrawN; size <<= 1) {
    for (uint stride = size >> 1; stride > 0; stride >>= 1) {
      if (tid < kDrawN / 2) {
        uint i = (tid / stride) * stride * 2 + (tid % stride);
        uint j = i + stride;
        bool asc = ((i & size) == 0);
        bool swap = asc ? (shv[i] > shv[j]) : (shv[i] < shv[j]);
        if (swap) {
          float tv = shv[i];
          shv[i] = shv[j];
          shv[j] = tv;
          uint ti = shi[i];
          shi[i] = shi[j];
          shi[j] = ti;
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
  }

  if (tid == 0) {
    uint n = u.count;
    // the ascending sort puts the count real candidates at the top of the padded list
    const uint top = kDrawN - 1u;
    float vmax = shv[top];
    float sum = 0.0f;
    for (uint i = 0; i < n; ++i) sum += exp(shv[kDrawN - n + i] - vmax);
    float inv = 1.0f / sum;
    float pmax = inv;  // probability of the top candidate
    float minp = u.min_p * pmax;

    // walk from the most likely downwards
    float cum = 0.0f;
    uint keep = 0u;
    for (uint d = 0; d < n; ++d) {
      uint idx = top - d;
      float p = exp(shv[idx] - vmax) * inv;
      if (d > 0 && cum >= u.top_p) break;
      if (u.min_p > 0.0f && d > 0 && p < minp) break;
      keep = d + 1u;
      cum += p;
    }
    if (keep == 0u) keep = 1u;
    float total = 0.0f;
    for (uint d = 0; d < keep; ++d) total += exp(shv[top - d] - vmax);
    Rng rng;
    rng.state = (uint64_t(state[kStateRng]) << 32) | uint64_t(state[kStateRng + 1]);
    float r = rng.uniform() * total;
    state[kStateRng] = uint(rng.state >> 32);
    state[kStateRng + 1] = uint(rng.state & 0xFFFFFFFFu);

    float acc = 0.0f;
    uint pick = keep - 1u;
    for (uint d = 0; d < keep; ++d) {
      uint idx = top - d;
      acc += exp(shv[idx] - vmax);
      if (acc >= r) {
        pick = d;
        break;
      }
    }
    uint idx = top - pick;
    uint token = u.slice_start + shi[idx];
    out_token[0] = token;
    uint written = state[kStateGen];
    if (written < 4096u) out_token[1u + written] = token;
    uint prev = state[kStateLast];
    state[kStateRun] = (token == prev) ? state[kStateRun] + 1u : 1u;
    state[kStateLast] = token;
    uint rpos = (state[kStateRingPos] + 1u) & kRingMask;
    state[kStateRingPos] = rpos;
    state[kStateRing + rpos] = token;
    state[kStateGen] = state[kStateGen] + 1u;
    if (token == u.speech_end || token == u.stop) state[kStateStop] = 1u;
  }
}

// ---------------------------------------------------------------------------
// advance the step counter of one pipeline region

struct StepU {
  uint pad;
};

kernel void k_step_next(device const StepU& u [[buffer(0)]],
                        device uint* stepbuf [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
  if (gid == 0) stepbuf[kStepIndex] += 1u;
}

// ---------------------------------------------------------------------------
// fill

struct FillU {
  uint words;
  uint value;
};

kernel void k_fill(device const FillU& u [[buffer(0)]],
                   device uint* dst [[buffer(1)]],
                   uint gid [[thread_position_in_grid]]) {
  if (gid < u.words) dst[gid] = u.value;
}
