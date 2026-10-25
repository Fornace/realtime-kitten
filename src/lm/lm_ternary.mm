// KittenTTS 2 speech language model host: checkpoint unpacking, Metal 4.1 dispatch.
//
// Everything the GPU needs is bound once at load: buffers, per-dispatch argument
// tables, uniform slots. A decode step is then a fixed list of ~257 dispatches whose
// only per-step state is a position read out of a small step buffer, so the whole
// batch of steps for one command buffer is encoded without touching GPU-visible
// memory the GPU may still be reading. Sampling happens on the GPU, so a token never
// round-trips to the CPU inside a batch.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdio>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "lm_ternary.h"
#include "minjson.h"
#include "qwen_bpe.h"

namespace kitten {
namespace {

// ---------------------------------------------------------------------------
// small utilities

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

inline float bf16_to_float(uint16_t bits) {
  uint32_t u = uint32_t(bits) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// IEEE binary16 -> float32 (the fp16 activation copy the fast prefill consumes)
inline float half_to_float(uint16_t h) {
  const uint32_t sign = uint32_t(h & 0x8000u) << 16;
  const uint32_t exp = (h >> 10) & 0x1Fu;
  const uint32_t mant = h & 0x3FFu;
  uint32_t bits;
  if (exp == 0) {
    if (mant == 0) {
      bits = sign;
    } else {
      uint32_t e = 127 - 15 + 1;
      uint32_t m = mant;
      while ((m & 0x400u) == 0) {
        m <<= 1;
        --e;
      }
      bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

struct MappedFile {
  const uint8_t* data = nullptr;
  size_t size = 0;
  ~MappedFile() { release(); }
  void release() {
    if (data) {
      ::munmap(const_cast<uint8_t*>(data), size);
      data = nullptr;
      size = 0;
    }
  }
};

struct SafetensorInfo {
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t begin = 0;
  uint64_t end = 0;
};

// ---------------------------------------------------------------------------
// voices.json: a 41 MB object of per-voice arrays. Streamed, one voice at a time, so
// the multi-megabyte conditioning arrays we do not need are skipped, never parsed.

class VoiceScanner {
 public:
  explicit VoiceScanner(const std::string& path) : path_(path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open voices file: " + path);
    data_.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    p_ = data_.data();
    end_ = p_ + data_.size();
  }

  std::vector<std::string> names() {
    std::vector<std::string> out;
    p_ = data_.data();
    skip_ws();
    expect('{');
    skip_ws();
    while (p_ < end_ && *p_ != '}') {
      std::string key = parse_string();
      skip_ws();
      expect(':');
      skip_ws();
      out.push_back(key);
      skip_value();
      skip_ws();
      if (p_ < end_ && *p_ == ',') {
        ++p_;
        skip_ws();
      }
    }
    return out;
  }

  Voice voice(const std::string& name) {
    p_ = data_.data();
    skip_ws();
    expect('{');
    skip_ws();
    Voice v;
    while (p_ < end_ && *p_ != '}') {
      std::string key = parse_string();
      skip_ws();
      expect(':');
      skip_ws();
      if (key != name) {
        skip_value();
      } else {
        v.name = key;
        parse_voice_body(v);
      }
      skip_ws();
      if (p_ < end_ && *p_ == ',') {
        ++p_;
        skip_ws();
      }
    }
    if (v.name.empty()) throw std::runtime_error("voice not found: " + name);
    if (v.speaker.size() != size_t(kHidden)) {
      throw std::runtime_error("voice " + name + " has " + std::to_string(v.speaker.size()) +
                               " speaker values, expected " + std::to_string(kHidden));
    }
    return v;
  }

 private:
  void skip_ws() {
    while (p_ < end_ && (*p_ == ' ' || *p_ == '\n' || *p_ == '\r' || *p_ == '\t')) ++p_;
  }
  void expect(char c) {
    if (p_ >= end_ || *p_ != c) throw std::runtime_error(std::string("voices json: expected '") + c + "'");
    ++p_;
  }
  std::string parse_string() {
    expect('"');
    std::string out;
    while (p_ < end_ && *p_ != '"') {
      if (*p_ == '\\') {
        ++p_;
        if (p_ >= end_) break;
        char c = *p_++;
        switch (c) {
          case 'n': out += '\n'; break;
          case 't': out += '\t'; break;
          case 'r': out += '\r'; break;
          case 'b': out += '\b'; break;
          case 'f': out += '\f'; break;
          case 'u': {
            if (p_ + 4 > end_) throw std::runtime_error("voices json: truncated \\u escape");
            unsigned code = 0;
            for (int i = 0; i < 4; ++i) {
              char h = *p_++;
              code <<= 4;
              if (h >= '0' && h <= '9') code |= unsigned(h - '0');
              else if (h >= 'a' && h <= 'f') code |= unsigned(h - 'a' + 10);
              else if (h >= 'A' && h <= 'F') code |= unsigned(h - 'A' + 10);
              else throw std::runtime_error("voices json: bad \\u escape");
            }
            if (code >= 0xD800 && code <= 0xDBFF && p_ + 6 <= end_ && p_[0] == '\\' && p_[1] == 'u') {
              unsigned low = 0;
              const char* save = p_;
              p_ += 2;
              for (int i = 0; i < 4; ++i) {
                char h = *p_++;
                low <<= 4;
                if (h >= '0' && h <= '9') low |= unsigned(h - '0');
                else if (h >= 'a' && h <= 'f') low |= unsigned(h - 'a' + 10);
                else if (h >= 'A' && h <= 'F') low |= unsigned(h - 'A' + 10);
                else throw std::runtime_error("voices json: bad surrogate");
              }
              if (low >= 0xDC00 && low <= 0xDFFF) {
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
              } else {
                p_ = save;
              }
            }
            append_utf8(out, code);
            break;
          }
          default: out += c; break;
        }
      } else {
        out += *p_++;
      }
    }
    expect('"');
    return out;
  }
  static void append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
      out += char(cp);
    } else if (cp < 0x800) {
      out += char(0xC0 | (cp >> 6));
      out += char(0x80 | (cp & 0x3F));
    } else if (cp < 0x10000) {
      out += char(0xE0 | (cp >> 12));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    } else {
      out += char(0xF0 | (cp >> 18));
      out += char(0x80 | ((cp >> 12) & 0x3F));
      out += char(0x80 | ((cp >> 6) & 0x3F));
      out += char(0x80 | (cp & 0x3F));
    }
  }
  void skip_value() {
    skip_ws();
    if (p_ >= end_) throw std::runtime_error("voices json: unexpected end");
    if (*p_ == '"') {
      parse_string();
      return;
    }
    if (*p_ == '{' || *p_ == '[') {
      char open = *p_;
      char close = open == '{' ? '}' : ']';
      int depth = 0;
      while (p_ < end_) {
        char c = *p_;
        if (c == '"') {
          ++p_;
          while (p_ < end_ && *p_ != '"') {
            if (*p_ == '\\') ++p_;
            ++p_;
          }
          ++p_;
          continue;
        }
        if (c == open) ++depth;
        if (c == close) {
          --depth;
          if (depth == 0) {
            ++p_;
            return;
          }
        }
        ++p_;
      }
      throw std::runtime_error("voices json: unbalanced value");
    }
    while (p_ < end_ && *p_ != ',' && *p_ != '}' && *p_ != ']') ++p_;
  }
  double parse_number() {
    skip_ws();
    char* stop = nullptr;
    double v = std::strtod(p_, &stop);
    if (stop == p_) throw std::runtime_error("voices json: expected number");
    p_ = stop;
    return v;
  }
  std::vector<float> parse_float_array() {
    std::vector<float> out;
    skip_ws();
    expect('[');
    skip_ws();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return out;
    }
    while (p_ < end_) {
      out.push_back(float(parse_number()));
      skip_ws();
      if (p_ < end_ && *p_ == ',') {
        ++p_;
        continue;
      }
      break;
    }
    skip_ws();
    expect(']');
    return out;
  }
  std::vector<int32_t> parse_int_array() {
    std::vector<int32_t> out;
    skip_ws();
    expect('[');
    skip_ws();
    if (p_ < end_ && *p_ == ']') {
      ++p_;
      return out;
    }
    while (p_ < end_) {
      out.push_back(int32_t(parse_number()));
      skip_ws();
      if (p_ < end_ && *p_ == ',') {
        ++p_;
        continue;
      }
      break;
    }
    skip_ws();
    expect(']');
    return out;
  }
  void parse_voice_body(Voice& v) {
    skip_ws();
    expect('{');
    skip_ws();
    while (p_ < end_ && *p_ != '}') {
      std::string key = parse_string();
      skip_ws();
      expect(':');
      skip_ws();
      if (key == "transcript") {
        v.transcript = parse_string();
      } else if (key == "reference_tokens") {
        v.reference_tokens = parse_int_array();
      } else if (key == "speaker") {
        v.speaker = parse_float_array();
      } else {
        skip_value();
      }
      skip_ws();
      if (p_ < end_ && *p_ == ',') {
        ++p_;
        skip_ws();
      }
    }
    expect('}');
  }

  std::string path_;
  std::string data_;
  const char* p_ = nullptr;
  const char* end_ = nullptr;
};

// ---------------------------------------------------------------------------
// ternary unpacking: base-3 bytes -> 2-bit trits in the k-blocked tile layout.
//
// Output tile (row_block 128 x kblock 64) holds, for each row, four uint32 words:
// 64 trits, 2 bits each, low trit first. A warp reading one kblock across 32
// consecutive rows therefore touches 512 contiguous bytes.
//
// Codes come from the checkpoint as five base-3 digits per byte, least significant
// digit first; g_lut5[byte] holds those five digits pre-packed as five 2-bit fields.

uint16_t g_lut5[256];
bool g_lut_ready = false;

void init_lut() {
  if (g_lut_ready) return;
  for (int b = 0; b < 256; ++b) {
    uint32_t v = 0;
    int x = b;
    for (int d = 0; d < 5; ++d) {
      uint32_t digit = uint32_t(x % 3);
      x /= 3;
      v |= digit << (2 * d);
    }
    g_lut5[b] = uint16_t(v);
  }
  g_lut_ready = true;
}

void unpack_tile(const uint8_t* codes, uint32_t rows, uint32_t k, uint32_t kblocks,
                 uint32_t tile, uint32_t* dst) {
  uint32_t rb = tile / kblocks;
  uint32_t kb = tile - rb * kblocks;
  uint32_t* out = dst + tile * 512u;
  for (uint32_t r = 0; r < 128; ++r) {
    uint64_t trit0 = uint64_t(rb * 128u + r) * k + uint64_t(kb) * 64u;
    uint64_t byte = trit0 / 5u;
    uint32_t phase = uint32_t(trit0 % 5u);
    uint32_t j = 0;
    uint64_t acc = 0;
    uint32_t nbits = 0;
    uint32_t wi = 0;
    uint32_t words[4] = {0, 0, 0, 0};
    while (j < 64u) {
      uint32_t field = uint32_t(g_lut5[codes[byte++]]) >> (2u * phase);
      uint32_t cnt = 5u - phase;
      if (cnt > 64u - j) cnt = 64u - j;
      field &= (1u << (2u * cnt)) - 1u;
      acc |= uint64_t(field) << nbits;
      nbits += 2u * cnt;
      j += cnt;
      phase = 0;
      while (nbits >= 32u) {
        words[wi++] = uint32_t(acc);
        acc >>= 32;
        nbits -= 32u;
      }
    }
    out[r * 4u + 0u] = words[0];
    out[r * 4u + 1u] = words[1];
    out[r * 4u + 2u] = words[2];
    out[r * 4u + 3u] = words[3];
  }
}

// [row][group] -> [group][row]; bf16 in, bf16 out, so the stored scale is bit-identical
void transpose_scales(const uint16_t* src, uint32_t rows, uint32_t groups, uint16_t* dst) {
  for (uint32_t g = 0; g < groups; ++g) {
    uint16_t* row = dst + uint64_t(g) * rows;
    for (uint32_t r = 0; r < rows; ++r) row[r] = src[uint64_t(r) * groups + g];
  }
}

template <typename Fn>
void parallel_for(uint32_t count, Fn fn) {
  if (count == 0) return;
  unsigned threads = std::max(1u, std::thread::hardware_concurrency());
  threads = std::min<unsigned>(threads, count);
  std::atomic<uint32_t> next{0};
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < threads; ++t) {
    pool.emplace_back([&] {
      for (;;) {
        uint32_t i = next.fetch_add(1);
        if (i >= count) return;
        fn(i);
      }
    });
  }
  for (auto& th : pool) th.join();
}

// ---------------------------------------------------------------------------
// uniform structs: byte-compatible with kitten_lm.metal

struct UniformEmbed { uint32_t speaker, from_gpu; };
struct UniformNorm { float eps; uint32_t n, dec, pad; };
struct UniformGemv {
  uint32_t nmat, residual;
  uint32_t rows[3], k[3], woff[3], soff[3];
};
struct UniformRope { uint32_t layer, cap; float eps; uint32_t pad; };
struct UniformAttn { uint32_t layer, cap; float scale; uint32_t dec; };
struct UniformSilu { uint32_t rows, pad[3]; };
struct UniformGemm {
  uint32_t rows, k, kblocks, chunk, woff, soff, residual, pad;
};
struct UniformExtract { uint32_t rows, col; };
struct UniformLm { uint32_t rows, k; };
struct UniformSample {
  uint32_t slice_start, rows;
  float temperature, top_p, min_p, penalty, run_penalty;
  uint32_t top_k, run_grace, audio_lo, audio_hi, window, exempt0, exempt1, ring;
};
struct UniformDraw {
  uint32_t count;
  float top_p, min_p;
  uint32_t speech_end, stop, slice_start;
  uint32_t pad[2];
};
struct UniformStep { uint32_t pad; };
struct UniformFill { uint32_t words, value; };

constexpr uint32_t kUniformStride = 256;  // bytes per dispatch slot
constexpr float kRmsEps = 1e-6f;
// the fp16 activation tiles are stored divided by this (see kitten_lm.metal)
constexpr float kActScale = 1024.0f;

// step buffer layout, mirrored from kitten_lm.metal
constexpr uint32_t kStepIndex = 0;
constexpr uint32_t kStepPos = 8;
constexpr uint32_t kStepCols = 264;
constexpr uint32_t kStepCount = 520;
constexpr uint32_t kStepSpeaker = 776;

// sampling state slots, mirrored from kitten_lm.metal
constexpr uint32_t kStateLast = 0;
constexpr uint32_t kStateRun = 1;
constexpr uint32_t kStateGen = 2;
constexpr uint32_t kStateStop = 3;
constexpr uint32_t kStateRingPos = 4;
constexpr uint32_t kStateRng = 5;

enum LinearIdx { kQ = 0, kK, kV, kO, kGate, kUp, kDown, kLinearCount };
const char* const kLinearNames[kLinearCount] = {
    "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
    "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"};

struct LinearPlan {
  uint32_t rows = 0, k = 0;
  uint32_t woff = 0, soff = 0;
  uint32_t chunk = 0;  // k-blocks per warp of the prefill GEMM (an eighth of K)
};

struct LayerPlan {
  LinearPlan lin[kLinearCount];
  uint32_t norm_in = 0, norm_post = 0, qnorm = 0, knorm = 0;
};

struct LayerSlots {
  uint32_t norm_hidden[2];
  uint32_t gemv_qkv, gemv_o, gemv_gu, gemv_down;
  uint32_t rope, attn, attn_dec, silu, silu_dec;
  uint32_t gemm[kLinearCount];
};

}  // namespace

// ---------------------------------------------------------------------------
// implementation

struct TernaryLM::Impl {
  Options options;
  Timings timings;
  DecodeSettings settings;

  std::vector<LayerPlan> layers;
  uint32_t norm_final = 0;
  uint32_t freqs_off = 0;
  uint32_t total_words = 0;
  uint32_t total_scales = 0;

  // activation buffer offsets (bytes)
  struct Act {
    uint32_t x, xn, xnh, xnc, q, k, v, attn, attnc, atth, gate, up, act, acth, actc,
        xlast, logits, cand_idx, cand_val, tokens, speaker;
  } act{};

  BpeTokenizer tokenizer;
  bool have_tokenizer = false;

  Voice voice;
  std::vector<int32_t> voice_prefix;
  std::vector<int32_t> segment;
  int position = 0;
  bool prefilled = false;

  // -- Metal ---------------------------------------------------------------
  id<MTLDevice> dev = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLLibrary> library = nil;
  id<MTLComputeCommandEncoder> enc = nil;
  id<MTLCommandBuffer> current_cb = nil;

  enum BufIndex { BufW = 0, BufS, BufEmb, BufLm, BufKv, BufAct, BufNorm, BufStep, BufU,
                  BufTok, BufState, BufCount };
  id<MTLBuffer> bufs[BufCount] = {};
  id<MTLBuffer> wbuf = nil, sbuf = nil, embbuf = nil, lmbuf = nil, kvbuf = nil, actbuf = nil,
                normbuf = nil, stepbuf = nil, ubuf = nil, tokbuf = nil, statebuf = nil;

  enum Pipeline { PEmbed = 0, PNorm, PGemv, PGemmF32, PGemmH2, PExtract, PLmHead, PSilu,
                  PSiluDec, PRope, PAttn, PPrep, PDraw, PStepNext, PFill, PPipelineCount };
  id<MTLComputePipelineState> pipes[PPipelineCount] = {};

  struct Binding {
    uint32_t buf;
    uint32_t offset;
  };
  // One dispatch with its buffer bindings resolved at load time. Nothing here changes
  // between steps, so a decode step is a fixed walk over these lists.
  struct DispatchSpec {
    int pipe = 0;
    bool threads = false;   // dispatchThreads instead of dispatchThreadgroups
    MTLSize grid{1, 1, 1};
    MTLSize tg{1, 1, 1};
    NSUInteger tgm0 = 0;
    NSUInteger tgm1 = 0;
    int cols_dim = 0;       // 1: grid.width, 2: grid.height follow the prefill columns
    std::vector<Binding> binds;
  };
  std::vector<int32_t> out_tokens_cache;
  std::vector<DispatchSpec> dec_forward_specs;
  std::vector<DispatchSpec> pre_chunk_specs;
  std::vector<DispatchSpec> pre_tail_specs;
  DispatchSpec dec_prep_spec, dec_draw_spec, dec_step_spec, pre_step_spec;

  // uniform slot bookkeeping
  uint32_t next_slot = 0;
  std::vector<LayerSlots> layer_slots;
  uint32_t slot_embed_dec = 0, slot_embed_pre = 0, slot_norm_dec = 0, slot_norm_pre = 0,
           slot_norm_final_pre = 0, slot_lm_dec = 0, slot_lm_pre = 0, slot_extract = 0,
           slot_sample = 0, slot_draw_dec = 0, slot_draw_pre = 0, slot_step_dec = 0,
           slot_step_pre = 0, slot_fill = 0;

  // step buffer regions
  static constexpr uint32_t kStepRegionBytes = 4096;
  // kernel-side step buffer layout: [0] step, 8.. pos, 264.. cols, 520.. count, 776.. speaker
  uint32_t dec_step_region = 0;
  uint32_t pre_step_region = kStepRegionBytes;
  uint32_t pre_chunk_capacity = 64;
  uint32_t tokbuf_capacity = 64;

  bool loaded = false;
  bool pending_forward = false;
  uint64_t commit_value = 0;

  // -- helpers -------------------------------------------------------------
  uint32_t uniform_slot() {
    uint32_t slot = next_slot++;
    if ((slot + 1) * kUniformStride > [ubuf length]) {
      throw std::runtime_error("uniform slot overflow");
    }
    return slot;
  }
  void* uniform_ptr(uint32_t slot) {
    return static_cast<uint8_t*>([ubuf contents]) + slot * kUniformStride;
  }
  template <typename T>
  T& uniform(uint32_t slot) {
    return *reinterpret_cast<T*>(uniform_ptr(slot));
  }

  Binding B(BufIndex b, uint32_t offset = 0) { return Binding{uint32_t(b), offset}; }

  void encode_spec(const DispatchSpec& spec, int cols = 0) {
    [enc setComputePipelineState:pipes[spec.pipe]];
    for (size_t i = 0; i < spec.binds.size(); ++i) {
      const Binding& b = spec.binds[i];
      [enc setBuffer:bufs[b.buf] offset:b.offset atIndex:i];
    }
    if (spec.tgm0) [enc setThreadgroupMemoryLength:spec.tgm0 atIndex:0];
    if (spec.tgm1) [enc setThreadgroupMemoryLength:spec.tgm1 atIndex:1];
    MTLSize grid = spec.grid;
    if (cols > 0) {
      if (spec.cols_dim == 1) grid.width = NSUInteger(cols);
      else if (spec.cols_dim == 2) grid.height = NSUInteger(cols);
    }
    if (spec.threads) {
      [enc dispatchThreads:grid threadsPerThreadgroup:spec.tg];
    } else {
      [enc dispatchThreadgroups:grid threadsPerThreadgroup:spec.tg];
    }
  }

  void begin_commands() {
    if (current_cb) throw std::runtime_error("command buffer already open");
    current_cb = [queue commandBuffer];
    enc = [current_cb computeCommandEncoder];
  }
  // Waits for the submitted work: a batch is one command buffer and one sync.
  void sync() {
    if (!current_cb) return;
    [enc endEncoding];
    [current_cb commit];
    [current_cb waitUntilCompleted];
    if (current_cb.error) {
      std::string msg = [[current_cb.error localizedDescription] UTF8String];
      current_cb = nil;
      enc = nil;
      throw std::runtime_error("GPU command buffer failed: " + msg);
    }
    current_cb = nil;
    enc = nil;
  }

  void write_uniform(uint32_t slot, const void* data, size_t bytes) {
    if (bytes > kUniformStride) throw std::runtime_error("uniform too large");
    std::memcpy(uniform_ptr(slot), data, bytes);
  }

  // -- loading -------------------------------------------------------------
  std::map<std::string, SafetensorInfo> parse_header(const std::string& header_json) {
    std::string err;
    auto parsed = vt::Json::parse(header_json, err);
    if (!parsed) throw std::runtime_error("safetensors header parse: " + err);
    std::map<std::string, SafetensorInfo> out;
    for (const auto& kv : parsed->obj) {
      if (kv.first == "__metadata__") continue;
      SafetensorInfo info;
      info.dtype = (*kv.second)["dtype"].str;
      for (const auto& d : (*kv.second)["shape"].arr) info.shape.push_back(uint64_t(d->int_value()));
      info.begin = uint64_t((*kv.second)["data_offsets"][0].int_value());
      info.end = uint64_t((*kv.second)["data_offsets"][1].int_value());
      out[kv.first] = info;
    }
    return out;
  }

  const SafetensorInfo& require(const std::map<std::string, SafetensorInfo>& tensors,
                                const std::string& name) {
    auto it = tensors.find(name);
    if (it == tensors.end()) throw std::runtime_error("checkpoint is missing tensor: " + name);
    return it->second;
  }

  void build_plans(const std::map<std::string, SafetensorInfo>& tensors) {
    init_lut();
    layers.resize(kLayers);
    uint32_t words = 0;
    uint32_t scales = 0;
    // weight buffer offset assignment, then tiling
    for (int i = 0; i < kLayers; ++i) {
      for (int j = 0; j < kLinearCount; ++j) {
        std::string base = "model.layers." + std::to_string(i) + "." + kLinearNames[j] + ".weight";
        const SafetensorInfo& codes = require(tensors, base + "::codes");
        const SafetensorInfo& scale = require(tensors, base + "::scale");
        if (codes.shape.size() != 1 || scale.shape.size() != 2) {
          throw std::runtime_error("unexpected ternary tensor shape for " + base);
        }
        uint64_t rows = scale.shape[0];
        uint64_t groups = scale.shape[1];
        uint64_t k = groups * 128ull;
        if (rows % 128ull || k % 64ull) {
          throw std::runtime_error("tensor " + base + " is not tileable: " +
                                   std::to_string(rows) + "x" + std::to_string(k));
        }
        if (codes.shape[0] != (rows * k + 4ull) / 5ull) {
          throw std::runtime_error("tensor " + base + " code count does not match its shape");
        }
        LinearPlan& plan = layers[i].lin[j];
        plan.rows = uint32_t(rows);
        plan.k = uint32_t(k);
        plan.woff = words;
        plan.soff = scales;
        uint32_t kblocks = plan.k / 64u;
        // prefill GEMM: 64 rows per threadgroup (2 per lane), 8 warps splitting K in
        // threadgroup memory, so K must divide into eight equal whole k-blocks
        if (plan.rows % 32u || kblocks % 8u) {
          throw std::runtime_error("tensor " + base + " does not fit the prefill GEMM: " +
                                   std::to_string(plan.rows) + " rows, " +
                                   std::to_string(kblocks) + " k-blocks");
        }
        plan.chunk = kblocks / 8u;
        words += (plan.rows * plan.k) / 16u;
        scales += plan.rows * groups ? uint32_t(plan.rows * groups) : 0;
        scales = uint32_t(scales);
      }
    }
    total_words = words;
    total_scales = scales;

    // norm offsets
    uint32_t norm_off = 0;
    for (int i = 0; i < kLayers; ++i) {
      layers[i].norm_in = norm_off;
      norm_off += kHidden;
      layers[i].norm_post = norm_off;
      norm_off += kHidden;
      layers[i].qnorm = norm_off;
      norm_off += kHeadDim;
      layers[i].knorm = norm_off;
      norm_off += kHeadDim;
    }
    norm_final = norm_off;
    norm_off += kHidden;
    freqs_off = norm_off;
    norm_off += 64;
    norm_elems = norm_off;

  }

  uint32_t norm_elems = 0;

  void layout_activations() {
    uint32_t off = 0;
    auto take = [&off](size_t bytes) {
      off = (off + 255u) & ~255u;
      uint32_t at = off;
      off += uint32_t(bytes);
      return at;
    };
    act.x = take(size_t(kHidden) * kCols * 4);
    act.xn = take(size_t(kHidden) * kCols * 4);
    act.xnh = take(size_t(kHidden) * kCols * 2);
    act.xnc = take(size_t(kHidden) * 4);
    act.q = take(size_t(kHidden) * kCols * 4);
    act.k = take(size_t(kKvHeads) * kHeadDim * kCols * 4);
    act.v = take(size_t(kKvHeads) * kHeadDim * kCols * 4);
    act.attn = take(size_t(kHidden) * kCols * 4);
    act.attnc = take(size_t(kHidden) * 4);
    act.atth = take(size_t(kHidden) * kCols * 2);
    act.gate = take(size_t(6144) * kCols * 4);
    act.up = take(size_t(6144) * kCols * 4);
    act.act = take(size_t(6144) * kCols * 4);
    act.acth = take(size_t(6144) * kCols * 2);
    act.actc = take(size_t(6144) * 4);
    act.xlast = take(size_t(kHidden) * 4);
    act.logits = take(size_t(kSliceRows) * 4);
    act.cand_idx = take(size_t(128) * 4);
    act.cand_val = take(size_t(128) * 4);
    act.tokens = take(size_t(4097) * 4);
    act.speaker = take(size_t(kHidden) * 4);
    act_bytes = off;
  }
  uint32_t act_bytes = 0;

  void load_weights(const std::string& path);
  void load_dense(const std::map<std::string, SafetensorInfo>& tensors, const uint8_t* base);
  void unpack_all(const std::map<std::string, SafetensorInfo>& tensors, const uint8_t* base);
  void create_device();
  void map_buffers();
  void create_pipelines();
  void build_specs();
  void write_static_uniforms();

  // -- encoding ------------------------------------------------------------
  void encode_forward_decode();
  std::vector<int32_t> generate_impl(int max_new_tokens, bool stop_on_end);
  void prefill_chunks(const std::vector<int32_t>& tokens, int base_pos, bool speaker_first,
                      bool need_logits);
  void prepare_sampling_uniforms();
};

// ---------------------------------------------------------------------------
// weight loading

void TernaryLM::Impl::unpack_all(const std::map<std::string, SafetensorInfo>& tensors,
                                 const uint8_t* base) {
  uint32_t* wdst = static_cast<uint32_t*>([wbuf contents]);
  uint16_t* sdst = static_cast<uint16_t*>([sbuf contents]);
  uint32_t total_tiles = 0;
  for (const auto& layer : layers)
    for (const auto& plan : layer.lin) total_tiles += (plan.rows / 128u) * (plan.k / 64u);

  std::vector<const uint8_t*> code_ptrs;
  std::vector<std::pair<uint32_t, uint32_t>> tiles;  // (layer*7+lin, tile index)
  code_ptrs.reserve(kLayers * kLinearCount);
  for (int i = 0; i < kLayers; ++i) {
    for (int j = 0; j < kLinearCount; ++j) {
      std::string name = "model.layers." + std::to_string(i) + "." + kLinearNames[j] + ".weight";
      const SafetensorInfo& info = require(tensors, name + "::codes");
      code_ptrs.push_back(base + info.begin);
    }
  }
  // one job per (tensor, tile)
  struct Job {
    uint32_t tensor;
    uint32_t tile;
  };
  std::vector<Job> jobs;
  jobs.reserve(total_tiles);
  for (int i = 0; i < kLayers; ++i) {
    for (int j = 0; j < kLinearCount; ++j) {
      const LinearPlan& plan = layers[i].lin[j];
      uint32_t count = (plan.rows / 128u) * (plan.k / 64u);
      for (uint32_t t = 0; t < count; ++t) jobs.push_back({uint32_t(i * kLinearCount + j), t});
    }
  }
  parallel_for(uint32_t(jobs.size()), [&](uint32_t idx) {
    const Job& job = jobs[idx];
    const LinearPlan& plan = layers[job.tensor / kLinearCount].lin[job.tensor % kLinearCount];
    unpack_tile(code_ptrs[job.tensor], plan.rows, plan.k, plan.k / 64u, job.tile,
                wdst + plan.woff);
  });

  // scales: transpose to [group][row] per tensor, bf16 in and bf16 out
  parallel_for(kLayers * kLinearCount, [&](uint32_t idx) {
    int i = int(idx) / kLinearCount;
    int j = int(idx) % kLinearCount;
    const LinearPlan& plan = layers[i].lin[j];
    std::string name = "model.layers." + std::to_string(i) + "." + kLinearNames[j] + ".weight";
    const SafetensorInfo& info = require(tensors, name + "::scale");
    const uint16_t* src = reinterpret_cast<const uint16_t*>(base + info.begin);
    transpose_scales(src, plan.rows, plan.k / 128u, sdst + plan.soff);
  });
}

void TernaryLM::Impl::load_dense(const std::map<std::string, SafetensorInfo>& tensors,
                                 const uint8_t* base) {
  const SafetensorInfo& embed = require(tensors, "model.embed_tokens.weight");
  if (embed.dtype != "BF16" || embed.shape.size() != 2 || embed.shape[0] != uint64_t(kVocab) ||
      embed.shape[1] != uint64_t(kHidden)) {
    throw std::runtime_error("model.embed_tokens.weight: unexpected dtype or shape");
  }
  const uint8_t* embed_ptr = base + embed.begin;
  std::memcpy([embbuf contents], embed_ptr, size_t(kVocab) * kHidden * 2);
  // sliced lm_head: rows [kSliceStart, kSliceStart + kSliceRows)
  std::memcpy([lmbuf contents], embed_ptr + size_t(kSliceStart) * kHidden * 2,
              size_t(kSliceRows) * kHidden * 2);

  float* norms = static_cast<float*>([normbuf contents]);
  auto copy_norm = [&](const std::string& name, uint32_t offset, uint32_t count) {
    const SafetensorInfo& info = require(tensors, name);
    if (info.dtype != "BF16") throw std::runtime_error(name + ": expected BF16");
    const uint16_t* src = reinterpret_cast<const uint16_t*>(base + info.begin);
    for (uint32_t i = 0; i < count; ++i) norms[offset + i] = bf16_to_float(src[i]);
  };
  for (int i = 0; i < kLayers; ++i) {
    std::string p = "model.layers." + std::to_string(i) + ".";
    copy_norm(p + "input_layernorm.weight", layers[i].norm_in, kHidden);
    copy_norm(p + "post_attention_layernorm.weight", layers[i].norm_post, kHidden);
    copy_norm(p + "self_attn.q_norm.weight", layers[i].qnorm, kHeadDim);
    copy_norm(p + "self_attn.k_norm.weight", layers[i].knorm, kHeadDim);
  }
  copy_norm("model.norm.weight", norm_final, kHidden);

  // RoPE frequencies for the half-split convention: pair i with i + 64
  for (int i = 0; i < 64; ++i) {
    norms[freqs_off + i] = std::pow(1000000.0, -2.0 * double(i) / double(kHeadDim));
  }

  // the speaker head must exist even though voices.json ships its output
  require(tensors, "spk_proj.0.weight");
  require(tensors, "spk_proj.0.bias");
  require(tensors, "spk_proj.1.weight");
  require(tensors, "spk_proj.1.bias");
}

// ---------------------------------------------------------------------------
// Metal setup

void TernaryLM::Impl::create_device() {
  dev = MTLCreateSystemDefaultDevice();
  if (!dev) throw std::runtime_error("no Metal device");
  queue = [dev newCommandQueue];
  if (!queue) throw std::runtime_error("failed to create Metal command queue");
}

void TernaryLM::Impl::map_buffers() {
  bufs[BufW] = wbuf;
  bufs[BufS] = sbuf;
  bufs[BufEmb] = embbuf;
  bufs[BufLm] = lmbuf;
  bufs[BufKv] = kvbuf;
  bufs[BufAct] = actbuf;
  bufs[BufNorm] = normbuf;
  bufs[BufStep] = stepbuf;
  bufs[BufU] = ubuf;
  bufs[BufTok] = tokbuf;
  bufs[BufState] = statebuf;
}

void TernaryLM::Impl::create_pipelines() {
  NSError* error = nil;
  NSString* path = [NSString stringWithUTF8String:options.metallib.c_str()];
  if ([[path pathExtension] isEqualToString:@"metallib"]) {
    library = [dev newLibraryWithURL:[NSURL fileURLWithPath:path] error:&error];
    if (!library) {
      throw std::runtime_error("failed to load metallib: " +
                               std::string([[error localizedDescription] UTF8String]));
    }
  } else {
    std::ifstream src(path.UTF8String, std::ios::binary);
    if (!src) throw std::runtime_error("cannot open Metal source: " + options.metallib);
    std::string text((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    MTLCompileOptions* copts = [MTLCompileOptions new];
    copts.fastMathEnabled = YES;
    library = [dev newLibraryWithSource:[NSString stringWithUTF8String:text.c_str()]
                                options:copts
                                  error:&error];
    if (!library) {
      throw std::runtime_error("failed to compile Metal source: " +
                               std::string([[error localizedDescription] UTF8String]));
    }
  }

  const char* names[PPipelineCount] = {
      "k_embed", "k_rmsnorm", "k_gemv", "k_gemm_f32", "k_gemm_h2", "k_extract_col",
      "k_lm_head", "k_silu_mul", "k_silu_mul_dec", "k_norm_rope_kv", "k_attn",
      "k_sample_prep", "k_sample_draw", "k_step_next", "k_fill"};
  for (int i = 0; i < PPipelineCount; ++i) {
    id<MTLFunction> fn = [library newFunctionWithName:[NSString stringWithUTF8String:names[i]]];
    if (!fn) throw std::runtime_error(std::string("Metal function missing: ") + names[i]);
    NSError* perr = nil;
    pipes[i] = [dev newComputePipelineStateWithFunction:fn error:&perr];
    if (!pipes[i]) {
      throw std::runtime_error(std::string("failed to create pipeline ") + names[i] + ": " +
                               (perr ? [[perr localizedDescription] UTF8String] : "unknown"));
    }
  }
}

// ---------------------------------------------------------------------------
// static uniforms and argument tables

void TernaryLM::Impl::write_static_uniforms() {
  uint32_t cap = uint32_t(options.kv_capacity);
  // per layer uniform slots, ordered as the tables
  std::vector<LayerSlots> ls(kLayers);
  for (int i = 0; i < kLayers; ++i) {
    for (int j = 0; j < 2; ++j) ls[i].norm_hidden[j] = uniform_slot();
    ls[i].gemv_qkv = uniform_slot();
    ls[i].gemv_o = uniform_slot();
    ls[i].gemv_gu = uniform_slot();
    ls[i].gemv_down = uniform_slot();
    ls[i].rope = uniform_slot();
    ls[i].attn = uniform_slot();
    ls[i].attn_dec = uniform_slot();
    ls[i].silu = uniform_slot();
    ls[i].silu_dec = uniform_slot();
    for (int j = 0; j < kLinearCount; ++j) ls[i].gemm[j] = uniform_slot();
  }
  uint32_t u_norm_dec = uniform_slot();
  uint32_t u_norm_pre = uniform_slot();
  uint32_t u_embed_dec = uniform_slot();
  uint32_t u_embed_pre = uniform_slot();
  uint32_t u_lm_pre = uniform_slot();
  uint32_t u_lm_dec = uniform_slot();
  uint32_t u_extract = uniform_slot();
  uint32_t u_sample = uniform_slot();
  uint32_t u_draw_dec = uniform_slot();
  uint32_t u_draw_pre = uniform_slot();
  uint32_t u_step = uniform_slot();
  uint32_t u_fill = uniform_slot();

  UniformNorm norm_dec{kRmsEps, 1, 1, 0};
  UniformNorm norm_pre{kRmsEps, kCols, 0, 0};
  write_uniform(u_norm_dec, &norm_dec, sizeof(norm_dec));
  write_uniform(u_norm_pre, &norm_pre, sizeof(norm_pre));

  UniformEmbed embed_dec{0, 1};
  UniformEmbed embed_pre{1, 0};
  write_uniform(u_embed_dec, &embed_dec, sizeof(embed_dec));
  write_uniform(u_embed_pre, &embed_pre, sizeof(embed_pre));

  UniformLm lm{kSliceRows, kHidden};
  write_uniform(u_lm_pre, &lm, sizeof(lm));
  write_uniform(u_lm_dec, &lm, sizeof(lm));

  UniformExtract extract{kHidden, 0};
  write_uniform(u_extract, &extract, sizeof(extract));

  UniformSilu silu{6144, {0, 0, 0}};

  for (int i = 0; i < kLayers; ++i) {
    LayerPlan& layer = layers[i];
    // rmsnorm reads only eps and the decode flag: prefill slots carry the tile form
    for (int j = 0; j < 2; ++j) write_uniform(ls[i].norm_hidden[j], &norm_pre, sizeof(norm_pre));

    const LinearPlan& q = layer.lin[kQ];
    const LinearPlan& k = layer.lin[kK];
    const LinearPlan& v = layer.lin[kV];
    const LinearPlan& o = layer.lin[kO];
    const LinearPlan& gate = layer.lin[kGate];
    const LinearPlan& up = layer.lin[kUp];
    const LinearPlan& down = layer.lin[kDown];

    UniformGemv qkv{};
    qkv.nmat = 3;
    qkv.residual = 0;
    qkv.rows[0] = q.rows; qkv.rows[1] = k.rows; qkv.rows[2] = v.rows;
    qkv.k[0] = q.k; qkv.k[1] = k.k; qkv.k[2] = v.k;
    qkv.woff[0] = q.woff; qkv.woff[1] = k.woff; qkv.woff[2] = v.woff;
    qkv.soff[0] = q.soff; qkv.soff[1] = k.soff; qkv.soff[2] = v.soff;
    write_uniform(ls[i].gemv_qkv, &qkv, sizeof(qkv));

    UniformGemv gemv_o{};
    gemv_o.nmat = 1;
    gemv_o.residual = 1;
    gemv_o.rows[0] = o.rows;
    gemv_o.k[0] = o.k;
    gemv_o.woff[0] = o.woff;
    gemv_o.soff[0] = o.soff;
    write_uniform(ls[i].gemv_o, &gemv_o, sizeof(gemv_o));

    UniformGemv gu{};
    gu.nmat = 2;
    gu.residual = 0;
    gu.rows[0] = gate.rows; gu.rows[1] = up.rows; gu.rows[2] = up.rows;
    gu.k[0] = gate.k; gu.k[1] = up.k; gu.k[2] = up.k;
    gu.woff[0] = gate.woff; gu.woff[1] = up.woff; gu.woff[2] = up.woff;
    gu.soff[0] = gate.soff; gu.soff[1] = up.soff; gu.soff[2] = up.soff;
    write_uniform(ls[i].gemv_gu, &gu, sizeof(gu));

    UniformGemv gemv_down{};
    gemv_down.nmat = 1;
    gemv_down.residual = 1;
    gemv_down.rows[0] = down.rows;
    gemv_down.k[0] = down.k;
    gemv_down.woff[0] = down.woff;
    gemv_down.soff[0] = down.soff;
    write_uniform(ls[i].gemv_down, &gemv_down, sizeof(gemv_down));

    UniformRope rope{uint32_t(i), cap, kRmsEps, 0};
    write_uniform(ls[i].rope, &rope, sizeof(rope));

    UniformAttn attn{uint32_t(i), cap, 1.0f / std::sqrt(float(kHeadDim)), 0};
    write_uniform(ls[i].attn, &attn, sizeof(attn));
    UniformAttn attn_dec = attn;
    attn_dec.dec = 1;
    write_uniform(ls[i].attn_dec, &attn_dec, sizeof(attn_dec));

    write_uniform(ls[i].silu, &silu, sizeof(silu));
    write_uniform(ls[i].silu_dec, &silu, sizeof(silu));

    for (int j = 0; j < kLinearCount; ++j) {
      const LinearPlan& plan = layer.lin[j];
      const uint32_t residual = (j == kO || j == kDown) ? 1u : 0u;
      UniformGemm gemm{plan.rows, plan.k, plan.k / 64u, plan.chunk, plan.woff, plan.soff,
                       residual, 0};
      write_uniform(ls[i].gemm[j], &gemm, sizeof(gemm));
    }
  }
  UniformFill fill{0, 0};
  write_uniform(u_fill, &fill, sizeof(fill));

  // remember slots for the tables
  slot_embed_dec = u_embed_dec;
  slot_embed_pre = u_embed_pre;
  slot_norm_dec = u_norm_dec;
  slot_norm_pre = u_norm_pre;
  slot_norm_final_pre = uniform_slot();
  write_uniform(slot_norm_final_pre, &norm_pre, sizeof(norm_pre));
  slot_lm_dec = u_lm_dec;
  slot_lm_pre = u_lm_pre;
  slot_extract = u_extract;
  slot_sample = u_sample;
  slot_draw_dec = u_draw_dec;
  slot_draw_pre = u_draw_pre;
  slot_step_dec = uniform_slot();
  slot_step_pre = uniform_slot();
  slot_fill = u_fill;
  write_uniform(slot_step_dec, &u_step, 0);
  write_uniform(slot_step_pre, &u_step, 0);
  layer_slots = std::move(ls);
}

void TernaryLM::Impl::build_specs() {
  const uint32_t X = act.x, XN = act.xn, XNH = act.xnh, XNC = act.xnc, Q = act.q, KK = act.k,
                 VV = act.v, ATTN = act.attn, ATTN_C = act.attnc, GATE = act.gate, UP = act.up,
                 ACT = act.act, ACTH = act.acth, ACTC = act.actc, XLAST = act.xlast,
                 LOGITS = act.logits, CANDI = act.cand_idx, CANDV = act.cand_val,
                 TOKENS = act.tokens, SPEAKER = act.speaker;
  const uint32_t dstep = dec_step_region;
  const uint32_t pstep = pre_step_region;

  auto norm_spec = [&](uint32_t slot, uint32_t resid, uint32_t weight, int cols_dim) {
    DispatchSpec sp;
    sp.pipe = PNorm;
    sp.grid = MTLSizeMake(1, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.tgm0 = 8 * sizeof(float);
    sp.cols_dim = cols_dim;
    sp.binds = {B(BufU, slot * kUniformStride), B(BufAct, resid), B(BufNorm, weight * 4),
                B(BufAct, XN), B(BufAct, XNH), B(BufAct, XNC)};
    return sp;
  };
  auto embed_spec = [&](uint32_t slot, uint32_t region) {
    DispatchSpec sp;
    sp.pipe = PEmbed;
    sp.threads = true;
    sp.grid = MTLSizeMake(size_t(kHidden) * kCols, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.binds = {B(BufU, slot * kUniformStride), B(BufEmb), B(BufAct, SPEAKER),
                B(BufAct, X), B(BufAct, TOKENS), B(BufTok), B(BufStep, region)};
    return sp;
  };
  auto gemv_spec = [&](uint32_t slot, uint32_t rows_total, uint32_t x, uint32_t o0, uint32_t o1,
                       uint32_t o2) {
    DispatchSpec sp;
    sp.pipe = PGemv;
    sp.grid = MTLSizeMake(rows_total / 32u, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.tgm0 = 256 * sizeof(float);   // warp partials
    sp.binds = {B(BufU, slot * kUniformStride), B(BufW), B(BufS), B(BufAct, x), B(BufAct, o0),
                B(BufAct, o1), B(BufAct, o2)};
    return sp;
  };
  auto rope_spec = [&](int layer, uint32_t region) {
    DispatchSpec sp;
    sp.pipe = PRope;
    sp.grid = MTLSizeMake(6, 1, 1);
    sp.tg = MTLSizeMake(128, 1, 1);
    sp.tgm0 = 4 * kHeadDim * sizeof(float);
    sp.cols_dim = 2;
    sp.binds = {B(BufU, layer_slots[layer].rope * kUniformStride), B(BufAct, Q), B(BufAct, KK),
                B(BufAct, VV), B(BufNorm, layers[layer].qnorm * 4),
                B(BufNorm, layers[layer].knorm * 4), B(BufKv), B(BufNorm, freqs_off * 4),
                B(BufStep, region)};
    return sp;
  };
  auto attn_spec = [&](int layer, uint32_t region, bool dec = false) {
    DispatchSpec sp;
    sp.pipe = PAttn;
    sp.grid = MTLSizeMake(16, 1, 1);
    sp.tg = MTLSizeMake(32, 1, 1);
    sp.cols_dim = 2;
    sp.binds = {B(BufU, (dec ? layer_slots[layer].attn_dec : layer_slots[layer].attn) *
                          kUniformStride), B(BufAct, Q), B(BufKv),
                B(BufAct, ATTN), B(BufAct, ATTN_C), B(BufStep, region),
                B(BufAct, act.atth)};
    return sp;
  };
  auto silu_spec = [&](bool dec = false) {
    DispatchSpec sp;
    sp.pipe = dec ? PSiluDec : PSilu;
    sp.threads = true;
    sp.grid = dec ? MTLSizeMake(size_t(6144), 1, 1) : MTLSizeMake(size_t(6144) * kCols, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    if (dec) {
      // k_silu_mul_dec publishes only the compact column-0 vector
      sp.binds = {B(BufU, layer_slots[0].silu_dec * kUniformStride), B(BufAct, GATE),
                  B(BufAct, UP), B(BufAct, ACTC)};
    } else {
      sp.binds = {B(BufU, layer_slots[0].silu * kUniformStride), B(BufAct, GATE),
                  B(BufAct, UP), B(BufAct, ACT), B(BufAct, ACTH), B(BufAct, ACTC)};
    }
    return sp;
  };
  // Prefill GEMM: one dispatch per matrix. `xf`/`xh` are the fp32 and fp16 activation
  // tiles (the fp32 one only for exact mode), `out` the result, `residual` the stream
  // added when the matrix is o_proj or down_proj.
  auto gemm_spec = [&](int layer, int lin, uint32_t out, uint32_t region, uint32_t xf,
                       uint32_t xh) {
    const LinearPlan& plan = layers[layer].lin[lin];
    DispatchSpec sp;
    sp.pipe = options.exact_prefill ? PGemmF32 : PGemmH2;
    sp.grid = MTLSizeMake(plan.rows / 32u, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.tgm0 = size_t(32) * kCols * sizeof(float);   // K-split reduction tile
    sp.binds = {B(BufU, layer_slots[layer].gemm[lin] * kUniformStride), B(BufW), B(BufS),
                B(BufAct, xf), B(BufAct, xh), B(BufAct, out), B(BufAct, X),
                B(BufStep, region)};
    return sp;
  };

  const UniformGemv& qkv = uniform<UniformGemv>(layer_slots[0].gemv_qkv);
  const uint32_t qkv_rows = qkv.rows[0] + qkv.rows[1] + qkv.rows[2];

  // ---- decode: one token, one column
  dec_forward_specs.clear();
  dec_forward_specs.push_back(embed_spec(slot_embed_dec, dstep));
  for (int i = 0; i < kLayers; ++i) {
    dec_forward_specs.push_back(norm_spec(slot_norm_dec, X, layers[i].norm_in, 0));
    dec_forward_specs.push_back(gemv_spec(layer_slots[i].gemv_qkv, qkv_rows, XNC, Q, KK, VV));
    dec_forward_specs.push_back(rope_spec(i, dstep));
    dec_forward_specs.push_back(attn_spec(i, dstep, true));
    dec_forward_specs.push_back(
        gemv_spec(layer_slots[i].gemv_o, layers[i].lin[kO].rows, ATTN_C, X, X, X));
    dec_forward_specs.push_back(norm_spec(slot_norm_dec, X, layers[i].norm_post, 0));
    dec_forward_specs.push_back(
        gemv_spec(layer_slots[i].gemv_gu, 2u * 6144u, XNC, GATE, UP, UP));
    dec_forward_specs.push_back(silu_spec(true));
    dec_forward_specs.push_back(
        gemv_spec(layer_slots[i].gemv_down, layers[i].lin[kDown].rows, ACTC, X, X, X));
  }
  dec_forward_specs.push_back(norm_spec(slot_norm_dec, X, norm_final, 0));
  {
    DispatchSpec sp;
    sp.pipe = PLmHead;
    sp.grid = MTLSizeMake((kSliceRows + 31) / 32, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.tgm0 = 256 * sizeof(float);
    sp.binds = {B(BufU, slot_lm_dec * kUniformStride), B(BufAct, XNC), B(BufLm),
                B(BufAct, LOGITS)};
    dec_forward_specs.push_back(sp);
  }
  {
    DispatchSpec sp;
    sp.pipe = PPrep;
    sp.grid = MTLSizeMake(1, 1, 1);
    sp.tg = MTLSizeMake(512, 1, 1);
    sp.tgm0 = 32 * sizeof(uint32_t);
    sp.binds = {B(BufU, slot_sample * kUniformStride), B(BufAct, LOGITS), B(BufState),
                B(BufAct, CANDI), B(BufAct, CANDV), B(BufState, 1024)};
    dec_prep_spec = sp;
    DispatchSpec dw;
    dw.pipe = PDraw;
    dw.grid = MTLSizeMake(1, 1, 1);
    dw.tg = MTLSizeMake(128, 1, 1);
    dw.tgm0 = 128 * sizeof(float);
    dw.tgm1 = 128 * sizeof(uint32_t);
    dw.binds = {B(BufU, slot_draw_dec * kUniformStride), B(BufAct, CANDI), B(BufAct, CANDV),
                B(BufState), B(BufAct, TOKENS)};
    dec_draw_spec = dw;
    DispatchSpec st;
    st.pipe = PStepNext;
    st.threads = true;
    st.grid = MTLSizeMake(1, 1, 1);
    st.tg = MTLSizeMake(1, 1, 1);
    st.binds = {B(BufU, slot_step_dec * kUniformStride), B(BufStep, dstep)};
    dec_step_spec = st;
    DispatchSpec pst = st;
    pst.binds = {B(BufU, slot_step_pre * kUniformStride), B(BufStep, pstep)};
    pre_step_spec = pst;
  }

  // ---- prefill: up to 16 columns per chunk
  pre_chunk_specs.clear();
  pre_chunk_specs.push_back(embed_spec(slot_embed_pre, pstep));
  for (int i = 0; i < kLayers; ++i) {
    pre_chunk_specs.push_back(norm_spec(slot_norm_pre, X, layers[i].norm_in, 1));
    const uint32_t kNormIn = options.exact_prefill ? XN : XNH;
    const uint32_t kAttnIn = options.exact_prefill ? ATTN : act.atth;
    const uint32_t kActIn = options.exact_prefill ? ACT : ACTH;
    pre_chunk_specs.push_back(gemm_spec(i, kQ, Q, pstep, XN, kNormIn));
    pre_chunk_specs.push_back(gemm_spec(i, kK, KK, pstep, XN, kNormIn));
    pre_chunk_specs.push_back(gemm_spec(i, kV, VV, pstep, XN, kNormIn));
    pre_chunk_specs.push_back(rope_spec(i, pstep));
    pre_chunk_specs.push_back(attn_spec(i, pstep, false));
    pre_chunk_specs.push_back(gemm_spec(i, kO, X, pstep, ATTN, kAttnIn));
    pre_chunk_specs.push_back(norm_spec(slot_norm_pre, X, layers[i].norm_post, 1));
    pre_chunk_specs.push_back(gemm_spec(i, kGate, GATE, pstep, XN, kNormIn));
    pre_chunk_specs.push_back(gemm_spec(i, kUp, UP, pstep, XN, kNormIn));
    pre_chunk_specs.push_back(silu_spec(false));
    pre_chunk_specs.push_back(gemm_spec(i, kDown, X, pstep, ACT, kActIn));
  }
  pre_chunk_specs.push_back(pre_step_spec);

  pre_tail_specs.clear();
  pre_tail_specs.push_back(norm_spec(slot_norm_final_pre, X, norm_final, 1));
  {
    DispatchSpec sp;
    sp.pipe = PExtract;
    sp.threads = true;
    sp.grid = MTLSizeMake(size_t(kHidden), 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.binds = {B(BufU, slot_extract * kUniformStride), B(BufAct, XN), B(BufAct, XLAST)};
    pre_tail_specs.push_back(sp);
  }
  {
    DispatchSpec sp;
    sp.pipe = PLmHead;
    sp.grid = MTLSizeMake((kSliceRows + 31) / 32, 1, 1);
    sp.tg = MTLSizeMake(256, 1, 1);
    sp.tgm0 = 256 * sizeof(float);
    sp.binds = {B(BufU, slot_lm_pre * kUniformStride), B(BufAct, XLAST), B(BufLm),
                B(BufAct, LOGITS)};
    pre_tail_specs.push_back(sp);
  }
}

// ---------------------------------------------------------------------------
// dispatch encoding

void TernaryLM::Impl::encode_forward_decode() {
  for (const DispatchSpec& spec : dec_forward_specs) encode_spec(spec);
}

// ---------------------------------------------------------------------------
// prefill

void TernaryLM::Impl::prefill_chunks(const std::vector<int32_t>& tokens, int base_pos,
                                     bool speaker_first, bool need_logits) {
  if (tokens.empty()) return;
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([stepbuf contents]) +
                                             pre_step_region);
  uint32_t* tok = static_cast<uint32_t*>([tokbuf contents]);
  pre[kStepIndex] = 0;
  size_t off = 0;
  uint32_t chunk = 0;
  int last_cols = 0;
  while (off < tokens.size()) {
    if (chunk >= tokbuf_capacity) throw std::runtime_error("prefill chunk capacity exceeded");
    int n = int(std::min<size_t>(kCols, tokens.size() - off));
    int cols = (n + 3) & ~3;
    pre[kStepPos + chunk] = uint32_t(base_pos + int(off));
    pre[kStepCols + chunk] = uint32_t(cols);
    pre[kStepCount + chunk] = uint32_t(n);
    pre[kStepSpeaker + chunk] = (speaker_first && off == 0) ? 1u : 0u;
    for (int i = 0; i < n; ++i) tok[chunk * kCols + i] = uint32_t(tokens[off + i]);
    last_cols = cols;
    ++chunk;
    off += size_t(n);
  }

  begin_commands();
  off = 0;
  while (off < tokens.size()) {
    int n = int(std::min<size_t>(kCols, tokens.size() - off));
    int cols = (n + 3) & ~3;
    for (const DispatchSpec& spec : pre_chunk_specs) encode_spec(spec, cols);
    off += size_t(n);
  }
  if (need_logits) {
    size_t last_n = tokens.size() % size_t(kCols);
    int final_tokens = last_n == 0 ? kCols : int(last_n);
    // a reference: assigning to a copy here would leave the GPU reading column 0
    UniformExtract& ex = uniform<UniformExtract>(slot_extract);
    ex.col = uint32_t(final_tokens - 1);
    for (const DispatchSpec& spec : pre_tail_specs) encode_spec(spec, last_cols);
  }
  sync();
}

// ---------------------------------------------------------------------------
// public API

TernaryLM::TernaryLM() : impl_(new Impl()) {}
TernaryLM::~TernaryLM() = default;

void TernaryLM::load(const std::string& checkpoint_path) {
  Options defaults;
  load(checkpoint_path, defaults);
}

void TernaryLM::load(const std::string& checkpoint_path, const Options& options) {
  impl_->options = options;
  const double t0 = now_ms();
  impl_->create_device();

  // ---- map the checkpoint and read its header
  MappedFile file;
  {
    int fd = ::open(checkpoint_path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open checkpoint: " + checkpoint_path);
    struct stat st {};
    if (::fstat(fd, &st) != 0) throw std::runtime_error("cannot stat checkpoint");
    void* mapped = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (mapped == MAP_FAILED) throw std::runtime_error("cannot map checkpoint");
    file.data = static_cast<const uint8_t*>(mapped);
    file.size = size_t(st.st_size);
  }
  if (file.size < 9) throw std::runtime_error("checkpoint is too small");
  uint64_t header_len = 0;
  std::memcpy(&header_len, file.data, 8);
  if (header_len > 64u * 1024u * 1024u || 8 + header_len > file.size) {
    throw std::runtime_error("checkpoint header is implausible");
  }
  std::string header(reinterpret_cast<const char*>(file.data + 8), size_t(header_len));
  std::string err;
  auto header_json = vt::Json::parse(header, err);
  if (!header_json) throw std::runtime_error("safetensors header: " + err);
  const vt::Json& meta = (*header_json)["__metadata__"];
  if (meta["format"].str != "kittenml-ternary-1.58") {
    throw std::runtime_error("checkpoint is not the packed ternary format: " +
                             meta["format"].str);
  }
  if (meta["group_size"].str != "128") {
    throw std::runtime_error("unsupported ternary group size: " + meta["group_size"].str);
  }
  auto tensors = impl_->parse_header(header);
  const uint8_t* data = file.data + 8 + header_len;
  const bool trace = options.verbose;
  auto mark = [&](const char* what, double t) {
    if (trace) std::fprintf(stderr, "[load] %-12s %7.1f ms\n", what, t);
  };
  double tp = now_ms();

  impl_->build_plans(tensors);
  impl_->layout_activations();
  mark("plans", now_ms() - tp);
  tp = now_ms();

  auto make_buffer = [&](size_t bytes, const char* label) {
    id<MTLBuffer> buf = [impl_->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error(std::string("failed to allocate ") + label);
    buf.label = [NSString stringWithUTF8String:label];
    return buf;
  };
  impl_->kvbuf = make_buffer(size_t(kLayers) * 16 * options.kv_capacity * kHeadDim * 4, "kv");
  impl_->wbuf = make_buffer(size_t(impl_->total_words) * 4, "weights");
  impl_->sbuf = make_buffer(size_t(impl_->total_scales) * 2, "scales");
  impl_->embbuf = make_buffer(size_t(kVocab) * kHidden * 2, "embed");
  impl_->lmbuf = make_buffer(size_t(kSliceRows) * kHidden * 2, "lm_head_slice");
  impl_->actbuf = make_buffer(impl_->act_bytes, "activations");
  impl_->normbuf = make_buffer(size_t(impl_->norm_elems) * 4, "norms");
  impl_->stepbuf = make_buffer(2 * size_t(Impl::kStepRegionBytes), "steps");
  impl_->tokbuf = make_buffer(size_t(impl_->tokbuf_capacity) * kCols * 4, "tokens_in");
  impl_->statebuf = make_buffer(2048, "sampling_state");
  impl_->ubuf = make_buffer(1024 * 1024, "uniforms");
  impl_->map_buffers();
  mark("buffers", now_ms() - tp);
  tp = now_ms();

  impl_->unpack_all(tensors, data);
  mark("unpack", now_ms() - tp);
  tp = now_ms();
  impl_->load_dense(tensors, data);
  mark("dense", now_ms() - tp);
  tp = now_ms();

  impl_->create_pipelines();
  mark("pipelines", now_ms() - tp);
  tp = now_ms();
  impl_->write_static_uniforms();
  impl_->build_specs();
  mark("specs", now_ms() - tp);

  impl_->loaded = true;
  impl_->timings.load_ms = now_ms() - t0;
  file.release();
  if (options.verbose) {
    std::fprintf(stderr,
                 "[kitten-lm] %.1f MB packed ternary + %.1f MB scales + %.1f MB lm_head slice, "
                 "load %.0f ms\n",
                 double(impl_->total_words) * 4.0 / 1e6,
                 double(impl_->total_scales) * 2.0 / 1e6,
                 double(kSliceRows) * kHidden * 2 / 1e6, impl_->timings.load_ms);
  }
}

// ---------------------------------------------------------------------------
// sampling uniforms and decode loop

void TernaryLM::Impl::prepare_sampling_uniforms() {
  UniformSample sample{};
  sample.slice_start = uint32_t(kSliceStart);
  sample.rows = uint32_t(kSliceRows);
  sample.temperature = settings.temperature;
  sample.top_p = settings.top_p;
  sample.min_p = settings.min_p;
  sample.penalty = settings.repetition_penalty;
  sample.run_penalty = settings.token_run_penalty;
  const int clamped_topk = std::max(1, std::min(settings.top_k, 128));
  const int clamped_win = std::max(0, std::min(settings.repetition_window, 64));
  sample.top_k = uint32_t(clamped_topk);
  sample.run_grace = uint32_t(std::max(1, settings.token_run_grace));
  sample.audio_lo = uint32_t(kAudioBase);
  sample.audio_hi = uint32_t(kAudioBase + kAudioCount);
  sample.window = uint32_t(clamped_win);
  sample.exempt0 = uint32_t(kSpeechEnd);
  sample.exempt1 = uint32_t(kStop);
  sample.ring = 8;
  write_uniform(slot_sample, &sample, sizeof(sample));

  UniformDraw draw{};
  draw.count = uint32_t(clamped_topk);
  draw.top_p = settings.top_p;
  draw.min_p = settings.min_p;
  draw.speech_end = uint32_t(kSpeechEnd);
  draw.stop = uint32_t(kStop);
  draw.slice_start = uint32_t(kSliceStart);
  write_uniform(slot_draw_dec, &draw, sizeof(draw));
  write_uniform(slot_draw_pre, &draw, sizeof(draw));
}

std::vector<int32_t> TernaryLM::Impl::generate_impl(int max_new_tokens, bool stop_on_end) {
  if (!prefilled) throw std::runtime_error("prefill a segment before decoding");
  prepare_sampling_uniforms();
  if (position + max_new_tokens > options.kv_capacity) {
    max_new_tokens = std::max(0, options.kv_capacity - position);
  }
  const int batch_max = 248;
  int produced = 0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  uint32_t* tokens =
      reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([actbuf contents]) + act.tokens);
  uint32_t* st = static_cast<uint32_t*>([statebuf contents]);

  while (produced < max_new_tokens) {
    const int n = std::min(batch_max - (pending_forward ? 1 : 0), max_new_tokens - produced);
    if (n <= 0) break;
    const int total_fwd = n + (pending_forward ? 1 : 0);
    uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([stepbuf contents]) +
                                               dec_step_region);
    pre[kStepIndex] = 0;
    for (int i = 0; i < total_fwd; ++i) {
      pre[kStepPos + i] = uint32_t(position + i);
      pre[kStepCols + i] = 1;
      pre[kStepCount + i] = 1;
      pre[kStepSpeaker + i] = 0;
    }
    const uint32_t gen_before = st[kStateGen];
    const double t0 = now_ms();
    begin_commands();
    if (pending_forward) {
      encode_forward_decode();
      encode_spec(dec_step_spec);
    }
    for (int i = 0; i < n; ++i) {
      encode_spec(dec_prep_spec);
      encode_spec(dec_draw_spec);
      encode_forward_decode();
      encode_spec(dec_step_spec);
    }
    sync();
    if (pending_forward) {
      position += 1;
      pending_forward = false;
    }
    const double elapsed = now_ms() - t0;
    decode_ms += elapsed;
    decode_steps += n;
    position += n;
    produced += n;
    for (int i = 0; i < n; ++i) {
      uint32_t index = gen_before + uint32_t(i);
      if (index < 4096u) out_tokens_cache.push_back(int32_t(tokens[1u + index]));
    }
    if (stop_on_end && st[kStateStop]) break;
  }
  timings.decode_ms = decode_ms;
  timings.decode_steps = decode_steps;
  std::vector<int32_t> out = std::move(out_tokens_cache);
  out_tokens_cache.clear();
  if (stop_on_end) {
    std::vector<int32_t> trimmed;
    for (int32_t t : out) {
      if (t == kSpeechEnd || t == kStop) break;
      trimmed.push_back(t);
    }
    return trimmed;
  }
  return out;
}

// ---------------------------------------------------------------------------
// voices and prompt assembly

void TernaryLM::load_tokenizer(const std::string& tokenizer_json) {
  impl_->tokenizer.load(tokenizer_json);
  impl_->have_tokenizer = true;
}

bool TernaryLM::has_tokenizer() const { return impl_->have_tokenizer; }

std::vector<int32_t> TernaryLM::tokenize(const std::string& text) const {
  return impl_->tokenizer.encode(text);
}

void TernaryLM::set_voice(const Voice& voice) {
  if (!impl_->loaded) throw std::runtime_error("load() the checkpoint first");
  impl_->voice = voice;
  std::memcpy(static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.speaker,
              voice.speaker.data(), size_t(kHidden) * 4);

  impl_->voice_prefix.clear();
  impl_->voice_prefix.push_back(kStart);
  impl_->voice_prefix.push_back(kRefTextStart);
  if (impl_->have_tokenizer) {
    std::string transcript = voice.transcript;
    size_t start = transcript.find_first_not_of(" \t\r\n");
    if (start != std::string::npos) transcript = transcript.substr(start);
    while (!transcript.empty() &&
           (transcript.back() == '\n' || transcript.back() == '\r' || transcript.back() == ' ')) {
      transcript.pop_back();
    }
    auto ids = impl_->tokenizer.encode(transcript);
    impl_->voice_prefix.insert(impl_->voice_prefix.end(), ids.begin(), ids.end());
  }
  impl_->voice_prefix.push_back(kRefTextEnd);
  impl_->voice_prefix.push_back(kRefSpeechStart);
  for (int32_t t : voice.reference_tokens) {
    impl_->voice_prefix.push_back(int32_t(kAudioBase) + t);
  }
  impl_->voice_prefix.push_back(kRefSpeechEnd);

  const double t0 = now_ms();
  impl_->prefill_chunks(impl_->voice_prefix, 0, /*speaker_first=*/true, /*need_logits=*/false);
  impl_->timings.voice_prefill_ms = now_ms() - t0;
  impl_->position = int(impl_->voice_prefix.size());
  impl_->prefilled = false;
}

int TernaryLM::prefix_len() const { return int(impl_->voice_prefix.size()); }
const std::string& TernaryLM::voice_name() const { return impl_->voice.name; }

std::vector<int32_t> TernaryLM::build_prompt(const std::string& text,
                                             const std::vector<int32_t>& emotion_ids) const {
  std::vector<int32_t> segment;
  auto text_ids = impl_->have_tokenizer ? impl_->tokenizer.encode(text) : std::vector<int32_t>{};
  segment.insert(segment.end(), emotion_ids.begin(), emotion_ids.end());
  segment.push_back(kTextStart);
  segment.insert(segment.end(), text_ids.begin(), text_ids.end());
  segment.push_back(kFinalSeg);
  segment.push_back(kSpeechStart);
  std::vector<int32_t> prompt = impl_->voice_prefix;
  prompt.insert(prompt.end(), segment.begin(), segment.end());
  return prompt;
}

void TernaryLM::prefill_text(const std::string& text, const std::vector<int32_t>& emotion_ids) {
  std::vector<int32_t> segment;
  auto text_ids = impl_->tokenizer.encode(text);
  segment.insert(segment.end(), emotion_ids.begin(), emotion_ids.end());
  segment.push_back(kTextStart);
  segment.insert(segment.end(), text_ids.begin(), text_ids.end());
  segment.push_back(kFinalSeg);
  segment.push_back(kSpeechStart);
  prefill_ids(segment);
}

void TernaryLM::prefill_ids(const std::vector<int32_t>& segment) {
  if (!impl_->loaded) throw std::runtime_error("load() the checkpoint first");
  impl_->segment = segment;
  impl_->position = int(impl_->voice_prefix.size());
  const double t0 = now_ms();
  impl_->prefill_chunks(segment, impl_->position, /*speaker_first=*/false, /*need_logits=*/true);
  impl_->timings.text_prefill_ms = now_ms() - t0;
  impl_->position += int(segment.size());
  impl_->prefilled = true;
  reset_decode();
}

void TernaryLM::reset_decode() {
  impl_->pending_forward = false;
  uint32_t* st = static_cast<uint32_t*>([impl_->statebuf contents]);
  std::memset(st, 0, 80 * sizeof(uint32_t));
  const int32_t last = impl_->segment.empty() ? int32_t(kSpeechStart) : impl_->segment.back();
  uint32_t run = 0;
  for (size_t i = impl_->segment.size(); i-- > 0;) {
    if (impl_->segment[i] != last) break;
    ++run;
  }
  st[kStateLast] = uint32_t(last);
  st[kStateRun] = run;
  st[kStateRingPos] = 63;  // next append lands in slot 0
  static uint32_t utter_seq = 0;
  uint32_t mix = ++utter_seq * 0x9E3779B9u;
  st[kStateRng] = impl_->settings.seed_hi ^ mix;
  st[kStateRng + 1] = impl_->settings.seed_lo ^ (mix * 0x85EBCA6Bu + 1u);
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.tokens);
  tokens[0] = uint32_t(last);
  impl_->prepare_sampling_uniforms();
}

int32_t TernaryLM::sample_first_token() {
  if (!impl_->prefilled) throw std::runtime_error("prefill a segment before decoding");
  impl_->prepare_sampling_uniforms();
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                 impl_->act.tokens);
  impl_->begin_commands();
  impl_->encode_spec(impl_->dec_prep_spec);
  impl_->encode_spec(impl_->dec_draw_spec);
  impl_->sync();
  impl_->pending_forward = true;
  return int32_t(tokens[1]);
}

std::vector<int32_t> TernaryLM::generate(int max_new_tokens) {
  return impl_->generate_impl(max_new_tokens, true);
}

void TernaryLM::debug_set_decode_token(int32_t token) {
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.tokens);
  tokens[0] = uint32_t(token);
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->stepbuf contents]) +
                                              impl_->dec_step_region);
  pre[kStepIndex] = 0;
  pre[kStepCols] = 1;
  pre[kStepCount] = 1;
  pre[kStepSpeaker] = 0;
}

void TernaryLM::force_step(int32_t token) {
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.tokens);
  tokens[0] = uint32_t(token);
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->stepbuf contents]) +
                                              impl_->dec_step_region);
  pre[kStepIndex] = 0;
  pre[kStepPos] = uint32_t(impl_->position);
  pre[kStepCols] = 1;
  pre[kStepCount] = 1;
  pre[kStepSpeaker] = 0;
  impl_->begin_commands();
  impl_->encode_forward_decode();
  impl_->encode_spec(impl_->dec_step_spec);
  impl_->sync();
  ++impl_->position;
}

void TernaryLM::set_settings(const DecodeSettings& settings) {
  impl_->settings = settings;
  if (impl_->loaded) impl_->prepare_sampling_uniforms();
}
const DecodeSettings& TernaryLM::settings() const { return impl_->settings; }

// ---------------------------------------------------------------------------
// readback

std::vector<float> TernaryLM::read_logits() {
  const float* p = reinterpret_cast<const float*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.logits);
  return std::vector<float>(p, p + kSliceRows);
}

std::vector<float> TernaryLM::read_filtered_scores() { return read_logits(); }

std::vector<float> TernaryLM::read_candidate_scores() {
  const float* p = reinterpret_cast<const float*>(
      static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.cand_val);
  int count = std::min(impl_->settings.top_k, kSliceRows);
  return std::vector<float>(p, p + count);
}

std::vector<int32_t> TernaryLM::read_candidates() {
  const uint32_t* p = reinterpret_cast<const uint32_t*>(
      static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.cand_idx);
  int count = std::min(impl_->settings.top_k, kSliceRows);
  std::vector<int32_t> out(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) out[size_t(i)] = int32_t(p[i]);
  return out;
}

int32_t TernaryLM::last_token() {
  const uint32_t* tokens = reinterpret_cast<const uint32_t*>(
      static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.tokens);
  return int32_t(tokens[0]);
}

std::vector<float> TernaryLM::read_hidden() {
  const float* p = reinterpret_cast<const float*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.xnc);
  return std::vector<float>(p, p + kHidden);
}

std::vector<float> TernaryLM::read_activation(int which) {
  switch (which) {
    case 0: case 1: case 2: {
      const uint32_t off = which == 0 ? impl_->act.gate : which == 1 ? impl_->act.up : impl_->act.act;
      const float* p = reinterpret_cast<const float*>(
          static_cast<uint8_t*>([impl_->actbuf contents]) + off);
      return std::vector<float>(p, p + size_t(6144) * kCols);
    }
    case 3: case 6: case 4: case 5: {
      const uint32_t off = which == 3 ? impl_->act.attn : which == 6 ? impl_->act.q
                           : which == 4 ? impl_->act.x : impl_->act.xn;
      const float* p = reinterpret_cast<const float*>(
          static_cast<uint8_t*>([impl_->actbuf contents]) + off);
      return std::vector<float>(p, p + size_t(kHidden) * kCols);
    }
    case 7: case 8: {
      const uint32_t off = which == 7 ? impl_->act.k : impl_->act.v;
      const float* p = reinterpret_cast<const float*>(
          static_cast<uint8_t*>([impl_->actbuf contents]) + off);
      return std::vector<float>(p, p + size_t(kKvHeads) * kHeadDim * kCols);
    }
    case 10: {
      const float* p = reinterpret_cast<const float*>(
          static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.xlast);
      return std::vector<float>(p, p + kHidden);
    }
    case 9: {
      const float* p = reinterpret_cast<const float*>(
          static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.attnc);
      return std::vector<float>(p, p + kHidden);
    }
    default: return read_hidden();
  }
}

void TernaryLM::debug_prefill(const std::vector<int32_t>& ids, bool speaker_first) {
  impl_->prefill_chunks(ids, 0, speaker_first, false);
  impl_->position = int(ids.size());
  impl_->segment.clear();
  impl_->prefilled = false;
  reset_decode();
}

std::vector<float> TernaryLM::debug_read_norm(int which, int layer) {
  const float* norms = static_cast<const float*>([impl_->normbuf contents]);
  const LayerPlan& plan = impl_->layers[size_t(layer)];
  uint32_t off = which == 0 ? plan.norm_in : which == 1 ? plan.norm_post
                 : which == 2 ? plan.qnorm : which == 3 ? plan.knorm : impl_->norm_final;
  const int n = (which == 2 || which == 3) ? kHeadDim : kHidden;
  return std::vector<float>(norms + off, norms + off + n);
}

double TernaryLM::debug_bench_spec(int spec_index, int repetitions) {
  if (spec_index >= int(impl_->dec_forward_specs.size())) return 0.0;
  const double t0 = now_ms();
  impl_->begin_commands();
  for (int i = 0; i < repetitions; ++i) {
    impl_->encode_spec(impl_->dec_forward_specs[size_t(spec_index)]);
  }
  impl_->sync();
  return now_ms() - t0;
}

double TernaryLM::debug_bench_dispatch(int which, int repetitions) {
  const double t0 = now_ms();
  impl_->begin_commands();
  for (int i = 0; i < repetitions; ++i) {
    if (which == 0) {
      impl_->encode_spec(impl_->dec_step_spec);
    } else if (which == 1) {
      impl_->encode_spec(impl_->dec_prep_spec);
    } else if (which == 2) {
      impl_->encode_spec(impl_->dec_draw_spec);
    } else {
      for (const auto& spec : impl_->dec_forward_specs) impl_->encode_spec(spec);
    }
  }
  impl_->sync();
  return now_ms() - t0;
}

double TernaryLM::debug_bench_pre_spec(int spec_index, int count, int repetitions) {
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->stepbuf contents]) +
                                             impl_->pre_step_region);
  uint32_t* tok = static_cast<uint32_t*>([impl_->tokbuf contents]);
  const int n = count;
  const int cols = (n + 3) & ~3;
  pre[kStepIndex] = 0;
  pre[kStepPos] = 0;
  pre[kStepCols] = uint32_t(cols);
  pre[kStepCount] = uint32_t(n);
  pre[kStepSpeaker] = 1;
  for (int i = 0; i < n; ++i) tok[i] = 4498u;
  const double t0 = now_ms();
  impl_->begin_commands();
  for (int r = 0; r < repetitions; ++r) {
    impl_->encode_spec(impl_->pre_chunk_specs[size_t(spec_index)], cols);
  }
  impl_->sync();
  return now_ms() - t0;
}

void TernaryLM::debug_dump_specs() {
  static const char* names[] = {"embed", "norm", "gemv", "gemm_f32", "gemm_h2", "extract",
                                "lmhead", "silu", "silu_dec", "rope", "attn", "prep", "draw",
                                "step_next", "fill"};
  for (size_t i = 0; i < impl_->dec_forward_specs.size(); ++i) {
    const auto& sp = impl_->dec_forward_specs[i];
    std::printf("spec %2zu %-10s grid %llu x %llu x %llu tg %llu cols_dim %d binds %zu\n", i,
                names[sp.pipe], (unsigned long long)sp.grid.width, (unsigned long long)sp.grid.height,
                (unsigned long long)sp.grid.depth, (unsigned long long)sp.tg.width, sp.cols_dim,
                sp.binds.size());
  }
}

void TernaryLM::debug_zero_kv() {
  std::memset([impl_->kvbuf contents], 0, size_t([impl_->kvbuf length]));
}

void TernaryLM::debug_zero_activations() {
  uint8_t* base = static_cast<uint8_t*>([impl_->actbuf contents]);
  for (uint32_t off : {impl_->act.x, impl_->act.xn, impl_->act.xnh, impl_->act.xnc, impl_->act.q,
                       impl_->act.k, impl_->act.v, impl_->act.attn, impl_->act.attnc,
                       impl_->act.gate, impl_->act.up, impl_->act.act, impl_->act.acth,
                       impl_->act.actc}) {
    std::memset(base + off, 0, 256);
  }
  std::memset(base + impl_->act.x, 0, size_t(kHidden) * kCols * 4);
  std::memset(base + impl_->act.xn, 0, size_t(kHidden) * kCols * 4);
  std::memset(base + impl_->act.xnh, 0, size_t(kHidden) * kCols * 2);
  std::memset(base + impl_->act.q, 0, size_t(kHidden) * kCols * 4);
  std::memset(base + impl_->act.k, 0, size_t(kKvHeads) * kHeadDim * kCols * 4);
  std::memset(base + impl_->act.v, 0, size_t(kKvHeads) * kHeadDim * kCols * 4);
  std::memset(base + impl_->act.attn, 0, size_t(kHidden) * kCols * 4);
  std::memset(base + impl_->act.gate, 0, size_t(6144) * kCols * 4);
  std::memset(base + impl_->act.up, 0, size_t(6144) * kCols * 4);
  std::memset(base + impl_->act.act, 0, size_t(6144) * kCols * 4);
  std::memset(base + impl_->act.acth, 0, size_t(6144) * kCols * 2);
  std::memset(base + impl_->act.actc, 0, size_t(6144) * 4);
  std::memset(base + impl_->act.xnc, 0, size_t(kHidden) * 4);
}

void TernaryLM::debug_prefill_layers(const std::vector<int32_t>& ids, int spec_count) {
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->stepbuf contents]) +
                                             impl_->pre_step_region);
  uint32_t* tok = static_cast<uint32_t*>([impl_->tokbuf contents]);
  const int n = int(ids.size());
  const int cols = (n + 3) & ~3;
  pre[kStepIndex] = 0;
  pre[kStepPos] = 0;
  pre[kStepCols] = uint32_t(cols);
  pre[kStepCount] = uint32_t(n);
  pre[kStepSpeaker] = 0;
  for (int i = 0; i < n; ++i) tok[i] = uint32_t(ids[size_t(i)]);
  impl_->begin_commands();
  for (int i = 0; i < spec_count && i < int(impl_->pre_chunk_specs.size()); ++i) {
    impl_->encode_spec(impl_->pre_chunk_specs[size_t(i)], cols);
  }
  impl_->sync();
}

void TernaryLM::debug_kv_scan(long* first_bad, double* max_abs) {
  const float* kv = static_cast<const float*>([impl_->kvbuf contents]);
  const size_t n = size_t(kLayers) * 16 * impl_->options.kv_capacity * kHeadDim;
  long bad = -1;
  double mx = 0.0;
  for (size_t i = 0; i < n; ++i) {
    uint32_t bits;
    std::memcpy(&bits, kv + i, 4);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 0xFFu) {
      if (bad < 0) bad = long(i);
      continue;
    }
    mx = std::max(mx, double(std::fabs(kv[i])));
  }
  if (first_bad) *first_bad = bad;
  if (max_abs) *max_abs = mx;
}

std::vector<float> TernaryLM::debug_read_kv(int layer, int head, int pos0, int count) {
  const float* kv = static_cast<const float*>([impl_->kvbuf contents]);
  const int cap = impl_->options.kv_capacity;
  std::vector<float> out(size_t(count) * kHeadDim * 2);
  for (int side = 0; side < 2; ++side) {
    const float* base = kv + size_t((layer * 16 + side * 8 + head) * cap) * kHeadDim;
    for (int t = 0; t < count; ++t) {
      for (int d = 0; d < kHeadDim; ++d) {
        out[size_t(side) * size_t(count) * kHeadDim + size_t(t) * kHeadDim + d] =
            base[size_t(pos0 + t) * kHeadDim + d];
      }
    }
  }
  return out;
}

void TernaryLM::debug_run_decode_prefix(int count, int position) {
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->stepbuf contents]) +
                                              impl_->dec_step_region);
  pre[kStepIndex] = 0;
  pre[kStepPos] = uint32_t(position);
  pre[kStepCols] = 1;
  pre[kStepCount] = 1;
  pre[kStepSpeaker] = 0;
  impl_->begin_commands();
  for (int i = 0; i < count && i < int(impl_->dec_forward_specs.size()); ++i) {
    impl_->encode_spec(impl_->dec_forward_specs[size_t(i)]);
  }
  impl_->sync();
}

TernaryLM::Timings TernaryLM::timings() const { return impl_->timings; }
size_t TernaryLM::packed_weight_bytes() const { return size_t(impl_->total_words) * 4; }
size_t TernaryLM::scale_bytes() const { return size_t(impl_->total_scales) * 2; }

// ---------------------------------------------------------------------------
// CPU cross-check of every kernel stage that has a cheap reference

TernaryLM::SelfCheck TernaryLM::self_check(int32_t token) {
  SelfCheck out;
  std::ostringstream rep;
  auto* im = impl_.get();
  const float* norms = static_cast<const float*>([im->normbuf contents]);
  const uint32_t* words = static_cast<const uint32_t*>([im->wbuf contents]);
  const uint16_t* scales = static_cast<const uint16_t*>([im->sbuf contents]);
  const uint16_t* embed = static_cast<const uint16_t*>([im->embbuf contents]);
  const float* xcol = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                     im->act.x);
  const float* xn = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                   im->act.xn);
  // decode publishes only the compact column-0 vectors
  const float* xnc = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                    im->act.xnc);
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                  im->act.tokens);
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([im->stepbuf contents]) +
                                              im->dec_step_region);
  pre[kStepIndex] = 0;
  pre[kStepPos] = 0;
  pre[kStepCols] = 1;
  pre[kStepCount] = 1;
  pre[kStepSpeaker] = 0;
  tokens[0] = uint32_t(token);

  // 1. embedding gather
  {
    im->begin_commands();
    im->encode_spec(im->dec_forward_specs[0]);
    im->sync();
    double worst = 0.0;
    for (int r = 0; r < kHidden; ++r) {
      float expect = bf16_to_float(embed[size_t(token) * kHidden + r]);
      worst = std::max(worst, double(std::fabs(xcol[r * kCols] - expect)));
    }
    out.embed_max_diff = worst;
    rep << "embed          max|d| " << worst << "\n";
  }

  // 2. RMSNorm against a CPU reference
  std::vector<float> vec(static_cast<size_t>(kHidden));
  for (int r = 0; r < kHidden; ++r) vec[size_t(r)] = xcol[r * kCols];
  {
    double sum = 0.0;
    for (float v : vec) sum += double(v) * v;
    const float rms = float(1.0 / std::sqrt(sum / kHidden + double(kRmsEps)));
    im->begin_commands();
    im->encode_spec(im->dec_forward_specs[1]);
    im->sync();
    double worst = 0.0;
    for (int r = 0; r < kHidden; ++r) {
      float expect = vec[size_t(r)] * rms * norms[im->layers[0].norm_in + r];
      worst = std::max(worst, double(std::fabs(xnc[r] - expect)));
    }
    out.rmsnorm_max_diff = worst;
    rep << "rmsnorm        max|d| " << worst << "\n";
  }

  // 3. q_proj GEMV against a CPU dot product over the same packed tile
  {
    auto row_macs = [&](const LinearPlan& plan, uint32_t r, const float* vector) {
      double acc = 0.0;
      const uint32_t kblocks = plan.k / 64u;
      for (uint32_t kb = 0; kb < kblocks; ++kb) {
        const uint32_t* tile =
            words + plan.woff + uint64_t((r / 128u) * kblocks + kb) * 512u + (r % 128u) * 4u;
        const float sc = bf16_to_float(scales[plan.soff + (kb / 2) * plan.rows + r]);
        double blk = 0.0;
        for (int wi = 0; wi < 4; ++wi) {
          uint32_t wd = tile[wi];
          for (int j = 0; j < 16; ++j) {
            const int code = int(wd & 3u);
            wd >>= 2;
            blk += double(vector[kb * 64u + uint32_t(wi * 16 + j)]) * double(code - 1);
          }
        }
        acc += blk * double(sc);
      }
      return acc;
    };
    std::vector<float> vec2(static_cast<size_t>(kHidden));
    for (int r = 0; r < kHidden; ++r) vec2[size_t(r)] = xnc[r];
    im->begin_commands();
    im->encode_spec(im->dec_forward_specs[2]);
    im->sync();
    const float* q = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                   im->act.q);
    double worst = 0.0, worst_rel = 0.0;
    for (uint32_t r = 0; r < 32; ++r) {
      const float expect = float(row_macs(im->layers[0].lin[kQ], r, vec2.data()));
      const float got = q[r * kCols];
      if (r < 3) rep << "  q[" << r << "] got " << got << " expect " << expect << "\n";
      worst = std::max(worst, double(std::fabs(got - expect)));
      worst_rel = std::max(worst_rel, double(std::fabs(got - expect)) /
                                          std::max(1e-3, double(std::fabs(expect))));
    }
    out.gemv_max_diff = worst;
    out.gemv_rel = worst_rel;
    rep << "q_proj gemv    max|d| " << worst << "  max rel " << worst_rel << "\n";
  }

  // 3b. gate/up GEMV (two matrices in one dispatch) against the CPU
  {
    auto row_macs = [&](const LinearPlan& plan, uint32_t r, const float* vector) {
      double acc = 0.0;
      const uint32_t kblocks = plan.k / 64u;
      for (uint32_t kb = 0; kb < kblocks; ++kb) {
        const uint32_t* tile =
            words + plan.woff + uint64_t((r / 128u) * kblocks + kb) * 512u + (r % 128u) * 4u;
        const float sc = bf16_to_float(scales[plan.soff + (kb / 2) * plan.rows + r]);
        double blk = 0.0;
        for (int wi = 0; wi < 4; ++wi) {
          uint32_t wd = tile[wi];
          for (int j = 0; j < 16; ++j) {
            const int code = int(wd & 3u);
            wd >>= 2;
            blk += double(vector[kb * 64u + uint32_t(wi * 16 + j)]) * double(code - 1);
          }
        }
        acc += blk * double(sc);
      }
      return acc;
    };
    im->begin_commands();
    for (int i = 0; i <= 7; ++i) im->encode_spec(im->dec_forward_specs[i]);
    im->sync();
    std::vector<float> vec2(static_cast<size_t>(kHidden));
    for (int r = 0; r < kHidden; ++r) vec2[size_t(r)] = xnc[r];
    const float* gate = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                      im->act.gate);
    const float* up = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                    im->act.up);
    double worst = 0.0;
    const uint32_t rows_to_check[] = {0, 1, 2, 100, 383, 384, 1000, 3000, 6143, 6144, 7000};
    for (uint32_t r : rows_to_check) {
      const bool is_gate = r < 6144u;
      const uint32_t rq = is_gate ? r : r - 6144u;
      const LinearPlan& plan = is_gate ? im->layers[0].lin[kGate] : im->layers[0].lin[kUp];
      const float expect = float(row_macs(plan, rq, vec2.data()));
      const float got = is_gate ? gate[rq * kCols] : up[rq * kCols];
      worst = std::max(worst, double(std::fabs(got - expect)));
      rep << "  " << (is_gate ? "gate" : "up") << "[" << rq << "] got " << got << " expect "
          << expect << "\n";
    }
    out.gemv_gu_max_diff = worst;
    rep << "gate/up gemv   max|d| " << worst << "\n";
  }

  // 4. prefill: embed + norm + q GEMM + reduce over four columns, against the CPU
  {
    const int32_t ids[4] = {kTextStart, 4498, 279, 10867};
    uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([im->stepbuf contents]) +
                                               im->pre_step_region);
    pre[kStepIndex] = 0;
    pre[kStepPos] = 0;
    pre[kStepCols] = 4;
    pre[kStepCount] = 4;
    pre[kStepSpeaker] = 0;
    uint32_t* tok = static_cast<uint32_t*>([im->tokbuf contents]);
    for (int i = 0; i < 4; ++i) tok[i] = uint32_t(ids[i]);

    im->begin_commands();
    im->encode_spec(im->pre_chunk_specs[0], 4);
    im->encode_spec(im->pre_chunk_specs[1], 4);
    im->sync();
    const float* xp = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                     im->act.x);
    double embed_diff = 0.0;
    for (int col = 0; col < 4; ++col) {
      for (int r = 0; r < kHidden; ++r) {
        float expect = bf16_to_float(embed[size_t(ids[col]) * kHidden + r]);
        embed_diff = std::max(embed_diff, double(std::fabs(xp[r * kCols + col] - expect)));
      }
    }
    double norm_diff = 0.0;
    for (int col = 0; col < 4; ++col) {
      double sum = 0.0;
      for (int r = 0; r < kHidden; ++r) sum += double(xp[r * kCols + col]) * xp[r * kCols + col];
      const float rms = float(1.0 / std::sqrt(sum / kHidden + double(kRmsEps)));
      for (int r = 0; r < kHidden; ++r) {
        float expect = xp[r * kCols + col] * rms * norms[im->layers[0].norm_in + r];
        norm_diff = std::max(norm_diff, double(std::fabs(xn[r * kCols + col] - expect)));
      }
    }
    rep << "prefill embed  max|d| " << embed_diff << "  norm max|d| " << norm_diff << "\n";

    im->begin_commands();
    im->encode_spec(im->pre_chunk_specs[2], 4);
    im->sync();
    const float* qp = reinterpret_cast<const float*>(static_cast<uint8_t*>([im->actbuf contents]) +
                                                     im->act.q);
    const uint16_t* xnh = reinterpret_cast<const uint16_t*>(
        static_cast<uint8_t*>([im->actbuf contents]) + im->act.xnh);
    auto gemm_row = [&](const LinearPlan& plan, uint32_t r, int col) {
      double acc = 0.0;
      const uint32_t kblocks = plan.k / 64u;
      for (uint32_t kb = 0; kb < kblocks; ++kb) {
        const uint32_t* tile =
            words + plan.woff + uint64_t((r / 128u) * kblocks + kb) * 512u + (r % 128u) * 4u;
        const float sc = bf16_to_float(scales[plan.soff + (kb / 2) * plan.rows + r]);
        double blk = 0.0;
        for (int wi = 0; wi < 4; ++wi) {
          uint32_t wd = tile[wi];
          for (int j = 0; j < 16; ++j) {
            const int code = int(wd & 3u);
            wd >>= 2;
            const uint32_t idx = (kb * 64u + uint32_t(wi * 16 + j)) * kCols + uint32_t(col);
            // the fp16 activation copy is stored divided by kActScale
            const float a = im->options.exact_prefill
                                ? xn[idx]
                                : half_to_float(xnh[idx]) * kActScale;
            blk += double(a) * double(code - 1);
          }
        }
        acc += blk * double(sc);
      }
      return acc;
    };
    double gemm_abs = 0.0;
    for (uint32_t r = 0; r < 8; ++r) {
      for (int col = 0; col < 4; ++col) {
        const double expect = gemm_row(im->layers[0].lin[kQ], r, col);
        const double got = qp[r * kCols + col];
        gemm_abs = std::max(gemm_abs, std::fabs(got - expect));
        if (r < 2 && col < 2) {
          rep << "  q[" << r << "," << col << "] got " << got << " expect " << expect << "\n";
        }
      }
    }
    rep << "prefill q gemm max|d| " << gemm_abs << "\n";
    out.gemm_max_diff = std::max(out.gemm_max_diff, gemm_abs);
  }

  out.ok = out.embed_max_diff == 0.0 && out.rmsnorm_max_diff < 1e-5 && out.gemv_rel < 1e-4;
  out.report = rep.str();
  return out;
}

Voice load_voice(const std::string& voices_json, const std::string& name) {
  VoiceScanner scanner(voices_json);
  return scanner.voice(name);
}

std::vector<std::string> list_voices(const std::string& voices_json) {
  VoiceScanner scanner(voices_json);
  return scanner.names();
}

}  // namespace kitten
