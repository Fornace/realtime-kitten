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

void transpose_scales(const uint16_t* src, uint32_t rows, uint32_t groups, float* dst) {
  for (uint32_t g = 0; g < groups; ++g) {
    float* row = dst + uint64_t(g) * rows;
    for (uint32_t r = 0; r < rows; ++r) row[r] = bf16_to_float(src[uint64_t(r) * groups + g]);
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
struct UniformNorm { float eps; uint32_t n, pad0, pad1; };
struct UniformGemv {
  uint32_t nmat, residual;
  uint32_t rows[3], k[3], woff[3], soff[3];
};
struct UniformRope { uint32_t layer, cap; float eps; uint32_t pad; };
struct UniformAttn { uint32_t layer, cap; float scale; uint32_t pad; };
struct UniformSilu { uint32_t rows, pad[3]; };
struct UniformGemm {
  uint32_t rows, k, kblocks, chunk, woff, soff, residual, pad;
};
struct UniformReduce { uint32_t rows, splits, residual, pad; };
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
  uint32_t ksplit = 0, chunk = 0;
};

struct LayerPlan {
  LinearPlan lin[kLinearCount];
  uint32_t norm_in = 0, norm_post = 0, qnorm = 0, knorm = 0;
};

struct LayerSlots {
  uint32_t norm_hidden[2];
  uint32_t gemv_qkv, gemv_o, gemv_gu, gemv_down;
  uint32_t rope, attn, silu;
  uint32_t gemm[kLinearCount];
  uint32_t reduce[kLinearCount];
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
  uint32_t partial_slots = 0;
  uint32_t partial_elems = 0;

  // activation buffer offsets (bytes)
  struct Act {
    uint32_t x, xn, xnh, xnc, q, k, v, attn, attnc, gate, up, act, acth, actc,
        xlast, logits, cand_idx, cand_val, tokens, speaker;
    uint32_t part[3];
  } act{};

  BpeTokenizer tokenizer;
  bool have_tokenizer = false;

  Voice voice;
  std::vector<int32_t> voice_prefix;
  std::vector<int32_t> segment;
  int position = 0;
  bool prefilled = false;

  // Metal
  id<MTLDevice> dev = nil;
  id<MTL4CommandQueue> queue = nil;
  id<MTL4CommandAllocator> alloc = nil;
  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> library = nil;
  id<MTLSharedEvent> event = nil;
  id<MTLResidencySet> residency = nil;

  id<MTLBuffer> wbuf = nil, sbuf = nil, embbuf = nil, lmbuf = nil, kvbuf = nil,
                actbuf = nil, normbuf = nil, stepbuf = nil, ubuf = nil, tokbuf = nil,
                statebuf = nil;

  enum Pipeline {
    PEmbed = 0, PNorm, PGemv, PGemmF32, PGemmH2, PReduce, PExtract, PLmHead, PSilu,
    PRope, PAttn, PPrep, PDraw, PStepNext, PFill, PPipelineCount
  };
  id<MTLComputePipelineState> pipes[PPipelineCount] = {};

  // argument tables: decode[layer*9 + k] and prefill[layer*19 + k]
  enum DecTable {
    DNorm1 = 0, DQkv, DRope, DAttn, DO, DNorm2, DGu, DSilu, DDown, DPerLayerCount
  };
  enum PreTable {
    PNorm1 = 0, PGemQ, PRedQ, PGemK, PRedK, PGemV, PRedV, PRope2, PAttn2, PGemO,
    PRedO, PNorm2, PGemGate, PRedGate, PGemUp, PRedUp, PSilu2, PGemDown, PRedDown,
    PPerLayerCount
  };
  std::vector<id<MTL4ArgumentTable>> dec_tables;   // kLayers * DPerLayerCount
  std::vector<id<MTL4ArgumentTable>> pre_tables;   // kLayers * PPerLayerCount
  id<MTL4ArgumentTable> dec_embed = nil, dec_final = nil, dec_lm = nil, dec_prep = nil,
                        dec_draw = nil, dec_fill = nil;
  id<MTL4ArgumentTable> pre_embed = nil, pre_final = nil, pre_extract = nil,
                        pre_lm = nil, pre_prep = nil, pre_draw = nil, pre_step = nil,
                        dec_step_table = nil;

  // uniform slot bookkeeping
  uint32_t next_slot = 0;
  std::vector<LayerSlots> layer_slots;
  uint32_t slot_embed_dec = 0, slot_embed_pre = 0, slot_norm_dec = 0, slot_norm_pre = 0,
           slot_norm_final_pre = 0, slot_lm_dec = 0, slot_lm_pre = 0, slot_extract = 0,
           slot_sample = 0, slot_draw_dec = 0, slot_draw_pre = 0, slot_step_dec = 0,
           slot_step_pre = 0, slot_fill = 0;
  id<MTL4ComputeCommandEncoder> enc = nil;

  // step buffer regions
  static constexpr uint32_t kStepRegionBytes = 4096;
  // kernel-side step buffer layout: [0] step, 8.. pos, 264.. cols, 520.. count, 776.. speaker
  uint32_t dec_step_region = 0;
  uint32_t pre_step_region = kStepRegionBytes;
  uint32_t pre_chunk_capacity = 64;
  uint32_t tokbuf_capacity = 64;

  bool loaded = false;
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

  size_t table_count = 0;
  id<MTL4ArgumentTable> make_table(const std::vector<MTLGPUAddress>& addrs) {
    MTL4ArgumentTableDescriptor* desc = [MTL4ArgumentTableDescriptor new];
    desc.maxBufferBindCount = addrs.size();
    desc.maxTextureBindCount = 0;
    desc.initializeBindings = NO;
    NSError* terr = nil;
    id<MTL4ArgumentTable> table = [dev newArgumentTableWithDescriptor:desc error:&terr];
    if (!table) {
      throw std::runtime_error(std::string("failed to create argument table: ") +
                               (terr ? [[terr localizedDescription] UTF8String] : "no error"));
    }
    for (size_t i = 0; i < addrs.size(); ++i) {
      [table setAddress:addrs[i] atIndex:i];
    }
    ++table_count;
    return table;
  }
  MTLGPUAddress addr(id<MTLBuffer> buf, uint32_t offset = 0) {
    return [buf gpuAddress] + offset;
  }

  void sync() {
    ++commit_value;
    [queue signalEvent:event value:commit_value];
    if (![event waitUntilSignaledValue:commit_value timeoutMS:120000]) {
      throw std::runtime_error("GPU wait timed out");
    }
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
        uint32_t rblocks = plan.rows / 128u;
        uint32_t ksplit = std::max(1u, 256u / std::max(1u, rblocks));
        while (ksplit > 1 && (kblocks % ksplit) != 0) ++ksplit;
        while ((kblocks % ksplit) != 0) --ksplit;
        plan.ksplit = std::max(1u, ksplit);
        plan.chunk = kblocks / plan.ksplit;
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

    // partial scratch: three slots, sized by the largest (rows * kCols * ksplit)
    uint32_t elems = 0;
    for (const auto& layer : layers) {
      for (const auto& plan : layer.lin) {
        elems = std::max(elems, plan.rows * kCols * plan.ksplit);
      }
    }
    partial_elems = elems;
    partial_slots = 3;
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
    for (int i = 0; i < 3; ++i) act.part[i] = take(size_t(partial_elems) * 4);
    act_bytes = off;
  }
  uint32_t act_bytes = 0;

  void load_weights(const std::string& path);
  void load_dense(const std::map<std::string, SafetensorInfo>& tensors, const uint8_t* base);
  void unpack_all(const std::map<std::string, SafetensorInfo>& tensors, const uint8_t* base);
  void create_device();
  void create_pipelines();
  void create_tables();
  void write_static_uniforms();

  // -- encoding ------------------------------------------------------------
  void encode_dispatch(Pipeline pipe, id<MTL4ArgumentTable> table, MTLSize grid,
                       MTLSize tg, NSUInteger tgmem0 = 0, NSUInteger tgmem1 = 0);
  void encode_threads(Pipeline pipe, id<MTL4ArgumentTable> table, NSUInteger count,
                      NSUInteger tg_size, NSUInteger tgmem0 = 0, NSUInteger tgmem1 = 0);
  void encode_layers_decode();
  void encode_layers_prefill(int cols);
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
  float* sdst = static_cast<float*>([sbuf contents]);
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

  // scales: transpose to [group][row] per tensor, bf16 -> fp32
  uint32_t scale_jobs = 0;
  for (const auto& layer : layers)
    for (const auto& plan : layer.lin) scale_jobs += 1;
  parallel_for(kLayers * kLinearCount, [&](uint32_t idx) {
    int i = int(idx) / kLinearCount;
    int j = int(idx) % kLinearCount;
    const LinearPlan& plan = layers[i].lin[j];
    std::string name = "model.layers." + std::to_string(i) + "." + kLinearNames[j] + ".weight";
    const SafetensorInfo& info = require(tensors, name + "::scale");
    const uint16_t* src = reinterpret_cast<const uint16_t*>(base + info.begin);
    transpose_scales(src, plan.rows, plan.k / 128u, sdst + plan.soff);
  });
  (void)scale_jobs;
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
  queue = [dev newMTL4CommandQueue];
  if (!queue) throw std::runtime_error("failed to create Metal 4 command queue");
  alloc = [dev newCommandAllocator];
  if (!alloc) throw std::runtime_error("failed to create Metal 4 command allocator");
  event = [dev newSharedEvent];
  if (!event) throw std::runtime_error("failed to create shared event");
}

void TernaryLM::Impl::create_pipelines() {
  NSError* error = nil;
  MTL4CompilerDescriptor* cdesc = [MTL4CompilerDescriptor new];
  compiler = [dev newCompilerWithDescriptor:cdesc error:&error];
  if (!compiler) {
    throw std::runtime_error("failed to create Metal 4 compiler: " +
                             std::string([[error localizedDescription] UTF8String]));
  }
  // libraries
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
    MTL4LibraryDescriptor* ldesc = [MTL4LibraryDescriptor new];
    ldesc.source = [NSString stringWithUTF8String:text.c_str()];
    ldesc.options = copts;
    ldesc.name = @"kitten_lm";
    library = [compiler newLibraryWithDescriptor:ldesc error:&error];
    if (!library) {
      throw std::runtime_error("failed to compile Metal source: " +
                               std::string([[error localizedDescription] UTF8String]));
    }
  }

  const char* names[PPipelineCount] = {
      "k_embed", "k_rmsnorm", "k_gemv", "k_gemm_f32", "k_gemm_h2", "k_reduce",
      "k_extract_col", "k_lm_head", "k_silu_mul", "k_norm_rope_kv", "k_attn",
      "k_sample_prep", "k_sample_draw", "k_step_next", "k_fill"};
  for (int i = 0; i < PPipelineCount; ++i) {
    MTL4LibraryFunctionDescriptor* fdesc = [MTL4LibraryFunctionDescriptor new];
    NSString* fname = [NSString stringWithUTF8String:names[i]];
    fdesc.name = fname;
    fdesc.library = library;
    MTL4ComputePipelineDescriptor* pdesc = [MTL4ComputePipelineDescriptor new];
    pdesc.computeFunctionDescriptor = fdesc;
    pdesc.maxTotalThreadsPerThreadgroup = 1024;
    pdesc.threadGroupSizeIsMultipleOfThreadExecutionWidth = YES;
    NSError* perr = nil;
    pipes[i] = [compiler newComputePipelineStateWithDescriptor:pdesc
                                           compilerTaskOptions:nil
                                                         error:&perr];
    if (!pipes[i]) {
      throw std::runtime_error(std::string("failed to create pipeline ") + names[i] + ": " +
                               (perr ? [[perr localizedDescription] UTF8String] : "unknown"));
    }
  }

  MTLResidencySetDescriptor* rdesc = [MTLResidencySetDescriptor new];
  rdesc.label = @"kitten_lm";
  rdesc.initialCapacity = 12;
  residency = [dev newResidencySetWithDescriptor:rdesc error:nil];
  for (id<MTLBuffer> buf : {wbuf, sbuf, embbuf, lmbuf, kvbuf, actbuf, normbuf, stepbuf,
                            ubuf, tokbuf, statebuf}) {
    [residency addAllocation:buf];
  }
  [residency commit];
  [queue addResidencySet:residency];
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
    ls[i].silu = uniform_slot();
    for (int j = 0; j < kLinearCount; ++j) {
      ls[i].gemm[j] = uniform_slot();
      ls[i].reduce[j] = uniform_slot();
    }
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

  UniformNorm norm_dec{kRmsEps, 1, 0, 0};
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
    // rmsnorm is uniform-free besides eps; the same slot serves both norms per layer
    for (int j = 0; j < 2; ++j) write_uniform(ls[i].norm_hidden[j], &norm_dec, sizeof(norm_dec));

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

    write_uniform(ls[i].silu, &silu, sizeof(silu));

    for (int j = 0; j < kLinearCount; ++j) {
      const LinearPlan& plan = layer.lin[j];
      UniformGemm gemm{plan.rows, plan.k, plan.k / 64u, plan.chunk, plan.woff, plan.soff, 0, 0};
      write_uniform(ls[i].gemm[j], &gemm, sizeof(gemm));
      UniformReduce reduce{plan.rows, plan.ksplit, (j == kO || j == kDown) ? 1u : 0u, 0};
      write_uniform(ls[i].reduce[j], &reduce, sizeof(reduce));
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

void TernaryLM::Impl::create_tables() {
  const uint32_t W = act.x, XN = act.xn, XNH = act.xnh, XNC = act.xnc, Q = act.q,
                 K = act.k, V = act.v, ATTN = act.attn, ATTN_C = act.attnc,
                 GATE = act.gate, UP = act.up, ACT = act.act, ACTH = act.acth,
                 ACTC = act.actc, XLAST = act.xlast, LOGITS = act.logits,
                 CANDI = act.cand_idx, CANDV = act.cand_val, TOKENS = act.tokens,
                 SPEAKER = act.speaker;
  const uint32_t dec_step = dec_step_region;
  const uint32_t pre_region = pre_step_region;

  auto norm_table = [&](uint32_t u, uint32_t x, uint32_t w, uint32_t y, uint32_t yh,
                        uint32_t yc) {
    return make_table({addr(ubuf, u * kUniformStride), addr(actbuf, x), addr(normbuf, w * 4),
                       addr(actbuf, y), addr(actbuf, yh), addr(actbuf, yc)});
  };

  dec_embed = make_table({addr(ubuf, slot_embed_dec * kUniformStride), addr(embbuf),
                          addr(actbuf, SPEAKER), addr(actbuf, act.x), addr(actbuf, TOKENS),
                          addr(tokbuf), addr(stepbuf, dec_step)});
  pre_embed = make_table({addr(ubuf, slot_embed_pre * kUniformStride), addr(embbuf),
                          addr(actbuf, SPEAKER), addr(actbuf, act.x), addr(actbuf, TOKENS),
                          addr(tokbuf), addr(stepbuf, pre_region)});
  dec_final = norm_table(slot_norm_dec, act.x, norm_final, XN, XNH, XNC);
  pre_final = norm_table(slot_norm_final_pre, act.x, norm_final, XN, XNH, XNC);
  dec_lm = make_table({addr(ubuf, slot_lm_dec * kUniformStride), addr(actbuf, XNC),
                       addr(lmbuf), addr(actbuf, LOGITS)});
  pre_lm = make_table({addr(ubuf, slot_lm_pre * kUniformStride), addr(actbuf, XLAST),
                       addr(lmbuf), addr(actbuf, LOGITS)});
  pre_extract = make_table({addr(ubuf, slot_extract * kUniformStride), addr(actbuf, XN),
                            addr(actbuf, XLAST)});
  dec_prep = make_table({addr(ubuf, slot_sample * kUniformStride), addr(actbuf, LOGITS),
                         addr(statebuf), addr(actbuf, CANDI), addr(actbuf, CANDV),
                         addr(statebuf, 1024)});
  pre_prep = dec_prep;
  dec_draw = make_table({addr(ubuf, slot_draw_dec * kUniformStride), addr(actbuf, CANDI),
                         addr(actbuf, CANDV), addr(statebuf), addr(actbuf, TOKENS)});
  pre_draw = make_table({addr(ubuf, slot_draw_pre * kUniformStride), addr(actbuf, CANDI),
                         addr(actbuf, CANDV), addr(statebuf), addr(actbuf, TOKENS)});
  pre_step = make_table({addr(ubuf, slot_step_pre * kUniformStride), addr(stepbuf, pre_region)});
  dec_step_table =
      make_table({addr(ubuf, slot_step_dec * kUniformStride), addr(stepbuf, dec_step)});
  dec_fill = make_table({addr(ubuf, slot_fill * kUniformStride), addr(statebuf)});

  dec_tables.assign(size_t(kLayers) * DPerLayerCount, nil);
  pre_tables.assign(size_t(kLayers) * PPerLayerCount, nil);
  for (int i = 0; i < kLayers; ++i) {
    const LayerPlan& layer = layers[i];
    const LayerSlots& s = layer_slots[i];
    auto& d = dec_tables;
    d[i * DPerLayerCount + DNorm1] =
        norm_table(s.norm_hidden[0], act.x, layer.norm_in, XN, XNH, XNC);
    d[i * DPerLayerCount + DQkv] =
        make_table({addr(ubuf, s.gemv_qkv * kUniformStride), addr(wbuf), addr(sbuf),
                    addr(actbuf, XNC), addr(actbuf, Q), addr(actbuf, K), addr(actbuf, V)});
    d[i * DPerLayerCount + DRope] =
        make_table({addr(ubuf, s.rope * kUniformStride), addr(actbuf, Q), addr(actbuf, K),
                    addr(actbuf, V), addr(normbuf, layer.qnorm * 4),
                    addr(normbuf, layer.knorm * 4), addr(kvbuf), addr(normbuf, freqs_off * 4),
                    addr(stepbuf, dec_step)});
    d[i * DPerLayerCount + DAttn] =
        make_table({addr(ubuf, s.attn * kUniformStride), addr(actbuf, Q), addr(kvbuf),
                    addr(actbuf, ATTN), addr(actbuf, ATTN_C), addr(stepbuf, dec_step)});
    d[i * DPerLayerCount + DO] =
        make_table({addr(ubuf, s.gemv_o * kUniformStride), addr(wbuf), addr(sbuf),
                    addr(actbuf, ATTN_C), addr(actbuf, act.x), addr(actbuf, act.x),
                    addr(actbuf, act.x)});
    d[i * DPerLayerCount + DNorm2] =
        norm_table(s.norm_hidden[1], act.x, layer.norm_post, XN, XNH, XNC);
    d[i * DPerLayerCount + DGu] =
        make_table({addr(ubuf, s.gemv_gu * kUniformStride), addr(wbuf), addr(sbuf),
                    addr(actbuf, XNC), addr(actbuf, GATE), addr(actbuf, UP), addr(actbuf, UP)});
    d[i * DPerLayerCount + DSilu] =
        make_table({addr(ubuf, s.silu * kUniformStride), addr(actbuf, GATE), addr(actbuf, UP),
                    addr(actbuf, ACT), addr(actbuf, ACTH), addr(actbuf, ACTC)});
    d[i * DPerLayerCount + DDown] =
        make_table({addr(ubuf, s.gemv_down * kUniformStride), addr(wbuf), addr(sbuf),
                    addr(actbuf, ACTC), addr(actbuf, act.x), addr(actbuf, act.x),
                    addr(actbuf, act.x)});

    auto& p = pre_tables;
    auto gemm_table = [&](uint32_t slot, uint32_t part_off) {
      return make_table({addr(ubuf, slot * kUniformStride), addr(wbuf), addr(sbuf),
                         addr(actbuf, XNH), addr(actbuf, part_off), addr(stepbuf, pre_region)});
    };
    auto reduce_table = [&](uint32_t slot, uint32_t part_off, uint32_t out_off,
                            bool residual) {
      return make_table({addr(ubuf, slot * kUniformStride), addr(actbuf, part_off),
                         addr(actbuf, out_off),
                         addr(actbuf, residual ? uint32_t(act.x) : uint32_t(act.x))});
    };
    auto gemm_table_f32 = [&](uint32_t slot, uint32_t part_off) {
      return make_table({addr(ubuf, slot * kUniformStride), addr(wbuf), addr(sbuf),
                         addr(actbuf, XN), addr(actbuf, part_off), addr(stepbuf, pre_region)});
    };
    (void)gemm_table_f32;

    p[i * PPerLayerCount + PNorm1] =
        norm_table(s.norm_hidden[0], act.x, layer.norm_in, XN, XNH, XNC);
    p[i * PPerLayerCount + PGemQ] = gemm_table(s.gemm[kQ], act.part[0]);
    p[i * PPerLayerCount + PRedQ] = reduce_table(s.reduce[kQ], act.part[0], Q, false);
    p[i * PPerLayerCount + PGemK] = gemm_table(s.gemm[kK], act.part[1]);
    p[i * PPerLayerCount + PRedK] = reduce_table(s.reduce[kK], act.part[1], K, false);
    p[i * PPerLayerCount + PGemV] = gemm_table(s.gemm[kV], act.part[2]);
    p[i * PPerLayerCount + PRedV] = reduce_table(s.reduce[kV], act.part[2], V, false);
    p[i * PPerLayerCount + PRope2] =
        make_table({addr(ubuf, s.rope * kUniformStride), addr(actbuf, Q), addr(actbuf, K),
                    addr(actbuf, V), addr(normbuf, layer.qnorm * 4),
                    addr(normbuf, layer.knorm * 4), addr(kvbuf), addr(normbuf, freqs_off * 4),
                    addr(stepbuf, pre_region)});
    p[i * PPerLayerCount + PAttn2] =
        make_table({addr(ubuf, s.attn * kUniformStride), addr(actbuf, Q), addr(kvbuf),
                    addr(actbuf, ATTN), addr(actbuf, ATTN_C), addr(stepbuf, pre_region)});
    p[i * PPerLayerCount + PGemO] = gemm_table(s.gemm[kO], act.part[0]);
    p[i * PPerLayerCount + PRedO] = reduce_table(s.reduce[kO], act.part[0], act.x, true);
    p[i * PPerLayerCount + PNorm2] =
        norm_table(s.norm_hidden[1], act.x, layer.norm_post, XN, XNH, XNC);
    p[i * PPerLayerCount + PGemGate] = gemm_table(s.gemm[kGate], act.part[0]);
    p[i * PPerLayerCount + PRedGate] = reduce_table(s.reduce[kGate], act.part[0], GATE, false);
    p[i * PPerLayerCount + PGemUp] = gemm_table(s.gemm[kUp], act.part[1]);
    p[i * PPerLayerCount + PRedUp] = reduce_table(s.reduce[kUp], act.part[1], UP, false);
    p[i * PPerLayerCount + PSilu2] = d[i * DPerLayerCount + DSilu];
    p[i * PPerLayerCount + PGemDown] = gemm_table(s.gemm[kDown], act.part[0]);
    p[i * PPerLayerCount + PRedDown] = reduce_table(s.reduce[kDown], act.part[0], act.x, true);
  }
}


// ---------------------------------------------------------------------------
// dispatch encoding

void TernaryLM::Impl::encode_dispatch(Pipeline pipe, id<MTL4ArgumentTable> table, MTLSize grid,
                                      MTLSize tg, NSUInteger tgmem0, NSUInteger tgmem1) {
  [enc setComputePipelineState:pipes[pipe]];
  [enc setArgumentTable:table];
  if (tgmem0) [enc setThreadgroupMemoryLength:tgmem0 atIndex:0];
  if (tgmem1) [enc setThreadgroupMemoryLength:tgmem1 atIndex:1];
  [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
}

void TernaryLM::Impl::encode_threads(Pipeline pipe, id<MTL4ArgumentTable> table, NSUInteger count,
                                     NSUInteger tg_size, NSUInteger tgmem0, NSUInteger tgmem1) {
  [enc setComputePipelineState:pipes[pipe]];
  [enc setArgumentTable:table];
  if (tgmem0) [enc setThreadgroupMemoryLength:tgmem0 atIndex:0];
  if (tgmem1) [enc setThreadgroupMemoryLength:tgmem1 atIndex:1];
  [enc dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg_size, 1, 1)];
}

// ---------------------------------------------------------------------------
// decoding

void TernaryLM::Impl::prepare_sampling_uniforms() {
  UniformSample sample{};
  sample.slice_start = uint32_t(kSliceStart);
  sample.rows = uint32_t(kSliceRows);
  sample.temperature = settings.temperature;
  sample.top_p = settings.top_p;
  sample.min_p = settings.min_p;
  sample.penalty = settings.repetition_penalty;
  sample.run_penalty = settings.token_run_penalty;
  sample.top_k = uint32_t(std::min(settings.top_k, 128));
  sample.run_grace = uint32_t(settings.token_run_grace);
  sample.audio_lo = uint32_t(kAudioBase);
  sample.audio_hi = uint32_t(kAudioBase + kAudioCount);
  sample.window = uint32_t(settings.repetition_window);
  sample.exempt0 = uint32_t(kSpeechEnd);
  sample.exempt1 = uint32_t(kStop);
  sample.ring = 8;
  write_uniform(slot_sample, &sample, sizeof(sample));

  UniformDraw draw{};
  draw.count = uint32_t(std::min(settings.top_k, kSliceRows));
  draw.top_p = settings.top_p;
  draw.min_p = settings.min_p;
  draw.speech_end = uint32_t(kSpeechEnd);
  draw.stop = uint32_t(kStop);
  draw.slice_start = uint32_t(kSliceStart);
  write_uniform(slot_draw_dec, &draw, sizeof(draw));
  write_uniform(slot_draw_pre, &draw, sizeof(draw));
}

void TernaryLM::Impl::encode_layers_decode() {
  for (int i = 0; i < kLayers; ++i) {
    const LayerPlan& layer = layers[i];
    const uint32_t base = uint32_t(i * DPerLayerCount);
    encode_dispatch(PNorm, dec_tables[base + DNorm1], MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                    8 * sizeof(float));
    {
      // fused q/k/v GEMV over 2048 + 1024 + 1024 rows
      const UniformGemv& u = uniform<UniformGemv>(layer_slots[i].gemv_qkv);
      uint32_t total = u.rows[0] + u.rows[1] + u.rows[2];
      encode_dispatch(PGemv, dec_tables[base + DQkv], MTLSizeMake(total / 32, 1, 1),
                      MTLSizeMake(256, 1, 1), 256 * sizeof(float));
    }
    encode_dispatch(PRope, dec_tables[base + DRope], MTLSizeMake(6, 1, 1), MTLSizeMake(128, 1, 1));
    encode_dispatch(PAttn, dec_tables[base + DAttn], MTLSizeMake(16, 1, 1), MTLSizeMake(32, 1, 1));
    encode_dispatch(PGemv, dec_tables[base + DO], MTLSizeMake(layer.lin[kO].rows / 32, 1, 1),
                    MTLSizeMake(256, 1, 1), 256 * sizeof(float));
    encode_dispatch(PNorm, dec_tables[base + DNorm2], MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                    8 * sizeof(float));
    encode_dispatch(PGemv, dec_tables[base + DGu], MTLSizeMake(2 * 6144 / 32, 1, 1),
                    MTLSizeMake(256, 1, 1), 256 * sizeof(float));
    encode_threads(PSilu, dec_tables[base + DSilu], size_t(6144) * kCols, 256);
    encode_dispatch(PGemv, dec_tables[base + DDown],
                    MTLSizeMake(layer.lin[kDown].rows / 32, 1, 1), MTLSizeMake(256, 1, 1),
                    256 * sizeof(float));
  }
}

void TernaryLM::Impl::encode_forward_decode() {
  encode_threads(PEmbed, dec_embed, size_t(kHidden) * kCols, 256);
  encode_layers_decode();
  encode_dispatch(PNorm, dec_final, MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1),
                  8 * sizeof(float));
  encode_dispatch(PLmHead, dec_lm, MTLSizeMake((kSliceRows + 31) / 32, 1, 1),
                  MTLSizeMake(256, 1, 1), 256 * sizeof(float));
}

// ---------------------------------------------------------------------------
// prefill

void TernaryLM::Impl::encode_layers_prefill(int cols) {
  const bool exact = options.exact_prefill;
  for (int i = 0; i < kLayers; ++i) {
    const LayerPlan& layer = layers[i];
    const uint32_t base = uint32_t(i * PPerLayerCount);
    encode_dispatch(PNorm, pre_tables[base + PNorm1], MTLSizeMake(cols, 1, 1),
                    MTLSizeMake(256, 1, 1), 8 * sizeof(float));
    auto gemm = [&](PreTable table, const LinearPlan& plan) {
      encode_dispatch(exact ? PGemmF32 : PGemmH2, pre_tables[base + table],
                      MTLSizeMake(plan.rows / 128, plan.ksplit, 1), MTLSizeMake(32, 1, 1));
    };
    auto reduce = [&](PreTable table, const LinearPlan& plan) {
      encode_threads(PReduce, pre_tables[base + table], size_t(plan.rows) * kCols, 256);
    };
    gemm(PGemQ, layer.lin[kQ]);
    reduce(PRedQ, layer.lin[kQ]);
    gemm(PGemK, layer.lin[kK]);
    reduce(PRedK, layer.lin[kK]);
    gemm(PGemV, layer.lin[kV]);
    reduce(PRedV, layer.lin[kV]);
    encode_dispatch(PRope, pre_tables[base + PRope2], MTLSizeMake(6, cols, 1),
                    MTLSizeMake(128, 1, 1));
    encode_dispatch(PAttn, pre_tables[base + PAttn2], MTLSizeMake(16, cols, 1),
                    MTLSizeMake(32, 1, 1));
    gemm(PGemO, layer.lin[kO]);
    reduce(PRedO, layer.lin[kO]);
    encode_dispatch(PNorm, pre_tables[base + PNorm2], MTLSizeMake(cols, 1, 1),
                    MTLSizeMake(256, 1, 1), 8 * sizeof(float));
    gemm(PGemGate, layer.lin[kGate]);
    reduce(PRedGate, layer.lin[kGate]);
    gemm(PGemUp, layer.lin[kUp]);
    reduce(PRedUp, layer.lin[kUp]);
    encode_threads(PSilu, pre_tables[base + PSilu2], size_t(6144) * kCols, 256);
    gemm(PGemDown, layer.lin[kDown]);
    reduce(PRedDown, layer.lin[kDown]);
  }
}

void TernaryLM::Impl::prefill_chunks(const std::vector<int32_t>& tokens, int base_pos,
                                     bool speaker_first, bool need_logits) {
  if (tokens.empty()) return;
  uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([stepbuf contents]) +
                                             pre_step_region);
  uint32_t* tok = static_cast<uint32_t*>([tokbuf contents]);
  pre[kStepIndex] = 0;
  size_t off = 0;
  uint32_t chunk = 0;
  while (off < tokens.size()) {
    if (chunk >= tokbuf_capacity) throw std::runtime_error("prefill chunk capacity exceeded");
    int n = int(std::min<size_t>(kCols, tokens.size() - off));
    int cols = (n + 3) & ~3;
    pre[kStepPos + chunk] = uint32_t(base_pos + int(off));
    pre[kStepCols + chunk] = uint32_t(cols);
    pre[kStepCount + chunk] = uint32_t(n);
    pre[kStepSpeaker + chunk] = (speaker_first && off == 0) ? 1u : 0u;
    for (int i = 0; i < n; ++i) tok[chunk * kCols + i] = uint32_t(tokens[off + i]);
    ++chunk;
    off += size_t(n);
  }

  id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
  [cb beginCommandBufferWithAllocator:alloc];
  enc = [cb computeCommandEncoder];
  off = 0;
  uint32_t c = 0;
  int last_cols = 0;
  while (off < tokens.size()) {
    int n = int(std::min<size_t>(kCols, tokens.size() - off));
    int cols = (n + 3) & ~3;
    encode_threads(PEmbed, pre_embed, size_t(kHidden) * kCols, 256);
    encode_layers_prefill(cols);
    encode_threads(PStepNext, pre_step, 1, 1);
    last_cols = cols;
    off += size_t(n);
    ++c;
  }
  if (need_logits) {
    encode_dispatch(PNorm, pre_final, MTLSizeMake(last_cols, 1, 1), MTLSizeMake(256, 1, 1),
                    8 * sizeof(float));
    UniformExtract ex = uniform<UniformExtract>(slot_extract);
    ex.col = uint32_t(last_cols - 4);
    // the real last token column inside the final chunk
    size_t remaining = tokens.size();
    int last_n = int(remaining % kCols);
    if (last_n == 0) last_n = kCols;
    ex.col = uint32_t(last_n - 1);
    encode_threads(PExtract, pre_extract, size_t(kHidden), 256);
    encode_dispatch(PLmHead, pre_lm, MTLSizeMake((kSliceRows + 31) / 32, 1, 1),
                    MTLSizeMake(256, 1, 1), 256 * sizeof(float));
  }
  [enc endEncoding];
  [cb endCommandBuffer];
  id<MTL4CommandBuffer> list[1] = {cb};
  [queue commit:list count:1];
  sync();
  [alloc reset];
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
    void* p = ::mmap(nullptr, size_t(st.st_size), PROT_READ, MAP_SHARED, fd, 0);
    ::close(fd);
    if (p == MAP_FAILED) throw std::runtime_error("cannot map checkpoint");
    file.data = static_cast<const uint8_t*>(p);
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
    if (trace) std::fprintf(stderr, "[load] %-16s %7.1f ms\n", what, t);
  };
  double tp = now_ms();

  // ---- plans and buffers
  impl_->build_plans(tensors);
  impl_->layout_activations();
  mark("plans", now_ms() - tp);

  auto make_buffer = [&](size_t bytes, const char* label) {
    id<MTLBuffer> buf = [impl_->dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (!buf) throw std::runtime_error(std::string("failed to allocate ") + label);
    buf.label = [NSString stringWithUTF8String:label];
    return buf;
  };
  impl_->kvbuf = make_buffer(size_t(kLayers) * 16 * options.kv_capacity * kHeadDim * 4, "kv");
  impl_->wbuf = make_buffer(size_t(impl_->total_words) * 4, "weights");
  impl_->sbuf = make_buffer(size_t(impl_->total_scales) * 4, "scales");
  impl_->embbuf = make_buffer(size_t(kVocab) * kHidden * 2, "embed");
  impl_->lmbuf = make_buffer(size_t(kSliceRows) * kHidden * 2, "lm_head_slice");
  impl_->actbuf = make_buffer(impl_->act_bytes, "activations");
  impl_->normbuf = make_buffer(size_t(impl_->norm_elems) * 4, "norms");
  impl_->stepbuf = make_buffer(2 * size_t(Impl::kStepRegionBytes), "steps");
  impl_->tokbuf = make_buffer(size_t(impl_->tokbuf_capacity) * kCols * 4, "tokens_in");
  impl_->statebuf = make_buffer(2048, "sampling_state");
  impl_->ubuf = make_buffer(1024 * 1024, "uniforms");
  mark("buffers", now_ms() - tp); tp = now_ms();

  if (!getenv("KITTEN_SKIP_UNPACK")) impl_->unpack_all(tensors, data);
  mark("unpack", now_ms() - tp); tp = now_ms();
  if (!getenv("KITTEN_SKIP_DENSE")) impl_->load_dense(tensors, data);
  mark("dense", now_ms() - tp); tp = now_ms();

  impl_->create_pipelines();
  mark("pipelines", now_ms() - tp); tp = now_ms();
  impl_->write_static_uniforms();
  mark("uniforms", now_ms() - tp); tp = now_ms();
  impl_->create_tables();
  mark("tables", now_ms() - tp);

  impl_->loaded = true;
  impl_->timings.load_ms = now_ms() - t0;
  file.release();
  if (options.verbose) {
    std::fprintf(stderr,
                 "[kitten-lm] %.0f MB ternary (%.1f MB packed + %.1f MB scales), %.1f MB "
                 "lm_head slice, load %.0f ms\n",
                 double(impl_->total_words) * 4.0 / 1e6,
                 double(impl_->total_words) * 4.0 / 1e6,
                 double(impl_->total_scales) * 4.0 / 1e6,
                 double(kSliceRows) * kHidden * 2 / 1e6, impl_->timings.load_ms);
  }
}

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
    while (!transcript.empty() && (transcript.back() == '\n' || transcript.back() == ' ')) {
      transcript.pop_back();
    }
    size_t start = transcript.find_first_not_of(" \t\r\n");
    if (start != std::string::npos) transcript = transcript.substr(start);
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
  uint32_t* st = static_cast<uint32_t*>([impl_->statebuf contents]);
  std::memset(st, 0, 80 * sizeof(uint32_t));
  int32_t last = impl_->segment.empty() ? int32_t(kSpeechStart) : impl_->segment.back();
  uint32_t run = 0;
  for (size_t i = impl_->segment.size(); i-- > 0;) {
    if (impl_->segment[i] != last) break;
    ++run;
  }
  st[0] = uint32_t(last);
  st[1] = run;
  st[2] = 0;
  st[3] = 0;
  st[4] = 63;  // ring position, so the first append lands at slot 0
  st[5] = impl_->settings.seed_hi;
  st[6] = impl_->settings.seed_lo;
  uint32_t* tokens = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.tokens);
  tokens[0] = uint32_t(last);
  impl_->prepare_sampling_uniforms();
}

std::vector<int32_t> TernaryLM::generate(int max_new_tokens) {
  return impl_->generate_impl(max_new_tokens, true);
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

  id<MTL4CommandBuffer> cb = [impl_->dev newCommandBuffer];
  [cb beginCommandBufferWithAllocator:impl_->alloc];
  impl_->enc = [cb computeCommandEncoder];
  impl_->encode_forward_decode();
  [impl_->enc setComputePipelineState:impl_->pipes[Impl::PStepNext]];
  [impl_->enc setArgumentTable:impl_->dec_step_table];
  [impl_->enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
  [impl_->enc endEncoding];
  [cb endCommandBuffer];
  id<MTL4CommandBuffer> list[1] = {cb};
  [impl_->queue commit:list count:1];
  impl_->sync();
  [impl_->alloc reset];
  ++impl_->position;
}

std::vector<int32_t> TernaryLM::Impl::generate_impl(int max_new_tokens, bool stop_on_end) {
  std::vector<int32_t> out;
  if (!prefilled) throw std::runtime_error("prefill a segment before decoding");
  prepare_sampling_uniforms();
  const int batch_max = 256;
  int produced = 0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  uint32_t* tokens =
      reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([actbuf contents]) + act.tokens);
  uint32_t* st = static_cast<uint32_t*>([statebuf contents]);

  while (produced < max_new_tokens) {
    int n = std::min(batch_max, max_new_tokens - produced);
    if (n <= 0) break;
    uint32_t* pre = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>([stepbuf contents]) +
                                               dec_step_region);
    pre[kStepIndex] = 0;
    for (int s = 0; s < n; ++s) {
      pre[kStepPos + s] = uint32_t(position + s);
      pre[kStepCols + s] = 1;
      pre[kStepCount + s] = 1;
      pre[kStepSpeaker + s] = 0;
    }
    const double t0 = now_ms();
    id<MTL4CommandBuffer> cb = [dev newCommandBuffer];
    [cb beginCommandBufferWithAllocator:alloc];
    enc = [cb computeCommandEncoder];
    for (int s = 0; s < n; ++s) {
      const bool last = (s == n - 1) && (produced + n >= max_new_tokens);
      encode_dispatch(PPrep, dec_prep, MTLSizeMake(1, 1, 1), MTLSizeMake(512, 1, 1),
                      32 * sizeof(uint32_t));
      encode_dispatch(PDraw, dec_draw, MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1),
                      128 * sizeof(float), 128 * sizeof(uint32_t));
      encode_forward_decode();
      (void)last;
      [enc setComputePipelineState:pipes[PStepNext]];
      [enc setArgumentTable:dec_step_table];
      [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }
    [enc endEncoding];
    [cb endCommandBuffer];
    id<MTL4CommandBuffer> list[1] = {cb};
    [queue commit:list count:1];
    sync();
    [alloc reset];
    const double elapsed = now_ms() - t0;
    decode_ms += elapsed;
    decode_steps += n;
    position += n;
    produced += n;

    // harvest the tokens this batch produced
    for (int s = 0; s < n; ++s) {
      int index = decode_steps - n + s;
      out.push_back(int32_t(tokens[1 + index]));
    }
    if (stop_on_end && st[kStateStop]) break;
  }
  timings.decode_ms = decode_ms;
  timings.decode_steps = decode_steps;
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

void TernaryLM::set_settings(const DecodeSettings& settings) {
  impl_->settings = settings;
  if (impl_->loaded) impl_->prepare_sampling_uniforms();
}
const DecodeSettings& TernaryLM::settings() const { return impl_->settings; }

std::vector<float> TernaryLM::read_logits() {
  impl_->sync();
  const float* p = reinterpret_cast<const float*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.logits);
  return std::vector<float>(p, p + kSliceRows);
}

std::vector<float> TernaryLM::read_filtered_scores() { return read_logits(); }

std::vector<int32_t> TernaryLM::read_candidates() {
  impl_->sync();
  const uint32_t* p = reinterpret_cast<const uint32_t*>(
      static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.cand_idx);
  int count = std::min(impl_->settings.top_k, kSliceRows);
  std::vector<int32_t> out(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) out[size_t(i)] = int32_t(p[i]);
  return out;
}

int32_t TernaryLM::last_token() {
  impl_->sync();
  const uint32_t* tokens = reinterpret_cast<const uint32_t*>(
      static_cast<uint8_t*>([impl_->actbuf contents]) + impl_->act.tokens);
  return int32_t(tokens[0]);
}

std::vector<float> TernaryLM::read_hidden() {
  impl_->sync();
  const float* p = reinterpret_cast<const float*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  impl_->act.xnc);
  return std::vector<float>(p, p + kHidden);
}

std::vector<float> TernaryLM::read_activation(int which) {
  impl_->sync();
  uint32_t off = which == 0 ? impl_->act.gate : which == 1 ? impl_->act.up
                 : which == 2 ? impl_->act.act : impl_->act.attn;
  const float* p = reinterpret_cast<const float*>(static_cast<uint8_t*>([impl_->actbuf contents]) +
                                                  off);
  int rows = which == 3 ? kHidden : 6144;
  return std::vector<float>(p, p + rows);
}

TernaryLM::Timings TernaryLM::timings() const { return impl_->timings; }
size_t TernaryLM::packed_weight_bytes() const { return size_t(impl_->total_words) * 4; }
size_t TernaryLM::scale_bytes() const { return size_t(impl_->total_scales) * 4; }

Voice load_voice(const std::string& voices_json, const std::string& name) {
  VoiceScanner scanner(voices_json);
  return scanner.voice(name);
}

std::vector<std::string> list_voices(const std::string& voices_json) {
  VoiceScanner scanner(voices_json);
  return scanner.names();
}

}  // namespace kitten
