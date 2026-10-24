// KittenTTS 2 speech language model: Qwen3-28L over 2-bit ternary weights, Metal 4.1.
//
// The published checkpoint stores every linear layer as 128-wide ternary groups
// (five base-3 trits per byte, one bf16 scale per group). This engine keeps that
// information as 2-bit trits in a k-blocked tile layout plus fp32 scales, slices the
// tied lm_head down to the 6,572 speech/control rows the model can actually emit, and
// prebakes the voice prompt's KV cache once per voice so synthesizing only prefills
// the short text suffix.
//
// Activations are fp32 throughout: this checkpoint's residual stream reaches ~6.6e5,
// outside fp16 range, which is why the published MLX backend runs bf16.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace kitten {

inline constexpr int kHidden = 2048;
inline constexpr int kLayers = 28;
inline constexpr int kHeads = 16;
inline constexpr int kKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kCols = 16;         // padded columns of every 2-D activation tile
inline constexpr int kVocab = 158241;
inline constexpr int kSliceStart = 151669;
inline constexpr int kSliceRows = 6572;

// token_map from the checkpoint's config.json
enum Token : int32_t {
  kSpeechStart = 151669,
  kSpeechEnd = 151670,
  kTextStart = 151671,
  kTextEnd = 151672,
  kStart = 151673,
  kStop = 151674,
  kAudioBase = 151675,
  kAudioCount = 6561,
  kFinalSeg = 158236,
  kRefSpeechStart = 158237,
  kRefSpeechEnd = 158238,
  kRefTextStart = 158239,
  kRefTextEnd = 158240,
};

// Decode-time sampling, matching the published presets and processor order:
// token-run penalty -> repetition penalty -> temperature -> top_k -> top_p -> min_p.
struct DecodeSettings {
  float temperature = 0.8f;
  float top_p = 0.8f;
  float min_p = 0.0f;
  int top_k = 50;  // <= 128: the draw path sorts a padded 128-entry list
  float repetition_penalty = 1.1f;
  int repetition_window = 50;
  float token_run_penalty = 1.3f;
  int token_run_grace = 10;
  uint32_t seed_lo = 0x9E3779B9u;
  uint32_t seed_hi = 0x243F6A88u;
};

// One entry of voices.json. `speaker` is the checkpoint's spk_proj + LayerNorm output
// already applied (2048 values), so nothing is projected at runtime.
struct Voice {
  std::string name;
  std::string transcript;
  std::vector<int32_t> reference_tokens;
  std::vector<float> speaker;
};

Voice load_voice(const std::string& voices_json, const std::string& name);
std::vector<std::string> list_voices(const std::string& voices_json);

class TernaryLM {
 public:
  struct Options {
    int kv_capacity = 2048;      // KV rows per layer and head
    bool exact_prefill = false;  // fp32 prefill accumulation instead of fp16 pairs
    bool verbose = false;
    std::string metallib;        // precompiled .metallib, or a .metal source to compile
  };
  struct Timings;


  TernaryLM();
  ~TernaryLM();
  TernaryLM(const TernaryLM&) = delete;
  TernaryLM& operator=(const TernaryLM&) = delete;

  void load(const std::string& checkpoint_path);
  void load(const std::string& checkpoint_path, const Options& options);
  void load_tokenizer(const std::string& tokenizer_json);
  bool has_tokenizer() const;
  std::vector<int32_t> tokenize(const std::string& text) const;

  // Prebakes the voice KV prefix (positions [0, prefix_len())). One-time cost per voice.
  void set_voice(const Voice& voice);
  int prefix_len() const;
  const std::string& voice_name() const;

  // Prompt ids for the current voice plus a target segment, exactly as prefilled.
  std::vector<int32_t> build_prompt(const std::string& text,
                                    const std::vector<int32_t>& emotion_ids = {}) const;

  // Prefills the target segment after the cached voice prefix, computes the first
  // step's logits and leaves the KV position at the first decode slot.
  void prefill_text(const std::string& text, const std::vector<int32_t>& emotion_ids = {});
  // For multi-chunk text: prefill an explicit token list (already tokenized).
  void prefill_ids(const std::vector<int32_t>& segment);

  // GPU-sampled decode; returns the tokens drawn (stops early on <speech_end>/<stop>).
  std::vector<int32_t> generate(int max_new_tokens);
  // Teacher forcing (parity runs): embeds `token`, runs one step, samples nothing.
  void force_step(int32_t token);

  void set_settings(const DecodeSettings& settings);
  const DecodeSettings& settings() const;
  void reset_decode();

  // Parity/debug readback. Each synchronizes with the GPU.
  std::vector<float> read_logits();
  std::vector<float> read_filtered_scores();
  std::vector<int32_t> read_candidates();
  int32_t last_token();

  // Exact activation readback for element-wise parity checks.
  std::vector<float> read_hidden();       // residual stream, compact column 0
  std::vector<float> read_activation(int which);  // 0 gate, 1 up, 2 act, 3 attn

  Timings timings() const;
  size_t packed_weight_bytes() const;
  size_t scale_bytes() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct TernaryLM::Timings {
  double load_ms = 0.0;
  double voice_prefill_ms = 0.0;
  double text_prefill_ms = 0.0;
  double decode_ms = 0.0;
  int decode_steps = 0;
  double last_decode_ms_per_step() const {
    return decode_steps > 0 ? decode_ms / double(decode_steps) : 0.0;
  }
};

}  // namespace kitten
