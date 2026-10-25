#include "../include/realtime_kitten.h"
#include "lm/lm_ternary.h"
#include "vocoder/s3_decoder.h"

#include "minjson.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

double now_ms() {
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}

void set_err(char* buf, size_t cap, const std::string& msg) {
  if (!buf || cap == 0) return;
  std::snprintf(buf, cap, "%s", msg.c_str());
}

// The checkpoint's expression vocabularies, verbatim from the reference
// `text.py` (EXPRESSION_TAGS / VOCAL_EVENT_TAGS). Only these spans are director's
// notes the model was trained to read, so only these may reach it verbatim.
const char* const kExpressionTags[] = {
    "mundane", "nervous", "tender", "angry", "excited",
    "stern", "sad", "contemplative", "surprised", "joyful"};
const char* const kVocalEventTags[] = {
    "pause", "sigh", "gasp", "laugh", "giggle",
    "sob", "scoff", "growl", "um", "gulp"};
constexpr size_t kNumExpressionTags = sizeof(kExpressionTags) / sizeof(kExpressionTags[0]);
constexpr size_t kNumVocalEventTags = sizeof(kVocalEventTags) / sizeof(kVocalEventTags[0]);

struct DecodePreset {
  float temperature = 0.8f;
  float top_p = 0.8f;
  int top_k = 50;
  float min_p = 0.0f;
};

// Everything the checkpoint declares that the engine needs at runtime.
struct EngineConfig {
  std::unordered_map<std::string, DecodePreset> presets;
  std::string default_preset = "stable";
  std::string emotion_control = "{emo: 1}";
};

std::string ascii_lower(const std::string& s) {
  std::string out = s;
  for (char& c : out) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  return out;
}

std::string trim(const std::string& s) {
  const size_t b = s.find_first_not_of(" \t\r\n");
  if (b == std::string::npos) return "";
  return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

bool in_vocabulary(const char* const* table, size_t n, const std::string& lower) {
  for (size_t i = 0; i < n; ++i) {
    if (lower == table[i]) return true;
  }
  return false;
}

bool is_expression_tag(const std::string& lower) {
  return in_vocabulary(kExpressionTags, kNumExpressionTags, lower);
}

bool is_vocal_event_tag(const std::string& lower) {
  return in_vocabulary(kVocalEventTags, kNumVocalEventTags, lower);
}

// `text.py:_protect_tags` + `_TAG_SPAN`/`_EMPHASIS_SPAN`: a vocabulary tag or an
// emphasis span is what drives the `{emo: 1}` conditioning prefix.
bool has_expression_markup(const std::string& s) {
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '[') {
      const size_t close = s.find(']', i + 1);
      if (close != std::string::npos &&
          is_expression_tag(ascii_lower(s.substr(i + 1, close - i - 1)))) {
        return true;
      }
    } else if (s[i] == '<') {
      const size_t close = s.find('>', i + 1);
      if (close != std::string::npos &&
          is_vocal_event_tag(ascii_lower(s.substr(i + 1, close - i - 1)))) {
        return true;
      }
    } else if (s.compare(i, 3, "(((") == 0) {
      const size_t close = s.find("))", i + 3);
      if (close != std::string::npos && close > i + 3 && close - (i + 3) <= 80 &&
          s.find_first_of("()\n", i + 3) >= close) {
        return true;
      }
    }
  }
  return false;
}

// `text.py:_COMMA_COLLISION` (",\s*([,.!?;:])" -> "\1"), the ",\s*,+" -> ", "
// repeat rule and `_DASH_FIX`'s "\s+([,.!?;:])" -> "\1": a rewritten span's comma,
// and any space left before a mark, must not survive.
std::string fix_punctuation_spacing(const std::string& s) {
  const std::string marks = ",.!?;:";
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == ' ' || c == '\t') {
      size_t j = i;
      while (j < s.size() && (s[j] == ' ' || s[j] == '\t')) ++j;
      if (j < s.size() && marks.find(s[j]) != std::string::npos) {
        i = j - 1;  // drop the run; the mark is copied on the next iteration
        continue;
      }
      if (!out.empty()) out.push_back(' ');
      i = j - 1;
      continue;
    }
    if (c == ',') {
      size_t j = i + 1;
      while (j < s.size() && (s[j] == ' ' || s[j] == '\t')) ++j;
      if (j < s.size() && marks.find(s[j]) != std::string::npos) {
        if (s[j] == ',') {
          out += ", ";            // ",," collapses to one comma plus one space
          i = j;
          while (i + 1 < s.size() && (s[i + 1] == ' ' || s[i + 1] == '\t')) ++i;
        } else {
          i = j - 1;              // the trailing mark wins over the comma
        }
        continue;
      }
    }
    out.push_back(c);
  }
  return out;
}

std::string squeeze_spaces(const std::string& s) {
  std::string out;
  out.reserve(s.size());
  bool space = false;
  for (char c : s) {
    if (c == ' ' || c == '\t') {
      space = true;
      continue;
    }
    if (space && !out.empty()) out.push_back(' ');
    space = false;
    out.push_back(c);
  }
  return out;
}

// `text.py:normalize_text` with the tags protected: expression markup that the
// checkpoint was trained to read reaches the model verbatim (it carries *which*
// emotion, while `{emo: 1}` only switches emotion conditioning on), and every
// other bracketed/parenthesised span is rewritten to comma-separated spoken text
// rather than deleted, so "section [3]" still speaks its contents.
std::string normalize_kitten_text(const std::string& raw_in, bool* out_expr) {
  // Pre-clean newlines, em/en dashes, and ellipsis per text.py:100-165
  std::string raw;
  raw.reserve(raw_in.size() + 8);
  for (size_t i = 0; i < raw_in.size();) {
    if (raw_in[i] == '\r' || raw_in[i] == '\n') {
      raw.push_back(' ');
      ++i;
    } else if (raw_in.compare(i, 3, "\xe2\x80\x94") == 0 ||
               raw_in.compare(i, 3, "\xe2\x80\x93") == 0) {
      raw += ", ";
      i += 3;
    } else if (raw_in.compare(i, 3, "\xe2\x80\xa6") == 0) {
      raw += ", ";
      i += 3;
    } else if (raw_in.compare(i, 3, "...") == 0) {
      raw += ", ";
      i += 3;
    } else if (raw_in.compare(i, 2, "--") == 0) {
      raw += ", ";
      i += 2;
    } else {
      raw.push_back(raw_in[i++]);
    }
  }
  if (out_expr) *out_expr = has_expression_markup(raw);
  std::string out;
  out.reserve(raw.size() + 8);
  std::vector<std::pair<size_t, size_t>> protected_spans;  // [begin, end) in `out`
  for (size_t i = 0; i < raw.size();) {
    const char c = raw[i];
    if (c == '[') {
      const size_t close = raw.find(']', i + 1);
      if (close != std::string::npos && close - i <= 400) {
        const std::string inner = raw.substr(i + 1, close - i - 1);
        if (is_expression_tag(ascii_lower(inner))) {
          protected_spans.push_back({out.size(), out.size() + close - i + 1});
          out.append(raw, i, close - i + 1);
        } else {
          out += ", " + trim(inner) + ",";
        }
        i = close + 1;
        continue;
      }
    } else if (c == '<') {
      const size_t close = raw.find('>', i + 1);
      if (close != std::string::npos && close - i <= 64) {
        const std::string inner = raw.substr(i + 1, close - i - 1);
        if (is_vocal_event_tag(ascii_lower(inner))) {
          protected_spans.push_back({out.size(), out.size() + close - i + 1});
          out.append(raw, i, close - i + 1);
        } else {
          out += ", " + trim(inner) + ",";
        }
        i = close + 1;
        continue;
      }
    } else if (c == '(') {
      if (raw.compare(i, 3, "(((") == 0) {
        // Accept both well-formed ))) and LLM 2-paren slip )) as emphasis close
        const size_t close2 = raw.find("))", i + 3);
        if (close2 != std::string::npos && close2 > i + 3 && close2 - (i + 3) <= 80 &&
            raw.find_first_of("()\n", i + 3) >= close2) {
          size_t end_parens = close2 + 2;
          while (end_parens < raw.size() && raw[end_parens] == ')') ++end_parens;
          std::string word = raw.substr(i + 3, close2 - (i + 3));
          size_t span_start = out.size();
          out += "(((" + word + ")))";
          protected_spans.push_back({span_start, out.size()});
          i = end_parens;
          continue;
        }
      } else {
        const size_t close = raw.find(')', i + 1);
        if (close != std::string::npos && close - i <= 400 &&
            raw.find('(', i + 1) >= close) {
          out += ", " + trim(raw.substr(i + 1, close - i - 1)) + ",";
          i = close + 1;
          continue;
        }
      }
    }
    out.push_back(c);
    ++i;
  }

  for (int pass = 0; pass < 4; ++pass) out = fix_punctuation_spacing(out);
  out = squeeze_spaces(out);
  while (!out.empty() && (out.front() == ',' || out.front() == ' ')) out.erase(0, 1);
  while (!out.empty()) {
    const unsigned char c = static_cast<unsigned char>(out.back());
    if (c <= 0x20 || c == ',' || c == ';' || c == ':' || c == '-') {
      out.pop_back();
      continue;
    }
    break;
  }
  if (out.empty()) return "";

  // Recompute protected spans after spacing normalization so capitalization skips tags
  protected_spans.clear();
  for (size_t i = 0; i < out.size(); ++i) {
    if (out[i] == '[') {
      size_t cl = out.find(']', i + 1);
      if (cl != std::string::npos && is_expression_tag(ascii_lower(out.substr(i + 1, cl - i - 1)))) {
        protected_spans.push_back({i, cl + 1});
        i = cl;
      }
    } else if (out[i] == '<') {
      size_t cl = out.find('>', i + 1);
      if (cl != std::string::npos && is_vocal_event_tag(ascii_lower(out.substr(i + 1, cl - i - 1)))) {
        protected_spans.push_back({i, cl + 1});
        i = cl;
      }
    }
  }
  auto in_protected = [&protected_spans](size_t i) {
    for (auto& s : protected_spans) {
      if (i >= s.first && i < s.second) return true;
    }
    return false;
  };
  for (size_t i = 0; i < out.size(); ++i) {
    if (in_protected(i)) continue;
    const unsigned char c = static_cast<unsigned char>(out[i]);
    if (c >= 'a' && c <= 'z') {
      out[i] = char(c - 'a' + 'A');
      break;
    }
    if (c >= 'A' && c <= 'Z') break;
    // UTF-8 Latin-1 lowercase (à, è, é, ì, ò, ù: 0xC3 0xA0..0xBF -> 0xC3 0x80..0x9F)
    if (c == 0xC3 && i + 1 < out.size()) {
      unsigned char c2 = static_cast<unsigned char>(out[i + 1]);
      if (c2 >= 0xA0 && c2 <= 0xBF && c2 != 0xB7) {
        out[i + 1] = char(c2 - 0x20);
        break;
      }
      if (c2 >= 0x80 && c2 <= 0x9F) break;
    }
  }

  // Always terminate even when ending in ))) (matches text.py sentinel-protected behavior)
  const unsigned char last = static_cast<unsigned char>(out.back());
  const bool ends_emphasis = out.size() >= 3 && out.compare(out.size() - 3, 3, ")))") == 0;
  if (ends_emphasis || (last != '.' && last != '!' && last != '?' && last != '"' && last != '\'' && last != ')')) {
    out.push_back('.');
  }
  return out;
}

// `model.py:_chunk_budget` for the segment the engine is handed. Text at or under
// text.py's CHUNK_CHARS is one segment and gets the published generate() budget; a
// longer one is sized from its own length (20 chars/s of speech, 25 tokens/s).
int chunk_token_budget(size_t chars) {
  constexpr int kMaxNewTokens = 1000;
  constexpr size_t kChunkChars = 380;
  constexpr int kMinChunkBudget = 200;
  if (chars <= kChunkChars) return kMaxNewTokens;
  const int expected = int(double(chars) / 20.0 * 25.0 * 1.8);
  return std::max(kMinChunkBudget, std::min(kMaxNewTokens, expected));
}

// config.json: decode_presets, default_preset, generation.emotion_control. The
// hardcoded values are the checkpoint's own, used only when the file cannot be
// read, and said out loud when that happens.
EngineConfig load_engine_config(const std::string& model_dir) {
  EngineConfig cfg;
  cfg.presets["stable"] = DecodePreset{0.8f, 0.8f, 50, 0.0f};
  cfg.presets["expressive"] = DecodePreset{0.9f, 0.9f, 50, 0.0f};
  const std::string path = model_dir + "/config.json";
  std::ifstream file(path);
  if (!file) {
    std::fprintf(stderr, "[rtk] %s not readable; using the checkpoint's published "
                         "decode presets\n", path.c_str());
    return cfg;
  }
  std::string body((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  std::string err;
  auto root = vt::Json::parse(body, err);
  if (!root) {
    std::fprintf(stderr, "[rtk] %s did not parse (%s); using the checkpoint's "
                         "published decode presets\n", path.c_str(), err.c_str());
    return cfg;
  }
  if (auto* presets = root->get("decode_presets").get(); presets && presets->is_obj()) {
    for (auto& kv : presets->obj) {
      if (!kv.second->is_obj()) continue;
      DecodePreset p;
      if (auto v = kv.second->get("temperature")) p.temperature = float(v->num);
      if (auto v = kv.second->get("top_p")) p.top_p = float(v->num);
      if (auto v = kv.second->get("top_k")) p.top_k = int(v->int_value());
      if (auto v = kv.second->get("min_p")) p.min_p = float(v->num);
      cfg.presets[kv.first] = p;
    }
  }
  if (auto v = root->get("default_preset").get(); v && v->is_str()) cfg.default_preset = v->str;
  if (auto gen = root->get("generation").get(); gen && gen->is_obj()) {
    if (auto v = gen->get("emotion_control").get(); v && v->is_str()) cfg.emotion_control = v->str;
  }
  return cfg;
}

}  // namespace

struct rtk_engine {
  rtk_config_t cfg{};
  std::string model_dir;
  std::string assets_dir;
  std::string metallib_path;
  std::string voices_json;
  std::string flow_bin;
  std::string flow_manifest;
  std::string hift_bin;
  std::string hift_manifest;
  std::string active_voice;

  kitten::TernaryLM lm;
  EngineConfig engine_config;
  std::vector<int32_t> emo_tokens;
  std::unique_ptr<vocoder::S3Decoder> s3;
  std::unordered_map<std::string, kitten::Voice> voice_cache;
  bool prefilled_ready = false;
  std::string prefilled_text;
};

extern "C" rtk_config_t rtk_config_default(void) {
  rtk_config_t c{};
  c.model_dir = "/Users/ffrappo/Models/kitten-tts-2-current";
  c.assets_dir = "/Users/ffrappo/works/repos/realtime-kitten/models";
  c.metallib_path = "/Users/ffrappo/works/repos/realtime-kitten/build/kitten_lm.metallib";
  c.default_voice = "Italian";
  c.first_chunk_tokens = 1;
  c.stream_chunk_tokens = 8;
  c.prompt_context_k = 4;
  return c;
}

extern "C" rtk_engine_t* rtk_engine_create(const rtk_config_t* cfg, char* err_buf, size_t err_cap) {
  rtk_config_t c = cfg ? *cfg : rtk_config_default();
  auto* eng = new rtk_engine();
  eng->cfg = c;
  eng->model_dir = c.model_dir ? c.model_dir : "/Users/ffrappo/Models/kitten-tts-2-current";
  eng->assets_dir = c.assets_dir ? c.assets_dir : "/Users/ffrappo/works/repos/realtime-kitten/models";
  eng->metallib_path = c.metallib_path ? c.metallib_path : "/Users/ffrappo/works/repos/realtime-kitten/build/kitten_lm.metallib";
  eng->voices_json = eng->model_dir + "/cpp/student_w4/voices.json";
  eng->flow_bin = eng->assets_dir + "/flow_f16.bin";
  eng->flow_manifest = eng->assets_dir + "/flow_f16.manifest";
  eng->hift_bin = eng->assets_dir + "/hift_f16.bin";
  eng->hift_manifest = eng->assets_dir + "/hift_f16.manifest";

  try {
    kitten::TernaryLM::Options lm_opts;
    lm_opts.metallib = eng->metallib_path;
    lm_opts.exact_prefill = false;
    lm_opts.verbose = false;
    eng->lm.load(eng->model_dir + "/lm/model-ternary.safetensors", lm_opts);
    eng->lm.load_tokenizer(eng->model_dir + "/lm/tokenizer.json");
    eng->engine_config = load_engine_config(eng->model_dir);
    eng->emo_tokens = eng->lm.tokenize(eng->engine_config.emotion_control);

    const char* vname = (c.default_voice && c.default_voice[0]) ? c.default_voice : "Italian";
    if (!rtk_set_voice(eng, vname, err_buf, err_cap)) {
      delete eng;
      return nullptr;
    }
    {
      eng->s3->reset();
      eng->s3->push(std::vector<int>(16, 0));
      eng->s3->push(std::vector<int>(12, 0));
      eng->s3->finish();
      eng->s3->reset();
    }
    return eng;
  } catch (const std::exception& e) {
    set_err(err_buf, err_cap, e.what());
    delete eng;
    return nullptr;
  }
}

extern "C" void rtk_engine_destroy(rtk_engine_t* eng) {
  delete eng;
}

extern "C" bool rtk_set_voice(rtk_engine_t* eng, const char* voice_name, char* err_buf, size_t err_cap) {
  if (!eng || !voice_name || !voice_name[0]) {
    set_err(err_buf, err_cap, "invalid engine or voice_name");
    return false;
  }
  try {
    std::string vn(voice_name);
    if (eng->active_voice == vn && eng->s3) return true;
    auto it = eng->voice_cache.find(vn);
    if (it == eng->voice_cache.end()) {
      it = eng->voice_cache.emplace(vn, kitten::load_voice(eng->voices_json, vn)).first;
    }
    eng->lm.set_voice(it->second);

    if (!eng->s3) {
      vocoder::S3Options s3_opts;
      s3_opts.prompt_tokens = 50;
      s3_opts.context_frames = 6;
      s3_opts.crossfade_samples = 240;
      s3_opts.quant_acts = false;
      s3_opts.dtype = "f16";
      eng->s3.reset(vocoder::S3Decoder::load(
          eng->flow_bin, eng->flow_manifest,
          eng->hift_bin, eng->hift_manifest,
          eng->voices_json, vn, s3_opts));
    } else {
      eng->s3->switch_voice(eng->voices_json, vn);
    }
    eng->active_voice = vn;
    eng->prefilled_ready = false;
    return true;
  } catch (const std::exception& e) {
    set_err(err_buf, err_cap, e.what());
    return false;
  }
}

// The checkpoint's own preset values, never a locally invented pair: text.py models
// expressive delivery on the `expressive` decode preset (0.9 / 0.9 / 50) and plain
// delivery on the checkpoint's declared default preset.
static DecodePreset preset_for(const rtk_engine& eng, bool expressive) {
  auto it = eng.engine_config.presets.find(expressive ? "expressive" : eng.engine_config.default_preset);
  if (it != eng.engine_config.presets.end()) return it->second;
  it = eng.engine_config.presets.find("stable");
  return it != eng.engine_config.presets.end() ? it->second : DecodePreset{};
}

static void apply_preset(rtk_engine* eng, bool expressive) {
  const DecodePreset p = preset_for(*eng, expressive);
  kitten::DecodeSettings ds = eng->lm.settings();
  ds.temperature = p.temperature;
  ds.top_p = p.top_p;
  ds.top_k = p.top_k;
  ds.min_p = p.min_p;
  eng->lm.set_settings(ds);
}

extern "C" bool rtk_prefill_text_Async(rtk_engine_t* eng, const char* text_utf8, bool expressive, char* err_buf, size_t err_cap) {
  if (!eng || !text_utf8) {
    set_err(err_buf, err_cap, "invalid arguments");
    return false;
  }
  try {
    bool expr = false;
    std::string txt = normalize_kitten_text(std::string(text_utf8), &expr);
    if (txt.empty()) return true;
    expr = expr || expressive;
    apply_preset(eng, expr);
    eng->lm.prefill_text(txt, expr ? eng->emo_tokens : std::vector<int32_t>{});
    eng->prefilled_ready = true;
    eng->prefilled_text = txt;
    return true;
  } catch (const std::exception& e) {
    set_err(err_buf, err_cap, e.what());
    return false;
  }
}

extern "C" bool rtk_synthesize_stream(rtk_engine_t* eng, const char* text_utf8,
                                      rtk_pcm_callback_t cb, void* user_data,
                                      rtk_metrics_t* out_metrics,
                                      char* err_buf, size_t err_cap) {
  return rtk_synthesize_stream_ex(eng, text_utf8, false, true, cb, user_data, out_metrics, err_buf, err_cap);
}

extern "C" bool rtk_synthesize_stream_ex(rtk_engine_t* eng, const char* text_utf8,
                                         bool s3_cont, bool s3_flush,
                                         rtk_pcm_callback_t cb, void* user_data,
                                         rtk_metrics_t* out_metrics,
                                         char* err_buf, size_t err_cap) {
  if (!eng || !text_utf8 || !eng->s3) {
    set_err(err_buf, err_cap, "engine not initialized or null text");
    return false;
  }
  try {
    rtk_metrics_t m{};
    m.voice_bake_ms = eng->lm.timings().voice_prefill_ms;
    const double t_start = now_ms();

    bool expr = false;
    std::string txt = normalize_kitten_text(std::string(text_utf8), &expr);
    if (txt.empty()) {
      if (s3_flush && s3_cont) {
        std::vector<float> tail = eng->s3->finish();
        if (!tail.empty() && cb) cb(tail.data(), tail.size(), 0, user_data);
      }
      if (out_metrics) *out_metrics = m;
      return true;
    }

    if (!(eng->prefilled_ready && eng->prefilled_text == txt)) {
      apply_preset(eng, expr);
      eng->lm.prefill_text(txt, expr ? eng->emo_tokens : std::vector<int32_t>{});
      m.text_prefill_ms = eng->lm.timings().text_prefill_ms;
    } else {
      m.text_prefill_ms = 0.0;
    }
    eng->prefilled_ready = false;

    if (!s3_cont) {
      eng->s3->reset();
    }
    const int max_tokens = chunk_token_budget(txt.size());

    int generated = 0;
    int32_t chunk_idx = 0;
    bool ended = false;

    // Stream in 12-token chunks (T_tok = 32 fixed bucket in Flow, frames_in <= 29 in HiFT)
    // so every chunk stays inside the fast pre-compiled fused Metal kernels (~18ms/chunk)
    // with 100% continuous HiFT harmonic phase and overlap crossfade!
    int step_idx = 0;
    while (!ended && generated < max_tokens) {
      const int target_n = (step_idx == 0) ? 16 : 12;
      step_idx++;
      const int step_n = std::min(target_n, max_tokens - generated);
      const double t_lm = now_ms();
      std::vector<int32_t> raw = eng->lm.generate(step_n);
      double lm_dt = now_ms() - t_lm;
      if (step_idx == 1) m.first_token_lm_ms = lm_dt;
      m.total_lm_ms += lm_dt;

      std::vector<int> s3_toks;
      s3_toks.reserve(raw.size());
      for (int32_t id : raw) {
        if (id == kitten::kSpeechEnd || id == kitten::kStop) {
          ended = true;
          break;
        }
        // Every generated codec token reaches the vocoder, exactly as
        // `model.py:_generate_tokens` passes `[t - low for t in generated if
        // low <= t < high]`. Dropping repeated tokens or runs of the silence token
        // here removes held phonemes and laughter that the sampler already placed.
        if (id >= kitten::kAudioBase && id < kitten::kAudioBase + kitten::kAudioCount) {
          s3_toks.push_back(int(id - kitten::kAudioBase));
        }
      }
      generated += int(raw.size());
      if (int(raw.size()) < step_n) ended = true;

      const double t_s3 = now_ms();
      std::vector<float> pcm;
      if (!s3_toks.empty()) {
        pcm = eng->s3->push(s3_toks);
      }
      if ((ended || generated >= max_tokens) && s3_flush) {
        std::vector<float> tail = eng->s3->finish();
        pcm.insert(pcm.end(), tail.begin(), tail.end());
      }
      double s3_dt = now_ms() - t_s3;
      if (pcm.empty()) {
        if (cb && !cb(nullptr, 0, chunk_idx, user_data)) break;
        continue;
      }
      if (chunk_idx == 0) {
        m.first_chunk_s3_ms = s3_dt;
        m.first_pcm_ms = now_ms() - t_start;
      }
      m.total_s3_ms += s3_dt;
      m.total_samples_24k += pcm.size();

      if (cb && !cb(pcm.data(), pcm.size(), chunk_idx++, user_data)) {
        break;
      }
    }

    m.generated_tokens = generated;
    m.total_ms = now_ms() - t_start;
    m.audio_seconds = double(m.total_samples_24k) / 24000.0;
    m.rtf = m.audio_seconds > 1e-6 ? (m.total_ms / 1000.0) / m.audio_seconds : 0.0;
    if (out_metrics) *out_metrics = m;
    return true;
  } catch (const std::exception& e) {
    set_err(err_buf, err_cap, e.what());
    return false;
  }
}
