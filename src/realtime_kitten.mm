#include "../include/realtime_kitten.h"
#include "lm/lm_ternary.h"
#include "vocoder/s3_decoder.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <regex>
#include <string>
#include <unordered_map>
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

bool has_expression_markup(const std::string& s) {
  if (s.find("(((") != std::string::npos && s.find(")))") != std::string::npos) return true;
  static const char* kTags[] = {
      "[angry]", "[contemplative]", "[excited]", "[joyful]", "[mundane]",
      "[nervous]", "[sad]", "[stern]", "[surprised]", "[tender]",
      "<gasp>", "<giggle>", "<growl>", "<gulp>", "<laugh>",
      "<pause>", "<scoff>", "<sigh>", "<sob>", "<um>"
  };
  std::string low = s;
  for (char& c : low) {
    if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
  }
  for (const char* tag : kTags) {
    if (low.find(tag) != std::string::npos) return true;
  }
  return false;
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
    lm_opts.exact_prefill = true;
    lm_opts.verbose = false;
    eng->lm.load(eng->model_dir + "/lm/model-ternary.safetensors", lm_opts);
    eng->lm.load_tokenizer(eng->model_dir + "/lm/tokenizer.json");
    eng->emo_tokens = eng->lm.tokenize("{emo: 1}");

    const char* vname = (c.default_voice && c.default_voice[0]) ? c.default_voice : "Italian";
    if (!rtk_set_voice(eng, vname, err_buf, err_cap)) {
      delete eng;
      return nullptr;
    }
    // Pre-warm both fixed Flow/HiFT bucket sizes (first_chunk and T_tok=64 stream chunk)
    // at engine creation so zero Metal shaders are ever compiled during live speech!
    {
      eng->s3->reset();
      const int fn = eng->cfg.first_chunk_tokens > 0 ? eng->cfg.first_chunk_tokens : 1;
      eng->s3->push(std::vector<int>(size_t(fn), 0));
      eng->s3->push(std::vector<int>(6, 0));
      eng->s3->push(std::vector<int>(8, 0));
      eng->s3->push(std::vector<int>(14, 0));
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
      s3_opts.prompt_tokens = eng->cfg.prompt_context_k > 0 ? eng->cfg.prompt_context_k : 16;
      s3_opts.context_frames = 10;
      s3_opts.crossfade_samples = 480;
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

static std::string normalize_kitten_text(const std::string& raw, bool* out_expr) {
  if (out_expr) *out_expr = has_expression_markup(raw);
  auto is_known_emotion = [](const std::string& low) {
    static const char* kEmotion[] = {
        "angry", "contemplative", "excited", "joyful", "mundane",
        "nervous", "sad", "stern", "surprised", "tender"
    };
    for (const char* t : kEmotion) {
      if (low == t) return true;
    }
    return false;
  };
  std::string cleaned;
  cleaned.reserve(raw.size() + 4);
  for (size_t i = 0; i < raw.size();) {
    if (raw[i] == '[') {
      size_t close = raw.find(']', i + 1);
      if (close != std::string::npos && close - i <= 32) {
        std::string inner = raw.substr(i + 1, close - i - 1);
        std::string low = inner;
        for (char& c : low) {
          if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
        }
        if (is_known_emotion(low)) {
          cleaned += "[" + low + "]";
          if (close + 1 < raw.size() && raw[close + 1] != ' ') cleaned.push_back(' ');
        } else if (!inner.empty()) {
          cleaned += ", " + inner + ",";
        }
        i = close + 1;
        continue;
      }
    }
    cleaned.push_back(raw[i++]);
  }
  while (!cleaned.empty()) {
    unsigned char c = static_cast<unsigned char>(cleaned.back());
    if (c <= 0x20 || c == ',' || c == ';' || c == ':' || c == '-') {
      cleaned.pop_back();
      continue;
    }
    break;
  }
  int alpha_count = 0;
  for (unsigned char c : cleaned) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0xC0) alpha_count++;
  }
  if (alpha_count < 2) return "";
  unsigned char last = static_cast<unsigned char>(cleaned.back());
  if (last != '.' && last != '!' && last != '?' && last != '"' && last != '\'' && last != ')') {
    cleaned.push_back('.');
  }
  return cleaned;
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
    kitten::DecodeSettings ds = eng->lm.settings();
    ds.temperature = expr ? 0.9f : 0.8f;
    ds.top_p = expr ? 0.9f : 0.8f;
    eng->lm.set_settings(ds);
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
      if (out_metrics) *out_metrics = m;
      return true;
    }

    if (!(eng->prefilled_ready && eng->prefilled_text == txt)) {
      kitten::DecodeSettings ds = eng->lm.settings();
      ds.temperature = expr ? 0.9f : 0.8f;
      ds.top_p = expr ? 0.9f : 0.8f;
      eng->lm.set_settings(ds);
      eng->lm.prefill_text(txt, expr ? eng->emo_tokens : std::vector<int32_t>{});
      m.text_prefill_ms = eng->lm.timings().text_prefill_ms;
    } else {
      m.text_prefill_ms = 0.0;
    }
    eng->prefilled_ready = false;

    eng->s3->reset();
    const int first_n = eng->cfg.first_chunk_tokens > 0 ? eng->cfg.first_chunk_tokens : 1;
    const int stream_n = eng->cfg.stream_chunk_tokens > 0 ? eng->cfg.stream_chunk_tokens : 8;
    const int max_tokens = std::max(64, std::min(750, int(txt.size() * 2 + 40)));

    int generated = 0;
    int32_t chunk_idx = 0;
    bool ended = false;

    // 1. First chunk for audio onset
    const double t_lm0 = now_ms();
    std::vector<int32_t> raw_first;
    if (first_n == 1) {
      raw_first.push_back(eng->lm.sample_first_token());
    } else {
      raw_first = eng->lm.generate(first_n);
    }
    m.first_token_lm_ms = now_ms() - t_lm0;
    m.total_lm_ms += m.first_token_lm_ms;

    std::vector<int> s3_first;
    for (int32_t id : raw_first) {
      if (id == kitten::kSpeechEnd || id == kitten::kStop) {
        ended = true;
        break;
      }
      if (id >= kitten::kAudioBase && id < kitten::kAudioBase + kitten::kAudioCount) {
        s3_first.push_back(int(id - kitten::kAudioBase));
      }
    }
    generated += int(s3_first.size());
    if (int(raw_first.size()) < first_n) ended = true;

    if (!s3_first.empty()) {
      const double t_s3_0 = now_ms();
      std::vector<float> pcm0 = eng->s3->push(s3_first);
      m.first_chunk_s3_ms = now_ms() - t_s3_0;
      m.total_s3_ms += m.first_chunk_s3_ms;
      m.first_pcm_ms = now_ms() - t_start;
      m.total_samples_24k += pcm0.size();
      if (cb && !pcm0.empty()) {
        if (!cb(pcm0.data(), pcm0.size(), chunk_idx++, user_data)) {
          if (out_metrics) *out_metrics = m;
          return true;
        }
      }
    }

    // 2. Progressive streaming chunks (1 -> 2 -> 4 -> 12 tokens) to prevent any playback underrun
    // while giving Conformer + MeanFlow wide 480ms windows after audio onset!
    int stage = 0;
    while (!ended && generated < max_tokens) {
      const int target_n = (stage == 0) ? 6 : ((stage == 1) ? 8 : std::max(stream_n, 14));
      stage++;
      const int step_n = std::min(target_n, max_tokens - generated);
      const double t_lm = now_ms();
      std::vector<int32_t> raw = eng->lm.generate(step_n);
      m.total_lm_ms += (now_ms() - t_lm);

      std::vector<int> s3_toks;
      for (int32_t id : raw) {
        if (id == kitten::kSpeechEnd || id == kitten::kStop) {
          ended = true;
          break;
        }
        if (id >= kitten::kAudioBase && id < kitten::kAudioBase + kitten::kAudioCount) {
          s3_toks.push_back(int(id - kitten::kAudioBase));
        }
      }
      generated += int(s3_toks.size());
      if (int(raw.size()) < step_n) ended = true;
      if (s3_toks.empty()) break;

      const double t_s3 = now_ms();
      std::vector<float> pcm = eng->s3->push(s3_toks);
      m.total_s3_ms += (now_ms() - t_s3);
      m.total_samples_24k += pcm.size();
      if (cb && !pcm.empty()) {
        if (!cb(pcm.data(), pcm.size(), chunk_idx++, user_data)) {
          break;
        }
      }
    }

    // 3. Flush crossfade tail
    const double t_fin = now_ms();
    std::vector<float> tail = eng->s3->finish();
    m.total_s3_ms += (now_ms() - t_fin);
    m.total_samples_24k += tail.size();
    if (cb && !tail.empty()) {
      cb(tail.data(), tail.size(), chunk_idx++, user_data);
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
