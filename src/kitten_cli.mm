#include "../include/realtime_kitten.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace {

void write_wav_24k(const std::string& path, const std::vector<float>& pcm) {
  std::ofstream f(path, std::ios::binary);
  auto u16 = [&](uint16_t v) {
    f.put(char(v & 0xFF));
    f.put(char((v >> 8) & 0xFF));
  };
  auto u32 = [&](uint32_t v) {
    for (int i = 0; i < 4; ++i) f.put(char((v >> (i * 8)) & 0xFF));
  };
  const uint32_t n_bytes = uint32_t(pcm.size() * sizeof(int16_t));
  f.write("RIFF", 4);
  u32(36 + n_bytes);
  f.write("WAVEfmt ", 8);
  u32(16);
  u16(1);  // PCM int16
  u16(1);  // mono
  u32(24000);
  u32(48000);
  u16(2);
  u16(16);
  f.write("data", 4);
  u32(n_bytes);
  for (float x : pcm) {
    float c = x < -1.0f ? -1.0f : (x > 1.0f ? 1.0f : x);
    int16_t s = int16_t(c * 32767.0f);
    u16(uint16_t(s));
  }
}

bool collect_cb(const float* pcm, size_t n, int32_t /*chunk_idx*/, void* user) {
  auto* buf = static_cast<std::vector<float>*>(user);
  buf->insert(buf->end(), pcm, pcm + n);
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  std::string voice = "Italian";
  std::string text = "[joyful] Ciao! <laugh> Sono felicissimo di parlarti in tempo reale su Metal.";
  std::string output = "";
  bool overlap_prefill = true;
  int first_tokens = 1;
  int prompt_k = 4;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--voice" && i + 1 < argc) voice = argv[++i];
    else if (a == "--text" && i + 1 < argc) text = argv[++i];
    else if (a == "--output" && i + 1 < argc) output = argv[++i];
    else if (a == "--first-tokens" && i + 1 < argc) first_tokens = std::stoi(argv[++i]);
    else if (a == "--k" && i + 1 < argc) prompt_k = std::stoi(argv[++i]);
    else if (a == "--no-overlap-prefill") overlap_prefill = false;
  }

  rtk_config_t cfg = rtk_config_default();
  cfg.default_voice = voice.c_str();
  cfg.first_chunk_tokens = first_tokens;
  cfg.prompt_context_k = prompt_k;

  char err[512] = {};
  rtk_engine_t* eng = rtk_engine_create(&cfg, err, sizeof(err));
  if (!eng) {
    std::fprintf(stderr, "rtk_engine_create failed: %s\n", err);
    return 1;
  }

  // Warmup pass so Metal pipelines & MLX graph are resident
  {
    std::vector<float> warm_pcm;
    rtk_metrics_t wm{};
    if (overlap_prefill) rtk_prefill_text_Async(eng, text.c_str(), false, err, sizeof(err));
    rtk_synthesize_stream(eng, text.c_str(), collect_cb, &warm_pcm, &wm, err, sizeof(err));
  }

  std::vector<float> audio;
  rtk_metrics_t m{};
  if (overlap_prefill) {
    rtk_prefill_text_Async(eng, text.c_str(), false, err, sizeof(err));
  }
  if (!rtk_synthesize_stream(eng, text.c_str(), collect_cb, &audio, &m, err, sizeof(err))) {
    std::fprintf(stderr, "rtk_synthesize_stream failed: %s\n", err);
    rtk_engine_destroy(eng);
    return 1;
  }

  if (!output.empty()) {
    write_wav_24k(output, audio);
  }

  std::printf(
      "{\"voice\":\"%s\",\"first_pcm_ms\":%.2f,\"first_token_lm_ms\":%.2f,\"first_chunk_s3_ms\":%.2f,"
      "\"text_prefill_ms\":%.2f,\"voice_bake_ms\":%.2f,\"total_ms\":%.2f,\"audio_s\":%.2f,"
      "\"rtf\":%.4f,\"tokens\":%d,\"samples_24k\":%zu}\n",
      voice.c_str(), m.first_pcm_ms, m.first_token_lm_ms, m.first_chunk_s3_ms,
      m.text_prefill_ms, m.voice_bake_ms, m.total_ms, m.audio_seconds,
      m.rtf, m.generated_tokens, m.total_samples_24k);

  rtk_engine_destroy(eng);
  return 0;
}
