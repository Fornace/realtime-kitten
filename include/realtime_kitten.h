// realtime-kitten: Native C99 / Metal 4.1 streaming speech synthesis engine for Kitten-TTS 2.
// Combines the 2-bit ternary Qwen3-28L Speech LM (src/lm/) with the fused FP16
// 1-step MeanFlow (student_w4) + HiFT streaming vocoder (src/vocoder/).
#ifndef REALTIME_KITTEN_H
#define REALTIME_KITTEN_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct rtk_engine rtk_engine_t;

typedef struct rtk_config {
  const char* model_dir;        // default: /Users/ffrappo/Models/kitten-tts-2-current
  const char* assets_dir;       // default: /Users/ffrappo/works/repos/realtime-kitten/models
  const char* metallib_path;    // default: /Users/ffrappo/works/repos/realtime-kitten/build/kitten_lm.metallib
  const char* default_voice;    // default: "Italian" (or "Bruno", "Bella", "Kiki", "ItalianGondolier", etc.)
  int32_t first_chunk_tokens;   // default: 1 (40 ms audio, ~7.4 ms S3 decode)
  int32_t stream_chunk_tokens;  // default: 8 (320 ms audio, ~13.5 ms S3 decode)
  int32_t prompt_context_k;     // default: 4 for first chunk, 8 for subsequent chunks
} rtk_config_t;

typedef struct rtk_metrics {
  double voice_bake_ms;
  double text_prefill_ms;
  double first_token_lm_ms;
  double first_chunk_s3_ms;
  double first_pcm_ms;
  double total_lm_ms;
  double total_s3_ms;
  double total_ms;
  double audio_seconds;
  double rtf;
  int32_t generated_tokens;
  size_t total_samples_24k;
} rtk_metrics_t;

// Callback invoked as soon as each 24 kHz mono float32 PCM chunk is decoded.
// Return false to abort synthesis immediately (barge-in / cancellation).
typedef bool (*rtk_pcm_callback_t)(const float* pcm_24k, size_t n_samples, int32_t chunk_index, void* user_data);

rtk_config_t rtk_config_default(void);

rtk_engine_t* rtk_engine_create(const rtk_config_t* cfg, char* err_buf, size_t err_cap);
void rtk_engine_destroy(rtk_engine_t* eng);

// Switch active voice (any of the 115 voices in voices.json, e.g. "Italian",
// "ItalianNonnaKitchen", "ItalianGondolier", "ItalianFashionDesigner",
// "ItalianOperaTenor", "Bruno", "Bella", "Jasper", "Kiki", "French", "German", "Spanish").
// Pre-bakes and caches the 28-layer GPU KV state for the voice.
bool rtk_set_voice(rtk_engine_t* eng, const char* voice_name, char* err_buf, size_t err_cap);

// Incremental LLM token prefill: call while the upstream LLM is still streaming text
// so text tokens are already in the KV cache before the sentence finishes!
bool rtk_prefill_text_Async(rtk_engine_t* eng, const char* text_utf8, bool expressive, char* err_buf, size_t err_cap);

// End-to-end streaming synthesis (supports [joyful], [excited], [sad], [angry],
// [surprised], [tender], [nervous], [stern], [contemplative], [mundane],
// <laugh>, <giggle>, <sigh>, <gasp>, <pause>, <um>, <sob>, and (((emphasis)))).
bool rtk_synthesize_stream(rtk_engine_t* eng, const char* text_utf8,
                           rtk_pcm_callback_t cb, void* user_data,
                           rtk_metrics_t* out_metrics,
                           char* err_buf, size_t err_cap);

// Multi-clause continuation variant: when s3_cont is true, S3Decoder keeps its
// mel history, HiFT harmonic phase accumulator, and 240-sample crossfade tail
// from the previous clause; when s3_flush is false, finish() is deferred so the
// next clause crossfades seamlessly into this clause's tail!
bool rtk_synthesize_stream_ex(rtk_engine_t* eng, const char* text_utf8,
                              bool s3_cont, bool s3_flush,
                              rtk_pcm_callback_t cb, void* user_data,
                              rtk_metrics_t* out_metrics,
                              char* err_buf, size_t err_cap);

#ifdef __cplusplus
}
#endif

#endif // REALTIME_KITTEN_H
