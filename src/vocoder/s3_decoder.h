// Streaming student_w4 decoder: audio tokens -> 24 kHz float32 PCM.
//
// Chains the MeanFlow (flow.h) and the HiFT vocoder (hift.h) for one voice:
//
//     tokens + voice prompt -> flow -> mel -> HiFT -> PCM
//
// Per-voice setup is cached (x-vector normalisation + speaker projection), and
// only the last K prompt tokens (with their 2K mel frames) are fed to the flow,
// which is what bounds the flow's sequence length for a streaming micro-chunk.
//
// Streaming: consecutive chunks share mel left context and a 480-sample
// (one mel frame) overlap that is cross-faded, and the vocoder's harmonic phase
// accumulator is carried across chunks, so nothing restarts mid-utterance.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "voices.h"

namespace vocoder {

struct S3Options {
  // Voice prompt tokens kept in front of the generated ones. 2 mel frames per
  // token; the reference prompt has 100 tokens, only the tail matters for a
  // streaming chunk.
  int prompt_tokens = 8;
  // Mel frames of pure left context for the vocoder's conv receptive field.
  int context_frames = 2;
  // Overlap-fade length in samples (480 = one mel frame at 24 kHz).
  int crossfade_samples = 480;
  // Noise seed; the meanflow step is stochastic, so this fixes the sample.
  uint64_t seed = 1;
  // Reproduce the BitNet 8-bit activation quantisers (see README).
  bool quant_acts = false;
  // Weight compute dtype override ("f32" | "f16" | "bf16"); empty = file dtype.
  std::string dtype;
  // Force the flow's mel to complete before the vocoder starts, so the two
  // halves can be timed separately. Off by default: the mel stays on the GPU
  // and the vocoder consumes it in the same graph, which is both faster and how
  // the streaming path runs. `last_timing().flow_ms` is the flow's submit time
  // in that mode.
  bool split_timing = false;
};

struct S3Timing {
  double flow_ms = 0.0;
  double hift_ms = 0.0;
  double total_ms = 0.0;
  int tokens = 0;
  size_t samples = 0;
  size_t samples_in = 0;  // samples the vocoder produced for the chunk
};

class S3Decoder {
 public:
  ~S3Decoder();
  S3Decoder(const S3Decoder&) = delete;
  S3Decoder& operator=(const S3Decoder&) = delete;

  static S3Decoder* load(const std::string& flow_bin,
                         const std::string& flow_manifest,
                         const std::string& hift_bin,
                         const std::string& hift_manifest,
                         const std::string& voices_json,
                         const std::string& voice,
                         const S3Options& opts = S3Options{});

  void switch_voice(const std::string& voices_json, const std::string& voice);
  const Voice& voice() const;
  const S3Options& options() const;
  // Weight dtype actually in use for each half ("f32" | "f16" | "bf16").
  const std::string& flow_dtype() const;
  const std::string& hift_dtype() const;

  // Flow only: tokens -> mel [n_mels, 2*tokens] channel-major. `z` may be null.
  std::vector<float> mel(const std::vector<int>& tokens, const float* z);

  // One streaming chunk. Returns the samples that became final with this chunk;
  // `crossfade_samples` are held back to blend with the next chunk.
  std::vector<float> push(const std::vector<int>& tokens);

  // Flush the held-back tail at the end of an utterance.
  std::vector<float> finish();

  // Start a new utterance: clears vocoder phase, mel history and the tail.
  void reset();

  const S3Timing& last_timing() const;

 private:
  S3Decoder();
  struct Impl;
  Impl* impl_;
};

}  // namespace vocoder
