// HiFT vocoder: mel [80, T] -> 24 kHz waveform.
#pragma once

#include <mlx/mlx.h>

#include <string>
#include <vector>

namespace vocoder {

class HiFT {
 public:
  HiFT();
  ~HiFT();
  HiFT(const HiFT&) = delete;
  HiFT& operator=(const HiFT&) = delete;

  // Loads the flat weight blob + shape manifest written by
  // scripts/export_hift_weights.py.
  // `dtype` overrides the file's stored dtype ("f32" | "f16" | "bf16"); empty
  // keeps whatever the manifest declares.
  static HiFT* load(const std::string& bin, const std::string& manifest,
                    const std::string& dtype = std::string());

  // Weight dtype actually in use ("f32" | "f16" | "bf16").
  const std::string& dtype() const;

  // mel: [80, frames] row-major (channel-major). phase_rand: 9 uniform draws in
  // [0,1) (the source generator's harmonic phases). noise: [9, frames*480]
  // standard normals. Returns frames*480 samples; `fade` applies the 960-sample
  // trim ramp that the reference pipeline applies at the start of a clip.
  //
  // `stream` carries the 9 harmonic phase accumulators between calls so the
  // source (and therefore the waveform) is continuous across chunks. Pass the
  // same vector on every chunk of an utterance; leave null for one-shot use.
  std::vector<float> decode(const std::vector<float>& mel, int frames,
                            const std::vector<float>& phase_rand,
                            const std::vector<float>& noise, bool fade = true,
                            std::vector<float>* stream = nullptr);

  // Same, with the mel already on the GPU (channels-last [1, frames, n_mels],
  // fp32 or fp16). This is what the flow's mel_array() returns, so the mel never
  // leaves the device between the two halves of the decoder.
  std::vector<float> decode_array(const mlx::core::array& mel_cl, int frames,
                                  const std::vector<float>& phase_rand,
                                  const std::vector<float>& noise, bool fade = true,
                                  std::vector<float>* stream = nullptr,
                                  int phase_save_frame = -1);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace vocoder
