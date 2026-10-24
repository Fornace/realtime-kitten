// HiFT vocoder: mel [80, T] -> 24 kHz waveform.
#pragma once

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
  static HiFT* load(const std::string& bin, const std::string& manifest);

  // mel: [80, frames] row-major (channel-major). phase_rand: 9 uniform draws in
  // [0,1) (the source generator's harmonic phases). noise: [9, frames*480]
  // standard normals. Returns frames*480 samples; `fade` applies the 960-sample
  // trim ramp that the reference pipeline applies at the start of a clip.
  std::vector<float> decode(const std::vector<float>& mel, int frames,
                            const std::vector<float>& phase_rand,
                            const std::vector<float>& noise, bool fade = true);

 private:
  struct Impl;
  Impl* impl_;
};

}  // namespace vocoder
