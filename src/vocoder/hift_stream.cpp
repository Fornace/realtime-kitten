// Streaming HiFT vocoder driver: decode a mel chunk and report latency.
//
//   hift_stream <weights.bin> <weights.manifest> <input.bin> <out.f32> [reps]
//
// input.bin layout (float32, little endian):
//   int32 frames, float32 mel[80*frames], float32 phase_rand[9],
//   float32 noise[9*frames*480]
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "hift.h"

template <typename T>
static bool read_vec(std::ifstream& f, std::vector<T>& v) {
  f.read(reinterpret_cast<char*>(v.data()), sizeof(T) * v.size());
  return bool(f);
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr,
                 "usage: %s <weights.bin> <manifest> <input.bin> <out.f32> [reps]\n",
                 argv[0]);
    return 2;
  }
  int reps = argc > 5 ? std::atoi(argv[5]) : 5;
  vocoder::HiFT* h = vocoder::HiFT::load(argv[1], argv[2]);

  std::ifstream in(argv[3], std::ios::binary);
  if (!in) { std::fprintf(stderr, "cannot open %s\n", argv[3]); return 1; }
  int32_t frames = 0;
  in.read(reinterpret_cast<char*>(&frames), sizeof(frames));
  std::vector<float> mel(size_t(80) * frames);
  std::vector<float> phase(9), noise(size_t(9) * frames * 480);
  if (!read_vec(in, mel) || !read_vec(in, phase) || !read_vec(in, noise)) {
    std::fprintf(stderr, "short input\n");
    return 1;
  }

  std::vector<float> wav;
  for (int i = 0; i < 2; ++i) wav = h->decode(mel, frames, phase, noise);  // warm
  std::vector<double> ms;
  for (int i = 0; i < reps; ++i) {
    auto t0 = std::chrono::high_resolution_clock::now();
    wav = h->decode(mel, frames, phase, noise);
    auto t1 = std::chrono::high_resolution_clock::now();
    ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
  }
  std::sort(ms.begin(), ms.end());
  double med = ms[ms.size() / 2];
  double best = ms.front();
  std::printf("frames=%d samples=%zu  median=%.3f ms  best=%.3f ms  "
              "audio=%.1f ms  RTF=%.4f\n",
              frames, wav.size(), med, best, 1000.0 * wav.size() / 24000.0,
              med / (1000.0 * wav.size() / 24000.0));

  std::ofstream out(argv[4], std::ios::binary);
  out.write(reinterpret_cast<const char*>(wav.data()),
            std::streamsize(wav.size() * sizeof(float)));
  return 0;
}
