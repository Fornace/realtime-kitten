// End-to-end streaming decode: voice + audio tokens -> 24 kHz float32 PCM.
//
//   s3_decode <flow.bin> <flow.manifest> <hift.bin> <hift.manifest> <voices.json>
//             <voice> [options]
//
// Options:
//   --tokens 1,2,3     generated token ids for one chunk (0..6560)
//   --ref N            stream the voice's reference utterance (first N tokens)
//   --K 8              prompt tokens kept from the voice prompt (2 frames each)
//   --chunk 8          tokens per streaming chunk
//   --ctx 2            mel frames of vocoder left context
//   --out f.f32        write the waveform (raw float32, mono, 24 kHz)
//   --mel f.f32        write the flow's mel for the chunk (80 x frames)
//   --z f.f32          use this initial flow noise ([80, 2*(K+n)], channel-major)
//   --reps 20          repeats for the warm single-chunk measurement
//   --split            force the flow's mel to complete before the vocoder, so
//                      the flow/hift split is measured with a real barrier
//   --q8               enable the BitNet activation quantisers
//   --dtype f16|bf16   override the weight compute dtype
//   --seed N           noise seed
//   --list             list voice names and exit
//
// Reports, per chunk, the flow and vocoder latency separately, the first-chunk
// (time-to-first-audio) latency, and the streamed RTF.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "s3_decoder.h"
#include "voices.h"

using clk = std::chrono::high_resolution_clock;

static double ms_since(clk::time_point a) {
  return std::chrono::duration<double, std::milli>(clk::now() - a).count();
}
static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
static double best(const std::vector<double>& v) {
  return v.empty() ? 0.0 : *std::min_element(v.begin(), v.end());
}
static std::vector<int> parse_ids(const char* s) {
  std::vector<int> out;
  const char* p = s;
  while (*p) {
    char* stop = nullptr;
    long v = std::strtol(p, &stop, 10);
    if (stop == p) break;
    out.push_back(int(v));
    p = stop;
    while (*p == ',' || *p == ' ') ++p;
  }
  return out;
}
static std::vector<float> read_f32(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  size_t n = size_t(f.tellg()) / 4;
  f.seekg(0);
  std::vector<float> v(n);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * 4));
  return v;
}
static void write_f32(const std::string& path, const std::vector<float>& v) {
  std::ofstream f(path, std::ios::binary);
  f.write(reinterpret_cast<const char*>(v.data()),
          std::streamsize(v.size() * sizeof(float)));
}

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr,
                 "usage: %s <flow.bin> <flow.manifest> <hift.bin> <hift.manifest>\n"
                 "          <voices.json> <voice> [--tokens 1,2] [--ref N] [--K 8]\n"
                 "          [--chunk 8] [--ctx 2] [--out f.f32] [--mel f.f32]\n"
                 "          [--z f.f32] [--reps 20] [--q8] [--dtype f16] [--seed N]\n"
                 "          [--list]\n",
                 argv[0]);
    return 2;
  }
  const std::string flow_bin = argv[1], flow_man = argv[2], hift_bin = argv[3],
                    hift_man = argv[4], voices = argv[5], voice = argv[6];

  std::vector<int> tokens;
  bool have_tokens = false, do_ref = false;
  int ref_limit = -1, reps = 20, chunk_tokens = 8;
  std::string out_path, mel_path, z_path;
  vocoder::S3Options opts;

  for (int i = 7; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> const char* {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--tokens") {
      tokens = parse_ids(val());
      have_tokens = true;
    } else if (a == "--ref") {
      do_ref = true;
      ref_limit = std::atoi(val());
    } else if (a == "--K") {
      opts.prompt_tokens = std::atoi(val());
    } else if (a == "--chunk") {
      chunk_tokens = std::atoi(val());
    } else if (a == "--ctx") {
      opts.context_frames = std::atoi(val());
    } else if (a == "--out") {
      out_path = val();
    } else if (a == "--mel") {
      mel_path = val();
    } else if (a == "--z") {
      z_path = val();
    } else if (a == "--split") {
      opts.split_timing = true;
    } else if (a == "--reps") {
      reps = std::atoi(val());
    } else if (a == "--seed") {
      opts.seed = std::strtoull(val(), nullptr, 10);
    } else if (a == "--q8") {
      opts.quant_acts = true;
    } else if (a == "--dtype") {
      opts.dtype = val();
    } else if (a == "--list") {
      for (auto& n : vocoder::list_voices(voices)) std::printf("%s\n", n.c_str());
      return 0;
    } else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  if (chunk_tokens <= 0) chunk_tokens = 8;

  vocoder::S3Decoder* dec = vocoder::S3Decoder::load(
      flow_bin, flow_man, hift_bin, hift_man, voices, voice, opts);
  std::printf("voice %s  K=%d ctx=%d chunk=%d  flow %s  hift %s  q8=%d\n",
              voice.c_str(), opts.prompt_tokens, opts.context_frames, chunk_tokens,
              dec->flow_dtype().c_str(), dec->hift_dtype().c_str(),
              int(opts.quant_acts));

  // ---- single chunk: warm latency + optional mel dump
  if (have_tokens) {
    const int n = int(tokens.size());
    std::vector<double> flow_ms, hift_ms, total_ms;
    std::vector<float> pcm;
    for (int r = 0; r < reps + 2; ++r) {
      dec->reset();
      auto t0 = clk::now();
      pcm = dec->push(tokens);
      double total = ms_since(t0);
      if (r >= 2) {
        flow_ms.push_back(dec->last_timing().flow_ms);
        hift_ms.push_back(dec->last_timing().hift_ms);
        total_ms.push_back(total);
      }
      if (r == reps + 1) {
        const double held = double(pcm.size() + opts.crossfade_samples);
        std::printf("chunk flow %.2f (best %.2f) ms  hift %.2f (best %.2f) ms  "
                    "total %.2f (best %.2f) ms  "
                    "(%d tokens -> %zu samples = %.1f ms audio, RTF %.3f best %.3f)\n",
                    median(flow_ms), best(flow_ms), median(hift_ms), best(hift_ms),
                    median(total_ms), best(total_ms), n, pcm.size(), held / 24.0,
                    median(total_ms) / (held / 24.0), best(total_ms) / (held / 24.0));
      }
    }
    if (!mel_path.empty()) {
      dec->reset();
      std::vector<float> z;
      const float* zp = nullptr;
      if (!z_path.empty()) {
        z = read_f32(z_path);
        zp = z.data();
      }
      std::vector<float> mel = dec->mel(tokens, zp);
      write_f32(mel_path, mel);
      std::printf("mel %zu frames x 80 -> %s\n", mel.size() / 80, mel_path.c_str());
    }
    if (!out_path.empty()) {
      write_f32(out_path, pcm);
      std::printf("wrote %zu samples to %s\n", pcm.size(), out_path.c_str());
    }
    return 0;
  }

  // ---- full utterance streaming
  std::vector<int> all = dec->voice().reference_tokens;
  if (do_ref && ref_limit > 0 && int(all.size()) > ref_limit) all.resize(ref_limit);
  if (all.empty()) {
    std::fprintf(stderr, "voice has no reference tokens; pass --tokens\n");
    return 1;
  }
  // Warm pass: same chunk shapes, so Metal shader compilation is not counted in
  // the measured latencies (a real stream pays it once at start-up).
  for (int warm = 0; warm < 2; ++warm) {
    dec->reset();
    for (size_t off = 0; off < all.size(); off += size_t(chunk_tokens))
      dec->push(std::vector<int>(
          all.begin() + std::ptrdiff_t(off),
          all.begin() + std::ptrdiff_t(
              std::min(all.size(), off + size_t(chunk_tokens)))));
    dec->finish();
  }

  std::vector<float> pcm;
  std::vector<double> follow_ms, first_total;
  double first_flow = 0, first_hift = 0;
  int n_chunks = 0;
  dec->reset();
  for (size_t off = 0; off < all.size(); off += size_t(chunk_tokens)) {
    std::vector<int> part(
        all.begin() + std::ptrdiff_t(off),
        all.begin() + std::ptrdiff_t(std::min(all.size(), off + size_t(chunk_tokens))));
    auto t0 = clk::now();
    std::vector<float> out = dec->push(part);
    double total = ms_since(t0);
    auto tm = dec->last_timing();
    if (n_chunks == 0) {
      first_total.push_back(total);
      first_flow = tm.flow_ms;
      first_hift = tm.hift_ms;
    } else {
      follow_ms.push_back(total);
    }
    pcm.insert(pcm.end(), out.begin(), out.end());
    ++n_chunks;
  }
  auto tf = clk::now();
  std::vector<float> tail = dec->finish();
  double flush_ms = ms_since(tf);
  pcm.insert(pcm.end(), tail.begin(), tail.end());

  const double audio_ms = 1000.0 * double(pcm.size()) / 24000.0;
  const double hold_ms = 1000.0 * double(chunk_tokens) * 2 * 480 / 24000.0;
  std::printf("stream: %zu tokens, %d chunks -> %zu samples (%.1f ms audio)\n",
              all.size(), n_chunks, pcm.size(), audio_ms);
  std::printf("  first chunk: flow %.2f + hift %.2f = %.2f ms\n", first_flow,
              first_hift, first_total.empty() ? 0.0 : first_total.front());
  std::printf("  later chunks: median %.2f ms  best %.2f  worst %.2f  "
              "(%.0f ms audio each, RTF %.3f)\n",
              median(follow_ms), follow_ms.empty() ? 0.0 : *std::min_element(
                                    follow_ms.begin(), follow_ms.end()),
              follow_ms.empty() ? 0.0 : *std::max_element(follow_ms.begin(),
                                                          follow_ms.end()),
              hold_ms, median(follow_ms) / std::max(hold_ms, 1e-9));
  std::printf("  tail flush %.2f ms (>0 keeps the overlap samples)\n", flush_ms);
  if (!out_path.empty()) {
    write_f32(out_path, pcm);
    std::printf("wrote %zu samples to %s\n", pcm.size(), out_path.c_str());
  }
  return 0;
}
