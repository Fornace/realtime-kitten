// Full-utterance student_w4 decoder matching kittenml/kittentts2/vocoder.py:_decode_with_student.
//
// Runs the 10-layer bidirectional Conformer + 12-stage MeanFlow UNet (flow.h) and
// the HiFT vocoder (hift.h) once over the complete utterance token sequence with
// all 100 reference voice prompt tokens (4.0 s) and 3 trailing S3GEN_SIL (4299)
// padding tokens, followed by vocoder.py's exact _trim_fade.

#include "s3_decoder.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

#include <mlx/mlx.h>

#include "flow.h"
#include "hift.h"

namespace mx = mlx::core;

namespace vocoder {
namespace {

constexpr int kSamplesPerFrame = 480;
constexpr int kHarm = 9;
constexpr int kS3GenSil = 4299;

using clk = std::chrono::high_resolution_clock;
double ms_between(clk::time_point a, clk::time_point b) {
  return std::chrono::duration<double, std::milli>(b - a).count();
}

struct Rng {
  uint64_t s[4];
  explicit Rng(uint64_t seed) {
    for (int i = 0; i < 4; ++i) {
      seed += 0x9E3779B97F4A7C15ull;
      uint64_t z = seed;
      z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
      z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
      s[i] = z ^ (z >> 31);
    }
  }
  static uint64_t rotl(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }
  uint64_t next() {
    uint64_t r = rotl(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl(s[3], 45);
    return r;
  }
  double uniform() { return (double(next() >> 11) + 0.5) * (1.0 / 9007199254740992.0); }
  float normal() {
    double u1 = uniform(), u2 = uniform();
    return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * M_PI * u2));
  }
};

}  // namespace

struct S3Decoder::Impl {
  std::unique_ptr<Flow> flow;
  std::unique_ptr<HiFT> hift;
  Voice voice;
  S3Options opts;
  std::vector<float> spks;         // cached speaker projection [80]
  std::vector<int> prompt_token;   // first K voice tokens (up to 100 = 4.0s)
  std::vector<float> prompt_feat;  // first 2K frames, frame-major
  Rng rng{1};
  std::vector<float> phase_rand;   // 9 draws per utterance
  S3Timing timing;

  void init_voice() {
    const int have = int(voice.prompt_token.size());
    const int K = std::min(opts.prompt_tokens > 0 ? opts.prompt_tokens : have, have);
    if (voice.prompt_frames < 2 * K)
      throw std::runtime_error("voice prompt_feat too short for K");
    // Match vocoder.py:_decode_with_student: conditioning["prompt_token"][:, :STUDENT_MAX_PROMPT_TOKENS]
    prompt_token.assign(voice.prompt_token.begin(), voice.prompt_token.begin() + K);
    prompt_feat.assign(voice.prompt_feat.begin(),
                       voice.prompt_feat.begin() + size_t(2 * K) * 80);
    spks = flow->speaker(voice.xvec);
    reset_state();
  }

  void reset_state() {
    mx::set_cache_limit(32 * 1024 * 1024);
    phase_rand.resize(kHarm);
    for (int i = 0; i < kHarm; ++i) phase_rand[size_t(i)] = float(rng.uniform());
  }

  mx::array mel_graph(const std::vector<int>& tokens, const float* z) {
    return flow->mel_array(tokens, prompt_token, prompt_feat,
                           2 * int(prompt_token.size()), spks, z, rng.next(), false);
  }

  std::vector<float> mel_of(const std::vector<int>& tokens, const float* z) {
    mx::array m = mel_graph(tokens, z);
    const int frames = m.shape(1);
    mx::array out = mx::contiguous(mx::astype(mx::transpose(m, {0, 2, 1}), mx::float32));
    mx::eval(out);
    return std::vector<float>(out.data<float>(), out.data<float>() + size_t(frames) * 80);
  }

  std::vector<float> push(const std::vector<int>& tokens) {
    if (tokens.empty()) return {};

    // Match vocoder.py:_decode_with_student:
    //   speech_tokens = audio_ids + [S3GEN_SIL] * 3
    std::vector<int> speech_tokens = tokens;
    speech_tokens.push_back(kS3GenSil);
    speech_tokens.push_back(kS3GenSil);
    speech_tokens.push_back(kS3GenSil);

    auto t0 = clk::now();
    mx::array mel = mel_graph(speech_tokens, nullptr);
    if (opts.split_timing) mx::eval(mel);
    auto t1 = clk::now();

    const int frames_in = 2 * int(speech_tokens.size());
    const int L = frames_in * kSamplesPerFrame;
    std::vector<float> noise(size_t(kHarm) * L);
    for (auto& v : noise) v = rng.normal();

    auto t2 = clk::now();
    // fade=true applies the 960-sample leading trim_fade from HiFTGenerator.inference
    std::vector<float> wav = hift->decode_array(mel, frames_in, phase_rand, noise,
                                               true, nullptr);
    auto t3 = clk::now();

    // Match vocoder.py:_trim_fade(wav, 24000):
    //   n_trim = int(sample_rate * 0.12) = 2880 samples (3 S3GEN_SIL tokens)
    //   n_fade = int(sample_rate * 0.04) = 960 samples linear fade-out
    constexpr size_t kTrim = 2880;
    constexpr size_t kFade = 960;
    if (wav.size() > kTrim + kFade) {
      wav.resize(wav.size() - kTrim);
      for (size_t i = 0; i < kFade; ++i) {
        float w = 1.0f - float(i) / float(kFade - 1);
        wav[wav.size() - kFade + i] *= w;
      }
    }

    timing.flow_ms = ms_between(t0, t1);
    timing.hift_ms = ms_between(t2, t3);
    timing.total_ms = ms_between(t0, t3);
    timing.tokens = int(tokens.size());
    timing.samples = wav.size();
    timing.samples_in = size_t(frames_in) * kSamplesPerFrame;
    return wav;
  }

  std::vector<float> finish() {
    timing.tokens = 0;
    timing.samples = 0;
    timing.flow_ms = timing.hift_ms = timing.total_ms = 0.0;
    return {};
  }
};

S3Decoder::S3Decoder() : impl_(new Impl) {}
S3Decoder::~S3Decoder() { delete impl_; }

S3Decoder* S3Decoder::load(const std::string& flow_bin,
                           const std::string& flow_manifest,
                           const std::string& hift_bin,
                           const std::string& hift_manifest,
                           const std::string& voices_json,
                           const std::string& voice, const S3Options& opts) {
  auto* d = new S3Decoder;
  Impl& I = *d->impl_;
  I.opts = opts;
  FlowOptions fo;
  fo.quant_acts = opts.quant_acts;
  fo.dtype = opts.dtype;
  I.flow.reset(Flow::load(flow_bin, flow_manifest, fo));
  I.hift.reset(HiFT::load(hift_bin, hift_manifest, opts.dtype));
  if (I.hift == nullptr) throw std::runtime_error("cannot load HiFT weights");
  I.voice = load_voice(voices_json, voice);
  I.rng = Rng(opts.seed);
  I.init_voice();
  return d;
}

void S3Decoder::switch_voice(const std::string& voices_json, const std::string& voice_name) {
  impl_->voice = load_voice(voices_json, voice_name);
  impl_->init_voice();
}

const Voice& S3Decoder::voice() const { return impl_->voice; }
const std::string& S3Decoder::flow_dtype() const { return impl_->flow->dtype(); }
const std::string& S3Decoder::hift_dtype() const { return impl_->hift->dtype(); }
const S3Options& S3Decoder::options() const { return impl_->opts; }
const S3Timing& S3Decoder::last_timing() const { return impl_->timing; }

void S3Decoder::reset() {
  impl_->reset_state();
}

std::vector<float> S3Decoder::mel(const std::vector<int>& tokens, const float* z) {
  return impl_->mel_of(tokens, z);
}

std::vector<float> S3Decoder::push(const std::vector<int>& tokens) {
  return impl_->push(tokens);
}

std::vector<float> S3Decoder::finish() { return impl_->finish(); }

}  // namespace vocoder
