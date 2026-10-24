// Streaming student_w4 decoder: flow + HiFT for one voice (see s3_decoder.h).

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

constexpr int kSampleRate = 24000;
constexpr int kSamplesPerFrame = 480;
constexpr int kHarm = 9;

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
  std::vector<int> prompt_token;   // last K voice tokens
  std::vector<float> prompt_feat;  // last 2K frames, frame-major
  Rng rng{1};

  // streaming state
  // The mel history stays on the GPU: only the last (context + overlap) frames
  // are needed, and they are concatenated in front of each chunk's mel inside
  // the vocoder's graph.
  mx::array mel_hist = mx::zeros({1, 0, 80}, mx::float32);
  bool hist_f16 = false;
  int mel_frames = 0;
  std::vector<float> phase_acc;     // HiFT harmonic phase
  std::vector<float> phase_rand;    // 9 draws, fixed per utterance
  std::vector<float> tail;          // held-back overlap samples
  std::vector<float> fade;          // crossfade ramp
  bool first_chunk = true;
  S3Timing timing;

  void init_voice() {
    const int K = opts.prompt_tokens;
    const int have = int(voice.prompt_token.size());
    if (K > have) throw std::runtime_error("prompt_tokens exceeds voice prompt");
    if (voice.prompt_frames < 2 * K)
      throw std::runtime_error("voice prompt_feat too short for K");
    prompt_token.assign(voice.prompt_token.end() - K, voice.prompt_token.end());
    // last 2K frames, frame-major
    const size_t off = size_t(voice.prompt_frames - 2 * K) * 80;
    prompt_feat.assign(voice.prompt_feat.begin() + off,
                       voice.prompt_feat.begin() + off + size_t(2 * K) * 80);
    spks = flow->speaker(voice.xvec);
    reset_chunk_state();
    draw_phase_rand();
  }

  void reset_chunk_state() {
    mel_hist = mx::zeros({1, 0, 80}, hist_f16 ? mx::float16 : mx::float32);
    mel_frames = 0;
    phase_acc.clear();
    tail.clear();
    first_chunk = true;
  }

  void draw_phase_rand() {
    phase_rand.resize(kHarm);
    for (int i = 0; i < kHarm; ++i) phase_rand[size_t(i)] = float(rng.uniform());
  }

  // Mel as a GPU array [1, 2*n, 80]: no host copy, and the graph is not
  // evaluated until the vocoder's own first sync.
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
    if (tokens.empty()) throw std::runtime_error("push: empty token chunk");
    const int n = int(tokens.size());
    const int new_frames = 2 * n;
    const int ctx = opts.context_frames;
    const int F = opts.crossfade_samples;

    auto t0 = clk::now();
    mx::array mel = mel_graph(tokens, nullptr);
    if (opts.split_timing) mx::eval(mel);
    auto t1 = clk::now();

    // Input to the vocoder: `ctx` frames of pure context, plus (from the second
    // chunk on) the previous chunk's last frame, which is re-synthesised inside
    // the new context and cross-faded against the tail we held back.
    const int overlap_frames = first_chunk ? 0 : 1;
    const int keep = std::min(ctx + overlap_frames, mel_frames);
    const int frames_in = keep + new_frames;
    // Concatenation happens on the GPU; the history holds at most `ctx + 1`
    // frames, so nothing grows with the utterance length.
    mx::array in = mel;
    if (keep > 0) {
      const int have = mel_hist.shape(1);
      mx::array tail = mx::slice(mel_hist, {0, have - keep, 0}, {1, have, 80});
      in = mx::concatenate({tail, mel}, 1);
    }
    // keep the last (ctx + 1) frames as the next chunk's context
    {
      mx::array cat = (keep > 0)
                          ? in
                          : mx::concatenate({mel_hist, mel}, 1);
      const int total = cat.shape(1);
      const int want = std::min(total, ctx + 1);
      mel_hist = mx::slice(cat, {0, total - want, 0}, {1, total, 80});
    }
    mel_frames += new_frames;

    // source noise for the vocoder: 9 harmonics over the whole run
    const int L = frames_in * kSamplesPerFrame;
    std::vector<float> noise(size_t(kHarm) * L);
    for (auto& v : noise) v = rng.normal();

    auto t2 = clk::now();
    std::vector<float> wav = hift->decode_array(in, frames_in, phase_rand, noise,
                                               first_chunk, &phase_acc);
    auto t3 = clk::now();
    // The vocoder returns frames_in * 480 samples. Drop the pure context frames
    // (but keep the overlap frame, which is blended against the held-back tail
    // of the previous chunk and then emitted as that frame's audio).
    const size_t drop = size_t(keep - overlap_frames) * kSamplesPerFrame;
    if (wav.size() <= drop) throw std::runtime_error("shift vocoder output too short");
    std::vector<float> body(wav.begin() + std::ptrdiff_t(drop), wav.end());

    std::vector<float> out;
    if (!first_chunk && overlap_frames == 1 && F > 0) {
      const size_t f = std::min<size_t>(size_t(F), body.size());
      out.reserve(body.size());
      // blend the held-back tail with the re-synthesised overlap frame
      for (size_t i = 0; i < f; ++i) {
        float w = fade[i];
        float prev = i < tail.size() ? tail[i] : 0.0f;
        out.push_back(prev * (1.0f - w) + body[i] * w);
      }
      out.insert(out.end(), body.begin() + std::ptrdiff_t(f), body.end());
    } else {
      out = std::move(body);
    }

    // hold back the last F samples for the next chunk's cross-fade
    std::vector<float> hold;
    if (F > 0 && out.size() > size_t(F)) {
      hold.assign(out.end() - F, out.end());
      out.resize(out.size() - F);
    }
    tail = std::move(hold);
    first_chunk = false;

    timing.flow_ms = ms_between(t0, t1);
    timing.hift_ms = ms_between(t2, t3);
    timing.total_ms = ms_between(t0, t3);
    timing.tokens = n;
    timing.samples = out.size();
    timing.samples_in = size_t(frames_in) * kSamplesPerFrame;
    return out;
  }

  std::vector<float> finish() {
    std::vector<float> out = std::move(tail);
    tail.clear();
    timing.tokens = 0;
    timing.samples = out.size();
    timing.flow_ms = timing.hift_ms = timing.total_ms = 0.0;
    return out;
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
  // raised-cosine complementary fade: w + (1-w) = 1 across the overlap
  I.fade.resize(size_t(std::max(1, opts.crossfade_samples)));
  const int F = opts.crossfade_samples;
  for (int i = 0; i < F; ++i)
    I.fade[size_t(i)] = 0.5f - 0.5f * std::cos(float(M_PI) * (float(i) + 0.5f) / float(F));
  I.init_voice();
  return d;
}

const Voice& S3Decoder::voice() const { return impl_->voice; }
const std::string& S3Decoder::flow_dtype() const { return impl_->flow->dtype(); }
const std::string& S3Decoder::hift_dtype() const { return impl_->hift->dtype(); }
const S3Options& S3Decoder::options() const { return impl_->opts; }
const S3Timing& S3Decoder::last_timing() const { return impl_->timing; }

void S3Decoder::reset() {
  impl_->reset_chunk_state();
  impl_->draw_phase_rand();
}

std::vector<float> S3Decoder::mel(const std::vector<int>& tokens, const float* z) {
  return impl_->mel_of(tokens, z);
}

std::vector<float> S3Decoder::push(const std::vector<int>& tokens) {
  return impl_->push(tokens);
}

std::vector<float> S3Decoder::finish() { return impl_->finish(); }

}  // namespace vocoder
