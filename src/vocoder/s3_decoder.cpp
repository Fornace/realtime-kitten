// High-fidelity student_w4 decoder (f32 + BitNet w4a8 quant_acts=true, K=100 voice prompt)
// with full-clause streaming (48-token first clause + 64-token continuation clauses,
// 64-token Conformer/UNet left context + 8-token right lookahead, continuous HiFT phase).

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
  std::vector<int> prompt_token;   // first K voice tokens (100 = 4.0s)
  std::vector<float> prompt_feat;  // first 2K frames, frame-major
  Rng rng{1};

  mx::array mel_hist = mx::zeros({1, 0, 80}, mx::float32);
  bool hist_f16 = false;
  int mel_frames = 0;
  std::vector<int> hist_tokens;
  std::vector<int> pending_tokens;
  std::vector<float> z_utt;
  int z_utt_frames = 0;
  std::vector<float> z_voice;
  std::vector<float> noise_hist;
  int noise_hist_samples = 0;
  std::vector<float> phase_acc;
  std::vector<float> phase_rand;
  std::vector<float> tail;
  std::vector<float> fade;
  bool first_chunk = true;
  S3Timing timing;

  void init_voice() {
    const int have = int(voice.prompt_token.size());
    const int K = std::min(opts.prompt_tokens > 0 ? opts.prompt_tokens : have, have);
    if (voice.prompt_frames < 2 * K)
      throw std::runtime_error("voice prompt_feat too short for K");
    // Match vocoder.py:_truncate_prompt: first K tokens and 2*K mel frames
    prompt_token.assign(voice.prompt_token.begin(), voice.prompt_token.begin() + K);
    prompt_feat.assign(voice.prompt_feat.begin(),
                       voice.prompt_feat.begin() + size_t(2 * K) * 80);
    spks = flow->speaker(voice.xvec);
    reset_chunk_state();
    draw_phase_rand();
  }

  void reset_chunk_state() {
    mx::set_cache_limit(32 * 1024 * 1024);
    mel_hist = mx::zeros({1, 0, 80}, hist_f16 ? mx::float16 : mx::float32);
    mel_frames = 0;
    hist_tokens.clear();
    pending_tokens.clear();
    z_utt.clear();
    z_utt_frames = 0;
    z_voice.resize(80 * 200);
    for (float& v : z_voice) v = rng.normal();
    noise_hist.clear();
    noise_hist_samples = 0;
    phase_acc.clear();
    tail.clear();
    first_chunk = true;
  }

  void draw_phase_rand() {
    phase_rand.resize(kHarm);
    for (int i = 0; i < kHarm; ++i) phase_rand[size_t(i)] = float(rng.uniform());
  }

  void ensure_z_utt(int need_frames) {
    if (need_frames <= z_utt_frames) return;
    std::vector<float> next_z(size_t(80) * need_frames);
    for (int c = 0; c < 80; ++c) {
      if (z_utt_frames > 0) {
        std::memcpy(next_z.data() + size_t(c) * need_frames,
                    z_utt.data() + size_t(c) * z_utt_frames,
                    size_t(z_utt_frames) * sizeof(float));
      }
      for (int t = z_utt_frames; t < need_frames; ++t) {
        next_z[size_t(c) * need_frames + t] = rng.normal();
      }
    }
    z_utt = std::move(next_z);
    z_utt_frames = need_frames;
  }

  mx::array mel_graph_with_lookahead(const std::vector<int>& emit_tokens,
                                     const std::vector<int>& look_tokens,
                                     const float* z) {
    const int n_emit = int(emit_tokens.size());
    const int n_look = int(look_tokens.size());
    const int n_total = n_emit + n_look;
    const int cur_tok_offset = int(hist_tokens.size());
    ensure_z_utt(2 * (cur_tok_offset + n_total));

    // Up to 64 tokens (2.56 s) of preceding utterance left context for full Conformer/UNet continuity
    const int L_ctx = first_chunk ? 0 : std::min(64, cur_tok_offset);
    const int start_tok = cur_tok_offset - L_ctx;
    const int K_voice = int(prompt_token.size());

    std::vector<int> all_toks;
    all_toks.reserve(size_t(L_ctx + n_total));
    all_toks.insert(all_toks.end(), hist_tokens.end() - L_ctx, hist_tokens.end());
    all_toks.insert(all_toks.end(), emit_tokens.begin(), emit_tokens.end());
    all_toks.insert(all_toks.end(), look_tokens.begin(), look_tokens.end());

    const int T_all = 2 * (K_voice + L_ctx + n_total);
    std::vector<float> z_chunk;
    const float* z_ptr = z;
    if (!z_ptr) {
      z_chunk.resize(size_t(80) * T_all);
      for (int c = 0; c < 80; ++c) {
        float* dst = z_chunk.data() + size_t(c) * T_all;
        std::memcpy(dst, z_voice.data() + size_t(c) * 200, size_t(2 * K_voice) * sizeof(float));
        std::memcpy(dst + 2 * K_voice,
                    z_utt.data() + size_t(c) * z_utt_frames + 2 * start_tok,
                    size_t(2 * (L_ctx + n_total)) * sizeof(float));
      }
      z_ptr = z_chunk.data();
    }

    mx::array m_all = flow->mel_array(all_toks, prompt_token, prompt_feat,
                                      2 * K_voice, spks, z_ptr, 1, false);
    return mx::slice(m_all, {0, 2 * L_ctx, 0}, {1, 2 * (L_ctx + n_total), 80});
  }

  mx::array mel_graph(const std::vector<int>& tokens, const float* z) {
    return mel_graph_with_lookahead(tokens, {}, z);
  }

  std::vector<float> mel_of(const std::vector<int>& tokens, const float* z) {
    mx::array m = mel_graph(tokens, z);
    const int frames = m.shape(1);
    mx::array out = mx::contiguous(mx::astype(mx::transpose(m, {0, 2, 1}), mx::float32));
    mx::eval(out);
    return std::vector<float>(out.data<float>(), out.data<float>() + size_t(frames) * 80);
  }

  std::vector<float> emit_chunk(const std::vector<int>& emit_toks,
                                const std::vector<int>& look_toks,
                                int hift_look_toks = -1) {
    const int n = int(emit_toks.size());
    const int n_look = int(look_toks.size());
    const int eff_look = (hift_look_toks >= 0) ? std::min(n_look, hift_look_toks) : n_look;
    const int new_frames = 2 * n;
    const int look_frames = 2 * eff_look;
    const int ctx = std::max(6, opts.context_frames);
    const int F = std::max(240, opts.crossfade_samples);

    auto t0 = clk::now();
    mx::array mel_raw = mel_graph_with_lookahead(emit_toks, look_toks, nullptr);
    mx::array mel_emit = (n_look > 0)
                             ? mx::slice(mel_raw, {0, 0, 0}, {1, new_frames, 80})
                             : mel_raw;
    mx::array mel_full = (eff_look < n_look)
                             ? mx::slice(mel_raw, {0, 0, 0}, {1, new_frames + look_frames, 80})
                             : mel_raw;
    if (opts.split_timing) mx::eval(mel_full);
    auto t1 = clk::now();

    const int overlap_frames = first_chunk ? 0 : 1;
    const int keep = std::min(ctx + overlap_frames, mel_frames);
    const int emitted_in = keep + new_frames;
    const int frames_in = emitted_in + look_frames;
    mx::array in = mel_full;
    if (keep > 0) {
      const int have = mel_hist.shape(1);
      mx::array tail_m = mx::slice(mel_hist, {0, have - keep, 0}, {1, have, 80});
      in = mx::concatenate({tail_m, mel_full}, 1);
    }
    int want = 0;
    {
      mx::array cat = (keep > 0)
                          ? mx::slice(in, {0, 0, 0}, {1, emitted_in, 80})
                          : mx::concatenate({mel_hist, mel_emit}, 1);
      const int total = cat.shape(1);
      want = std::min(total, ctx + 1);
      mel_hist = mx::slice(cat, {0, total - want, 0}, {1, total, 80});
    }
    mel_frames += new_frames;

    const int L = frames_in * kSamplesPerFrame;
    const int L_emitted = emitted_in * kSamplesPerFrame;
    const int keep_samples = std::min(keep * kSamplesPerFrame, noise_hist_samples);
    std::vector<float> noise(size_t(kHarm) * L);
    for (int h = 0; h < kHarm; ++h) {
      float* dst = noise.data() + size_t(h) * L;
      if (keep_samples > 0) {
        const float* src = noise_hist.data() + size_t(h) * noise_hist_samples +
                           (noise_hist_samples - keep_samples);
        std::memcpy(dst, src, size_t(keep_samples) * sizeof(float));
      }
      for (int i = keep_samples; i < L; ++i) dst[i] = rng.normal();
    }
    const int save_samples = want * kSamplesPerFrame;
    noise_hist.resize(size_t(kHarm) * save_samples);
    for (int h = 0; h < kHarm; ++h) {
      std::memcpy(noise_hist.data() + size_t(h) * save_samples,
                  noise.data() + size_t(h) * L + (L_emitted - save_samples),
                  size_t(save_samples) * sizeof(float));
    }
    noise_hist_samples = save_samples;

    const int phase_save_frame = emitted_in - want;
    auto t2 = clk::now();
    std::vector<float> wav = hift->decode_array(in, frames_in, phase_rand, noise,
                                               first_chunk, &phase_acc, phase_save_frame);
    auto t3 = clk::now();

    hist_tokens.insert(hist_tokens.end(), emit_toks.begin(), emit_toks.end());

    const size_t emitted_samples = size_t(emitted_in) * kSamplesPerFrame;
    if (wav.size() > emitted_samples) wav.resize(emitted_samples);

    const size_t drop = size_t(keep - overlap_frames) * kSamplesPerFrame +
                        (overlap_frames ? (kSamplesPerFrame - size_t(F)) : 0);
    if (wav.size() <= drop) throw std::runtime_error("shift vocoder output too short");
    std::vector<float> body(wav.begin() + std::ptrdiff_t(drop), wav.end());

    std::vector<float> out;
    if (!first_chunk && overlap_frames == 1 && F > 0) {
      const size_t f = std::min<size_t>(size_t(F), body.size());
      out.reserve(body.size());
      for (size_t i = 0; i < f; ++i) {
        float w = fade[i];
        float prev = i < tail.size() ? tail[i] : 0.0f;
        out.push_back(prev * (1.0f - w) + body[i] * w);
      }
      out.insert(out.end(), body.begin() + std::ptrdiff_t(f), body.end());
    } else {
      out = std::move(body);
    }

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

  // Stream in large 48/64-token prosodic clauses with 8-token right lookahead
  // (1.92 s first audio chunk, 2.56 s continuation chunks, up to 5.44 s Conformer window).
  std::vector<float> push(const std::vector<int>& tokens) {
    if (tokens.empty()) return {};
    pending_tokens.insert(pending_tokens.end(), tokens.begin(), tokens.end());
    constexpr int kLookahead = 8;
    const int kChunkEmit = first_chunk ? 48 : 64;
    if (int(pending_tokens.size()) < kChunkEmit + kLookahead) {
      return {};
    }
    std::vector<float> out;
    while (true) {
      const int emit_n = first_chunk ? 48 : 64;
      if (int(pending_tokens.size()) < emit_n + kLookahead) break;
      std::vector<int> emit_toks(pending_tokens.begin(), pending_tokens.begin() + emit_n);
      std::vector<int> look_toks(pending_tokens.begin() + emit_n,
                                 pending_tokens.begin() + emit_n + kLookahead);
      pending_tokens.erase(pending_tokens.begin(), pending_tokens.begin() + emit_n);
      std::vector<float> chunk_pcm = emit_chunk(emit_toks, look_toks, 2);
      out.insert(out.end(), chunk_pcm.begin(), chunk_pcm.end());
    }
    return out;
  }

  std::vector<float> finish() {
    std::vector<float> out;
    if (!pending_tokens.empty()) {
      std::vector<int> rem = std::move(pending_tokens);
      pending_tokens.clear();
      // Match vocoder.py:decode -> append 3 S3GEN_SIL (4299) tokens at the end of the utterance
      rem.push_back(kS3GenSil);
      rem.push_back(kS3GenSil);
      rem.push_back(kS3GenSil);
      std::vector<float> fin_pcm = emit_chunk(rem, {}, 0);
      out.insert(out.end(), fin_pcm.begin(), fin_pcm.end());
    }
    out.insert(out.end(), tail.begin(), tail.end());
    tail.clear();
    // Apply 8ms cosine fade-out on the very last samples to prevent any trailing click
    const size_t n_fade = std::min<size_t>(192, out.size());
    for (size_t i = 0; i < n_fade; ++i) {
      float w = 0.5f * (1.0f + std::cos(float(M_PI) * float(i) / float(n_fade)));
      out[out.size() - n_fade + i] *= w;
    }
    timing.tokens = 0;
    timing.samples = out.size();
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
  I.hist_f16 = (I.flow->dtype() == "f16");
  const int F = std::max(240, opts.crossfade_samples);
  I.fade.resize(size_t(F));
  for (int i = 0; i < F; ++i)
    I.fade[size_t(i)] = 0.5f - 0.5f * std::cos(float(M_PI) * (float(i) + 0.5f) / float(F));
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
