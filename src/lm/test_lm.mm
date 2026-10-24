// Standalone parity + latency harness for the ternary speech LM.
//
//   ./test_lm --parity <goldens>     compare logits/tokens against the MLX reference
//   ./test_lm --bench                measure voice prefill, text prefill, decode
//
// Goldens come from reference_mlx.py: prompt ids, the 6,572-row logit slice at prefill
// and after each of eight teacher-forced tokens, plus the filtered sampling scores.

#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "lm_ternary.h"
#include "minjson.h"

namespace {

const char* kCheckpoint = "/Users/ffrappo/Models/kitten-tts-2-current/lm/model-ternary.safetensors";
const char* kTokenizer = "/Users/ffrappo/Models/kitten-tts-2-current/lm/tokenizer.json";
const char* kVoices = "/Users/ffrappo/Models/kitten-tts-2-current/cpp/student_w4/voices.json";
const char* kGoldens = "/Users/ffrappo/works/artifacts/realtime-kitten/lm-parity";
const char* kMetallib = "kitten_lm.metallib";
const char* kText = "The quick brown fox jumps over the lazy dog.";
const char* kVoice = "Bruno";

std::vector<float> read_f32(const std::string& path, size_t count) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open " + path);
  std::vector<float> out(count);
  f.read(reinterpret_cast<char*>(out.data()), std::streamsize(count * sizeof(float)));
  if (size_t(f.gcount()) != count * sizeof(float)) throw std::runtime_error("short read " + path);
  return out;
}

struct Diff {
  float max_abs = 0.0f;
  float mean_abs = 0.0f;
  float max_rel = 0.0f;
  int argmax_a = 0, argmax_b = 0;
  bool argmax_match = false;
};

Diff compare(const std::vector<float>& a, const std::vector<float>& b) {
  Diff d;
  double sum = 0.0;
  for (size_t i = 0; i < a.size(); ++i) {
    float diff = std::fabs(a[i] - b[i]);
    d.max_abs = std::max(d.max_abs, diff);
    sum += diff;
    float scale = std::fabs(b[i]) > 1e-6f ? std::fabs(b[i]) : 1e-6f;
    d.max_rel = std::max(d.max_rel, diff / scale);
    if (a[i] > a[d.argmax_a]) d.argmax_a = int(i);
    if (b[i] > b[d.argmax_b]) d.argmax_b = int(i);
  }
  d.mean_abs = float(sum / double(a.size()));
  d.argmax_match = d.argmax_a == d.argmax_b;
  return d;
}

struct Golden {
  std::vector<int32_t> prompt_ids;
  std::vector<int32_t> forced;
  std::vector<std::vector<float>> logits;
  std::vector<float> scores_step0;
  int voice_prefix_len = 0;
  std::string text;
};

Golden load_goldens(const std::string& dir, int tag_steps) {
  Golden g;
  std::ifstream meta_file(dir + "/meta.json");
  if (!meta_file) throw std::runtime_error("missing " + dir + "/meta.json");
  std::string meta((std::istreambuf_iterator<char>(meta_file)), std::istreambuf_iterator<char>());
  std::string err;
  auto parsed = vt::Json::parse(meta, err);
  if (!parsed) throw std::runtime_error("meta.json: " + err);
  for (const auto& id : (*parsed)["prompt_ids"].arr) g.prompt_ids.push_back(int32_t(id->int_value()));
  for (const auto& t : (*parsed)["forced_tokens"].arr) {
    g.forced.push_back(int32_t((*t)["vocab"].int_value()));
  }
  g.voice_prefix_len = int((*parsed)["voice_prefix_len"].int_value());
  g.text = (*parsed)["text"].str;
  for (int i = 0; i < tag_steps; ++i) {
    g.logits.push_back(read_f32(dir + "/f32/step" + std::to_string(i) + "_logits.f32",
                                size_t(kitten::kSliceRows)));
  }
  g.scores_step0 = read_f32(dir + "/f32/scores_step0.f32", size_t(kitten::kSliceRows));
  return g;
}

struct Args {
  bool parity = false;
  bool bench = false;
  bool selfcheck = false;
  bool debug = false;
  bool kbench = false;
  bool prebench = false;
  bool exact = false;
  bool verbose = false;
  bool layers = false;
  bool stage = false;
  bool prefill = false;
  std::string stage_dir;
  std::string prefill_dir;
  std::string goldens = kGoldens;
  std::string layer_dir;
};

Args parse_args(int argc, char** argv) {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--parity") args.parity = true;
    else if (a == "--bench") args.bench = true;
    else if (a == "--selfcheck") args.selfcheck = true;
    else if (a == "--debug") args.debug = true;
    else if (a == "--kbench") args.kbench = true;
    else if (a == "--prebench") args.prebench = true;
    else if (a == "--exact") args.exact = true;
    else if (a == "--verbose") args.verbose = true;
    else if (a == "--goldens" && i + 1 < argc) args.goldens = argv[++i];
    else if (a == "--layers" && i + 1 < argc) { args.layers = true; args.layer_dir = argv[++i]; }
    else if (a == "--stage" && i + 1 < argc) { args.stage = true; args.stage_dir = argv[++i]; }
    else if (a == "--prefill" && i + 1 < argc) { args.prefill = true; args.prefill_dir = argv[++i]; }
    else if (a == "--help") {
      std::printf("usage: test_lm [--parity] [--bench] [--selfcheck] [--debug] [--exact]\n"
                  "               [--verbose] [--goldens DIR] [--layers DIR]\n");
      std::exit(0);
    }
  }
  if (!args.parity && !args.bench && !args.selfcheck && !args.debug && !args.layers && !args.stage &&
      !args.prefill && !args.kbench && !args.prebench) {
    args.parity = args.bench = true;
  }
  return args;
}

double percentile(std::vector<double> values, double q) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  size_t idx = size_t(q * double(values.size() - 1));
  return values[idx];
}

int run_debug(kitten::TernaryLM& lm) {
  // bit-level stats: -ffast-math makes every isnan-style test unreliable
  auto stats = [](const char* what, const std::vector<float>& v) {
    double mx = 0.0;
    long nan = 0, inf = 0, zero = 0;
    for (float x : v) {
      uint32_t bits;
      std::memcpy(&bits, &x, 4);
      const uint32_t exp = (bits >> 23) & 0xFFu;
      const uint32_t mant = bits & 0x7FFFFFu;
      if (exp == 0xFFu) {
        if (mant) ++nan; else ++inf;
        continue;
      }
      if ((bits & 0x7FFFFFFFu) == 0u) { ++zero; continue; }
      mx = std::max(mx, double(std::fabs(x)));
    }
    std::printf("  %-10s n=%zu max|v|=%.5g nan=%ld inf=%ld zero=%ld  head: %.4g %.4g %.4g\n",
                what, v.size(), mx, nan, inf, zero, double(v[0]), double(v[1]), double(v[2]));
  };

  {
    // per-layer o_proj GEMV against the CPU, at early, middle and last layers
    lm.debug_zero_activations();
    for (int layer : {0, 13, 27}) {
      auto input = lm.read_activation(9);  // compact attention vector
      lm.debug_run_decode_prefix(1 + 9 * layer + 4, 1);
      auto got = lm.read_activation(4);
      std::printf("layer %d: prepared (input len %zu)\n", layer, input.size());
      (void)got;
    }
  }
  {
    // layer-by-layer decode after a one-token prefill: find the first layer that blows up
    lm.debug_zero_activations();
    lm.debug_prefill({int32_t(kitten::kStart)}, true);
    lm.debug_zero_activations();
    for (int k = 1; k <= 9; ++k) {
      lm.debug_run_decode_prefix(244 + k, 1);
      char label[32];
      std::snprintf(label, sizeof(label), "L28 spec%d x", k);
      stats(label, lm.read_activation(4));
      if (k == 4) {
        stats("L28 attn", lm.read_activation(3));
        stats("L28 attnc", lm.read_activation(9));
        // CPU reference for the head holding the worst element
        auto q = lm.read_activation(6);
        auto kvrow = lm.debug_read_kv(27, 0, 0, 2);
        auto attnc = lm.read_activation(9);
        int worst_row = 0;
        for (int i = 1; i < 2048; ++i) {
          if (std::fabs(attnc[size_t(i)]) > std::fabs(attnc[size_t(worst_row)])) worst_row = i;
        }
        const int head = worst_row / 128;
        auto kvh = lm.debug_read_kv(27, head, 0, 2);
        auto qh = lm.read_activation(6);
        const double scale = 1.0 / std::sqrt(128.0);
        double sc[2] = {0, 0};
        for (int t = 0; t < 2; ++t) {
          double dot = 0.0;
          for (int d = 0; d < 128; ++d) {
            dot += double(qh[size_t(head * 128 + d) * kitten::kCols]) *
                   double(kvh[size_t(t) * 128 + d]);
          }
          sc[t] = dot * scale;
        }
        const double mm = std::max(sc[0], sc[1]);
        const double e0 = std::exp(sc[0] - mm), e1 = std::exp(sc[1] - mm);
        double ref = 0.0, got = double(attnc[size_t(worst_row)]);
        const int d = worst_row % 128;
        ref = (e0 * kvh[size_t(2) * 128 + d] + e1 * kvh[size_t(3) * 128 + d]) / (e0 + e1);
        std::printf("  worst row %d head %d d %d: scores (%g,%g) cpu %g gpu %g\n", worst_row,
                    head, d, sc[0], sc[1], ref, got);
      }
      if (k == 2) stats("L28 q", lm.read_activation(6));
      if (k == 2) stats("L28 k", lm.read_activation(7));
      if (k == 2) stats("L28 v", lm.read_activation(8));
      if (k == 7) stats("L28 gate", lm.read_activation(0));
      if (k == 8) stats("L28 act", lm.read_activation(2));
    }
  }
  {
    // multi-key attention against a CPU reference, using the KV the prefill wrote
    lm.debug_zero_activations();
    lm.debug_prefill({int32_t(kitten::kStart)}, true);
    lm.debug_zero_activations();
    lm.debug_run_decode_prefix(5, 1);
    auto q = lm.read_activation(6);
    auto kvrow = lm.debug_read_kv(0, 0, 0, 2);
    lm.debug_run_decode_prefix(6, 1);
    auto attn = lm.read_activation(3);
    const double scale = 1.0 / std::sqrt(128.0);
    double qmax = 0, kmax = 0, smax = 0;
    double scores[2] = {0, 0};
    for (int t = 0; t < 2; ++t) {
      double dot = 0.0;
      for (int d = 0; d < 128; ++d) {
        dot += double(q[size_t(d) * kitten::kCols]) * double(kvrow[size_t(t) * 128 + d]);
      }
      scores[t] = dot * scale;
      smax = std::max(smax, std::fabs(scores[t]));
    }
    for (int d = 0; d < 128; ++d) {
      qmax = std::max(qmax, double(std::fabs(q[size_t(d) * kitten::kCols])));
      kmax = std::max(kmax, double(std::fabs(kvrow[size_t(d)])));
    }
    const double m = std::max(scores[0], scores[1]);
    const double e0 = std::exp(scores[0] - m), e1 = std::exp(scores[1] - m);
    double worst = 0.0;
    for (int d = 0; d < 128; ++d) {
      const double v0 = kvrow[size_t(2) * 128 + d];
      const double v1 = kvrow[size_t(3) * 128 + d];
      const double ref = (e0 * v0 + e1 * v1) / (e0 + e1);
      worst = std::max(worst, std::fabs(double(attn[size_t(d) * kitten::kCols]) - ref));
    }
    std::printf("attn ref: qmax %g kmax %g scores (%g,%g) maxdiff %g attn0 %g\n", qmax, kmax,
                scores[0], scores[1], worst, double(attn[0]));
  }
  {
    // attention at position 1 with a zeroed KV row 0: isolates multi-key attention
    lm.debug_zero_kv();
    lm.debug_zero_activations();
    lm.debug_run_decode_prefix(6, 1);
    stats("attn/kv0", lm.read_activation(3));
    lm.debug_run_decode_prefix(10, 1);
    stats("x/kv0", lm.read_activation(4));
  }
  {
    // RoPE at position 1 against the CPU: pairs (d, d+64) rotated by pos*freq[d]
    lm.debug_zero_activations();
    lm.debug_run_decode_prefix(3, 1);
    auto before = lm.read_activation(6);
    lm.debug_run_decode_prefix(4, 1);
    auto after = lm.read_activation(6);
    auto qw = lm.debug_read_norm(2, 0);
    double worst = 0.0;
    for (int head = 0; head < 2; ++head) {
      double sumsq = 0.0;
      for (int d = 0; d < 128; ++d) {
        const double v = before[size_t(head * 128 + d) * kitten::kCols];
        sumsq += v * v;
      }
      const double rms = 1.0 / std::sqrt(sumsq / 128.0 + 1e-6);
      for (int d = 0; d < 64; ++d) {
        const double freq = std::pow(1e6, -2.0 * double(d) / 128.0);
        const double angle = 1.0 * freq;
        const double c = std::cos(angle), s = std::sin(angle);
        const double n_lo = before[size_t(head * 128 + d) * kitten::kCols] * rms * qw[d];
        const double n_hi = before[size_t(head * 128 + d + 64) * kitten::kCols] * rms * qw[d + 64];
        const double exp_lo = n_lo * c - n_hi * s;
        const double exp_hi = n_hi * c + n_lo * s;
        worst = std::max(worst,
                         std::fabs(double(after[size_t(head * 128 + d) * kitten::kCols]) - exp_lo));
        worst = std::max(worst, std::fabs(double(after[size_t(head * 128 + d + 64) * kitten::kCols]) - exp_hi));
      }
    }
    std::printf("rope@1 max|d| %.6g\n", worst);
    {
      double sumsq = 0.0;
      for (int d = 0; d < 128; ++d) {
        const double v = before[size_t(d) * kitten::kCols];
        sumsq += v * v;
      }
      const double rms = 1.0 / std::sqrt(sumsq / 128.0 + 1e-6);
      for (int d = 0; d < 3; ++d) {
        const double freq = std::pow(1e6, -2.0 * double(d) / 128.0);
        const double nlo = before[size_t(d) * kitten::kCols] * rms * qw[d];
        const double nhi = before[size_t(d + 64) * kitten::kCols] * rms * qw[d + 64];
        const double glo = after[size_t(d) * kitten::kCols];
        const double ghi = after[size_t(d + 64) * kitten::kCols];
        const double r2 = nlo * nlo + nhi * nhi;
        const double cder = (nlo * glo + nhi * ghi) / r2;
        const double sder = (nlo * ghi - nhi * glo) / r2;
        std::printf("  d=%d n=(%g,%g) got=(%g,%g) expect_angle=%.6f derived_angle=%.6f\n", d, nlo,
                    nhi, glo, ghi, std::atan2(std::sin(freq), std::cos(freq)),
                    std::atan2(sder, cder));
      }
    }
  }
  {
    std::vector<int32_t> ids;
    for (int i = 0; i < 16; ++i) ids.push_back(i == 0 ? int32_t(kitten::kStart) : 154635);
    for (int sc = 1; sc <= 20; ++sc) {
      lm.debug_zero_activations();
      lm.debug_prefill_layers(ids, sc);
      char label[40];
      std::snprintf(label, sizeof(label), "spec%02d x", sc);
      stats(label, lm.read_activation(4));
      if (sc == 11) stats("spec11 attn", lm.read_activation(3));
      if (sc == 10) stats("spec10 q ", lm.read_activation(6));
      if (sc == 18) stats("spec18 act", lm.read_activation(2));
      if (sc == 17) stats("spec17 up ", lm.read_activation(1));
    }
  }
  for (int n : {1, 2, 16}) {
    std::vector<int32_t> prefix;
    for (int i = 0; i < n; ++i) prefix.push_back(i == 0 ? int32_t(kitten::kStart) : 154635);
    lm.debug_prefill(prefix, true);
    long bad = -1;
    double mx = 0.0;
    lm.debug_kv_scan(&bad, &mx);
    lm.force_step(154635);
    auto hidden = lm.read_hidden();
    uint32_t hbits;
    std::memcpy(&hbits, &hidden[0], 4);
    std::printf("prefix %2d: kvmax %g firstbad %ld  head %g (%08x)\n", n, mx, bad,
                double(hidden[0]), hbits);
    stats("  d.x", lm.read_activation(4));
    stats("  d.xn", lm.read_activation(5));
    stats("  d.q", lm.read_activation(6));
    stats("  d.attn", lm.read_activation(3));
    stats("  d.logits", lm.read_logits());
  }
  return 0;
}

// Prefill of N tokens vs prefill of N-1 plus one decode step: both run the same token
// at the same KV position with the same context, so their logits must agree closely.
int run_consistency(kitten::TernaryLM& lm) {
  lm.set_voice(kitten::load_voice(kVoices, kVoice));
  auto text_ids = lm.tokenize(kText);
  std::vector<int32_t> segment;
  segment.push_back(kitten::kTextStart);
  segment.insert(segment.end(), text_ids.begin(), text_ids.end());
  segment.push_back(kitten::kFinalSeg);
  segment.push_back(kitten::kSpeechStart);
  lm.prefill_ids(segment);
  auto via_prefill = lm.read_logits();
  auto kv_prefill = lm.debug_read_kv(0, 0, 0, int(segment.size()));
  auto xA = lm.read_activation(4);
  auto attnA = lm.read_activation(3);
  auto actA = lm.read_activation(2);

  std::vector<int32_t> shorter(segment.begin(), segment.end() - 1);
  lm.prefill_ids(shorter);
  lm.force_step(segment.back());
  auto via_decode = lm.read_logits();
  auto kv_decode = lm.debug_read_kv(0, 0, 0, int(segment.size()));
  auto xB = lm.read_activation(4);
  auto attnB = lm.read_activation(3);
  auto actB = lm.read_activation(2);
  {
    const size_t col = segment.size() - 1;
    double wx = 0.0, wa = 0.0, wm = 0.0;
    for (int r = 0; r < kitten::kHidden; ++r) {
      wx = std::max(wx, std::fabs(double(xA[size_t(r) * kitten::kCols + col]) -
                                  double(xB[size_t(r) * kitten::kCols])));
      wa = std::max(wa, std::fabs(double(attnA[size_t(r) * kitten::kCols + col]) -
                                  double(attnB[size_t(r) * kitten::kCols])));
    }
    for (int r = 0; r < 6144; ++r) {
      wm = std::max(wm, std::fabs(double(actA[size_t(r) * kitten::kCols + col]) -
                                  double(actB[size_t(r) * kitten::kCols])));
    }
    double mx = 0.0, ma = 0.0, mm = 0.0;
    for (int r = 0; r < kitten::kHidden; ++r) {
      mx = std::max(mx, std::fabs(double(xA[size_t(r) * kitten::kCols + col])));
      ma = std::max(ma, std::fabs(double(attnA[size_t(r) * kitten::kCols + col])));
    }
    for (int r = 0; r < 6144; ++r) {
      mm = std::max(mm, std::fabs(double(actA[size_t(r) * kitten::kCols + col])));
    }
    std::printf("  layer-0 final-column: x %.6f/%.4g attn %.6f/%.4g act %.6f/%.4g\n", wx, mx, wa,
                ma, wm, mm);
  }
  for (size_t pos = 0; pos < segment.size(); ++pos) {
    double worst_kv = 0.0;
    for (int side = 0; side < 2; ++side) {
      for (int d = 0; d < 128; ++d) {
        const size_t idx = side * segment.size() * 128 + pos * 128 + size_t(d);
        worst_kv = std::max(worst_kv, std::fabs(double(kv_prefill[idx]) - double(kv_decode[idx])));
      }
    }
    if (worst_kv > 1e-3) std::printf("  kv pos %zu: max|d| %.6f\n", pos, worst_kv);
  }

  double worst = 0.0, mean = 0.0;
  int argmax_a = 0, argmax_b = 0;
  for (size_t i = 0; i < via_prefill.size(); ++i) {
    const double d = std::fabs(double(via_prefill[i]) - double(via_decode[i]));
    worst = std::max(worst, d);
    mean += d;
    if (via_prefill[i] > via_prefill[size_t(argmax_a)]) argmax_a = int(i);
    if (via_decode[i] > via_decode[size_t(argmax_b)]) argmax_b = int(i);
  }
  mean /= double(via_prefill.size());
  std::printf("\n== prefill vs decode self-consistency ==\n");
  std::printf("last token %d at position %zu: max|d| %.6f mean %.7f argmax %d/%d %s\n",
              segment.back(), segment.size(), worst, mean, argmax_a, argmax_b,
              argmax_a == argmax_b ? "ok" : "DIFF");
  const bool ok = worst < 1e-2;
  std::printf("consistency: %s\n", ok ? "PASS" : "FAILED");
  return ok ? 0 : 1;
}

// Layer-by-layer comparison of one decode step against dumps from the published MLX
// model: after each layer the hidden state must agree to float32 rounding.
int run_layers(kitten::TernaryLM& lm, const std::string& dir, int32_t forced, int32_t position) {
  lm.set_voice(kitten::load_voice(kVoices, kVoice));
  lm.prefill_text(kText);
  lm.debug_set_decode_token(forced);
  std::printf("\n== layer dumps vs MLX reference (position %d, token %d) ==\n", position, forced);
  int failures = 0;
  for (int layer = 1; layer <= 28; ++layer) {
    lm.debug_run_decode_prefix(1 + 9 * layer, position);
    auto x = lm.read_activation(4);
    char path[512];
    std::snprintf(path, sizeof(path), "%s/layer%02d.f32", dir.c_str(), layer);
    std::vector<float> ref;
    try {
      ref = read_f32(path, kitten::kHidden);
    } catch (const std::exception& e) {
      std::printf("layer %2d: %s\n", layer, e.what());
      return 1;
    }
    double worst = 0.0, mean = 0.0, mag = 0.0;
    for (int r = 0; r < kitten::kHidden; ++r) {
      const double g = ref[size_t(r)];
      const double o = x[size_t(r) * kitten::kCols];
      worst = std::max(worst, std::fabs(g - o));
      mean += std::fabs(g - o);
      mag = std::max(mag, std::fabs(g));
    }
    mean /= double(kitten::kHidden);
    const double rel = worst / std::max(mag, 1e-9);
    std::printf("layer %2d: max|d| %12.6g mean %12.6g |ref| %.4g rel %.3g %s\n", layer, worst, mean,
                mag, rel, rel < 2e-4 ? "ok" : "DIFF");
    if (rel >= 2e-4) ++failures;
  }
  // final logits of this step
  auto logits = lm.read_logits();
  auto golden = read_f32(dir + "/logits.f32", kitten::kSliceRows);
  Diff d = compare(logits, golden);
  std::printf("step logits: max|d| %.6f mean|d| %.7f argmax %d/%d %s\n", d.max_abs, d.mean_abs,
              d.argmax_a, d.argmax_b, d.argmax_match ? "ok" : "DIFF");
  return failures ? 1 : 0;
}

// One layer of one decode step, stage by stage, against the published MLX model.
int run_stage(kitten::TernaryLM& lm, const std::string& dir, int32_t position) {
  lm.set_voice(kitten::load_voice(kVoices, kVoice));
  lm.prefill_text(kText);
  lm.debug_set_decode_token(154635);
  struct Stage {
    const char* name;
    int specs;
    int activation;
    int count;
  };
  const Stage stages[] = {
      {"embed", 1, 4, kitten::kHidden},  {"xn", 2, 5, kitten::kHidden},
      {"q", 4, 6, kitten::kHidden},      {"k", 4, 7, 8 * 128},
      {"v", 4, 8, 8 * 128},              {"attn", 5, 3, kitten::kHidden},
      {"xa", 6, 4, kitten::kHidden},     {"xn2", 7, 5, kitten::kHidden},
      {"gate", 8, 0, 6144},              {"up", 8, 1, 6144},
      {"act", 9, 2, 6144},               {"x", 10, 4, kitten::kHidden},
  };
  lm.debug_dump_specs();
  {  // chained cost: time a decode prefix of L layers, so the marginal per-layer
     // cost includes the dependency drain between dispatches
    lm.prefill_text(kText);
    double prev = 0.0;
    int prev_layers = 0;
    {
      double prev_ms = 0.0;
      for (int j = 1; j <= 11; ++j) {
        auto clock = [] {
          return std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now().time_since_epoch())
              .count();
        };
        const int reps = 60;
        lm.debug_run_decode_prefix(j, 299);
        const double t0 = clock();
        for (int r = 0; r < reps; ++r) lm.debug_run_decode_prefix(j, 299);
        const double ms = (clock() - t0) / double(reps);
        std::printf("prefix %2d specs: %7.3f ms  (+%6.3f ms)\n", j, ms, ms - prev_ms);
        prev_ms = ms;
      }
    }
    for (int layers : {2, 4, 8, 16, 28}) {
      const int count = 1 + 9 * layers;
      const int reps = 40;
      lm.debug_run_decode_prefix(count, 299);
      auto clock = [] {
        return std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
      };
      const double t0 = clock();
      for (int r = 0; r < reps; ++r) lm.debug_run_decode_prefix(count, 299);
      const double ms = (clock() - t0) / double(reps);
      std::printf("chain %2d layers: %8.3f ms total, %6.3f ms/layer marginal\n", layers, ms,
                  prev > 0.0 ? (ms - prev) / double(layers - prev_layers) : ms / double(layers));
      prev = ms;
      prev_layers = layers;
    }
  }
  {  // per-dispatch streaming rate: 7 = gate/up gemv, 2 = qkv gemv, 5 = o gemv, 9 = down gemv
    lm.prefill_text(kText);
    struct Item { int spec; const char* name; double mb; };
    const Item items[] = {{2, "qkv gemv", 2.1}, {5, "o gemv", 1.0}, {7, "gate/up gemv", 6.3},
                          {9, "down gemv", 6.3}, {4, "attention", 0.0}};
    for (const Item& it : items) {
      const int reps = 200;
      lm.debug_bench_spec(it.spec, 20);  // warm
      const double ms = lm.debug_bench_spec(it.spec, reps);
      const double per = ms / double(reps);
      std::printf("bench %-13s %8.3f us/dispatch  %6.0f GB/s\n", it.name, per * 1000.0,
                  it.mb > 0 ? it.mb / per * 1000.0 / 1000.0 : 0.0);
    }
  }
  for (int n = 1; n <= 10; ++n) {
    lm.debug_run_decode_prefix(n, position);
    auto g = lm.read_activation(0);
    auto u = lm.read_activation(1);
    std::printf("specs %2d: gate[0] %.6g gate[1000] %.6g up[0] %.6g up[1000] %.6g\n", n,
                double(g[0]), double(g[size_t(1000) * kitten::kCols]), double(u[0]),
                double(u[size_t(1000) * kitten::kCols]));
  }
  std::printf("\n== layer-1 stage comparison (position %d) ==\n", position);
  int failures = 0;
  for (const Stage& st : stages) {
    lm.debug_run_decode_prefix(st.specs, position);
    auto got = lm.read_activation(st.activation);
    auto ref = read_f32(dir + "/" + st.name + ".f32", size_t(st.count));
    double worst = 0.0, mean = 0.0, mag = 0.0;
    const int stride = st.activation == 6 || st.activation == 7 || st.activation == 8 ? kitten::kCols : kitten::kCols;
    for (int i = 0; i < st.count; ++i) {
      const double g = ref[size_t(i)];
      const double o = st.count == kitten::kHidden && (st.activation == 4 || st.activation == 5)
                           ? got[size_t(i) * kitten::kCols]
                           : got[size_t(i) * stride];
      worst = std::max(worst, std::fabs(g - o));
      mean += std::fabs(g - o);
      mag = std::max(mag, std::fabs(g));
    }
    (void)stride;
    mean /= double(st.count);
    if (worst > 1e-3) {
      int bad = 0, first = -1, last = -1;
      for (int i = 0; i < st.count; ++i) {
        const double g = ref[size_t(i)];
        const double o = got[size_t(i) * stride];
        if (std::fabs(g - o) > 1e-3 && std::fabs(g) > 1e-6) {
          if (first < 0) first = i;
          last = i;
          ++bad;
        }
      }
      std::printf("[%s] %d/%d bad rows, first %d last %d\n", st.name, bad, st.count, first, last);
      int zeros = 0, last_nz = -1;
      for (int i = 0; i < st.count; ++i) {
        if (got[size_t(i) * stride] == 0.0f) ++zeros; else last_nz = i;
      }
      std::printf("   zeros %d/%d last nonzero %d\n", zeros, st.count, last_nz);
      int listed = 0;
      for (int i = 0; i < st.count && listed < 24; ++i) {
        if (got[size_t(i) * stride] == 0.0f) {
          std::printf("   zero row %d (ref %.5g)\n", i, double(ref[size_t(i)]));
          ++listed;
        }
      }
      const int probe[] = {0, 10, 16, 17, 18, 64, 128, 200, 1000, st.count - 1};
      for (int idx : probe) {
        std::printf("   [%d] got %.6g ref %.6g\n", idx, double(got[size_t(idx) * stride]),
                    double(ref[size_t(idx)]));
      }
    }
    std::printf("%-6s max|d| %11.4g mean %11.4g |ref| %9.4g  got[0..2] %.4g %.4g %.4g  ref %.4g %.4g %.4g %s\n",
                st.name, worst, mean, mag, double(got[0]), double(got[size_t(1) * kitten::kCols]),
                double(got[size_t(2) * kitten::kCols]), double(ref[0]), double(ref[1]),
                double(ref[2]), worst <= std::max(1e-3, 1e-5 * mag) ? "ok" : "DIFF");
    if (!(worst <= std::max(1e-3, 1e-5 * mag))) ++failures;
  }
  return failures ? 1 : 0;
}

// Prefill path: the hidden state and logits of the last prompt position.
int run_prefill(kitten::TernaryLM& lm, const std::string& dir) {
  lm.set_voice(kitten::load_voice(kVoices, kVoice));
  lm.prefill_text(kText);
  auto x = lm.read_activation(4);
  auto xn = lm.read_activation(5);
  const int col = int(lm.tokenize(kText).size()) + 2;  // text_start + tokens + final_seg + speech_start
  std::printf("\n== prefill last position (column %d) ==\n", col);
  auto cmp = [&](const char* name, const std::vector<float>& got, int column, int count) {
    auto ref = read_f32(dir + "/" + name + ".f32", size_t(count));
    double worst = 0.0, mean = 0.0, mag = 0.0;
    for (int i = 0; i < count; ++i) {
      const double g = ref[size_t(i)];
      const double o = got[size_t(i) * kitten::kCols + column];
      worst = std::max(worst, std::fabs(g - o));
      mean += std::fabs(g - o);
      mag = std::max(mag, std::fabs(g));
    }
    mean /= double(count);
    std::printf("%-8s col %d max|d| %12.6g mean %12.6g |ref| %.4g rel %.3g\n", name, column, worst,
                mean, mag, worst / std::max(mag, 1e-9));
  };
  cmp("hidden", x, col, kitten::kHidden);
  cmp("normed", xn, col, kitten::kHidden);
  {
    auto last = lm.read_activation(10);
    auto refn = read_f32(dir + "/normed.f32", size_t(kitten::kHidden));
    double worst = 0.0, mag = 0.0;
    for (int i = 0; i < kitten::kHidden; ++i) {
      worst = std::max(worst, std::fabs(double(last[i]) - double(refn[size_t(i)])));
      mag = std::max(mag, std::fabs(double(refn[size_t(i)])));
    }
    std::printf("xlast    max|d| %12.6g |ref| %.4g rel %.3g\n", worst, mag,
                worst / std::max(mag, 1e-9));
    double worst_col = 0.0;
    for (int i = 0; i < kitten::kHidden; ++i) {
      worst_col = std::max(worst_col, std::fabs(double(last[i]) - double(xn[size_t(i) * kitten::kCols])));
    }
    std::printf("xlast vs normed col0: %.6g\n", worst_col);
  }
  auto logits = lm.read_logits();
  auto ref_logits = read_f32(dir + "/logits.f32", size_t(kitten::kSliceRows));
  Diff d = compare(logits, ref_logits);
  std::printf("logits   max|d| %.6f mean|d| %.7f argmax %d/%d %s\n", d.max_abs, d.mean_abs,
              d.argmax_a, d.argmax_b, d.argmax_match ? "ok" : "DIFF");
  return 0;
}

int run_selfcheck(kitten::TernaryLM& lm) {
  auto check = lm.self_check(154635);
  int rc = run_consistency(lm);
  std::printf("\n== kernel self-check (CPU reference) ==\n%s%s", check.report.c_str(),
              check.ok ? "self-check: PASS\n" : "self-check: FAILED\n");
  return (check.ok && rc == 0) ? 0 : 1;
}

int run_parity(kitten::TernaryLM& lm, const Args& args) {
  Golden golden = load_goldens(args.goldens, 9);
  lm.set_voice(kitten::load_voice(kVoices, kVoice));
  std::printf("\n== parity vs MLX fp32 reference (%s) ==\n", args.exact ? "exact prefill" : "fast prefill");

  auto prompt = lm.build_prompt(golden.text.empty() ? kText : golden.text);
  bool prompt_ok = prompt.size() == golden.prompt_ids.size() &&
                   std::equal(prompt.begin(), prompt.end(), golden.prompt_ids.begin());
  std::printf("prompt ids: %s (built %zu, golden %zu, voice prefix %d)\n",
              prompt_ok ? "match" : "MISMATCH", prompt.size(), golden.prompt_ids.size(),
              lm.prefix_len());
  int prefix_diffs = 0;
  for (size_t i = 0; i < std::min(prompt.size(), golden.prompt_ids.size()); ++i) {
    if (prompt[i] != golden.prompt_ids[i]) {
      if (prefix_diffs < 5) {
        std::printf("  id[%zu]: built %d golden %d\n", i, prompt[i], golden.prompt_ids[i]);
      }
      ++prefix_diffs;
    }
  }
  if (prefix_diffs) std::printf("  %d differing ids\n", prefix_diffs);

  lm.prefill_text(golden.text.empty() ? kText : golden.text);
  int failures = 0;
  std::vector<int32_t> produced;
  for (int step = 0; step < 9; ++step) {
    auto logits = lm.read_logits();
    Diff d = compare(logits, golden.logits[size_t(step)]);
    {
      const auto& g = golden.logits[size_t(step)];
      double sg = 0, so = 0, sg2 = 0, sgo = 0, ng = 0, mg = 0, mo = 0;
      for (size_t i = 0; i < logits.size(); ++i) {
        const double gv = g[i], ov = logits[i];
        sg += gv; so += ov; sg2 += gv * gv; sgo += gv * ov; ng += 1;
        mg = std::max(mg, std::fabs(gv)); mo = std::max(mo, std::fabs(ov));
      }
      const double slope = (sgo - sg * so / ng) / (sg2 - sg * sg / ng);
      std::printf("   scale: golden mean %.4f max %.3f | ours mean %.4f max %.3f | slope %.5f\n",
                  sg / ng, mg, so / ng, mo, slope);
    }
    std::printf("step %d: max|d| %.6f mean|d| %.7f argmax %d/%d %s\n", step, d.max_abs,
                d.mean_abs, d.argmax_a, d.argmax_b, d.argmax_match ? "ok" : "DIFF");
    if (d.max_abs > (args.exact ? 2e-3f : 0.35f)) ++failures;
    if (step < 8) {
      lm.force_step(golden.forced[size_t(step)]);
      produced.push_back(golden.forced[size_t(step)]);
    }
  }

  // Sampling chain: generate(1) encodes k_sample_prep (penalties, temperature, exact
  // top-k) before the forward pass, so the candidates have to be read after it. Prep
  // rewrites logits in place only up to the temperature divide; the top-k set lands in
  // candIdx/candVal, and the forward pass that follows overwrites logits again.
  lm.prefill_text(golden.text.empty() ? kText : golden.text);
  std::vector<int32_t> one = lm.generate(1);
  auto candidates = lm.read_candidates();
  auto cand_scores = lm.read_candidate_scores();

  // The reference vector carries the chain through top-p, so its finite positions are a
  // subset of what top-k keeps (top-p runs in the draw pass, not in prep). Check that
  // direction, then compare the score of every position both sides keep.
  std::vector<char> ours(size_t(kitten::kSliceRows), 0);
  int bad_index = 0;
  for (int32_t c : candidates) {
    if (c < 0 || c >= kitten::kSliceRows) {
      ++bad_index;
      continue;
    }
    if (ours[size_t(c)]) ++bad_index;
    ours[size_t(c)] = 1;
  }
  int ref_kept = 0, missing = 0, ref_argmax = -1;
  float ref_best = -1.0e30f;
  for (size_t i = 0; i < golden.scores_step0.size(); ++i) {
    if (!std::isfinite(golden.scores_step0[i])) continue;
    ++ref_kept;
    if (!ours[i]) ++missing;
    if (golden.scores_step0[i] > ref_best) {
      ref_best = golden.scores_step0[i];
      ref_argmax = int(i);
    }
  }
  double worst_score = 0.0, mean_score = 0.0;
  int scored = 0;
  for (size_t c = 0; c < candidates.size() && c < cand_scores.size(); ++c) {
    const int32_t idx = candidates[c];
    if (idx < 0 || idx >= int(golden.scores_step0.size())) continue;
    const double gold = double(golden.scores_step0[size_t(idx)]);
    if (!std::isfinite(gold)) continue;  // the reference top-p dropped this one
    const double d = std::fabs(double(cand_scores[c]) - gold);
    worst_score = std::max(worst_score, d);
    mean_score += d;
    ++scored;
  }
  if (scored) mean_score /= double(scored);
  const int drew = one.empty() ? -1 : one[0];
  std::printf("sampling: %d/%zu candidates scored, %d reference-kept positions missing, "
              "score max|d| %.5f mean|d| %.6f, drew %d, reference argmax %d\n",
              scored, candidates.size(), missing, worst_score, mean_score, drew,
              ref_argmax < 0 ? -1 : int(kitten::kSliceStart) + ref_argmax);
  if (bad_index || missing || scored != ref_kept ||
      worst_score > (args.exact ? 5e-3 : 0.5)) {
    ++failures;
  }
  // One surviving reference position means every draw has to land on it.
  if (ref_kept == 1 && drew != int(kitten::kSliceStart) + ref_argmax) ++failures;

  std::printf("parity: %s\n", failures == 0 ? "PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
}

int run_kbench(kitten::TernaryLM& lm, const Args& args) {
  auto voice = kitten::load_voice(kVoices, kVoice);
  lm.set_voice(voice);
  lm.prefill_text(kText);
  lm.debug_dump_specs();
  std::printf("\n== per-dispatch cost (one layer 0 pass, 200 reps) ==\n");
  const int reps = 200;
  double total = 0.0;
  for (int spec = 0; spec < 21; ++spec) {
    lm.debug_bench_spec(spec, 20);
    double ms = 1e9;
    for (int r = 0; r < 5; ++r) ms = std::min(ms, lm.debug_bench_spec(spec, reps) / double(reps));
    total += ms;
    std::printf("spec %2d: %8.3f us\n", spec, ms * 1000.0);
  }
  std::printf("one-layer chain total %8.3f us x 28 = %.3f ms\n", total * 1000.0,
              total * 28.0);
  // whole decode forward, all 28 layers
  auto clock = [] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  lm.debug_run_decode_prefix(260, 300);
  const double t0 = clock();
  for (int r = 0; r < 20; ++r) lm.debug_run_decode_prefix(260, 300);
  std::printf("decode forward (%d specs): %.3f ms\n", 260, (clock() - t0) / 20.0);

  // empty-dispatch cost: the same number of 1-thread k_step_next dispatches
  double empty = 1e9;
  for (int r = 0; r < 20; ++r) {
    lm.debug_bench_dispatch(0, 52);
    empty = std::min(empty, lm.debug_bench_dispatch(0, 260) / 260.0);
  }
  std::printf("empty dispatch: %.3f us each (x260 = %.3f ms)\n", empty * 1000.0,
              empty * 260.0);
  double prep = 1e9, draw = 1e9;
  for (int r = 0; r < 10; ++r) {
    prep = std::min(prep, lm.debug_bench_dispatch(1, 50) / 50.0);
    draw = std::min(draw, lm.debug_bench_dispatch(2, 50) / 50.0);
  }
  std::printf("sample prep %.3f us, sample draw %.3f us\n", prep * 1000.0, draw * 1000.0);
  (void)args;
  return 0;
}

int run_prebench(kitten::TernaryLM& lm, const Args& args) {
  auto voice = kitten::load_voice(kVoices, kVoice);
  lm.set_voice(voice);
  lm.prefill_text(kText);
  static const char* names[] = {"embed", "norm", "q gemm", "k gemm", "v gemm", "rope", "attn",
                                "o gemm", "norm", "gate gemm", "up gemm", "silu", "down gemm"};
  lm.debug_dump_specs();
  double total = 0.0;
  for (int spec = 0; spec < 13; ++spec) {
    lm.debug_bench_pre_spec(spec, 12, 5);
    double best = 1e9;
    for (int r = 0; r < 5; ++r) best = std::min(best, lm.debug_bench_pre_spec(spec, 12, 40) / 40.0);
    total += best;
    std::printf("pre spec %2d %-10s %8.3f us\n", spec, names[spec], best * 1000.0);
  }
  std::printf("one prefill layer (13 dispatches) %.3f ms -> x28 = %.3f ms\n", total,
              total * 28.0);
  (void)args;
  return 0;
}

int run_bench(kitten::TernaryLM& lm, const Args& args) {
  // voice: one-time prefix bake
  auto voice = kitten::load_voice(kVoices, kVoice);
  lm.set_voice(voice);
  auto t = lm.timings();
  std::printf("\n== benchmark ==\n");
  std::printf("voice %s: %d prefix tokens baked in %.2f ms\n", kVoice, lm.prefix_len(),
              t.voice_prefill_ms);

  // text prefill: repeat to get a warm number
  std::vector<double> prefill_ms;
  for (int i = 0; i < 20; ++i) {
    lm.prefill_text(kText);
    prefill_ms.push_back(lm.timings().text_prefill_ms);
  }
  size_t text_tokens = lm.tokenize(kText).size();
  std::printf("text prefill: %zu tokens, median %.3f ms (min %.3f, max %.3f)\n", text_tokens,
              percentile(prefill_ms, 0.5), percentile(prefill_ms, 0.0),
              percentile(prefill_ms, 1.0));

  // decode: warm, then measure batches
  lm.prefill_text(kText);
  lm.generate(16);
  std::vector<double> per_token;
  int total = 0;
  for (int rep = 0; rep < 4; ++rep) {
    lm.prefill_text(kText);
    auto tokens = lm.generate(64);
    auto tt = lm.timings();
    per_token.push_back(tt.last_decode_ms_per_step());
    total += int(tokens.size());
  }
  double median = percentile(per_token, 0.5);
  std::printf("decode: %d steps measured, median %.3f ms/token (%.3f .. %.3f)\n", 4 * 64, median,
              percentile(per_token, 0.0), percentile(per_token, 1.0));

  double bytes = double(lm.packed_weight_bytes() + lm.scale_bytes()) +
                 double(kitten::kSliceRows) * kitten::kHidden * 2;
  std::printf("weights read per token: %.1f MB -> %.2f TB/s effective at the median\n",
              bytes / 1e6, bytes / (median * 1e-3) / 1e12);
  std::printf("voice baked KV: %d rows; decode ends at %d generated tokens\n", lm.prefix_len(),
              total);
  (void)args;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Args args = parse_args(argc, argv);
  try {
    kitten::TernaryLM::Options options;
    options.exact_prefill = args.exact;
    options.verbose = args.verbose;
    options.metallib = kMetallib;
    kitten::TernaryLM lm;
    lm.load(kCheckpoint, options);
    lm.load_tokenizer(kTokenizer);
    std::printf("loaded in %.0f ms: %.1f MB ternary weights, %.1f MB scales, kv capacity 2048\n",
                lm.timings().load_ms, double(lm.packed_weight_bytes()) / 1e6,
                double(lm.scale_bytes()) / 1e6);
    int rc = 0;
    if (args.debug) rc |= run_debug(lm);
    if (args.kbench) rc |= run_kbench(lm, args);
    if (args.prebench) rc |= run_prebench(lm, args);
    if (args.selfcheck) rc |= run_selfcheck(lm);
    if (args.layers) rc |= run_layers(lm, args.layer_dir, 154635, 299);
    if (args.stage) rc |= run_stage(lm, args.stage_dir, 299);
    if (args.prefill) rc |= run_prefill(lm, args.prefill_dir);
    if (args.parity) rc |= run_parity(lm, args);
    if (args.bench) rc |= run_bench(lm, args);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_lm: %s\n", e.what());
    return 2;
  }
}
