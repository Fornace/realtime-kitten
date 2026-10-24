// Standalone parity + latency harness for the ternary speech LM.
//
//   ./test_lm --parity <goldens>     compare logits/tokens against the MLX reference
//   ./test_lm --bench                measure voice prefill, text prefill, decode
//
// Goldens come from reference_mlx.py: prompt ids, the 6,572-row logit slice at prefill
// and after each of eight teacher-forced tokens, plus the filtered sampling scores.

#include <cmath>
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
  bool exact = false;
  bool verbose = false;
  std::string goldens = kGoldens;
};

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--parity") args.parity = true;
    else if (a == "--bench") args.bench = true;
    else if (a == "--exact") args.exact = true;
    else if (a == "--verbose") args.verbose = true;
    else if (a == "--goldens" && i + 1 < argc) args.goldens = argv[++i];
    else if (a == "--help") {
      std::printf("usage: test_lm [--parity] [--bench] [--exact] [--verbose]\n");
      std::exit(0);
    }
  }
  if (!args.parity && !args.bench) args.parity = args.bench = true;
  return args;
}

double percentile(std::vector<double> values, double q) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  size_t idx = size_t(q * double(values.size() - 1));
  return values[idx];
}

int run_parity(kitten::TernaryLM& lm, const Args& args) {
  Golden golden = load_goldens(args.goldens, 9);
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
    std::printf("step %d: max|d| %.6f mean|d| %.7f argmax %d/%d %s\n", step, d.max_abs,
                d.mean_abs, d.argmax_a, d.argmax_b, d.argmax_match ? "ok" : "DIFF");
    if (d.max_abs > (args.exact ? 2e-3f : 0.35f)) ++failures;
    if (step < 8) {
      lm.force_step(golden.forced[size_t(step)]);
      produced.push_back(golden.forced[size_t(step)]);
    }
  }

  // sampling chain: run prep (penalties + temperature) and compare filtered scores
  lm.prefill_text(golden.text.empty() ? kText : golden.text);
  auto candidates = lm.read_candidates();  // triggers nothing; prep runs inside generate
  std::vector<int32_t> one = lm.generate(1);
  auto filtered = lm.read_logits();
  std::vector<char> kept(size_t(kitten::kSliceRows), 0);
  for (int32_t c : candidates) {
    if (c >= 0 && c < kitten::kSliceRows) kept[size_t(c)] = 1;
  }
  double mask_mismatch = 0.0;
  for (size_t i = 0; i < filtered.size(); ++i) {
    bool golden_kept = std::isfinite(golden.scores_step0[i]);
    if (golden_kept != bool(kept[i])) mask_mismatch += 1.0;
  }
  Diff sd = compare(filtered, golden.scores_step0);
  std::printf("sampling: kept-set mismatches %.0f, score max|d| %.5f mean|d| %.6f, drew %d\n",
              mask_mismatch, sd.max_abs, sd.mean_abs, one.empty() ? -1 : one[0]);
  if (mask_mismatch > 0.0 || sd.max_abs > (args.exact ? 5e-3f : 0.5f)) ++failures;

  std::printf("parity: %s\n", failures == 0 ? "PASS" : "FAILED");
  return failures == 0 ? 0 : 1;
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
    if (args.parity) rc |= run_parity(lm, args);
    if (args.bench) rc |= run_bench(lm, args);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "test_lm: %s\n", e.what());
    return 2;
  }
}
