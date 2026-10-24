// student_w4 MeanFlow: audio tokens -> 80-bin mel (MLX / Metal).
//
// Single Euler step of a distilled meanflow CFM, with the BitNet-style
// quantisation the released weights were trained with:
//
//   tokens [K+n] -> input_embedding -> UpsampleConformerEncoder (6 layers,
//   2x upsample, 4 layers) -> encoder_proj -> mu [2(K+n), 80]
//   x0 ~ N(0,1); dxdt = estimator(x0, mu, spks, cond, t=0, r=1); mel = x0 + dxdt
//
// The estimator is ConditionalDecoder with a single channel stage: one resnet
// (320->176), 4 transformer blocks, a causal conv, 12 x {resnet, 4 transformer
// blocks}, then a skip-concat resnet (352->176) with 4 transformer blocks and
// the final conv/mish/projection.
//
// Weights come from scripts/export_flow_weights.py (dequantised 4-bit, fp32,
// fp16 or bf16). Torch layouts are transposed once at load.
#pragma once

#include <mlx/mlx.h>

#include <cstdint>
#include <string>
#include <vector>

namespace vocoder {

// Architecture, read from the exported manifest's @arch header.
struct FlowConfig {
  int enc_dim = 368;        // encoder width
  int enc_ff = 1472;        // encoder feed-forward width
  int enc_blocks = 6;       // Conformer layers before the 2x upsample
  int enc_up_blocks = 4;    // Conformer layers after it
  int enc_heads = 8;
  int est_ch = 176;         // estimator width
  int est_blocks = 4;       // transformer blocks per stage
  int est_mid = 12;         // mid stages
  int est_heads = 8;
  int est_head_dim = 44;    // attention inner dim = heads * head_dim
  int n_mels = 80;
  int xvec = 192;           // speaker x-vector
  int vocab = 6561;
};

struct FlowOptions {
  // Apply the BitNet 8-bit per-row activation quantiser the frozen module
  // applies before every quantised layer. Measured effect on the mel is inside
  // the module's own fp32 noise band; see src/vocoder/README.md.
  bool quant_acts = false;
  // Wrap the forward in mlx::core::compile (kernel fusion). Cached per shape.
  bool compiled = false;
  // Override the compute dtype; empty = whatever the file stores
  // ("f32", "f16", "bf16").
  std::string dtype;
};

class Flow {
 public:
  ~Flow();
  Flow(const Flow&) = delete;
  Flow& operator=(const Flow&) = delete;

  static Flow* load(const std::string& bin, const std::string& manifest,
                    const FlowOptions& opts = FlowOptions{});

  const FlowConfig& config() const;
  // Weight dtype actually in use ("f32" | "f16" | "bf16").
  const std::string& dtype() const;

  // Voice setup, cached: x-vector [xvec] -> normalize -> speaker projection
  // [n_mels]. One call per voice change, not per chunk.
  std::vector<float> speaker(const std::vector<float>& xvec);

  // tokens: generated ids, prompt_token: last K voice prompt tokens,
  // prompt_feat: [prompt_frames, n_mels] row-major (as stored in voices.json),
  // spks: speaker() output, z: optional [80, 2*(K+n)] channel-major noise
  // (nullptr draws it from `seed`). Returns mel [n_mels, 2*n] channel-major,
  // which forces a host copy.
  std::vector<float> mel(const std::vector<int>& tokens,
                         const std::vector<int>& prompt_token,
                         const std::vector<float>& prompt_feat, int prompt_frames,
                         const std::vector<float>& spks, const float* z,
                         uint64_t seed);

  // Full mel including the prompt region, [n_mels, 2*(K+n)], for verification.
  std::vector<float> mel_all(const std::vector<int>& tokens,
                             const std::vector<int>& prompt_token,
                             const std::vector<float>& prompt_feat,
                             int prompt_frames, const std::vector<float>& spks,
                             const float* z, uint64_t seed);

  // Same computation as mel()/mel_all(), returned as a GPU array
  // [1, frames, n_mels] (channels-last) instead of host floats. The graph is
  // not evaluated: the result stays on the GPU until the caller (or the
  // vocoder that consumes it) forces it, so flow -> vocoder needs no host
  // round-trip and no synchronisation in between.
  mlx::core::array mel_array(const std::vector<int>& tokens,
                            const std::vector<int>& prompt_token,
                            const std::vector<float>& prompt_feat, int prompt_frames,
                            const std::vector<float>& spks, const float* z,
                            uint64_t seed, bool all_frames = false);

 private:
  Flow();
  struct Impl;
  Impl* impl_;
};

}  // namespace vocoder
