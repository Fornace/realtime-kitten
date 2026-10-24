// Fused convolution: y[t, o] = sum_{k,c} x[t + k*dil - pad, c] * w[o, k, c] + b[o]
// then an optional snake activation and an optional residual, in one dispatch.
// Length preserving: expects 2*pad == (k-1)*dil (left-only or symmetric "same"
// padding) or k == 1 with pad 0.
#pragma once

#include <mlx/mlx.h>

namespace vocoder {

// x [1,T,cin] channels-last, w [cout, ks, cin], b [cout]; alpha/inv are only
// read when snake_on. resid (may be null) is added elementwise.
mlx::core::array conv_fused(const mlx::core::array& x, const mlx::core::array& w, const mlx::core::array& b,
                     const mlx::core::array& alpha, const mlx::core::array& inv, int pad, int dil,
                     const mlx::core::array* resid, bool snake_on);

// Causal conv -> LayerNorm over the output channels -> Mish, plus an optional
// per-channel constant, plus an optional second causal conv of `rx`:
//
//   out[t,o] = mish(ln(conv(x, w, b)))[t,o] + shift[o] + conv(rx, rw, rb)[t,o]
//
// which is one CausalBlock1D and the resnet residual it feeds. Causal padding:
// the conv reads x[t + k*dil - (ks-1)*dil] only. shift/rx/rw/rb may be null;
// rdil is the residual conv's dilation.
mlx::core::array conv_ln_mish(const mlx::core::array& x, const mlx::core::array& w,
                              const mlx::core::array& b, const mlx::core::array& lnw,
                              const mlx::core::array& lnb,
                              const mlx::core::array* shift, float eps,
                              const mlx::core::array* rx = nullptr,
                              const mlx::core::array* rw = nullptr,
                              const mlx::core::array* rb = nullptr, int rdil = 1);

// y = mish(layer_norm(x + bias)) + shift + resid, in one dispatch. This is a
// CausalBlock1D's tail; it takes an MLX conv1d output so the convolution keeps
// MLX's tiled GEMM path. shift and resid may be null.
mlx::core::array norm_mish(const mlx::core::array& x, const mlx::core::array& b,
                           const mlx::core::array& lnw, const mlx::core::array& lnb,
                           const mlx::core::array* shift, float eps,
                           const mlx::core::array* resid = nullptr);

}  // namespace vocoder
