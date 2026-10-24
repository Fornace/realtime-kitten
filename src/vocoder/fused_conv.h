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

}  // namespace vocoder
