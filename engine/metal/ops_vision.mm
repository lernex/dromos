// The vision tower's kernels (kernels/vision.metal, kernels/nax/vision.metal): LayerNorm, GELU, and the attention
// within each image tile.
#include <algorithm>

#include "metal/backend.h"
#include "metal/kernels/args.h"

using namespace lx::metal;

extern "C" {

int lx_layernorm(const void* x, lx_dtype x_dtype, const void* w, const void* b, void* y, lx_dtype y_dtype, int rows,
                 int dim, float eps, void* stream) {
  static Kernel k00("layernorm_00"), k01("layernorm_01"), k10("layernorm_10"), k11("layernorm_11");
  static Kernel r00("layernorm_rows_00"), r01("layernorm_rows_01"), r10("layernorm_rows_10"), r11("layernorm_rows_11");
  if (rows <= 0) return kOk;
  if (dim <= 0 || dim > 4096 || !w || !b || !valid_dtype(x_dtype) || !valid_dtype(y_dtype)) return kInvalidValue;
  Kernel& k = x_dtype == LX_F32 ? (y_dtype == LX_F32 ? k00 : k01) : (y_dtype == LX_F32 ? k10 : k11);
  LayerNormArgs a{addr(stream, x, span(rows, dim, dim, dtype_size(x_dtype))), addr(stream, w, size_t(dim) * 2),
                  addr(stream, b, size_t(dim) * 2), addr_w(stream, y, span(rows, dim, dim, dtype_size(y_dtype))), dim,
                  eps, rows};
  // Rows of at most 1280 values: a simdgroup each, eight to a threadgroup.
  if (dim <= 32 * 40) {
    Kernel& kr = x_dtype == LX_F32 ? (y_dtype == LX_F32 ? r00 : r01) : (y_dtype == LX_F32 ? r10 : r11);
    return kr.launch(stream, a, size1(ceil_div(rows, 8)), size1(256));
  }
  // Enough threads that a row is at most 4 values each.
  const NSUInteger threads = static_cast<NSUInteger>(std::min(1024, std::max(32, ((dim + 3) / 4 + 31) / 32 * 32)));
  return k.launch(stream, a, size1(rows), size1(threads));
}

int lx_gelu(const void* x, lx_dtype x_dtype, int ld_x, void* y, lx_dtype y_dtype, int ld_y, int rows, int cols,
            int approximate, void* stream) {
  static Kernel k00("gelu_00"), k01("gelu_01"), k10("gelu_10"), k11("gelu_11");
  static Kernel v0("gelu4_bf16_0"), v1("gelu4_bf16_1");
  if (rows <= 0 || cols <= 0) return kOk;
  if (ld_x < cols || ld_y < cols || !valid_dtype(x_dtype) || !valid_dtype(y_dtype)) return kInvalidValue;
  Kernel& k = x_dtype == LX_F32 ? (y_dtype == LX_F32 ? k00 : k01) : (y_dtype == LX_F32 ? k10 : k11);
  // x and y may be the same buffer: the write range covers the read.
  const bool same = x == y;
  GeluArgs a{same ? 0 : addr(stream, x, span(rows, cols, ld_x, dtype_size(x_dtype))),
             addr_w(stream, y, span(rows, cols, ld_y, dtype_size(y_dtype))), ld_x, ld_y, rows, cols, approximate};
  if (same) a.x = a.y;
  if (x_dtype == LX_BF16 && y_dtype == LX_BF16 && cols % 4 == 0 && ld_x % 4 == 0 && ld_y % 4 == 0 &&
      reinterpret_cast<uintptr_t>(x) % 8 == 0 && reinterpret_cast<uintptr_t>(y) % 8 == 0)
    return (approximate ? v1 : v0).launch(stream, a, size2(ceil_div(cols / 4, 256), std::min(rows, 65535)), size1(256));
  return k.launch(stream, a, size2(ceil_div(cols, 256), std::min(rows, 65535)), size1(256));
}

int lx_vision_attention(const void* qkv, int ld_qkv, const int32_t* cu_seqlens, int n_tiles, int max_len, void* out,
                        int H, int Dh, float scale, void* stream) {
  static Kernel plain("vision_attention");
  static KernelSet<1> flash([](int) { return std::string("vision_attention_flash"); }, true);
  if (n_tiles <= 0 || max_len <= 0) return kOk;
  if (Dh != 72) return kNotSupported;
  if (H <= 0 || ld_qkv < 3 * H * Dh || ld_qkv % 8 != 0 || (reinterpret_cast<uintptr_t>(qkv) & 15) != 0)
    return kInvalidValue;
  // The rows the tiles cover are cu_seqlens[n_tiles], which is on the device.
  VisionAttnArgs a{addr(stream, qkv, kUnknownExtent), addr(stream, cu_seqlens, size_t(n_tiles + 1) * 4),
                   addr_w(stream, out, kUnknownExtent), ld_qkv, n_tiles, H, Dh, scale};
  if (Device::get().nax()) {
    constexpr int kRows = 64;
    // Q, a K and a V tile in bf16 (the head padded to 80), the scores in f32.
    constexpr NSUInteger kSmem = 64 * 80 * 2 + 2 * 32 * 80 * 2 + 64 * 32 * 4;
    static_assert(kSmem <= 32 * 1024, "the flash kernel's threadgroup memory");
    const int64_t items = int64_t(n_tiles) * ((max_len + kRows - 1) / kRows) * H;
    return flash.launch(0, stream, a, size1(static_cast<NSUInteger>(std::min<int64_t>(items, 1024))), size1(128), kSmem);
  }
  constexpr int kRows = 32;
  const int64_t items = int64_t(n_tiles) * ((max_len + kRows - 1) / kRows) * H;
  return plain.launch(stream, a, size1(static_cast<NSUInteger>(std::min<int64_t>(items, 2048))), size1(128),
                      2 * 32 * 72 * 2);
}

}  // extern "C"
