// Images for Metis-1.7's vision tower (model/image.h).
#include "model/image.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PSD
#define STBI_NO_LINEAR
#define STBI_NO_STDIO
#define STBI_ASSERT(x) ((void)0)
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#endif
#include "stb/stb_image.h"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

namespace lx::vision {
namespace {

// A decoded image larger than this is refused before its pixels are read (a small file can declare a huge canvas).
constexpr int64_t kMaxSourcePixels = 64ll << 20;

uint16_t be16(const uint8_t* p) { return static_cast<uint16_t>(p[0] << 8 | p[1]); }

// The EXIF orientation of a JPEG (1 when it has none): IFD0's tag 0x0112 of its APP1 Exif block.
int jpeg_orientation(const uint8_t* d, size_t n) {
  if (n < 4 || d[0] != 0xFF || d[1] != 0xD8) return 1;
  size_t at = 2;
  while (at + 4 <= n && d[at] == 0xFF) {
    const uint8_t marker = d[at + 1];
    if (marker == 0xD9 || marker == 0xDA) break;  // end, or the scan: no more metadata
    const size_t len = be16(d + at + 2);
    if (len < 2 || at + 2 + len > n) break;
    const uint8_t* seg = d + at + 4;
    const size_t sl = len - 2;
    if (marker == 0xE1 && sl >= 14 && std::memcmp(seg, "Exif\0\0", 6) == 0) {
      const uint8_t* t = seg + 6;
      const size_t tl = sl - 6;
      const bool le = t[0] == 'I' && t[1] == 'I';
      if (!le && !(t[0] == 'M' && t[1] == 'M')) return 1;
      auto u16 = [&](size_t o) -> uint32_t { return le ? (t[o] | t[o + 1] << 8) : (t[o] << 8 | t[o + 1]); };
      auto u32 = [&](size_t o) -> uint32_t {
        return le ? (t[o] | t[o + 1] << 8 | t[o + 2] << 16 | static_cast<uint32_t>(t[o + 3]) << 24)
                  : (static_cast<uint32_t>(t[o]) << 24 | t[o + 1] << 16 | t[o + 2] << 8 | t[o + 3]);
      };
      if (u16(2) != 42) return 1;
      const size_t ifd = u32(4);
      if (ifd + 2 > tl) return 1;
      const size_t count = u16(ifd);
      for (size_t i = 0; i < count; ++i) {
        const size_t e = ifd + 2 + 12 * i;
        if (e + 12 > tl) break;
        if (u16(e) == 0x0112) {
          const uint32_t v = u16(e + 2) == 3 ? u16(e + 8) : u32(e + 8);  // SHORT, as the standard has it
          return v >= 1 && v <= 8 ? static_cast<int>(v) : 1;  // outside 1 .. 8 PIL applies nothing
        }
      }
      return 1;
    }
    at += 2 + len;
  }
  return 1;
}

// PIL's Image.transpose for an orientation (ImageOps.exif_transpose's table), on c bytes a pixel.
std::vector<uint8_t> orient(const std::vector<uint8_t>& in, int w, int h, int c, int orientation, int* ow, int* oh) {
  const bool swap = orientation >= 5;
  *ow = swap ? h : w;
  *oh = swap ? w : h;
  std::vector<uint8_t> out(in.size());
  for (int y = 0; y < *oh; ++y)
    for (int x = 0; x < *ow; ++x) {
      int sx = x, sy = y;
      switch (orientation) {
        case 2: sx = w - 1 - x; break;                       // FLIP_LEFT_RIGHT
        case 3: sx = w - 1 - x; sy = h - 1 - y; break;       // ROTATE_180
        case 4: sy = h - 1 - y; break;                       // FLIP_TOP_BOTTOM
        case 5: sx = y; sy = x; break;                       // TRANSPOSE
        case 6: sx = y; sy = h - 1 - x; break;               // ROTATE_270 (clockwise)
        case 7: sx = w - 1 - y; sy = h - 1 - x; break;       // TRANSVERSE
        case 8: sx = w - 1 - y; sy = x; break;               // ROTATE_90 (counter-clockwise)
        default: break;
      }
      std::memcpy(&out[(static_cast<size_t>(y) * *ow + x) * c], &in[(static_cast<size_t>(sy) * w + sx) * c],
                  static_cast<size_t>(c));
    }
  return out;
}

// ---- PIL's resample (libImaging/Resample.c), 8 bits a channel ------------------------------------

constexpr int kPrecisionBits = 32 - 8 - 2;

double bicubic_filter(double x) {
  constexpr double a = -0.5;
  if (x < 0.0) x = -x;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

// precompute_coeffs and normalize_coeffs_8bpc: per output position its first input, its count and ksize weights.
struct Coeffs {
  int ksize = 0;
  std::vector<int> bounds;  // [out, 2]: xmin, count
  std::vector<int32_t> kk;  // [out, ksize]
};
Coeffs coeffs(int in_size, int out_size) {
  constexpr double support0 = 2.0;  // the bicubic filter's
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = scale < 1.0 ? 1.0 : scale;
  const double support = support0 * filterscale;
  Coeffs c;
  c.ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  c.bounds.resize(static_cast<size_t>(out_size) * 2);
  c.kk.assign(static_cast<size_t>(out_size) * c.ksize, 0);
  std::vector<double> k(static_cast<size_t>(c.ksize));
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; ++x) {
      const double w = bicubic_filter((x + xmin - center + 0.5) * ss);
      k[static_cast<size_t>(x)] = w;
      ww += w;
    }
    for (int x = 0; x < xmax; ++x)
      if (ww != 0.0) k[static_cast<size_t>(x)] /= ww;
    for (int x = xmax; x < c.ksize; ++x) k[static_cast<size_t>(x)] = 0;
    c.bounds[static_cast<size_t>(xx) * 2] = xmin;
    c.bounds[static_cast<size_t>(xx) * 2 + 1] = xmax;
    for (int x = 0; x < c.ksize; ++x) {
      const double v = k[static_cast<size_t>(x)];
      c.kk[static_cast<size_t>(xx) * c.ksize + x] =
          static_cast<int32_t>(v < 0 ? -0.5 + v * (1 << kPrecisionBits) : 0.5 + v * (1 << kPrecisionBits));
    }
  }
  return c;
}

inline uint8_t clip8(int32_t v) {
  const int32_t s = v >> kPrecisionBits;  // arithmetic: the floor
  return static_cast<uint8_t>(s < 0 ? 0 : s > 255 ? 255 : s);
}

// WEBP comes from libwebp, loaded the first time an image needs it, as libcurl is (core/http.cpp): the decoder PIL
// reads WEBP with, so the pixels are PIL's. LX_LIBWEBP names the library file when the system's is elsewhere.
struct WebP {
  uint8_t* (*decode_rgba)(const uint8_t*, size_t, int*, int*) = nullptr;
  void (*release)(void*) = nullptr;
  int (*features)(const uint8_t*, size_t, void*, int) = nullptr;  // WebPGetFeaturesInternal
};

struct WebPFeatures {  // WebPBitstreamFeatures
  int width, height, has_alpha, has_animation, format;
  uint32_t pad[5];
};

const WebP* webp() {
  static std::once_flag once;
  static WebP* loaded = nullptr;  // never unloaded
  std::call_once(once, [] {
    std::vector<std::string> names;
    if (const char* e = std::getenv("LX_LIBWEBP"); e && *e) names.push_back(e);
#if defined(_WIN32)
    for (const char* n : {"libwebp.dll", "webp.dll"}) names.push_back(n);
    HMODULE h = nullptr;
    for (const std::string& n : names)
      if ((h = LoadLibraryA(n.c_str()))) break;
    if (!h) return;
    auto sym = [h](const char* name) { return reinterpret_cast<void*>(GetProcAddress(h, name)); };
#else
    for (const char* n : {"libwebp.so.7", "libwebp.7.dylib", "/opt/homebrew/lib/libwebp.7.dylib",
                          "/usr/local/lib/libwebp.7.dylib", "libwebp.so", "libwebp.dylib"})
      names.push_back(n);
    void* h = nullptr;
    for (const std::string& n : names)
      if ((h = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL))) break;
    if (!h) return;
    auto sym = [h](const char* name) { return dlsym(h, name); };
#endif
    auto* w = new WebP();
    w->decode_rgba = reinterpret_cast<decltype(w->decode_rgba)>(sym("WebPDecodeRGBA"));
    w->release = reinterpret_cast<decltype(w->release)>(sym("WebPFree"));
    w->features = reinterpret_cast<decltype(w->features)>(sym("WebPGetFeaturesInternal"));
    if (w->decode_rgba && w->release && w->features) loaded = w;
    else delete w;
  });
  return loaded;
}

bool is_webp(const uint8_t* d, size_t n) {
  return n >= 12 && std::memcmp(d, "RIFF", 4) == 0 && std::memcmp(d + 8, "WEBP", 4) == 0;
}

// canvas.paste(rgba, mask=alpha) over white: DIV255(255 * (255 - a) + v * a), PIL's BLEND.
std::vector<uint8_t> over_white(const std::vector<uint8_t>& rgba, size_t pixels) {
  std::vector<uint8_t> rgb(pixels * 3);
  for (size_t i = 0; i < pixels; ++i) {
    const int a = rgba[i * 4 + 3];
    for (int k = 0; k < 3; ++k) {
      const int t = 255 * (255 - a) + rgba[i * 4 + k] * a + 128;
      rgb[i * 3 + k] = static_cast<uint8_t>(((t >> 8) + t) >> 8);
    }
  }
  return rgb;
}

Pixels decode_webp(const uint8_t* data, size_t size) {
  const WebP* lib = webp();
  if (!lib)
    throw std::invalid_argument("the image is WEBP, which needs libwebp, and it is not installed here (or set "
                                "LX_LIBWEBP to its library file)");
  WebPFeatures f{};
  if (lib->features(data, size, &f, 0x0200) != 0)  // VP8_STATUS_OK is 0; 0x0200: decoder ABI 2.x
    throw std::invalid_argument("the image cannot be decoded (a broken WEBP file)");
  if (f.has_animation) throw std::invalid_argument("the image is an animated WEBP, which is not read");
  if (f.width <= 0 || f.height <= 0) throw std::invalid_argument("the image has no pixels");
  if (static_cast<int64_t>(f.width) * f.height > kMaxSourcePixels)
    throw std::invalid_argument("the image is " + std::to_string(f.width) + "x" + std::to_string(f.height) +
                                ", more pixels than Dromos decodes (64 Mi)");
  int w = 0, h = 0;
  uint8_t* px = lib->decode_rgba(data, size, &w, &h);
  if (!px) throw std::invalid_argument("the image cannot be decoded (a broken WEBP file)");
  const size_t n = static_cast<size_t>(w) * h;
  std::vector<uint8_t> rgba(px, px + n * 4);
  lib->release(px);
  Pixels out;
  out.width = w;
  out.height = h;
  if (f.has_alpha) {
    out.rgb = over_white(rgba, n);
  } else {
    out.rgb.resize(n * 3);
    for (size_t i = 0; i < n; ++i) std::memcpy(&out.rgb[i * 3], &rgba[i * 4], 3);
  }
  return out;
}

}  // namespace

Pixels decode_image(const uint8_t* data, size_t size) {
  if (!data || size == 0) throw std::invalid_argument("the image is empty");
  if (size > static_cast<size_t>(INT32_MAX)) throw std::invalid_argument("the image file is too large");
  if (is_webp(data, size)) return decode_webp(data, size);
  int w = 0, h = 0, comp = 0;
  if (!stbi_info_from_memory(data, static_cast<int>(size), &w, &h, &comp))
    throw std::invalid_argument(std::string("the image cannot be decoded (") + stbi_failure_reason() +
                                "); PNG, JPEG, WEBP, GIF, BMP, TGA and PNM are read");
  if (w <= 0 || h <= 0) throw std::invalid_argument("the image has no pixels");
  if (static_cast<int64_t>(w) * h > kMaxSourcePixels)
    throw std::invalid_argument("the image is " + std::to_string(w) + "x" + std::to_string(h) +
                                ", more pixels than Dromos decodes (64 Mi)");
  // Alpha (grey + alpha, RGBA, a palette with transparency, GIF) is flattened over white; any other image is read as
  // RGB, a transparent colour key ignored, as PIL's convert("RGB") ignores it.
  const bool alpha = comp == 2 || comp == 4;
  const int c = alpha ? 4 : 3;
  int dw = 0, dh = 0, dc = 0;
  stbi_uc* px = stbi_load_from_memory(data, static_cast<int>(size), &dw, &dh, &dc, c);
  if (!px) throw std::invalid_argument(std::string("the image cannot be decoded: ") + stbi_failure_reason());
  std::vector<uint8_t> raw(px, px + static_cast<size_t>(dw) * dh * c);
  stbi_image_free(px);
  int ow = dw, oh = dh;
  const int orientation = jpeg_orientation(data, size);
  if (orientation != 1) raw = orient(raw, dw, dh, c, orientation, &ow, &oh);
  Pixels out;
  out.width = ow;
  out.height = oh;
  if (!alpha) {
    out.rgb = std::move(raw);
    return out;
  }
  out.rgb = over_white(raw, static_cast<size_t>(ow) * oh);
  return out;
}

void target_size(int width, int height, int max_pixels, int* out_width, int* out_height) {
  const double area = std::max<double>(1.0, static_cast<double>(width) * height);
  const double scale = std::min(1.0, std::sqrt(static_cast<double>(max_pixels) / area));
  const int64_t max_cells = std::max<int64_t>(1, max_pixels / (kTokenPx * kTokenPx));
  // Python's round(): half to even, which nearbyint does in the default rounding mode.
  int64_t cw = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(width * scale / 32.0)));
  int64_t ch = std::max<int64_t>(1, static_cast<int64_t>(std::nearbyint(height * scale / 32.0)));
  while (cw * ch > max_cells) {
    if (cw >= ch && cw > 1) --cw;
    else if (ch > 1) --ch;
    else break;
  }
  *out_width = static_cast<int>(cw * kTokenPx);
  *out_height = static_cast<int>(ch * kTokenPx);
}

Pixels resize_bicubic(const Pixels& in, int width, int height) {
  if (width == in.width && height == in.height) return in;
  const Coeffs horiz = coeffs(in.width, width), vert = coeffs(in.height, height);
  // The rows the vertical pass reads, which are all the horizontal pass computes.
  const int first = vert.bounds[0];
  const int last = vert.bounds[static_cast<size_t>(height) * 2 - 2] + vert.bounds[static_cast<size_t>(height) * 2 - 1];
  const uint8_t* src = in.rgb.data();
  int src_w = in.width;
  int row0 = 0;  // the first row of src the vertical pass's bounds count from
  std::vector<uint8_t> temp;
  if (width != in.width) {
    const int rows = last - first;
    temp.resize(static_cast<size_t>(width) * rows * 3);
    for (int yy = 0; yy < rows; ++yy) {
      const uint8_t* r = in.rgb.data() + static_cast<size_t>(yy + first) * in.width * 3;
      for (int xx = 0; xx < width; ++xx) {
        const int xmin = horiz.bounds[static_cast<size_t>(xx) * 2], n = horiz.bounds[static_cast<size_t>(xx) * 2 + 1];
        const int32_t* k = &horiz.kk[static_cast<size_t>(xx) * horiz.ksize];
        int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
        for (int x = 0; x < n; ++x) {
          const uint8_t* p = r + static_cast<size_t>(x + xmin) * 3;
          s0 += p[0] * k[x];
          s1 += p[1] * k[x];
          s2 += p[2] * k[x];
        }
        uint8_t* o = &temp[(static_cast<size_t>(yy) * width + xx) * 3];
        o[0] = clip8(s0);
        o[1] = clip8(s1);
        o[2] = clip8(s2);
      }
    }
    src = temp.data();
    src_w = width;
    row0 = first;
  }
  Pixels out;
  out.width = width;
  out.height = height;
  if (height == in.height) {
    out.rgb = temp.empty() ? in.rgb : std::move(temp);
    return out;
  }
  out.rgb.resize(static_cast<size_t>(width) * height * 3);
  for (int yy = 0; yy < height; ++yy) {
    const int ymin = vert.bounds[static_cast<size_t>(yy) * 2] - row0, n = vert.bounds[static_cast<size_t>(yy) * 2 + 1];
    const int32_t* k = &vert.kk[static_cast<size_t>(yy) * vert.ksize];
    for (int xx = 0; xx < width; ++xx) {
      int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int y = 0; y < n; ++y) {
        const uint8_t* p = src + (static_cast<size_t>(y + ymin) * src_w + xx) * 3;
        s0 += p[0] * k[y];
        s1 += p[1] * k[y];
        s2 += p[2] * k[y];
      }
      uint8_t* o = &out.rgb[(static_cast<size_t>(yy) * width + xx) * 3];
      o[0] = clip8(s0);
      o[1] = clip8(s1);
      o[2] = clip8(s2);
    }
  }
  return out;
}

std::vector<int> token_order(int gh, int gw) {
  std::vector<int> order;
  order.reserve(static_cast<size_t>(gh) * gw);
  for (int ty = 0; ty < gh / 2; ++ty)
    for (int tx = 0; tx < gw / 2; ++tx)
      for (int dy = 0; dy < 2; ++dy)
        for (int dx = 0; dx < 2; ++dx) order.push_back((2 * ty + dy) * gw + 2 * tx + dx);
  return order;
}

namespace {

uint16_t to_bf16(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return static_cast<uint16_t>((u >> 16) | 0x40);
  u += 0x7fffu + ((u >> 16) & 1u);
  return static_cast<uint16_t>(u >> 16);
}
float bf16_value(uint16_t v) {
  const uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint64_t fnv(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

}  // namespace

Image patchify(const Pixels& pixels) {
  const int W = pixels.width, Hh = pixels.height;
  if (W <= 0 || Hh <= 0 || W % kTokenPx || Hh % kTokenPx)
    throw std::invalid_argument("image sides must be whole multiples of 32 px, not " + std::to_string(W) + "x" +
                                std::to_string(Hh));
  // (v / 255 - 0.5) / 0.5 in float32, then bf16: the training's patches as its tower casts them.
  uint16_t value[256];
  for (int v = 0; v < 256; ++v) value[v] = to_bf16((static_cast<float>(v) / 255.0f - 0.5f) / 0.5f);
  Image im;
  im.width = W;
  im.height = Hh;
  im.tokens = (W / kTokenPx) * (Hh / kTokenPx);
  im.patches.reserve(static_cast<size_t>(W / kPatchPx) * (Hh / kPatchPx) * kPatchDim);
  for (int y0 = 0; y0 < Hh; y0 += kTileMaxPx) {
    const int th = std::min(kTileMaxPx, Hh - y0);
    for (int x0 = 0; x0 < W; x0 += kTileMaxPx) {
      const int tw = std::min(kTileMaxPx, W - x0);
      Image::Tile t{th / kPatchPx, tw / kPatchPx};
      for (int raster : token_order(t.gh, t.gw)) {
        const int py = y0 + (raster / t.gw) * kPatchPx, px = x0 + (raster % t.gw) * kPatchPx;
        for (int dy = 0; dy < kPatchPx; ++dy) {
          const uint8_t* row = pixels.rgb.data() + (static_cast<size_t>(py + dy) * W + px) * 3;
          for (int i = 0; i < kPatchPx * 3; ++i) im.patches.push_back(value[row[i]]);
        }
      }
      im.tiles.push_back(t);
    }
  }
  uint64_t h = 1469598103934665603ull;
  const int32_t dims[2] = {W, Hh};
  h = fnv(h, dims, sizeof dims);
  im.digest = fnv(h, im.patches.data(), im.patches.size() * 2);
  return im;
}

std::shared_ptr<const Image> prepare(const uint8_t* data, size_t size, int max_pixels) {
  Pixels px = decode_image(data, size);
  int w = 0, h = 0;
  target_size(px.width, px.height, max_pixels, &w, &h);
  const int sw = px.width, sh = px.height;
  if (w != px.width || h != px.height) px = resize_bicubic(px, w, h);
  auto im = std::make_shared<Image>(patchify(px));
  im->source_width = sw;
  im->source_height = sh;
  return im;
}

std::vector<uint16_t> position_rows(const uint16_t* table, int side, int dim, int gh, int gw) {
  // upsample_bilinear2d_aa's weights (aten/src/ATen/native/cuda/UpSample.cuh, in float as the reference's CUDA
  // forward computes them) for one axis: per output position its first input, its count and its weights.
  struct Axis {
    std::vector<int> start, count;
    std::vector<float> w;
    int k = 0;
  };
  auto axis = [](int in, int out) {
    Axis a;
    const float scale = static_cast<float>(in) / static_cast<float>(out);
    const float support = scale >= 1.0f ? 1.0f * scale : 1.0f;  // interp_size 2: (2 * 0.5) * scale, or 2 * 0.5
    const float invscale = scale >= 1.0f ? 1.0f / scale : 1.0f;
    a.k = static_cast<int>(std::ceil(support)) * 2 + 1;
    a.start.resize(static_cast<size_t>(out));
    a.count.resize(static_cast<size_t>(out));
    a.w.assign(static_cast<size_t>(out) * a.k, 0.0f);
    for (int i = 0; i < out; ++i) {
      const float center = scale * (static_cast<float>(i) + 0.5f);
      const int xmin = std::max(static_cast<int>(center - support + 0.5f), 0);
      const int xsize = std::min(static_cast<int>(center + support + 0.5f), in) - xmin;
      const float xmin_m_center = static_cast<float>(xmin) - center;
      float total = 0.0f;
      float* w = &a.w[static_cast<size_t>(i) * a.k];
      for (int j = 0; j < xsize; ++j) {
        float x = (static_cast<float>(j) + xmin_m_center + 0.5f) * invscale;
        if (x < 0.0f) x = -x;
        const float v = x < 1.0f ? 1.0f - x : 0.0f;
        w[j] = v;
        total += v;
      }
      if (total != 0.0f)
        for (int j = 0; j < xsize; ++j) w[j] /= total;
      a.start[static_cast<size_t>(i)] = xmin;
      a.count[static_cast<size_t>(i)] = xsize;
    }
    return a;
  };
  const Axis ay = axis(side, gh), ax = axis(side, gw);
  std::vector<float> src(static_cast<size_t>(side) * side);
  std::vector<float> rows(static_cast<size_t>(ay.k));
  const std::vector<int> order = token_order(gh, gw);
  std::vector<int> slot(order.size());  // raster index -> token-order row
  for (size_t i = 0; i < order.size(); ++i) slot[static_cast<size_t>(order[i])] = static_cast<int>(i);
  std::vector<uint16_t> out(static_cast<size_t>(gh) * gw * dim);
  for (int c = 0; c < dim; ++c) {
    for (int p = 0; p < side * side; ++p) src[static_cast<size_t>(p)] = bf16_value(table[static_cast<size_t>(p) * dim + c]);
    for (int oy = 0; oy < gh; ++oy) {
      const int y0 = ay.start[static_cast<size_t>(oy)], ny = ay.count[static_cast<size_t>(oy)];
      const float* wy = &ay.w[static_cast<size_t>(oy) * ay.k];
      for (int ox = 0; ox < gw; ++ox) {
        const int x0 = ax.start[static_cast<size_t>(ox)], nx = ax.count[static_cast<size_t>(ox)];
        const float* wx = &ax.w[static_cast<size_t>(ox) * ax.k];
        // Each row across the width, then the rows down the height; sums in order, multiply-adds fused as the
        // CUDA kernel's are.
        for (int y = 0; y < ny; ++y) {
          const float* r = &src[static_cast<size_t>(y0 + y) * side + x0];
          float t = r[0] * wx[0];
          for (int x = 1; x < nx; ++x) t = std::fma(r[x], wx[x], t);
          rows[static_cast<size_t>(y)] = t;
        }
        float v = rows[0] * wy[0];
        for (int y = 1; y < ny; ++y) v = std::fma(rows[static_cast<size_t>(y)], wy[y], v);
        out[static_cast<size_t>(slot[static_cast<size_t>(oy * gw + ox)]) * dim + c] = to_bf16(v);
      }
    }
  }
  return out;
}

}  // namespace lx::vision
