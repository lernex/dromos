// An image as Metis-1.7's vision tower sees it: decoded, turned upright, flattened onto white, resized to whole
// 32 px cells the way post-training's image observations were (PIL's bicubic, at most max_pixels), cut into tiles of at
// most 512 x 512 and those into 16 x 16 patches (docs/METIS17.md, "Images").
//
// One LLM token covers a 32 x 32 cell: the tower's 2 x 2 pixel-unshuffle folds four 16 px patches into one token.
// Within a tile the patches here are in token order (each cell's four patches together, top-left, top-right,
// bottom-left, bottom-right, the cells row by row), not raster order: attention within a tile is blind to the order,
// so the tower's output is then already unshuffled, and the projector reads it as rows of four patches.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace lx::vision {

constexpr int kPatchPx = 16;
constexpr int kTokenPx = 32;
constexpr int kTileMaxPx = 512;
constexpr int kPatchDim = kPatchPx * kPatchPx * 3;  // 768 values: rows, columns, channels
// Post-training's default budget for an image (ImageObservation.from_bytes): 1,048,576 pixels, 1,024 tokens.
constexpr int kDefaultMaxPixels = 1 << 20;

// 8-bit RGB, row-major, 3 bytes a pixel.
struct Pixels {
  int width = 0, height = 0;
  std::vector<uint8_t> rgb;
};

// Decodes PNG, JPEG, GIF (the first frame), BMP, TGA or PNM bytes (stb_image), or a still WEBP (libwebp, loaded at the
// first one: the system's, or the file LX_LIBWEBP names), into RGB: the EXIF orientation applied (JPEG), and any alpha
// composited over white, as PIL's paste of the image over a white canvas with its alpha as the mask rounds
// it. Throws std::invalid_argument with a plain reason for anything else.
Pixels decode_image(const uint8_t* data, size_t size);

// The stored size of a w x h image: scaled by sqrt(max_pixels / (w h)) when larger, each side rounded (half to even)
// to whole 32 px cells, at least one, and cells taken off the longer side until the image is within max_pixels.
void target_size(int width, int height, int max_pixels, int* out_width, int* out_height);

// PIL's Image.resize(..., BICUBIC) on 8-bit RGB: the separable cubic (a = -0.5) with the filter widened by the scale
// when shrinking, coefficients in 22-bit fixed point, the horizontal pass first, bit for bit.
Pixels resize_bicubic(const Pixels& in, int width, int height);

// One image ready for the tower.
struct Image {
  int width = 0, height = 0;   // the stored size: whole 32 px cells
  int source_width = 0, source_height = 0;
  int tokens = 0;              // (width / 32) * (height / 32)
  struct Tile {
    int gh = 0, gw = 0;        // patches down and across (even)
  };
  std::vector<Tile> tiles;     // row-major 512 px boxes
  std::vector<uint16_t> patches;  // bf16 [patches, 768] in token order, tile by tile: (v / 255 - 0.5) / 0.5
  uint64_t digest = 0;         // of the size and the patches: equal digests, equal embeddings
  int patch_count() const { return static_cast<int>(patches.size() / kPatchDim); }
};

// The tiles, patches and digest of an image already at its stored size (both sides whole 32 px cells).
Image patchify(const Pixels& pixels);

// decode_image, target_size, resize_bicubic when the size changes, and patchify.
std::shared_ptr<const Image> prepare(const uint8_t* data, size_t size, int max_pixels = kDefaultMaxPixels);

// The 16 x 16 position table of the tower resized to a tile's (gh, gw) patch grid, as F.interpolate(bilinear,
// align_corners=False, antialias=True) does it in float32 (the width first, then the height), rounded to bf16, and
// its rows put in token order. table is bf16 [side * side, dim].
std::vector<uint16_t> position_rows(const uint16_t* table, int side, int dim, int gh, int gw);

// The rows of a tile in token order: entry i is the raster index (y * gw + x) of the patch at token-order position i.
std::vector<int> token_order(int gh, int gw);

}  // namespace lx::vision
