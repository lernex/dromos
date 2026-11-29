// Image preparation for Metis-1.7's vision tower (model/image.h): the stored size against post-training's rule
// (values from its Python, Python's round being half to even), the token order, the tiles, the position table at its
// own size, and the resize on images whose answer is known. tools/m17_vision_check.py compares whole images with PIL.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <utility>
#include <vector>

#include "doctest.h"
#include "model/image.h"

using namespace lx::vision;

TEST_CASE("image: the stored size follows post-training's budget and rounding") {
  struct Case {
    int w, h, max_pixels, ow, oh;
  };
  const Case cases[] = {
      {1448, 938, 1 << 20, 1248, 832}, {625, 833, 1 << 20, 640, 832},   {726, 1536, 1 << 20, 704, 1472},
      {150, 97, 1 << 20, 160, 96},     {16, 16, 1 << 20, 32, 32},       {48, 48, 1 << 20, 64, 64},
      {80, 80, 1 << 20, 64, 64},       {1024, 1024, 1 << 20, 1024, 1024}, {4000, 3000, 1 << 20, 1152, 896},
      {10000, 100, 1 << 20, 9984, 96}, {1, 5000, 1 << 20, 32, 4992},    {1152, 180, 1 << 20, 1152, 192},
      {1046, 785, 1 << 20, 1056, 800}, {1448, 938, 262144, 608, 416},
  };
  for (const Case& c : cases) {
    int w = 0, h = 0;
    target_size(c.w, c.h, c.max_pixels, &w, &h);
    CAPTURE(c.w);
    CAPTURE(c.h);
    CHECK(w == c.ow);
    CHECK(h == c.oh);
  }
}

TEST_CASE("image: token order puts each cell's four patches together") {
  const std::vector<int> o = token_order(4, 6);
  REQUIRE(o.size() == 24);
  // Cell (0, 0): patches (0,0) (0,1) (1,0) (1,1) of the 6-wide raster.
  CHECK(o[0] == 0);
  CHECK(o[1] == 1);
  CHECK(o[2] == 6);
  CHECK(o[3] == 7);
  // Cell (0, 1) next, then the second row of cells.
  CHECK(o[4] == 2);
  CHECK(o[12] == 12);
  CHECK(o[23] == 23);
  std::vector<int> seen(24, 0);
  for (int i : o) seen[static_cast<size_t>(i)]++;
  for (int s : seen) CHECK(s == 1);
}

TEST_CASE("image: tiles of 512 px, row-major, and one token per 32 px cell") {
  Pixels p;
  p.width = 1248;
  p.height = 832;
  p.rgb.assign(static_cast<size_t>(p.width) * p.height * 3, 128);
  const Image im = patchify(p);
  CHECK(im.tokens == (1248 / 32) * (832 / 32));
  REQUIRE(im.tiles.size() == 6);
  CHECK(im.tiles[0].gh == 32);
  CHECK(im.tiles[0].gw == 32);
  CHECK(im.tiles[2].gw == (1248 - 1024) / 16);
  CHECK(im.tiles[3].gh == (832 - 512) / 16);
  CHECK(im.patch_count() == im.tokens * 4);
  // 128 is (128 / 255 - 0.5) / 0.5 = 0.0039215..., bf16 0x3b81 (torch rounds it the same).
  CHECK(im.patches[0] == 0x3b81);
  Pixels odd = p;
  odd.width = 1250;
  CHECK_THROWS_AS(patchify(odd), std::invalid_argument);
}

TEST_CASE("image: the position table at its own size is the table, in token order") {
  const int side = 16, dim = 8;
  std::vector<uint16_t> table(static_cast<size_t>(side) * side * dim);
  for (size_t i = 0; i < table.size(); ++i) table[i] = static_cast<uint16_t>(0x3f80 + (i % 97));  // bf16 1 + small steps
  const std::vector<uint16_t> rows = position_rows(table.data(), side, dim, side, side);
  const std::vector<int> order = token_order(side, side);
  REQUIRE(rows.size() == table.size());
  for (int t = 0; t < side * side; ++t)
    CHECK(std::memcmp(&rows[static_cast<size_t>(t) * dim], &table[static_cast<size_t>(order[static_cast<size_t>(t)]) * dim],
                      dim * 2) == 0);
}

TEST_CASE("image: the bicubic resize keeps a flat image flat and is the identity at the same size") {
  Pixels p;
  p.width = 37;
  p.height = 23;
  p.rgb.resize(static_cast<size_t>(p.width) * p.height * 3);
  for (size_t i = 0; i < p.rgb.size(); ++i) p.rgb[i] = static_cast<uint8_t>((i * 37) % 251);
  const Pixels same = resize_bicubic(p, p.width, p.height);
  CHECK(same.rgb == p.rgb);
  Pixels flat = p;
  std::fill(flat.rgb.begin(), flat.rgb.end(), 200);
  for (const auto& [w, h] : {std::pair{64, 32}, std::pair{10, 7}, std::pair{96, 96}}) {
    const Pixels r = resize_bicubic(flat, w, h);
    REQUIRE(r.rgb.size() == static_cast<size_t>(w) * h * 3);
    for (uint8_t v : r.rgb) CHECK(v == 200);
  }
}

TEST_CASE("image: undecodable bytes are refused with a reason") {
  const uint8_t junk[] = {1, 2, 3, 4, 5, 6, 7, 8};
  CHECK_THROWS_AS(decode_image(junk, sizeof junk), std::invalid_argument);
}
