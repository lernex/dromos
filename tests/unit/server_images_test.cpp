// Images in OpenAI chat messages (server/images.h): data: URLs and their base64, Python's str.strip() on the text around
// an image, and the widening of each image's one <|image_pad|> to its tokens.
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "doctest.h"
#include "model/image.h"
#include "server/images.h"

using namespace lx::server;

TEST_CASE("server images: base64 in both alphabets, padding optional, whitespace skipped") {
  std::vector<uint8_t> out;
  REQUIRE(base64_decode("aGVsbG8gd29ybGQ=", out));
  CHECK(std::string(out.begin(), out.end()) == "hello world");
  REQUIRE(base64_decode("aGVsbG8gd29ybGQ", out));
  CHECK(std::string(out.begin(), out.end()) == "hello world");
  REQUIRE(base64_decode("aGVs\nbG8g\r\nd29y bGQ=", out));
  CHECK(std::string(out.begin(), out.end()) == "hello world");
  REQUIRE(base64_decode("-_8=", out));  // URL-safe: 0xfb 0xff
  CHECK(out == std::vector<uint8_t>{0xfb, 0xff});
  REQUIRE(base64_decode("+/8=", out));
  CHECK(out == std::vector<uint8_t>{0xfb, 0xff});
  CHECK_FALSE(base64_decode("@@@", out));
  CHECK_FALSE(base64_decode("aGVsbG8=aGVs", out));  // data after the padding
  CHECK_FALSE(base64_decode("aGVsb", out));         // a lone trailing character
}

TEST_CASE("server images: data URLs are read, other schemes refused with a reason") {
  ImageLimits limits;
  CHECK(read_image_url("data:image/png;base64,aGVsbG8=", limits) == std::vector<uint8_t>{'h', 'e', 'l', 'l', 'o'});
  CHECK_THROWS_AS(read_image_url("data:image/png,hello", limits), std::invalid_argument);  // not base64
  CHECK_THROWS_AS(read_image_url("data:image/png;base64", limits), std::invalid_argument);  // no comma
  CHECK_THROWS_AS(read_image_url("data:image/png;base64,", limits), std::invalid_argument);  // empty
  CHECK_THROWS_AS(read_image_url("ftp://example.com/a.png", limits), std::invalid_argument);
  CHECK_THROWS_AS(read_image_url("file:///etc/passwd", limits), std::invalid_argument);
  limits.fetch_urls = false;
  CHECK_THROWS_WITH_AS(read_image_url("https://example.com/a.png", limits),
                       "this server reads images from data: URLs only", std::invalid_argument);
  limits.max_bytes = 4;
  CHECK_THROWS_AS(read_image_url("data:image/png;base64,aGVsbG8gd29ybGQ=", limits), std::invalid_argument);
}

TEST_CASE("server images: strip_whitespace is Python's str.strip()") {
  CHECK(strip_whitespace("  hello \n") == "hello");
  CHECK(strip_whitespace("\t\x0b\x0c\x1c\x1f a b \r") == "a b");
  CHECK(strip_whitespace("\xc2\xa0x\xc2\x85") == "x");              // U+00A0, U+0085
  CHECK(strip_whitespace("\xe3\x80\x80x\xe2\x80\x89") == "x");      // U+3000, U+2009
  CHECK(strip_whitespace("\xe2\x80\x8bx") == "\xe2\x80\x8bx");      // U+200B is not whitespace
  CHECK(strip_whitespace("\xc3\xa9") == "\xc3\xa9");                // a letter whose bytes are not spaces
  CHECK(strip_whitespace(" \n ").empty());
  CHECK(strip_whitespace("").empty());
}

TEST_CASE("server images: each image's pad widens to its tokens, in order") {
  auto image = [](int tokens) {
    auto im = std::make_shared<lx::vision::Image>();
    im->tokens = tokens;
    return std::shared_ptr<const lx::vision::Image>(im);
  };
  const int32_t pad = 36;
  std::vector<int32_t> prompt = {9, 35, pad, 37, 35, pad, 37, 100, 11};
  widen_image_pads(prompt, pad, {image(3), image(2)});
  CHECK(prompt == std::vector<int32_t>{9, 35, pad, pad, pad, 37, 35, pad, pad, 37, 100, 11});

  std::vector<int32_t> text = {9, 100, 11};
  widen_image_pads(text, pad, {});
  CHECK(text == std::vector<int32_t>{9, 100, 11});

  std::vector<int32_t> extra = {9, pad, pad, 11};  // text that wrote a pad of its own
  CHECK_THROWS_AS(widen_image_pads(extra, pad, {image(4)}), std::invalid_argument);
  std::vector<int32_t> none = {9, 11};
  CHECK_THROWS_AS(widen_image_pads(none, pad, {image(4)}), std::invalid_argument);
}
