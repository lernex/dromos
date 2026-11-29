// Images in OpenAI chat messages: image_url parts (data: URLs and http(s) URLs) read into bytes, and the message text
// laid out around them as Metis-1.7 was trained to read it (docs/METIS17.md, "Images").
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "model/image.h"

namespace lx::server {

struct ImageLimits {
  int max_images = 16;                    // per request
  size_t max_bytes = 32u << 20;           // per image, as sent (the file, before decoding)
  long fetch_timeout_seconds = 20;        // per http(s) image
  bool fetch_urls = true;                 // http(s) URLs; data: URLs are always read
  int max_pixels = 1 << 20;               // the budget an image is resized to (model/image.h, target_size)
};

// The bytes an image_url names: a data: URL's base64 payload, or the body of an http(s) GET. Throws
// std::invalid_argument with a plain reason (a bad URL, an HTTP error, too large, URLs off).
std::vector<uint8_t> read_image_url(const std::string& url, const ImageLimits& limits);

// Base64 (standard or URL-safe alphabet, padding optional, whitespace skipped) to bytes; false when it is not base64.
bool base64_decode(std::string_view text, std::vector<uint8_t>& out);

// Python's str.strip(): Unicode whitespace off both ends of UTF-8 text.
std::string strip_whitespace(std::string_view text);

// The text that stands for one image in a rendered prompt, before its <|image_pad|> is widened to the image's tokens.
constexpr const char* kImageMarker = "<|vision_start|><|image_pad|><|vision_end|>";

// A tokenized prompt's <|image_pad|> tokens (one per kImageMarker) widened to each image's tokens, in order. Throws
// std::invalid_argument when the prompt holds another number of them than there are images (text that wrote one).
void widen_image_pads(std::vector<int32_t>& prompt, int32_t pad,
                      const std::vector<std::shared_ptr<const lx::vision::Image>>& images);

}  // namespace lx::server
