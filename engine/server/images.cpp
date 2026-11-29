#include "server/images.h"

#include <algorithm>
#include <cctype>
#include <stdexcept>

#include "core/http.h"

namespace lx::server {
namespace {

int b64_value(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+' || c == '-') return 62;
  if (c == '/' || c == '_') return 63;
  return -1;
}

// The length in bytes of the UTF-8 whitespace character at text[i], or 0 when there is none there (Python's
// str.isspace: the ASCII ones and 0x1c-0x1f, U+0085, U+00A0, U+1680, U+2000-U+200A, U+2028, U+2029, U+202F,
// U+205F, U+3000).
size_t space_at(std::string_view t, size_t i) {
  const auto b = [&](size_t k) { return k < t.size() ? static_cast<unsigned char>(t[k]) : 0u; };
  const unsigned c = b(i);
  if (c == ' ' || (c >= 0x09 && c <= 0x0d) || (c >= 0x1c && c <= 0x1f)) return 1;
  if (c == 0xc2 && (b(i + 1) == 0x85 || b(i + 1) == 0xa0)) return 2;
  if (c == 0xe1 && b(i + 1) == 0x9a && b(i + 2) == 0x80) return 3;
  if (c == 0xe2 && b(i + 1) == 0x80 && ((b(i + 2) >= 0x80 && b(i + 2) <= 0x8a) || b(i + 2) == 0xa8 || b(i + 2) == 0xa9 ||
                                        b(i + 2) == 0xaf))
    return 3;
  if (c == 0xe2 && b(i + 1) == 0x81 && b(i + 2) == 0x9f) return 3;
  if (c == 0xe3 && b(i + 1) == 0x80 && b(i + 2) == 0x80) return 3;
  return 0;
}

// The length of the whitespace character that ends at text[end) (whose last byte is text[end - 1]), or 0.
size_t space_before(std::string_view t, size_t end) {
  for (size_t n = 1; n <= 3 && n <= end; ++n)
    if (space_at(t, end - n) == n) return n;
  return 0;
}

}  // namespace

bool base64_decode(std::string_view text, std::vector<uint8_t>& out) {
  out.clear();
  out.reserve(text.size() / 4 * 3);
  uint32_t acc = 0;
  int bits = 0;
  bool padded = false;
  for (const char ch : text) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (std::isspace(c)) continue;
    if (c == '=') {
      padded = true;
      continue;
    }
    if (padded) return false;  // data after the padding
    const int v = b64_value(c);
    if (v < 0) return false;
    acc = (acc << 6) | static_cast<uint32_t>(v);
    bits += 6;
    if (bits >= 8) {
      bits -= 8;
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
    }
  }
  return bits < 6;  // a lone trailing character is not base64
}

std::string strip_whitespace(std::string_view t) {
  size_t a = 0, b = t.size();
  while (a < b) {
    const size_t n = space_at(t, a);
    if (!n) break;
    a += n;
  }
  while (b > a) {
    const size_t n = space_before(t, b);
    if (!n) break;
    b -= n;
  }
  return std::string(t.substr(a, b - a));
}

std::vector<uint8_t> read_image_url(const std::string& url, const ImageLimits& limits) {
  if (url.rfind("data:", 0) == 0) {
    // data:[<media type>][;base64],<data>
    const size_t comma = url.find(',');
    if (comma == std::string::npos) throw std::invalid_argument("the image's data URL has no ',' before its data");
    const std::string head = url.substr(5, comma - 5);
    if (head.size() < 7 || head.compare(head.size() - 7, 7, ";base64") != 0)
      throw std::invalid_argument("the image's data URL is not base64 (data:image/...;base64,...)");
    const std::string_view payload(url.data() + comma + 1, url.size() - comma - 1);
    if (payload.size() / 4 * 3 > limits.max_bytes + 3)
      throw std::invalid_argument("the image is larger than " + std::to_string(limits.max_bytes >> 20) + " MB");
    std::vector<uint8_t> bytes;
    if (!base64_decode(payload, bytes)) throw std::invalid_argument("the image's data URL holds invalid base64");
    if (bytes.empty()) throw std::invalid_argument("the image's data URL is empty");
    return bytes;
  }
  const bool web = url.rfind("http://", 0) == 0 || url.rfind("https://", 0) == 0;
  if (!web) throw std::invalid_argument("an image_url must be a data: URL or an http(s) URL");
  if (!limits.fetch_urls) throw std::invalid_argument("this server reads images from data: URLs only");
  if (!lx::http::available()) throw std::invalid_argument("this server cannot fetch image URLs: no libcurl on the system");
  std::vector<uint8_t> bytes;
  bool too_large = false;
  lx::http::Response r;
  try {
    r = lx::http::get(
        url, {},
        [&](const char* data, size_t size, const lx::http::Response&) {
          if (bytes.size() + size > limits.max_bytes) {
            too_large = true;
            return false;
          }
          bytes.insert(bytes.end(), data, data + size);
          return true;
        },
        limits.fetch_timeout_seconds);
  } catch (const std::exception& e) {
    if (!too_large) throw std::invalid_argument(std::string("the image URL could not be fetched: ") + e.what());
  }
  if (too_large) throw std::invalid_argument("the image is larger than " + std::to_string(limits.max_bytes >> 20) + " MB");
  if (r.status != 200) throw std::invalid_argument("the image URL answered HTTP " + std::to_string(r.status));
  if (bytes.empty()) throw std::invalid_argument("the image URL's body is empty");
  return bytes;
}

void widen_image_pads(std::vector<int32_t>& prompt, int32_t pad,
                      const std::vector<std::shared_ptr<const lx::vision::Image>>& images) {
  const size_t pads = static_cast<size_t>(std::count(prompt.begin(), prompt.end(), pad));
  if (pads != images.size()) throw std::invalid_argument("the messages' text holds <|image_pad|>, which only images may");
  if (pads == 0) return;
  std::vector<int32_t> ids;
  size_t k = 0;
  for (const int32_t id : prompt) {
    if (id != pad) {
      ids.push_back(id);
      continue;
    }
    ids.insert(ids.end(), static_cast<size_t>(images[k]->tokens), pad);
    ++k;
  }
  prompt = std::move(ids);
}

}  // namespace lx::server
