// The pre-tokenizers of the Metis tokenizer.json files, matched by hand over the code points of valid UTF-8
// instead of through a regex engine. Two pipelines, as tokenizers runs them:
//
//   kGpt2:    ByteLevel with use_regex (Metis-1.6): the GPT-2 pattern
//             's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//   kMetis17: Sequence[Digits(individual_digits), Split(pattern, Isolated), ByteLevel(use_regex false)] (Metis-1.7):
//             Digits cuts every numeric character out as a piece of its own, then the pattern
//             's|'t|'re|'ve|'m|'ll|'d| ?[\p{L}\p{M}]+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
//             runs on each piece separately (so a lookahead sees the end of a piece, not of the text).
//             ByteLevel without a regex only maps bytes, which the BPE does.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <utility>
#include <vector>

namespace lx::text {

enum class PreTokenizer : uint8_t { kGpt2, kMetis17 };

// Appends the [begin, end) byte ranges of the pieces of s, in order, covering all of s.
void pretokenize(std::string_view s, PreTokenizer kind, std::vector<std::pair<uint32_t, uint32_t>>& pieces);

}  // namespace lx::text
