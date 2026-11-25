#include "text/pretokenize.h"

#include "text/unicode.h"
#include "text/utf8.h"

namespace lx::text {
namespace {

// [^\s\p{L}\p{N}]: the other-character run. It takes marks in both patterns, since a mark is not a letter there.
bool is_other(uint32_t cp) { return !uni::is_regex_space(cp) && !uni::is_letter(cp) && !uni::is_number(cp); }

// The scanner of one pattern over one piece of text. Its letter runs are \p{L} for the GPT-2 pattern and
// [\p{L}\p{M}] for the Metis-1.7 one. A piece is scanned on its own: a lookahead sees its end, as tokenizers' Split
// sees the end of each piece it is applied to.
class Scanner {
 public:
  Scanner(std::string_view s, bool marks_are_letters) : s_(s), marks_(marks_are_letters) {}

  // The length of the match at i (i < size). Every character matches something, so it is never 0.
  size_t match_at(size_t i) const;

 private:
  bool letter(uint32_t cp) const { return uni::is_letter(cp) || (marks_ && uni::is_mark(cp)); }

  // The end of the run of characters from i that satisfy pred.
  template <typename Pred>
  size_t run_end(size_t i, Pred pred) const {
    size_t len = 0;
    while (i < s_.size() && pred(utf8_decode(s_, i, len))) i += len;
    return i;
  }

  std::string_view s_;
  bool marks_;
};

size_t Scanner::match_at(size_t i) const {
  // 's|'t|'re|'ve|'m|'ll|'d
  if (s_[i] == '\'' && i + 1 < s_.size()) {
    const char a = s_[i + 1];
    if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
    if (i + 2 < s_.size()) {
      const char b = s_[i + 2];
      if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
    }
  }
  // ` ?[letters]+`, ` ?\p{N}+`, ` ?[^\s\p{L}\p{N}]+`: an optional single space, then a run of one class. The letter
  // alternative comes first, so a mark that starts a run is a letter in the Metis pattern and other in the GPT-2 one.
  const size_t j = s_[i] == ' ' ? i + 1 : i;
  if (j < s_.size()) {
    size_t len = 0;
    const uint32_t cp = utf8_decode(s_, j, len);
    if (letter(cp)) return run_end(j, [this](uint32_t c) { return letter(c); }) - i;
    if (uni::is_number(cp)) return run_end(j, [](uint32_t c) { return uni::is_number(c); }) - i;
    if (is_other(cp)) return run_end(j, [](uint32_t c) { return is_other(c); }) - i;
  }
  // \s+(?!\S), then \s+: a run of whitespace that a non-space follows gives back its last character when it has more
  // than one; a single whitespace character is a run of its own.
  size_t end = i, last_len = 0, count = 0;
  while (end < s_.size()) {
    size_t l = 0;
    if (!uni::is_regex_space(utf8_decode(s_, end, l))) break;
    last_len = l;
    end += l;
    ++count;
  }
  if (count == 0) {  // unreachable: every character is a letter, a number, other or whitespace
    size_t len = 0;
    utf8_decode(s_, i, len);
    return len;
  }
  if (end == s_.size()) return end - i;  // nothing follows, so the lookahead holds
  if (count >= 2) return end - last_len - i;
  return end - i;
}

void push(std::vector<std::pair<uint32_t, uint32_t>>& pieces, size_t begin, size_t end) {
  pieces.emplace_back(static_cast<uint32_t>(begin), static_cast<uint32_t>(end));
}

// The Metis-1.7 split pattern over one piece, with the piece's offset in the text added to its ranges.
void split_metis17(std::string_view piece, size_t base, std::vector<std::pair<uint32_t, uint32_t>>& pieces) {
  const Scanner scanner(piece, true);
  for (size_t i = 0; i < piece.size();) {
    const size_t n = scanner.match_at(i);
    push(pieces, base + i, base + i + n);
    i += n;
  }
}

// Digits(individual_digits): each numeric character (char::is_numeric, which is \p{N}) is a piece of its own, and the
// text between two of them is a piece. Then the split pattern runs on every piece.
void metis17(std::string_view s, std::vector<std::pair<uint32_t, uint32_t>>& pieces) {
  size_t start = 0;
  size_t i = 0;
  while (i < s.size()) {
    size_t len = 0;
    const uint32_t cp = utf8_decode(s, i, len);
    if (uni::is_number(cp)) {
      if (i > start) split_metis17(s.substr(start, i - start), start, pieces);
      push(pieces, i, i + len);
      start = i + len;
    }
    i += len;
  }
  if (start < s.size()) split_metis17(s.substr(start), start, pieces);
}

}  // namespace

void pretokenize(std::string_view s, PreTokenizer kind, std::vector<std::pair<uint32_t, uint32_t>>& pieces) {
  if (kind == PreTokenizer::kMetis17) {
    metis17(s, pieces);
    return;
  }
  const Scanner scanner(s, false);
  size_t i = 0;
  while (i < s.size()) {
    const size_t n = scanner.match_at(i);  // at least one character: every character matches something
    push(pieces, i, i + n);
    i += n;
  }
}

}  // namespace lx::text
