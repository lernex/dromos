#include <doctest/doctest.h>

#include <cstdint>
#include <vector>

#include "runtime/think_close.h"

using lx::runtime::ThinkClose;

namespace {

// Metis-1.7's ids: <|endoftext|> and <|end|> end a turn, <|think_end|> ends the reasoning.
constexpr int32_t kEndOfText = 0, kEnd = 11, kThinkEnd = 16;
constexpr int32_t kWord = 4242;

ThinkClose open_reasoning() { return ThinkClose(kThinkEnd, {kEndOfText, kEnd}); }

}  // namespace

TEST_CASE("an end of turn inside the reasoning becomes the reasoning's end") {
  ThinkClose t = open_reasoning();
  CHECK(t.open());
  CHECK(t.take(kWord) == kWord);
  CHECK(t.open());
  CHECK(t.replaces(kEnd));
  CHECK(t.take(kEnd) == kThinkEnd);
  CHECK(t.wrote());
  CHECK_FALSE(t.open());
}

TEST_CASE("it happens once: the end of turn after it ends the reply") {
  ThinkClose t = open_reasoning();
  CHECK(t.take(kEnd) == kThinkEnd);
  CHECK_FALSE(t.replaces(kEnd));
  CHECK(t.take(kEnd) == kEnd);
  CHECK(t.take(kEndOfText) == kEndOfText);
  CHECK(t.wrote());
}

TEST_CASE("every end-of-turn id counts, the first one that comes") {
  ThinkClose t = open_reasoning();
  CHECK(t.take(kEndOfText) == kThinkEnd);
  CHECK(t.wrote());
}

TEST_CASE("a reply that closes its own reasoning is left alone") {
  ThinkClose t = open_reasoning();
  CHECK(t.take(kWord) == kWord);
  CHECK(t.take(kThinkEnd) == kThinkEnd);
  CHECK_FALSE(t.open());
  CHECK_FALSE(t.wrote());
  CHECK(t.take(kWord) == kWord);
  CHECK(t.take(kEnd) == kEnd);
  CHECK_FALSE(t.wrote());
}

TEST_CASE("a reply with no reasoning never has a token written into it") {
  ThinkClose t;
  CHECK_FALSE(t.open());
  CHECK_FALSE(t.replaces(kEnd));
  CHECK(t.take(kEnd) == kEnd);
  CHECK_FALSE(t.wrote());
}

TEST_CASE("a format with no token for the reasoning's end is left alone") {
  // metis-chat/v1 closes its reasoning with the text "</think>", which is no one token: the tokenizer answers -1.
  ThinkClose t(-1, {kEndOfText, kEnd});
  CHECK_FALSE(t.open());
  CHECK(t.take(kEnd) == kEnd);
  CHECK_FALSE(t.wrote());
}

TEST_CASE("with no end-of-turn ids there is nothing to take") {
  ThinkClose t(kThinkEnd, {});
  CHECK_FALSE(t.open());
  CHECK(t.take(kEnd) == kEnd);
}

TEST_CASE("the reasoning's end is never read as an end of turn, even when a tokenizer lists it as one") {
  ThinkClose t(kThinkEnd, {kEnd, kThinkEnd});
  CHECK_FALSE(t.replaces(kThinkEnd));
  CHECK(t.take(kThinkEnd) == kThinkEnd);
  CHECK_FALSE(t.wrote());
  CHECK_FALSE(t.open());
}
