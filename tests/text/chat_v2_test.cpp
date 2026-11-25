// metis-chat v2 (Metis-1.7): the chat format read from a template, and the output parser's reading of its reasoning and
// tool-call markers. A v2 reply must parse exactly as the same reply written in v1's markers does, whole and in pieces of
// any size: the markup of a call is the same in both, and only the reasoning's end and the call's end differ.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "doctest/doctest.h"
#include "support.h"
#include "text/chat_format.h"
#include "text/tokenizer.h"

using lx::text::ChatFormat;
using lx::text::OutputParser;
using lx::text::chat_format_of;

namespace {

struct Parsed {
  std::string reasoning, content;
  std::vector<std::pair<std::string, std::string>> calls;  // (name, arguments_json)
};

bool same(const Parsed& a, const Parsed& b) {
  return a.reasoning == b.reasoning && a.content == b.content && a.calls == b.calls;
}

// The whole output, pushed in pieces of `chunk` bytes, then finished.
Parsed parse(const std::string& text, bool thinking, const ChatFormat& format, size_t chunk = 0,
             std::string_view tools = "") {
  OutputParser parser(thinking, tools, format);
  Parsed out;
  auto take = [&out](const OutputParser::Delta& d) {
    out.reasoning += d.reasoning;
    out.content += d.content;
    for (const auto& c : d.tool_calls) out.calls.emplace_back(c.name, c.arguments_json);
  };
  const size_t step = chunk == 0 ? text.size() + 1 : chunk;
  for (size_t i = 0; i < text.size(); i += step) take(parser.push(text.substr(i, step)));
  take(parser.finish());
  return out;
}

ChatFormat v1() { return ChatFormat{}; }

ChatFormat v2() {
  ChatFormat f;
  f.v2 = true;
  f.think_end = "<|think_end|>";
  f.call_end = "<|tool_call_end|>";
  return f;
}

std::string replace_all(std::string text, const std::string& from, const std::string& to) {
  for (size_t at = text.find(from); at != std::string::npos; at = text.find(from, at + to.size())) {
    text.replace(at, from.size(), to);
  }
  return text;
}

// The same reply in v1's markers: the reasoning's end is </think>, and a call's end marker is dropped.
std::string as_v1(const std::string& text) {
  return replace_all(replace_all(text, "<|think_end|>", "</think>"), "<|tool_call_end|>", "");
}

const char* kThinkReply = "The user wants a weather report.\nCheck the city first.<|think_end|>";
const char* kCallReply =
    "Checking now.<|tool_call|><function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
    "<parameter=days>\n3\n</parameter>\n</function><|tool_call_end|>";
const char* kTwoCalls =
    "<|tool_call|><function=lookup>\n<parameter=term>\nalpha\n</parameter>\n</function><|tool_call_end|>"
    "<|tool_call|><function=ping>\n</function><|tool_call_end|>";

}  // namespace

TEST_CASE("a template is v2 when it names metis-chat/v2 or the v2 reasoning end, and v1 otherwise") {
  CHECK_FALSE(chat_format_of("").v2);
  CHECK_FALSE(chat_format_of("{{ messages }}</think>").v2);
  const ChatFormat named = chat_format_of("{#- metis-chat/v2, the Metis-1.7 chat template. -#}");
  CHECK(named.v2);
  const ChatFormat by_token = chat_format_of("<|assistant|><|think_on|><|think_start|>...<|think_end|>");
  CHECK(by_token.v2);
  CHECK(by_token.think_end == "<|think_end|>");
  CHECK(by_token.call_end == "<|tool_call_end|>");
  CHECK(chat_format_of("").think_end == "</think>");
  CHECK(chat_format_of("").call_end.empty());
}

TEST_CASE("a v2 reasoning block ends at <|think_end|>, and the content follows it") {
  const Parsed p = parse(std::string(kThinkReply) + "The answer is 4.", true, v2());
  CHECK(p.reasoning == "The user wants a weather report.\nCheck the city first.");
  CHECK(p.content == "The answer is 4.");
  CHECK(p.calls.empty());
  CHECK(same(p, parse(as_v1(std::string(kThinkReply) + "The answer is 4."), true, v1())));
}

TEST_CASE("the newline after <|think_end|> is part of the marker, as it is after </think>") {
  const Parsed p = parse("Done.<|think_end|>\nAnswer", true, v2());
  CHECK(p.reasoning == "Done.");
  CHECK(p.content == "Answer");
}

TEST_CASE("a v2 tool call parses as the v1 call does, and <|tool_call_end|> only closes it") {
  const std::string reply = std::string(kThinkReply) + kCallReply;
  const Parsed p = parse(reply, true, v2());
  REQUIRE(p.calls.size() == 1);
  CHECK(p.calls[0].first == "get_weather");
  CHECK(p.content == "Checking now.");
  CHECK(same(p, parse(as_v1(reply), true, v1())));

  const Parsed two = parse(kTwoCalls, false, v2());
  REQUIRE(two.calls.size() == 2);
  CHECK(two.calls[0].first == "lookup");
  CHECK(two.calls[1].first == "ping");
  CHECK(same(two, parse(as_v1(kTwoCalls), false, v1())));
}

TEST_CASE("v2 replies parse the same whole and in pieces of every size") {
  const std::string reply = std::string("Thinking \xc3\xa9t\xc3\xa0ge.<|think_end|>") + "Done \xe5\x90\x8d\xe5\x89\x8d. " +
                            kCallReply + kTwoCalls;
  const Parsed whole = parse(reply, true, v2());
  for (size_t chunk = 1; chunk <= 9; ++chunk) {
    CHECK(same(whole, parse(reply, true, v2(), chunk)));
  }
  const Parsed direct = parse("Just text, no reasoning.", false, v2());
  CHECK(direct.content == "Just text, no reasoning.");
  CHECK(direct.reasoning.empty());
}

TEST_CASE("a stray v1 reasoning end is ordinary text in a v2 reply") {
  // v2 closes reasoning with <|think_end|> alone; "</think>" in the reasoning is just text.
  const Parsed p = parse("I wrote </think> here.<|think_end|>Final", true, v2());
  CHECK(p.reasoning == "I wrote </think> here.");
  CHECK(p.content == "Final");
}

TEST_CASE("a folder's tokenizer reports the chat format its template speaks") {
  if (lx::text::test::model_dir().empty()) {
    std::printf("chat format folder test skipped: set LX_TEXT_MODEL\n");
    return;
  }
  auto tok = lx::text::Tokenizer::load(lx::text::test::model_dir());
  const ChatFormat want = chat_format_of(lx::text::chat_template_text(lx::text::test::model_dir()));
  CHECK(tok->chat_format().v2 == want.v2);
  CHECK(tok->chat_format().think_end == want.think_end);
  CHECK(tok->chat_format().call_end == want.call_end);
  if (!want.v2) CHECK(tok->chat_format().think_end == "</think>");  // metis-chat v1 closes reasoning with the text
}

TEST_CASE("the Metis-1.7 folder reads as metis-chat v2, with its markers as special tokens") {
  if (lx::text::test::model17_dir().empty()) {
    std::printf("metis-chat v2 folder test skipped: set LX_TEXT_MODEL17 to the Metis-1.7 folder\n");
    return;
  }
  auto tok = lx::text::Tokenizer::load(lx::text::test::model17_dir());
  const ChatFormat f = tok->chat_format();
  CHECK(f.v2);
  CHECK(f.think_end == "<|think_end|>");
  CHECK(f.call_end == "<|tool_call_end|>");
  CHECK(tok->token_id("<|think_end|>") == 16);
  CHECK(tok->token_id("<|tool_call_end|>") == 17);
  CHECK(tok->token_id("<|end|>") == 11);
  const std::vector<int32_t> stops = tok->stop_ids();
  CHECK(std::find(stops.begin(), stops.end(), 11) != stops.end());
  CHECK(std::find(stops.begin(), stops.end(), 0) != stops.end());
}
