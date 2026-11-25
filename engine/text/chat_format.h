// The chat format a model folder's template speaks: the markers of its reasoning and of its tool calls. The
// template's text decides it, so a new Metis generation needs no code change when its template keeps a known shape.
//
//   metis-chat/v1 (Metis-1.6): reasoning ends with the text "</think>"; a call has no end marker.
//   metis-chat/v2 (Metis-1.7): reasoning ends with the special token "<|think_end|>"; every call ends with the
//                              special token "<|tool_call_end|>". A call's own markup is v1's: <function=NAME>,
//                              <parameter=KEY> blocks, </function>, all inside <|tool_call|>.
#pragma once

#include <string>
#include <string_view>

namespace lx::text {

struct ChatFormat {
  bool v2 = false;
  std::string think_end = "</think>";  // closes the reasoning of a thinking reply
  std::string call_end;                // closes a tool call, or "" for none
};

// The format a chat template's text speaks: v2 when the template names metis-chat/v2 or the v2 reasoning end token,
// v1 otherwise.
ChatFormat chat_format_of(std::string_view template_text);

}  // namespace lx::text
