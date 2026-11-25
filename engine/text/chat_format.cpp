#include "text/chat_format.h"

namespace lx::text {

ChatFormat chat_format_of(std::string_view template_text) {
  ChatFormat format;
  const bool v2 = template_text.find("metis-chat/v2") != std::string_view::npos ||
                  template_text.find("<|think_end|>") != std::string_view::npos;
  if (v2) {
    format.v2 = true;
    format.think_end = "<|think_end|>";
    format.call_end = "<|tool_call_end|>";
  }
  return format;
}

}  // namespace lx::text
