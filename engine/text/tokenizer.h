// Text in and out of the model: the Metis tokenizer, the chat format, and the parser that splits
// generated text into reasoning, content and tool calls. Matches Transformers exactly (the
// tokenizer.json BPE, chat_template.jinja, the metis tool/reasoning parsers in vllm-metis).
#pragma once

#include <stdint.h>

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "text/chat_format.h"

namespace lx::text {

class Tokenizer {
 public:
  // Reads tokenizer.json, tokenizer_config.json and generation_config.json from a model folder, and the chat format
  // of its template (chat_format()).
  static std::unique_ptr<Tokenizer> load(const std::string& model_dir);
  virtual ~Tokenizer() = default;

  // The reasoning and tool-call markers of the folder's chat template (v1 when it has none).
  virtual ChatFormat chat_format() const = 0;

  // With parse_special, added/special tokens written in the text ("<|im_start|>") become their ids.
  virtual std::vector<int32_t> encode(std::string_view text, bool parse_special = true) const = 0;
  virtual std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const = 0;

  // Incremental decoding for streaming: push() returns only text that is complete UTF-8 and will
  // not change when later tokens arrive; flush() returns whatever is left.
  class Stream {
   public:
    virtual ~Stream() = default;
    virtual std::string push(int32_t id) = 0;
    virtual std::string flush() = 0;
    // flush() at the end of a reply. A character the reply stopped inside (max_tokens, the context, a
    // stop) is dropped rather than shown as U+FFFD; the rest is what flush() returns.
    virtual std::string finish() = 0;
  };
  virtual std::unique_ptr<Stream> stream(bool skip_special = false) const = 0;

  virtual int vocab_size() const = 0;
  // The bytes a token stands for, as they are: a token may hold part of a UTF-8 character (decode would
  // replace it), which the byte-level grammars need. Empty for an id outside the vocabulary.
  virtual std::string token_bytes(int32_t id) const = 0;
  virtual int32_t token_id(std::string_view token) const = 0;  // -1 when absent
  virtual bool is_special(int32_t id) const = 0;
  virtual std::vector<int32_t> stop_ids() const = 0;  // end-of-turn / eos from the configs
};

struct ToolCall {
  std::string id;
  std::string name;
  std::string arguments_json;  // a JSON object, as text
};

struct Message {
  std::string role;  // system | user | assistant | tool
  std::string content;
  std::string reasoning;              // assistant thinking, when replaying a turn
  std::vector<ToolCall> tool_calls;   // assistant
  std::string tool_call_id, name;     // tool results
};

struct ChatOptions {
  std::string model_dir;          // the model folder: its chat_template.jinja (or tokenizer_config.json)
  bool thinking = true;           // the template's enable_thinking
  std::string tools_json;         // OpenAI-style tools array as JSON text, or empty
  bool add_generation_prompt = true;
};

// The prompt text the model folder's chat template renders for these messages (byte-identical to
// transformers' apply_chat_template(tokenize=False)). Rendered by the Jinja interpreter in jinja.h.
std::string render_chat(const std::vector<Message>& messages, const ChatOptions& options);

// The text of a model folder's chat template (chat_template.jinja, else tokenizer_config.json's), or "" when it has none.
std::string chat_template_text(const std::string& model_dir);

struct OutputParserState;  // defined in output_parser.cpp

// Splits streamed model output into reasoning, visible content and tool calls, incrementally.
class OutputParser {
 public:
  struct Delta {
    std::string reasoning, content;
    std::vector<ToolCall> tool_calls;  // complete calls only
  };
  // thinking: the prompt opened a reasoning block (thinking on). Without a tools array, arguments
  // stay strings. The markers are those of metis-chat/v1 unless the format says otherwise.
  explicit OutputParser(bool thinking);
  // tools_json: the request's OpenAI-style tools array, used to type each argument by its schema.
  OutputParser(bool thinking, std::string_view tools_json);
  OutputParser(bool thinking, std::string_view tools_json, const ChatFormat& format);
  ~OutputParser();
  Delta push(std::string_view text);
  Delta finish();

 private:
  std::unique_ptr<OutputParserState> state_;
};

}  // namespace lx::text
