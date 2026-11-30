// A thinking reply that ends before its reasoning does.
//
// Metis-1.7 Logos Research Preview, asked about an image with thinking on, often writes its whole answer inside its
// reasoning and then samples the end of turn, with no <|think_end|> before it. The reply is then all reasoning and no
// content: an empty answer to a client that shows the content, and a wrong one to a benchmark that scores it.
//
// The rule: the first end of turn sampled while the reasoning is open is taken as the token that ends the reasoning.
// The model then reads its own closed reasoning, writes the answer, and ends the turn itself. It applies once a reply,
// so an end of turn after it ends the reply as ever, and a reply can never be held open.
//
// Measured on RealWorldQA (765 image questions, thinking on, greedy, NVFP4, one request at a time): 86 replies ended
// inside their reasoning. With the rule all 86 went on to an answer of a few tokens, none ended again at once, and the
// score went from 44.4% to 51.1%. Asked an open question about an image ("What is this?") the model ends inside its
// reasoning nearly every time, and the answer it then writes often says the reasoning again (docs/METIS17.md).
//
// Where it applies: formats whose reasoning ends with one token (metis-chat/v2), and the tokenizer's end-of-turn ids
// only. A request's own stop ids and stop strings end the reply wherever they fall, because the caller asked for that.
// A reply under a grammar (a required tool call, response_format) never needs the rule: its mask already rules the
// end of turn out until the reasoning is closed.
//
// What the caller sees: the token written is the reasoning's end, with the log-probability of the end of turn it
// stands for (top_logprobs lists what the model weighed there, so the end of turn shows first). The sampler's penalty
// counts keep the end of turn it drew: with a presence or frequency penalty, the reply's own end of turn is weighed
// as if it had been written once before.
#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace lx::runtime {

class ThinkClose {
 public:
  // Never writes: the reply has no reasoning, or the rule is off for it.
  ThinkClose() = default;
  // think_end closes the reasoning; turn_ends are the tokenizer's end-of-turn ids. The reasoning is open from the
  // reply's first token, as the chat template leaves it for a thinking reply.
  ThinkClose(int32_t think_end, std::vector<int32_t> turn_ends)
      : think_end_(think_end), turn_ends_(std::move(turn_ends)), open_(think_end >= 0 && !turn_ends_.empty()) {}

  // Whether the reasoning is still open, so an end of turn now would be taken as its end.
  bool open() const { return open_; }
  // Whether this reply's reasoning was closed by take(), not by the model.
  bool wrote() const { return wrote_; }
  // Whether take() would write the reasoning's end in place of this token.
  bool replaces(int32_t token) const {
    return open_ && token != think_end_ && std::find(turn_ends_.begin(), turn_ends_.end(), token) != turn_ends_.end();
  }

  // The token the reply takes for the one the model sampled: the reasoning's end for an end of turn while the
  // reasoning is open, and the sampled token otherwise.
  int32_t take(int32_t sampled) {
    if (!open_) return sampled;
    if (sampled == think_end_) {
      open_ = false;
      return sampled;
    }
    if (!replaces(sampled)) return sampled;
    open_ = false;
    wrote_ = true;
    return think_end_;
  }

 private:
  int32_t think_end_ = -1;
  std::vector<int32_t> turn_ends_;
  bool open_ = false;
  bool wrote_ = false;
};

}  // namespace lx::runtime
