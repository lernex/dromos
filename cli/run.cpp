// dromos run MODEL [--think on|off] [--context N] [--image PATH]... [--weights bf16|int8|fp8|nvfp4|bf16x] [--no-bf16x]
//
// --image attaches an image file to the first message, and /image PATH to the next one (Metis-1.7: PNG, JPEG, WEBP,
// GIF, BMP; docs/METIS17.md, "Images").
// The weights run in the format the file stores unless --weights names another (runtime/plan.h); a model larger
// than the GPU runs with its routed experts offloaded.
//
// An interactive chat in the terminal. Replies stream as they are sampled. The model's reasoning
// shows dimmed while it thinks, then folds into one line when the answer starts (/expand reads it
// again). Ctrl-C stops a reply and keeps the chat; Ctrl-D or /quit leaves.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <fstream>
#include <iterator>

#include "cli/common.h"
#include "core/update.h"
#include "model/image.h"
#include "server/images.h"
#include "platform/platform.h"
#include "runtime/engine.h"
#include "text/tokenizer.h"

using namespace lx;

namespace {

std::atomic<bool> g_interrupted{false};

void on_interrupt(int sig) {
  g_interrupted.store(true);
#if defined(_WIN32)
  std::signal(sig, on_interrupt);  // Windows resets a handler to the default before it runs: the next Ctrl-C needs it
#else
  (void)sig;
#endif
}

bool stdout_is_terminal() { return lx::platform::is_terminal(stdout); }

int terminal_width() {
  const int columns = lx::platform::terminal_columns(stdout);
  return columns > 0 ? columns : 80;
}

// Counts the rows a dimmed block takes on screen, so it can be erased when it folds.
class Block {
 public:
  explicit Block(int width) : width_(width) {}
  void add(const std::string& text) {
    for (unsigned char c : text) {
      if (c == '\n') {
        rows_ += 1;
        col_ = 0;
      } else if ((c & 0xC0) != 0x80) {  // a UTF-8 lead byte is one column
        if (++col_ > width_) {
          rows_ += 1;
          col_ = 1;
        }
      }
    }
  }
  // Lines to go up from the cursor (which sits on the block's last line) to its first line.
  int lines_up() const { return rows_; }

 private:
  int width_;
  int rows_ = 0;
  int col_ = 0;
};

struct Turn {
  std::string reasoning, content;
  int tokens = 0;
  double seconds = 0.0;
  runtime::FinishReason reason = runtime::FinishReason::Stop;
  std::string error;
};

class Chat {
 public:
  Chat(runtime::Engine& engine, const cli::Model& model, bool thinking)
      : engine_(engine), model_(model), thinking_(thinking), color_(stdout_is_terminal()), width_(terminal_width()) {}

  void run() {
    banner();
    std::string line;
    while (true) {
      g_interrupted.store(false);
      std::fputs(prompt().c_str(), stdout);
      std::fflush(stdout);
      const int got = lx::platform::read_line(line);
      if (got == 0) break;
      if (got < 0) {  // Ctrl-C at the prompt clears the line and asks again
        std::fputs("\n", stdout);
        continue;
      }
      std::string text = line;
      if (text == "\"\"\"") text = multiline();
      else text = continued(text);
      if (text.empty()) continue;
      if (text[0] == '/') {
        if (command(text)) break;
        continue;
      }
      reply(text);
    }
    std::fputs("\n", stdout);
  }

 private:
  std::string prompt() const { return color_ ? "\x1b[1m>\x1b[0m " : "> "; }

  void banner() {
    std::printf("%s", color_ ? "\x1b[2m" : "");
    std::printf("%s", model_name().c_str());
    std::printf("  thinking %s", thinking_ ? "on" : "off");
    std::printf("  ·  /help for commands\n");
    std::printf("%s\n", color_ ? "\x1b[0m" : "");
    std::fflush(stdout);
  }

  std::string model_name() const { return model_.name; }

  // A line ending in a backslash continues onto the next.
  std::string continued(std::string text) {
    while (!text.empty() && text.back() == '\\') {
      text.pop_back();
      std::string more;
      std::fputs("... ", stdout);
      std::fflush(stdout);
      if (lx::platform::read_line(more) != 1) break;
      text += "\n" + more;
    }
    return text;
  }

  std::string multiline() {
    std::string out, line;
    while (lx::platform::read_line(line) == 1) {
      if (line == "\"\"\"") break;
      if (!out.empty()) out += "\n";
      out += line;
    }
    return out;
  }

  // Returns true to leave the chat.
  bool command(const std::string& text) {
    if (text == "/quit" || text == "/exit") return true;
    if (text.rfind("/image ", 0) == 0) {
      attach(text.substr(7));
      return false;
    }
    if (text == "/clear") {
      history_.clear();
      images_.clear();
      pending_.clear();
      std::printf("%s", color_ ? "\x1b[2mStarted a new conversation.\x1b[0m\n" : "Started a new conversation.\n");
      return false;
    }
    if (text == "/think on" || text == "/think off") {
      thinking_ = text == "/think on";
      std::printf("thinking %s\n", thinking_ ? "on" : "off");
      return false;
    }
    if (text == "/expand") {
      if (last_.reasoning.empty()) std::printf("No reasoning to show.\n");
      else std::printf("%s%s%s\n", color_ ? "\x1b[2m" : "", last_.reasoning.c_str(), color_ ? "\x1b[0m" : "");
      return false;
    }
    if (text == "/help") {
      std::printf(
          "  /think on|off   show or hide the model's reasoning\n"
          "  /expand         read the last reply's reasoning again\n"
          "  /image PATH     attach an image to your next message\n"
          "  /clear          start a new conversation\n"
          "  /quit           leave (Ctrl-D also works)\n"
          "  end a line with \\ to continue it, or type \"\"\" to write several lines\n");
      return false;
    }
    std::printf("Unknown command %s. Type /help.\n", text.c_str());
    return false;
  }

  void reply(const std::string& text) {
    // The message's images first, then its text, stripped as post-training laid out a message with images.
    std::string content = text;
    const size_t images_before = images_.size();
    const auto undo = [&] {  // the message is not kept: the conversation stays as it was before it
      history_.pop_back();
      images_.resize(images_before);
    };
    if (!pending_.empty()) {
      content.clear();
      for (size_t i = 0; i < pending_.size(); ++i) content += lx::server::kImageMarker;
      content += lx::server::strip_whitespace(text);
      images_.insert(images_.end(), pending_.begin(), pending_.end());
      pending_.clear();
    }
    history_.push_back(lx::text::Message{"user", content, "", {}, "", ""});
    lx::text::ChatOptions options;
    options.model_dir = model_.dir.string();
    options.thinking = thinking_;
    const std::string rendered = lx::text::render_chat(history_, options);

    runtime::GenerateRequest req;
    req.prompt = engine_.tokenizer()->encode(rendered, true);
    if (engine_.images()) {
      try {
        lx::server::widen_image_pads(req.prompt, engine_.image_token(), images_);
      } catch (const std::invalid_argument& e) {
        std::printf("%s\n", e.what());
        undo();
        return;
      }
      req.images = images_;
    }
    req.max_tokens = 1 << 20;  // as much as the context allows
    req.thinking = thinking_;
    req.sampling = cli::recommended_sampling(model_, thinking_);
    req.sampling.seed = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    Turn turn;
    try {
      turn = run_request(std::move(req));
    } catch (const std::invalid_argument& e) {  // a request the engine refuses, such as one past the context
      std::printf("%s\n", e.what());
      undo();
      return;
    }
    last_ = turn;

    if (turn.reason == runtime::FinishReason::Error) {
      std::printf("\n%s\n", turn.error.c_str());
      undo();
      return;
    }
    history_.push_back(lx::text::Message{"assistant", turn.content, turn.reasoning, {}, "", ""});
    if (turn.reason == runtime::FinishReason::Cancelled) std::printf("%s", color_ ? " \x1b[2m[stopped]\x1b[0m" : " [stopped]");
    std::printf("\n");
    if (turn.tokens > 0 && turn.seconds > 0.0) {
      std::printf("%s", color_ ? "\x1b[2m" : "");
      std::printf("%d tokens, %.0f tok/s", turn.tokens, turn.tokens / turn.seconds);
      std::printf("%s\n", color_ ? "\x1b[0m" : "");
    }
    std::printf("\n");
    std::fflush(stdout);
  }

  Turn run_request(runtime::GenerateRequest req) {
    struct Shared {
      std::mutex mu;
      std::condition_variable cv;
      Turn turn;
      bool done = false;
      bool in_reasoning = false;
      bool folded = false;
      Block block{80};
      std::chrono::steady_clock::time_point reasoning_started{};
      double reasoning_seconds = 0.0;
    };
    auto shared = std::make_shared<Shared>();
    shared->block = Block(width_);
    const bool color = color_;

    runtime::RequestCallbacks cb;
    cb.on_token = [shared, color](const runtime::TokenDelta& d) {
      std::lock_guard<std::mutex> lock(shared->mu);
      if (d.token >= 0) shared->turn.tokens += 1;
      if (!d.reasoning.empty()) {
        if (!shared->in_reasoning) shared->reasoning_started = std::chrono::steady_clock::now();
        shared->in_reasoning = true;
        shared->turn.reasoning += d.reasoning;
        shared->block.add(d.reasoning);
        std::printf("%s%s%s", color ? "\x1b[2m" : "", d.reasoning.c_str(), color ? "\x1b[0m" : "");
        std::fflush(stdout);
      }
      if (!d.content.empty()) {
        if (shared->in_reasoning && !shared->folded) {
          shared->reasoning_seconds =
              std::chrono::duration<double>(std::chrono::steady_clock::now() - shared->reasoning_started).count();
          fold(shared->block, shared->reasoning_seconds, color);
          shared->folded = true;
        }
        shared->turn.content += d.content;
        std::printf("%s", d.content.c_str());
        std::fflush(stdout);
      }
    };
    cb.on_finish = [shared](const runtime::RequestResult& r) {
      std::lock_guard<std::mutex> lock(shared->mu);
      shared->turn.reason = r.reason;
      shared->turn.error = r.error;
      shared->turn.seconds = r.seconds - r.time_to_first_token;
      shared->done = true;
      shared->cv.notify_all();
    };

    g_interrupted.store(false);
    const uint64_t id = engine_.submit(std::move(req), std::move(cb));
    bool cancel_sent = false;
    std::unique_lock<std::mutex> lock(shared->mu);
    while (!shared->done) {
      shared->cv.wait_for(lock, std::chrono::milliseconds(50));
      if (!cancel_sent && g_interrupted.load()) {
        engine_.cancel(id);
        cancel_sent = true;
      }
    }
    return shared->turn;
  }

  // Erases the reasoning as it was printed and leaves one line in its place. It is kept for /expand.
  static void fold(const Block& block, double seconds, bool color) {
    std::printf("\r");
    if (block.lines_up() > 0) std::printf("\x1b[%dA", block.lines_up());
    std::printf("\x1b[0J");
    std::printf("%s", color ? "\x1b[2m" : "");
    std::printf("Thought for %.1f s. /expand to read it.", seconds);
    std::printf("%s\n", color ? "\x1b[0m" : "");
    std::fflush(stdout);
  }

  runtime::Engine& engine_;
  cli::Model model_;
  bool thinking_;
  bool color_;
  int width_;
  std::vector<lx::text::Message> history_;
  Turn last_;
  std::vector<std::shared_ptr<const lx::vision::Image>> images_;   // the conversation's, in order
  std::vector<std::shared_ptr<const lx::vision::Image>> pending_;  // for the next message

 public:
  // Reads an image for the next message; says why when it cannot.
  bool attach(const std::string& path) {
    if (!engine_.images()) {
      std::printf("This model takes no images here: %s\n", engine_.images_note().c_str());
      return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
      std::printf("Cannot read %s\n", path.c_str());
      return false;
    }
    const std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(f)), {});
    try {
      pending_.push_back(lx::vision::prepare(bytes.data(), bytes.size()));
    } catch (const std::invalid_argument& e) {
      std::printf("%s: %s\n", path.c_str(), e.what());
      return false;
    }
    const auto& im = *pending_.back();
    std::printf("%s%s: %dx%d, %d tokens, for your next message%s\n", color_ ? "\x1b[2m" : "", path.c_str(), im.width,
                im.height, im.tokens, color_ ? "\x1b[0m" : "");
    return true;
  }
};

}  // namespace

int cmd_run(int argc, char** argv) {
  using namespace lx;
  std::string name;
  int context = 0;
  bool thinking = true;
  bool prefix_cache = true;
  bool speculate = true;
  double memory_fraction = 0.92;
  cli::FormatFlags format;
  std::vector<std::string> image_paths;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (cli::parse_format_flag(argc, argv, i, format)) continue;
    if (a == "--image") {
      image_paths.push_back(value());
      continue;
    }
    if (a == "--think") {
      const std::string v = value();
      if (v != "on" && v != "off") throw std::runtime_error("--think takes on or off");
      thinking = v == "on";
    } else if (a == "--context") context = std::stoi(value());
    else if (a == "--no-prefix-cache") prefix_cache = false;
    else if (a == "--no-spec") speculate = false;
    else if (a == "--memory-fraction") memory_fraction = std::stod(value());
    else if (name.empty() && a[0] != '-') name = a;
    else throw std::runtime_error("unknown option " + a);
  }
  if (name.empty()) {
    std::fprintf(stderr, "usage: dromos run MODEL [--think on|off] [--context N] [--image PATH]... [--no-spec] %s\n",
                 cli::kFormatUsage);
    return 2;
  }

  update::start_daily_check();
  const cli::Model model = cli::find_model(name, true);
  runtime::EngineOptions engine_options;
  engine_options.prefix_cache = prefix_cache;
  engine_options.speculate = speculate;
  cli::StartedEngine started =
      cli::start_engine(model, 1, context, format.weights, engine_options, memory_fraction, format.bf16x,
                        format.fast_math);
  const runtime::Plan& plan = started.plan;
  for (const std::string& note : plan.notes) std::fprintf(stderr, "%s\n", note.c_str());
  runtime::Engine& engine = *started.engine;
  if (!engine.placement().empty()) std::fprintf(stderr, "%s", engine.placement().c_str());
  if (!engine.tokenizer()) throw std::runtime_error("the model folder has no tokenizer");

  std::signal(SIGINT, on_interrupt);
#if defined(SIGPIPE)
  std::signal(SIGPIPE, SIG_IGN);
#endif
  Chat chat(engine, model, thinking);
  for (const std::string& path : image_paths)
    if (!chat.attach(path)) return 1;
  chat.run();
  return 0;
}
