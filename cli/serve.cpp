// dromos serve MODEL [--host H] [--port P] [--weights bf16|int8|fp8|nvfp4|bf16x] [--no-bf16x] [--context N]
//                    [--sequences N] [--no-prefix-cache] [--prefix-dir DIR] [--prefix-disk GB] [--no-prefix-disk]
//                    [--max-images N] [--no-image-urls]
//
// Serves MODEL over the OpenAI API on this machine until Ctrl-C. The weights run in the format the file stores
// unless --weights names another (runtime/plan.h); a model larger than the GPU runs with its routed experts
// offloaded. Prompts already read are kept in memory, and the ones a conversation picks up from on disk as well
// (DIR, by default the cache's prefix/ folder, up to GB gigabytes, 4 by default), so they outlive the server.
// A model with a vision tower (Metis-1.7) takes images as image_url parts of user messages: data: URLs, and http(s)
// URLs the server fetches unless --no-image-urls; at most --max-images (16) a request.
#include <algorithm>
#include <cctype>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "cli/common.h"
#include "platform/platform.h"
#include "core/update.h"
#include "core/hub.h"
#include "runtime/engine.h"
#include "server/server.h"

namespace {

lx::server::Server* g_server = nullptr;

void on_interrupt(int) {
  if (g_server) g_server->stop();
}

}  // namespace

int cmd_serve(int argc, char** argv) {
  using namespace lx;
  std::string name, served, host = "127.0.0.1";
  cli::FormatFlags format;
  int port = 8080, context = 0, sequences = 0;
  bool prefix_cache = true;
  bool prefix_disk = true;
  std::string prefix_dir;
  double prefix_disk_gb = 4.0;
  bool speculate = true;
  double memory_fraction = 0.92;
  server::ImageLimits image_limits;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto value = [&]() -> std::string {
      if (i + 1 >= argc) throw std::runtime_error(a + " needs a value");
      return argv[++i];
    };
    if (cli::parse_format_flag(argc, argv, i, format)) continue;
    if (a == "--host") host = value();
    else if (a == "--port") port = std::stoi(value());
    else if (a == "--name") served = value();
    else if (a == "--context") context = std::stoi(value());
    else if (a == "--sequences") sequences = std::stoi(value());
    else if (a == "--no-prefix-cache") prefix_cache = false;
    else if (a == "--no-prefix-disk") prefix_disk = false;
    else if (a == "--prefix-dir") prefix_dir = value();
    else if (a == "--prefix-disk") prefix_disk_gb = std::stod(value());
    else if (a == "--no-spec") speculate = false;
    else if (a == "--memory-fraction") memory_fraction = std::stod(value());
    else if (a == "--max-images") image_limits.max_images = std::max(0, std::stoi(value()));
    else if (a == "--no-image-urls") image_limits.fetch_urls = false;
    else if (name.empty() && a[0] != '-') name = a;
    else throw std::runtime_error("unknown option " + a);
  }
  if (name.empty()) {
    std::fprintf(stderr,
                 "usage: dromos serve MODEL [--host 127.0.0.1] [--port 8080] [--name NAME]\n"
                 "                     %s\n"
                 "                     [--context N] [--sequences N] [--no-prefix-cache] [--no-spec]\n"
                 "                     [--prefix-dir DIR] [--prefix-disk GB] [--no-prefix-disk]\n"
                 "                     [--max-images N] [--no-image-urls]\n",
                 cli::kFormatUsage);
    return 2;
  }

  update::start_daily_check();
  const cli::Model model = cli::find_model(name, true);
  runtime::EngineOptions engine_options;
  engine_options.prefix_cache = prefix_cache;
  if (prefix_cache && prefix_disk && prefix_disk_gb > 0) {
    try {
      engine_options.prefix_dir =
          prefix_dir.empty() ? (platform::cache_root() / "prefix").string() : platform::expand_home(prefix_dir).string();
      engine_options.prefix_disk_bytes = static_cast<uint64_t>(prefix_disk_gb * 1073741824.0);
    } catch (const std::exception&) {
      engine_options.prefix_dir.clear();  // no home folder: memory only
    }
  }
  engine_options.speculate = speculate;
  cli::StartedEngine started =
      cli::start_engine(model, sequences, context, format.weights, engine_options, memory_fraction, format.bf16x,
                        format.fast_math);
  const runtime::Plan& plan = started.plan;
  runtime::Engine& engine = *started.engine;

  server::ServerOptions options;
  options.host = host;
  options.port = port;
  options.model_name = !served.empty() ? served : cli::looks_like_path(name) ? std::filesystem::path(name).filename().string() : name;
  options.model_dir = model.dir.string();
  options.threads = std::max(64, plan.max_slots * 2);
  options.images = image_limits;
  server::Server server(engine, options);
  g_server = &server;
  std::signal(SIGINT, on_interrupt);
  std::signal(SIGTERM, on_interrupt);
#if defined(SIGBREAK)
  std::signal(SIGBREAK, on_interrupt);  // Ctrl-Break in a Windows console stops the server too
#endif

  for (const std::string& note : plan.notes) std::fprintf(stderr, "%s\n", note.c_str());
  if (prefix_cache && plan.prefix_device_bytes + plan.prefix_host_bytes > 0) {
    std::fprintf(stderr, "Prompts already read are kept: %.1f GB in memory", (plan.prefix_device_bytes + plan.prefix_host_bytes) / 1e9);
    if (!engine_options.prefix_dir.empty())
      std::fprintf(stderr, ", and where conversations pick up on disk (%s, up to %.1f GB)",
                   platform::display(engine_options.prefix_dir).c_str(), engine_options.prefix_disk_bytes / 1e9);
    std::fprintf(stderr, ".\n");
  }
  if (!engine.speculation_note().empty()) std::fprintf(stderr, "%s\n", engine.speculation_note().c_str());
  if (engine.images())
    std::fprintf(stderr, "Images: image_url parts of user messages, data: URLs%s, up to %d a request.\n",
                 image_limits.fetch_urls ? " and http(s) URLs" : " only", image_limits.max_images);
  else if (!engine.images_note().empty()) {
    std::string note = engine.images_note();  // "images off: ..."
    note[0] = static_cast<char>(std::toupper(static_cast<unsigned char>(note[0])));
    std::fprintf(stderr, "%s.\n", note.c_str());
  }
  if (!engine.placement().empty()) std::fprintf(stderr, "%s", engine.placement().c_str());
  std::fprintf(stderr, "Serving %s on http://%s:%d/v1  (Ctrl-C to stop)\n", name.c_str(), host.c_str(), port);
  const bool ok = server.run();
  g_server = nullptr;
  std::fprintf(stderr, "Stopped.\n");
  return ok ? 0 : 1;
}
