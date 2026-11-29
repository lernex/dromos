// dromos vision: run Metis-1.7's vision tower on image files, for checking it against the training code and timing it.
//
//   dromos vision MODEL_DIR IMAGE... [--out DIR] [--max-pixels N] [--runs N] [--profile] [--together] [--streamed]
//   dromos vision MODEL_DIR --cases CASES.json --top OUT.json [--runs N] [--together] [--weights F] ...
//
// With --cases, prompts with images go through the engine, as serve runs them: CASES.json is a list of {"name",
// "ids": the rendered prompt's token ids with one run of <|image_pad|> per image, or a single <|image_pad|> per image
// to be widened to its tokens, "images": [paths]}, and OUT.json
// gets each case's first token's 20 most likely tokens with their log-probabilities, and its prefill time (submit to
// first token, the image's encoding included) for --runs runs. --together also submits every case at once, so their
// images share the tower's products, and reports the time to the last first token.
//
// Each image is prepared as the engine prepares it (model/image.h) and encoded; with --out, DIR gets one
// NAME.embeds.bin per image (bf16 [tokens, width], the order its <|image_pad|> tokens take them), NAME.patches.bin
// (bf16 [patches, 768] in the tower's token order) and an index.json of the sizes and tiles. --runs times the
// encoding (the first run warms up; the median of the rest is reported), each image alone, then all of them in one
// call with --together. --profile splits a run's time by phase (the device synchronised between them).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include <condition_variable>
#include <mutex>

#include "cli/common.h"
#include "core/config.h"
#include "core/device.h"
#include "cuda/kernels.h"
#include "model/image.h"
#include "model/vision.h"
#include "runtime/engine.h"
#include "server/images.h"

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

void write_file(const std::filesystem::path& path, const void* data, size_t bytes) {
  std::ofstream f(path, std::ios::binary);
  f.write(static_cast<const char*>(data), static_cast<std::streamsize>(bytes));
  if (!f) throw std::runtime_error("cannot write " + path.string());
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

}  // namespace

namespace {

struct CaseResult {
  std::vector<std::pair<int32_t, float>> top;
  std::vector<double> ttft_ms;
  int prompt_tokens = 0;
  int32_t token = -1;
};

// Submits the requests at once and waits for them all; each one's first token's alternatives and its prefill time.
std::vector<CaseResult> run_cases(lx::runtime::Engine& engine, std::vector<lx::runtime::GenerateRequest> reqs) {
  std::vector<CaseResult> out(reqs.size());
  std::mutex mu;
  std::condition_variable cv;
  size_t finished = 0;
  std::string error;
  for (size_t i = 0; i < reqs.size(); ++i) {
    lx::runtime::RequestCallbacks cb;
    CaseResult* r = &out[i];
    cb.on_token = [r](const lx::runtime::TokenDelta& d) {
      if (r->token < 0 && d.token >= 0) {
        r->token = d.token;
        r->top = d.top;
      }
    };
    cb.on_finish = [&, r](const lx::runtime::RequestResult& res) {
      std::lock_guard<std::mutex> lock(mu);
      if (res.reason == lx::runtime::FinishReason::Error) error = res.error;
      r->ttft_ms.push_back(res.time_to_first_token * 1e3);
      r->prompt_tokens = res.prompt_tokens;
      finished += 1;
      cv.notify_all();
    };
    engine.submit(std::move(reqs[i]), std::move(cb));
  }
  std::unique_lock<std::mutex> lock(mu);
  cv.wait(lock, [&] { return finished == out.size(); });
  if (!error.empty()) throw std::runtime_error("a case failed: " + error);
  return out;
}

int run_engine_cases(const std::string& dir, const std::string& cases_path, const std::string& top_path, int runs,
                     bool together, const lx::cli::FormatFlags& format, int max_pixels) {
  nlohmann::json cases;
  std::ifstream(cases_path) >> cases;
  if (!cases.is_array() || cases.empty()) throw std::runtime_error(cases_path + " holds no cases");
  struct Case {
    std::string name;
    std::vector<int32_t> ids;
    std::vector<std::shared_ptr<const lx::vision::Image>> images;
  };
  std::vector<Case> list;
  size_t longest = 0;
  for (const auto& c : cases) {
    Case k;
    k.name = c.at("name").get<std::string>();
    k.ids = c.at("ids").get<std::vector<int32_t>>();
    for (const auto& path : c.value("images", nlohmann::json::array())) {
      const std::vector<uint8_t> bytes = read_file(path.get<std::string>());
      k.images.push_back(lx::vision::prepare(bytes.data(), bytes.size(), max_pixels));
    }
    size_t widest = k.ids.size();  // the prompt's length once single pads are widened, at most
    for (const auto& image : k.images) widest += static_cast<size_t>(image->tokens);
    longest = std::max(longest, widest);
    list.push_back(std::move(k));
  }
  const lx::cli::Model model = lx::cli::find_model(dir, false);
  lx::runtime::EngineOptions options;
  options.prefix_cache = false;  // every run reads its prompt and encodes its images
  const int sequences = together ? static_cast<int>(list.size()) : 1;
  lx::cli::StartedEngine started = lx::cli::start_engine(model, sequences, static_cast<int>(longest) + 64, format.weights,
                                                         options, 0.92, format.bf16x, format.fast_math);
  lx::runtime::Engine& engine = *started.engine;
  for (const std::string& n : started.plan.notes) std::fprintf(stderr, "  %s\n", n.c_str());
  if (!engine.images()) throw std::runtime_error(engine.images_note());
  for (Case& k : list) {
    const int32_t pad = engine.image_token();
    if (static_cast<size_t>(std::count(k.ids.begin(), k.ids.end(), pad)) == k.images.size())
      lx::server::widen_image_pads(k.ids, pad, k.images);
  }
  auto request = [&](const Case& k) {
    lx::runtime::GenerateRequest r;
    r.prompt = k.ids;
    r.images = k.images;
    r.max_tokens = 1;
    r.ignore_eos = true;
    r.sampling.temperature = 0.0f;
    r.sampling.logprobs = true;
    r.sampling.top_logprobs = lx::runtime::kMaxTopLogprobs;
    return r;
  };
  std::vector<CaseResult> results(list.size());
  for (size_t i = 0; i < list.size(); ++i)
    for (int r = 0; r < std::max(1, runs); ++r) {
      CaseResult one = run_cases(engine, {request(list[i])}).front();
      if (r == 0) results[i] = one;
      else results[i].ttft_ms.push_back(one.ttft_ms.front());
    }
  nlohmann::json out = nlohmann::json::array();
  for (size_t i = 0; i < list.size(); ++i) {
    int image_tokens = 0;
    for (const auto& im : list[i].images) image_tokens += im->tokens;
    std::vector<double> t = results[i].ttft_ms;
    std::printf("%-28s %5d tokens (%4d of images): first token %6d, prefill %.1f ms median of %zu (min %.1f)\n",
                list[i].name.c_str(), results[i].prompt_tokens, image_tokens, results[i].token, median(t), t.size(),
                *std::min_element(t.begin(), t.end()));
    nlohmann::json top = nlohmann::json::array();
    for (const auto& [id, lp] : results[i].top) top.push_back({id, lp});
    out.push_back({{"name", list[i].name},
                   {"prompt_tokens", results[i].prompt_tokens},
                   {"image_tokens", image_tokens},
                   {"token", results[i].token},
                   {"top", top},
                   {"prefill_ms", t}});
  }
  if (together && list.size() > 1) {
    std::vector<double> ms;
    for (int r = 0; r < std::max(1, runs); ++r) {
      std::vector<lx::runtime::GenerateRequest> reqs;
      for (const Case& k : list) reqs.push_back(request(k));
      const double t0 = engine.now();
      const std::vector<CaseResult> all = run_cases(engine, std::move(reqs));
      double last = 0;
      for (const CaseResult& c : all) last = std::max(last, c.ttft_ms.front());
      (void)t0;
      ms.push_back(last);
    }
    std::printf("all %zu cases at once: the last first token at %.1f ms median of %zu\n", list.size(), median(ms), ms.size());
  }
  std::ofstream(top_path) << out.dump(1) << "\n";
  return 0;
}

}  // namespace

int cmd_vision(int argc, char** argv) {
  try {
    std::vector<std::string> args;
    std::string out, cases, top;
    int max_pixels = lx::vision::kDefaultMaxPixels, runs = 0;
    bool profile = false, together = false, streamed = false;
    lx::cli::FormatFlags format;
    for (int i = 1; i < argc; ++i) {
      if (lx::cli::parse_format_flag(argc, argv, i, format)) continue;
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument(a + " needs a value");
        return argv[++i];
      };
      if (a == "--out") out = value();
      else if (a == "--max-pixels") max_pixels = std::stoi(value());
      else if (a == "--runs") runs = std::stoi(value());
      else if (a == "--profile") profile = true;
      else if (a == "--together") together = true;
      else if (a == "--streamed") streamed = true;
      else if (a == "--cases") cases = value();
      else if (a == "--top") top = value();
      else args.push_back(a);
    }
    if (!cases.empty()) {
      if (args.size() != 1 || top.empty()) {
        std::fprintf(stderr, "usage: dromos vision MODEL_DIR --cases CASES.json --top OUT.json [--runs N] [--together] %s\n",
                     lx::cli::kFormatUsage);
        return 2;
      }
      return run_engine_cases(args[0], cases, top, runs, together, format, max_pixels);
    }
    if (args.size() < 2) {
      std::fprintf(stderr,
                   "usage: dromos vision MODEL_DIR IMAGE... [--out DIR] [--max-pixels N] [--runs N] [--profile] "
                   "[--together]\n");
      return 2;
    }
    const std::string dir = args[0];
    const lx::MetisConfig config = lx::load_config(dir);
    if (!lx::vision::Tower::present(dir)) throw std::runtime_error(dir + " has no vision tower");

    std::vector<std::shared_ptr<const lx::vision::Image>> images;
    std::vector<double> prep_ms;
    for (size_t i = 1; i < args.size(); ++i) {
      const std::vector<uint8_t> bytes = read_file(args[i]);
      const auto t0 = std::chrono::steady_clock::now();
      images.push_back(lx::vision::prepare(bytes.data(), bytes.size(), max_pixels));
      prep_ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
    int max_patches = lx::vision::Tower::kDefaultMaxPatches;
    if (together) {
      int total = 0;
      for (const auto& im : images) total += im->patch_count();
      max_patches = std::max(max_patches, total);
    }
    const auto l0 = std::chrono::steady_clock::now();
    lx::vision::Tower tower(dir, config.hidden_size, max_patches, streamed);
    std::fprintf(stderr, "vision tower: %s of weights%s, %d patches a call, loaded in %.2f s\n",
                 std::to_string(tower.weight_bytes() >> 20).append(" MiB").c_str(),
                 streamed ? " streamed from pinned host memory" : "", tower.max_patches(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - l0).count());

    const int width = config.hidden_size;
    std::vector<lx::DeviceBuffer> embeds;
    std::vector<void*> outs;
    std::vector<const lx::vision::Image*> raw;
    for (const auto& im : images) {
      embeds.emplace_back(static_cast<size_t>(im->tokens) * width * 2);
      outs.push_back(embeds.back().data());
      raw.push_back(im.get());
    }
    void* stream = nullptr;
    if (lx_rt_stream_create(&stream) != 0) throw std::runtime_error("creating a device stream");
    auto timed = [&](const std::vector<const lx::vision::Image*>& ims, const std::vector<void*>& dst) {
      const auto t0 = std::chrono::steady_clock::now();
      tower.encode(ims, dst, stream);
      if (lx_rt_stream_sync(stream) != 0) throw std::runtime_error("the vision tower's run failed");
      return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    timed(raw, outs);  // the run whose embeddings are written, and the warm-up

    for (size_t i = 0; i < images.size(); ++i) {
      const auto& im = *images[i];
      std::string tiles;
      for (const auto& t : im.tiles) tiles += (tiles.empty() ? "" : " ") + std::to_string(t.gw * 16) + "x" + std::to_string(t.gh * 16);
      std::printf("%s: %dx%d -> %dx%d, %d tokens, %zu tiles (%s), prepared in %.1f ms\n", args[i + 1].c_str(),
                  im.source_width, im.source_height, im.width, im.height, im.tokens, im.tiles.size(), tiles.c_str(),
                  prep_ms[i]);
    }
    if (runs > 0) {
      tower.set_profiling(profile);
      for (size_t i = 0; i < images.size(); ++i) {
        std::vector<double> ms;
        lx::vision::Tower::Profile sum;
        for (int r = 0; r <= runs; ++r) {
          const double t = timed({raw[i]}, {outs[i]});
          if (r == 0) continue;
          ms.push_back(t);
          const auto& p = tower.profile();
          sum.embed += p.embed, sum.norms += p.norms, sum.qkv += p.qkv, sum.attention += p.attention;
          sum.out_proj += p.out_proj, sum.mlp += p.mlp, sum.projector += p.projector;
        }
        std::printf("%s: %d tokens encoded in %.2f ms median of %d (min %.2f)\n", args[i + 1].c_str(), images[i]->tokens,
                    median(ms), runs, *std::min_element(ms.begin(), ms.end()));
        if (profile) {
          const double k = 1e3 / runs;
          std::printf("  embed %.2f  norms %.2f  qkv %.2f  attention %.2f  out %.2f  mlp %.2f  projector %.2f ms\n",
                      sum.embed * k, sum.norms * k, sum.qkv * k, sum.attention * k, sum.out_proj * k, sum.mlp * k,
                      sum.projector * k);
        }
      }
      if (together && images.size() > 1) {
        tower.set_profiling(false);
        std::vector<double> ms;
        int tokens = 0;
        for (const auto& im : images) tokens += im->tokens;
        for (int r = 0; r <= runs; ++r) {
          const double t = timed(raw, outs);
          if (r > 0) ms.push_back(t);
        }
        std::printf("all %zu images together: %d tokens in %.2f ms median of %d\n", images.size(), tokens, median(ms), runs);
      }
    }

    if (!out.empty()) {
      std::filesystem::create_directories(out);
      nlohmann::json index = nlohmann::json::array();
      for (size_t i = 0; i < images.size(); ++i) {
        const auto& im = *images[i];
        const std::string name = std::filesystem::path(args[i + 1]).stem().string();
        std::vector<uint16_t> host(static_cast<size_t>(im.tokens) * width);
        if (lx_rt_copy(host.data(), outs[i], static_cast<int64_t>(host.size() * 2), LX_COPY_D2H, nullptr) != 0)
          throw std::runtime_error("copying the embeddings back");
        write_file(std::filesystem::path(out) / (name + ".embeds.bin"), host.data(), host.size() * 2);
        write_file(std::filesystem::path(out) / (name + ".patches.bin"), im.patches.data(), im.patches.size() * 2);
        nlohmann::json tiles = nlohmann::json::array();
        for (const auto& t : im.tiles) tiles.push_back({t.gh, t.gw});
        index.push_back({{"name", name},
                         {"path", args[i + 1]},
                         {"source", {im.source_width, im.source_height}},
                         {"size", {im.width, im.height}},
                         {"tokens", im.tokens},
                         {"tiles", tiles},
                         {"digest", im.digest}});
      }
      std::ofstream(std::filesystem::path(out) / "index.json") << index.dump(2) << "\n";
      std::fprintf(stderr, "wrote %zu images' embeddings to %s\n", images.size(), out.c_str());
    }
    lx_rt_stream_destroy(stream);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
