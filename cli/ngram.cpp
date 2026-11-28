// dromos ngram MODEL_DIR [PROMPTS_JSON] [TOKENS]: what reading Metis-1.7's n-gram memory costs on this machine.
//
// The tables stay on the host, memory-mapped, and each token reads 16 rows of them (docs/METIS17.md, "Where the
// n-gram memory lives"). This times the gather the model runs, on the token contexts of real text (PROMPTS_JSON, token
// ids by prompt; random ids without it), in the states a run meets:
//   cold disk   none of the file in the page cache (Linux: posix_fadvise DONTNEED; macOS: msync MS_INVALIDATE, which
//               drops a file's clean pages without privileges; elsewhere the first pass over a file nothing has read
//               yet, which the output says)
//   warm RAM    every page in the page cache, the decoded-row cache empty (a fresh table reader)
//   row cache   the same tokens again on the same reader
// each as a decode step (one token at a time: the latency that adds to a token unless the device hides it behind the
// layers before the first injection; warm, also one token of each of 8 to 64 streams, as a batched step reads them)
// and as a prefill step (512 tokens in one gather: its throughput). Where the page
// cache can be dropped, a last pass reads each prefill step ahead (NgramMemory::read_ahead) 250 ms before its gather,
// standing in for the device's work on the step before, which serving reads ahead behind (a 512-token prefill step is
// about 1 s on an M5 and 0.1 s on the RTX 5070 Ti).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/config.h"
#include "model/ngram.h"
#include "platform/posix.h"

namespace {

using Clock = std::chrono::steady_clock;

double us_since(Clock::time_point t) { return std::chrono::duration<double, std::micro>(Clock::now() - t).count(); }

// Drops the file's pages from the page cache; false where the system has no way to ask for that.
bool evict(const std::filesystem::path& file) {
#if defined(__linux__)
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) return false;
  const bool ok = ::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED) == 0;
  ::close(fd);
  return ok;
#elif defined(__APPLE__)
  // Invalidating a shared mapping of the file drops its pages from the unified buffer cache, for every mapping of it.
  const int fd = ::open(file.c_str(), O_RDONLY);
  if (fd < 0) return false;
  struct stat st {};
  bool ok = ::fstat(fd, &st) == 0 && st.st_size > 0;
  void* p = ok ? ::mmap(nullptr, static_cast<size_t>(st.st_size), PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
  ::close(fd);
  if (p == MAP_FAILED) return false;
  ok = ::msync(p, static_cast<size_t>(st.st_size), MS_INVALIDATE) == 0;
  ::munmap(p, static_cast<size_t>(st.st_size));
  return ok;
#else
  (void)file;
  return false;
#endif
}

std::vector<lx::NgramMemory::Context> contexts(const lx::NgramMemory& mem, const std::vector<int32_t>& tokens) {
  std::vector<lx::NgramMemory::Context> out(tokens.size());
  const int h = mem.history();
  for (size_t i = 0; i < tokens.size(); ++i) {
    const int n = static_cast<int>(std::min<size_t>(i, static_cast<size_t>(h)));
    for (int j = 0; j < n; ++j) out[i].ids[j] = mem.canonical(tokens[i - static_cast<size_t>(n) + static_cast<size_t>(j)]);
    out[i].ids[n] = mem.canonical(tokens[i]);
    out[i].n = n;
  }
  return out;
}

struct Timing {
  double p50 = 0, p99 = 0, mean = 0;
};
Timing summarize(std::vector<double> v) {
  Timing t;
  if (v.empty()) return t;
  std::sort(v.begin(), v.end());
  t.p50 = v[v.size() / 2];
  t.p99 = v[std::min(v.size() - 1, v.size() * 99 / 100)];
  for (double x : v) t.mean += x;
  t.mean /= static_cast<double>(v.size());
  return t;
}

// One token at a time, as decode reads it.
Timing decode_pass(lx::NgramMemory& mem, const std::vector<lx::NgramMemory::Context>& ctx, std::vector<uint16_t>& out) {
  std::vector<double> us;
  us.reserve(ctx.size());
  for (const auto& c : ctx) {
    const auto t0 = Clock::now();
    mem.gather(&c, 1, out.data());
    us.push_back(us_since(t0));
  }
  return summarize(us);
}

// One token of each of `streams` sequences a gather, as a batched decode step reads them: microseconds per step.
Timing step_pass(lx::NgramMemory& mem, const std::vector<lx::NgramMemory::Context>& ctx, size_t streams,
                 std::vector<uint16_t>& out) {
  std::vector<double> us;
  for (size_t at = 0; at + streams <= ctx.size(); at += streams) {
    const auto t0 = Clock::now();
    mem.gather(ctx.data() + at, static_cast<int>(streams), out.data());
    us.push_back(us_since(t0));
  }
  return summarize(us);
}

// 512 tokens a gather, as a prefill step reads them: microseconds per step.
Timing prefill_pass(lx::NgramMemory& mem, const std::vector<lx::NgramMemory::Context>& ctx, std::vector<uint16_t>& out) {
  std::vector<double> us;
  for (size_t at = 0; at + 512 <= ctx.size(); at += 512) {
    const auto t0 = Clock::now();
    mem.gather(ctx.data() + at, 512, out.data());
    us.push_back(us_since(t0));
  }
  return summarize(us);
}

}  // namespace

int cmd_ngram(int argc, char** argv) {
  try {
    if (argc < 2) {
      std::fprintf(stderr, "usage: dromos ngram MODEL_DIR [PROMPTS_JSON] [TOKENS]\n");
      return 2;
    }
    const std::filesystem::path dir = argv[1];
    const lx::MetisConfig config = lx::load_config(dir.string());
    if (!config.metis17) throw std::runtime_error("only Metis-1.7 has an n-gram memory");
    const size_t want = argc >= 4 ? static_cast<size_t>(std::atol(argv[3])) : 4096;
    std::vector<int32_t> text;
    if (argc >= 3) {
      nlohmann::json prompts;
      std::ifstream(argv[2]) >> prompts;
      for (auto& [name, ids] : prompts.items())
        for (int32_t id : ids.get<std::vector<int32_t>>()) text.push_back(id);
    }
    std::mt19937 rng(7);
    std::vector<int32_t> tokens(want);
    for (size_t i = 0; i < want; ++i)
      tokens[i] = text.empty() ? static_cast<int32_t>(rng() % static_cast<uint32_t>(config.vocab_size))
                               : text[(i * 7919) % text.size()];  // a stride through the text, not its own repeats
    const std::filesystem::path file = dir / config.m17.ngram_file;

    std::vector<uint16_t> out;
    const bool can_evict = evict(file);
    auto mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
    out.resize(static_cast<size_t>(512) * mem->width());
    std::printf("%s\n", mem->placement().c_str());
    const auto ctx = contexts(*mem, tokens);
    const auto half = std::vector<lx::NgramMemory::Context>(ctx.begin(), ctx.begin() + static_cast<long>(ctx.size() / 2));
    const auto rest = std::vector<lx::NgramMemory::Context>(ctx.begin() + static_cast<long>(ctx.size() / 2), ctx.end());

    // cold: the decode half, then (evicted again) the prefill half
    const Timing cold_d = decode_pass(*mem, half, out);
    if (can_evict) evict(file);
    const Timing cold_p = prefill_pass(*mem, rest, out);
    // warm page cache, fresh reader (its decoded-row cache empty). Every page is read once first: dropping the cache
    // for the cold prefill can drop the cold decode pass's pages too (macOS drops mapped pages, Linux keeps them).
    mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
    prefill_pass(*mem, half, out);
    prefill_pass(*mem, rest, out);
    mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
    const Timing warm_d = decode_pass(*mem, half, out);
    mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
    const Timing warm_p = prefill_pass(*mem, rest, out);
    // the row cache: the same tokens again on the same reader
    const Timing hit_d = decode_pass(*mem, rest, out);
    // batched decode steps, warm, each on a fresh reader
    const size_t widths[] = {8, 16, 24, 32, 64};
    Timing step_d[5];
    for (int w = 0; w < 5; ++w) {
      mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
      step_d[w] = step_pass(*mem, half, widths[w], out);
    }
    // cold again, each prefill step read ahead first
    Timing ahead_p;
    if (can_evict) {
      mem.reset();  // Linux drops no page a mapping still holds
      evict(file);
      mem = std::make_unique<lx::NgramMemory>(dir, config.m17);
      std::vector<double> us;
      for (size_t at = 0; at + 512 <= rest.size(); at += 512) {
        mem->read_ahead(rest.data() + at, 512);
        std::this_thread::sleep_for(std::chrono::milliseconds(250));
        const auto t0 = Clock::now();
        mem->gather(rest.data() + at, 512, out.data());
        us.push_back(us_since(t0));
      }
      ahead_p = summarize(us);
    }

    std::printf("%zu tokens of %s, %d rows a token\n", tokens.size(), text.empty() ? "random ids" : "the prompts' text",
                mem->width() / 64);
    std::printf("cold disk%s\n", can_evict ? " (page cache dropped)" : " (the first read of a file nothing has read: run it before "
                                                                        "anything else touches the file)");
    std::printf("  decode   one token: p50 %8.1f us   p99 %8.1f us   mean %8.1f us\n", cold_d.p50, cold_d.p99, cold_d.mean);
    std::printf("  prefill  512 tokens: p50 %8.1f us   (%.2f us a token)\n", cold_p.p50, cold_p.p50 / 512);
    std::printf("warm RAM (page cache, no decoded rows)\n");
    std::printf("  decode   one token: p50 %8.1f us   p99 %8.1f us   mean %8.1f us\n", warm_d.p50, warm_d.p99, warm_d.mean);
    std::printf("  prefill  512 tokens: p50 %8.1f us   (%.2f us a token)\n", warm_p.p50, warm_p.p50 / 512);
    for (int w = 0; w < 5; ++w)
      std::printf("  decode   %2zu streams: p50 %8.1f us   p99 %8.1f us   mean %8.1f us\n", widths[w], step_d[w].p50,
                  step_d[w].p99, step_d[w].mean);
    std::printf("row cache (the same tokens again)\n");
    std::printf("  decode   one token: p50 %8.1f us   p99 %8.1f us   mean %8.1f us\n", hit_d.p50, hit_d.p99, hit_d.mean);
    if (can_evict) {
      std::printf("cold disk, each prefill step read ahead 250 ms before it\n");
      std::printf("  prefill  512 tokens: p50 %8.1f us   (%.2f us a token)\n", ahead_p.p50, ahead_p.p50 / 512);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
