// dromos prefill: time one sequence's prefill of T tokens (only the last row's logits, as serving asks for
// them), for measuring prefill throughput. Tokens are taken from PROMPTS_JSON, concatenated and repeated
// to T, so the experts see text-like routing. The first run warms up; the median of the rest is reported.
// The weights load in the folder's format or the one --weights names (cli/common.h, load_weights).
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/common.h"
#include "core/checkpoint.h"
#include "core/config.h"
#include "cuda/kernels.h"
#include "model/metis.h"
#include "model/model.h"

int cmd_prefill(int argc, char** argv) {
  try {
    lx::cli::FormatFlags format;
    std::vector<std::string> args;
    for (int i = 1; i < argc; ++i)
      if (!lx::cli::parse_format_flag(argc, argv, i, format)) args.push_back(argv[i]);
    if (args.size() != 3 && args.size() != 4) {
      std::fprintf(stderr, "usage: dromos prefill MODEL_DIR PROMPTS_JSON T [RUNS] %s\n", lx::cli::kFormatUsage);
      return 2;
    }
    const std::string dir = args[0];
    const int T = std::stoi(args[2]);
    const int runs = args.size() == 4 ? std::stoi(args[3]) : 5;
    nlohmann::json prompts;
    std::ifstream(args[1]) >> prompts;
    std::vector<int32_t> text;
    for (auto& [name, ids] : prompts.items())
      for (int32_t id : ids.get<std::vector<int32_t>>()) text.push_back(id);
    if (text.empty()) throw std::runtime_error("no tokens in the prompts");
    std::vector<int32_t> tokens(T);
    for (int i = 0; i < T; ++i) tokens[i] = text[i % text.size()];

    const lx::MetisConfig config = lx::load_config(dir);
    // Another model's prompts (Metis-1.7's ids run past Logos's 65,536) would read past the embedding table.
    for (const int32_t id : text)
      if (id < 0 || id >= config.vocab_size)
        throw std::runtime_error("the prompts hold token " + std::to_string(id) + ", outside this model's vocabulary of " +
                                 std::to_string(config.vocab_size) + ": they were tokenized for another model");
    // The prompt goes through in steps as the engine's plan takes it: steps of 512 tokens on Metis-1.7 (its plan's
    // step, which pass 0's saved streams size), and of at most 2048 on Metis-1.6, the largest step its plan gives
    // (kMaxStepTokens, runtime/plan.cpp). A larger step runs, and is slower: on the RTX 5070 Ti, Logos read 4,096
    // tokens 0.5 to 0.9% faster in two steps of 2,048 than in one, and 8,192 tokens 0.4 to 0.6% faster than in steps
    // of 4,096 (NVFP4 and FP8, the best of interleaved rounds). LX_PREFILL_CHUNK sets another.
    int chunk = config.metis17 ? 512 : 2048;
    if (const char* e = std::getenv("LX_PREFILL_CHUNK"); e && *e) chunk = std::max(1, std::atoi(e));
    chunk = std::min(chunk, T);
    const lx::cli::LoadedWeights loaded = lx::cli::load_weights(dir, config, format);
    std::fprintf(stderr, "%s\n", loaded.description.c_str());
    const std::unique_ptr<lx::Model> owned =
        lx::make_model(dir, config, *loaded.weights, loaded.formats, 1, std::max(4096, T), chunk, nullptr, false);
    lx::Model& model = *owned;
    float* d_logits = nullptr;
    const int64_t logit_bytes = static_cast<int64_t>(sizeof(float) * config.vocab_size);
    if (lx_rt_alloc(reinterpret_cast<void**>(&d_logits), logit_bytes) != 0)
      throw std::runtime_error("device allocation of " + std::to_string(logit_bytes) + " bytes");
    void* stream = nullptr;
    if (lx_rt_stream_create(&stream) != 0) throw std::runtime_error("creating a device stream");
    void* e0 = nullptr;
    void* e1 = nullptr;
    if (lx_rt_event_create_timed(&e0) != 0) throw std::runtime_error("creating a timing event");
    if (lx_rt_event_create_timed(&e1) != 0) throw std::runtime_error("creating a timing event");
    std::vector<float> ms;
    for (int r = 0; r <= runs; ++r) {
      model.reset_slot(0);
      lx_rt_event_record(e0, stream);
      for (int at = 0; at < T; at += chunk) {
        const int n = std::min(chunk, T - at);
        lx::StepBatch step{std::vector<int32_t>(tokens.begin() + at, tokens.begin() + at + n), {0, n}, {0}};
        model.forward(step, d_logits, false, stream);
        model.read_ahead(tokens, at + n, std::min(T, at + n + chunk));  // as the engine does (Model::read_ahead)
      }
      lx_rt_event_record(e1, stream);
      lx_rt_event_sync(e1);
      float t = 0;
      lx_rt_event_elapsed(e0, e1, &t);
      if (r > 0) ms.push_back(t);
    }
    if (const int err = lx_rt_last_error())
      throw std::runtime_error(std::string(lx_rt_error_string(err)) + " during the run");
    std::sort(ms.begin(), ms.end());
    const float med = ms[ms.size() / 2];
    std::printf("prefill %d tokens in steps of %d: %.1f ms median of %d (min %.1f), %.0f tok/s\n", T, chunk, med, runs,
                ms.front(), T / (med / 1e3));
    lx_rt_free(d_logits);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
  return 0;
}
