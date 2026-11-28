// The plan's memory against the allocator: load a checkpoint (ModelWeights, in its own format), build the model the
// plan would give it (4 sequences of 4096 positions, 512 tokens per step), and compare the device memory the load
// and the model take with the plan's accounting: the weights (and the BF16X decode copies), the state,
// the cache and the step's scratch for the format's maths. Needs the GPU and the folders: LX_MODEL_DIR (BF16, with
// and without the copies, and the lossless BF16X target), LX_CKPT_FP8_DIR and LX_CKPT_NVFP4_DIR; each is skipped
// without its folder. Metis-1.7's plan counts every allocation exactly (runtime/plan.cpp, Memory17): with
// LX_M17_FP8_DIR and LX_M17_NVFP4_DIR, its folders are loaded and built as a plan gives them, and the device memory
// they take is checked against the plan's count to the page.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

#include "core/checkpoint.h"
#include "core/config.h"
#include "core/device.h"
#include "core/safetensors.h"
#include "cuda/kernels.h"
#include "doctest.h"
#include "model/metis.h"
#include "model/metis17.h"
#include "runtime/plan.h"

namespace {

// Tensors the engine never reads that the loader still uploads as plain tensors: the k_router / k_budget /
// depth_budget family (ModelWeights skips the tied lm_head and the n-gram tables).
bool unused_tensor(const std::string& name) {
  return name.find("ngram") == std::string::npos && name.find("lm_head") == std::string::npos &&
         (name.find("k_router") != std::string::npos || name.find("k_budget") != std::string::npos ||
          name.find("depth_budget") != std::string::npos);
}

}  // namespace

namespace {

// Loads `dir` in `target` (with the BF16X decode copies when asked), builds the model the plan would give it on this
// GPU (4 sequences of 4096 positions, 512 tokens per step), and compares the device memory the load and the model
// take with the plan's accounting.
void check_memory(const char* dir, lx_wtype target, bool bf16x) {
  using namespace lx;
  using namespace lx::runtime;
  const MetisConfig config = load_config(dir);
  const SafetensorsSet set = SafetensorsSet::open(dir);
  size_t unused = 0;
  for (const auto& [name, t] : set.tensors())
    if (unused_tensor(name)) unused += t.bytes;

  const lx::ModelFormats formats = model_formats(target, query_device(0), bf16x);
  int64_t free_before = 0, total = 0;
  REQUIRE(lx_rt_device_sync() == 0);
  REQUIRE(lx_rt_mem_info(&free_before, &total) == 0);
  {
    LoadOptions options;
    options.target = target;
    const ModelWeights weights = ModelWeights::load(dir, config, options);
    const int slots = 4, capacity = 4096, tokens = 512;
    MetisModel model(config, weights, formats, slots, capacity, tokens);
    REQUIRE(lx_rt_device_sync() == 0);
    int64_t free_after = 0;
    REQUIRE(lx_rt_mem_info(&free_after, &total) == 0);

    const double measured = static_cast<double>(free_before - free_after);
    const double predicted = static_cast<double>(weight_bytes(config, target, bf16x).total() + unused +
                                                 slots * state_bytes_per_slot(config) +
                                                 slots * capacity * kv_bytes_per_position(config) +
                                                 scratch_bytes(config, tokens, slots, formats));
    std::printf("  %-6s%s measured %.3f GiB, planned %.3f GiB (%+.2f%%)\n", format_name(target).c_str(),
                bf16x ? " + BF16X copies" : "", measured / (1ull << 30), predicted / (1ull << 30),
                100.0 * (predicted - measured) / measured);
    INFO(format_name(target) << (bf16x ? " with BF16X copies" : "") << ": measured " << measured << " predicted "
                             << predicted);
    CHECK(std::fabs(measured - predicted) / predicted < 0.02);
  }
}

}  // namespace

TEST_CASE("the plan's memory matches what the model allocates") {
  if (const char* dir = std::getenv("LX_MODEL_DIR")) {
    check_memory(dir, LX_W_BF16, false);
    if (lx::runtime::bf16x_available()) {
      check_memory(dir, LX_W_BF16, true);
      check_memory(dir, LX_W_BF16X, false);
    }
  }
  // The quantized folders with and without the BF16X copies of the BF16 tensors they keep wide.
  const bool copies = lx::runtime::bf16x_available();
  if (const char* dir = std::getenv("LX_CKPT_FP8_DIR")) {
    check_memory(dir, LX_W_FP8, false);
    if (copies) check_memory(dir, LX_W_FP8, true);
  }
  if (const char* dir = std::getenv("LX_CKPT_NVFP4_DIR")) {
    check_memory(dir, LX_W_NVFP4, false);
    if (copies) check_memory(dir, LX_W_NVFP4, true);
  }
}

namespace {

constexpr int64_t kPage = 2 << 20;  // the driver's allocation granule (runtime/plan.cpp, kDevicePage)
int64_t pages(size_t bytes) { return (static_cast<int64_t>(bytes) + kPage - 1) / kPage * kPage; }

// Plans `dir` for `sequences` of `context` on this GPU, loads it and builds the model the plan gives, and checks what
// the load and the model take against the plan's own terms: the load's allocations (ModelWeights::layout) page for
// page, and the model's arena exactly as Metis17Model::footprint walks it over the loaded weights, with nothing outside
// it. The plan's count of the arena (the copies' overflow records allowed for, not read) holds it.
void check_memory17(const char* dir, int sequences, int context) {
  using namespace lx;
  using namespace lx::runtime;
  const MetisConfig config = load_config(dir);
  PlanRequest req;
  req.sequences = sequences;
  req.context = context;
  const DeviceInfo device = query_device(0);
  const Plan plan = make_plan(device, config, inspect_checkpoint(dir), req);
  REQUIRE(!plan.offload.enabled);
  const ModelWeights::Layout layout = ModelWeights::layout(dir, config, plan.weights);
  int64_t planned_weights = 0;
  for (const size_t a : layout.allocations) planned_weights += pages(a);
  const ModelFormats formats = plan.formats();
  const Metis17Model::Footprint estimate = Metis17Model::footprint(config, layout.held, formats, plan.max_slots,
                                                                  plan.kv_capacity, plan.max_step_tokens, false);

  int64_t free_before = 0, free_loaded = 0, free_warm = 0, free_built = 0, total = 0;
  REQUIRE(lx_rt_device_sync() == 0);
  REQUIRE(lx_rt_mem_info(&free_before, &total) == 0);
  LoadOptions options;
  options.target = plan.weights;
  const ModelWeights weights = ModelWeights::load(dir, config, options);
  REQUIRE(lx_rt_device_sync() == 0);
  REQUIRE(lx_rt_mem_info(&free_loaded, &total) == 0);
  CHECK(weights.held() == layout.held);
  const Metis17Model::Footprint footprint = Metis17Model::footprint(config, layout.held, formats, plan.max_slots,
                                                                   plan.kv_capacity, plan.max_step_tokens, false, &weights);
  // the overflow records the plan allows for hold the ones the weights have
  CHECK(footprint.bytes == estimate.bytes);
  CHECK(footprint.copy_bytes() >= estimate.copy_bytes());
  CHECK(footprint.copy_bytes() - estimate.copy_bytes() <= estimate.copy_bytes() / 4096);
  std::printf("  overflow records %zu bytes in %zu of copies\n", footprint.copy_bytes() - estimate.copy_bytes(),
              estimate.copy_bytes());
  // A first build loads the kernels the constructor runs (the BF16X encoder, the probes), whose code takes device
  // memory of its own; the build measured after it allocates its arena alone.
  { const Metis17Model warm(dir, config, weights, formats, plan.max_slots, plan.kv_capacity, plan.max_step_tokens); }
  REQUIRE(lx_rt_device_sync() == 0);
  REQUIRE(lx_rt_mem_info(&free_warm, &total) == 0);
  {
    Metis17Model model(dir, config, weights, formats, plan.max_slots, plan.kv_capacity, plan.max_step_tokens);
    REQUIRE(lx_rt_device_sync() == 0);
    REQUIRE(lx_rt_mem_info(&free_built, &total) == 0);
    const Metis17Model::Arena arena = model.arena();
    std::printf("  Metis-1.7 %-5s %d x %d: weights %.3f GB (planned %.3f), model %.3f GB (planned %.3f), "
                "%zu bytes outside the arena\n",
                format_name(plan.weights).c_str(), plan.max_slots, plan.kv_capacity, (free_before - free_loaded) / 1e9,
                planned_weights / 1e9, (free_warm - free_built) / 1e9, pages(footprint.total()) / 1e9, arena.outside);
    // The constructor allocated exactly what footprint walks: one arena, every byte of it handed out.
    CHECK(arena.size == footprint.total());
    CHECK(arena.used == arena.size);
    CHECK(arena.outside == 0);
    // The device memory the load and the model took, against the plan's pages.
    CHECK(free_before - free_loaded == planned_weights);
    CHECK(free_warm - free_built == pages(footprint.total()));
  }
}

}  // namespace

TEST_CASE("Metis-1.7's plan counts the device memory its load and model take, to the page") {
  // FP8 at the most sequences the RTX 5070 Ti holds (its BF16X copies partly left out), NVFP4 with every copy.
  if (const char* dir = std::getenv("LX_M17_FP8_DIR")) {
    check_memory17(dir, 32, 784);
    check_memory17(dir, 4, 8192);
  }
  if (const char* dir = std::getenv("LX_M17_NVFP4_DIR")) {
    check_memory17(dir, 64, 784);
    check_memory17(dir, 2, 16384);  // past the base context: the CSA indexer's buffers
  }
}
