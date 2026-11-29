// Metis-1.7's n-gram memory on the host (docs/METIS17.md, "Where the n-gram memory lives").
//
// The tables are 11.5 GB of packed ternary values, read a handful of 14-byte rows per token, so they never go to the
// GPU: the file is memory-mapped read-only, the CPU decodes exactly the rows a step needs, and only the decoded values
// (16 rows of 64, 2 KB of bf16 per token) cross to the device. What makes that fast on a cold disk is asking for every
// row of a step at once: the gather first advises the kernel of all its pages (one batch of reads in flight instead of
// one fault at a time), a step with many rows to read splits them over a few threads, and a small cache keeps the rows
// decode keeps reading.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "core/config.h"
#include "core/safetensors.h"

namespace lx {

class NgramMemory {
 public:
  NgramMemory(const std::filesystem::path& dir, const Metis17Spec& spec);
  ~NgramMemory();
  NgramMemory(const NgramMemory&) = delete;
  NgramMemory& operator=(const NgramMemory&) = delete;

  // One token's context: its canonical id and the canonical ids of up to history() earlier tokens of its sequence,
  // oldest first; n is how many of those exist (positions before the sequence start have none).
  struct Context {
    uint32_t ids[4];
    int n = 0;  // ids[0 .. n) are the earlier tokens; ids[n] is the token itself
  };

  uint32_t canonical(int32_t token) const;
  // The id an image's token reads as: an n-gram whose window holds one has no row (its values are zeros), as in training.
  static constexpr uint32_t kMasked = 0xFFFFFFFFu;
  int history() const noexcept { return history_; }
  int width() const noexcept { return width_; }  // values per token: tables * value_dim

  // The values of `count` tokens, bf16 [count, width()], into out.
  void gather(const Context* tokens, int count, uint16_t* out);

  // Starts the disk reads of the rows a later gather of these tokens will read, on a thread of its own, and returns at
  // once: by the time that step comes, a cold disk has brought them in behind the step before (a prompt's next chunk).
  void read_ahead(const Context* tokens, int count);

  // Measurement: rows read, rows served by the cache, and the time spent in gather.
  struct Stats {
    uint64_t rows = 0, cached = 0;
    double seconds = 0.0;
  };
  Stats stats() const;
  void reset_stats();

  // Where the tables live and what reading them costs: one line for doctor and the plan.
  std::string placement() const;
  size_t file_bytes() const noexcept { return file_.size(); }

 private:
  struct Table {
    int order = 0;
    uint64_t seed = 0, mult = 0;
    const uint8_t* trits = nullptr;
    const uint16_t* scales = nullptr;
  };
  // The row of table `ti` for one token, or -1 when the token has too little history for the table's order or its
  // window holds an image token (kMasked).
  int64_t row_of(int ti, const Context& c) const;
  void decode_row(int ti, int64_t row, uint16_t* out);
  bool cached(int ti, int64_t row) const;
  static size_t line_of(uint64_t tag);
  void advise(int ti, int64_t row) const;
  void run_parallel(int jobs, const std::function<void(int)>& job);

  MappedFile file_;
  int fd_ = -1;  // the tables file again, where read advice goes through a descriptor (macOS: advise())
  std::vector<uint32_t> canonical_;
  std::vector<Table> tables_;
  int64_t rows_ = 0;
  int value_dim_ = 64, width_ = 0, history_ = 0, trits_per_byte_ = 5;

  // The decoded-row cache: direct-mapped on (table, row), each line one row's bf16 values and its tag.
  static constexpr int kCacheLines = 1 << 16;
  std::vector<uint64_t> tags_;
  std::vector<uint16_t> lines_;

  // The gather's threads, for steps with many rows to read.
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable work_cv_, done_cv_;
  const std::function<void(int)>* job_ = nullptr;
  int jobs_ = 0, next_job_ = 0, pending_ = 0;
  uint64_t generation_ = 0;
  bool stop_ = false;

  // The read-ahead thread and the tokens waiting for it.
  std::thread advisor_;
  std::mutex ahead_mu_;
  std::condition_variable ahead_cv_;
  std::vector<Context> ahead_;
  bool ahead_stop_ = false;

  std::atomic<uint64_t> rows_read_{0}, rows_cached_{0};
  std::atomic<uint64_t> nanos_{0};
};

}  // namespace lx
