// Metis-1.7's n-gram memory on the host (ngram.h).
#include "model/ngram.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

#include "platform/posix.h"

namespace lx {
namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

// A 64-trit row starting at any phase within a byte covers at most this many bytes.
constexpr int kSpanBytes = 14;

constexpr uint64_t kEmptyTag = ~0ull;

// 5 base-3 digits per byte, least significant first: the digits of every byte value.
struct TritTable {
  uint8_t d[256][5];
  TritTable() {
    for (int b = 0; b < 256; ++b) {
      int v = b;
      for (int i = 0; i < 5; ++i) {
        d[b][i] = static_cast<uint8_t>(v % 3);
        v /= 3;
      }
    }
  }
};
const TritTable kTrits;

size_t page_size() {
#if defined(_WIN32)
  return 4096;
#else
  static const size_t p = static_cast<size_t>(sysconf(_SC_PAGESIZE));
  return p;
#endif
}

}  // namespace

namespace {

std::filesystem::path tables_path(const std::filesystem::path& dir, const Metis17Spec& spec) {
  return dir / (spec.ngram_file.empty() ? std::string("ngram_memory.safetensors") : spec.ngram_file);
}

// The tables file (an incomplete folder is refused naming what it lacks).
std::filesystem::path tables_file(const std::filesystem::path& dir, const Metis17Spec& spec) {
  MetisConfig c;
  c.metis17 = true;
  c.m17 = spec;
  require_metis17_files(dir.string(), c);
  return tables_path(dir, spec);
}

#if defined(__APPLE__)
// Queues a read of [offset, offset + bytes) of the file into the page cache and returns without waiting for it.
void queue_read(int fd, uintptr_t offset, size_t bytes) {
  radvisory ra{};
  ra.ra_offset = static_cast<off_t>(offset);
  ra.ra_count = static_cast<int>(bytes);
  ::fcntl(fd, F_RDADVISE, &ra);
}
#endif

}  // namespace

NgramMemory::NgramMemory(const std::filesystem::path& dir, const Metis17Spec& spec) : file_(tables_file(dir, spec)) {
  if (spec.ngram_trits_per_byte != 5) throw std::runtime_error("the n-gram memory packs 5 trits per byte");
  value_dim_ = spec.ngram_value_dim;
  if (value_dim_ != 64) throw std::runtime_error("the n-gram memory's rows are 64 values");
  rows_ = spec.ngram_rows_per_table;
  history_ = spec.ngram_history();
  if (history_ > 3) throw std::runtime_error("n-gram orders above 4 are not supported");
  trits_per_byte_ = spec.ngram_trits_per_byte;

  // The safetensors header of the tables file: every table's trits and scales.
  const auto* base = reinterpret_cast<const uint8_t*>(file_.data());
  if (file_.size() < 8) throw std::runtime_error("the n-gram file is truncated");
  uint64_t hlen = 0;
  std::memcpy(&hlen, base, 8);
  if (8 + hlen > file_.size()) throw std::runtime_error("the n-gram file's header is truncated");
  const json hdr = json::parse(std::string(reinterpret_cast<const char*>(base + 8), hlen));
  const uint8_t* body = base + 8 + hlen;
  auto tensor = [&](const std::string& name, const char* dtype, uint64_t bytes) -> const uint8_t* {
    if (!hdr.contains(name)) throw std::runtime_error("the n-gram file has no " + name);
    const json& t = hdr.at(name);
    if (t.at("dtype").get<std::string>() != dtype) throw std::runtime_error(name + " is not " + dtype);
    const uint64_t a = t.at("data_offsets")[0].get<uint64_t>(), b = t.at("data_offsets")[1].get<uint64_t>();
    if (b - a < bytes || 8 + hlen + b > file_.size()) throw std::runtime_error(name + " is shorter than its table");
    return body + a;
  };
  const uint64_t trit_bytes = (static_cast<uint64_t>(rows_) * value_dim_ + trits_per_byte_ - 1) / trits_per_byte_;
  for (int order : spec.ngram_orders) {
    for (int h = 0; h < spec.ngram_tables_per_order; ++h) {
      const std::string name = "ngram_memory.tables.o" + std::to_string(order) + "_h" + std::to_string(h) +
                               ".embedding.weight";
      Table t;
      t.order = order;
      t.seed = static_cast<uint64_t>(spec.ngram_hash_seeds.at(static_cast<size_t>(h))) % static_cast<uint64_t>(rows_);
      t.mult = static_cast<uint64_t>(spec.ngram_hash_multiplier) + 2ull * static_cast<uint64_t>(h);
      t.trits = tensor(name + ".trits", "U8", trit_bytes);
      t.scales = reinterpret_cast<const uint16_t*>(tensor(name + ".scales", "BF16", static_cast<uint64_t>(rows_) * 2));
      tables_.push_back(t);
    }
  }
  width_ = static_cast<int>(tables_.size()) * value_dim_;
  // Rows are read at random: no readahead around them.
  ::madvise(const_cast<std::byte*>(file_.data()), file_.size(), MADV_RANDOM);
#if defined(__APPLE__)
  fd_ = ::open(tables_path(dir, spec).c_str(), O_RDONLY);  // read advice goes through it (advise()), else madvise
#endif

  // canonical ids: uint32 little-endian, one per token id
  const auto ids_path = dir / (spec.ngram_canonical_ids.empty() ? std::string("NGRAM_CANONICAL_IDS.uint32")
                                                                : spec.ngram_canonical_ids);
  std::ifstream in(ids_path, std::ios::binary | std::ios::ate);
  if (!in) throw std::runtime_error("cannot open " + ids_path.string());
  const auto size = static_cast<size_t>(in.tellg());
  if (size % 4 != 0 || size == 0) throw std::runtime_error(ids_path.string() + " is not a uint32 array");
  canonical_.resize(size / 4);
  in.seekg(0);
  in.read(reinterpret_cast<char*>(canonical_.data()), static_cast<std::streamsize>(size));
  if (!in) throw std::runtime_error("cannot read " + ids_path.string());

  tags_.assign(kCacheLines, kEmptyTag);
  lines_.assign(static_cast<size_t>(kCacheLines) * value_dim_, 0);

  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const int threads = static_cast<int>(std::min(8u, hw > 2 ? hw - 1 : 1u));
  for (int i = 0; i < threads; ++i)
    workers_.emplace_back([this] {
      uint64_t seen = 0;
      for (;;) {
        std::unique_lock<std::mutex> lock(mu_);
        work_cv_.wait(lock, [&] { return stop_ || generation_ != seen; });
        if (stop_) return;
        seen = generation_;
        while (next_job_ < jobs_) {
          const int j = next_job_++;
          const auto* job = job_;
          lock.unlock();
          (*job)(j);
          lock.lock();
          if (--pending_ == 0) done_cv_.notify_all();
        }
      }
    });
  // Read-ahead only issues advice (row_of and advise read nothing that changes), so it needs no lock beyond its queue.
  advisor_ = std::thread([this] {
    std::vector<Context> batch;
    for (;;) {
      {
        std::unique_lock<std::mutex> lock(ahead_mu_);
        ahead_cv_.wait(lock, [&] { return ahead_stop_ || !ahead_.empty(); });
        if (ahead_stop_) return;
        batch.swap(ahead_);
        ahead_.clear();
      }
      const int n_tab = static_cast<int>(tables_.size());
      for (const Context& c : batch)
        for (int ti = 0; ti < n_tab; ++ti)
          if (const int64_t r = row_of(ti, c); r >= 0) advise(ti, r);
      batch.clear();
    }
  });
}

NgramMemory::~NgramMemory() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stop_ = true;
  }
  work_cv_.notify_all();
  for (std::thread& t : workers_) t.join();
  {
    std::lock_guard<std::mutex> lock(ahead_mu_);
    ahead_stop_ = true;
  }
  ahead_cv_.notify_all();
  if (advisor_.joinable()) advisor_.join();
  if (fd_ >= 0) ::close(fd_);
}

uint32_t NgramMemory::canonical(int32_t token) const {
  if (token < 0 || static_cast<size_t>(token) >= canonical_.size()) return 0;
  return canonical_[static_cast<size_t>(token)];
}

int64_t NgramMemory::row_of(int ti, const Context& c) const {
  const Table& t = tables_[static_cast<size_t>(ti)];
  if (c.n < t.order - 1) return -1;
  const uint64_t R = static_cast<uint64_t>(rows_);
  uint64_t key = t.seed;
  for (int off = t.order - 1; off >= 0; --off) {
    const uint32_t raw = c.ids[c.n - off];
    if (raw == kMasked) return -1;
    const uint64_t id = raw;
    key = (key * t.mult + id + 1) % R;
  }
  return static_cast<int64_t>(key);
}

void NgramMemory::advise(int ti, int64_t row) const {
  const Table& t = tables_[static_cast<size_t>(ti)];
  const size_t page = page_size();
  const auto start = reinterpret_cast<uintptr_t>(t.trits + (row * value_dim_) / trits_per_byte_);
  const uintptr_t a = start & ~(page - 1);
  const uintptr_t b = (start + kSpanBytes + page - 1) & ~(page - 1);
  const auto sc = reinterpret_cast<uintptr_t>(t.scales + row) & ~(page - 1);
#if defined(__APPLE__)
  // macOS serves MADV_WILLNEED by reading the range inside the call, one page after another (75 us a page on an M5's
  // SSD, no faster than faulting the pages in), so a step's rows would still reach the disk one read at a time.
  // F_RDADVISE queues the reads and returns, into the same unified buffer cache the mapping reads: a decode step's 32
  // cold pages arrive in 0.27 ms instead of 2.3 ms, and on a page already in memory the call costs 0.4 us.
  if (fd_ >= 0) {
    const auto origin = reinterpret_cast<uintptr_t>(file_.data());
    queue_read(fd_, a - origin, b - a);
    queue_read(fd_, sc - origin, page);
    return;
  }
#endif
  ::madvise(reinterpret_cast<void*>(a), b - a, MADV_WILLNEED);
  ::madvise(reinterpret_cast<void*>(sc), page, MADV_WILLNEED);
}

size_t NgramMemory::line_of(uint64_t tag) {
  return static_cast<size_t>((tag * 0x9E3779B97F4A7C15ull) >> 48) & (kCacheLines - 1);
}

bool NgramMemory::cached(int ti, int64_t row) const {
  const uint64_t tag = static_cast<uint64_t>(ti) * static_cast<uint64_t>(rows_) + static_cast<uint64_t>(row);
  return tags_[line_of(tag)] == tag;
}

void NgramMemory::decode_row(int ti, int64_t row, uint16_t* out) {
  // A gather's rows are split over its jobs by cache line, so each line is read and written by one thread.
  const uint64_t tag = static_cast<uint64_t>(ti) * static_cast<uint64_t>(rows_) + static_cast<uint64_t>(row);
  const size_t line = line_of(tag);
  uint16_t* held = lines_.data() + line * value_dim_;
  if (tags_[line] == tag) {
    std::memcpy(out, held, static_cast<size_t>(value_dim_) * 2);
    rows_cached_.fetch_add(1, std::memory_order_relaxed);
    return;
  }
  const Table& t = tables_[static_cast<size_t>(ti)];
  const int64_t p0 = row * value_dim_;
  const uint8_t* bytes = t.trits + p0 / trits_per_byte_;
  int phase = static_cast<int>(p0 % trits_per_byte_);
  const uint16_t sbits = t.scales[row];
  const uint16_t neg = static_cast<uint16_t>(sbits ^ 0x8000u);
  for (int j = 0; j < value_dim_; ++j) {
    const uint8_t d = kTrits.d[*bytes][phase];
    out[j] = d == 0 ? neg : (d == 1 ? 0 : sbits);  // (d - 1) * scale, exact in bf16
    if (++phase == 5) {
      phase = 0;
      ++bytes;
    }
  }
  rows_read_.fetch_add(1, std::memory_order_relaxed);
  std::memcpy(held, out, static_cast<size_t>(value_dim_) * 2);
  tags_[line] = tag;
}

void NgramMemory::run_parallel(int jobs, const std::function<void(int)>& job) {
  if (workers_.empty() || jobs <= 1) {
    for (int j = 0; j < jobs; ++j) job(j);
    return;
  }
  std::unique_lock<std::mutex> lock(mu_);
  job_ = &job;
  jobs_ = jobs;
  next_job_ = 0;
  pending_ = jobs;
  ++generation_;
  work_cv_.notify_all();
  // the calling thread takes jobs too
  while (next_job_ < jobs_) {
    const int j = next_job_++;
    lock.unlock();
    job(j);
    lock.lock();
    --pending_;
  }
  done_cv_.wait(lock, [&] { return pending_ == 0; });
  job_ = nullptr;
}

void NgramMemory::gather(const Context* tokens, int count, uint16_t* out) {
  const auto t0 = Clock::now();
  const int n_tab = static_cast<int>(tables_.size());
  const size_t total = static_cast<size_t>(count) * n_tab;
  // Every row of the step first, and how many of them the cache cannot serve.
  std::vector<int64_t> rows(total);
  size_t misses = 0;
  for (int i = 0; i < count; ++i)
    for (int ti = 0; ti < n_tab; ++ti) {
      const int64_t r = row_of(ti, tokens[i]);
      rows[static_cast<size_t>(i) * n_tab + ti] = r;
      if (r >= 0 && !cached(ti, r)) ++misses;
    }
  // The rows to read split over the threads once there are enough of them to pay for the hand-off (a few tokens'
  // worth), for decode steps of many streams as for prefill: a read is two advice calls and a decode, so a 24-stream
  // step's 384 rows on one thread cost as much as the layers the gather hides behind. Jobs own cache lines (line %
  // jobs): a row and any other row of the step that shares its line go to one thread, in step order, so the cache needs
  // no lock and serves every gather. At most one job per thread, so the jobs start together and each advises the kernel
  // of its rows before it decodes any: the disk still sees the step's reads at once.
  constexpr size_t kRowsPerJob = 32;
  const int jobs = static_cast<int>(std::min<size_t>(workers_.size() + 1, std::max<size_t>(1, misses / kRowsPerJob)));
  std::vector<uint32_t> order;  // row indices, grouped by job
  std::vector<uint32_t> first(static_cast<size_t>(jobs) + 1, 0);
  if (jobs > 1) {
    std::vector<uint8_t> owner(total);
    for (size_t k = 0; k < total; ++k) {
      const int ti = static_cast<int>(k % static_cast<size_t>(n_tab));
      const int64_t r = rows[k];
      const uint64_t tag = static_cast<uint64_t>(ti) * static_cast<uint64_t>(rows_) + static_cast<uint64_t>(r < 0 ? 0 : r);
      owner[k] = static_cast<uint8_t>(line_of(tag) % static_cast<size_t>(jobs));
      ++first[owner[k] + 1u];
    }
    for (int j = 0; j < jobs; ++j) first[static_cast<size_t>(j) + 1] += first[static_cast<size_t>(j)];
    order.resize(total);
    std::vector<uint32_t> at(first.begin(), first.end() - 1);
    for (size_t k = 0; k < total; ++k) order[at[owner[k]]++] = static_cast<uint32_t>(k);
  }
  auto job = [&](int j) {
    const size_t a = jobs > 1 ? first[static_cast<size_t>(j)] : 0, b = jobs > 1 ? first[static_cast<size_t>(j) + 1] : total;
    auto index = [&](size_t q) { return jobs > 1 ? static_cast<size_t>(order[q]) : q; };
    // Advise the kernel of every row the cache will not serve: with the pages asked for together, a cold disk reads
    // them in one batch rather than one fault at a time. Rows the cache holds (a decode's frequent n-grams) cost no
    // syscall, and a lone row gains nothing from it.
    if (misses > 1)
      for (size_t q = a; q < b; ++q) {
        const size_t k = index(q);
        const int ti = static_cast<int>(k % static_cast<size_t>(n_tab));
        if (rows[k] >= 0 && !cached(ti, rows[k])) advise(ti, rows[k]);
      }
    for (size_t q = a; q < b; ++q) {
      const size_t k = index(q);
      uint16_t* dst = out + k * static_cast<size_t>(value_dim_);
      if (rows[k] < 0) std::memset(dst, 0, static_cast<size_t>(value_dim_) * 2);
      else decode_row(static_cast<int>(k % static_cast<size_t>(n_tab)), rows[k], dst);
    }
  };
  run_parallel(jobs, job);
  nanos_.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count()),
                   std::memory_order_relaxed);
}

void NgramMemory::read_ahead(const Context* tokens, int count) {
  if (count <= 0) return;
  {
    std::lock_guard<std::mutex> lock(ahead_mu_);
    // A few steps' worth at most: past that the advice would run so far ahead that the pages could be gone again.
    constexpr size_t kMaxWaiting = 4096;
    if (ahead_.size() + static_cast<size_t>(count) > kMaxWaiting) return;
    ahead_.insert(ahead_.end(), tokens, tokens + count);
  }
  ahead_cv_.notify_one();
}

NgramMemory::Stats NgramMemory::stats() const {
  Stats s;
  s.rows = rows_read_.load() + rows_cached_.load();
  s.cached = rows_cached_.load();
  s.seconds = static_cast<double>(nanos_.load()) * 1e-9;
  return s;
}

void NgramMemory::reset_stats() {
  rows_read_ = 0;
  rows_cached_ = 0;
  nanos_ = 0;
}

std::string NgramMemory::placement() const {
  const double gb = static_cast<double>(file_.size()) / 1e9;
  char buf[256];
  std::snprintf(buf, sizeof(buf),
                "n-gram memory: %.1f GB memory-mapped on the host (%zu tables), decoded on the CPU, %d values a token "
                "to the GPU",
                gb, tables_.size(), width_);
  return buf;
}

}  // namespace lx
