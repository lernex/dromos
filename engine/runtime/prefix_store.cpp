#include "runtime/prefix_store.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <system_error>

#include "runtime/prefix_cache.h"

namespace lx::runtime {

namespace fs = std::filesystem;

namespace {

constexpr char kMagic[8] = {'D', 'X', 'P', 'R', 'E', 'F', 'I', 'X'};
constexpr uint32_t kVersion = 1;
constexpr const char* kSuffix = ".dxs";

// The file header, written field by field in little-endian order (every machine Dromos runs on is little-endian).
struct Header {
  char magic[8];
  uint32_t version;
  uint32_t flags;  // bit 1: a pick-up point (superseded by a longer one of its conversation); bit 0 is always set
  char layout[16];
  uint32_t length;
  uint32_t reserved;
  uint64_t bytes;
};
static_assert(sizeof(Header) == 48, "the header is 48 bytes on disk");

// A file's time as the filesystem keeps it (the budget orders by it, so its whole precision counts).
int64_t ticks_of(const fs::file_time_type& t) { return static_cast<int64_t>(t.time_since_epoch().count()); }

int64_t now_ticks() { return ticks_of(fs::file_time_type::clock::now()); }

std::string hex16(uint64_t v) {
  char buf[17];
  std::snprintf(buf, sizeof buf, "%016llx", static_cast<unsigned long long>(v));
  return buf;
}

uint64_t hash_of(const std::vector<int32_t>& tokens, int length) {
  return prefix_hashes(tokens, length)[static_cast<size_t>(length)];
}

bool is_snapshot(const fs::path& p) { return p.extension() == kSuffix; }

bool read_header(std::ifstream& in, Header& h) {
  in.read(reinterpret_cast<char*>(&h), sizeof h);
  return in && std::memcmp(h.magic, kMagic, sizeof kMagic) == 0 && h.version == kVersion;
}

}  // namespace

std::string PrefixStore::tag_of(const std::string& text) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : text) {
    h ^= c;
    h *= 1099511628211ull;
  }
  return hex16(h);
}

PrefixStore::PrefixStore(fs::path dir, const std::string& layout, uint64_t budget)
    : dir_(std::move(dir)), tag_(tag_of(layout)), budget_(budget) {
  std::error_code ec;
  fs::create_directories(dir_, ec);
  scan();
  thread_ = std::thread([this] { writer(); });
}

PrefixStore::~PrefixStore() {
  {
    std::lock_guard<std::mutex> lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
}

// This layout's snapshots, from their headers; files left half-written by a process that died are removed.
void PrefixStore::scan() {
  std::error_code ec;
  for (const fs::directory_entry& de : fs::directory_iterator(dir_, ec)) {
    const fs::path p = de.path();
    if (p.extension() == ".tmp") {
      fs::remove(p, ec);
      continue;
    }
    if (!is_snapshot(p) || p.filename().string().rfind(tag_ + "-", 0) != 0) continue;
    std::ifstream in(p, std::ios::binary);
    Header h{};
    if (!read_header(in, h) || std::string(h.layout, 16) != tag_) continue;
    Entry e;
    e.tokens.resize(h.length);
    in.read(reinterpret_cast<char*>(e.tokens.data()), static_cast<std::streamsize>(sizeof(int32_t) * h.length));
    if (!in) continue;
    std::error_code size_ec;
    if (fs::file_size(p, size_ec) != sizeof h + sizeof(int32_t) * h.length + h.bytes) continue;
    e.hash = hash_of(e.tokens, static_cast<int>(h.length));
    e.bytes = static_cast<size_t>(h.bytes);
    e.resume = (h.flags & 2u) != 0;
    e.file = p;
    e.used = ticks_of(fs::last_write_time(p, size_ec));
    entries_.push_back(std::move(e));
  }
}

bool PrefixStore::find(const std::vector<int32_t>& tokens, int limit, Found& found) {
  std::lock_guard<std::mutex> lock(mu_);
  if (entries_.empty() || tokens.empty()) return false;
  const std::vector<uint64_t> hashes = prefix_hashes(tokens, limit);
  const Entry* best = nullptr;
  for (const Entry& e : entries_) {
    const size_t len = e.tokens.size();
    if (len == 0 || len >= hashes.size()) continue;
    if (best && len <= best->tokens.size()) continue;
    if (e.hash != hashes[len] || !std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin())) continue;
    best = &e;
  }
  if (!best) return false;
  found.length = static_cast<int>(best->tokens.size());
  found.bytes = best->bytes;
  found.file = best->file;
  return true;
}

bool PrefixStore::read(const Found& found, void* dst) {
  std::ifstream in(found.file, std::ios::binary);
  Header h{};
  bool ok = read_header(in, h) && std::string(h.layout, 16) == tag_ && h.length == static_cast<uint32_t>(found.length) &&
            h.bytes == found.bytes;
  if (ok) {
    in.seekg(static_cast<std::streamoff>(sizeof h + sizeof(int32_t) * h.length));
    in.read(static_cast<char*>(dst), static_cast<std::streamsize>(found.bytes));
    ok = static_cast<bool>(in);
  }
  in.close();
  std::lock_guard<std::mutex> lock(mu_);
  std::error_code ec;
  if (!ok) {
    entries_.erase(std::remove_if(entries_.begin(), entries_.end(), [&](const Entry& e) { return e.file == found.file; }),
                   entries_.end());
    fs::remove(found.file, ec);
    return false;
  }
  // Used now: the budget lets the least recently used go first.
  fs::last_write_time(found.file, fs::file_time_type::clock::now(), ec);
  for (Entry& e : entries_)
    if (e.file == found.file) e.used = now_ticks();
  return true;
}

bool PrefixStore::has(const std::vector<int32_t>& tokens, int length) const {
  if (length <= 0 || static_cast<size_t>(length) > tokens.size()) return false;
  const uint64_t h = hash_of(tokens, length);
  std::lock_guard<std::mutex> lock(mu_);
  for (const Entry& e : entries_)
    if (e.tokens.size() == static_cast<size_t>(length) && e.hash == h &&
        std::equal(e.tokens.begin(), e.tokens.end(), tokens.begin()))
      return true;
  for (const Job& j : jobs_)
    if (j.length == length && std::equal(tokens.begin(), tokens.begin() + length, j.tokens.begin())) return true;
  return false;
}

void PrefixStore::write(std::vector<int32_t> tokens, int length, std::shared_ptr<void> state, size_t bytes,
                        bool supersede) {
  if (length <= 0 || static_cast<size_t>(length) > tokens.size() || !state) return;
  tokens.resize(static_cast<size_t>(length));
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (stopping_) return;
    pending_ += bytes;
    jobs_.push_back(Job{std::move(tokens), length, std::move(state), bytes, supersede});
  }
  cv_.notify_all();
}

size_t PrefixStore::pending_bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return pending_;
}

void PrefixStore::wait_idle() {
  std::unique_lock<std::mutex> lock(mu_);
  idle_cv_.wait(lock, [this] { return jobs_.empty() && !busy_; });
}

uint64_t PrefixStore::bytes_on_disk() const {
  std::lock_guard<std::mutex> lock(mu_);
  uint64_t total = 0;
  for (const Entry& e : entries_) total += e.bytes;
  return total;
}

size_t PrefixStore::entries() const {
  std::lock_guard<std::mutex> lock(mu_);
  return entries_.size();
}

void PrefixStore::writer() {
  while (true) {
    Job job;
    {
      std::unique_lock<std::mutex> lock(mu_);
      cv_.wait(lock, [this] { return stopping_ || !jobs_.empty(); });
      // What was handed over before the stop is still written: a stopping engine hands over its last pick-up points.
      if (jobs_.empty()) break;
      job = std::move(jobs_.front());
      jobs_.pop_front();
      busy_ = true;
    }
    try {
      write_now(job);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "dromos: a prefix snapshot was not kept on disk: %s\n", e.what());
    }
    {
      std::lock_guard<std::mutex> lock(mu_);
      pending_ -= job.bytes;
      busy_ = false;
    }
    job.state.reset();
    idle_cv_.notify_all();
  }
  idle_cv_.notify_all();
}

void PrefixStore::write_now(Job& job) {
  const uint64_t h = hash_of(job.tokens, job.length);
  const fs::path final_path = dir_ / (tag_ + "-" + hex16(h) + "-" + std::to_string(job.length) + kSuffix);
  {
    std::lock_guard<std::mutex> lock(mu_);
    for (const Entry& e : entries_)
      if (e.file == final_path) return;  // already there
  }
  const fs::path tmp = final_path.string() + ".tmp";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    Header head{};
    std::memcpy(head.magic, kMagic, sizeof kMagic);
    head.version = kVersion;
    head.flags = 1u | (job.supersede ? 2u : 0u);
    std::memcpy(head.layout, tag_.data(), 16);
    head.length = static_cast<uint32_t>(job.length);
    head.bytes = job.bytes;
    out.write(reinterpret_cast<const char*>(&head), sizeof head);
    out.write(reinterpret_cast<const char*>(job.tokens.data()), static_cast<std::streamsize>(sizeof(int32_t) * job.length));
    out.write(static_cast<const char*>(job.state.get()), static_cast<std::streamsize>(job.bytes));
    out.flush();
    if (!out) {
      std::error_code ec;
      out.close();
      fs::remove(tmp, ec);
      throw std::runtime_error("writing " + tmp.string() + " failed (is the disk full?)");
    }
  }
  std::error_code ec;
  fs::rename(tmp, final_path, ec);
  if (ec) {
    fs::remove(tmp, ec);
    throw std::runtime_error("renaming " + tmp.string() + " failed: " + ec.message());
  }
  Entry e;
  e.tokens = std::move(job.tokens);
  e.hash = h;
  e.bytes = job.bytes;
  e.resume = job.supersede;
  e.file = final_path;
  e.used = now_ticks();
  std::vector<fs::path> superseded;
  {
    std::lock_guard<std::mutex> lock(mu_);
    if (job.supersede) {
      for (auto it = entries_.begin(); it != entries_.end();) {
        const bool older = it->resume && it->tokens.size() < e.tokens.size() &&
                           std::equal(it->tokens.begin(), it->tokens.end(), e.tokens.begin());
        if (older) {
          superseded.push_back(it->file);
          it = entries_.erase(it);
        } else {
          ++it;
        }
      }
    }
    entries_.push_back(std::move(e));
    writes_ += 1;
  }
  for (const fs::path& p : superseded) fs::remove(p, ec);
  keep_budget(final_path);
}

// Drops the least recently used snapshots of any layout until the folder is within its budget, never the one just
// written.
void PrefixStore::keep_budget(const fs::path& just_written) {
  struct File {
    fs::path path;
    uint64_t bytes;
    int64_t used;
  };
  std::vector<File> files;
  uint64_t total = 0;
  std::error_code ec;
  for (const fs::directory_entry& de : fs::directory_iterator(dir_, ec)) {
    if (!is_snapshot(de.path())) continue;
    std::error_code e2;
    const uint64_t size = de.file_size(e2);
    if (e2) continue;
    files.push_back(File{de.path(), size, ticks_of(de.last_write_time(e2))});
    total += size;
  }
  if (total <= budget_) return;
  std::sort(files.begin(), files.end(), [](const File& a, const File& b) { return a.used < b.used; });
  std::vector<fs::path> gone;
  for (const File& f : files) {
    if (total <= budget_) break;
    if (f.path == just_written) continue;
    fs::remove(f.path, ec);
    total -= f.bytes;
    gone.push_back(f.path);
  }
  std::lock_guard<std::mutex> lock(mu_);
  entries_.erase(std::remove_if(entries_.begin(), entries_.end(),
                                [&](const Entry& e) { return std::find(gone.begin(), gone.end(), e.file) != gone.end(); }),
                 entries_.end());
}

}  // namespace lx::runtime
