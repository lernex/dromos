// Prefix snapshots on disk, so the state of a prompt already read outlives the process: an engine stopped after a
// quiet spell, or started again tomorrow, picks a conversation up where it left it, and a new conversation that opens
// with the same instructions and tools reads none of them again.
//
// One file per snapshot in one folder, named by the engine's state layout and the prefix:
//   <layout>-<prefix hash>-<length>.dxs     header (magic, version, layout, length, bytes, flags) | tokens | state
// The layout is a hash of everything that shapes a snapshot's bits: the model's state layout, its folder's weights, the
// formats and maths of the plan, the backend and device, the engine build and the cut rule. An engine reads only files
// of its own layout, so a snapshot is never restored into a state it was not taken from; any change of model, format,
// device or build starts a fresh set beside the old one, which the byte budget ages out.
//
// Files are written by a thread of the store's own, from host copies the engine hands it, and land whole (written to a
// temporary name, then renamed). The budget is kept by dropping the least recently used files, across layouts. A
// snapshot that supersedes another (the next turn of the same conversation) drops the one it extends.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <condition_variable>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace lx::runtime {

class PrefixStore {
 public:
  // `dir` is made when it is missing. `budget` bounds the folder's snapshots in bytes, every layout's together.
  PrefixStore(std::filesystem::path dir, const std::string& layout, uint64_t budget);
  ~PrefixStore();  // finishes the writes already handed over
  PrefixStore(const PrefixStore&) = delete;
  PrefixStore& operator=(const PrefixStore&) = delete;

  struct Found {
    int length = 0;
    size_t bytes = 0;
    std::filesystem::path file;
  };
  // The longest stored prefix of `tokens` at most `limit` long.
  bool find(const std::vector<int32_t>& tokens, int limit, Found& found);
  // Reads a found snapshot's state into `dst` (found.bytes long) and marks it used. False when the file is gone or
  // does not hold what its name says (it is then forgotten).
  bool read(const Found& found, void* dst);
  bool has(const std::vector<int32_t>& tokens, int length) const;

  // Writes tokens[0..length)'s snapshot in the background. `state` is `bytes` of host memory the store owns from here
  // and releases through its deleter once written. With `supersede`, stored snapshots that are proper prefixes of this
  // one and were themselves kept to be picked up from (not opening turns) are dropped once it is written.
  void write(std::vector<int32_t> tokens, int length, std::shared_ptr<void> state, size_t bytes, bool supersede);
  // Bytes handed to write() and not yet on disk: the engine holds back while this is high.
  size_t pending_bytes() const;
  void wait_idle();  // every write handed over is on disk (tests, and the engine's shutdown)

  uint64_t bytes_on_disk() const;
  size_t entries() const;  // of this layout
  uint64_t writes() const { return writes_; }
  const std::string& layout_tag() const { return tag_; }
  const std::filesystem::path& dir() const { return dir_; }

  // A 64-bit FNV-1a hash of a text, as 16 hex digits (the layout tag of a file name).
  static std::string tag_of(const std::string& text);

 private:
  struct Entry {
    std::vector<int32_t> tokens;
    uint64_t hash = 0;
    size_t bytes = 0;
    bool resume = false;  // kept to be picked up from: superseded by a longer one of the same conversation
    std::filesystem::path file;
    int64_t used = 0;  // the file's time, for the budget's order
  };
  struct Job {
    std::vector<int32_t> tokens;
    int length = 0;
    std::shared_ptr<void> state;
    size_t bytes = 0;
    bool supersede = false;
  };

  void scan();
  void writer();
  void write_now(Job& job);
  void keep_budget(const std::filesystem::path& just_written);

  std::filesystem::path dir_;
  std::string tag_;
  uint64_t budget_;
  mutable std::mutex mu_;
  std::condition_variable cv_, idle_cv_;
  std::vector<Entry> entries_;  // this layout's
  std::deque<Job> jobs_;
  size_t pending_ = 0;
  bool busy_ = false;
  bool stopping_ = false;
  uint64_t writes_ = 0;
  std::thread thread_;
};

}  // namespace lx::runtime
