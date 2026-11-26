// Snapshots of a sequence's model state, keyed by the token prefix each one was taken after.
// Metis keeps a recurrent Mamba state, which cannot be cut back to an earlier length, so a prefix
// is reusable only as a whole snapshot taken at exactly that length. The cache keeps snapshots in
// device memory up to a byte budget, spilling the least recently used to pinned host memory up to
// a second budget, and dropping them past that. The ends of system turns go last: a conversation
// moves past its own opening at once and never uses it again, but every new conversation with the
// same instructions and tools starts there. Used on the engine thread only.
//
// Where the snapshots are taken is decided per prompt (prompt_cuts, snapshot_points): a prompt is read in steps that
// end on its cuts, and every cut depends only on the tokens before it, so a snapshot at a cut is exactly what a cold
// read of any prompt that shares the prefix computes there. A chat prompt is cut where its turns end, which is where
// the next request diverges from it: the end of the system turn (its instructions and tools, the same for every
// conversation that starts there) and the end of each message.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <cstddef>
#include <functional>
#include <list>
#include <vector>

#include "core/device.h"

namespace lx::runtime {

// What to keep about a snapshot beyond its state.
struct SnapshotKind {
  bool persist = false;  // worth a place in the store on disk (prefix_store.h): where conversations pick up
  bool opening = false;  // the end of a system turn: kept on disk for every conversation that opens with it, where a
                         // pick-up point is dropped once the same conversation has gone past it
};

class PrefixCache {
 public:
  PrefixCache(size_t device_bytes, size_t host_bytes, void* stream);
  ~PrefixCache();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  struct Hit {
    int length = 0;             // tokens of the prefix
    const void* data = nullptr; // the snapshot: device memory, or pinned host memory when on_host
    bool on_host = false;
  };

  // The longest cached prefix of `tokens` that is at most `limit` tokens long. Marks it recently used.
  bool find(const std::vector<int32_t>& tokens, int limit, Hit& hit);

  using Kind = SnapshotKind;

  // Keeps a snapshot of tokens[0..length), `bytes` long: `fill` writes it into the memory it is
  // given (device or pinned host) and the call returns once the copies are done. A prefix already
  // cached is only marked recently used (and takes `kind.persist` when set). Returns false when the snapshot cannot be
  // kept at all, the memory for it included.
  bool store(const std::vector<int32_t>& tokens, int length, size_t bytes,
             const std::function<void(void* dst)>& fill, Kind kind = {});

  // The most recently used snapshot that wants a place on disk and has none yet, for the engine to write while it is
  // idle; mark_saved once it is handed over. `tokens` stays valid until the next store.
  struct Unsaved {
    uint64_t id = 0;
    const std::vector<int32_t>* tokens = nullptr;
    const void* data = nullptr;
    bool on_host = false;
    bool opening = false;
    size_t bytes = 0;
  };
  bool next_unsaved(Unsaved& out) const;
  void mark_saved(uint64_t id);
  // Called with a snapshot that wants a place on disk and has none yet, just before the budget drops it: requests that
  // come back to back leave the engine no idle moment to write it, and it would be gone.
  void on_drop(std::function<void(const Unsaved&)> save) { on_drop_ = std::move(save); }

  size_t device_used() const { return device_used_; }
  size_t host_used() const { return host_used_; }
  size_t entries() const { return entries_.size(); }

 private:
  struct Entry {
    uint64_t id = 0;
    std::vector<int32_t> tokens;
    uint64_t hash = 0;  // of tokens, FNV-1a over the ids
    size_t bytes = 0;
    DeviceBuffer device;  // when on the device
    void* host = nullptr; // pinned, when spilled
    Kind kind;
    bool saved = false;   // on disk already (or not wanted there)
    bool on_host() const { return host != nullptr; }
  };

  void make_room(size_t bytes, bool for_device);
  void spill_or_drop(std::list<Entry>::iterator it);
  void drop(std::list<Entry>::iterator it);
  void free_host(void* p);

  std::function<void(const Unsaved&)> on_drop_;
  size_t device_budget_, host_budget_;
  size_t device_used_ = 0, host_used_ = 0;
  void* stream_;
  uint64_t next_id_ = 1;
  std::list<Entry> entries_;  // most recently used first
};

// The FNV-1a hash of a token prefix, one value per length: out[k] hashes tokens[0..k).
std::vector<uint64_t> prefix_hashes(const std::vector<int32_t>& tokens, int limit);

// ---- where a prompt is read in steps, and where its state is kept ------------------------------------------

struct CutRule {
  int grid = 0;                     // every multiple of it is a cut; 0 cuts nowhere (and nothing is kept)
  std::vector<int32_t> turn_ends;   // ids that end a turn in the chat template: the position after one is a boundary
  // A boundary this close to the cut before it is not cut, so a run of short messages is not read in tiny steps; the
  // first boundary (the end of the system turn) always is.
  int min_gap = 64;
};

struct Cut {
  int at = 0;             // 0 < at < prompt length
  bool boundary = false;  // a turn ends here (it may also be a grid point)
};

// Every position where reading `tokens` stops between steps, ascending: each multiple of the grid, and each turn
// boundary the rule keeps. Whether `p` is a cut depends only on tokens[0..p), so two prompts that share a prefix are
// cut the same way inside it.
std::vector<Cut> prompt_cuts(const std::vector<int32_t>& tokens, const CutRule& rule);

// Where a prompt's state is kept, from its cuts (ascending lengths, each with whether it is worth a place on disk):
//  - its last cut, where a follow-up that extends the prompt picks up (a tool result, the next round), on disk too;
//  - the first boundary, the end of the system turn: its instructions and tools, shared by every conversation that
//    opens with them, on disk too;
//  - the last two boundaries, where the next turn (and an edit of the last message) diverges;
//  - a prompt with no boundary keeps the grid at powers of two (512, 1024, 2048, ... tokens), where another prompt
//    that shares only its start picks up at most twice as early as it could have; a chat prompt keeps those only inside
//    its opening turn and up to kOpeningGridPoints of them, where two system prompts that differ in a detail part.
// Each snapshot holds the whole prefix, so keeping one at every cut would grow with the square of the prompt.
constexpr int kOpeningGridPoints = 3;
struct SnapshotPoint {
  int at = 0;
  bool persist = false;  // on disk too
  bool opening = false;  // the first boundary: on disk for good, never superseded by a later turn
};
std::vector<SnapshotPoint> snapshot_points(const std::vector<Cut>& cuts, int grid);

}  // namespace lx::runtime
