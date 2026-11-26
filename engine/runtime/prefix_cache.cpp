#include "runtime/prefix_cache.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

#include "cuda/kernels.h"

namespace lx::runtime {

namespace {

constexpr uint64_t kFnvOffset = 1469598103934665603ull;
constexpr uint64_t kFnvPrime = 1099511628211ull;

}  // namespace

std::vector<uint64_t> prefix_hashes(const std::vector<int32_t>& tokens, int limit) {
  const int n = std::min(limit, static_cast<int>(tokens.size()));
  std::vector<uint64_t> out(static_cast<size_t>(n) + 1);
  uint64_t h = kFnvOffset;
  out[0] = h;
  for (int i = 0; i < n; ++i) {
    const uint32_t t = static_cast<uint32_t>(tokens[static_cast<size_t>(i)]);
    for (int b = 0; b < 4; ++b) {
      h ^= static_cast<uint64_t>((t >> (8 * b)) & 0xFFu);
      h *= kFnvPrime;
    }
    out[static_cast<size_t>(i) + 1] = h;
  }
  return out;
}

PrefixCache::PrefixCache(size_t device_bytes, size_t host_bytes, void* stream)
    : device_budget_(device_bytes), host_budget_(host_bytes), stream_(stream) {}

PrefixCache::~PrefixCache() {
  for (Entry& e : entries_)
    if (e.host) lx_rt_host_free(e.host);
}

bool PrefixCache::find(const std::vector<int32_t>& tokens, int limit, Hit& hit) {
  if (entries_.empty() || tokens.empty()) return false;
  const std::vector<uint64_t> hashes = prefix_hashes(tokens, limit);
  auto best = entries_.end();
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    const size_t len = it->tokens.size();
    if (len == 0 || len >= hashes.size()) continue;  // must fit under the limit and the query
    if (best != entries_.end() && len <= best->tokens.size()) continue;
    if (it->hash != hashes[len]) continue;
    if (!std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) continue;  // exact check
    best = it;
  }
  if (best == entries_.end()) return false;
  hit.length = static_cast<int>(best->tokens.size());
  hit.on_host = best->on_host();
  hit.data = best->on_host() ? best->host : best->device.data();
  entries_.splice(entries_.begin(), entries_, best);  // most recently used
  return true;
}

bool PrefixCache::store(const std::vector<int32_t>& tokens, int length, size_t bytes,
                        const std::function<void(void* dst)>& fill, Kind kind) {
  if (length <= 0 || static_cast<size_t>(length) > tokens.size()) return false;
  const std::vector<uint64_t> hashes = prefix_hashes(tokens, length);
  const uint64_t h = hashes[static_cast<size_t>(length)];
  for (auto it = entries_.begin(); it != entries_.end(); ++it) {
    if (it->tokens.size() == static_cast<size_t>(length) && it->hash == h &&
        std::equal(it->tokens.begin(), it->tokens.end(), tokens.begin())) {
      if ((kind.persist && !it->kind.persist) || (kind.opening && !it->kind.opening)) {
        it->kind.persist = it->kind.persist || kind.persist;
        it->kind.opening = it->kind.opening || kind.opening;
        it->saved = false;
      }
      entries_.splice(entries_.begin(), entries_, it);
      return true;
    }
  }

  Entry e;
  e.id = next_id_++;
  e.tokens.assign(tokens.begin(), tokens.begin() + length);
  e.hash = h;
  e.bytes = bytes;
  e.kind = kind;
  e.saved = !kind.persist;
  if (bytes <= device_budget_) {
    make_room(bytes, true);
    // A snapshot is an optimisation: when the memory for it is not there, the prompt is simply not kept.
    try {
      e.device = DeviceBuffer(bytes);
    } catch (const std::exception&) {
      return false;
    }
    fill(e.device.data());
  } else if (bytes <= host_budget_) {
    make_room(bytes, false);
    if (lx_rt_host_alloc(&e.host, static_cast<int64_t>(bytes)) != 0) return false;
    fill(e.host);
  } else {
    return false;
  }
  // the copies are queued on the stream: wait for them before the entry is ever read or evicted
  if (lx_rt_stream_sync(stream_) != 0) throw std::runtime_error("the prefix snapshot copy failed");
  if (e.host) host_used_ += bytes;
  else device_used_ += bytes;
  entries_.push_front(std::move(e));
  return true;
}

bool PrefixCache::next_unsaved(Unsaved& out) const {
  for (const Entry& e : entries_) {
    if (e.saved) continue;
    out.id = e.id;
    out.tokens = &e.tokens;
    out.data = e.on_host() ? e.host : e.device.data();
    out.on_host = e.on_host();
    out.opening = e.kind.opening;
    out.bytes = e.bytes;
    return true;
  }
  return false;
}

void PrefixCache::mark_saved(uint64_t id) {
  for (Entry& e : entries_)
    if (e.id == id) e.saved = true;
}

// Frees room for `bytes` in the device budget (or the host one) by spilling or dropping the least
// recently used entries that live there.
void PrefixCache::make_room(size_t bytes, bool for_device) {
  while (true) {
    const size_t used = for_device ? device_used_ : host_used_;
    const size_t budget = for_device ? device_budget_ : host_budget_;
    if (used + bytes <= budget) return;
    // The least recently used of this memory's entries, an opening turn only when nothing else is left.
    auto victim = entries_.end();
    for (int pass = 0; pass < 2 && victim == entries_.end(); ++pass)
      for (auto it = entries_.end(); it != entries_.begin();) {
        --it;
        if (it->on_host() != !for_device) continue;  // device entries when freeing the device budget
        if (pass == 0 && it->kind.opening) continue;
        victim = it;
        break;
      }
    if (victim == entries_.end()) return;  // nothing left to give up; the caller checks the budget
    if (for_device) spill_or_drop(victim);
    else drop(victim);
  }
}

void PrefixCache::spill_or_drop(std::list<Entry>::iterator it) {
  if (host_used_ + it->bytes > host_budget_) {
    drop(it);
    return;
  }
  void* host = nullptr;
  if (lx_rt_host_alloc(&host, static_cast<int64_t>(it->bytes)) != 0) {
    drop(it);
    return;
  }
  if (lx_rt_copy(host, it->device.data(), static_cast<int64_t>(it->bytes), LX_COPY_D2H, stream_) != 0 ||
      lx_rt_stream_sync(stream_) != 0) {
    lx_rt_host_free(host);
    drop(it);
    return;
  }
  device_used_ -= it->bytes;
  host_used_ += it->bytes;
  it->device = DeviceBuffer();
  it->host = host;
}

void PrefixCache::drop(std::list<Entry>::iterator it) {
  if (!it->saved && on_drop_) {
    Unsaved u;
    u.id = it->id;
    u.tokens = &it->tokens;
    u.data = it->on_host() ? it->host : it->device.data();
    u.on_host = it->on_host();
    u.opening = it->kind.opening;
    u.bytes = it->bytes;
    try {
      on_drop_(u);
    } catch (const std::exception&) {
      // kept in memory only, as it would have been without a store
    }
  }
  if (it->on_host()) host_used_ -= it->bytes;
  else device_used_ -= it->bytes;
  if (it->host) lx_rt_host_free(it->host);
  entries_.erase(it);
}

// ---- cuts and snapshot points ---------------------------------------------------------------------------

std::vector<Cut> prompt_cuts(const std::vector<int32_t>& tokens, const CutRule& rule) {
  std::vector<Cut> cuts;
  if (rule.grid <= 0) return cuts;
  const int n = static_cast<int>(tokens.size());
  bool any_boundary = false;
  int last = 0;
  for (int p = 1; p < n; ++p) {
    const int32_t before = tokens[static_cast<size_t>(p) - 1];
    const bool ends_turn = std::find(rule.turn_ends.begin(), rule.turn_ends.end(), before) != rule.turn_ends.end();
    const bool on_grid = p % rule.grid == 0;
    const bool boundary = ends_turn && (!any_boundary || p - last >= rule.min_gap);
    if (!on_grid && !boundary) continue;
    if (boundary) any_boundary = true;
    cuts.push_back(Cut{p, boundary});
    last = p;
  }
  return cuts;
}

std::vector<SnapshotPoint> snapshot_points(const std::vector<Cut>& cuts, int grid) {
  std::vector<SnapshotPoint> out;
  if (cuts.empty() || grid <= 0) return out;
  std::vector<int> boundaries;
  for (const Cut& c : cuts)
    if (c.boundary) boundaries.push_back(c.at);
  auto keep = [&out](int at, bool persist, bool opening = false) {
    for (SnapshotPoint& s : out)
      if (s.at == at) {
        s.persist = s.persist || persist;
        s.opening = s.opening || opening;
        return;
      }
    out.push_back(SnapshotPoint{at, persist, opening});
  };
  const int first = boundaries.empty() ? 0 : boundaries.front();
  int opening = 0;
  for (const Cut& c : cuts) {
    if (c.boundary || c.at % grid != 0) continue;
    const int k = c.at / grid;
    if ((k & (k - 1)) != 0) continue;  // the grid times a power of two
    if (!boundaries.empty() && (c.at >= first || opening >= kOpeningGridPoints)) continue;
    keep(c.at, false);
    opening += 1;
  }
  if (!boundaries.empty()) {
    keep(first, true, true);
    if (boundaries.size() >= 2) keep(boundaries[boundaries.size() - 2], false);
    keep(boundaries.back(), false);
  }
  keep(cuts.back().at, true);
  std::sort(out.begin(), out.end(), [](const SnapshotPoint& a, const SnapshotPoint& b) { return a.at < b.at; });
  return out;
}

}  // namespace lx::runtime
