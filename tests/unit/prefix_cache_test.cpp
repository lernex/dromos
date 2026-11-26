// The prefix cache: where a prompt is cut and kept, store and find on the backend's memory, and the store on disk.
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "core/device.h"
#include "doctest.h"
#include "runtime/prefix_cache.h"
#include "runtime/prefix_store.h"

using lx::runtime::Cut;
using lx::runtime::CutRule;
using lx::runtime::PrefixCache;
using lx::runtime::PrefixStore;
using lx::runtime::prompt_cuts;
using lx::runtime::snapshot_points;
using lx::runtime::SnapshotPoint;

namespace {

constexpr int32_t kEnd = 11;  // a turn's end, as <|end|> is in Metis-1.7's vocabulary

std::vector<int32_t> prompt(int n) {
  std::vector<int32_t> t(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) t[static_cast<size_t>(i)] = 100 + (i * 7919) % 65000;
  return t;
}

// A chat prompt: turns of the given lengths, each closed by kEnd (the turn's last token), then `tail` tokens of the
// generation prompt.
std::vector<int32_t> chat(const std::vector<int>& turns, int tail = 3) {
  std::vector<int32_t> t;
  int k = 0;
  for (int n : turns) {
    for (int i = 0; i < n - 1; ++i) t.push_back(100 + (k++ * 7919) % 65000);
    t.push_back(kEnd);
  }
  for (int i = 0; i < tail; ++i) t.push_back(5 + i);
  return t;
}

std::vector<int> ats(const std::vector<Cut>& cuts) {
  std::vector<int> out;
  for (const Cut& c : cuts) out.push_back(c.at);
  return out;
}

std::vector<int> ats(const std::vector<SnapshotPoint>& points) {
  std::vector<int> out;
  for (const SnapshotPoint& p : points) out.push_back(p.at);
  return out;
}

// Whether this test binary has a backend to allocate from (the unit tests also run where none is loaded).
bool have_backend() {
  try {
    lx::DeviceBuffer probe(64);
    return probe.data() != nullptr;
  } catch (const std::exception&) {
    return false;
  }
}

std::filesystem::path fresh_dir(const char* name) {
  const auto base = std::filesystem::temp_directory_path() /
                    (std::string("dromos-") + name + "-" + std::to_string(std::random_device{}()));
  std::filesystem::remove_all(base);
  return base;
}

std::shared_ptr<void> bytes_of(size_t n, unsigned char fill) {
  std::shared_ptr<void> p(std::malloc(n), std::free);
  std::memset(p.get(), fill, n);
  return p;
}

}  // namespace

TEST_CASE("a prompt without turns is cut on the grid and kept at its last grid point and the powers of two") {
  CutRule rule;
  rule.grid = 512;
  const std::vector<int32_t> t = prompt(20500);
  const auto cuts = prompt_cuts(t, rule);
  CHECK(cuts.size() == 40);  // 512 .. 20480
  CHECK(cuts.front().at == 512);
  CHECK(cuts.back().at == 20480);
  const auto keep = snapshot_points(cuts, rule.grid);
  CHECK(ats(keep) == std::vector<int>{512, 1024, 2048, 4096, 8192, 16384, 20480});
  CHECK(keep.back().persist);   // where a follow-up picks up
  CHECK_FALSE(keep[0].persist);
  // no grid: no cuts, nothing kept
  rule.grid = 0;
  CHECK(prompt_cuts(t, rule).empty());
  CHECK(snapshot_points({}, 512).empty());
}

TEST_CASE("a chat prompt is cut where its turns end, and kept at the system turn's end and its last two turns") {
  CutRule rule;
  rule.grid = 512;
  rule.turn_ends = {kEnd};
  // a 1,300-token system turn (instructions and tools), then user, assistant, tool result, user
  const std::vector<int32_t> t = chat({1300, 120, 40, 700, 90});
  const auto cuts = prompt_cuts(t, rule);
  // grid lines at 512, 1024, 1536, 2048; boundaries at 1300, 1420, 1460 (40 after 1420: under the gap, not cut),
  // 2160, 2250
  CHECK(ats(cuts) == std::vector<int>{512, 1024, 1300, 1420, 1536, 2048, 2160, 2250});
  CHECK(cuts[2].boundary);
  CHECK_FALSE(cuts[4].boundary);
  const auto keep = snapshot_points(cuts, rule.grid);
  // the opening turn's grid points (512, 1024), the system turn's end, the last two boundaries
  CHECK(ats(keep) == std::vector<int>{512, 1024, 1300, 2160, 2250});
  CHECK(keep[2].persist);
  CHECK(keep[2].opening);
  CHECK(keep.back().persist);  // the last cut: where the next request picks up
  CHECK_FALSE(keep.back().opening);
  CHECK_FALSE(keep[3].persist);
}

TEST_CASE("a cut depends only on the tokens before it, so prompts that share a prefix are cut alike within it") {
  CutRule rule;
  rule.grid = 512;
  rule.turn_ends = {kEnd};
  const std::vector<int32_t> a = chat({1300, 120, 700, 90});
  std::vector<int32_t> b(a.begin(), a.end() - 3);  // the next turn: a's conversation, the reply and a new message
  for (int i = 0; i < 59; ++i) b.push_back(200 + i);
  b.push_back(kEnd);
  for (int i = 0; i < 300; ++i) b.push_back(300 + i);
  b.push_back(kEnd);
  b.push_back(5);
  const auto ca = prompt_cuts(a, rule), cb = prompt_cuts(b, rule);
  const int shared = static_cast<int>(a.size()) - 3;
  for (const Cut& c : ca) {
    if (c.at > shared) continue;
    bool in_b = false;
    for (const Cut& d : cb) in_b = in_b || (d.at == c.at && d.boundary == c.boundary);
    CHECK(in_b);
  }
  // and the turn the next request diverges after is a cut of both: a's last boundary
  const auto ka = snapshot_points(ca, rule.grid);
  CHECK(ka.back().at == shared);
  bool cut_in_b = false;
  for (const Cut& d : cb) cut_in_b = cut_in_b || d.at == shared;
  CHECK(cut_in_b);
}

TEST_CASE("the first boundary is always cut, however close the grid line before it") {
  CutRule rule;
  rule.grid = 512;
  rule.turn_ends = {kEnd};
  const auto cuts = prompt_cuts(chat({530, 30, 70}), rule);
  CHECK(ats(cuts) == std::vector<int>{512, 530, 630});  // 530 is 18 after 512; 560 is 30 after 530: under the gap
  CHECK(cuts[1].boundary);
}

TEST_CASE("store keeps a snapshot once, find takes the longest, and one too big for every budget is refused") {
  if (!have_backend()) {
    MESSAGE("no backend to allocate from: skipped");
    return;
  }
  PrefixCache cache(1 << 20, 0, nullptr);
  const std::vector<int32_t> t = prompt(2048);
  const auto fill = [](void*) {};
  CHECK(cache.store(t, 512, 4096, fill));
  CHECK(cache.store(t, 512, 4096, fill));  // already there: only marked recently used
  CHECK(cache.entries() == 1);
  CHECK(cache.store(t, 1536, 4096, fill));
  CHECK(cache.entries() == 2);
  CHECK(cache.device_used() == 8192);
  PrefixCache::Hit hit;
  CHECK(cache.find(t, 2047, hit));
  CHECK(hit.length == 1536);
  CHECK(cache.find(t, 1535, hit));  // under the limit, the shorter one
  CHECK(hit.length == 512);
  CHECK(cache.find(t, 700, hit));  // any length, not only the grid's
  CHECK(hit.length == 512);
  CHECK_FALSE(cache.store(t, 1024, 2u << 20, fill));
  CHECK(cache.entries() == 2);
}

TEST_CASE("the cache says which snapshots want the disk") {
  if (!have_backend()) {
    MESSAGE("no backend to allocate from: skipped");
    return;
  }
  PrefixCache cache(1 << 20, 0, nullptr);
  const std::vector<int32_t> t = prompt(2048);
  const auto fill = [](void*) {};
  PrefixCache::Unsaved u;
  CHECK(cache.store(t, 700, 1024, fill));  // memory only
  CHECK_FALSE(cache.next_unsaved(u));
  PrefixCache::Kind kept;
  kept.persist = true;
  CHECK(cache.store(t, 900, 1024, fill, kept));
  PrefixCache::Hit hit;
  CHECK(cache.find(t, 2047, hit));
  CHECK(hit.length == 900);
  REQUIRE(cache.next_unsaved(u));
  CHECK(u.tokens->size() == 900);
  CHECK_FALSE(u.opening);
  cache.mark_saved(u.id);
  CHECK_FALSE(cache.next_unsaved(u));
  // marked persist later (the same prefix became a prompt's last cut): wanted again, and still one entry
  CHECK(cache.store(t, 700, 1024, fill, kept));
  CHECK(cache.entries() == 2);
  REQUIRE(cache.next_unsaved(u));
  CHECK(u.tokens->size() == 700);
}

TEST_CASE("an opening turn is dropped last, and a snapshot meant for disk is handed over before it is dropped") {
  if (!have_backend()) {
    MESSAGE("no backend to allocate from: skipped");
    return;
  }
  PrefixCache cache(3 * 1024, 0, nullptr);  // room for three, no host memory to spill to
  const std::vector<int32_t> t = prompt(4096);
  const auto fill = [](void*) {};
  std::vector<size_t> handed;
  cache.on_drop([&](const PrefixCache::Unsaved& u) { handed.push_back(u.tokens->size()); });
  PrefixCache::Kind opening;
  opening.persist = true;
  opening.opening = true;
  PrefixCache::Kind pickup;
  pickup.persist = true;
  CHECK(cache.store(t, 1000, 1024, fill, opening));  // the oldest, and never used again
  CHECK(cache.store(t, 2000, 1024, fill, pickup));
  CHECK(cache.store(t, 3000, 1024, fill));           // memory only
  CHECK(cache.store(t, 3500, 1024, fill, pickup));   // drops 2000, not the opening
  PrefixCache::Hit hit;
  CHECK(cache.find(t, 1500, hit));
  CHECK(hit.length == 1000);
  REQUIRE(cache.find(t, 2500, hit));
  CHECK(hit.length == 1000);  // 2000 is gone
  REQUIRE(handed.size() == 1);
  CHECK(handed[0] == 2000);                          // unsaved and meant for disk: handed over first
  CHECK(cache.store(t, 3600, 1024, fill));           // drops 3000, which wanted no disk
  CHECK(handed.size() == 1);
}

TEST_CASE("the store on disk keeps snapshots across instances, by layout, and finds the longest prefix") {
  const auto dir = fresh_dir("store");
  const std::vector<int32_t> t = prompt(3000);
  {
    PrefixStore store(dir, "layout A", 1ull << 30);
    store.write(t, 1300, bytes_of(4096, 7), 4096, false);  // an opening turn
    store.write(t, 2200, bytes_of(8192, 9), 8192, true);   // a pick-up point
    store.wait_idle();
    CHECK(store.entries() == 2);
    CHECK(store.writes() == 2);
    CHECK(store.has(t, 1300));
    CHECK_FALSE(store.has(t, 1301));
  }
  {
    PrefixStore again(dir, "layout A", 1ull << 30);
    CHECK(again.entries() == 2);
    PrefixStore::Found f;
    REQUIRE(again.find(t, 2999, f));
    CHECK(f.length == 2200);
    CHECK(f.bytes == 8192);
    std::vector<unsigned char> buf(f.bytes);
    REQUIRE(again.read(f, buf.data()));
    CHECK(buf.front() == 9);
    CHECK(buf.back() == 9);
    REQUIRE(again.find(t, 2000, f));  // under the limit
    CHECK(f.length == 1300);
    std::vector<int32_t> other = t;
    other[1500] += 1;  // diverges after the opening turn
    REQUIRE(again.find(other, 2999, f));
    CHECK(f.length == 1300);
  }
  {
    PrefixStore other(dir, "layout B", 1ull << 30);  // another model, format or build: none of A's
    CHECK(other.entries() == 0);
    PrefixStore::Found f;
    CHECK_FALSE(other.find(t, 2999, f));
  }
  std::filesystem::remove_all(dir);
}

TEST_CASE("a pick-up point supersedes the ones it extends, never an opening turn, and the budget drops the oldest") {
  const auto dir = fresh_dir("supersede");
  const std::vector<int32_t> t = prompt(4000);
  PrefixStore store(dir, "layout", 30000);
  store.write(t, 1000, bytes_of(4096, 1), 4096, false);  // opening
  store.write(t, 2000, bytes_of(4096, 2), 4096, true);   // turn 1's pick-up point
  store.write(t, 3000, bytes_of(4096, 3), 4096, true);   // turn 2's: supersedes turn 1's
  store.wait_idle();
  CHECK(store.has(t, 1000));
  CHECK_FALSE(store.has(t, 2000));
  CHECK(store.has(t, 3000));
  // past the budget (30,000 bytes): the least recently used goes first
  const std::vector<int32_t> u = prompt(4000);
  std::vector<int32_t> v(u);
  v[0] = 1;
  std::this_thread::sleep_for(std::chrono::milliseconds(1100));  // file times are kept to the second
  store.write(v, 500, bytes_of(20000, 4), 20000, false);
  store.wait_idle();
  CHECK(store.has(v, 500));
  CHECK(store.bytes_on_disk() <= 30000);
  CHECK_FALSE(store.has(t, 1000));  // the oldest
  std::filesystem::remove_all(dir);
}

TEST_CASE("a damaged snapshot file is forgotten, not restored") {
  const auto dir = fresh_dir("damaged");
  const std::vector<int32_t> t = prompt(1000);
  {
    PrefixStore store(dir, "layout", 1ull << 30);
    store.write(t, 600, bytes_of(4096, 5), 4096, true);
    store.wait_idle();
  }
  for (const auto& de : std::filesystem::directory_iterator(dir)) std::filesystem::resize_file(de.path(), 100);
  PrefixStore again(dir, "layout", 1ull << 30);
  PrefixStore::Found f;
  CHECK_FALSE(again.find(t, 999, f));  // its size does not match its header: not indexed
  std::filesystem::remove_all(dir);
}
