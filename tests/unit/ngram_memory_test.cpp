// The n-gram memory's gather against an independent decode of a small tables file, and its read-ahead: advice only,
// so a gather after it returns the same values, and a reader torn down with read-ahead still waiting shuts down cleanly.
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/config.h"
#include "doctest.h"
#include "model/ngram.h"

namespace {

namespace fs = std::filesystem;

constexpr int64_t kRows = 4095;
constexpr int kDim = 64;

lx::Metis17Spec spec() {
  lx::Metis17Spec s;
  s.ngram_file = "ngram_memory.safetensors";
  s.ngram_canonical_ids = "NGRAM_CANONICAL_IDS.uint32";
  s.ngram_orders = {2, 3};
  s.ngram_tables_per_order = 2;
  s.ngram_rows_per_table = kRows;
  s.ngram_value_dim = kDim;
  s.ngram_hash_seeds = {2654435761u, 2246822519u};
  s.ngram_hash_multiplier = 1000003;
  s.ngram_trits_per_byte = 5;
  return s;
}

struct Tables {
  std::vector<std::vector<uint8_t>> trits;
  std::vector<std::vector<uint16_t>> scales;
};

// A tables file of random trits and scales, written as the folder holds it.
Tables write_folder(const fs::path& dir, const lx::Metis17Spec& s, uint32_t vocab) {
  fs::create_directories(dir);
  std::mt19937 rng(11);
  Tables t;
  nlohmann::json header = nlohmann::json::object();
  uint64_t at = 0;
  std::vector<std::string> names;
  for (int order : s.ngram_orders)
    for (int h = 0; h < s.ngram_tables_per_order; ++h) {
      const std::string name =
          "ngram_memory.tables.o" + std::to_string(order) + "_h" + std::to_string(h) + ".embedding.weight";
      std::vector<uint8_t> trits(static_cast<size_t>((kRows * kDim + 4) / 5));
      for (uint8_t& b : trits) b = static_cast<uint8_t>(rng() % 243);
      std::vector<uint16_t> scales(static_cast<size_t>(kRows));
      for (uint16_t& v : scales) v = static_cast<uint16_t>(0x3c00 + rng() % 0x0300);  // positive bf16 near 0.01
      header[name + ".trits"] = {{"dtype", "U8"}, {"shape", {trits.size()}}, {"data_offsets", {at, at + trits.size()}}};
      at += trits.size();
      header[name + ".scales"] = {{"dtype", "BF16"}, {"shape", {kRows}}, {"data_offsets", {at, at + 2 * kRows}}};
      at += 2 * kRows;
      t.trits.push_back(std::move(trits));
      t.scales.push_back(std::move(scales));
    }
  const std::string h = header.dump();
  std::ofstream out(dir / s.ngram_file, std::ios::binary);
  const uint64_t hlen = h.size();
  out.write(reinterpret_cast<const char*>(&hlen), 8);
  out.write(h.data(), static_cast<std::streamsize>(h.size()));
  for (size_t i = 0; i < t.trits.size(); ++i) {
    out.write(reinterpret_cast<const char*>(t.trits[i].data()), static_cast<std::streamsize>(t.trits[i].size()));
    out.write(reinterpret_cast<const char*>(t.scales[i].data()), static_cast<std::streamsize>(2 * t.scales[i].size()));
  }
  std::vector<uint32_t> ids(vocab);
  for (uint32_t i = 0; i < vocab; ++i) ids[i] = (i * 7u) % 1000u;
  std::ofstream(dir / s.ngram_canonical_ids, std::ios::binary)
      .write(reinterpret_cast<const char*>(ids.data()), static_cast<std::streamsize>(4 * ids.size()));
  return t;
}

// One value of a table's row, decoded on its own: trit (d - 1) times the row's scale, in bf16 bits.
uint16_t expected(const Tables& t, int table, int64_t row, int j) {
  const int64_t p = row * kDim + j;
  int v = t.trits[static_cast<size_t>(table)][static_cast<size_t>(p / 5)];
  for (int k = 0; k < p % 5; ++k) v /= 3;
  const int d = v % 3;
  const uint16_t s = t.scales[static_cast<size_t>(table)][static_cast<size_t>(row)];
  return d == 1 ? 0 : (d == 0 ? static_cast<uint16_t>(s ^ 0x8000u) : s);
}

// The row a table reads for a context: the hash the config names (docs/METIS17.md).
int64_t row_of(const lx::Metis17Spec& s, int table, const lx::NgramMemory::Context& c) {
  const int order = s.ngram_orders[static_cast<size_t>(table / s.ngram_tables_per_order)];
  const int h = table % s.ngram_tables_per_order;
  if (c.n < order - 1) return -1;
  uint64_t key = s.ngram_hash_seeds[static_cast<size_t>(h)] % kRows;
  const uint64_t mult = s.ngram_hash_multiplier + 2ull * static_cast<uint64_t>(h);
  for (int off = order - 1; off >= 0; --off) key = (key * mult + c.ids[c.n - off] + 1) % kRows;
  return static_cast<int64_t>(key);
}

std::vector<lx::NgramMemory::Context> contexts(const lx::NgramMemory& mem, int count) {
  std::mt19937 rng(3);
  std::vector<int32_t> tokens(static_cast<size_t>(count));
  for (int32_t& t : tokens) t = static_cast<int32_t>(rng() % 5000);
  std::vector<lx::NgramMemory::Context> out(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    auto& c = out[static_cast<size_t>(i)];
    c.n = std::min(i, mem.history());
    for (int j = 0; j < c.n; ++j) c.ids[j] = mem.canonical(tokens[static_cast<size_t>(i - c.n + j)]);
    c.ids[c.n] = mem.canonical(tokens[static_cast<size_t>(i)]);
  }
  return out;
}

}  // namespace

TEST_CASE("the n-gram gather decodes the rows the hash names, with or without read-ahead") {
  const fs::path dir = fs::temp_directory_path() / "lx_ngram_memory_test";
  fs::remove_all(dir);
  const lx::Metis17Spec s = spec();
  const Tables t = write_folder(dir, s, 5000);
  const int tables = s.ngram_tables();

  // a decode step, a small batch, decode steps of 24 and 64 streams and a prefill step, the last three split over the
  // workers by cache line
  for (const int count : {1, 12, 24, 64, 600}) {
    lx::NgramMemory plain(dir, s);
    REQUIRE(plain.width() == tables * kDim);
    const auto ctx = contexts(plain, count);
    std::vector<uint16_t> a(static_cast<size_t>(count) * plain.width());
    plain.gather(ctx.data(), count, a.data());
    int checked = 0, present = 0;
    for (int i = 0; i < count; ++i)
      for (int ti = 0; ti < tables; ++ti) {
        const int64_t r = row_of(s, ti, ctx[static_cast<size_t>(i)]);
        present += r >= 0;
        for (int j = 0; j < kDim; ++j) {
          const uint16_t got = a[(static_cast<size_t>(i) * tables + ti) * kDim + j];
          const uint16_t want = r < 0 ? 0 : expected(t, ti, r, j);
          if (got != want) FAIL_CHECK("token " << i << " table " << ti << " value " << j);
          ++checked;
        }
      }
    CHECK(checked == count * tables * kDim);

    // the same step again on the same reader: the cache serves its rows (a token with too short a history has none),
    // with the same values
    const uint64_t cached = plain.stats().cached;
    std::vector<uint16_t> again(a.size());
    plain.gather(ctx.data(), count, again.data());
    CHECK((plain.stats().cached > cached) == (present > 0));
    CHECK(std::memcmp(a.data(), again.data(), 2 * a.size()) == 0);

    lx::NgramMemory ahead(dir, s);
    ahead.read_ahead(ctx.data(), count);
    std::vector<uint16_t> b(a.size());
    ahead.gather(ctx.data(), count, b.data());
    CHECK(std::memcmp(a.data(), b.data(), 2 * a.size()) == 0);
  }

  {  // one context in every token of a step: rows that share their cache lines, on one job each, in step order
    lx::NgramMemory mem(dir, s);
    const auto ctx = contexts(mem, 8);
    std::vector<lx::NgramMemory::Context> same(64, ctx[7]);
    std::vector<uint16_t> one(static_cast<size_t>(mem.width())), all(same.size() * mem.width());
    mem.gather(&ctx[7], 1, one.data());
    lx::NgramMemory fresh(dir, s);
    fresh.gather(same.data(), static_cast<int>(same.size()), all.data());
    for (size_t i = 0; i < same.size(); ++i)
      if (std::memcmp(all.data() + i * mem.width(), one.data(), 2 * one.size()) != 0) FAIL_CHECK("token " << i);
  }

  {  // torn down with read-ahead waiting
    auto mem = std::make_unique<lx::NgramMemory>(dir, s);
    const auto ctx = contexts(*mem, 512);
    for (int k = 0; k < 8; ++k) mem->read_ahead(ctx.data(), 512);
    mem.reset();
  }
  fs::remove_all(dir);
}
