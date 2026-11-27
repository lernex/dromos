// The decode step's memory traffic, counted over the default decode path (metis.cpp, run(); metis17.cpp for
// Metis-1.7). One traversal per architecture serves both providers (traffic.h): it walks the layers, the passes and the
// depth memory's retrievals and writes in the order run() makes them, and asks for each projection's descriptor by name.
#include "model/traffic.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

#include "core/checkpoint.h"

namespace lx {
namespace {

// Whether the BF16X encoding of rows of K values is smaller than the bf16 rows (metis.cpp and plan.cpp agree on this).
bool bf16x_smaller(int64_t K) {
  const int64_t row = lx_bf16x_row_bytes(static_cast<int>(K));
  return row > 0 && row < 2 * K;
}

}  // namespace

MatrixBytes matrix_bytes(lx_wtype format, bool copy, int64_t N, int64_t K) {
  if (copy) format = LX_W_BF16X;
  MatrixBytes b;
  const double n = static_cast<double>(N), k = static_cast<double>(K);
  switch (format) {
    case LX_W_BF16:
      b.data = 2.0 * n * k;
      break;
    case LX_W_BF16X: {
      // The encoding's fixed rows (lx_bf16x_row_bytes); the rare overflow records of a row are not counted.
      const int64_t row = lx_bf16x_row_bytes(static_cast<int>(K));
      if (row <= 0) throw std::runtime_error("decode traffic: BF16X rows are not available on this backend");
      b.data = n * static_cast<double>(row);
      break;
    }
    case LX_W_INT8:
    case LX_W_FP8:
      b.data = n * k;
      b.scales = 4.0 * n;  // one f32 per output row
      break;
    case LX_W_NVFP4:
      b.data = n * k / 2.0;   // two e2m1 per byte
      b.scales = n * k / 16.0;  // one e4m3 block scale per 16 values
      break;
    default:
      b.data = 4.0 * n * k;  // f32: the routers and the depth head
      break;
  }
  return b;
}

double DecodeTraffic::expected_experts(int streams) const {
  if (experts <= 0) return 0;
  const double E = experts, k = top_k;
  return E * (1.0 - std::pow(1.0 - k / E, streams));
}

double DecodeTraffic::experts_read(const TrafficItem& it, int streams, bool modelled) const {
  if (!modelled) {
    const auto found = measured.find(streams);
    if (found != measured.end() && it.layer >= 0 && static_cast<size_t>(it.layer) < found->second.size())
      return found->second[it.layer];
  }
  return expected_experts(streams);
}

double DecodeTraffic::item_bytes(const TrafficItem& it, int streams, bool modelled) const {
  const double per = it.data + it.scales;
  switch (it.scope) {
    case Scope::Shared:
      return it.count * per;
    case Scope::PerStream:
      return streams * it.count * (per + it.per_position * context);
    case Scope::Expert:
      return it.count * experts_read(it, streams, modelled) * per;
  }
  return 0;
}

double DecodeTraffic::step_bytes(int streams, bool modelled) const {
  double total = 0;
  for (const TrafficItem& it : items) total += item_bytes(it, streams, modelled);
  return total;
}

double DecodeTraffic::macs_per_token() const {
  double macs = 0;
  for (const TrafficItem& it : items) macs += it.count * it.macs * (it.scope == Scope::Expert ? top_k : 1);
  return macs;
}

namespace {

// Metis-1.7 (docs/METIS17.md) over its own decode path (metis17.cpp): every layer has a mixer of each pass's own and
// a MoE whose weights both passes read, four connections, the state and cache of each pass, and the n-gram memory's
// projections once a step. A matrix the lookup answers with no rows (N = 0) is not held: CSA's indexer query within
// the base context, or the routed experts when they are offloaded.
DecodeTraffic count_decode_traffic17(const MetisConfig& c, const MatrixLookup& lookup, int context) {
  DecodeTraffic t;
  t.context = context;
  t.top_k = c.num_experts_per_tok;  // pass 1's slots are counted as top_k real ones, as the planner counts them
  t.experts = c.n_routed_experts;
  std::vector<TrafficItem>& items = t.items;
  const Metis17Spec& x = c.m17;
  const double P = c.num_passes;
  const int64_t D = c.hidden_size, D4 = 4 * D, V = c.vocab_size, L = c.num_hidden_layers;
  const int64_t HP = D * x.mamba_expand, H = HP / x.mamba_head_dim, Pm = x.mamba_head_dim, N = x.mamba_d_state;
  const int64_t R = static_cast<int64_t>(x.mamba_d_state * x.mamba_rope_fraction) / 2, ctrl = 2 * N + 3 * H + R;
  const int64_t E = c.n_routed_experts, Lat = c.latent_dim, I = c.expert_intermediate_size;
  const int64_t Is = c.shared_expert_intermediate_size, Dh = 256, window = x.attention_window;
  const int64_t ctx = context, base = x.rope_base_context;

  auto push = [&](std::string name, std::string group, int layer, Scope scope, double count, double data,
                  double per_position = 0, double macs = 0) {
    TrafficItem it;
    it.name = std::move(name);
    it.group = std::move(group);
    it.layer = layer;
    it.scope = scope;
    it.count = count;
    it.data = data;
    it.per_position = per_position;
    it.macs = macs;
    items.push_back(std::move(it));
  };
  // A matrix (a stack of Ne for the attention's output groups) every token multiplies once.
  auto dense = [&](const std::string& key, const std::string& name, const std::string& group, int layer, double count,
                   int64_t Ne, int64_t Nn, int64_t Kk) {
    const MatrixDesc d = lookup(key, Ne, Nn, Kk);
    if (d.N == 0) return;
    const MatrixBytes b = matrix_bytes(d.format, d.copy, Nn, Kk);
    push(name, group, layer, Scope::Shared, count, Ne * b.data, 0, double(Ne) * double(Nn) * double(Kk));
    items.back().scales = Ne * b.scales;
    items.back().matrix = true;
    items.back().format = d.format;
    items.back().copy = d.copy;
  };
  auto expert = [&](const std::string& key, const std::string& name, int layer, int64_t Nn, int64_t Kk) {
    const MatrixDesc d = lookup(key, E, Nn, Kk);
    if (d.N == 0) return;
    MatrixBytes b = matrix_bytes(d.format, d.copy, Nn, Kk);
    if (d.format == LX_W_NVFP4) b.scales += 4.0;
    push(name, "moe", layer, Scope::Expert, P, b.data, 0, double(Nn) * double(Kk));
    items.back().scales = b.scales;
    items.back().matrix = true;
    items.back().format = d.format;
    items.back().copy = d.copy;
  };

  for (int l = 0; l < c.num_hidden_layers; ++l) {
    const std::string p = "layers." + std::to_string(l) + ".";
    const int kind = x.layer_kinds[static_cast<size_t>(l)];
    // The four connections a pass makes (two per pass): the controller [24, 4D] bf16, its base and gate scalars,
    // and the mixer's and the MoE's norm rows.
    push("connection controllers", "connections", l, Scope::Shared, 2 * P, 2.0 * 24 * D4 + 4.0 * (24 + 3), 0,
         24.0 * double(D4));
    push("mixer and MoE norms", "connections", l, Scope::Shared, P, 2.0 * 2 * D);
    for (int pass = 0; pass < c.num_passes; ++pass) {
      const std::string a = p + (pass ? "pass_mixer." : "mixer.");
      if (kind == Metis17Spec::kMamba3) {
        dense(a + "zx_proj", "Mamba-3 zx_proj", "mixer", l, 1, 1, 2 * HP, D);
        dense(a + "dt_proj", "Mamba-3 dt_proj", "mixer", l, 1, 1, ctrl, D);
        dense(a + "out_proj", "Mamba-3 out_proj", "mixer", l, 1, 1, D, HP);
        push("Mamba-3 norms, biases and gate", "mixer", l, Scope::Shared, 1,
             4.0 * (2 * H * N + 2 * H) + 2.0 * (2 * N + HP));
        // The state (f32): the angles, the SSM state, the previous token's B and x, read and written once a step.
        push("Mamba-3 state", "state and cache", l, Scope::PerStream, 1, 2.0 * 4.0 * H * (R + Pm * N + N + Pm));
      } else {
        const bool csa = kind == Metis17Spec::kCsa;
        const int64_t C = csa ? 4 * Dh : 2 * Dh;  // compress_proj's row: the block keys (CSA: two overlapping, gated)
        dense(a + "q_down", "attention q_down", "mixer", l, 1, 1, 512, D);
        dense(a + "window_kv", "attention window_kv", "mixer", l, 1, 1, Dh, D);
        dense(a + "compress_proj", "attention compress_proj", "mixer", l, 1, 1, C, D);
        if (csa) {
          dense(a + "indexer_kv_proj", "CSA indexer_kv_proj", "mixer", l, 1, 1, Dh, D);
          dense(a + "indexer_q_proj", "CSA indexer_q_proj", "mixer", l, 1, 1, 1024, 512);
          dense(a + "indexer_head_weights", "CSA indexer head weights", "mixer", l, 1, 1, 16, D);
        }
        dense(a + "q_up", "attention q_up", "mixer", l, 1, 1, 16 * Dh, 512);
        dense(a + "out_group", "attention out_group", "mixer", l, 1, 4, 512, 1024);
        dense(a + "out_proj", "attention out_proj", "mixer", l, 1, 1, D, 4 * 512);
        push("attention norms, biases and sinks", "mixer", l, Scope::Shared, 1,
             2.0 * (512 + 2 * Dh + (csa ? 2 * 4 * Dh + 64 + 2 * 4 * 64 : 128 * Dh)) + 4.0 * 16);
        // The window of exact keys (bf16, one head that is key and value), read whole and a row written. The raw
        // ring of compress_proj rows (f32): a row written a step, and the rows a closing block reads, spread over
        // the block's steps (HCA one ring of 128 rows every 128 steps; CSA two blocks of 4 every 4 steps).
        push("attention window", "state and cache", l, Scope::PerStream, 1, 2.0 * Dh * (std::min(window, ctx) + 1));
        const int64_t ring_row = 4 * (C + (csa ? Dh : 0));
        push("attention raw ring", "state and cache", l, Scope::PerStream, 1, ring_row * (csa ? 3.0 : 2.0));
        // The compressed blocks a token attends (bf16 [256] each): HCA every block; CSA within the base context the
        // horizon's blocks before its window, past it the blocks its indexer picks, after scoring every block's
        // index key (bf16 [64]).
        if (!csa) {
          push("HCA compressed blocks", "state and cache", l, Scope::PerStream, 1, 0, 2.0 * Dh / x.hca_ratio);
        } else if (ctx <= base) {
          const int64_t blocks = std::min<int64_t>(ctx / x.csa_ratio, x.csa_compressed_horizon);
          push("CSA compressed blocks", "state and cache", l, Scope::PerStream, 1, 2.0 * Dh * blocks);
        } else {
          push("CSA selected blocks", "state and cache", l, Scope::PerStream, 1, 2.0 * Dh * x.csa_top_k,
               2.0 * 64 / x.csa_ratio);
        }
      }
    }
    const std::string e = p + "moe.";
    dense(e + "latent_down", "latent_down", "moe", l, P, 1, Lat, D);
    dense(e + "latent_up", "latent_up", "moe", l, P, 1, D, Lat);
    dense(e + "shared_expert.gate_up", "shared expert gate_up", "moe", l, P, 1, 2 * Is, D);
    dense(e + "shared_expert.down", "shared expert down", "moe", l, P, 1, D, Is);
    // The routers: f32 in the folder, read as bf16 copies [E + 1, D] (the null expert's row last), one each pass.
    dense(e + "router", "router (bf16)", "moe", l, 1, 1, E + 1, D);
    if (c.num_passes > 1) dense(e + "pass_router", "router (bf16)", "moe", l, 1, 1, E + 1, D);
    push("selection bias and latent norm", "moe", l, Scope::Shared, P, 4.0 * E + 2.0 * Lat);
    expert(e + "local_experts.gate_up", "routed experts gate_up", l, 2 * I, Lat);
    expert(e + "local_experts.down", "routed experts down", l, Lat, I);
  }

  // The n-gram memory: its key and value projections once a step, its norms at each injection site.
  const int64_t width = x.ngram_width(), sites = static_cast<int64_t>(x.ngram_injection_layers.size());
  dense("ngram_memory.w_k", "n-gram w_k", "n-gram memory", -1, 1, 1, D, width);
  dense("ngram_memory.w_v", "n-gram w_v", "n-gram memory", -1, 1, 1, D, width);
  push("n-gram norms", "n-gram memory", -1, Scope::Shared, 1, 2.0 * 2 * sites * D);
  // Pass 1 mixes pass 0's streams back in through the highway's gates (f32 [L, 2, D]).
  if (x.loom_highway) push("highway gates", "connections", -1, Scope::Shared, 1, 4.0 * L * 2 * D);

  push("embedding row", "head", -1, Scope::PerStream, 1, 2.0 * D);
  push("final norm", "head", -1, Scope::Shared, 1, 2.0 * D);
  dense("lm_head", "LM head", "head", -1, 1, 1, V, D);
  return t;
}

}  // namespace

DecodeTraffic count_decode_traffic(const MetisConfig& c, const MatrixLookup& lookup, int context) {
  if (c.metis17) return count_decode_traffic17(c, lookup, context);
  DecodeTraffic t;
  t.context = context;
  t.top_k = c.num_experts_per_tok;
  t.experts = c.n_routed_experts;
  std::vector<TrafficItem>& items = t.items;

  // Every layer runs in every pass, so a layer's items count the passes; the depth memory's count its own events.
  const double P = c.num_passes, L = c.num_hidden_layers;
  const int64_t D = c.hidden_size, SR = c.n_streams, Mm = c.memory_dim, R = c.route_feature_dim;
  const int64_t E = c.n_routed_experts, k = c.num_experts_per_tok, Lat = c.latent_dim;
  const int64_t Iexp = c.expert_intermediate_size, Ish = c.shared_expert_intermediate_size;
  const int64_t I = c.mamba_intermediate(), H = c.mamba_heads(), Pd = c.mamba_head_dim;
  const int64_t G = c.mamba_n_groups, N = c.mamba_d_state, W = c.mamba_d_conv;
  const int64_t conv_dim = I + 2 * G * N, proj = 2 * I + 2 * G * N + H;
  const int64_t AH = c.num_attention_heads, KVH = c.num_key_value_heads, Dh = c.head_dim;
  const int64_t qkv = (AH + 2 * KVH) * Dh, rank = c.attention_pass_lora_rank, V = c.vocab_size;
  const int64_t hyper = SR * SR + 2 * SR;  // a hyper-connection's f32 parameters for one pass: matrix, read, write
  const int64_t route_in = 3 * D + R;      // the routing features' input: state, retrieved, difference, history

  auto push = [&](std::string name, std::string group, int layer, Scope scope, double count, double data, double scales,
                  double per_position, double macs) {
    TrafficItem it;
    it.name = std::move(name);
    it.group = std::move(group);
    it.layer = layer;
    it.scope = scope;
    it.count = count;
    it.data = data;
    it.scales = scales;
    it.per_position = per_position;
    it.macs = macs;
    items.push_back(std::move(it));
  };
  // A projection every token multiplies `rows` rows of (the depth memory's per-residual-stream rows, else one).
  auto dense = [&](const std::string& key, const std::string& name, const std::string& group, int layer, double count,
                   int64_t Ne, int64_t Nn, int64_t Kk, double rows) {
    const MatrixDesc d = lookup(key, Ne, Nn, Kk);
    const MatrixBytes b = matrix_bytes(d.format, d.copy, Nn, Kk);
    push(name, group, layer, Scope::Shared, count, b.data, b.scales, 0, rows * double(Nn) * double(Kk));
    items.back().matrix = true;
    items.back().format = d.format;
    items.back().copy = d.copy;
  };
  // One routed expert's matrix. A NVFP4 expert also reads its global, one f32, with its rows.
  auto expert = [&](const std::string& key, const std::string& name, int layer, double count, int64_t Nn, int64_t Kk) {
    const MatrixDesc d = lookup(key, E, Nn, Kk);
    MatrixBytes b = matrix_bytes(d.format, d.copy, Nn, Kk);
    if (d.format == LX_W_NVFP4) b.scales += 4.0;
    push(name, "moe", layer, Scope::Expert, count, b.data, b.scales, 0, double(Nn) * double(Kk));
    items.back().matrix = true;
    items.back().format = d.format;
    items.back().copy = d.copy;
  };

  // ---- each layer, once per pass ----
  for (int i = 0; i < c.num_hidden_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    if (c.is_attention(i)) {
      const std::string a = p + "mixer.";
      dense(a + "qkv", "attention qkv", "mixer", i, P, 1, qkv, D, 1);
      dense(a + "out", "attention out", "mixer", i, P, 1, D, AH * Dh, 1);
      dense(a + "pass_lora_down", "attention pass LoRA down", "mixer", i, P, 1, rank, D, 1);
      dense(a + "pass_lora_up", "attention pass LoRA up", "mixer", i, P, 1, qkv, rank, 1);
      // K and V of every position up to the context are read (bf16), and the new position is written.
      push("attention cache read", "state and cache", i, Scope::PerStream, P, 0, 0, 2.0 * KVH * Dh * 2, 0);
      push("attention cache write", "state and cache", i, Scope::PerStream, P, 2.0 * KVH * Dh * 2, 0, 0, 0);
    } else {
      const std::string a = p + "mixer.impl.mixer.";
      dense(a + "in_proj", "Mamba in_proj", "mixer", i, P, 1, proj, D, 1);
      dense(a + "out_proj", "Mamba out_proj", "mixer", i, P, 1, D, I, 1);
      push("Mamba conv weights", "mixer", i, Scope::Shared, P, 2.0 * conv_dim * W + 2.0 * conv_dim, 0, 0, 0);
      push("Mamba gated norm and scan constants", "mixer", i, Scope::Shared, P, 2.0 * I + 3.0 * H * 4, 0, 0, 0);
      // The SSM state (f32 H x P x N) and the conv state (f32 W - 1 x conv_dim), each read and written once.
      push("Mamba state", "state and cache", i, Scope::PerStream, P, 2.0 * 4.0 * (H * Pd * N + (W - 1) * conv_dim), 0,
           0, 0);
    }

    // The two hyper-connections: their norms (bf16 [D]) and their f32 mixes for the pass.
    push("hyper-connection norms", "connections", i, Scope::Shared, P, 2.0 * 2.0 * D, 0, 0, 0);
    push("hyper-connection mixes", "connections", i, Scope::Shared, P, 2.0 * 4.0 * hyper, 0, 0, 0);

    const std::string e = p + "moe.";
    dense(e + "latent_down", "latent_down", "moe", i, P, 1, Lat, D, 1);
    dense(e + "latent_up", "latent_up", "moe", i, P, 1, D, Lat, 1);
    dense(e + "shared_expert.gate_up", "shared expert gate_up", "moe", i, P, 1, 2 * Ish, Lat, 1);
    dense(e + "shared_expert.down", "shared expert down", "moe", i, P, 1, Lat, Ish, 1);
    // The router is f32 in every format; its bias and the selection bias are f32 [E] each.
    push("router (f32)", "moe", i, Scope::Shared, P, 4.0 * E * (Lat + R), 0, 0, double(E) * double(Lat + R));
    push("router and selection bias", "moe", i, Scope::Shared, P, 2.0 * 4.0 * E, 0, 0, 0);
    expert(e + "local_experts.gate_up", "routed experts gate_up", i, P, 2 * Iexp, Lat);
    expert(e + "local_experts.down", "routed experts down", i, P, Lat, Iexp);
    // The routing summary reads the expert embedding of each of the token's top_k experts (bf16 [R]).
    push("expert embeddings", "moe", i, Scope::PerStream, P, 2.0 * k * R, 0, 0, 0);
  }

  // ---- the depth memory, from the events of the step ----
  // A retrieval runs at the start of every layer and at each pass's end. It reads the query and output projections and
  // the stream gate only once the bank holds an entry (memory_retrieve returns early on an empty bank), and reads the
  // bank's entries, one key and one value each. An entry is written by every attention layer and by each pass's end.
  double retrievals = 0, active = 0, entry_reads = 0, writes = 0;
  int64_t entries = 0;
  for (int pass = 0; pass < c.num_passes; ++pass) {
    for (int i = 0; i < c.num_hidden_layers; ++i) {
      ++retrievals;
      if (entries > 0) {
        ++active;
        entry_reads += static_cast<double>(entries);
      }
      if (c.is_attention(i)) {
        ++writes;
        ++entries;
      }
    }
    ++retrievals;
    if (entries > 0) {
      ++active;
      entry_reads += static_cast<double>(entries);
    }
    ++writes;
    ++entries;
  }

  const std::string dm = "depth_memory.";
  // The routing features run once per layer and once per pass's end: tanh of route_projection over [state, retrieved,
  // difference, history] (3D + R wide).
  dense(dm + "route_projection", "depth memory routing features", "depth memory", -1, (L + 1) * P, 1, R, route_in, 1);
  // The read's query and output run on every residual stream's row of the token (SR rows per token, one weight read).
  dense(dm + "query", "depth memory read query", "depth memory", -1, active, 1, Mm, D, double(SR));
  dense(dm + "output", "depth memory read output", "depth memory", -1, active, 1, D, Mm, double(SR));
  push("depth memory read gate", "depth memory", -1, Scope::Shared, active, 2.0 * SR * D + 2.0 * SR, 0, 0, 0);
  // Per entry read: a key and a value, f32 [Mm] each. Per entry written: the same, plus the pass and anchor rows (bf16).
  push("depth memory bank read", "depth memory", -1, Scope::PerStream, entry_reads, 2.0 * Mm * 4, 0, 0, 0);
  push("depth memory bank write", "depth memory", -1, Scope::PerStream, writes, 2.0 * Mm * 4, 0, 0, 0);
  push("depth memory pass and anchor rows", "depth memory", -1, Scope::Shared, writes, 2.0 * 2.0 * Mm, 0, 0, 0);
  dense(dm + "state_write", "depth memory entry state", "depth memory", -1, writes, 1, Mm, D, 1);
  dense(dm + "metadata_write", "depth memory entry metadata", "depth memory", -1, writes, 1, Mm, R + 4, 1);
  dense(dm + "key", "depth memory entry key", "depth memory", -1, writes, 1, Mm, Mm, 1);
  dense(dm + "value", "depth memory entry value", "depth memory", -1, writes, 1, Mm, Mm, 1);
  // The depth head, once per pass (run() computes its continuation at every pass's end): f32 hidden layer [R, 3D + R]
  // and its bias, then the output row and its bias.
  push("depth head (f32)", "depth memory", -1, Scope::Shared, P, 4.0 * (double(R) * route_in + 2.0 * R + 1), 0, 0,
       double(R) * double(route_in) + double(R));

  // ---- the embedding, the final norm and the tied LM head ----
  push("embedding row", "head", -1, Scope::PerStream, 1, 2.0 * D, 0, 0, 0);
  push("residual stream embeddings", "head", -1, Scope::PerStream, 1, 2.0 * SR * D, 0, 0, 0);
  push("final norm", "head", -1, Scope::Shared, 1, 2.0 * D, 0, 0, 0);
  dense("embedding", "LM head", "head", -1, 1, 1, V, D, 1);
  return t;
}

DecodeTraffic config_decode_traffic(const MetisConfig& config, lx_wtype target, bool bf16x_decode, int context,
                                    const std::set<std::string>* dropped_copies,
                                    const std::map<std::string, lx_wtype>* held) {
  const bool copies = bf16x_decode && target != LX_W_BF16X;  // the lossless target is its own encoding
  return count_decode_traffic(
      config,
      [&](const std::string& name, int64_t E, int64_t N, int64_t K) {
        MatrixDesc d;
        // the folder's own format where it names one (a folder in its own format keeps every tensor as stored)
        bool from_folder = false;
        lx_wtype folder_format = LX_W_BF16;
        if (held) {
          const auto found = held->find(name);
          if (found != held->end()) from_folder = true, folder_format = found->second;
        }
        if (config.metis17) {
          // The loader's 1.7 recipe; the routers are bf16 copies of f32 tensors in every format; CSA's indexer query
          // is held only past the base context.
          if (context <= config.m17.rope_base_context &&
              (name.find("indexer_q_proj") != std::string::npos || name.find("indexer_head_weights") != std::string::npos))
            return d;
          d.format = name.find("router") != std::string::npos ? LX_W_BF16
                     : from_folder                              ? folder_format
                                                                : projection_format17(target, name);
        } else {
          d.format = from_folder ? folder_format : projection_format(target, name);
        }
        d.E = E;
        d.N = N;
        d.K = K;
        const bool expert = name.find("local_experts.") != std::string::npos;
        // The copy unit, as the planner names it: an expert pair is one unit, the tied head is "lm_head".
        const std::string unit = expert ? name.substr(0, name.rfind('.')) : name == "embedding" ? "lm_head" : name;
        const bool left_out = dropped_copies && dropped_copies->count(unit);
        d.copy = copies && !left_out && d.format == LX_W_BF16 && (expert || bf16x_smaller(K));
        return d;
      },
      context);
}

}  // namespace lx
