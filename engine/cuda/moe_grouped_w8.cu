// lx_moe_experts_grouped tile variants: BF16 math on INT8 and FP8 weights (W8A16).
#include "cuda/moe_grouped.cuh"

namespace lx::moeg {

LX_MOEG(kW8I8, 80, "moe_grouped.w8i8.sm80", LX_MV(kW8I8, 80, 32, 128, 1, 4, 4, 128), LX_MV(kW8I8, 80, 64, 128, 2, 4, 4, 128), LX_MV(kW8I8, 80, 128, 128, 2, 4, 3, 128))

LX_MOEG(kW8F8, 80, "moe_grouped.w8f8.sm80", LX_MV(kW8F8, 80, 32, 128, 1, 4, 4, 128), LX_MV(kW8F8, 80, 64, 128, 2, 4, 4, 128), LX_MV(kW8F8, 80, 128, 128, 2, 4, 3, 128))

// The last sm_120 variant is the band of 64 to 4096 (token, slot) pairs, decode and short prefills: 128-byte rows of B
// (RB = 256, see moe_grouped.cuh) in two stages, which leave shared memory for three CTAs on an SM where three stages
// left two. Its K is a few k-tiles (Metis-1.7's 512 and 896, Logos's 1024 and 768), so the third stage bought no
// depth the occupancy does not. On the RTX 5070 Ti the experts took 1% (Metis-1.7, 16 tokens) to 8% (its pass 1 at 512
// tokens) less time in two stages, and Logos's under 1% less (lx_moe_experts_grouped alone, uniform routing).
LX_MOEG(kW8F8, 120, "moe_grouped.w8f8.sm120", LX_MV(kW8F8, 120, 32, 128, 1, 4, 4, 128), LX_MV(kW8F8, 120, 64, 128, 2, 4, 4, 128), LX_MV(kW8F8, 120, 128, 128, 2, 4, 3, 128), LX_MVP(kW8F8, 120, 32, 64, 1, 4, 2, 256, 64, 4096))

}  // namespace lx::moeg
