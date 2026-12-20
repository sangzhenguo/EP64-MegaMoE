// Independent experiments inspired by lueelu/DeepEP #135 (ad4ef59).
// No changes to the wire protocol, task counts, or the shared tiling ABI.
#pragma once
#include <cstdint>

#if (defined(EP64_PR135_ROUTE_UB) + defined(EP64_PR135_PULL) + defined(EP64_PR135_BALANCE) + defined(EP64_PR135_ACT)) > 1
#error "Select exactly one PR135 experiment per tag32 wheel"
#endif
#if defined(EP64_PR135_PULL)
static_assert(EP64_PR135_PULL == 3 || EP64_PR135_PULL == 4);
#endif

#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define PR135_INLINE __host__ __aicore__ constexpr inline
#else
#define PR135_INLINE constexpr inline
#endif

namespace MegaMoeOptimizedImpl {
namespace Pr135 {
template <class T>
PR135_INLINE bool Target(const T& t)
{
    return t.epWorldSize == 64U && t.aicNum == 32U && t.blockAivNum == 64U &&
           t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U && t.sharedExpertNum == 1U &&
           t.moeExpertPerRank == 6U && !t.variableTokenCounts && t.topkWeightsPrefetch == 0U &&
           t.bs > 0U && t.bs <= 1024U;
}

// Small decode already copies the 64 x 8 source-major record into UB. Protect
// the entire snapshot from payload reuse, without changing the on-wire stride.
template <class T>
PR135_INLINE uint32_t RouteWords(const T& t, uint32_t words)
{
    return Target(t) && t.bs <= 256U && words < 512U ? 512U : words;
}

// Flush BEFORE the next fetch. Keeping two or three outstanding gives three
// or four live rows after issue. Allocated storage and event reservations stay fixed.
PR135_INLINE uint32_t Keep(uint32_t depth, uint32_t slots)
{
    return slots < 2U ? 0U : (depth < slots ? depth : slots) - 1U;
}

PR135_INLINE bool OnePanel(uint32_t rows)
{
    return rows > 0U && rows <= 256U;
}

// For six single-panel experts the first 96 routed GMM2 tasks make three
// full turns. Reset the last expert (tasks 100..119) onto the 20 lighter
// GMM1 owners. Each individual 20-tile slice still has 20 distinct owners.
PR135_INLINE uint32_t DownOrigin(bool balanced, uint32_t expert, uint32_t first, uint32_t current)
{
    return balanced && expert == 5U ? first : current;
}

PR135_INLINE bool YieldToActivation(bool enabled, bool launched, bool dispatchPending,
                                   bool headReady, bool yieldedLastTurn)
{
    return enabled && launched && !dispatchPending && headReady && !yieldedLastTurn;
}
}  // namespace Pr135
}  // namespace MegaMoeOptimizedImpl
#undef PR135_INLINE
