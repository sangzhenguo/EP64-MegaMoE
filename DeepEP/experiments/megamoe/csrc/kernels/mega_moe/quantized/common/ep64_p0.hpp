// Opt-in EP64 policies. One return row is one BF16 hidden vector.
#pragma once
#include <cstdint>
#include "ep64_pipeline.hpp"
#if defined(__CCE_AICORE__) || defined(__NPU_DEVICE__)
#define P0_FN __aicore__ inline
#else
#define P0_FN inline
#endif
namespace MegaMoeOptimizedImpl::P0 {
template <class T> P0_FN bool Target(const T& t)
{
    return FlashPipeline::Matches(t) && t.topkWeightsPrefetch == 0U;
}
// A complete 64-source vote is required. Code 0 means binary search.
P0_FN uint32_t Classify(uint32_t first, uint32_t mismatch, uint32_t evenBad, uint32_t oddBad)
{
    if (!mismatch) {
        return first == 1 ? 1 : first == 2 ? 2 : first == 4 ? 3 : first == 8 ? 4 : first == 16 ? 5 : 0;
    }
    return !evenBad ? 6U : !oddBad ? 7U : 0U;
}
P0_FN uint32_t Peer(uint32_t mode, uint32_t row)
{
    return mode >= 6U ? 2U * row + mode - 6U : row >> (mode - 1U);
}
P0_FN uint32_t Ordinal(uint32_t mode, uint32_t row)
{
    return mode >= 6U ? 0U : row & ((1U << (mode - 1U)) - 1U);
}
// 6-bit peer, 10-bit source ordinal and 11-bit remaining run (1..1024).
P0_FN uint32_t Slot(uint32_t peer, uint32_t ordinal, uint32_t left)
{
    return peer | (ordinal << 6U) | (left << 16U);
}
// Stable transpose of the flat top-k slots, including a partial last row.
// Independent of route IDs. Different expert distributions remain bijective.
P0_FN uint32_t Transpose(uint32_t flat, uint32_t size, uint32_t experts)
{
    const uint32_t col = flat % experts, tail = size % experts;
    return col * (size / experts) + (col < tail ? col : tail) + flat / experts;
}
template<class T> P0_FN bool Packing(const T& t)
{
    return Target(t) && t.bs >= 128U && t.bs <= 512U;
}
template<class T> P0_FN uint32_t Destination(const T& t, uint32_t flat)
{
    return Transpose(flat, t.bs * 6U, t.moeExpertPerRank * 64U);
}
P0_FN uint32_t PackLimit(uint32_t option, uint32_t bs)
{
    return option == 0 ? (bs <= 128U ? 2U : 4U) : option;
}
} // namespace MegaMoeOptimizedImpl::P0
#undef P0_FN
