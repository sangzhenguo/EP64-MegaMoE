// Optional Flash policy shared by Dispatch, both GEMMs and their consumers.
// The regular build folds every option back to the original schedule.
#pragma once

#include <cstdint>

#if defined(__NPU_DEVICE__) || defined(__CCE_AICORE__)
#define FLASH_POLICY_INLINE __aicore__ inline
#else
#define FLASH_POLICY_INLINE inline
#endif

namespace MegaMoeOptimizedImpl {
namespace FlashPipeline {

template <class T>
FLASH_POLICY_INLINE bool Matches(const T& t)
{
    return t.epWorldSize == 64U && t.aicNum == 32U && t.blockAivNum == 64U &&
           t.h == 5120U && t.hiddenDim == 4608U && t.topK == 6U && t.sharedExpertNum == 1U &&
           (t.moeExpertPerRank == 6U || t.moeExpertPerRank == 7U) && t.variableTokenCounts == 0U &&
           t.bs > 0U && t.bs <= 1024U;
}

// The cumulative profile has evidence only for the original 384-expert Flash shape.
// Keep the original schedule and leave unrelated models, ragged batches and
// pre-quantization weighting on their existing code paths.
template <class T>
FLASH_POLICY_INLINE bool PowerShape(const T& t)
{
    return Matches(t) && t.moeExpertPerRank == 6U && t.topkWeightsPrefetch == 0U;
}

template <class T>
FLASH_POLICY_INLINE bool PowerTag(const T& t)
{
#ifdef EP64_POWER_V1
    return PowerShape(t) && (t.bs == 32U || t.bs == 64U || t.bs == 128U || t.bs == 256U);
#else
    return false;
#endif
}

template <class T>
FLASH_POLICY_INLINE bool ReuseIndices(const T& t, bool peerPut)
{
#if defined(EP64_POWER_V1) && defined(EP64_REUSE_INDICES)
    return peerPut && PowerShape(t) && (t.bs == 512U || t.bs == 1024U);
#else
    return false;
#endif
}

FLASH_POLICY_INLINE constexpr uint64_t IndexOffset(uint32_t expertPeer, uint64_t strideBytes,
                                                    uint32_t row, uint32_t peerBegin)
{
    // Each (local expert, source rank) owns a padded list of flattened top-k positions.
    // The ordinal stays relative to the entire peer interval even after a Wave cut.
    return static_cast<uint64_t>(expertPeer) * strideBytes / sizeof(int32_t) + (row - peerBegin);
}

FLASH_POLICY_INLINE constexpr uint32_t RouteWords(bool usePowerTag, uint32_t original)
{
#ifdef EP64_COMPACT_TAG
    if (usePowerTag) return 1U;
#endif
    return original;
}

FLASH_POLICY_INLINE constexpr uint32_t WaveGroups(uint32_t original, uint32_t bs, bool eligible)
{
#ifdef EP64_WAVE_GROUPS
    static_assert(EP64_WAVE_GROUPS == 2 || EP64_WAVE_GROUPS == 3);
    if (eligible && bs <= 256U && original > EP64_WAVE_GROUPS) return EP64_WAVE_GROUPS;
#endif
    return original;
}

FLASH_POLICY_INLINE constexpr uint32_t BatchThreshold(bool twoRowExperiment = false)
{
#ifdef EP64_POWER_BATCH2
    if (twoRowExperiment) return 2U;
#endif
#ifdef EP64_BATCH_MIN
    static_assert(EP64_BATCH_MIN == 2 || EP64_BATCH_MIN == 3);
    return EP64_BATCH_MIN;
#else
    return 4U;
#endif
}

FLASH_POLICY_INLINE constexpr uint32_t RouteTag(uint32_t peer, uint32_t flat)
{
    return 0x80000000U | (peer << 16U) | flat;
}

// Shorten just the penultimate group. A 1..64 row tail becomes 65..128,
// leaving earlier groups and the total number of completion slots unchanged.
// The control builds use the same split points with an unshifted 256-row tile.
template <uint32_t TileM>
FLASH_POLICY_INLINE constexpr uint32_t SliceRows(uint32_t total, uint32_t begin, uint32_t limit, bool enabled)
{
#ifdef EP64_TAIL_FIRST
    static_assert(EP64_TAIL_FIRST == 192 || EP64_TAIL_FIRST == 256);
    const uint32_t tail = total % TileM;
    if (TileM == 256U && enabled && total > TileM && tail != 0U && tail <= 64U) {
        const uint32_t pair = total - tail - TileM;
        if (begin < pair) return limit < pair - begin ? limit : pair - begin;
        if (begin == pair && limit > EP64_TAIL_FIRST) return EP64_TAIL_FIRST;
    }
#endif
    return limit;
}

// Slice starts stay aligned except for the second half of a shifted tail.
// Only counters use this conversion. Activation/weight/output addresses always
// use the actual row. Never apply it to arbitrary owner sub-ranges.
template <uint32_t TileM>
FLASH_POLICY_INLINE constexpr uint32_t GroupSlot(uint32_t start)
{
#if defined(EP64_TAIL_FIRST) && EP64_TAIL_FIRST == 192
    return start / TileM + (start % TileM == 192U ? 1U : 0U);
#else
    return start / TileM;
#endif
}

}  // namespace FlashPipeline
}  // namespace MegaMoeOptimizedImpl
#undef FLASH_POLICY_INLINE
