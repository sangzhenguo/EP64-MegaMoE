// Stand-alone host check. No CANN, communication library, or device required.
#include "../csrc/kernels/mega_moe/quantized/common/mega_moe_wave_schedule.hpp"
#include <cassert>
#include <cstdio>
using namespace MegaMoeOptimizedImpl;

struct Shape {
    uint32_t epWorldSize=64, aicNum=32, blockAivNum=64, h=5120, hiddenDim=4608, topK=6;
    uint32_t sharedExpertNum=1, moeExpertPerRank=6, variableTokenCounts=0, bs=128;
    uint32_t topkWeightsPrefetch=0;
};

static void check(uint32_t rows, uint32_t budget, uint32_t bias, bool active)
{
    ExpertTokenPosition pos{0,0,731};
    uint32_t logical = 0, seen = 0;
    const uint32_t expected = (rows+255)/256;
    do {
        ExpertWaveRange wave{pos,pos,0};
        uint32_t used = bias, sizes[8]{}, n = 0;
        while (pos.expertIdx == 0 && used < budget) {
            auto s = TakeNextExpertSliceInWave<256>(rows, budget, used, pos, active);
            if (!s.rowCount) { assert(!rows); break; }
            assert(n < 8 && s.globalRowStart == 731U + seen && s.rowStartInExpert == seen);
            assert(FlashPipeline::GroupSlot<256>(s.rowStartInExpert) == logical);
            // Simulate the split Dispatch owners and their translated ready counts.
            const uint32_t shift = logical * 256 - seen;
            uint32_t counts[8]{};
            for (uint32_t owner = 0; owner < 32; ++owner) {
                uint32_t begin = seen + s.rowCount * owner / 32;
                uint32_t end = seen + s.rowCount * (owner+1) / 32;
                for (uint32_t r=begin; r<end; ++r) ++counts[(r+shift)/256-logical];
            }
            for (uint32_t j=0; j<(s.rowCount+255)/256; ++j) {
                const uint32_t todo = s.rowCount - 256*j;
                assert(counts[j] == (todo < 256 ? todo : 256));
            }
            seen += s.rowCount;
            logical += (s.rowCount+255)/256;
            sizes[n++] = s.rowCount;
        }
        wave.end=pos;
        const ExpertSlice replay=GetExpertSliceInWave(wave,0,rows,731);
        uint32_t off=0;
        for (uint32_t i=0; i<n; ++i) {
            const uint32_t span=FlashPipeline::SliceRows<256>(rows,replay.rowStartInExpert+off,replay.rowCount-off,active);
            assert(span == sizes[i]);
            off+=span;
        }
        assert(off==replay.rowCount && used<=budget);
        bias=0;
    } while (!pos.expertIdx);
    assert(pos.expertIdx==1 && logical==expected && seen==rows && pos.globalTokenIndex==731U+rows);
}

// Replay many experts, including empty experts and a wave ending inside a tail.
// The AIV1 completion flow splits long projections a second time. Compare its
// ordered (expert, first row, length) stream to GMM2 reconstruction.
static void check_multi(uint32_t seed, uint32_t budget, bool lag)
{
    uint32_t rows[7]{}, starts[8]{};
    for (uint32_t i=0; i<7; ++i) {
        seed=seed*1664525U+1013904223U;
        rows[i] = seed%5 == 0 ? 0 : seed%1030;
        starts[i+1]=starts[i]+rows[i];
    }
    ExpertTokenPosition pos{};
    uint32_t ready[7][5]{};
    uint32_t cap=lag && budget==4 ? 2 : 0;
    while (pos.expertIdx<7) {
        ExpertWaveRange wave{pos,pos,0};
        ExpertSlice planned[8]{};
        uint32_t count=0;
        while (HasWaveCapacity(pos,7,cap,budget)) {
            ExpertSlice s=TakeNextExpertSliceInWave<256>(rows[pos.expertIdx],budget,cap,pos,true);
            if (s.rowCount==0) continue;
            assert(s.globalRowStart==starts[s.expertIdx]+s.rowStartInExpert);
            const uint32_t base=FlashPipeline::GroupSlot<256>(s.rowStartInExpert);
            for(uint32_t j=0; j<(s.rowCount+255)/256; ++j) {
                assert(base+j<5 && ++ready[s.expertIdx][base+j]==1);
            }
            planned[count++]=s;
        }
        wave.end=pos;
        uint32_t index=0;
        const uint32_t end=pos.expertIdx+(pos.tokenIndexInExpert>0);
        for(uint32_t i=wave.begin.expertIdx;i<end;++i) {
            const auto span=GetExpertSliceInWave(wave,i,rows[i],starts[i]);
            for(uint32_t j=0; j<span.rowCount;) {
                uint32_t n=FlashPipeline::SliceRows<256>(rows[i],span.rowStartInExpert+j,span.rowCount-j,true);
                assert(index<count && n==planned[index].rowCount && planned[index].expertIdx==i);
                assert(planned[index].globalRowStart==span.globalRowStart+j);
                ++index;
                j+=n;
            }
        }
        assert(count==index);
        cap=0;
    }
    for(uint32_t i=0;i<7;++i)
        for(uint32_t j=0;j<5;++j) assert(ready[i][j]==(j*256<rows[i]));
    assert(pos.globalTokenIndex==starts[7]);
}

static void check_power()
{
    Shape t;
    for (uint32_t n=0; n<=1025; ++n) {
        t.bs=n;
        bool tag=false, reuse=false;
#ifdef EP64_POWER_V1
        tag=n==32 || n==64 || n==128 || n==256;
#ifdef EP64_REUSE_INDICES
        reuse=n==512 || n==1024;
#endif
#endif
        assert(FlashPipeline::PowerTag(t)==tag);
        assert(FlashPipeline::ReuseIndices(t,true)==reuse);
        assert(!FlashPipeline::ReuseIndices(t,false));
        t.moeExpertPerRank=7;
        assert(!FlashPipeline::PowerTag(t) && !FlashPipeline::ReuseIndices(t,true));
        t.moeExpertPerRank=6; t.topkWeightsPrefetch=1;
        assert(!FlashPipeline::PowerTag(t) && !FlashPipeline::ReuseIndices(t,true));
        t.topkWeightsPrefetch=0;
#ifdef EP64_COMPACT_TAG
        assert(FlashPipeline::RouteWords(tag,8)==(tag ? 1 : 8));
#else
        assert(FlashPipeline::RouteWords(tag,8)==8);
#endif
    }
#ifdef EP64_POWER_BATCH2
    static_assert(FlashPipeline::BatchThreshold(true)==2);
    static_assert(FlashPipeline::BatchThreshold(false)==4);
#endif
    // A clipped slice can start partway through an expert/peer interval.
    for (uint32_t capacity=512;capacity<=2048;capacity*=2) {
        for (uint32_t key=0;key<6*64;++key) {
            uint32_t lo=17U*key, length=key%19;
            for (uint32_t start=0;start<=length;++start) {
                auto off=FlashPipeline::IndexOffset(key,capacity*4U,lo+start,lo);
                for (uint32_t j=start;j<length;++j) assert(off+j-start==key*capacity+j);
            }
        }
    }
}

int main()
{
    check_power();
    Shape s;
    assert(FlashPipeline::Matches(s));
    s.moeExpertPerRank=7; assert(FlashPipeline::Matches(s));
    s.bs=1025; assert(!FlashPipeline::Matches(s));
    s.bs=32; s.variableTokenCounts=1; assert(!FlashPipeline::Matches(s));
    s.variableTokenCounts=0; s.h=7168; assert(!FlashPipeline::Matches(s));
    static_assert(FlashPipeline::WaveGroups(8,128,false)==8);
    static_assert(FlashPipeline::WaveGroups(4,257,true)==4);
#ifdef EP64_WAVE_GROUPS
    static_assert(FlashPipeline::WaveGroups(8,128,true)==EP64_WAVE_GROUPS);
#endif
#ifdef EP64_BATCH_MIN
    static_assert(FlashPipeline::BatchThreshold()==EP64_BATCH_MIN);
#endif
#ifdef EP64_TAIL_FIRST
    static_assert(FlashPipeline::SliceRows<256>(257,0,256,true)==EP64_TAIL_FIRST);
    static_assert(FlashPipeline::SliceRows<256>(513,256,257,true)==EP64_TAIL_FIRST);
#endif
    static_assert(FlashPipeline::SliceRows<256>(257,0,257,false)==257);
    static_assert(FlashPipeline::SliceRows<256>(321,0,321,true)==321);
    for(uint32_t p=0;p<64;++p) for(uint32_t i=0;i<6144;++i) {
        auto tag=FlashPipeline::RouteTag(p,i);
        assert((tag>>31) && ((tag>>16)&63)==p && (tag&65535)==i);
    }
    for (uint32_t n=0; n<=2049; ++n) {
        for(uint32_t budget=1; budget<=8; ++budget) {
            for(uint32_t bias=0; bias<budget; ++bias) {
                check(n,budget,bias,true);
                check(n,budget,bias,false);
            }
        }
    }
    for(uint32_t seed=1;seed<=4096;++seed)
        for(uint32_t budget=2;budget<=4;++budget) check_multi(seed,budget,seed%2==0);
    std::puts("EP64 row, flag, transfer and replay invariants passed");
}
