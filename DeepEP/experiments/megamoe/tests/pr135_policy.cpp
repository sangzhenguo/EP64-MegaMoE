// Host-only check for PR #135 ablations. Does not simulate DMA or NPU scheduling.
#include "../csrc/kernels/mega_moe/quantized/common/ep64_pr135.hpp"
#include "../csrc/kernels/mega_moe/quantized/common/mega_moe_aiv1_ub_layout.hpp"
#include <cassert>
using namespace MegaMoeOptimizedImpl;

struct Shape {
    uint32_t epWorldSize=64, aicNum=32, blockAivNum=64, h=5120, hiddenDim=4608, topK=6;
    uint32_t sharedExpertNum=1, moeExpertPerRank=6, variableTokenCounts=0, bs=128, topkWeightsPrefetch=0;
};

int main() {
    Shape t{};
    assert(Pr135::Target(t));
    for (unsigned bs=32; bs<=1024; bs*=2) {
        t.bs=bs;
        unsigned old=(bs+255)/256*256;
        unsigned words=Pr135::RouteWords(t,old);
        assert(words==(bs<=256?512:old));
        auto layout=MakeAiv1ResidentUbLayout(5120,64,6,words,6,5280,2);
        assert(layout.valid && layout.end<=256*1024);
        assert(layout.dispatchCopyBase>=layout.routeIndicesBase+512*4);
        for (unsigned depth=3;depth<=4;++depth) {
            unsigned stored=0, high=0;
            for(unsigned issued=0;issued<bs;++issued) {
                while(issued-stored>Pr135::Keep(depth,depth)) ++stored;
                for(unsigned j=stored;j<issued;++j) assert(j%depth!=issued%depth);
                unsigned live=issued-stored+1;
                if(live>high) high=live;
            }
            assert(high==depth);
        }
    }
    assert(Pr135::Keep(4,2)==1);
    t.bs=64; t.moeExpertPerRank=7;
    assert(!Pr135::Target(t) && Pr135::RouteWords(t,256)==256);
    t.moeExpertPerRank=6; t.variableTokenCounts=1;
    assert(!Pr135::Target(t));
    assert(!Pr135::OnePanel(0) && Pr135::OnePanel(1) && Pr135::OnePanel(256) && !Pr135::OnePanel(257));
    for(unsigned first=0;first<32;++first) {
        unsigned counts[32]={},cursor=first;
        for(unsigned expert=0;expert<6;++expert) {
            assert(Pr135::DownOrigin(false,expert,first,cursor)==cursor);
            cursor=Pr135::DownOrigin(true,expert,first,cursor);
            unsigned owners=0;
            for(unsigned core=0;core<32;++core) {
                if((core+32-cursor)%32<20) { ++counts[(core+32-first)%32]; ++owners; }
            }
            assert(owners==20);
            cursor=(cursor+20)%32;
        }
        for(unsigned lane=0;lane<32;++lane) assert(counts[lane]==(lane<4?5U:lane<20?4U:3U));
    }
    for(unsigned mask=0;mask<32;++mask) {
        assert(Pr135::YieldToActivation(mask&1,mask&2,mask&4,mask&8,mask&16)==(mask==11));
    }
}
