"""Offline verification of the EP64 tag32 P0 controls and address transforms."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import ep64  # noqa: E402
from ep64_variants import EXPERIMENTS, GROUPS, P0, VARIANTS, trial_variants  # noqa: E402
from deep_ep_experimental.megamoe.ep64_probe import decode  # noqa: E402


def test_optional_groups():
    assert not P0.keys() & VARIANTS.keys()
    assert set(ep64.SUITES["all"].split(",")) == VARIANTS.keys()
    assert len(GROUPS["p0"]) == len(set(GROUPS["p0"]))
    assert all(trial_variants(f"p0_{i}")[0] == "tag32" for i in range(1, 7))
    kernels = "\n".join(path.read_text(encoding="utf8") for path in (ROOT / "csrc/kernels").rglob("*.hpp"))
    for v, flags in P0.items():
        assert trial_variants(v)[0] == "tag32"
        assert "DUAL_NODE" not in flags
        for item in flags.split():
            assert "EP64_" + item.split("=")[0] in kernels
    assert EXPERIMENTS["tag32"] == "ROUTE_TAG"
    assert trial_variants("tag32_both") == ("tag32", "tag32_batch2", "tag32_both")
    assert trial_variants("tag32_pack4") == ("tag32", "tag32_layout", "tag32_pack4")


@pytest.mark.parametrize("experts", [384, 448])
@pytest.mark.parametrize("group", list(GROUPS))
def test_plan_is_local(tmp_path, experts, group, monkeypatch, capsys):
    hosts = tmp_path / "hosts.json"
    hosts.write_text(json.dumps({"hosts": [f"192.0.2.{i}" for i in range(1, 9)]}))
    monkeypatch.setenv("EP64_VENV", "/test/venv")
    monkeypatch.setenv("ASCEND_ENV", "/test/set_env.sh")
    monkeypatch.setattr(ep64.batch_launch, "run_stage", lambda *a, **kw: pytest.fail("unexpected SSH"))
    ep64.main(
        ["--hosts-file", str(hosts), "--suite", group, "--flash-only", "--experts", str(experts), "--plan"]
    )
    plan = capsys.readouterr().out
    for name in GROUPS[group]:
        assert plan.count(f'"ep64_variant": "{name}"') == 2


def test_wire_counters():
    rows = [[0] * 12 for _ in range(96)]
    for row in rows[2::3]:
        row[0], row[7], row[8], row[10], row[11] = 2, 4, 1, 8, 4
    rows[2][4] = 9
    rows[2][9] = 3 | (8 << 20) | (2 << 40)
    hit = decode(rows, "tag32_pack4", 256)
    assert hit["pr135_hit"] and (hit["write_requests"], hit["merged_rows"], hit["multi_writes"]) == (3, 8, 2)
    with pytest.raises(RuntimeError, match="ledger"):
        decode(rows, "tag32_pack2", 256)
    with pytest.raises(RuntimeError, match="control"):
        decode(rows, "tag32_pack4", 513)
    for row in rows[2::3]:
        row[2] = (6 << 32) + 384
        row[9] = 16 | (1 << 20) | (3 << 40)
    result = decode(rows, "tag32_lookup", 128)
    assert result["regular_experts"] == 6 and result["direct_rows"] == 512 and result["slot_rows"] == 96
    rows[2][2] = 0
    with pytest.raises(RuntimeError, match="disagreement"):
        decode(rows, "tag32_lookup", 128)


def test_device_policy_on_host(tmp_path):
    cxx = os.getenv("CXX") or shutil.which("c++") or shutil.which("clang++") or shutil.which("zig")
    if not cxx:
        pytest.skip("need C++17")
    zig = Path(cxx).stem == "zig"
    cmd = [cxx, "cc", "-nostdlib++"] if zig else [cxx]
    if zig:
        (tmp_path / "cstdint").write_text("#include <stdint.h>\n")
    src = tmp_path / "policy.cpp"
    src.write_text(r"""
#include "ep64_p0.hpp"
#include <assert.h>
using namespace MegaMoeOptimizedImpl;
struct Shape {
 unsigned epWorldSize=64,aicNum=32,blockAivNum=64,h=5120,hiddenDim=4608,topK=6,
 sharedExpertNum=1,moeExpertPerRank=6,variableTokenCounts=0,bs=128,topkWeightsPrefetch=0;
};
int main() {
 Shape t;
 unsigned seen[6144]={};
 for(unsigned local=6;local<=7;++local) {
   t.moeExpertPerRank=local;
   for (unsigned bs=1;bs<=1025;++bs){
     t.bs=bs;
     assert(P0::Target(t)==(bs<=1024));
     assert(P0::Packing(t)==(bs>=128&&bs<=512));
     if(bs>1024)continue;
     for(unsigned f=0;f<6*bs;++f) {
       unsigned dst=P0::Destination(t,f);
       assert(dst<6*bs && seen[dst]!=(local*2048+bs));
       seen[dst]=local*2048+bs;
       if(local==6 && bs%64==0 && f%6)
          assert(dst==P0::Destination(t,f-1)+bs/64);
     }
   }
 }
 // A send consists of a single expert / peer / completed-slice run.
 // Emulate each row by its original top-k ID. No duplicate or missed output.
 for(unsigned local=6;local<=7;++local)for(unsigned bs=128;bs<=512;bs+=32)
 for(unsigned pattern=0;pattern<3;++pattern)for(unsigned option=0;option<=4;option+=2){
    t.bs=bs;t.moeExpertPerRank=local;
    const unsigned count=bs*6,E=64*local;
    unsigned head[448]{},end[448]{},seq[3072]{},read[3072]{};
    auto id=[&](unsigned flat){
      if(pattern==0)return flat%E;
      if(pattern==1)return flat%6;
      return (flat*31+(flat/6)*23)%E;
    };
    for(unsigned f=0;f<count;++f)++end[id(f)];
    for(unsigned e=1;e<E;++e){end[e]+=end[e-1];head[e]=end[e-1];}
    for(unsigned f=0;f<count;++f)seq[head[id(f)]++]=f;
    unsigned r=0,writes=0;
    for(unsigned e=0;e<E;++e)while(r<end[e]){
       unsigned dst=P0::Destination(t,seq[r]);
       unsigned len=1;
       while(len<P0::PackLimit(option,bs) && r+len<end[e] &&
          (r+len)/256==r/256 && P0::Destination(t,seq[r+len])==dst+len) ++len;
       for(unsigned j=0;j<len;++j){assert(!read[dst+j]);read[dst+j]=seq[r+j]+1;}
       ++writes;r+=len;
    }
    for(unsigned f=0;f<count;++f)assert(read[P0::Destination(t,f)]==f+1);
    if(pattern==0 && bs==256 && local==6 && option==4) assert(writes==384);
    if(pattern==1)assert(writes==count);
 }
 t.bs=128;
 for(unsigned n=8;n<64;n*=2){t.epWorldSize=n;assert(!P0::Target(t));}
 t.epWorldSize=64;t.topkWeightsPrefetch=1;assert(!P0::Target(t));
 for(unsigned m=1;m<=7;++m){
    unsigned idx=0,first=0,diff=0,even=0,odd=0;
    for(unsigned p=0;p<64;++p){
      unsigned n=m<6?1U<<(m-1):((p%2)==(m-6));
      if(p==0)first=n;
      diff|=first^n;even|=n^(1-(p&1));odd|=n^(p&1);
      for(unsigned j=0;j<n;++j,++idx){
         assert(P0::Peer(m,idx)==p && P0::Ordinal(m,idx)==j);
      }
    }
    assert(P0::Classify(first,diff,even,odd)==m);
 }
 assert(!P0::Classify(0,0,1,1) && !P0::Classify(3,0,1,1) && !P0::Classify(1,1,1,1));
 for(unsigned p=0;p<64;++p)for(unsigned o=0;o<1024;++o){
    unsigned v=P0::Slot(p,o,1024-o);
    assert((v&63)==p && ((v>>6)&1023)==o && (v>>16)==1024-o);
 }
}
""")
    exe = tmp_path / ("policy.exe" if os.name == "nt" else "policy")
    subprocess.run(
        [
            *cmd,
            "-std=c++17",
            "-I",
            str(tmp_path),
            "-I",
            str(ROOT / "csrc/kernels/mega_moe/quantized/common"),
            str(src),
            "-o",
            str(exe),
        ],
        cwd=tmp_path,
        check=True,
    )
    subprocess.run([str(exe)], cwd=tmp_path, check=True, timeout=15)


def test_summary_requires_complete_matched_controls(tmp_path):
    rows = [
        dict(
            variant="tag32_source",
            bs=bs,
            experts=384,
            routing="balanced",
            accuracy="PASS",
            exact_vs_tag32=True,
            input_digest="same",
            pr135_hit_ranks=64,
            p50_vs_tag32_pct=-10,
            p95_vs_tag32_pct=1,
            p99_vs_tag32_pct=2,
        )
        for bs in (32, 64, 128, 256, 512, 1024)
    ]
    ep64.write_trials(tmp_path, rows)
    result = json.loads((tmp_path / "p0_summary.json").read_text())
    assert result[0]["p50_reduction_pct"] == pytest.approx(10)
    assert result[0]["p95_reduction_pct"] == pytest.approx(-1)
    for sample in (rows[:-1], [dict(rows[0], exact_vs_tag32=False), *rows[1:]]):
        ep64.write_trials(tmp_path, sample)
        assert json.loads((tmp_path / "p0_summary.json").read_text()) == []
