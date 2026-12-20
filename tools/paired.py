"""Compare only rank-local observations. Never subtract clocks from different chips."""

import hashlib
import json
import math
import os
import statistics
from pathlib import Path

POD_REFS = {
    "d488218": "d488218ad678a81497a6422849d03894a1886b1c",
    "5b92e13": "5b92e1354ea343784a65ec564bdd7ff173cd4ca8",
}
POD_REV = POD_REFS[os.environ.get("EP64_POD_REF", "d488218")]

# One precise observation per category. Extra context stays on separate tracks.
# In particular the tag32 sender quiet may be AFTER the local reduction.
PAIRS = {
    "metadata_ready": (
        "AIC_METADATA_WAIT",
        "AIC_METADATA_WAIT",
        "end",
        "matrix consumer observes expert metadata",
    ),
    "send": (
        "AIV_UDMA_SEND",
        "AIV_COMBINE_URMA_SEND",
        "start",
        "sender software window including preparation, different batch sizes",
    ),
    "send_completion": (
        "AIV_UDMA_QUIET",
        "AIV_COMBINE_CQE_WAIT",
        "end",
        "sender sees queue completion, not remote visibility",
    ),
    "gmm2_ready": (
        "AIV_GMM2_RESULT_WAIT",
        "AIV_COMBINE_WAIT",
        "end",
        "consumer observes routed second-layer stores, different work granularity",
    ),
    "reduce": (
        "AIV_REDUCE_ISSUE",
        "AIV_REDUCE_ISSUE",
        "start",
        "first observed weighted output work, not final drain",
    ),
}
CONTEXT = [
    "AIV_METADATA",
    "AIV_METADATA_WAIT",
    "AIC_GMM1_ISSUE",
    "AIV_GMM1_RESULT_WAIT",
    "AIC_GMM2_ISSUE",
    "AIV_UDMA_MARKER",
    "AIV_REMOTE_READY_WAIT",
    "AIV_FINAL_CROSS_RANK_WAIT",
    "AIV_FINAL_REDUCE_POLL",
    "AIV_COMBINE_MTE_PREFIX",
    "AIV_COMBINE_MTE_DRAIN",
    "AIV_SHARED_RESULT_WAIT",
    "AIV_REDUCE_DRAIN",
]


def check_pod_files(installed):
    if POD_REV == POD_REFS["5b92e13"]:
        manifest = json.loads(Path(__file__).with_name("pod_5b92e13.json").read_text())
        for rel, expected in manifest.items():
            data = (installed / rel).read_bytes()
            blob = b"blob " + str(len(data)).encode() + bytes(1) + data
            if hashlib.sha1(blob).hexdigest() != expected:
                raise ValueError(f"POD {POD_REV} source mismatch: {rel}")
        return
    source = Path(__file__).resolve().parents[1] / "DeepGEMM-POD/deep_gemm"
    for rel in (
        "mega/timer.py",
        "mega/inference.py",
        "include/deep_gemm/mega_moe.hpp",
        "include/deep_gemm/mega_moe_timer.hpp",
        "include/deep_gemm/mega_moe_timer_device.hpp",
    ):
        if (source / rel).read_bytes() != (installed / rel).read_bytes():
            raise ValueError(f"POD source mismatch: {rel}")


def align(trace, engine, rank, bs):
    idx = 0 if engine == "DeepEP" else 1
    for category, (ep, pod, point, meaning) in PAIRS.items():
        name = (ep, pod)[idx]
        xs = [e for e in trace if e["ph"] == "X" and e["name"] == name]
        stamps = [e["ts"] + (e["dur"] if point == "end" else 0) for e in xs]
        row = {
            "bs": bs,
            "rank": rank,
            "engine": engine,
            "category": category,
            "family": name,
            "status": "OBSERVED" if xs else "MISSING",
            "events": len(xs),
            "edge": point,
            "meaning": meaning,
            "first_us": "",
            "median_us": "",
            "last_us": "",
            "last_end_us": "",
        }
        if xs:
            row.update(
                first_us=min(stamps),
                median_us=statistics.median(stamps),
                last_us=max(stamps),
                last_end_us=max(e["ts"] + e["dur"] for e in xs),
            )
        yield row


def paired_trace(events, rank):
    from deep_ep._timer import merge_intervals

    # Collapse overlaps only for the overview. Per-lane records remain in rank_R_local.json.
    for eng, engine in enumerate(("DeepEP", "DeepGEMM-POD")):
        tracks = {}
        for ev in events:
            if ev["ph"] == "X" and ev["pid"] == eng + 1:
                tracks.setdefault(ev["name"], []).append(
                    (ev["ts"], ev["ts"] + ev["dur"])
                )
        if not tracks:
            continue
        pid = rank + 1
        if eng == 0:
            yield {
                "ph": "M",
                "name": "process_name",
                "pid": pid,
                "tid": 0,
                "args": {"name": f"rank {rank:02d} / independent starts"},
            }
        names = [(category, entry[eng]) for category, entry in PAIRS.items()] + [
            (f, f) for f in CONTEXT
        ]
        for i, (category, family) in enumerate(names):
            tid = pid * 100 + 2 * i + eng + 1
            intervals = tracks.get(family, [])
            if not intervals:
                continue
            label = f"{i + 1:02d} {category} / {engine}"
            yield {
                "ph": "M",
                "pid": pid,
                "tid": tid,
                "name": "thread_name",
                "args": {"name": label},
            }
            yield {
                "ph": "M",
                "pid": pid,
                "tid": tid,
                "name": "thread_sort_index",
                "args": {"sort_index": tid},
            }
            for a, b in merge_intervals(intervals):
                yield {
                    "ph": "X",
                    "pid": pid,
                    "tid": tid,
                    "name": family,
                    "ts": a,
                    "dur": b - a,
                    "args": {
                        "rank": rank,
                        "engine": engine,
                        "category": category,
                        "scope": "union over lanes, local us",
                    },
                }


def compare(ep, pod, bs, variant="tag32"):
    import numpy as np
    from deep_ep_experimental.megamoe.performance import summarize_timer_pair

    records = []
    reports = []
    for root, engine in [(ep, variant), (pod, "POD")]:
        data = [json.loads((root / f"capture_{r}.json").read_text()) for r in range(64)]
        if root == ep:
            for item in data:
                diag = item["diagnostic"]
                if diag["transport"] != "udma" or diag["packed_route"] != 1:
                    raise ValueError("tag32 or UDMA not active")
        samples = [item["samples"] for item in data]
        metrics = summarize_timer_pair(samples)
        if metrics["samples_per_mode"] != 60:
            raise ValueError("Expected 60 samples per mode")
        first, last = [
            statistics.median(
                max(t) for t in zip(*(r[i]["duration_us"] for r in samples))
            )
            for i in (0, 3)
        ]
        reports.append(
            {
                "bs": bs,
                "engine": engine,
                **metrics["timer0"],
                "on_p50_us": metrics["timer1"]["p50_us"],
                "overhead_pct": metrics["overhead_pct"],
                "first_off_us": first,
                "last_off_us": last,
                "off_drift_pct": 100 * (last - first) / metrics["timer0"]["p50_us"],
                "quality": "|".join(
                    filter(
                        None,
                        [
                            "OFF_DRIFT"
                            if abs(last - first) > 0.03 * metrics["timer0"]["p50_us"]
                            else "",
                            "TIMER_ANOMALY"
                            if abs(metrics["overhead_pct"]) > 20
                            else "",
                        ],
                    )
                )
                or "OK",
            }
        )
    a, b = reports
    a["gap_us"] = a["p50_us"] - b["p50_us"]
    a["gap_pct"] = 100 * a["gap_us"] / b["p50_us"]
    a["p95_gap_us"] = a["p95_us"] - b["p95_us"]
    for rank in range(64):

        def read_output(root, rank=rank):
            values = np.load(root / f"output_{rank}.npy", allow_pickle=False)
            if values.dtype != np.int16 or values.shape != (bs, 5120):
                raise ValueError(f"Bad rank {rank} BF16 output")
            return (values.view(np.uint16).astype(np.uint32) << 16).view(np.float32)

        y, z = read_output(ep), read_output(pod)
        diff = y.astype(np.float64) - z
        rel = float(
            np.linalg.norm(diff.ravel())
            / max(1e-12, np.linalg.norm(z.astype(np.float64).ravel()))
        )
        if not math.isfinite(rel):
            raise ValueError("nonfinite output")
        records.append(
            {
                "rank": rank,
                "relative_l2": rel,
                "max_abs": float(np.abs(diff).max()),
                "equal": bool(np.array_equal(y, z)),
            }
        )
    return reports, records


def summary_md(stats, aligned):
    variant = stats.get("variant", "tag32")
    a, b = stats["performance"]
    lines = [
        f"# EP64 · BS{stats['bs']} · {variant} 与 POD",
        f"\n计时方式为 {a['clock']}，请勿跨计时方式混合历史数据。",
        f"\n关闭打点后 {variant} 比 POD 的 P50 差 {a['gap_us']:+.3f} µs（{a['gap_pct']:+.2f}%），P95 差 {a['p95_gap_us']:+.3f} µs。正数表示 {variant} 用时更长。\n",
        "|实现|P50 µs|P95 µs|P99 µs|开启打点的 P50 变化|首段 / 末段 P50 µs|",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in (a, b):
        lines.append(
            f"|{row['engine']}|{row['p50_us']:.3f}|{row['p95_us']:.3f}|{row['p99_us']:.3f}|{row['overhead_pct']:+.2f}%|{row['first_off_us']:.3f} / {row['last_off_us']:.3f}|"
        )
    lines.extend(
        [
            f"\n同输入两套输出各卡最大相对 L2 误差为 {stats['max_rank_relative_l2']:.6g}。按 POD 输出向量长度归一化，另见 output_errors.csv。此数值不代替参考精度验证。",
            f"\n内部流水覆盖状态为 {stats['status']}，缺失 {len(stats['missing_categories'])} 项。\n",
            "## 单次打点观测 · 相对各自入口的时刻（µs）",
            f"每格依次为 {variant} / POD。发送和汇总看首次开始，计算和元数据看首次确认，通信完成看最后一次发送侧确认。缺失留为 —。发送端确认可能发生在本地汇总后。\n",
            "|卡号|元数据就绪|第二层结果可读|发送开始|发送侧完成|汇总开始|",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    index = {(x["rank"], x["category"], x["engine"]): x for x in aligned}
    for rank in stats["requested"]:
        cells = [str(rank)]
        for category in (
            "metadata_ready",
            "gmm2_ready",
            "send",
            "send_completion",
            "reduce",
        ):
            field = "last_us" if category == "send_completion" else "first_us"
            values = [
                index[rank, category, engine][field]
                for engine in ("DeepEP", "DeepGEMM-POD")
            ]
            cells.append(" / ".join("—" if x == "" else f"{x:.3f}" for x in values))
        lines.append("|" + "|".join(cells) + "|")
    lines.append(
        "\n打开 aligned.json 查相邻轨道，再到 rank_R_local.json 核实等待和重叠。两次独立运行的零点、批次及确认方式各自独立。请在关闭打点下复测收益。"
    )
    for row in (a, b):
        if row["quality"] != "OK":
            lines.append(
                f"\n请复查 {row['engine']} 的 {row['quality']}。两段计时漂移或打点开销过大时请先复采。"
            )
    return "\n".join(lines) + "\n"


def check_ep_work(events, rank, bs, probe):
    """Cross-check the transport probe and the fused output path on recorded ranks."""
    sends = [e for e in events if e[2] == "AIV_UDMA_SEND"]
    rows = sum(e[5]["row_count"] for e in sends)
    if any(e[5]["peer"] == rank for e in sends) or rows != probe["remote_rows"]:
        raise ValueError(
            f"rank {rank}: send coverage mismatch ({rows} vs {probe['remote_rows']})"
        )
    tokens = sorted(e[5]["token"] for e in events if e[2] == "AIV_REDUCE_ISSUE")
    if tokens and tokens != list(range(bs)):
        raise ValueError(f"rank {rank}: missing or duplicate reduced tokens")
    posted = {e[5]["peer"] for e in sends}
    drained = {e[5]["peer"] for e in events if e[2] == "AIV_UDMA_QUIET"}
    if drained and drained != posted:
        raise ValueError(f"rank {rank}: sender quiet peers differ from posted peers")
    return {
        "rank": rank,
        "remote_rows": rows,
        "destinations": len(posted),
        "reduced_tokens": len(tokens),
    }
