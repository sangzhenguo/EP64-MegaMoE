"""Compare only rank-local observations. Never subtract clocks from different chips."""

import json
import math
import statistics
from pathlib import Path

POD_REV = "d488218ad678a81497a6422849d03894a1886b1c"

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


def compare(ep, pod, bs):
    import numpy as np
    from deep_ep_experimental.megamoe.performance import summarize_timer_pair

    records = []
    reports = []
    for root, engine in [(ep, "tag32"), (pod, "POD")]:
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
            }
        )
    a, b = reports
    a["gap_us"] = a["p50_us"] - b["p50_us"]
    a["gap_pct"] = 100 * a["gap_us"] / b["p50_us"]
    a["p95_gap_us"] = a["p95_us"] - b["p95_us"]
    for rank in range(64):

        def read_output(root):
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
