"""Rank-local EP64 Flash timelines. No cross-device clock subtraction."""

import argparse
import csv
import json
import math
import mmap
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# Use the pure Python protocol from the checkout or the installed wheel.
for root in (Path(__file__).resolve().parents[1] / "DeepEP", Path.cwd()):
    if (root / "experiments/megamoe/python").exists():
        sys.path[:0] = [str(root / "experiments/megamoe/python"), str(root)]
        break
from deep_ep._timer import merge_intervals
from deep_ep_experimental.megamoe.timer import parse_rank_list
from deep_ep_experimental.megamoe.timer.w4a8 import protocol as P
from hardware import export_detail
from measurement import DETAIL_ROUNDS
from paired import POD_REV, align, check_ep_work, compare, paired_trace, summary_md

LANES = ("AIC", "AIV0", "AIV1")
RATE = 1000
# Only these milestones are aligned in the comparison. Submission != completion.
MILESTONES = {
    "first_gmm1": ("AIC_GMM1_ISSUE", "AIC_GMM1_ISSUE"),
    "first_gmm2": ("AIC_GMM2_ISSUE", "AIC_GMM2_ISSUE"),
    "last_gmm2_end": ("AIC_GMM2_ISSUE", "AIC_GMM2_ISSUE"),
    "kernel_span": ("KERNEL_TIMING", "KERNEL_TIMING"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=list(dict.fromkeys(k for row in rows for k in row))
        )
        w.writeheader()
        w.writerows(rows)


def slow_ranks(folder, bs):
    raw = []
    on = []
    for r in range(64):
        data = read(folder / f"rank_{r}/bs_{bs}/timer_samples.json")
        if [b["timer"] for b in data] != [False, True, True, False]:
            raise ValueError(f"rank {r}: expected off/on/on/off")
        for b in data:
            xs = b["duration_us"]
            if len(xs) != 30 or any(not math.isfinite(x) or x <= 0 for x in xs):
                raise ValueError(f"rank {r}: invalid paired samples")
        raw.append(data[0]["duration_us"] + data[3]["duration_us"])
        on.append(data[1]["duration_us"] + data[2]["duration_us"])
    counts = [0] * 64
    maxima = []
    for times in zip(*raw):
        peak = max(times)
        maxima.append(peak)
        for r, t in enumerate(times):
            counts[r] += int(t == peak)
    table = [
        {
            "rank": r,
            "node": r // 8,
            "slowest_rounds_including_ties": counts[r],
            "p50_us": statistics.median(v),
            "max_us": max(v),
        }
        for r, v in enumerate(raw)
    ]
    table.sort(key=lambda x: (-x["slowest_rounds_including_ties"], -x["p50_us"]))
    on_med = statistics.median(max(sample) for sample in zip(*on))
    off_med = statistics.median(maxima)
    return table, {
        "off_p50_us": off_med,
        "on_p50_us": on_med,
        "overhead_pct": 100 * (on_med / off_med - 1),
        "first_off_us": statistics.median(maxima[:30]),
        "last_off_us": statistics.median(maxima[30:]),
    }


def verify(run, bs, folder, ranks, engine):
    builds = set()
    changed = []
    clocks = set()
    variant = read(run / "launch.json")["ep64_variant"]
    for r in range(64):
        data = read(folder / f"capture_{r}.json")
        match = read(run / f"bs_{bs}/rank_{r}/bs_{bs}/match.json")
        if (
            data["identity"] != match
            or data.get("variant", "tag32") != variant
            or match["rank"] != r
            or match["bs"] != bs
            or data["source"] != run.name
            or data["engine"] != engine
            or not data["counts_equal"]
            or not data["finite"]
            or not set(ranks).issubset(data["requested"])
            or not data["api_hash"]
            or not data["revision"]
        ):
            raise ValueError(f"Non-matching capture {engine} rank {r}")
        clock = data.get("clock", "Level0")
        clocks.add(clock)
        if clock == "NPU Event" and data.get("hardware_rounds") != (
            DETAIL_ROUNDS if r in data["requested"] else 0
        ):
            raise ValueError(f"unexpected hardware rounds {engine} rank {r}")
        if not data["off_on_bitwise"]:
            changed.append(r)
        builds.add((data["revision"], data["api_hash"], tuple(data["requested"])))
    if (
        len(builds) != 1
        or len(clocks) != 1
        or not clocks.issubset({"NPU Event", "Level0"})
    ):
        raise ValueError(f"Mixed builds or captures in {folder}")
    revision, api_hash, _ = builds.pop()
    if engine == "pod" and revision != POD_REV:
        raise ValueError("Unexpected DeepGEMM-POD revision")
    if engine == "ep" and revision != read(run / "ep64_build.json")["commit"]:
        raise ValueError("Unexpected DeepEP revision")
    return {
        "revision": revision,
        "api_hash": api_hash,
        "not_bitwise_ranks": changed,
        "clock": clocks.pop(),
    }


def ep_events(path):
    if (
        sys.byteorder != "little"
        or P.CYCLE_TO_US != RATE
        or path.stat().st_size != P.TOTAL_BUFFER_SIZE * 8
    ):
        raise ValueError(f"Need EP64 pair v1 W4A8 little-endian binary layout: {path}")
    events = []
    with (
        path.open("rb") as stream,
        mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as mapped,
        memoryview(mapped).cast("q") as v,
    ):
        for c in range(P.N_CORE_COUNT):
            if (
                v[P.N_TIMING_COUNTER + (c + 1) * P.DYNAMIC_ITER_PER_CORE - 1]
                != P.PAIR_VERSION
            ):
                raise ValueError(f"lane {c}: missing or wrong pair trace version")
            group, sub = divmod(c, 3)
            slots = [(name, -1, i) for i, name in enumerate(P.FIXED_NAMES)]
            for j, name in enumerate(P.DYNAMIC_NAMES):
                n = v[P.N_TIMING_COUNTER + c * P.DYNAMIC_ITER_PER_CORE + j]
                if not 0 <= n <= P.MAX_DYNAMIC_ITER:
                    raise ValueError(f"rank buffer truncated: {c} {name} {n}")
                slots.extend(
                    (name, i, len(P.FIXED_NAMES) + j * P.MAX_DYNAMIC_ITER + i)
                    for i in range(n)
                )
            for family, index, slot in slots:
                pos = c * P.COUNTERS_PER_CORE + 2 * slot
                a, b = v[pos], v[pos + 1]
                if a == b == 0 and family != "KERNEL_TIMING":
                    # Fixed phases may be absent, and wait slots share tile indices.
                    if index >= 0 and (
                        family in P.DYNAMIC_NAMES[31:] or "WAIT" not in family
                    ):
                        raise ValueError(f"Unwritten event {family} {c} {index}")
                    continue
                wave = v[P.WAVE_ID_OFFSET + c * P.WAVE_ID_PER_CORE + slot]
                if wave < -1:
                    raise ValueError("Invalid wave id")
                tags = P.task_metadata(v, c, slot)
                tags.update(wave=wave, index=index)
                events.append((group, LANES[sub], family, a, b, tags))
    return events


def dg_events(folder, rank):
    stem = folder / f"rank{rank:04d}_timer"
    meta = read(stem.with_suffix(".json"))["metadata"]
    if meta["timer_protocol"] != 11 or meta["cycles_per_us"] != RATE:
        raise ValueError("Need DeepGEMM v11, 1000 cycles/us")
    events = []
    with stem.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as f:
        for x in csv.DictReader(f):
            if int(x["rank"]) != rank:
                raise ValueError("Wrong DeepGEMM rank")
            tags = {
                k: v
                for k, v in x.items()
                if k
                not in ("rank", "core", "lane", "family", "start_cycle", "end_cycle")
                and v
            }
            events.append(
                (
                    int(x["core"]),
                    x["lane"],
                    x["family"],
                    int(x["start_cycle"]),
                    int(x["end_cycle"]),
                    tags,
                )
            )
    if len(events) != meta["raw_event_count"]:
        raise ValueError("Truncated DeepGEMM CSV")
    return events


def summarize(events, rank, engine):
    kernel = {}
    index_seen = set()
    for core, lane, f, a, b, attrs in events:
        if (
            lane not in LANES
            or core not in range(32)
            or a <= 0
            or b < a
            or (f.startswith("AIC_") and lane != "AIC")
            or (f.startswith("AIV") and lane == "AIC")
        ):
            raise ValueError(f"Invalid event {core} {lane} {f} {a} {b}")
        key = core, lane, f, str(attrs.get("index", attrs.get("local_index", -1)))
        if key in index_seen:
            raise ValueError(f"Duplicate event {key}")
        index_seen.add(key)
        if f == "KERNEL_TIMING":
            if b <= a:
                raise ValueError("Empty kernel")
            kernel[core, lane] = (a, b)
    if len(kernel) != 96:
        raise ValueError(f"Expected 96 kernel intervals, got {len(kernel)}")
    start = min(x[0] for x in kernel.values())
    end = max(x[1] for x in kernel.values())
    summary = {"engine": engine, "rank": rank}
    byfamily = defaultdict(list)
    detail = []
    pid = 1 if engine == "DeepEP" else 2
    meta = lambda name, tid, label: {
        "ph": "M",
        "name": name,
        "pid": pid,
        "tid": tid,
        "args": {"name": label},
    }
    detail.append(meta("process_name", 0, f"{engine}  rank {rank} · local origin"))
    tracks = {}
    for core, lane, f, a, b, attrs in sorted(events, key=lambda item: item[3]):
        if not start <= a <= b <= end:
            raise ValueError(f"Event outside kernel envelope: {f}")
        byfamily[f].append((a, b, core, lane))
        # Keep overlapping task families on separate tracks. Split same-family overlaps too.
        label = f"{core:02d} {lane} / {f}"
        bucket = tracks.setdefault(label, [])
        for i, (tid, last) in enumerate(bucket):
            if a >= last:
                bucket[i] = (tid, b)
                break
        else:
            tid = len(detail) + 1
            detail.append(
                meta(
                    "thread_name",
                    tid,
                    label if not bucket else f"{label} [{len(bucket)}]",
                )
            )
            bucket.append((tid, b))
        detail.append(
            {
                "ph": "X",
                "name": f,
                "cat": lane,
                "pid": pid,
                "tid": tid,
                "ts": (a - start) / RATE,
                "dur": (b - a) / RATE,
                "args": dict(
                    **attrs,
                    rank=rank,
                    core_group=core,
                    lane_name=lane,
                    raw_begin=a,
                    raw_end=b,
                ),
            }
        )
    stages = []
    for f, spans in sorted(byfamily.items()):
        lanes = defaultdict(list)
        for a, b, c, l in spans:
            lanes[c, l].append((a, b))
        busy = {
            k: sum(b - a for a, b in merge_intervals(xs)) / RATE
            for k, xs in lanes.items()
        }
        slow = max(busy, key=busy.get)
        stages.append(
            {
                "engine": engine,
                "rank": rank,
                "family": f,
                "events": len(spans),
                "first_us": (min(a for a, *_ in spans) - start) / RATE,
                "last_us": (max(x[1] for x in spans) - start) / RATE,
                "max_lane_union_us": busy[slow],
                "max_lane": f"{slow[0]}-{slow[1]}",
            }
        )
    for key, names in MILESTONES.items():
        spans = byfamily.get(names[pid - 1])
        if spans:
            point = (
                max(x[1] for x in spans)
                if key in ("last_gmm2_end", "kernel_span")
                else min(x[0] for x in spans)
            )
            summary[key] = (point - start) / RATE
    if all(k in summary for k in MILESTONES):
        summary["gmm1_to_gmm2"] = summary["first_gmm2"] - summary["first_gmm1"]
        summary["gmm2_window"] = summary["last_gmm2_end"] - summary["first_gmm2"]
        summary["after_gmm2"] = summary["kernel_span"] - summary["last_gmm2_end"]
    return summary, stages, detail


def overview(results):
    """One row per instrumented kernel. Each uses its own local zero."""
    events = []
    for row in results:
        engine = row["engine"]
        if engine == "DeepEP_minus_POD":
            continue
        rank = row["rank"]
        tid = rank * 2 + (1 if engine == "DeepEP" else 2)
        events.append(
            {
                "ph": "M",
                "name": "thread_name",
                "pid": 1,
                "tid": tid,
                "args": {"name": f"rank {rank:02d} {engine} / local zero"},
            }
        )
        bounds = [
            ("first_gmm1", "Before GMM1 issue"),
            ("first_gmm2", "First GMM1 to first GMM2"),
            ("last_gmm2_end", "GMM2 issue window"),
            ("kernel_span", "After GMM2 issue"),
        ]
        if any(k not in row for k, _ in bounds):
            bounds = [("kernel_span", "Kernel / incomplete milestones")]
        start = 0
        for key, label in bounds:
            end = row[key]
            if end < start:
                raise ValueError(f"Inconsistent issue order for {engine} rank {rank}")
            events.append(
                {
                    "name": label,
                    "ph": "X",
                    "pid": 1,
                    "tid": tid,
                    "ts": start,
                    "dur": end - start,
                    "args": {
                        "engine": engine,
                        "rank": rank,
                        "from_us": start,
                        "to_us": end,
                    },
                }
            )
            start = end
    return {"traceEvents": events}


def main():
    cmd = argparse.ArgumentParser(description=__doc__)
    cmd.add_argument(
        "--run", type=Path, required=True, help="DeepEP ep64_* performance run"
    )
    cmd.add_argument("--bs", required=True, type=int)
    cmd.add_argument(
        "--ranks", help="Comma list or ranges e.g. 0,8,16-17, default: available bins"
    )
    cmd.add_argument(
        "--ep-dir", type=Path, help="Override directory of EP timer .bin files"
    )
    cmd.add_argument(
        "--dg-dir", type=Path, help="Directory of v11 rankXXXX_timer.csv and .json"
    )
    cmd.add_argument("--out", type=Path, required=True, help="Fresh output directory")
    args = cmd.parse_args()
    launch = read(args.run / "launch.json")
    if (
        launch["mode"] != "perf"
        or not (
            launch["ep64_variant"] == "tag32"
            or launch["ep64_variant"].startswith("tag32_")
        )
        or launch["input"] != "fp8"
        or not launch.get("measure_timer")
        or args.bs not in launch["config"]["bs_values"]
    ):
        raise ValueError("Need a tag32 FP8 paired performance run containing this BS")
    root = args.run / f"bs_{args.bs}"
    timer = args.ep_dir or root / f"bs_{args.bs}/timer"
    order, stats = slow_ranks(root, args.bs)
    available = sorted(
        r for r in range(64) if (timer / f"rank_{r}_npu_time.bin").is_file()
    )
    ranks = parse_rank_list(args.ranks, 64) if args.ranks else available
    if args.ep_dir and not args.ranks:
        requested = read(timer / "capture_0.json")["requested"]
        if sorted(requested) != available:
            raise ValueError(
                f"Unexpected DeepEP files. Requested {requested}, found {available}"
            )
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "slow_ranks.csv", order)
    stats.update(
        bs=args.bs,
        source=args.run.name,
        variant=launch["ep64_variant"],
        available=available,
        requested=ranks,
        untraced_ranks=sorted(set(range(64)) - set(ranks)),
        frequent_slowest_rank=order[0]["rank"],
        origin="independent per rank/engine earliest KERNEL_TIMING start; us; no clock sync",
        comparison="DeepEP only",
        slowest_rank_covered=order[0]["rank"] in ranks,
        status="INCOMPLETE",
    )
    audit = args.out / "coverage.json"
    audit.write_text(json.dumps(stats, indent=2))
    print("Most frequent slowest rank:", order[0], "Available traces:", available)
    if not ranks:
        if args.dg_dir:
            raise ValueError("No matching DeepEP raw trace")
        stats["status"] = "TIMING_ONLY"
        audit.write_text(json.dumps(stats, indent=2))
        print("No raw traces. Saved timer-off rank analysis only.")
        return
    if args.ep_dir:
        stats["ep"] = verify(args.run, args.bs, timer, ranks, "ep")
    if args.dg_dir:
        if not args.ep_dir:
            raise ValueError(
                "Use both --ep-dir and --dg-dir from capture.py for a matched comparison"
            )
        stats["pod"] = verify(args.run, args.bs, args.dg_dir, ranks, "pod")
        stats["comparison"] = (
            "Input and placement matched. Independent launches, instrumented milestones only."
        )
    if args.dg_dir:
        if stats["ep"]["clock"] != stats["pod"]["clock"]:
            raise ValueError("Mismatched device timing methods")
        perf, errors = compare(args.ep_dir, args.dg_dir, args.bs, stats["variant"])
        for item in perf:
            item["clock"] = stats["ep"]["clock"]
            item["variant"] = stats["variant"]
        write_csv(args.out / "performance.csv", perf)
        write_csv(args.out / "output_errors.csv", errors)
        stats["performance"] = perf
        stats["max_rank_relative_l2"] = max(e["relative_l2"] for e in errors)
    results, stages, aligned, overlay = [], [], [], []
    for rank in ranks:
        events = ep_events(timer / f"rank_{rank}_npu_time.bin")
        if args.ep_dir:
            probe = read(timer / f"capture_{rank}.json")["diagnostic"]
            stats.setdefault("work", []).append(
                check_ep_work(events, rank, args.bs, probe)
            )
        summary, rows, trace = summarize(events, rank, "DeepEP")
        stages.extend(rows)
        results.append(summary)
        aligned.extend(align(trace, "DeepEP", rank, args.bs))
        if args.dg_dir:
            dg, rows, extra = summarize(
                dg_events(args.dg_dir, rank), rank, "DeepGEMM-POD"
            )
            stages.extend(rows)
            aligned.extend(align(extra, "DeepGEMM-POD", rank, args.bs))
            trace.extend(extra)
            results.append(dg)
            results.append(
                dict(
                    engine="DeepEP_minus_POD",
                    rank=rank,
                    **{
                        k: round(summary[k] - dg[k], 5)
                        for k in summary.keys() & dg.keys()
                        if k not in ("rank", "engine")
                    },
                )
            )
        overlay.extend(paired_trace(trace, rank))
        (args.out / f"rank_{rank}_local.json").write_text(
            json.dumps({"traceEvents": trace}, ensure_ascii=False), encoding="utf-8"
        )
    write_csv(args.out / "milestones.csv", results)
    write_csv(args.out / "alignment.csv", aligned)
    (args.out / "aligned.json").write_text(
        json.dumps({"traceEvents": overlay}), encoding="utf-8"
    )
    missing = [r for r in aligned if r["status"] != "OBSERVED"]
    stats["missing_categories"] = missing
    (args.out / "overview.json").write_text(
        json.dumps(overview(results)), encoding="utf-8"
    )
    write_csv(args.out / "stages.csv", stages)
    stats["status"] = "PARTIAL_COVERAGE" if missing else "SELECTED_RANKS_DECODED"
    if args.dg_dir:
        details = export_detail(
            args.out,
            args.ep_dir,
            args.dg_dir,
            ranks,
            args.bs,
            stages,
            P.DYNAMIC_NAMES[31:43],
            write_csv,
            stats,
        )
        if stats["hardware_errors"] or stats["unobserved_device_events"]:
            stats["status"] = "PARTIAL_COVERAGE"
        (args.out / "SUMMARY.md").write_text(
            summary_md(stats, aligned) + details, encoding="utf8"
        )
    print("Missing event categories:", len(missing))
    for row in stats.get("performance", []):
        print(row)
    audit.write_text(json.dumps(stats, indent=2))
    print("Wrote", args.out)
    if stats.get("hardware_errors") and stats["ep"]["clock"] == "NPU Event":
        raise SystemExit(
            "Level1 AIC/AIV data incomplete. See coverage.json and SUMMARY.md; raw device traces preserved."
        )


if __name__ == "__main__":
    main()
