"""Keep unprofiled device-event timing separate from hardware counters and internal clocks."""

import csv
import json
import math
from contextlib import nullcontext
from statistics import median

DETAIL_ROUNDS = 5


def time_calls(call, timer, torch, group, device, align, *, warmup=10, rounds=30):
    """Place events after cache flush and synchronization. timer=None is strictly off."""
    phases = (False, True, True, False) if timer is not None else (False, False)
    pairs = iter(
        [
            (torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True))
            for _ in range(len(phases) * rounds)
        ]
    )
    taken = []

    def timed(t):
        start, end = next(pairs)
        start.record()
        call(t)
        end.record()
        taken.append((start, end))

    # Use the same alignment closure and device collective sequence in each phase.
    invoke = align(timed, torch, group, device)
    prime = align(call, torch, group, device)
    for enabled in phases:
        t = timer if enabled else None
        for _ in range(warmup):
            prime(t)
        for _ in range(rounds):
            invoke(t)
    torch.npu.synchronize()
    values = [float(a.elapsed_time(b)) * 1000 for a, b in taken]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("invalid NPU event interval")
    return [
        {"timer": enabled, "duration_us": values[i * rounds : (i + 1) * rounds]}
        for i, enabled in enumerate(phases)
    ]


def hardware_pass(profiler, torch, aligned, directory, selected):
    """All ranks run the same kernel sequence. Only selected ranks enable counters."""
    aligned(None)
    torch.npu.synchronize()
    context = nullcontext()
    if selected:
        context = profiler.profile(
            activities=[profiler.ProfilerActivity.NPU],
            on_trace_ready=profiler.tensorboard_trace_handler(str(directory)),
            experimental_config=profiler._ExperimentalConfig(
                profiler_level=profiler.ProfilerLevel.Level1,
                aic_metrics=profiler.AiCMetrics.PipeUtilization,
                export_type=profiler.ExportType.Text,
            ),
        )
    with context:
        for _ in range(DETAIL_ROUNDS):
            aligned(None)
        torch.npu.synchronize()


def save_benchmark(out, run, engine, rank, bs, revision, api_hash, blocks):
    if len(blocks) != 2 or any(
        b["timer"] or len(b["duration_us"]) != 30 for b in blocks
    ):
        raise ValueError("expected two timer-off windows")
    with (out / f"timing_{rank}.csv").open("x", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "source",
                "engine",
                "rank",
                "bs",
                "revision",
                "api_hash",
                "round",
                "duration_us",
            ]
        )
        for i, value in enumerate(blocks[0]["duration_us"] + blocks[1]["duration_us"]):
            writer.writerow([run.name, engine, rank, bs, revision, api_hash, i, value])


def benchmark_report(run, bs, out):
    from paired import POD_REV

    ep_rev = json.loads((run / "ep64_build.json").read_text())["commit"]
    launch = run / "launch.json"
    variant = (
        json.loads(launch.read_text())["ep64_variant"] if launch.exists() else "tag32"
    )
    rows = []
    for engine, revision in [("ep", ep_rev), ("pod", POD_REV)]:
        per_rank = []
        builds = set()
        for rank in range(64):
            with (out / engine / f"timing_{rank}.csv").open(
                encoding="utf8", newline=""
            ) as stream:
                items = list(csv.DictReader(stream))
            if len(items) != 60:
                raise ValueError(f"{engine} rank {rank}: expected 60 samples")
            values = []
            for i, r in enumerate(items):
                v = float(r["duration_us"])
                if (
                    r["source"] != run.name
                    or r["engine"] != engine
                    or int(r["bs"]) != bs
                    or int(r["rank"]) != rank
                    or int(r["round"]) != i
                    or r["revision"] != revision
                    or not r["api_hash"]
                    or not math.isfinite(v)
                    or v <= 0
                ):
                    raise ValueError(f"invalid {engine} rank {rank} round {i}")
                values.append(v)
                builds.add(r["api_hash"])
            per_rank.append(values)
        if len(builds) != 1:
            raise ValueError("mixed package builds")
        maxima = [max(t) for t in zip(*per_rank)]
        ordered = sorted(maxima)

        def quantile(p):
            x = p * (len(ordered) - 1)
            a = int(x)
            return ordered[a] + (x - a) * (ordered[math.ceil(x)] - ordered[a])

        rows.append(
            {
                "engine": engine,
                "revision": revision,
                "bs": bs,
                "variant": variant,
                "clock": "NPU Event",
                "rounds": len(maxima),
                "p50_us": median(maxima),
                "p95_us": quantile(0.95),
                "p99_us": quantile(0.99),
                "first_off_us": median(maxima[:30]),
                "last_off_us": median(maxima[30:]),
                "gap_us": "",
                "gap_pct": "",
            }
        )
    rows[0]["gap_us"] = rows[0]["p50_us"] - rows[1]["p50_us"]
    rows[0]["gap_pct"] = 100 * rows[0]["gap_us"] / rows[1]["p50_us"]
    report = out / "report"
    report.mkdir(exist_ok=False)
    with (report / "performance.csv").open(
        "x", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    return rows
