"""Collect and compare the same Flash workload on installed DeepGEMM and DeepEP kernels."""

import argparse
import csv
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import statistics

import ep64


def reference_times(records, identities):
    if len(records) != 64 or len(identities) != 64:
        raise ValueError("Expected all 64 ranks")
    builds = set()
    for rank, (record, expected) in enumerate(zip(records, identities)):
        if record["identity"] != expected or expected["rank"] != rank:
            raise ValueError(f"Different model, payload, software or rank placement at rank {rank}")
        if record["engine"] not in ("deep_gemm", "deep_gemm_pod") or not record["revision"]:
            raise ValueError("Expected an explicit reference engine and revision")
        if not record["finite"] or not record["counts_equal"]:
            raise ValueError(f"Invalid DeepGEMM output at rank {rank}")
        builds.add((record["engine"], record["revision"], record["api_sha256"]))
        if len(record["samples_us"]) != 60 or any(not math.isfinite(t) or t <= 0 for t in record["samples_us"]):
            raise ValueError(f"Bad DeepGEMM samples at rank {rank}")
    if len(builds) != 1:
        raise ValueError("Mixed DeepGEMM builds")
    maxima = [max(xs) for xs in zip(*(r["samples_us"] for r in records))]
    return ep64.quantiles(maxima), builds.pop(), statistics.median(maxima[30:]) - statistics.median(maxima[:30])


def gaps(full, candidate, target):
    # Negative residual => faster than target. No closure ratio if full already matches/beats it.
    return dict(
        gap_us=candidate - target,
        gap_pct=100 * (candidate / target - 1),
        saved_vs_full_us=full - candidate,
        closed_pct=100 * (full - candidate) / (full - target) if full > target else "",
    )


def case_dir(run, bs, rank):
    return run / f"bs_{bs}/rank_{rank}/bs_{bs}"


def full_run(suite):
    runs = [suite.parent / name for name in ep64.load(suite / "runs.json")]
    selected = []
    for run in runs:
        launch = ep64.load(run / "launch.json")
        if (
            launch.get("ep64_variant") == "full"
            and not launch.get("ep64_regression_config")
            and launch["mode"] == "perf"
            and launch["input"] == "fp8"
            and launch["measure_timer"]
        ):
            selected.append((run, launch))
    if len(selected) != 1:
        raise ValueError("Need exactly one full Flash FP8 perf run, with paired timer")
    run, launch = selected[0]
    cfg = launch["config"]
    if (
        cfg["activation_clamp"] != 10
        or cfg["shared_weight_bits"] != 8
        or len(launch["hosts"]) != 8
        or ep64.load(run / "success.json")["run_id"] != run.name
    ):
        raise ValueError("Unsupported or incomplete Flash baseline")
    return run, launch


def collect(args):
    import numpy as np
    import torch
    import torch_npu
    import torch.distributed as dist
    from deep_ep_experimental.megamoe.benchmark import inputs
    from deep_ep_experimental.megamoe.reference import make_weights, quantize_input
    from deep_ep_experimental.megamoe.ep64_match import identity
    from deep_ep_experimental.megamoe.performance import measure_timer_pair

    suite = args.suite.resolve()
    run, launch = full_run(suite)
    cfg, bs = launch["config"], args.bs
    model = cfg["model"]
    if bs not in cfg["bs_values"] or not 1 <= bs <= 1024:
        raise ValueError("Select one measured full BS in 1..1024 per torchrun")
    if int(os.environ["WORLD_SIZE"]) != 64 or int(os.environ["LOCAL_WORLD_SIZE"]) != 8:
        raise ValueError("Requires eight nodes with eight ranks each")
    rank, local = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    torch.set_num_threads(1)
    torch.npu.set_device(local)
    ops = importlib.import_module(args.engine)
    api = importlib.import_module(args.engine + ".mega.inference")
    api_hash = hashlib.sha256(Path(api.__file__).read_bytes()).hexdigest()
    h, width, experts = model["hidden"], model["intermediate_hidden"], model["num_experts"]
    raw = make_weights(experts // 64, h, width, cfg["seed"] + rank)
    shared = make_weights(1, h, width, cfg["seed"] + 100000, weight_bits=8)
    x, ids, weights = inputs(cfg, rank, bs, launch["routing"], world=64)
    data, scales = quantize_input(x)
    signature = identity(torch, torch_npu, rank, model, launch["routing"], bs, raw, shared, data, scales, ids, weights)
    if ep64.load(case_dir(run, bs, rank) / "match.json") != signature:
        raise ValueError(f"Rank {rank}: input or environment differs from DeepEP full")
    out = args.target / f"bs_{bs}" / f"rank_{rank}"
    out.mkdir(parents=True, exist_ok=False)

    def convert(pair, is_shared):
        w, scale = pair
        if is_shared:
            w, scale = w[0], scale[0]
        # Same bits, with two adjacent E8M0 bytes reinterpreted as an int16.
        w = torch.from_numpy(w).npu().view(torch.float8_e4m3fn if is_shared else torch.int8)
        scale = torch.from_numpy(scale).npu().view(torch.int16).squeeze(-1)
        return w, scale

    dist.init_process_group("hccl")
    group = dist.group.WORLD
    buf = ops.SymmBuffer(group, num_max_tokens_per_rank=bs, **model)
    try:
        w = ops.transform_weights_for_mega_moe(*(convert(pair, False) for pair in raw))
        sw = ops.transform_weights_for_mega_moe(*(convert(pair, True) for pair in shared))
        buf.x[:bs].copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
        buf.x_sf[:bs].copy_(torch.from_numpy(scales).npu().view(torch.int16))
        buf.topk_idx[:bs].copy_(torch.from_numpy(ids).npu())
        buf.topk_weights[:bs].copy_(torch.from_numpy(weights).npu())
        y = torch.empty((bs, h), dtype=torch.bfloat16, device="npu")

        def forward(_timer=None, *, stats=None):
            ops.fp8_fp4_mega_moe(
                y,
                *w,
                buf,
                shared_l1_weights=sw[0],
                shared_l2_weights=sw[1],
                activation_clamp=10.0,
                low_latency=True,
                cumulative_local_expert_recv_stats=stats,
            )

        expected = torch.from_numpy(np.bincount(ids.ravel(), minlength=experts).astype(np.int32)).npu()
        dist.all_reduce(expected, group=group)
        stats = torch.zeros(experts // 64, dtype=torch.int32, device="npu")
        forward(stats=stats)
        if not torch.equal(stats, expected.chunk(64)[rank]) or not torch.isfinite(y).all().item():
            raise ValueError("Invalid counts or nonfinite output")
        for _ in range(cfg["warmup"]):
            forward()
        torch.npu.synchronize()
        dist.barrier()
        blocks = measure_timer_pair(forward, y, torch, group, out / "profiler", reference_off=True)
        if not torch.isfinite(y).all().item():
            raise ValueError("Nonfinite DeepGEMM output after profiling")
        samples = blocks[0]["duration_us"] + blocks[-1]["duration_us"]
        result = dict(
            identity=signature,
            engine=args.engine,
            revision=args.revision,
            api_sha256=api_hash,
            counts_equal=True,
            finite=True,
            samples_us=samples,
        )
        (out / "reference.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        dist.barrier()
    finally:
        buf.destroy()
        dist.destroy_process_group()


def compare(args):
    suite = args.suite.resolve()
    _, launch = full_run(suite)
    rows = ep64.report(suite)
    rows = [r for r in rows if r["config"] == "flash" and "p50_us" in r]
    results = []
    build = None
    for bs in launch["config"]["bs_values"]:
        if args.bs is not None and bs != args.bs:
            continue
        records = [ep64.load(args.target / f"bs_{bs}/rank_{rank}/reference.json") for rank in range(64)]
        cases = [r for r in rows if r["bs"] == bs]
        full = next(r["p50_us"] for r in cases if r["variant"] == "full")
        for row in cases:
            ids = [ep64.load(case_dir(suite.parent / row["run"], bs, rank) / "match.json") for rank in range(64)]
            (p50, p95, p99), package, drift = reference_times(records, ids)
            if build is not None and build != package:
                raise ValueError("Mixed target builds across BS")
            build = package
            results.append(
                dict(
                    **row,
                    engine=package[0],
                    revision=package[1],
                    api_sha256=package[2],
                    dg_p50_us=p50,
                    dg_p95_us=p95,
                    dg_p99_us=p99,
                    dg_off_drift_us=drift,
                    p95_gap_us=row["p95_us"] - p95,
                    **gaps(full, row["p50_us"], p50),
                )
            )
    if not results:
        raise ValueError("No matching Flash measurements")
    path = suite / ("gap_" + build[0] + (f"_bs{args.bs}" if args.bs else "") + ".csv")
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in results for k in row)))
        writer.writeheader()
        writer.writerows(results)
    for r in results:
        print(f"{r['variant']:16} BS={r['bs']:4} gap={r['gap_us']:+.3f}us P95 gap={r['p95_gap_us']:+.3f}us")
    print("[GAP]", path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    for action in ("collect", "compare"):
        cmd = commands.add_parser(action)
        cmd.add_argument("--suite", type=Path, required=True, help="DeepEP flash_* suite directory")
        cmd.add_argument("--target", type=Path, required=True, help="Shared DeepGEMM reference directory")
        cmd.add_argument("--bs", type=int, required=action == "collect")
        if action == "collect":
            cmd.add_argument("--engine", choices=("deep_gemm", "deep_gemm_pod"), required=True)
            cmd.add_argument("--revision", required=True, help="Revision of the installed target package")
    args = parser.parse_args()
    (collect if args.mode == "collect" else compare)(args)


if __name__ == "__main__":
    main()
