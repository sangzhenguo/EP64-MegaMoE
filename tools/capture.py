"""torchrun: collect a separate paired trace from the tag32-run input fingerprints.
Run ep and pod as separate jobs with matching --run, --bs, --ranks. Never modifies a checkout.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--engine", choices=("ep", "pod"), required=True)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--bs", type=int, required=True)
    cli.add_argument("--ranks", required=True)
    cli.add_argument("--capture", choices=("detail", "benchmark"), default="detail")
    args = cli.parse_args()
    from importlib.resources import files

    import numpy as np
    import torch
    import torch.distributed as dist
    import torch_npu
    from deep_ep_experimental.megamoe.benchmark import inputs
    from deep_ep_experimental.megamoe.ep64_match import identity
    from deep_ep_experimental.megamoe.performance import (
        aligned_forward,
    )
    from deep_ep_experimental.megamoe.reference import make_weights, quantize_input
    from deep_ep_experimental.megamoe.timer import parse_rank_list
    from measurement import DETAIL_ROUNDS, hardware_pass, save_benchmark, time_calls
    from paired import POD_REV, check_pod_files

    def load(p):
        return json.loads(p.read_text(encoding="utf-8"))

    run = args.run
    launch = load(run / "launch.json")
    cfg = launch["config"]
    m, bs = cfg["model"], args.bs
    if (
        launch["mode"] != "perf"
        or launch["input"] != "fp8"
        or not (
            launch["ep64_variant"] == "tag32"
            or launch["ep64_variant"].startswith("tag32_")
        )
        or launch.get("ep64_regression_config")
        or cfg.get("activation_clamp") != 10
        or cfg.get("shared_weight_bits") != 8
        or m["num_shared_experts"] != 1
        or bs not in cfg["bs_values"]
        or bs not in (32, 64, 128, 256, 512, 1024)
        or not launch.get("measure_timer")
        or (m["hidden"], m["intermediate_hidden"], m["num_experts"], m["num_topk"])
        not in ((5120, 2304, 384, 6), (5120, 2304, 448, 6))
        or launch["routing"] != "balanced"
        or int(os.environ["WORLD_SIZE"]) != 64
        or int(os.environ["LOCAL_WORLD_SIZE"]) != 8
    ):
        raise ValueError(
            "Expected 8x8 tag32 FP8 Flash run (1 shared FP8 expert, clamp 10)"
        )
    rank, lid = int(os.environ["RANK"]), int(os.environ["LOCAL_RANK"])
    detail = args.capture == "detail"
    ranks = parse_rank_list(args.ranks, 64) if detail else []
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    # Reserve unique rank artifacts before any device work.
    (out / f"started_{rank}").open("x").close()
    torch.set_num_threads(1)
    torch.npu.set_device(lid)
    h, i, e = m["hidden"], m["intermediate_hidden"], m["num_experts"]
    raw = make_weights(e // 64, h, i, cfg["seed"] + rank)
    shared = make_weights(1, h, i, cfg["seed"] + 100000, weight_bits=8)
    x, ids, weights = inputs(cfg, rank, bs, launch["routing"], world=64)
    data, scale = quantize_input(x)
    signature = identity(
        torch,
        torch_npu,
        rank,
        m,
        launch["routing"],
        bs,
        raw,
        shared,
        data,
        scale,
        ids,
        weights,
    )
    if signature != load(run / f"bs_{bs}/rank_{rank}/bs_{bs}/match.json"):
        raise ValueError(
            f"rank {rank}: different node, software, placement, input or weights"
        )
    is_ep = args.engine == "ep"
    store = None
    if is_ep:
        import deep_ep_experimental.megamoe as ops

        stamp = load(files(ops).joinpath("configs", "_ep64_build.json"))
        if (
            stamp != load(run / "ep64_build.json")
            or not {"-DEP64_ROUTE_TAG", "-DEP64_PAIR_TRACE=1"}.issubset(stamp["flags"])
            or load(files("deep_ep").joinpath("_build_info.json"))
            != load(run / "artifacts.json")["build"]
        ):
            raise ValueError(
                f"Install the matching {launch['ep64_variant']} wheel recorded in artifacts.json"
            )
        store = ops.StoreGroup.from_env()
        revision = stamp["commit"]
        api_hash = hashlib.sha256(
            files(ops).joinpath("api.py").read_bytes()
        ).hexdigest()
        buf = ops.SymmBuffer(store, num_max_tokens_per_rank=bs, ranks_per_node=8, **m)
    else:
        import deep_gemm_pod as ops
        from deep_gemm_pod.mega import inference
        from deep_gemm_pod.mega import timer as dg_timer

        revision = POD_REV
        check_pod_files(Path(ops.__file__).parent)
        api_hash = hashlib.sha256(Path(inference.__file__).read_bytes()).hexdigest()
        if dg_timer.TIMER_PROTOCOL_VERSION != 11:
            raise ValueError("Expected DeepGEMM-POD timer v11")
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    if not is_ep:
        buf = ops.SymmBuffer(group, num_max_tokens_per_rank=bs, **m)

    def transform(pairs, shared_weight):
        def pair(w, sf):
            if not is_ep and shared_weight:
                w, sf = w[0], sf[0]
            a = torch.from_numpy(w).npu()
            if shared_weight:
                a = a.view(torch.float8_e4m3fn)
            elif not is_ep:
                a = a.view(torch.int8)
            s = torch.from_numpy(sf).npu()
            return a, s.view(torch.float8_e8m0fnu) if is_ep else s.view(
                torch.int16
            ).squeeze(-1)

        return ops.transform_weights_for_mega_moe(
            *(pair(*p) for p in pairs),
            **({"shared": True} if shared_weight and is_ep else {}),
        )

    routed = transform(raw, False)
    sw = transform(shared, True)
    buf.x[:bs].copy_(torch.from_numpy(data).npu().view(torch.float8_e4m3fn))
    buf.x_sf[:bs].copy_(
        torch.from_numpy(scale)
        .npu()
        .view(torch.float8_e8m0fnu if is_ep else torch.int16)
    )
    buf.topk_idx[:bs].copy_(torch.from_numpy(ids).npu())
    buf.topk_weights[:bs].copy_(torch.from_numpy(weights).npu())
    if is_ep:
        buf.validate_inputs(bs, x=None)
        buf.prepare(bs)
    y = torch.empty((bs, h), dtype=torch.bfloat16, device="npu")

    def call(timer=None, stats=None):
        ops.fp8_fp4_mega_moe(
            y,
            *routed,
            buf,
            shared_l1_weights=sw[0],
            shared_l2_weights=sw[1],
            activation_clamp=10.0,
            timer=timer,
            cumulative_local_expert_recv_stats=stats,
            **({} if is_ep else {"low_latency": True}),
        )

    expected = torch.from_numpy(
        np.bincount(ids.ravel(), minlength=e).astype(np.int32)
    ).npu()
    dist.all_reduce(expected)
    stats = torch.zeros(e // 64, dtype=torch.int32, device="npu")
    timer = None
    if detail:
        timer = (
            buf.allocate_timer(bs=bs) if is_ep else dg_timer.allocate_timer(y.device)
        )
    for t in (None, timer) if detail else (None,):
        stats.zero_()
        call(t, stats)
        if not torch.equal(stats, expected.chunk(64)[rank]):
            raise RuntimeError(f"expert counts differ at rank {rank}")
    for _ in range(10):
        call()
    baseline = y.clone()
    samples = time_calls(call, timer, torch, group, y.device, aligned_forward)
    if not torch.isfinite(y).all().item():
        raise ValueError("invalid timer-off output")
    if is_ep and buf.last_launched_backend != "mte_optimized":
        raise ValueError("wrong DeepEP backend")
    if not detail:
        save_benchmark(out, run, args.engine, rank, bs, revision, api_hash, samples)
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
        if store is not None:
            store.close()
        return

    aligned = aligned_forward(call, torch, group, y.device)
    hardware_pass(
        torch_npu.profiler, torch, aligned, out / f"hardware_{rank}", rank in ranks
    )
    dist.barrier()
    torch.testing.assert_close(y, baseline, rtol=0.02, atol=0.01)
    # Warm up the actual trace specialization and clear any stale timer slots.
    aligned(timer)
    torch.npu.synchronize()
    timer.zero_()
    dist.barrier()
    aligned(timer)
    torch.npu.synchronize()
    if not torch.isfinite(y).all().item():
        raise ValueError("non-finite output")
    torch.testing.assert_close(y, baseline, rtol=0.02, atol=0.01)
    if is_ep and buf.last_launched_backend != "mte_optimized":
        raise ValueError("wrong DeepEP backend")
    # Keep correctness and path verification outside the profiled calls.
    np.save(out / f"output_{rank}.npy", baseline.cpu().view(torch.int16).numpy())
    diagnostic = None
    if is_ep:
        from deep_ep_experimental.megamoe.ep64_probe import decode
        from deep_ep_experimental.megamoe.timer.w4a8 import protocol as P

        start = 2 * (len(P.FIXED_NAMES) + len(P.DYNAMIC_NAMES) * P.MAX_DYNAMIC_ITER)
        counters = timer.reshape(-1)[: P.N_TIMING_COUNTER].view(
            P.N_CORE_COUNT, P.COUNTERS_PER_CORE
        )
        diagnostic = decode(
            counters[:, start : start + 12].contiguous().cpu().tolist(),
            launch["ep64_variant"],
            bs,
        )
    if rank in ranks:
        values = timer.cpu().numpy().astype("<i8", copy=False).reshape(-1)
        if is_ep:
            values.tofile(out / f"rank_{rank}_npu_time.bin")
        else:
            import gzip

            with gzip.open(
                out / f"rank{rank:04d}_timer.bin.gz", "wb", compresslevel=1
            ) as stream:
                stream.write(memoryview(values).cast("B"))
            dg_timer.export_trace(values, out, rank=rank)
    report = {
        "variant": launch["ep64_variant"],
        "samples": samples,
        "clock": "NPU Event",
        "hardware_rounds": DETAIL_ROUNDS if rank in ranks else 0,
        "diagnostic": diagnostic,
        "identity": signature,
        "engine": args.engine,
        "source": run.name,
        "requested": ranks,
        "revision": revision,
        "api_hash": api_hash,
        "off_on_bitwise": torch.equal(y, baseline),
        "finite": True,
        "counts_equal": True,
    }
    (out / f"capture_{rank}.json").write_text(json.dumps(report, indent=2))
    dist.barrier()
    buf.destroy()
    dist.destroy_process_group()
    if store is not None:
        store.close()


if __name__ == "__main__":
    main()
