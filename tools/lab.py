"""Run from a shared checkout. prepare once, pair on each node, report once."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EP = HERE.parent / "DeepEP"
SCRIPTS = EP / "experiments/megamoe/scripts"
SIZES = (32, 64, 128, 256, 512, 1024)
sys.path.insert(0, str(SCRIPTS))
from ep64_variants import EXPERIMENTS, GROUPS, P0, PR135, trial_variants


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def select(suite, bs, variant="tag32"):
    selected = []
    for name in load(suite / "runs.json"):
        run = suite.parent / name
        launch = load(run / "launch.json")
        if (
            launch.get("ep64_variant") == variant
            and launch.get("mode") == "perf"
            and not launch.get("ep64_regression_config")
            and launch.get("measure_timer")
            and bs in launch["config"]["bs_values"]
        ):
            selected.append(run)
    if len(selected) != 1:
        raise ValueError(
            f"Need exactly one paired {variant} Flash perf run for this BS"
        )
    run = selected[0]
    if load(run / "success.json") != {"run_id": run.name, "prepared_only": False}:
        raise ValueError("Incomplete tag32 run")
    flags = load(run / "ep64_build.json")["flags"]
    if not {"-DEP64_PAIR_TRACE=1", "-DEP64_ROUTE_TAG"}.issubset(flags):
        raise ValueError("Use tag32 from this repository")
    wanted = {"-DEP64_" + item for item in EXPERIMENTS[variant].split() if item != "ROUTE_TAG"}
    if {
        flag
        for flag in flags
        if flag.startswith("-DEP64_")
        and flag not in {"-DEP64_PROBE=1", "-DEP64_PAIR_TRACE=1", "-DEP64_ROUTE_TAG"}
    } != wanted:
        raise ValueError("Candidate flags do not match the requested trial")
    import csv

    with (suite / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        valid = [
            r
            for r in csv.DictReader(f)
            if r["run"] == run.name
            and r["accuracy"] == "PASS"
            and int(r["bs"]) == bs
            and r["variant"] == variant
            and r["accuracy_run"]
        ]
    if len(valid) != 1:
        raise ValueError(f"Missing matching {variant} accuracy PASS")
    return run


def invoke(*args, **kwargs):
    command = [sys.executable, *map(str, args)]
    print("+", *command, flush=True)
    subprocess.run(command, check=True, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--hosts-file", type=Path, required=True)
    prep.add_argument(
        "--sizes", help="Default 128,512 for tag32, all six powers of two for PR135"
    )
    prep.add_argument("--plan", action="store_true")
    prep.add_argument("--regression", action="store_true")
    prep.add_argument("--experts", choices=(384, 448), default=384, type=int)
    prep.add_argument("--routing", choices=("balanced", "random", "skewed"), default="balanced")
    prep.add_argument("--reverse", action="store_true", help="reverse BS order, keeping the controls first")
    prep.add_argument(
        "--variant",
        choices=("tag32", *PR135, "pr135", *P0, *GROUPS),
        default="tag32",
        help="Run the tag32 control first. pr135 runs all isolated candidates.",
    )
    prep.add_argument(
        "--reuse-suite",
        type=Path,
        help="Reuse wheels from a same-commit suite, remeasure all cases",
    )
    for mode in ("inspect", "pair", "report", "run"):
        sub = commands.add_parser(mode)
        sub.add_argument("--suite", type=Path, required=True)
        sub.add_argument("--variant", choices=("tag32", *PR135, *P0), default="tag32")
        sub.add_argument("--bs", type=int, required=True, choices=SIZES)
        sub.add_argument("--pod-ref", choices=("d488218", "5b92e13"), default="d488218")
        sub.add_argument(
            "--dir",
            type=Path,
            required=True,
            help="new shared directory per BS and repetition",
        )
        if mode in ("pair", "run", "report"):
            sub.add_argument(
                "--capture",
                choices=("detail", "benchmark"),
                default="detail",
                help="detail records Level1 + device events; benchmark only writes timing CSV",
            )
        if mode in ("pair", "run"):
            if mode == "pair":
                sub.add_argument(
                    "--node-rank", type=int, choices=range(8), required=True
                )
            else:
                sub.add_argument("--hosts-file", type=Path, required=True)
                sub.add_argument("--plan", action="store_true")
            sub.add_argument(
                "--port", type=int, required=True, help="three unused consecutive ports"
            )
            sub.add_argument(
                "--ranks", default="auto", help="same list on every node, or auto"
            )
            sub.add_argument(
                "--order", choices=("ep-first", "pod-first"), default="ep-first"
            )
    args = parser.parse_args()
    if args.mode == "prepare":
        if args.sizes is None:
            args.sizes = "128,512" if args.variant == "tag32" else "32,64,128,256,512,1024"
        sizes = [int(s) for s in args.sizes.split(",")]
        allowed = range(1, 1026) if args.variant in P0 or args.variant in GROUPS else SIZES
        if not set(sizes).issubset(allowed) or len(set(sizes)) != len(sizes):
            parser.error("Use distinct BS values, 1..1025 for P0 or 32,64,128,256,512,1024 for other trials")
        invoke(
            SCRIPTS / "ep64.py",
            "--hosts-file",
            args.hosts_file.resolve(),
            "--variants",
            ",".join(trial_variants(args.variant)),
            *(["--reuse-suite", args.reuse_suite.resolve()] if args.reuse_suite else []),
            "--experts",
            str(args.experts),
            "--routing",
            args.routing,
            "--bs",
            ",".join(map(str, reversed(sizes) if args.reverse else sizes)),
            *([] if args.regression else ["--flash-only"]),
            *(["--plan"] if args.plan else []),
            cwd=EP,
        )
        return
    os.environ["EP64_POD_REF"] = args.pod_ref
    run = select(args.suite.resolve(), args.bs, args.variant)
    out = args.dir.resolve()
    common = ["--run", run, "--bs", args.bs]

    def report():
        if args.capture == "benchmark":
            from measurement import benchmark_report

            benchmark_report(run, args.bs, out)
        else:
            invoke(
                HERE / "review.py",
                *common,
                "--ep-dir",
                out / "ep",
                "--dg-dir",
                out / "pod",
                "--out",
                out / "report",
            )

    if args.mode == "run":
        # Rebuild the launch plan from the user's own host list and environment.
        import getpass
        import signal

        import batch_launch

        if not 1024 <= args.port <= 65533:
            parser.error("Invalid port range")
        plan = batch_launch.make_plan(
            batch_launch.parse_args(
                [
                    "--hosts-file",
                    str(args.hosts_file.resolve()),
                    "--shared-code",
                    str(EP),
                    "--ep64-variant",
                    args.variant,
                    "--mode",
                    "perf",
                    "--measure-timer",
                    "--master-port",
                    str(args.port),
                    "--shmem-port",
                    str(args.port + 2),
                ]
            )
        )
        if plan["hosts"] != load(run / "launch.json")["hosts"]:
            raise ValueError("Hosts or rank order changed")

        def node(rank):
            return [
                HERE / "lab.py",
                "pair",
                "--suite",
                args.suite.resolve(),
                "--variant",
                args.variant,
                "--bs",
                args.bs,
                "--dir",
                out,
                "--port",
                args.port,
                "--node-rank",
                rank,
                "--pod-ref",
                args.pod_ref,
                "--capture",
                args.capture,
                "--order",
                args.order,
                "--ranks",
                args.ranks,
            ]

        if args.plan:
            print(batch_launch.remote_script(plan, out, 0, "pair", args.bs, node(0)))
            return
        (out / "logs").mkdir(parents=True, exist_ok=False)
        password = None
        if plan["auth"] == "password":
            password = os.environ.get("SSHPASS") or getpass.getpass("SSH password: ")
        signal.signal(signal.SIGTERM, batch_launch.interrupt)
        batch_launch.run_stage(
            plan, out, "pair", bs=args.bs, password=password, node_argv=node
        )
        report()
    elif args.mode == "inspect":
        invoke(HERE / "review.py", *common, "--out", out / "initial")
    elif args.mode == "report":
        report()
    else:
        if not 1024 <= args.port <= 65533:
            parser.error("Invalid port range")
        ranks = args.ranks
        if ranks == "auto" and args.capture == "detail":
            # Use only off samples from the completed seed run, identically on all nodes.
            from review import slow_ranks

            rows, _ = slow_ranks(run / f"bs_{args.bs}", args.bs)
            ranks = ",".join(
                map(str, dict.fromkeys([rows[i]["rank"] for i in (0, 1, 31)] + [0, 8]))
            )
        hosts = load(run / "launch.json")["hosts"]
        if len(hosts) != 8 or len(set(hosts)) != 8:
            raise ValueError("Need original eight hosts")
        env = dict(
            os.environ,
            ASCEND_RT_VISIBLE_DEVICES="0,1,2,3,4,5,6,7",
            OMP_NUM_THREADS="1",
            DEEPEP_MEGAMOE_BACKEND="auto",
            DEEPEP_MEGAMOE_RESOURCE_MODE="dedicated",
            DEEPEP_SHMEM_ENDPOINT=f"tcp://{hosts[0]}:{args.port + 2}",
        )
        engines = ("ep", "pod") if args.order == "ep-first" else ("pod", "ep")
        for i, engine in enumerate(engines):
            invoke(
                "-m",
                "torch.distributed.run",
                "--nnodes",
                8,
                "--nproc-per-node",
                8,
                "--node-rank",
                args.node_rank,
                "--master-addr",
                hosts[0],
                "--master-port",
                args.port + i,
                "--max-restarts",
                0,
                HERE / "capture.py",
                *common,
                "--capture",
                args.capture,
                "--engine",
                engine,
                "--ranks",
                ranks,
                "--out",
                out / engine,
                env=env,
                cwd=tempfile.gettempdir(),
            )


if __name__ == "__main__":
    main()
