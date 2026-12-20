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


def load(path):
    return json.loads(path.read_text(encoding="utf8"))


def select(suite, bs):
    selected = []
    for name in load(suite / "runs.json"):
        run = suite.parent / name
        launch = load(run / "launch.json")
        if (
            launch.get("ep64_variant") == "tag32"
            and launch.get("mode") == "perf"
            and not launch.get("ep64_regression_config")
            and launch.get("measure_timer")
            and bs in launch["config"]["bs_values"]
        ):
            selected.append(run)
    if len(selected) != 1:
        raise ValueError("Need exactly one paired tag32 Flash perf run for this BS")
    run = selected[0]
    if load(run / "success.json") != {"run_id": run.name, "prepared_only": False}:
        raise ValueError("Incomplete tag32 run")
    flags = load(run / "ep64_build.json")["flags"]
    if not {"-DEP64_PAIR_TRACE=1", "-DEP64_ROUTE_TAG"}.issubset(flags):
        raise ValueError("Use tag32 from this repository")
    import csv

    with (suite / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        valid = [
            r
            for r in csv.DictReader(f)
            if r["run"] == run.name
            and r["accuracy"] == "PASS"
            and int(r["bs"]) == bs
            and r["variant"] == "tag32"
            and r["accuracy_run"]
        ]
    if len(valid) != 1:
        raise ValueError("Missing matching tag32 accuracy PASS")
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
    prep.add_argument("--sizes", default="128,512")
    prep.add_argument("--plan", action="store_true")
    prep.add_argument("--regression", action="store_true")
    for mode in ("inspect", "pair", "report", "run"):
        sub = commands.add_parser(mode)
        sub.add_argument("--suite", type=Path, required=True)
        sub.add_argument("--bs", type=int, required=True, choices=SIZES)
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
        sizes = [int(s) for s in args.sizes.split(",")]
        if not set(sizes).issubset(SIZES) or len(set(sizes)) != len(sizes):
            parser.error("Use distinct BS from 32,64,128,256,512,1024")
        invoke(
            SCRIPTS / "ep64.py",
            "--hosts-file",
            args.hosts_file.resolve(),
            "--variants",
            "tag32",
            "--bs",
            args.sizes,
            *([] if args.regression else ["--flash-only"]),
            *(["--plan"] if args.plan else []),
            cwd=EP,
        )
        return
    run = select(args.suite.resolve(), args.bs)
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

        sys.path.insert(0, str(SCRIPTS))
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
                    "tag32",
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
                "--bs",
                args.bs,
                "--dir",
                out,
                "--port",
                args.port,
                "--node-rank",
                rank,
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
