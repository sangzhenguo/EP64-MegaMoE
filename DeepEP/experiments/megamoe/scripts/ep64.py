"""Run paired EP64 experiments from one controller. See ../EP64_TEST.md."""

import argparse
import csv
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import signal
import statistics
import sys
import uuid

import batch_launch
import ep64_history
import ep64_regression as regression
from ep64_variants import EXPERIMENTS, GROUPS, P0, VARIANTS, trial_variants

ROOT = Path(__file__).resolve().parents[3]
SUITES = {
    "smoke": "upstream,full",
    "small": "full,no_inline,no_wave,no_prefix,no_early_issue,keep2,keep3,keep_max",
    "compute": "full,no_origins,no_bias,no_reverse,no_split,no_reuse,no_native_b,act64,no_defer_store,no_flag_group",
    "transport": "full,no_udma,no_batch,early_quiet,no_dense,no_first_tile",
    "shared": "full,serial_route,aiv_writeback,no_reuse,no_native_b,no_defer_store,no_flag_group",
    "new": "full,early_reduce,first_expert,cast4,cast8",
    "pipeline": "full,tag32,wave2,wave3,wave2_tag",
    "pr135": ",".join(trial_variants("pr135")),
    "tails": "full,tail_control,tail192",
    "submit": "full,no_batch,early_quiet,batch2,batch3",
    "power": "full,power_v1",
    "power_search": "full,power_v1,power_compact,power_reuse,power_batch2",
    "all": ",".join(VARIANTS),
    **{name: ",".join(group) for name, group in GROUPS.items()},
}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def quantiles(samples):
    values = sorted(samples)

    def percentile(p):
        pos = (len(values) - 1) * p
        i = int(pos)
        return values[i] + (pos - i) * (values[math.ceil(pos)] - values[i])

    return [percentile(p) for p in (0.5, 0.95, 0.99)]


def timings(samples):
    """Recompute max over ranks for each individual launch, never over rank means."""
    if len(samples) != 64:
        raise ValueError("Missing rank samples")
    for data in samples:
        if [block["timer"] for block in data] != [False, True, True, False]:
            raise ValueError("Unexpected timer phases")
        for block in data:
            xs = block["duration_us"]
            if len(xs) != 30 or any(not math.isfinite(x) or x <= 0 for x in xs):
                raise ValueError("Expected 30 finite positive times per phase")
    phases = [[max(times) for times in zip(*(data[i]["duration_us"] for data in samples))] for i in range(4)]
    p50, p95, p99 = quantiles(phases[0] + phases[3])
    on = statistics.median(phases[1] + phases[2])
    return dict(
        p50_us=p50,
        p95_us=p95,
        p99_us=p99,
        off_drift_us=statistics.median(phases[3]) - statistics.median(phases[0]),
        timer1_p50_us=on,
        timer_cost_pct=100 * (on / p50 - 1),
        first_off_15th_us=sorted(phases[0])[14],
        last_off_15th_us=sorted(phases[3])[14],
    )


def read_case(run, bs):
    launch = load(run / "launch.json")
    stamp = load(run / "ep64_build.json")
    artifact = load(run / "artifacts.json")
    status = load(run / "success.json")
    if (
        status != {"run_id": run.name, "prepared_only": False}
        or launch["run_id"] != run.name
        or stamp["variant"] != launch["ep64_variant"]
        or stamp["commit"] != artifact["commit"]
        or len(launch["hosts"]) != 8
    ):
        raise ValueError(f"Run identity mismatch: {run}")
    config = launch["config"]
    case = run / f"bs_{bs}/rank_0/bs_{bs}"
    probe = load(case / "ep64_probe.json")
    if (
        sorted(r["rank"] for r in probe) != list(range(64))
        or len({r["transport"] for r in probe}) != 1
        or any(r["bs"] != bs or r["variant"] != stamp["variant"] for r in probe)
    ):
        raise ValueError(f"Missing or inconsistent path diagnostics: {case}")
    row = dict(
        variant=stamp["variant"],
        experts=config["model"]["num_experts"],
        bs=bs,
        routing=launch["routing"],
        input=launch["input"],
        transport=probe[0]["transport"],
        batching_cores=sum(p["batching_cores"] for p in probe),
        early_tokens=sum(p["early_tokens"] for p in probe),
        first_expert_rows=sum(p["first_expert_rows"] for p in probe),
        commit=stamp["commit"],
        wheel_sha256=artifact["wheel_sha256"],
        run=run.name,
    )
    if stamp["variant"].startswith("tag32_"):
        hits = sum(p["pr135_hit"] for p in probe)
        eligible = sum(p["pr135_eligible"] for p in probe)
        row.update(pr135_hit_ranks=hits, pr135_eligible_ranks=eligible,
                   pr135_status="CONTROL" if not eligible else "NO_HIT" if not hits else
                   "ACTIVE" if hits == eligible else "PARTIAL")
        for field in ("retained_indices", "balanced_groups", "activation_yields", "pull_peak",
                      "regular_experts","direct_rows","generic_lookups","prefix_reads","slot_rows",
                      "write_requests","merged_rows","multi_writes","early_owners","k6_cores","half_cores"):
            if field in probe[0]:
                row[field] = (max if field=="pull_peak" else sum)(p[field] for p in probe)
    if "remote_rows" in probe[0]:
        for field in ("remote_rows", "batched_rows", "submissions", "tail_experts"):
            row[field] = sum(p[field] for p in probe)
        if "write_requests" in row:
            row["bytes_per_write"] = row["remote_rows"] * 10240 / max(1,row["write_requests"])
            row["merged_pct"] = 100 * row["merged_rows"] / max(1,row["remote_rows"])
        if "regular_experts" in row:
            row["regular_pct"] = 100 * row["regular_experts"] / row["experts"]
        fields = ["wave_groups", "packed_route"]
        if "route_words" in probe[0]:
            fields.extend(["route_words", "reuse_indices", "batch_min"])
        for field in fields:
            values = {p[field] for p in probe}
            if len(values) != 1:
                raise ValueError(f"Different {field} policies in {case}")
            row[field] = values.pop()
    if launch["mode"] == "accuracy":
        reports = sorted(load(case / "accuracy.json"), key=lambda x: x["rank"])
        if [r["rank"] for r in reports] != list(range(64)) or not all(
            r["passed"]
            and r["counts_equal"]
            and r["cumulative_counts_equal"]
            and r["finite"]
            and r["checked_token_count"] == bs
            for r in reports
        ):
            raise ValueError(f"Full check failed or incomplete: {case}")
        row.update(
            accuracy="PASS",
            max_mixed_error=max(r["max_mixed_error"] for r in reports),
            digest=hashlib.sha256("".join(r["output_sha256"] for r in reports).encode()).hexdigest(),
        )
    else:
        result = timings([load(run / f"bs_{bs}/rank_{rank}/bs_{bs}/timer_samples.json") for rank in range(64)])
        paired = load(case / "timer_pair.json")
        if (
            paired["backend"] != "mte_optimized"
            or paired["samples_per_mode"] != 60
            or paired["ranks"] != 64
            or not all(math.isclose(result[k], paired["timer0"][k]) for k in ("p50_us", "p95_us", "p99_us"))
        ):
            raise ValueError(f"Rank samples disagree with timer_pair.json: {case}")
        row.update(result)
        if (not launch.get("ep64_regression_config") and launch["input"] == "fp8"
                and stamp["variant"].startswith("tag32")):
            matches = [load(run / f"bs_{bs}/rank_{r}/bs_{bs}/match.json") for r in range(64)]
            if any(rec["rank"] != r or rec["bs"] != bs for r, rec in enumerate(matches)):
                raise ValueError(f"Wrong rank or size for tag32 input: {case}")
            row["input_digest"] = hashlib.sha256(json.dumps(matches, sort_keys=True).encode()).hexdigest()
            files = [run / f"bs_{bs}/rank_{r}/bs_{bs}/post_check.json" for r in range(64)]
            if stamp["variant"] in P0 or any(f.exists() for f in files):
                post = [load(f) for f in files]
                if any(x["rank"] != r or x["bs"] != bs or not x["exact"] for r,x in enumerate(post)):
                    raise ValueError("Missing or inconsistent per-rank BF16 checks")
                row["post_digest"] = hashlib.sha256("".join(x["output_sha256"] for x in post).encode()).hexdigest()
    return row


def read_runs(directory, jobs, policy=None, cache=None):
    rows, reference, accuracy = [], {}, {}
    configs, wheels = {}, {}
    signature = None
    for name in jobs:
        run = directory.parent / name
        launch = load(run / "launch.json")
        case = launch.get("ep64_regression_config") or "flash"
        stamp = load(run / "ep64_build.json")
        artifact = load(run / "artifacts.json")
        key = [launch["hosts"], launch["input"], stamp["commit"], artifact["cann"]]
        if signature is not None and signature != key:
            raise ValueError("Do not mix hardware, inputs, revisions or CANN in one report")
        signature = key
        pair = launch["config"], launch["routing"]
        if configs.setdefault(case, pair) != pair:
            raise ValueError(f"Shape, seed or routing changed in {case}")
        if case != "flash":
            if not policy or policy["configs"].get(case) != launch["config"] or launch["routing"] != "balanced":
                raise ValueError(f"Unplanned regression case: {case}")
            if launch["mode"] == "perf" and not launch["measure_timer"]:
                raise ValueError("Regression requires paired timing")
        variant = stamp["variant"]
        if wheels.setdefault(variant, artifact["wheel_sha256"]) != artifact["wheel_sha256"]:
            raise ValueError(f"No matching full accuracy wheel for {variant}")
        for bs in launch["config"]["bs_values"]:
            if cache is not None:
                if (name, bs) not in cache:
                    cache[name, bs] = read_case(run, bs)
                row = cache[name, bs].copy()
            else:
                row = read_case(run, bs)
            row["config"] = case
            identity = (case, variant, row["wheel_sha256"], bs)
            if "accuracy" in row:
                if identity in accuracy:
                    raise ValueError(f"Duplicate accuracy case: {case}, {variant}, {bs}")
                accuracy[identity] = row
                if variant == "tag32":
                    reference["tag32_digest", case, bs] = row["digest"]
                if variant == "full":
                    reference["digest", case, bs] = row["digest"]
            else:
                checked = accuracy.get(identity)
                if checked is None:
                    raise ValueError("No matching full accuracy run for this wheel and case")
                row.update(
                    accuracy=checked["accuracy"],
                    digest=checked["digest"],
                    max_mixed_error=checked["max_mixed_error"],
                    accuracy_run=checked["run"],
                )
                if row.get("post_digest",checked["digest"]) != checked["digest"]:
                    raise ValueError(f"Timed output changed from accuracy run: {variant}, BS{bs}")
                if variant in ("tag32", "tag32_pull3","tag32_batch2","tag32_layout"):
                    reference["timing", variant, case, bs] = row
                if variant in ("full", "power_v1"):
                    reference[variant, case, bs] = row["p50_us"]
            rows.append(row)
    for row in rows:
        case, bs = row["config"], row["bs"]
        if ("tag32_digest", case, bs) in reference:
            row["exact_vs_tag32"] = row["digest"] == reference["tag32_digest", case, bs]
        if "p50_us" in row and row["variant"].startswith("tag32"):
            controls = ["tag32"]
            if row["variant"]=="tag32_pull4":
                controls.append("tag32_pull3")
            if row["variant"] in ("tag32_k6","tag32_half","tag32_both"):
                controls.append("tag32_batch2")
            if row["variant"].startswith("tag32_pack"):
                controls.append("tag32_layout")
            for base in controls:
                ref = reference.get(("timing",base,case,bs))
                if ref:
                    if row.get("input_digest") != ref.get("input_digest"):
                        raise ValueError(f"Different inputs or rank placement: {base} vs {row['variant']} BS={bs}")
                    for metric in ("p50","p95","p99"):
                        if metric+"_us" not in row or metric+"_us" not in ref:
                            continue
                        delta = row[metric+"_us"] - ref[metric+"_us"]
                        row[f"{metric}_vs_{base}_us"] = delta
                        row[f"{metric}_vs_{base}_pct"] = 100 * delta / ref[metric+"_us"]
        if ("digest", case, bs) in reference:
            row["exact_vs_full"] = row["digest"] == reference["digest", case, bs]
        for baseline in ("full", "power_v1"):
            if "p50_us" in row and (baseline, case, bs) in reference:
                base = reference[baseline, case, bs]
                row[f"delta_vs_{baseline}_us"] = row["p50_us"] - base
                row[f"delta_vs_{baseline}_pct"] = 100 * (row["p50_us"] / base - 1)
    return rows


def write_trials(directory, trials):
    fields = ("variant", "bs", "pr135_status", "pr135_hit_ranks", "pr135_eligible_ranks",
              "retained_indices", "pull_peak", "balanced_groups", "activation_yields",
              "accuracy", "exact_vs_tag32", "p50_us", "p95_us", "p50_vs_tag32_us", "p50_vs_tag32_pct",
              "p95_vs_tag32_us", "p95_vs_tag32_pct", "p50_vs_tag32_pull3_us", "p50_vs_tag32_pull3_pct",
              "p95_vs_tag32_pull3_pct", "off_drift_us", "timer_cost_pct", "run", "commit", "wheel_sha256")
    fields += ("experts","routing","p99_us","p99_vs_tag32_pct","regular_experts","regular_pct","direct_rows",
               "generic_lookups","prefix_reads","slot_rows","write_requests","bytes_per_write","merged_rows",
               "merged_pct","multi_writes","early_owners","half_cores","k6_cores","remote_rows",
               "p50_vs_tag32_batch2_pct","p95_vs_tag32_batch2_pct","p50_vs_tag32_layout_pct","p95_vs_tag32_layout_pct")
    with (directory / "pr135.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(trials)
    if any(row["variant"] in P0 for row in trials):
        (directory / "p0.csv").write_bytes((directory / "pr135.csv").read_bytes())
        # Only publish a six-size score when all exact comparisons are present.
        groups = {}
        for row in trials:
            key = (row["variant"], row["experts"], row["routing"])
            groups.setdefault(key, []).append(row)
        aggregate = []
        for (name, experts, routing), records in groups.items():
            by_size = {r["bs"]:r for r in records}
            sizes = (32,64,128,256,512,1024)
            if not all(bs in by_size for bs in sizes):
                continue
            measured = [by_size[bs] for bs in sizes]
            if not all(r.get("accuracy") == "PASS" and r.get("exact_vs_tag32") is True and
                       r.get("input_digest") and "p99_vs_tag32_pct" in r for r in measured):
                continue
            entry = {"variant":name,"experts":experts,"routing":routing,
                     "active_sizes":[r["bs"] for r in measured if r["pr135_hit_ranks"]],
                     "worst_p50_regression_pct":max(r["p50_vs_tag32_pct"] for r in measured)}
            for q in ("p50","p95","p99"):
                entry[q+"_reduction_pct"] = 100*(1-statistics.geometric_mean(
                    1+r[q+"_vs_tag32_pct"]/100 for r in measured))
            aggregate.append(entry)
        (directory / "p0_summary.json").write_text(json.dumps(aggregate,indent=2,allow_nan=False))


def report(directory, *, final=True, cache=None):
    plan_file = directory / "regression_plan.json"
    policy = load(plan_file) if plan_file.is_file() else None
    if policy:
        # Never keep a stale PASS after an interrupted run or a failed recheck.
        (directory / "regression.json").write_text('{"status":"INCOMPLETE"}', encoding="utf-8")
    if final and (directory / "p0_summary.json").exists():
        ep64_history.write_atomic(directory / "p0_summary.json", "[]")
    if final and (directory / "power.json").exists():
        # A failed recheck must never leave a stale validated snapshot.
        ep64_history.write_atomic(directory / "power.json", '{"regression":"INCOMPLETE","rows":[]}')
        ep64_history.write_atomic(directory / "power.md", "INCOMPLETE\n")
    jobs = load(directory / "runs.json")
    rows = read_runs(directory, jobs, policy, cache)
    if rows:
        with (directory / "summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
            writer.writeheader()
            writer.writerows(rows)
        if final:
            for row in rows:
                if "p50_us" in row:
                    if "p50_vs_tag32_pct" in row:
                        print(f"{row['variant']:18s} {row['config']:24s} BS={row['bs']:5} "
                              f"P50={row['p50_us']:.3f}us vs_tag32={row['p50_vs_tag32_pct']:+.2f}% "
                              f"P95_vs_tag32={row['p95_vs_tag32_pct']:+.2f}% "
                              f"exact={row['exact_vs_tag32']} path={row.get('pr135_status','BASE')}", flush=True)
                        continue
                    print(
                        f"{row['variant']:18s} {row['config']:24s} BS={row['bs']:5} P50={row['p50_us']:9.3f} "
                        f"P95={row['p95_us']:9.3f} delta_us={row.get('delta_vs_full_us', float('nan')):+.3f} "
                        f"exact={row.get('exact_vs_full', 'N/A')}"
                    )
        print("[CSV]", directory / "summary.csv", flush=True)
        trials = [row for row in rows if row["config"] == "flash" and row["variant"].startswith("tag32_")
                  and "p50_us" in row]
        if trials:
            write_trials(directory, trials)
    if final:
        status = "NOT_RUN"
        if policy:
            measurements = [r for r in rows if r["config"] != "flash" and "p50_us" in r]
            decision, details = regression.evaluate(policy, measurements)
            status = decision["status"]
        if any(r.get("exact_vs_tag32") is not True for r in rows if r["variant"] in P0
               and r["config"] == "flash"):
            raise RuntimeError("No bitwise-identical tag32 control for P0")
        if any(r.get("exact_vs_tag32") is False for r in rows if r["variant"].startswith("tag32_")
               and "p50_us" in r and r["config"] == "flash"):
            raise RuntimeError("Output differs from tag32. Inspect summary.csv before using timing results.")
        if jobs:
            ep64_history.record_suite(directory, rows, load(directory.parent / jobs[0] / "launch.json"), status)
        if policy:
            regression.save(directory, decision, details)
        else:
            print("[REGRESSION] NOT RUN (no regression plan)")
    return rows


def previous_wheels(suite):
    # Reuse packages, not timing or accuracy rows. The remote launcher also
    # verifies the embedded variant and exact commit before installation.
    wheels = {}
    for name in load(suite / "runs.json"):
        run = suite.parent / name
        stamp = load(run / "ep64_build.json")
        artifact = load(run / "artifacts.json")
        if load(run / "success.json")["run_id"] != name or artifact["commit"] != stamp["commit"]:
            raise ValueError(f"Invalid build record in {run}")
        item = artifact["wheel"], artifact["wheel_sha256"]
        if wheels.setdefault(stamp["variant"], item) != item:
            raise ValueError(f"Inconsistent wheels in {suite}")
    return wheels


def run_suite(args, variants, directory, policy):
    completed, cache = [], {}
    reusable = previous_wheels(args.reuse_suite.resolve()) if args.reuse_suite else {}
    for variant in variants:
        wheel = None
        if variant in reusable:
            wheel, expected = reusable[variant]
            with Path(wheel).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                    raise ValueError(f"Wheel changed: {wheel}")
        cases = [] if args.regression_only else ["flash"]
        if policy:
            cases.extend(policy["configs"])
        for case in cases:
            common = [
                "--shared-code",
                str(ROOT),
                "--hosts-file",
                str(args.hosts_file),
                "--ep64-variant",
                variant,
                "--input",
                args.input,
                "--timeout",
                str(args.timeout),
            ]
            if case == "flash":
                common += ["--ep64-experts", str(args.experts), "--bs-values", args.bs, "--routing", args.routing]
            else:
                common += ["--ep64-regression-config", case, "--routing", "balanced"]
            if args.plan:
                common += ["--plan"]
            for mode in ["accuracy"] if args.accuracy_only else ["accuracy", "perf"]:
                flags = ["--mode", mode]
                if mode == "perf":
                    flags += ["--measure-timer"]
                if wheel:
                    flags += ["--wheel", wheel]
                if mode == "accuracy" or not args.trace or case != "flash":
                    flags += ["--no-timer"]
                print(
                    "[EP64]",
                    variant,
                    case,
                    mode,
                    "reuse wheel" if wheel else "build" if not args.plan else "plan",
                    flush=True,
                )
                run = batch_launch.main(common + flags)
                if args.plan:
                    continue
                wheel = load(run / "artifacts.json")["wheel"]
                completed.append(run.name)
                (directory / "runs.json").write_text(json.dumps(completed, indent=2), encoding="utf-8")
                report(directory, final=False, cache=cache)
    if not args.plan:
        return report(directory)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Recompute a suite summary from the original files")
    parser.add_argument("--hosts-file", type=Path)
    parser.add_argument("--reuse-suite", type=Path, help="Reuse same-commit wheels from a previous flash_* directory")
    parser.add_argument("--suite", choices=SUITES, default="smoke")
    parser.add_argument("--variants", help="Comma-separated override, e.g. full,no_udma,no_batch")
    parser.add_argument("--experts", type=int, choices=(384, 448), default=384)
    parser.add_argument("--bs", help="Comma-separated sizes. Power profiles default to 32,64,128,256,512,1024.")
    parser.add_argument("--input", choices=("fp8", "bf16"), default="fp8")
    parser.add_argument("--routing", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument("--plan", action="store_true")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--accuracy-only", action="store_true", help="Flash accuracy only, no performance verdict")
    scope.add_argument("--flash-only", action="store_true", help="Quick experiment, no regression verdict")
    scope.add_argument("--regression-only", action="store_true", help="Only the packaged performance cases")
    parser.add_argument(
        "--regression-limit",
        type=float,
        default=5.0,
        metavar="PCT",
        help="P50 slowdown threshold in percent (P95 uses twice this value)",
    )
    parser.add_argument("--trace", action="store_true", help="Also export traces on ranks 0-7")
    parser.add_argument("--timeout", type=int, default=7200)
    args = parser.parse_args(argv)
    if args.report:
        return report(args.report.resolve())
    variants = (args.variants or SUITES[args.suite]).split(",")
    if any(v in P0 for v in variants) and args.input != "fp8":
        parser.error("P0 comparisons use FP8 input")
    if any(v in P0 for v in variants) and "tag32" not in variants:
        parser.error("Include a matched tag32 control with P0 variants")
    if not args.hosts_file or len(set(variants)) != len(variants) or set(variants) - EXPERIMENTS.keys():
        parser.error("Supply --hosts-file and distinct names from " + ", ".join(EXPERIMENTS))
    if args.bs is None:
        extended = any(v.startswith(("power_", "tag32_")) for v in variants)
        args.bs = "32,64,128,256,512,1024" if extended else "32,512"
    if any(not 1 <= int(s) <= 1025 for s in args.bs.split(",")):
        parser.error("Use 1..1024 or 1025 as a fallback check")
    directory = ROOT / "benchmark-runs" / f"flash_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
    policy = None
    if not args.accuracy_only and not args.flash_only:
        if not any(v != "upstream" for v in variants):
            parser.error("Select a candidate for regression or use --flash-only")
        variants = list(dict.fromkeys(["upstream", *variants]))
        policy = regression.plan(variants, args.regression_limit)
        print("[REGRESSION PLAN]", json.dumps(policy, indent=2), flush=True)
    else:
        print("[REGRESSION] NOT RUN: Flash-only selection", flush=True)
    if not args.plan:
        directory.mkdir(parents=True)
        print("[SUITE]", directory, flush=True)
        if policy:
            (directory / "regression_plan.json").write_text(json.dumps(policy, indent=2), encoding="utf-8")
            (directory / "regression.json").write_text('{"status":"INCOMPLETE"}', encoding="utf-8")
    return run_suite(args, variants, directory, policy)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, batch_launch.interrupt)
    try:
        main()
    except (Exception, KeyboardInterrupt) as error:
        print(f"[ERROR] {type(error).__name__}: {error}", file=sys.stderr)
        sys.exit(1)
