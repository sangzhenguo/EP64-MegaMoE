"""Packaged MegaMoE performance cases and the EP64 slowdown policy."""

import csv
import json
import math
from pathlib import Path

CONFIGS = Path(__file__).resolve().parents[1] / "python/deep_ep_experimental/megamoe/configs"
WORLD = 64


def inventory():
    """Keep original shapes. Explicitly list cases incompatible with the pinned EP64 runtime."""
    configs, excluded = {}, []
    for path in sorted(CONFIGS.glob("*.json")):
        config = json.loads(path.read_text(encoding="utf-8"))
        model = config["model"]
        experts = model["num_experts"]
        selected = []
        for bs in config["bs_values"]:
            # EP64 has no URMA fallback in plan_urma.cpp. Count only the FP8 input and
            # BF16 return rows, even before scales, alignment and control regions.
            minimum = bs * model["hidden"] * (1 + 2 * model["num_topk"])
            if experts % WORLD:
                reason = f"{experts} experts cannot be divided across {WORLD} ranks"
            elif minimum > 1 << 30:
                reason = f"SHMEM payload alone needs {minimum} bytes, over the 1 GiB limit"
            else:
                selected.append(bs)
                continue
            excluded.append(dict(config=path.stem, bs=bs, reason=reason))
        if selected:
            configs[path.stem] = dict(config, bs_values=selected)
    if not configs:
        raise ValueError("No compatible MegaMoE EP64 performance cases")
    return configs, excluded


def plan(variants, limit):
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Regression limit must be finite and positive")
    configs, excluded = inventory()
    return dict(variants=variants, configs=configs, excluded=excluded, limit_pct=limit)


def evaluate(policy, rows):
    """One vote per model/BS, even if both quantiles regress."""
    expected = {(case, bs) for case, config in policy["configs"].items() for bs in config["bs_values"]}
    variants = policy["variants"]
    limit = policy["limit_pct"]
    if not expected or "upstream" not in variants or len(set(variants)) != len(variants) or len(variants) < 2:
        raise ValueError("Regression requires upstream, at least one candidate and a nonempty case set")
    if not math.isfinite(limit) or limit <= 0:
        raise ValueError("Invalid slowdown limit")
    index = {}
    for row in rows:
        key = row["variant"], row["config"], row["bs"]
        if key in index or row["accuracy"] != "PASS":
            raise ValueError(f"Duplicate or unverified measurement: {key}")
        if not all(math.isfinite(row[k]) and row[k] > 0 for k in ("p50_us", "p95_us")):
            raise ValueError(f"Invalid timings: {key}")
        index[key] = row
    required = {(variant, *case) for variant in variants for case in expected}
    if required != index.keys():
        raise ValueError(f"Incomplete regression matrix, missing or unexpected: {sorted(required ^ index.keys())}")
    details, decisions = [], []
    for variant in variants:
        if variant == "upstream":
            continue
        # Never let an improvement on one shape hide a slowdown on another.
        baselines = ("upstream", "full", "tag32") if variant.startswith("tag32_") else ("upstream", "full")
        for baseline in baselines:
            if baseline == variant or baseline not in variants:
                continue
            hits = severe = 0
            for case, bs in sorted(expected):
                ref = index[baseline, case, bs]
                candidate = index[variant, case, bs]
                deltas = {}
                for metric in ("p50_us", "p95_us"):
                    deltas[metric] = 100 * (candidate[metric] - ref[metric]) / ref[metric]
                worst = max(deltas["p50_us"], deltas["p95_us"] / 2)
                hits += worst >= limit
                severe += worst >= limit * 2
                details.append(
                    dict(
                        variant=variant,
                        baseline=baseline,
                        config=case,
                        bs=bs,
                        ref_p50_us=ref["p50_us"],
                        p50_us=candidate["p50_us"],
                        p50_delta_pct=deltas["p50_us"],
                        ref_p95_us=ref["p95_us"],
                        p95_us=candidate["p95_us"],
                        p95_delta_pct=deltas["p95_us"],
                        status="SEVERE" if worst >= limit * 2 else "WARN" if worst >= limit else "OK",
                        exact_output=candidate["digest"] == ref["digest"],
                        reference_run=ref["run"],
                        candidate_run=candidate["run"],
                    )
                )
            failed = severe > 0 or hits >= 2
            decisions.append(
                dict(
                    variant=variant,
                    baseline=baseline,
                    cases=len(expected),
                    slow_cases=hits,
                    severe_cases=severe,
                    status="FAIL" if failed else "WARN" if hits else "PASS",
                )
            )
    status = max((item["status"] for item in decisions), key=("PASS", "WARN", "FAIL").index)
    return dict(status=status, comparisons=decisions, limit_pct=limit, excluded=policy["excluded"]), details


def save(directory, result, details):
    with (directory / "regression.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(details[0]))
        writer.writeheader()
        writer.writerows(details)
    (directory / "regression.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    for item in result["comparisons"]:
        print(
            f"[REGRESSION] {item['status']} {item['variant']} vs {item['baseline']} "
            f"slow={item['slow_cases']}/{item['cases']} severe={item['severe_cases']}"
        )
    print("[REGRESSION]", result["status"], directory / "regression.csv", flush=True)
    if result["status"] == "FAIL":
        raise RuntimeError("EP64 performance regression. Inspect regression.csv before accepting this optimization.")
