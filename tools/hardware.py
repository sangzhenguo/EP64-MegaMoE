"""Offline Level1 extraction. Never equate counter timestamps with the separate tile launch."""

import csv
import json
import math
import re
import statistics
from pathlib import Path

from measurement import DETAIL_ROUNDS


def metric_key(header):
    # Preserve the original spelling and unit in reports. Normalize just for coverage checks.
    key = re.sub("[^a-z0-9]+", "_", header.lower()).strip("_")
    key = (
        key.replace("ai_vector_core_", "aiv_")
        .replace("ai_core_", "aic_")
        .replace("aicore_", "aic_")
    )
    return key


def metric_value(text):
    if text is None:
        return None
    try:
        value = float(text.strip().removesuffix("%"))
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def parse_rank(directory, engine, rank, bs):
    from deep_ep_experimental.megamoe.performance import read_kernel_samples

    samples = read_kernel_samples(directory, DETAIL_ROUNDS)
    byfile = {}
    for sample in samples:
        path = Path(sample["file"])
        if path not in byfile:
            with path.open(encoding="utf-8-sig", newline="") as f:
                byfile[path] = list(csv.DictReader(f))
    rows = []
    traces = []
    missing = []
    pid = rank * 2 + (2 if engine == "POD" else 1)
    traces.append(
        {
            "ph": "M",
            "name": "process_name",
            "pid": pid,
            "tid": 0,
            "args": {"name": f"{engine} rank {rank} / Level1 local zero"},
        }
    )
    for i, sample in enumerate(samples):
        path = Path(sample["file"])
        raw = {k.strip(): v for k, v in byfile[path][sample["row"] - 2].items() if k}
        metrics = {}
        seen = set()
        for name, text in raw.items():
            key = metric_key(name)
            value = metric_value(text)
            if value is None:
                continue
            if key.startswith(("aic_", "aiv_", "cube_", "vector_")):
                metrics[name] = value
                side = "aic" if key.startswith(("aic_", "cube_")) else "aiv"
                if re.search(r"(time|ratio|cycles|utilization)", key):
                    seen.add(side)
                if "ratio" in key or "utilization" in key:
                    seen.add(side + "_pipe")
        absent = sorted({"aic", "aiv", "aic_pipe", "aiv_pipe"} - seen)
        if absent:
            missing.append({"kernel": i, "absent": absent})
        rows.append(
            {
                "engine": engine,
                "rank": rank,
                "bs": bs,
                "kernel": i,
                "source": str(path.relative_to(directory)),
                "csv_row": sample["row"],
                "duration_us": sample["duration_us"],
                "missing": "|".join(absent),
                **{
                    k: v
                    for k, v in raw.items()
                    if metric_key(k).startswith(("aic_", "aiv_", "cube_", "vector_"))
                },
            }
        )
        traces.append(
            {
                "ph": "X",
                "name": sample["name"],
                "cat": "Level1 / PipeUtilization",
                "pid": pid,
                "tid": 1,
                "ts": sample["start_us"] - samples[0]["start_us"],
                "dur": sample["duration_us"],
                "args": {
                    **raw,
                    **{k: v for k, v in metrics.items() if "%" not in str(raw[k])},
                    "rank": rank,
                    "engine": engine,
                    "kernel": i,
                    "missing": "|".join(absent),
                },
            }
        )
    return rows, traces, missing


def device_coverage(stages, ranks, events):
    lookup = {(s["rank"], s["family"]): s for s in stages if s["engine"] == "DeepEP"}
    return [
        {
            "rank": r,
            "family": family,
            "status": "OBSERVED" if (r, family) in lookup else "NOT_OBSERVED",
            **lookup.get((r, family), {"events": 0}),
        }
        for r in ranks
        for family in events
    ]


def export_detail(out, ep, pod, ranks, bs, stages, events, write_csv, stats):
    coverage = device_coverage(stages, ranks, events)
    write_csv(out / "device_events.csv", coverage)
    missing = [
        {"rank": r["rank"], "family": r["family"]} for r in coverage if not r["events"]
    ]
    stats["unobserved_device_events"] = missing
    lines = [
        "\n## DeepEP 内部事件覆盖",
        "每个格子是该卡记录的事件次数。— 表示未观测到，可能未走此路径，也可能漏采。详见 device_events.csv。\n",
        "|事件|" + "|".join(f"卡 {r}" for r in ranks) + "|",
        "|---|" + "---:|" * len(ranks),
    ]
    counts = {(row["rank"], row["family"]): row["events"] for row in coverage}
    for family in events:
        lines.append(
            "|"
            + family
            + "|"
            + "|".join(str(counts[r, family] or "—") for r in ranks)
            + "|"
        )
    bad = []
    samples = []
    traces = []
    summaries = []
    variant = stats.get("variant", "tag32")
    for engine, folder in ((variant, ep), ("POD", pod)):
        for r in ranks:
            path = folder / f"hardware_{r}"
            try:
                rows, track, errors = parse_rank(path, engine, r, bs)
            except (ValueError, OSError, csv.Error, IndexError) as exc:
                bad.append({"engine": engine, "rank": r, "error": str(exc)})
                continue
            samples.extend(rows)
            traces.extend(track)
            if errors:
                bad.append({"engine": engine, "rank": r, "missing": errors})
            for key in dict.fromkeys(
                k
                for row in rows
                for k in row
                if metric_key(k).startswith(("aic_", "aiv_", "cube_", "vector_"))
            ):
                values = [
                    v for row in rows if (v := metric_value(row.get(key))) is not None
                ]
                if values:
                    unit = "%" if any("%" in str(row.get(key)) for row in rows) else ""
                    summaries.append(
                        {
                            "engine": engine,
                            "rank": r,
                            "bs": bs,
                            "metric": key,
                            "value_unit": unit,
                            "samples": len(values),
                            "median": statistics.median(values),
                            "min": min(values),
                            "max": max(values),
                        }
                    )
    stats["hardware_errors"] = bad
    stats["hardware_kernels"] = len(samples)
    if samples:
        write_csv(out / "hardware_kernels.csv", samples)
        (out / "hardware.json").write_text(
            json.dumps({"traceEvents": traces}, ensure_ascii=False), encoding="utf8"
        )
    if summaries:
        write_csv(out / "hardware_metrics.csv", summaries)
    lines += [
        "\n## Level1 硬件明细",
        f"共 {len(samples)} 条 MegaMoE 记录，{len(bad)} 组缺少完整的 AIC 或 AIV 指标。硬件采集和内部流水来自独立执行。",
        "下表为同卡重复采集的中位数。列名与单位沿用原始 CSV，— 表示无有效值。完整统计见 hardware_metrics.csv。",
        "",
    ]
    if bad:
        lines.append(
            "**硬件覆盖不完整**。先查看 coverage.json 中的 hardware_errors，再检查各卡 hardware_R 下的 kernel_details.csv 表头和采集日志。\n"
        )
    for r in ranks:
        keys = list(
            dict.fromkeys(
                (s["metric"], s["value_unit"])
                for s in summaries
                if s["rank"] == r
                and re.search("time|ratio|utilization", metric_key(s["metric"]))
            )
        )
        vals = {
            (s["metric"], s["value_unit"], s["engine"]): s["median"]
            for s in summaries
            if s["rank"] == r
        }
        if not keys:
            continue
        lines.extend([f"### 卡 {r}", f"|指标|{variant}|POD|", "|---|---:|---:|"])
        for name, unit in keys:
            cells = [
                f"{vals[name, unit, e]:.5g}{unit}" if (name, unit, e) in vals else "—"
                for e in (variant, "POD")
            ]
            lines.append("|" + name + "|" + "|".join(cells) + "|")
        lines.append("")
    return "\n".join(lines) + "\n"
