"""Power-of-two Flash ledger. Comparisons always use one suite, never a cross-run minimum."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile

SIZES = (32, 64, 128, 256, 512, 1024)
ROOT = Path(__file__).resolve().parents[3] / "benchmark-runs"


def write_atomic(path, text):
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        stream.write(text)
    Path(stream.name).replace(path)


def number(value):
    if value is None or value == "":
        return None
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"Non-finite measurement: {value}")
    return v


def normalize(rows):
    indexed = {}
    for row in rows:
        if row.get("config", "flash") != "flash" or row.get("p50_us") in ("", None):
            continue
        variant, bs = row["variant"], int(row["bs"])
        if bs not in SIZES:
            continue
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", variant) or (variant, bs) in indexed:
            raise ValueError(f"Invalid or duplicate result: {variant} BS{bs}")
        p50, p95 = number(row["p50_us"]), number(row.get("p95_us"))
        if p50 <= 0 or (p95 is not None and p95 < p50):
            raise ValueError(f"Invalid percentiles: {variant} BS{bs}")
        drift, cost = number(row.get("off_drift_us")), number(row.get("timer_cost_pct"))
        warnings = []
        if row.get("accuracy") != "PASS":
            warnings.append("ACCURACY_PENDING")
        if str(row.get("exact_vs_full", "")).lower() != "true":
            warnings.append("EXACT_MISMATCH" if str(row.get("exact_vs_full")).lower() == "false" else "EXACT_UNKNOWN")
        if p95 is None:
            warnings.append("NO_P95")
        if drift is None:
            warnings.append("DRIFT_UNKNOWN")
        elif abs(drift) > 0.03 * p50:
            warnings.append("OFF_DRIFT")
        if cost is None:
            warnings.append("TIMER_UNKNOWN")
        elif abs(cost) > 20:
            warnings.append("TIMER_ANOMALY")
        if row.get("quality") not in (None, "", "OK"):
            warnings.append("SOURCE_REVIEW")
        indexed[variant, bs] = dict(
            variant=variant,
            bs=bs,
            p50_us=p50,
            p95_us=p95,
            off_drift_us=drift,
            timer_cost_pct=cost,
            accuracy=row.get("accuracy", "UNKNOWN"),
            exact_vs_full=row.get("exact_vs_full", ""),
            wheel_sha256=row.get("wheel_sha256", ""),
            source_run=row.get("run", ""),
            quality="|".join(warnings) or "OK",
        )
    for (variant, bs), row in indexed.items():
        for base in ("full", "power_v1"):
            baseline = indexed.get((base, bs))
            row["delta_vs_" + base + "_pct"] = 100 * (row["p50_us"] / baseline["p50_us"] - 1) if baseline else None
            row[base + "_quality"] = baseline["quality"] if baseline else "MISSING"
    return list(indexed.values())


def display(snapshot):
    rows = snapshot["rows"]
    lines = [
        f"### {snapshot['label']} · {snapshot['revision'][:12]}",
        "",
        f"{snapshot['context']} · 回归 {snapshot['regression']} · {snapshot['source']}",
        "",
        "| 版本 | " + " | ".join(f"BS{bs}" for bs in SIZES) + " | 覆盖 |",
        "|---|" + "---:|" * (len(SIZES) + 1),
    ]
    for variant in dict.fromkeys(r["variant"] for r in rows):
        values = {r["bs"]: r for r in rows if r["variant"] == variant}
        cells = []
        for bs in SIZES:
            if bs not in values:
                cells.append("—")
                continue
            row = values[bs]
            delta = row["delta_vs_full_pct"]
            change = "" if delta is None or variant == "full" else f" ({delta:+.2f}%)"
            check = " †" if row["quality"] != "OK" or row["full_quality"] != "OK" else ""
            cells.append(f"{row['p50_us']:.3f}{change}{check}")
        lines.append(f"| `{variant}` | " + " | ".join(cells) + f" | {len(values)}/6 |")
    return "\n".join(lines)


LEGEND = (
    "每格为 64 卡每轮最慢耗时的中位数（微秒）。括号为相对本组 full 的变化，负值更快。"
    "缺测留空，不跨组补数据。† 表示精度、对照、计时或统计信息需复核。以原始 64 卡报告为准。"
)


def snapshot(folder, rows, *, context, revision, regression, source):
    records = normalize(rows)
    if not records:
        return None
    result = dict(
        label=folder.name, revision=revision, context=context, regression=regression, source=source, rows=records
    )
    write_atomic(folder / "power.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    write_atomic(folder / "power.md", "# EP64 主档性能\n\n" + LEGEND + "\n\n" + display(result) + "\n")
    return result


def record_suite(folder, rows, launch, regression):
    if not any("p50_us" in r and r["config"] == "flash" and r["bs"] in SIZES for r in rows):
        return
    model = launch["config"]["model"]
    context = f"E{model['num_experts']} · {launch['routing']} · {launch['input']}"
    result = snapshot(
        folder, rows, context=context, revision=rows[0]["commit"], regression=regression, source="套件实测"
    )
    if result:
        print("[POWER]", folder / "power.md", flush=True)


def archive_csv(root, path, label, revision, context):
    # A manual group is immutable, with no synthetic regression or accuracy pass.
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", label) or not re.fullmatch(r"[a-fA-F0-9]{7,40}", revision):
        raise ValueError("Use an alphanumeric label and a Git revision")
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not {"variant", "bs", "p50_us"} <= set(reader.fieldnames or []):
            raise ValueError("Expected variant,bs,p50_us")
        rows = list(reader)
    if not normalize(rows):
        raise ValueError("No power-of-two P50 measurements")
    for key in ("commit", "experts", "routing", "input", "seed", "suite", "series"):
        vals = {str(r.get(key)) for r in rows if r.get(key)}
        if len(vals) > 1 or (
            key == "commit" and any(not (v.startswith(revision) or revision.startswith(v)) for v in vals)
        ):
            raise ValueError(f"Do not mix {key} values")
    folder = root / ("manual_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_") + label)
    folder.mkdir()
    (folder / "source.csv").write_bytes(path.read_bytes())
    snapshot(
        folder,
        rows,
        context=context,
        revision=revision,
        regression="NOT_RUN",
        source="手工导入 " + hashlib.sha256(path.read_bytes()).hexdigest()[:12],
    )


def history(root):
    files = sorted(
        [*root.glob("flash_*/power.json"), *root.glob("manual_*/power.json")],
        key=lambda p: p.parent.name.split("_", 1)[1],
        reverse=True,
    )
    if not files:
        raise ValueError("No power.json found. Re-run ep64.py --report on a suite or import a CSV.")
    groups = []
    for path in files:
        group = json.loads(path.read_text(encoding="utf-8"))
        if group["regression"] == "INCOMPLETE" or not group["rows"]:
            raise ValueError(f"Recheck incomplete: {path}")
        groups.append(group)
    lines = [
        "# EP64 主档历史",
        "",
        LEGEND,
        "",
        "按目录日期倒序，每个版本保留同批对照。手工记录用导入时间，未自动验证环境。"
        "请分别比较相同模型、路由、设备和软件环境。",
        "",
    ]
    with tempfile.NamedTemporaryFile("w", encoding="utf-8-sig", dir=root, newline="", delete=False) as output:
        writer = None
        for item in groups:
            lines.extend([display(item), ""])
            for row in item["rows"]:
                data = {k: v for k, v in item.items() if k != "rows"}
                data.update(row)
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(data))
                    writer.writeheader()
                writer.writerow(data)
    Path(output.name).replace(root / "power_history.csv")
    write_atomic(root / "power_history.md", "\n".join(lines))
    print("[HISTORY]", root / "power_history.md", len(groups), "groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--import-csv", type=Path)
    parser.add_argument("--label")
    parser.add_argument("--revision")
    parser.add_argument("--context", help="Model, routing, input and measurement conditions")
    args = parser.parse_args()
    if args.import_csv:
        if not (args.revision and args.label and args.context):
            parser.error("Manual imports require --label, --revision and --context")
        args.root.mkdir(parents=True, exist_ok=True)
        archive_csv(args.root, args.import_csv, args.label, args.revision, args.context)
    history(args.root)


if __name__ == "__main__":
    main()
