"""Exercise packaged shapes, real plan construction and failure reporting without NPUs."""

import importlib
import json
from pathlib import Path
import sys

import pytest

from deep_ep_experimental.megamoe.ep64_probe import decode

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
ep64 = importlib.import_module("ep64")
guard = ep64.regression


def test_cases_and_bounds():
    configs, excluded = guard.inventory()
    assert {name: c["bs_values"] for name, c in configs.items()} == {
        "deepseek_v4_1": [8192, 12288],
        "deepseek_v4_pro": [96, 4096],
        "deepseek_v4_pro_shared1": [96, 4096],
    }
    assert {(x["config"], x["bs"]) for x in excluded} == {
        ("deepseek_v4_1", 16384),
        ("model_1", 4096),
        ("smoke", 1),
        ("smoke", 17),
        ("smoke", 96),
    }
    assert configs["deepseek_v4_pro"]["model"]["num_shared_experts"] == 0
    assert configs["deepseek_v4_pro_shared1"]["model"]["num_shared_experts"] == 1
    assert decode([[1, 0, 0, 0]] * 96, "full", 96, flash_shape=False)["transport"] == "mte"


def measurements():
    policy = guard.plan(["upstream", "full", "keep2"], 5.0)
    rows = [
        dict(variant=v, config=c, bs=bs, p50_us=100.0, p95_us=120.0, digest="a", accuracy="PASS", run=v)
        for v in policy["variants"]
        for c, spec in policy["configs"].items()
        for bs in spec["bs_values"]
    ]
    return policy, rows


@pytest.mark.parametrize(
    "p50,p95,count,expected",
    [
        (104.99, 131.9, 6, "PASS"),
        (105, 132, 1, "WARN"),
        (105, 120, 2, "FAIL"),
        (100, 132, 2, "FAIL"),
        (110, 120, 1, "FAIL"),
        (100, 144, 1, "FAIL"),
    ],
)
def test_limits(p50, p95, count, expected):
    policy, rows = measurements()
    for row in rows[-count:]:
        row.update(p50_us=p50, p95_us=p95)
    result, details = guard.evaluate(policy, rows)
    assert result["status"] == expected
    assert len(details) == 18
    if expected == "WARN":
        assert result["comparisons"][-1]["slow_cases"] == 1


def test_candidate_can_regress_against_full_while_beating_upstream():
    policy, rows = measurements()
    for row in rows:
        if row["variant"] == "full":
            row["p50_us"] = 80
        if row["variant"] == "keep2":
            row["p50_us"] = 90
    result, _ = guard.evaluate(policy, rows)
    assert [r["status"] for r in result["comparisons"]] == ["PASS", "PASS", "FAIL"]


def test_fail_closed(tmp_path):
    policy, rows = measurements()
    for invalid in [rows[:-1], rows + [rows[0]], [dict(rows[0], accuracy="FAIL"), *rows[1:]]]:
        with pytest.raises(ValueError):
            guard.evaluate(policy, invalid)
    with pytest.raises(ValueError):
        guard.plan(["upstream", "full"], float("nan"))
    rows[-1]["p50_us"] = 111
    with pytest.raises(RuntimeError, match="regression"):
        guard.save(tmp_path, *guard.evaluate(policy, rows))
    assert ep64.load(tmp_path / "regression.json")["status"] == "FAIL"
    assert "SEVERE" in (tmp_path / "regression.csv").read_text(encoding="utf-8-sig")


def test_default_plan_keeps_packaged_settings(monkeypatch, tmp_path):
    hosts = tmp_path / "hosts.json"
    hosts.write_text(json.dumps({"hosts": [f"192.0.2.{i}" for i in range(1, 9)]}))
    for name, value in dict(
        CONDA_BASE="/opt/conda", CONDA_ENV="test", ASCEND_ENV="/opt/env.sh", REMOTE_USER="tester", BS_VALUES="42"
    ).items():
        monkeypatch.setenv(name, value)
    plans = []

    def record(args):
        actual = ep64.batch_launch.parse_args(args)
        assert actual.plan
        plans.append(ep64.batch_launch.make_plan(actual))

    monkeypatch.setattr(ep64.batch_launch, "main", record)
    args = [
        "--hosts-file",
        str(hosts),
        "--variants",
        "keep2",
        "--bs",
        "32",
        "--experts",
        "448",
        "--routing",
        "random",
        "--input",
        "bf16",
        "--plan",
    ]
    ep64.main(args)
    assert len(plans) == 16
    assert {p["ep64_variant"] for p in plans} == {"upstream", "keep2"}
    for p in plans:
        case = p["ep64_regression_config"]
        assert p["input"] == "bf16" and p["measure_timer"] == (p["mode"] == "perf")
        if case:
            assert p["config"] == guard.inventory()[0][case]
            assert p["routing"] == "balanced" and "activation_clamp" not in p["config"]
        else:
            assert p["config"]["model"]["num_experts"] == 448 and p["config"]["bs_values"] == [32]
            assert p["routing"] == "random" and p["config"]["activation_clamp"] == 10.0
    plans.clear()
    ep64.main([*args, "--regression-only"])
    assert len(plans) == 12 and all(p["ep64_regression_config"] for p in plans)
    plans.clear()
    ep64.main([*args, "--accuracy-only"])
    assert len(plans) == 1 and plans[0]["mode"] == "accuracy"


def test_end_to_end_report_rejects_partial_replay(tmp_path, monkeypatch):
    # Real suite loop and replay. Mock only the cluster and per-rank files.
    monkeypatch.setattr(ep64, "ROOT", tmp_path)
    builds = []

    def launch(args):
        opts = ep64.batch_launch.parse_args(args)
        v = opts.ep64_variant
        name = opts.ep64_regression_config
        run = tmp_path / "benchmark-runs" / f"{v}_{name}_{opts.mode}"
        run.mkdir()
        if opts.wheel is None:
            builds.append(v)
        else:
            assert opts.wheel == Path(v)
        for filename, data in {
            "launch.json": dict(
                ep64_regression_config=name,
                hosts=list(range(8)),
                input="fp8",
                routing="balanced",
                config=guard.inventory()[0][name],
                mode=opts.mode,
                measure_timer=opts.measure_timer,
            ),
            "ep64_build.json": dict(variant=v, commit="pinned"),
            "artifacts.json": dict(wheel=v, wheel_sha256=v, cann="test"),
        }.items():
            (run / filename).write_text(json.dumps(data))
        return run

    def read(run, bs):
        variant = run.name.split("_")[0]
        row = dict(variant=variant, bs=bs, run=run.name, wheel_sha256=variant)
        if run.name.endswith("_accuracy"):
            row.update(accuracy="PASS", digest="a", max_mixed_error=0)
        else:
            row.update(p50_us=100.0, p95_us=110.0)
        return row

    monkeypatch.setattr(ep64.batch_launch, "main", launch)
    monkeypatch.setattr(ep64, "read_case", read)
    ep64.main(["--hosts-file", "hosts.json", "--regression-only"])
    assert builds == ["upstream", "full"]
    folder = next((tmp_path / "benchmark-runs").glob("flash_*"))
    assert ep64.load(folder / "regression.json")["status"] == "PASS"
    jobs = ep64.load(folder / "runs.json")
    (folder / "runs.json").write_text(json.dumps(jobs[:-1]))
    with pytest.raises(ValueError, match="Incomplete regression"):
        ep64.main(["--report", str(folder)])
    assert ep64.load(folder / "regression.json")["status"] == "INCOMPLETE"
