"""Offline checks for the power-of-two experiment profiles and ledger."""

import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys

import pytest

from deep_ep_experimental.megamoe.ep64_probe import decode, LAYOUT, FIXED_NAMES, MAX_DYNAMIC_ITER

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
runner = importlib.import_module("ep64")
ledger = runner.ep64_history


@pytest.mark.parametrize(
    "variant,bs,experts,tag,stride,reuse,threshold",
    [
        ("power_v1", 32, 384, 1, 8, 0, 4),
        ("power_v1", 256, 384, 1, 8, 0, 4),
        ("power_v1", 512, 384, 0, 8, 0, 4),
        ("power_v1", 257, 384, 0, 8, 0, 4),
        ("power_v1", 128, 448, 0, 8, 0, 4),
        ("power_batch2", 128, 384, 1, 8, 0, 2),
        ("power_compact", 128, 384, 1, 1, 0, 4),
        ("power_compact", 1024, 384, 0, 8, 0, 4),
        ("power_reuse", 512, 384, 0, 8, 1, 4),
        ("power_reuse", 1024, 384, 0, 8, 1, 4),
        ("power_reuse", 128, 384, 1, 8, 0, 4),
        ("power_reuse", 512, 448, 0, 8, 0, 4),
    ],
)
def test_probe(variant, bs, experts, tag, stride, reuse, threshold):
    assert LAYOUT.counters_per_core - 2 * (len(FIXED_NAMES) + len(LAYOUT.names) * MAX_DYNAMIC_ITER) >= 12
    words = [[0] * 12 for _ in range(96)]
    for owner in words[2::3]:
        owner[0] = 2
        owner[7:9] = [8 if bs <= 256 else 4, tag]
        owner[10:] = [stride, threshold + (reuse << 8)]
    decoded = decode(words, variant, bs, experts=experts)
    assert (decoded["route_words"], decoded["reuse_indices"], decoded["batch_min"]) == (stride, reuse, threshold)
    words[2][10] = 3
    with pytest.raises(RuntimeError):
        decode(words, variant, bs, experts=experts)


def test_power_suites(tmp_path, monkeypatch):
    hosts = tmp_path / "hosts.json"
    hosts.write_text(json.dumps({"hosts": [f"192.0.2.{i}" for i in range(1, 9)]}))
    for k, v in dict(CONDA_ENV="test", CONDA_BASE="/opt/conda", ASCEND_ENV="/opt/env.sh", REMOTE_USER="user").items():
        monkeypatch.setenv(k, v)
    plans = []

    def launch(args):
        opts = runner.batch_launch.parse_args(args)
        assert opts.plan
        plans.append(runner.batch_launch.make_plan(opts))

    monkeypatch.setattr(runner.batch_launch, "main", launch)
    runner.main(["--hosts-file", str(hosts), "--suite", "power_search", "--plan"])
    assert len(plans) == 48
    assert {p["ep64_variant"] for p in plans} == set(runner.SUITES["power_search"].split(",")) | {"upstream"}
    assert sum(p["ep64_regression_config"] is not None for p in plans) == 36
    assert all(p["config"]["bs_values"] == list(ledger.SIZES) for p in plans if not p["ep64_regression_config"])
    plans.clear()
    runner.main(["--hosts-file", str(hosts), "--suite", "power", "--bs", "32,64", "--flash-only", "--plan"])
    assert len(plans) == 4 and all(p["config"]["bs_values"] == [32, 64] for p in plans)


def test_global_routes():
    from deep_ep_experimental.megamoe.ep64_probe import verify_remote_rows

    peers = [dict(expected_remote_rows=10, remote_rows=0), dict(expected_remote_rows=0, remote_rows=10)]
    verify_remote_rows(peers)
    peers[1]["remote_rows"] = 9
    with pytest.raises(RuntimeError, match="input routing"):
        verify_remote_rows(peers)


def test_ledger(tmp_path):
    def row(v, bs, p50):
        return dict(
            variant=v,
            bs=bs,
            p50_us=p50,
            p95_us=p50 + 5,
            accuracy="PASS",
            exact_vs_full=True,
            timer_cost_pct=2,
            off_drift_us=0.5,
            commit="0123456",
            config="flash",
        )

    series = [
        row("full", 32, 140),
        row("power_v1", 32, 135),
        row("power_compact", 32, 130),
        row("full", 257, 370),
        dict(row("power_v1", 64, 160), timer_cost_pct=2548),
    ]
    folder = tmp_path / "flash_20261217_120000_001"
    folder.mkdir()
    result = ledger.snapshot(folder, series, context="384", revision="0123456", regression="NOT_RUN", source="test")
    assert len(result["rows"]) == 4
    assert result["rows"][2]["delta_vs_power_v1_pct"] == pytest.approx(-500 / 135)
    assert result["rows"][3]["delta_vs_full_pct"] is None
    assert "TIMER_ANOMALY" in result["rows"][3]["quality"]
    assert "OFF_DRIFT" in ledger.normalize([dict(series[0], off_drift_us=5)])[0]["quality"]
    assert "EXACT_MISMATCH" in ledger.normalize([dict(series[0], exact_vs_full=False)])[0]["quality"]
    with pytest.raises(ValueError):
        ledger.normalize(series + [series[0]])
    bad = tmp_path / "bad.csv"
    bad.write_text("variant,bs,p50_us,experts\nfull,32,100,384\npower_v1,32,99,448\n")
    with pytest.raises(ValueError):
        ledger.archive_csv(tmp_path, bad, "bad", "0123456", "test")
    partial = tmp_path / "partial.csv"
    partial.write_text("variant,bs,p50_us\nfull,32,100\npower_v1,32,95\n")
    ledger.archive_csv(tmp_path, partial, "second", "0123456", "test")
    ledger.history(tmp_path)
    with (tmp_path / "power_history.csv").open(encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and len({r["label"] for r in rows}) == 2
    assert all("ACCURACY_PENDING" in r["quality"] for r in rows if r["label"].startswith("manual_"))
    ledger.write_atomic(folder / "power.json", '{"regression":"INCOMPLETE","rows":[]}')
    with pytest.raises(ValueError, match="incomplete"):
        ledger.history(tmp_path)


def test_cached_wheel_must_match_bytes(tmp_path, monkeypatch):
    wheel = tmp_path / "power_v1.whl"
    wheel.write_bytes(b"wheel")
    suite = tmp_path / "flash_previous"
    run = tmp_path / "case1"
    suite.mkdir()
    run.mkdir()
    for path, obj in [
        (suite / "runs.json", ["case1"]),
        (run / "ep64_build.json", dict(commit="abc", variant="power_v1")),
        (
            run / "artifacts.json",
            dict(commit="abc", wheel=str(wheel), wheel_sha256=hashlib.sha256(b"wheel").hexdigest()),
        ),
        (run / "success.json", dict(run_id="case1")),
    ]:
        path.write_text(json.dumps(obj))
    captured = []
    monkeypatch.setattr(runner.batch_launch, "main", lambda argv: captured.append(argv))
    args = [
        "--hosts-file",
        "hosts.json",
        "--variants",
        "power_v1",
        "--flash-only",
        "--plan",
        "--reuse-suite",
        str(suite),
    ]
    runner.main(args)
    assert len(captured) == 2 and all(str(wheel) in cmd for cmd in captured)
    wheel.write_bytes(b"different")
    with pytest.raises(ValueError, match="Wheel changed"):
        runner.main(args)
