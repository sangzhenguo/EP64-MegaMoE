"""Offline fixtures only. No device performance numbers."""

import csv
import json
from contextlib import nullcontext
from types import SimpleNamespace

import hardware
import measurement as M
import paired
import pytest
import review as R


def profiler_fixture(folder, mode="valid", count=5):
    folder.mkdir(parents=True)
    with (folder / "kernel_details_test.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as f:
        writer = csv.writer(f)
        base = ["Name", "Start Time(us)", "Duration(us)", "Device_id", "Stream ID"]
        hw = [
            "aic_time(us)",
            "aic_mac_ratio",
            "aiv_time(μs)",
            "aiv_vec_ratio(%)",
            "aiv_mte3_ratio",
        ]
        writer.writerow(base + (hw if mode != "level0" else []))
        for i in range(count):
            writer.writerow(["AllReduce", 100 * i, 2, 0, 1])
            hwvals = [12 + i, "0.45", 10 + i, "34%", "0.11"]
            if mode == "bad" and i == 1:
                hwvals[2:] = ["N/A", "NaN", ""]
            writer.writerow(
                ["Mega_MoE", 20 + 100 * i, 15, 0, 1]
                + (hwvals if mode != "level0" else [])
            )


def test_detailed_report(tmp_path):
    folders = [tmp_path / "ep", tmp_path / "pod"]
    for f in folders:
        profiler_fixture(f / "hardware_3")
    stages = [{"rank": 3, "engine": "DeepEP", "family": "AIV_UDMA_SEND", "events": 17}]
    stats = {}
    table = hardware.export_detail(
        tmp_path,
        *folders,
        [3],
        128,
        stages,
        R.P.DYNAMIC_NAMES[31:43],
        R.write_csv,
        stats,
    )
    assert "aic_mac_ratio" in table and "aiv_vec_ratio" in table
    assert len(stats["unobserved_device_events"]) == 11
    assert not stats["hardware_errors"] and stats["hardware_kernels"] == 10
    rows = R.read(tmp_path / "hardware.json")["traceEvents"]
    assert len([x for x in rows if x["ph"] == "X"]) == 10
    assert rows[1]["args"]["aiv_mte3_ratio"] == 0.11 and rows[1]["ts"] == 0
    with (tmp_path / "hardware_metrics.csv").open(encoding="utf-8-sig") as f:
        metrics = list(csv.DictReader(f))
    assert {x["median"] for x in metrics if x["metric"] == "aic_time(us)"} == {"14.0"}
    with (tmp_path / "device_events.csv").open(encoding="utf-8-sig") as f:
        events = list(csv.DictReader(f))
    assert len(events) == 12 and sum(x["status"] == "OBSERVED" for x in events) == 1
    tracks = set(paired.CONTEXT) | {pair[0] for pair in paired.PAIRS.values()}
    assert {e["family"] for e in events} <= tracks


@pytest.mark.parametrize("mode,missing", [("bad", 1), ("level0", 5)])
def test_missing_hw(tmp_path, mode, missing):
    folder = tmp_path / "test"
    profiler_fixture(folder, mode)
    _, _, bad = hardware.parse_rank(folder, "tag32", 0, 128)
    assert len(bad) == missing and "aiv" in bad[0]["absent"]


def test_missing_kernel(tmp_path):
    profiler_fixture(tmp_path / "test", count=4)
    with pytest.raises(ValueError, match="expected 5"):
        hardware.parse_rank(tmp_path / "test", "POD", 0, 128)


def test_level1_no_internal_timer(tmp_path):
    calls = []
    configs = []
    prof = SimpleNamespace(
        ProfilerActivity=SimpleNamespace(NPU="npu"),
        ProfilerLevel=SimpleNamespace(Level1=1),
        AiCMetrics=SimpleNamespace(PipeUtilization=2),
        ExportType=SimpleNamespace(Text="text"),
        tensorboard_trace_handler=lambda p: p,
        _ExperimentalConfig=lambda **cfg: configs.append(cfg),
        profile=lambda **kw: nullcontext(),
    )
    torch = SimpleNamespace(npu=SimpleNamespace(synchronize=lambda: None))
    M.hardware_pass(prof, torch, calls.append, tmp_path, True)
    M.hardware_pass(prof, torch, calls.append, tmp_path, False)
    assert calls == [None] * 12
    assert configs == [{"profiler_level": 1, "aic_metrics": 2, "export_type": "text"}]


def test_benchmark_csv_only(tmp_path):
    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            pass

        def elapsed_time(self, other):
            return 0.15

    torch = SimpleNamespace(npu=SimpleNamespace(Event=Event, synchronize=lambda: None))
    calls = []
    blocks = M.time_calls(
        calls.append, None, torch, None, None, lambda call, *args: call
    )
    assert calls == [None] * 80 and len(blocks) == 2
    run = tmp_path / "seed"
    run.mkdir()
    (run / "ep64_build.json").write_text(json.dumps({"commit": "test"}))
    out = tmp_path / "bench"
    for name, rev in [("ep", "test"), ("pod", paired.POD_REV)]:
        (out / name).mkdir(parents=True)
        for rank in range(64):
            M.save_benchmark(out / name, run, name, rank, 128, rev, "hash", blocks)
    perf = M.benchmark_report(run, 128, out)
    assert perf[0]["p50_us"] == 150 and perf[0]["gap_us"] == 0
    assert not list(out.rglob("*.json"))
    assert len(list(out.rglob("*.csv"))) == 129
