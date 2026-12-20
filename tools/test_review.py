"""Synthetic CPU checks. No NPU performance results."""

import csv
import json
import struct
import sys

import numpy as np
import paired
import pytest
import review as R
from review import P


def save(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(obj))


def fixture_run(tmp):
    run = tmp / "ep64_synthetic"
    save(
        run / "launch.json",
        {
            "mode": "perf",
            "ep64_variant": "tag32",
            "input": "fp8",
            "measure_timer": True,
            "config": {"bs_values": [128]},
        },
    )
    save(run / "ep64_build.json", {"commit": "test"})
    for r in range(64):
        base = run / "bs_128" / f"rank_{r}" / "bs_128"
        rows = [
            {
                "timer": bool(t),
                "duration_us": [100 + (5 if r == 42 else 0) + 20 * t] * 30,
            }
            for t in [0, 1, 1, 0]
        ]
        save(base / "timer_samples.json", rows)
        sig = {"rank": r, "bs": 128, "payload": f"x{r}"}
        save(base / "match.json", sig)
        for engine in ("ep", "pod"):
            save(
                tmp / engine / f"capture_{r}.json",
                {
                    "identity": sig,
                    "source": run.name,
                    "engine": engine,
                    "api_hash": "fake",
                    "revision": "test" if engine == "ep" else paired.POD_REV,
                    "samples": rows,
                    "diagnostic": {
                        "packed_route": 1,
                        "transport": "udma",
                        "remote_rows": 0,
                    },
                    "finite": True,
                    "counts_equal": True,
                    "off_on_bitwise": True,
                    "requested": [42],
                },
            )
    return run


def write_ep(path):
    with path.open("wb") as f:
        f.truncate(8 * P.TOTAL_BUFFER_SIZE)

        def place(i, *ns):
            f.seek(8 * i)
            f.write(struct.pack("<" + "q" * len(ns), *ns))

        for c in range(96):
            place(c * P.COUNTERS_PER_CORE, 1000, 301000)
            place(
                P.N_TIMING_COUNTER + (c + 1) * P.DYNAMIC_ITER_PER_CORE - 1,
                P.PAIR_VERSION,
            )
        for fam, a, b in [
            ("AIC_GMM1_ISSUE", 11000, 31000),
            ("AIC_GMM2_ISSUE", 51000, 271000),
            ("AIC_GMM1_WAIT", 11000, 12000),
        ]:
            j = P.DYNAMIC_NAMES.index(fam)
            place(P.N_TIMING_COUNTER + j, 1)
            place(2 * (len(P.FIXED_NAMES) + j * P.MAX_DYNAMIC_ITER), a, b)
            place(
                P.TASK_METADATA_OFFSET + 2 * j * P.MAX_DYNAMIC_ITER,
                1 << 32,
                (1 << 32) + 128,
            )


def write_dg(folder):
    rows = [
        {
            "rank": 42,
            "core": c // 3,
            "lane": R.LANES[c % 3],
            "family": "KERNEL_TIMING",
            "local_index": -1,
            "start_cycle": 600000,
            "end_cycle": 892000,
        }
        for c in range(96)
    ]
    rows.extend(
        {
            "rank": 42,
            "core": 0,
            "lane": "AIC",
            "family": f,
            "local_index": 0,
            "start_cycle": a,
            "end_cycle": b,
        }
        for f, a, b in [
            ("AIC_GMM1_ISSUE", 608000, 629000),
            ("AIC_GMM2_ISSUE", 648000, 868000),
        ]
    )
    R.write_csv(folder / "rank0042_timer.csv", rows)
    save(
        folder / "rank0042_timer.json",
        {
            "metadata": {
                "timer_protocol": 11,
                "cycles_per_us": 1000,
                "raw_event_count": len(rows),
            }
        },
    )


@pytest.mark.parametrize("version", ["legacy", "detail", "incomplete"])
def test_end_to_end(tmp_path, monkeypatch, version):
    run = fixture_run(tmp_path)
    out = tmp_path / "timing"
    cmd = ["review", "--run", str(run), "--bs", "128"]
    monkeypatch.setattr(sys, "argv", cmd + ["--out", str(out)])
    R.main()
    info = R.read(out / "coverage.json")
    assert info["status"] == "TIMING_ONLY" and info["frequent_slowest_rank"] == 42
    assert info["off_p50_us"] == 105 and info["on_p50_us"] == 125
    ep, dg = tmp_path / "ep", tmp_path / "pod"
    source = tmp_path / "BF16.npy"
    np.save(source, np.ones((128, 5120), dtype=np.int16))
    for folder in (ep, dg):
        for r in range(64):
            (folder / f"output_{r}.npy").hardlink_to(source)
    if version != "legacy":
        from test_hardware import profiler_fixture

        for folder in (ep, dg):
            for r in range(64):
                path = folder / f"capture_{r}.json"
                item = R.read(path)
                item.update(clock="NPU Event", hardware_rounds=5 if r == 42 else 0)
                save(path, item)
            profiler_fixture(
                folder / "hardware_42",
                "bad" if version == "incomplete" and folder == dg else "valid",
            )
    write_ep(ep / "rank_42_npu_time.bin")
    write_dg(dg)
    out = tmp_path / "compare"
    monkeypatch.setattr(
        sys, "argv", cmd + ["--out", str(out), "--ep-dir", str(ep), "--dg-dir", str(dg)]
    )
    if version == "incomplete":
        with pytest.raises(SystemExit, match="Level1"):
            R.main()
        assert R.read(out / "coverage.json")["hardware_errors"][0]["engine"] == "POD"
    else:
        R.main()
    if version == "detail":
        assert R.read(out / "coverage.json")["hardware_errors"] == []
        assert "aic_mac_ratio" in (out / "SUMMARY.md").read_text(encoding="utf8")
    assert R.read(out / "coverage.json")["slowest_rank_covered"]
    assert R.read(out / "coverage.json")["status"] == "PARTIAL_COVERAGE"
    assert R.read(out / "coverage.json")["performance"][0]["gap_us"] == 0
    rows = R.read(out / "overview.json")["traceEvents"]
    assert len([x for x in rows if x["ph"] == "X"]) == 8
    assert (
        sum(
            x["dur"] for x in rows if x["ph"] == "X" and x["args"]["engine"] == "DeepEP"
        )
        == 300
    )
    trace = R.read(out / "rank_42_local.json")["traceEvents"]
    assert any(
        x["name"] == "AIC_GMM1_WAIT" and x["args"]["row_count"] == 128 for x in trace
    )
    with (out / "milestones.csv").open(encoding="utf-8-sig") as f:
        ep, dg, delta = csv.DictReader(f)
    assert float(ep["after_gmm2"]) == 30 and float(dg["first_gmm1"]) == 8
    assert float(delta["kernel_span"]) == 8 and float(delta["first_gmm1"]) == 2


def test_wrong_input(tmp_path):
    run = fixture_run(tmp_path)
    save(
        run / "bs_128/rank_9/bs_128/match.json",
        {"rank": 9, "bs": 128, "payload": "wrong"},
    )
    with pytest.raises(ValueError, match="Non-matching"):
        R.verify(run, 128, tmp_path / "pod", [42], "pod")


def test_bad_protocol(tmp_path):
    write_dg(tmp_path)
    save(
        tmp_path / "rank0042_timer.json",
        {
            "metadata": {
                "timer_protocol": 10,
                "cycles_per_us": 1000,
                "raw_event_count": 98,
            }
        },
    )
    with pytest.raises(ValueError, match="v11"):
        R.dg_events(tmp_path, 42)


def test_bad_ep(tmp_path):
    p = tmp_path / "ep.bin"
    p.write_bytes(b"0")
    with pytest.raises(ValueError, match="layout"):
        R.ep_events(p)
    with p.open("wb") as f:
        f.truncate(P.TOTAL_BUFFER_SIZE * 8)
        f.seek(P.N_TIMING_COUNTER * 8)
        f.write(struct.pack("<q", 4097))
    with pytest.raises(ValueError, match="version"):
        R.ep_events(p)
    with p.open("r+b") as f:
        f.seek(8 * (P.N_TIMING_COUNTER + P.DYNAMIC_ITER_PER_CORE - 1))
        f.write(struct.pack("<q", P.PAIR_VERSION))
    with pytest.raises(ValueError, match="truncated"):
        R.ep_events(p)


def test_partial(tmp_path):
    write_dg(tmp_path)
    events = R.dg_events(tmp_path, 42)
    with pytest.raises(ValueError, match="96 kernel"):
        R.summarize(events[1:], 42, "DeepGEMM-POD")
    with pytest.raises(ValueError, match="Duplicate"):
        R.summarize(events + [events[-1]], 42, "DeepGEMM-POD")
    with pytest.raises(ValueError, match="outside kernel"):
        R.summarize(
            events + [(0, "AIC", "AIC_GMM2_WAIT", 1, 10, {})], 42, "DeepGEMM-POD"
        )


def test_five_distinct_boundaries():
    trace = []
    for i, engine in enumerate(("DeepEP", "DeepGEMM-POD")):
        events = [
            {"pid": i + 1, "name": fields[i], "ts": j * 10, "dur": 4, "ph": "X"}
            for j, fields in enumerate(paired.PAIRS.values())
        ]
        trace.extend(events)
        rows = list(paired.align(events, engine, 2, 128))
        assert [x["first_us"] for x in rows] == [4, 10, 24, 34, 40]
        assert all(x["status"] == "OBSERVED" for x in rows)
    assert len([x for x in paired.paired_trace(trace, 2) if x["ph"] == "X"]) == 10
    # A remote marker cannot stand in for a local sender completion.
    assert (
        list(
            paired.align(
                [{"ph": "X", "name": "AIV_REMOTE_READY_WAIT"}], "DeepEP", 2, 128
            )
        )[2]["status"]
        == "MISSING"
    )


def test_real_pod_exporter(tmp_path):
    import runpy
    from pathlib import Path

    src = Path(__file__).resolve().parents[1] / "DeepGEMM-POD/deep_gemm"
    paired.check_pod_files(src)
    d = runpy.run_path(str(src / "mega/timer.py"))

    class Fake(dict):
        def __len__(self):
            return d["TOTAL_BUFFER_SIZE"]

        def __missing__(self, k):
            return 0

    raw = Fake()
    for c in range(96):
        off = c * d["COUNTERS_PER_CORE"]
        raw[off], raw[off + 1], raw[off + d["VERSION_OFFSET"]] = 1000, 230000, 11
    d["export_trace"](raw, tmp_path, rank=9)
    assert len(R.dg_events(tmp_path, 9)) == 96


def test_plan_with_shared_venv(tmp_path, monkeypatch, capsys):
    import lab

    suite = tmp_path / "flash_test"
    run = tmp_path / "ep64_plan"
    hosts = {"hosts": [f"192.0.2.{r + 1}" for r in range(8)]}
    save(tmp_path / "hosts.json", hosts)
    save(suite / "runs.json", [run.name])
    save(
        run / "launch.json",
        dict(
            hosts,
            ep64_variant="tag32",
            mode="perf",
            measure_timer=True,
            config={"bs_values": [128]},
        ),
    )
    save(run / "success.json", {"run_id": run.name, "prepared_only": False})
    save(
        run / "ep64_build.json", {"flags": ["-DEP64_ROUTE_TAG", "-DEP64_PAIR_TRACE=1"]}
    )
    (suite / "summary.csv").write_text(
        "run,accuracy,bs,variant,accuracy_run\n" + "ep64_plan,PASS,128,tag32,ep64_acc\n"
    )
    monkeypatch.setenv("EP64_VENV", "/opt/ep64-venv")
    monkeypatch.setenv("ASCEND_ENV", "/opt/ascend/set_env.sh")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lab",
            "run",
            "--suite",
            str(suite),
            "--hosts-file",
            str(tmp_path / "hosts.json"),
            "--bs",
            "128",
            "--dir",
            str(tmp_path / "out"),
            "--port",
            "29901",
            "--plan",
        ],
    )
    lab.main()
    script = capsys.readouterr().out
    assert "source /opt/ep64-venv/bin/activate" in script and "--node-rank 0" in script
    assert "--capture detail" in script
    monkeypatch.setattr(sys, "argv", sys.argv + ["--capture", "benchmark"])
    lab.main()
    assert "--capture benchmark" in capsys.readouterr().out
    assert not (tmp_path / "out").exists()


def test_payload_coverage():
    send = (0, "AIV1", "AIV_UDMA_SEND", 10, 20, {"peer": 12, "row_count": 3})
    reduce = (0, "AIV0", "AIV_REDUCE_ISSUE", 30, 40, {"token": 0})
    probe = {"remote_rows": 3}
    assert paired.check_ep_work([send, reduce], 5, 1, probe)["reduced_tokens"] == 1
    with pytest.raises(ValueError, match="send coverage"):
        paired.check_ep_work([send], 12, 1, probe)
    with pytest.raises(ValueError, match="reduced tokens"):
        paired.check_ep_work([send, reduce, reduce], 5, 2, probe)


def test_pr135_candidate_plan(tmp_path, monkeypatch):
    import lab

    commands = []
    monkeypatch.setattr(lab, "invoke", lambda *cmd, **kwargs: commands.append(cmd))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "lab",
            "prepare",
            "--hosts-file",
            "hosts.json",
            "--plan",
            "--variant",
            "tag32_pull4",
        ],
    )
    lab.main()
    cmd = commands.pop()
    assert cmd[cmd.index("--variants") + 1] == "tag32,tag32_pull3,tag32_pull4"
    assert cmd[cmd.index("--bs") + 1] == "32,64,128,256,512,1024"
    suite = tmp_path / "flash_test"
    run = tmp_path / "selected"
    save(suite / "runs.json", [run.name])
    save(
        run / "launch.json",
        {
            "ep64_variant": "tag32_pull4",
            "mode": "perf",
            "measure_timer": True,
            "config": {"bs_values": [512]},
        },
    )
    save(run / "success.json", {"run_id": run.name, "prepared_only": False})
    flags = ["-DEP64_ROUTE_TAG", "-DEP64_PAIR_TRACE=1", "-DEP64_PR135_PULL=4"]
    save(run / "ep64_build.json", {"flags": flags})
    (suite / "summary.csv").write_text(
        "run,accuracy,bs,variant,accuracy_run\nselected,PASS,512,tag32_pull4,acc\n"
    )
    assert lab.select(suite, 512, "tag32_pull4") == run
    flags[-1] = "-DEP64_PR135_PULL=3"
    save(run / "ep64_build.json", {"flags": flags})
    with pytest.raises(ValueError, match="flags"):
        lab.select(suite, 512, "tag32_pull4")
