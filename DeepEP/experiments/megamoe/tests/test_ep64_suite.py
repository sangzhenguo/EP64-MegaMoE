"""No NPU, cluster, credentials or torch required."""

import importlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from deep_ep_experimental.megamoe import benchmark, golden, reference
from deep_ep_experimental.megamoe.ep64_probe import decode

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
ep64 = importlib.import_module("ep64")
variants = importlib.import_module("ep64_variants")


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def samples(rank):
    # The slow rank changes every launch. Taking a max after averaging would fail.
    return [
        dict(timer=flag, duration_us=[(100 if rank == i else 2) + 10 * flag for i in range(30)])
        for flag in (False, True, True, False)
    ]


def test_metrics():
    data = [samples(r) for r in range(64)]
    result = ep64.timings(data)
    assert result["p50_us"] == result["p99_us"] == result["first_off_15th_us"] == 100
    assert result["timer_cost_pct"] == pytest.approx(10)
    with pytest.raises(ValueError):
        ep64.timings(data[:-1])
    data[2][0]["duration_us"][4] = float("nan")
    with pytest.raises(ValueError):
        ep64.timings(data)


def test_probe():
    data = [[2 if core % 3 == 2 else 0, 0, 0, 0] for core in range(96)]
    data[2][1:] = [0b1011, 256, 1]
    assert decode(data, "full", 512) == dict(early_tokens=3, first_expert_rows=256, transport="udma", batching_cores=1)
    with pytest.raises(RuntimeError):
        decode(data, "no_udma", 512)
    data[2][0] = 1
    with pytest.raises(RuntimeError):
        decode(data, "full", 512)


def test_plan(tmp_path, monkeypatch, capsys):
    hosts = tmp_path / "hosts.json"
    write(hosts, dict(hosts=[f"192.0.2.{i}" for i in range(1, 9)]))
    monkeypatch.setenv("CONDA_BASE", "/opt/conda")
    monkeypatch.setenv("CONDA_ENV", "unittest")
    monkeypatch.setenv("ASCEND_ENV", "/opt/cann/set_env.sh")
    monkeypatch.setenv("REMOTE_USER", "tester")
    monkeypatch.setattr(ep64.batch_launch, "run_stage", lambda *a, **kw: pytest.fail("unexpected SSH"))
    ep64.main(
        ["--hosts-file", str(hosts), "--suite", "all", "--experts", "448", "--bs", "32,257", "--flash-only", "--plan"]
    )
    out = capsys.readouterr().out
    for name in variants.VARIANTS:
        assert out.count(f'"ep64_variant": "{name}"') == 2
    assert out.count('"activation_clamp": 10.0') == 2 * len(variants.VARIANTS)
    assert out.count('"measure_timer": true') == len(variants.VARIANTS)
    assert out.count('"num_experts": 448') == 2 * len(variants.VARIANTS)
    with pytest.raises(SystemExit):
        ep64.main(["--hosts-file", str(hosts), "--variants", "nonexistent", "--plan"])


def test_clamp_and_golden_key(monkeypatch):
    config = benchmark.load_config("deepseek_v4_1", "32")

    def key():
        return golden.contract(config, 64, 32, "fp8", "balanced", 0)

    before = key()
    config["activation_clamp"] = 10.0
    assert before != key()
    monkeypatch.setattr(reference, "quantize_input", lambda x: (x,))
    monkeypatch.setattr(reference, "dequantize_input", lambda x: x)
    x = np.array([[1.0]], dtype=np.float32)
    w1 = np.array([[20], [-20]], dtype=np.float32)
    assert reference.expert_forward(x, w1, x, activation_clamp=10).item() == -100


def test_report_checks_wheel_and_raw_samples(tmp_path):
    suite = tmp_path / "flash_test"
    write(suite / "runs.json", ["acc", "perf"])
    for name, mode in [("acc", "accuracy"), ("perf", "perf")]:
        run = tmp_path / name
        case = run / "bs_32/rank_0/bs_32"
        write(run / "success.json", dict(run_id=name, prepared_only=False))
        write(
            run / "launch.json",
            dict(
                run_id=name,
                ep64_variant="full",
                hosts=list(range(8)),
                config=dict(bs_values=[32], model=dict(num_experts=384)),
                mode=mode,
                routing="balanced",
                input="fp8",
            ),
        )
        write(run / "ep64_build.json", dict(variant="full", commit="abc"))
        write(run / "artifacts.json", dict(commit="abc", wheel_sha256="wheel", cann="mock"))
        write(
            case / "ep64_probe.json",
            [
                dict(
                    rank=i,
                    bs=32,
                    variant="full",
                    transport="udma",
                    early_tokens=0,
                    first_expert_rows=0,
                    batching_cores=0,
                )
                for i in range(64)
            ],
        )
        if mode == "accuracy":
            write(
                case / "accuracy.json",
                [
                    dict(
                        rank=i,
                        counts_equal=True,
                        passed=True,
                        cumulative_counts_equal=True,
                        checked_token_count=32,
                        finite=True,
                        output_sha256=str(i),
                        max_mixed_error=0,
                    )
                    for i in range(64)
                ],
            )
        else:
            for rank in range(64):
                write(run / f"bs_32/rank_{rank}/bs_32/timer_samples.json", samples(rank))
            write(
                case / "timer_pair.json",
                dict(
                    backend="mte_optimized",
                    samples_per_mode=60,
                    ranks=64,
                    timer0=dict(p50_us=100, p95_us=100, p99_us=100),
                ),
            )
    rows = ep64.report(suite)
    assert rows[1]["delta_vs_full_us"] == 0 and rows[1]["exact_vs_full"]
    write(tmp_path / "perf/artifacts.json", dict(commit="abc", wheel_sha256="other", cann="mock"))
    with pytest.raises(ValueError, match="matching full accuracy"):
        ep64.report(suite)


def test_variant_definitions_have_consumers():
    kernels = SCRIPTS.parent / "csrc/kernels/mega_moe/quantized"
    headers = "\n".join(p.read_text(encoding="utf-8") for p in kernels.rglob("*.hpp"))
    for option in variants.VARIANTS.values():
        if option:
            for flag in option.split():
                assert "EP64_" + flag.split("=")[0] in headers
    assert set(ep64.SUITES["all"].split(",")) == set(variants.VARIANTS)
