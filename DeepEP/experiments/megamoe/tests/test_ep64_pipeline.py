"""Offline contracts for the second EP64 experiment branch."""

import csv
import importlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from deep_ep_experimental.megamoe.ep64_match import payload_hash
from deep_ep_experimental.megamoe.ep64_probe import decode, LAYOUT, MAX_DYNAMIC_ITER, FIXED_NAMES
from deep_ep_experimental.megamoe.benchmark import inputs
from deep_ep_experimental.megamoe.reference import make_weights, quantize_input

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
gap = importlib.import_module("ep64_gap")
ep64 = gap.ep64


def test_probe_live_padding():
    assert LAYOUT.counters_per_core - 2 * (len(FIXED_NAMES) + MAX_DYNAMIC_ITER * len(LAYOUT.names)) >= 10
    words = [[0] * 10 for _ in range(96)]
    for owner in words[2::3]:
        owner[0], owner[3:9] = 2, [1, 27, 20, 2, 2, 1]
    data = decode(words, "wave2_tag", 128)
    assert data["wave_groups"] == 2 and data["packed_route"] == 1
    assert data["remote_rows"] == 27 * 32 and data["submissions"] == 9 * 32
    assert data["batched_rows"] == 20 * 32 and data["batching_cores"] == 32
    with pytest.raises(RuntimeError):
        decode(words, "wave3", 128)
    words[0][9] = 6
    with pytest.raises(RuntimeError):
        decode(words, "tail192", 257)


def test_gap_sign_and_no_fake_ratio():
    assert gap.gaps(140, 110, 100)["closed_pct"] == 75
    assert gap.gaps(110, 120, 100)["closed_pct"] == -100
    assert gap.gaps(100, 90, 100)["closed_pct"] == ""
    assert gap.gaps(100, 90, 100)["gap_pct"] == pytest.approx(-10)


def test_payloads_and_scale_layout():
    config = dict(seed=1234, model=dict(num_experts=384, num_topk=6, hidden=256))
    x, ids, weights = inputs(config, 1, 32, "balanced", world=64)
    data, scale = quantize_input(x)
    w, sf = make_weights(1, 256, 128, 21)[0]
    digest = payload_hash(data, scale, ids, weights, w, sf)
    assert scale.view(np.int16).shape == (32, 4)
    assert sf.view(np.int16).squeeze(-1).shape == (1, 256, 4)
    w[0, 0, 0] ^= 1
    assert digest != payload_hash(data, scale, ids, weights, w, sf)


def records():
    identities = [dict(rank=i, payload="abc") for i in range(64)]
    data = [
        dict(
            engine="deep_gemm",
            revision="fd5d22d",
            api_sha256="123",
            identity=identity,
            finite=True,
            counts_equal=True,
            samples_us=[100 if t == i else 50 for t in range(60)],
        )
        for i, identity in enumerate(identities)
    ]
    return data, identities


def test_rank_max_check_and_rejections():
    data, ids = records()
    assert gap.reference_times(data, ids)[0] == [100, 100, 100]
    for replacement in [
        dict(identity={"rank": 0, "payload": "other"}),
        dict(counts_equal=False),
        dict(finite=False),
        dict(api_sha256="456"),
        dict(samples_us=[100] * 59),
        dict(samples_us=[float("inf")] * 60),
    ]:
        with pytest.raises(ValueError):
            gap.reference_times([dict(data[0], **replacement), *data[1:]], ids)
    with pytest.raises(ValueError):
        gap.reference_times(data[1:], ids[1:])


def test_compare_real_files(tmp_path, monkeypatch):
    suite = tmp_path / "flash_test"
    suite.mkdir()
    (suite / "runs.json").write_text(json.dumps(["full", "upstream", "wave2"]))
    data, ids = records()
    rows = []
    for variant, us in [("upstream", 160), ("full", 140), ("wave2", 110)]:
        run = tmp_path / variant
        run.mkdir()
        (run / "success.json").write_text(json.dumps(dict(run_id=variant)))
        (run / "launch.json").write_text(
            json.dumps(
                dict(
                    ep64_variant=variant,
                    mode="perf",
                    input="fp8",
                    hosts=list(range(8)),
                    measure_timer=True,
                    config=dict(bs_values=[32], activation_clamp=10, shared_weight_bits=8),
                )
            )
        )
        row = dict(variant=variant, run=variant, bs=32, config="flash", p50_us=us, p95_us=us + 1)
        if variant != "upstream":
            row["wave_groups"] = 2
        rows.append(row)
        for i, identity in enumerate(ids):
            case = gap.case_dir(run, 32, i)
            case.mkdir(parents=True)
            (case / "match.json").write_text(json.dumps(identity))
    for i, rank in enumerate(data):
        target = tmp_path / "dg" / "bs_32" / f"rank_{i}"
        target.mkdir(parents=True)
        (target / "reference.json").write_text(json.dumps(rank))
    monkeypatch.setattr(ep64, "report", lambda directory: rows)
    gap.compare(SimpleNamespace(suite=suite, target=tmp_path / "dg", bs=None))
    with (suite / "gap_deep_gemm.csv").open(encoding="utf-8-sig") as stream:
        results = list(csv.DictReader(stream))
    assert len(results) == 3 and float(results[2]["closed_pct"]) == 75
    assert results[0]["wave_groups"] == ""
