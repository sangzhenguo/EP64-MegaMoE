"""CPU contracts for tag32 ablations. No hardware performance assertions."""

import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ep64
from ep64_variants import PR135, VARIANTS, trial_variants
from deep_ep_experimental.megamoe.ep64_probe import decode


def words(value):
    out = [[0] * 12 for _ in range(96)]
    for row in out[2::3]:
        row[0], row[7], row[8], row[9], row[10], row[11] = 2, 4, 1, value, 8, 4
    return out


def test_separate_flags():
    assert len(PR135) == 5
    assert trial_variants("pr135") == ("tag32", *PR135)
    assert trial_variants("tag32_pull4") == ("tag32", "tag32_pull3", "tag32_pull4")
    assert VARIANTS["tag32"] == "ROUTE_TAG"
    for name in PR135:
        assert trial_variants(name)[0] == "tag32"
        assert VARIANTS[name].split()[0] == "ROUTE_TAG"
        assert len(VARIANTS[name].split()) == 2


@pytest.mark.parametrize("depth", [3, 4])
def test_peak(depth):
    name = f"tag32_pull{depth}"
    assert decode(words(depth), name, 512)["pr135_hit"]
    assert not decode(words(depth - 1), name, 32)["pr135_hit"]
    with pytest.raises(RuntimeError, match="pending"):
        decode(words(depth + 1), name, 512)


def test_owner_consistency():
    rows = words(1)
    with pytest.raises(RuntimeError, match="ownership"):
        decode(rows, "tag32_e384", 128)
    for row in rows[::3]:
        row[2] = 1
    assert decode(rows, "tag32_e384", 128)["balanced_groups"] == 32
    with pytest.raises(RuntimeError, match="control"):
        decode(rows, "tag32_e384", 128, experts=448)


def test_ub_activation_and_controls():
    assert decode(words(3), "tag32_route_ub", 32)["retained_indices"] == 96
    assert decode(words(2), "tag32_act_first", 1024)["activation_yields"] == 64
    assert not decode(words(0), "tag32_act_first", 256)["pr135_eligible"]
    assert not decode(words(0), "tag32_route_ub", 512)["pr135_eligible"]
    with pytest.raises(RuntimeError, match="control"):
        decode(words(1), "tag32_act_first", 128)
    rows = words(0)
    for r in rows[2::3]:
        r[8] = 0
    with pytest.raises(RuntimeError, match="Packed"):
        decode(rows, "tag32_route_ub", 32)


def test_delta_csv(tmp_path):
    runs, cache = [], {}
    suite = tmp_path / "suite"
    suite.mkdir()
    for variant, elapsed in zip(trial_variants("tag32_pull4"), (100, 95, 90)):
        for mode in ("accuracy", "perf"):
            name = variant + mode
            runs.append(name)
            folder = tmp_path / name
            folder.mkdir()
            for file, data in [
                (
                    "launch",
                    dict(
                        input="fp8", hosts=list(range(8)), mode=mode, routing="balanced", config=dict(bs_values=[128])
                    ),
                ),
                ("ep64_build", dict(commit="x", variant=variant)),
                ("artifacts", dict(cann="same", wheel_sha256=variant)),
            ]:
                (folder / (file + ".json")).write_text(json.dumps(data))
            row = dict(variant=variant, run=name, wheel_sha256=variant, bs=128)
            if mode == "accuracy":
                row.update(accuracy="PASS", digest="equal", max_mixed_error=0)
            else:
                row.update(p50_us=elapsed, p95_us=elapsed + 5, input_digest="input")
            cache[name, 128] = row
    rows = ep64.read_runs(suite, runs, cache=cache)
    ep64.write_trials(suite, [rows[-1]])
    with (suite / "pr135.csv").open(encoding="utf-8-sig") as stream:
        result = next(csv.DictReader(stream))
    assert result["exact_vs_tag32"] == "True"
    assert float(result["p50_vs_tag32_pct"]) == -10
    assert float(result["p50_vs_tag32_pull3_us"]) == -5
    assert float(result["p95_vs_tag32_pull3_pct"]) == -5
    cache[runs[-1], 128]["input_digest"] = "changed"
    with pytest.raises(ValueError, match="Different inputs"):
        ep64.read_runs(suite, runs, cache=cache)
