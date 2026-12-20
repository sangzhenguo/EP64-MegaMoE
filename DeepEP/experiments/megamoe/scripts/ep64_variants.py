"""One isolated source tree per Flash EP64 wheel. No edits in the shared checkout."""

from contextlib import contextmanager
import json
import shutil
from pathlib import Path
import subprocess
import tempfile

UPSTREAM = "b4adf14e8e5195a57b354c177830bd8cba8c5174"
META = "deep_ep_experimental/megamoe/configs/_ep64_build.json"
# Exactly one experimental change per build, plus the common timer probe.
VARIANTS = {
    "upstream": None,
    "full": "",
    "no_udma": "NO_UDMA",
    "no_batch": "NO_BATCH",
    "early_quiet": "EARLY_QUIET",
    "no_inline": "NO_INLINE",
    "no_dense": "NO_DENSE",
    "no_wave": "NO_WAVE",
    "no_prefix": "NO_PREFIX",
    "no_early_issue": "NO_EARLY_ISSUE",
    "no_first_tile": "NO_FIRST_TILE",
    "no_reuse": "NO_REUSE",
    "no_native_b": "NO_NATIVE_B",
    "no_origins": "NO_ORIGINS",
    "no_bias": "NO_BIAS",
    "no_reverse": "NO_REVERSE",
    "no_split": "NO_SPLIT",
    "no_defer_store": "NO_DEFER_STORE",
    "no_flag_group": "NO_FLAG_GROUP",
    "act64": "ACT64",
    "serial_route": "SERIAL_ROUTE",
    "aiv_writeback": "AIV_WRITEBACK",
    "cast4": "CAST_GROUP=4",
    "cast8": "CAST_GROUP=8",
    "keep2": "KEEP=2",
    "keep3": "KEEP=3",
    "keep_max": "KEEP=5",
    "early_reduce": "EARLY_REDUCE",
    "first_expert": "FIRST_EXPERT",
    "tag32": "ROUTE_TAG",
    "tag32_route_ub": "ROUTE_TAG PR135_ROUTE_UB",
    "tag32_pull3": "ROUTE_TAG PR135_PULL=3",
    "tag32_pull4": "ROUTE_TAG PR135_PULL=4",
    "tag32_e384": "ROUTE_TAG PR135_BALANCE",
    "tag32_act_first": "ROUTE_TAG PR135_ACT",
    "wave2": "WAVE_GROUPS=2",
    "wave3": "WAVE_GROUPS=3",
    "wave2_tag": "WAVE_GROUPS=2 ROUTE_TAG",
    "batch2": "BATCH_MIN=2",
    "batch3": "BATCH_MIN=3",
    "tail_control": "TAIL_FIRST=256",
    "tail192": "TAIL_FIRST=192",
    "power_v1": "POWER_V1",
    "power_compact": "POWER_V1 COMPACT_TAG",
    "power_reuse": "POWER_V1 REUSE_INDICES",
    "power_batch2": "POWER_V1 POWER_BATCH2",
}


PR135 = tuple(k for k in VARIANTS if k.startswith("tag32_"))


def trial_variants(name):
    if name == "pr135":
        return ("tag32", *PR135)
    if name == "tag32":
        return (name,)
    if name not in PR135:
        raise ValueError(f"Unknown tag32 candidate: {name}")
    if name == "tag32_pull4":
        return ("tag32", "tag32_pull3", name)
    return ("tag32", name)


@contextmanager
def staged_sources(root, variant):
    if not variant:
        yield root
        return
    root = Path(root).resolve()
    option = VARIANTS[variant]
    with tempfile.TemporaryDirectory(prefix="deepep-ep64-") as tmp:
        stage = Path(tmp) / "src"
        top = Path(subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=root, text=True).strip())
        subprocess.run(["git", "clone", "-q", "--shared", "--no-recurse-submodules", str(top), str(stage)], check=True)
        stage = stage / root.resolve().relative_to(top.resolve())
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=stage, text=True).strip()
        # These two header-only dependencies are resolved relative to CMAKE_SOURCE_DIR.
        # SHMEM and CATLASS use the absolute SDK paths supplied by build.py.
        for project in ("deep_jit", "fmt"):
            source = root / "third-party" / project
            target = stage / "third-party" / project
            if not (source / "include").is_dir():
                raise RuntimeError(f"Initialize third-party/{project} with git submodule update --init")
            shutil.copytree(source / "include", target / "include")
        shutil.copy2(root / "third-party/deep_jit/README.md", stage / "third-party/deep_jit/README.md")
        path = stage / "experiments/megamoe"
        flags = []
        if option is None:
            # Keep the same benchmark, CPU reference, wheel and cluster launcher.
            # The combined repository has its own history, so a fresh offline clone
            # carries the two original DeepEP regression inputs explicitly.
            pinned = stage.parent / "baselines" / "DeepEP-b4adf14"
            (path / "csrc").rename(Path(tmp) / "candidate-csrc")
            shutil.copytree(pinned / "csrc", path / "csrc")
            shutil.copy2(pinned / "api.py", path / "python/deep_ep_experimental/megamoe/api.py")
        else:
            flags = ["-DEP64_PROBE=1"]
            if variant == "tag32" or variant.startswith("tag32_"):
                flags.append("-DEP64_PAIR_TRACE=1")
            if option:
                flags.extend("-DEP64_" + flag for flag in option.split())
            cmake = path / "CMakeLists.txt"
            code = cmake.read_text(encoding="utf-8")
            marker = "-DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1"
            if code.count(marker) != 1:
                raise RuntimeError("Cannot identify optimized MegaMoE compiler command")
            cmake.write_text(code.replace(marker, " ".join(flags + [marker])), encoding="utf-8")
        stamp = dict(commit=commit, variant=variant, flags=flags, upstream=UPSTREAM)
        (path / "python" / META).write_text(json.dumps(stamp, indent=2), encoding="utf-8")
        print("[EP64 BUILD]", stamp, flush=True)
        yield stage
