"""Read diagnostic padding from one separate, untimed launch on all 64 ranks."""

from importlib.resources import files
import json

from .timer.w4a8.protocol import FIXED_NAMES, LAYOUT, MAX_DYNAMIC_ITER, N_CORE_COUNT


def decode(words, variant, bs, *, flash_shape=True, experts=384):
    # Each physical group has the AIC, AIV0 and AIV1 in this order.
    if (
        len(words) != N_CORE_COUNT
        or len(words[0]) not in (4, 10, 12)
        or any(len(row) != len(words[0]) for row in words)
    ):
        raise ValueError("Unexpected EP64 timer shape")
    owners = words[2::3]
    path_ids = {int(row[0]) for row in owners}
    expected = 1 if variant == "no_udma" or bs > 1024 or not flash_shape else 2
    if path_ids != {expected}:
        raise RuntimeError(
            f"Expected path {expected} (1=MTE, 2=UDMA), observed {path_ids}. "
            "Check SHMEM UDMA, QPs, board, optimized kernel and wheel."
        )
    extra = {}
    if variant.startswith("tag32_"):
        if len(words[0]) != 12:
            raise RuntimeError("Missing PR135 diagnostic padding")
        raw = [int(row[9]) for row in owners]
        if min(raw) < 0:
            raise RuntimeError("Negative PR135 diagnostic")
        targets = flash_shape and experts in (384, 448) and 0 < bs <= 1024
        if variant in ("tag32_source", "tag32_slots", "tag32_lookup"):
            mask = (1 << 20) - 1
            direct = sum(x & mask for x in raw)
            generic = sum((x >> 20) & mask for x in raw)
            slots = sum(x >> 40 for x in raw)
            reads = [int(row[2]) for row in owners]
            rules = [v >> 32 for v in reads]
            if len(set(rules)) != 1 or max(rules) > experts // 64:
                raise RuntimeError("source mode disagreement between owners")
            extra.update(
                direct_rows=direct,
                generic_lookups=generic,
                slot_rows=slots,
                regular_experts=rules[0],
                prefix_reads=sum(v & 0xFFFFFFFF for v in reads),
                pr135_hit=bool(direct or slots),
            )
        elif variant in ("tag32_layout", "tag32_pack2", "tag32_pack4", "tag32_pack_auto"):
            mask = (1 << 20) - 1
            requests = sum(x & mask for x in raw)
            merged = sum((x >> 20) & mask for x in raw)
            multi = sum(x >> 40 for x in raw)
            remote = sum(int(r[4]) for r in owners)
            targets = targets and 128 <= bs <= 512
            limit = {"tag32_layout": 1, "tag32_pack2": 2, "tag32_pack4": 4}.get(
                variant, 2 if bs <= 128 else 4
            )
            if (
                targets
                and expected == 2
                and (
                    requests + merged - multi != remote
                    or not (0 <= multi <= requests and multi * 2 <= merged <= multi * limit)
                )
            ):
                raise RuntimeError("invalid multi-row transfer ledger")
            extra.update(
                write_requests=requests if targets else remote,
                merged_rows=merged,
                multi_writes=multi,
                pr135_hit=bool(requests if limit == 1 else multi),
            )
        elif variant == "tag32_first":
            targets = targets and bs <= 128
            extra.update(
                early_owners=sum(int(r[2]) > 0 for r in owners), pr135_hit=any(int(r[2]) for r in owners)
            )
        elif variant in ("tag32_batch2", "tag32_k6", "tag32_half", "tag32_both"):
            k6 = sum(int(r[9]) for r in words[1::3] + words[2::3])
            half = sum(int(r[2]) for r in words[::3])
            threshold = all((int(r[11]) & 255) == 2 for r in owners)
            if targets and expected == 2 and not threshold:
                raise RuntimeError("missing two-row threshold")
            hit = {
                "tag32_k6": k6,
                "tag32_half": half,
                "tag32_both": k6 and half,
                "tag32_batch2": targets and threshold and expected == 2 and any(int(r[5]) for r in owners),
            }
            extra.update(k6_cores=k6, half_cores=half, pr135_hit=bool(hit[variant]))
        elif variant in ("tag32_cost", "tag32_shared", "tag32_shift16"):
            if raw != [int(r[2]) for r in words[::3]]:
                raise RuntimeError("GMM2 origins disagree")
            extra.update(balanced_groups=sum(raw), pr135_hit=any(raw))
        elif variant == "tag32_e384":
            cube = [int(row[2]) for row in words[0::3]]
            if cube != raw or len(set(raw)) != 1 or raw[0] not in (0, 1):
                raise RuntimeError("GMM2 compute/completion ownership mismatch")
            extra.update(balanced_groups=sum(raw), pr135_hit=bool(raw[0]))
        elif variant in ("tag32_pull3", "tag32_pull4"):
            depth = int(variant[-1])
            if max(raw) > depth:
                raise RuntimeError("More pending pulls than ring slots")
            extra.update(pull_peak=max(raw), pr135_hit=max(raw) == depth)
        elif variant == "tag32_route_ub":
            extra.update(retained_indices=sum(raw), pr135_hit=any(raw))
        elif variant in ("tag32_act_first", "tag32_activation"):
            extra.update(activation_yields=sum(raw), pr135_hit=any(raw))
        else:
            raise ValueError(f"Unknown PR135 variant {variant}")
        target = targets
        if variant in ("tag32_pull3", "tag32_pull4", "tag32_act_first", "tag32_e384", "tag32_route_ub"):
            target = target and experts == 384
        if variant in ("tag32_e384", "tag32_route_ub"):
            target = target and bs <= 256
        if variant in ("tag32_act_first", "tag32_activation"):
            target = target and bs > 256
        if not target and extra["pr135_hit"]:
            raise RuntimeError("PR135 policy changed a control shape")
        extra["pr135_eligible"] = target
    if variant.startswith("power_") and len(words[0]) != 12:
        raise RuntimeError("Missing power profile diagnostics")
    if len(words[0]) >= 10:
        wave, packed = {int(row[7]) for row in owners}, {int(row[8]) for row in owners}
        if len(wave) != 1 or len(packed) != 1:
            raise RuntimeError("Inconsistent routing or wave policy within rank")
        groups, tag = wave.pop(), packed.pop()
        active = flash_shape and bs <= 1024
        if variant in ("wave2", "wave2_tag", "wave3") and active and bs <= 256:
            if groups != (3 if variant == "wave3" else 2):
                raise RuntimeError("Short Wave did not activate")
        if (variant in ("tag32", "wave2_tag") or variant.startswith("tag32_")) and active and tag != 1:
            raise RuntimeError("Packed return address did not activate")
        remote = sum(int(row[4]) for row in owners)
        batched = sum(int(row[5]) for row in owners)
        batches = sum(int(row[6]) for row in owners)
        tail = {int(row[9]) for row in words[0::3]}
        if len(tail) != 1 or not 0 <= batches <= batched <= remote:
            raise RuntimeError("Inconsistent producer slots or send counters")
        # With payload packing the number of submitted descriptors equals
        # the number of writes. Do not report the original row count here.
        extra.update(
            wave_groups=groups,
            packed_route=tag,
            remote_rows=remote,
            batched_rows=batched,
            submissions=extra.get("write_requests", remote - batched + batches),
            tail_experts=tail.pop(),
        )
    if len(words[0]) == 12:
        modes = {(int(row[10]), int(row[11])) for row in owners}
        if len(modes) != 1:
            raise RuntimeError("Inconsistent address layouts across communication cores")
        stride, mode = modes.pop()
        reuse, threshold = mode >> 8, mode & 255
        if variant.startswith("power_"):
            supported = flash_shape and experts == 384
            tagged = supported and bs in (32, 64, 128, 256)
            compact = variant == "power_compact" and tagged
            direct = variant == "power_reuse" and supported and bs in (512, 1024)
            batch = 2 if variant == "power_batch2" and supported and bs == 128 else 4
            if (tag, stride, reuse, threshold) != (int(tagged), 1 if compact else 8, int(direct), batch):
                raise RuntimeError(f"Unexpected power path: {variant=} {bs=} {tag=} {stride=} {mode=}")
        extra.update(
            route_words=stride,
            reuse_indices=reuse,
            batch_min=threshold if expected == 2 and variant != "no_batch" else 0,
        )
    return dict(
        **extra,
        transport="udma" if expected == 2 else "mte",
        early_tokens=sum(int(row[1]).bit_count() for row in words),
        first_expert_rows=(
            0
            if variant in ("tag32_source", "tag32_slots", "tag32_lookup")
            else max(int(row[2]) for row in owners)
        ),
        batching_cores=sum(int(row[3]) for row in owners),
    )


def verify_remote_rows(peers):
    expected = sum(p["expected_remote_rows"] for p in peers)
    actual = sum(p["remote_rows"] for p in peers)
    if actual != expected:
        raise RuntimeError(
            f"Remote return rows disagree with input routing: expected {expected}, got {actual}"
        )


def check_run(variant, buffer, bs, call, group, rank, case, model, ids):
    stamp = json.loads(files(__package__).joinpath("configs", "_ep64_build.json").read_text())
    if stamp["variant"] != variant or buffer.last_launched_backend != "mte_optimized":
        raise RuntimeError(f"Wrong variant or kernel: {stamp}, {buffer.last_launched_backend}")
    if variant == "upstream":
        diagnostic = dict(transport="upstream_mte", early_tokens=0, first_expert_rows=0, batching_cores=0)
    else:
        timer = buffer.allocate_timer(bs=bs)
        call(timer)
        start = 2 * (len(FIXED_NAMES) + len(LAYOUT.names) * MAX_DYNAMIC_ITER)
        counters = timer.reshape(-1)[: LAYOUT.timing_counters].view(N_CORE_COUNT, LAYOUT.counters_per_core)
        flash_shape = (
            model["hidden"] == 5120
            and model["intermediate_hidden"] == 2304
            and model["num_experts"] in (384, 448)
            and model["num_topk"] == 6
            and model["num_shared_experts"] == 1
        )
        diagnostic = decode(
            counters[:, start : start + 12].contiguous().cpu().tolist(),
            variant,
            bs,
            flash_shape=flash_shape,
            experts=model["num_experts"],
        )
    verify_rows = variant.startswith(("power_", "tag32_")) and diagnostic["transport"] == "udma"
    if verify_rows:
        # Input routes describe the other direction. Compare only global totals.
        local_experts = model["num_experts"] // group.size()
        diagnostic["expected_remote_rows"] = int(((ids // local_experts) != rank).sum())
    diagnostic.update(variant=variant, rank=rank, bs=bs)
    peers = group.all_gather(diagnostic, f"Flash EP64 probe BS={bs}")
    if verify_rows:
        verify_remote_rows(peers)
    if rank == 0:
        (case / "ep64_probe.json").write_text(json.dumps(peers, indent=2), encoding="utf-8")
        print(
            f"[EP64] variant={variant} bs={bs} transport={diagnostic['transport']} "
            f"early_tokens={sum(p['early_tokens'] for p in peers)} "
            f"batching_cores={sum(p['batching_cores'] for p in peers)}",
            flush=True,
        )
