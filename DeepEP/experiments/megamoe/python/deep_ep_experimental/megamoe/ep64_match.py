"""Fingerprint untransformed arrays and the physical test placement, outside the timed region."""

import hashlib
import os
from pathlib import Path


def payload_hash(*arrays):
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(f"{array.dtype}:{array.shape}:".encode())
        view = memoryview(array)
        digest.update(view.cast("B") if view.c_contiguous else view.tobytes(order="C"))
    return digest.hexdigest()


def identity(torch, torch_npu, rank, model, routing, bs, raw, shared, data, scale, ids, weights):
    version = Path(os.environ["ASCEND_HOME_PATH"]) / "compiler/version.info"
    node = Path("/proc/sys/kernel/random/boot_id").read_bytes().strip()
    return dict(
        rank=rank,
        bs=bs,
        model=model,
        routing=routing,
        clamp=10,
        fp8=True,
        torch=str(torch.__version__),
        torch_npu=str(torch_npu.__version__),
        cann=hashlib.sha256(version.read_bytes()).hexdigest(),
        node=hashlib.sha256(node).hexdigest(),
        local_rank=int(os.environ["LOCAL_RANK"]),
        visible=os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "0,1,2,3,4,5,6,7"),
        payload=payload_hash(data, scale, ids, weights, *(a for pair in (*raw, *shared) for a in pair)),
    )
