"""Subprocess that hosts one page-selection policy for the evaluator.

The evaluator starts this script once per role:

* ``summarize`` workers receive one KV head's prompt keys/values at a time
  and return that head's summary (prefill-time metadata). They never see a
  query.
* the ``select`` worker receives plans requests, the summaries, and, at the
  steps the policy scheduled, that layer's queries. It never sees a key or a
  value.

Messages are a JSON header followed by raw tensor bytes; nothing coming back
from the policy is ever unpickled by the evaluator.
"""

from __future__ import annotations

import importlib
import json
import os
import struct
import sys
import traceback
from pathlib import Path

import torch

MAGIC = b"LSPW"
MAX_HEADER = 32 << 20
MAX_TENSOR = 256 << 20
DTYPES = {
    "float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32, "float64": torch.float64,
    "int8": torch.int8, "uint8": torch.uint8, "int16": torch.int16, "int32": torch.int32, "int64": torch.int64,
    "bool": torch.bool,
}


class ProtocolError(RuntimeError):
    pass


def _read_exact(f, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = f.read(n - len(buf))
        if not chunk:
            raise ProtocolError("unexpected end of stream")
        buf.extend(chunk)
    return bytes(buf)


def send_msg(f, header: dict, tensors=()) -> None:
    metas, blobs = [], []
    for t in tensors:
        if not isinstance(t, torch.Tensor):
            raise ProtocolError(f"expected a torch.Tensor, got {type(t).__name__}")
        name = str(t.dtype).replace("torch.", "")
        if name not in DTYPES:
            raise ProtocolError(f"unsupported dtype {name}")
        t = t.detach().to("cpu").contiguous()
        raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
        metas.append({"dtype": name, "shape": [int(s) for s in t.shape], "nbytes": len(raw)})
        blobs.append(raw)
    hdr = dict(header)
    hdr["_tensors"] = metas
    hb = json.dumps(hdr).encode()
    f.write(MAGIC + struct.pack("<Q", len(hb)) + hb)
    for raw in blobs:
        f.write(raw)
    f.flush()


def recv_msg(f) -> tuple[dict, list[torch.Tensor]]:
    if _read_exact(f, 4) != MAGIC:
        raise ProtocolError("bad magic")
    (n,) = struct.unpack("<Q", _read_exact(f, 8))
    if n > MAX_HEADER:
        raise ProtocolError("header too large")
    header = json.loads(_read_exact(f, n).decode())
    if not isinstance(header, dict):
        raise ProtocolError("header is not an object")
    metas = header.pop("_tensors", [])
    if not isinstance(metas, list):
        raise ProtocolError("bad tensor table")
    tensors = []
    for m in metas:
        dtype = DTYPES.get(str(m.get("dtype")))
        shape = [int(s) for s in m.get("shape", [])]
        nbytes = int(m.get("nbytes", -1))
        if dtype is None or any(s < 0 for s in shape):
            raise ProtocolError("bad tensor metadata")
        numel = 1
        for s in shape:
            numel *= s
        if nbytes != numel * torch.empty(0, dtype=dtype).element_size() or nbytes > MAX_TENSOR:
            raise ProtocolError("tensor size mismatch")
        raw = _read_exact(f, nbytes)
        if nbytes:
            t = torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(dtype).reshape(shape).clone()
        else:
            t = torch.empty(shape, dtype=dtype)
        tensors.append(t)
    return header, tensors


def _as_tensor_list(obj) -> tuple[str, list[torch.Tensor]]:
    if isinstance(obj, torch.Tensor):
        return "single", [obj]
    if isinstance(obj, (list, tuple)) and all(isinstance(t, torch.Tensor) for t in obj):
        return "tuple", list(obj)
    raise TypeError("summarize() must return a torch.Tensor or a tuple/list of tensors")


def _pages_to_list(obj) -> list[int]:
    if isinstance(obj, torch.Tensor):
        if obj.dtype.is_floating_point or obj.dtype == torch.bool:
            raise TypeError("select() must return integer page ids")
        return [int(x) for x in obj.reshape(-1).tolist()]
    out = []
    for x in obj:
        if isinstance(x, bool) or not isinstance(x, int):
            if isinstance(x, torch.Tensor) and x.numel() == 1 and not x.dtype.is_floating_point:
                x = int(x.item())
            else:
                raise TypeError("select() must return integer page ids")
        out.append(int(x))
    return out


def main() -> None:
    manifest_path, role = sys.argv[1], sys.argv[2]
    workspace = Path(__file__).resolve().parents[2]
    proto_in = sys.stdin.buffer
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)  # anything the policy prints goes to stderr, not the protocol
    sys.path.insert(0, str(workspace))
    os.chdir(workspace)
    torch.set_num_threads(1)

    policy = None
    load_error = None
    try:
        manifest = json.loads(Path(manifest_path).read_text())
        cls = getattr(importlib.import_module(manifest["module"]), manifest["class"])
        policy = cls(**dict(manifest.get("kwargs", {})))
    except Exception:  # reported on the first request
        load_error = traceback.format_exc()

    summaries: dict[tuple[int, int], object] = {}
    while True:
        try:
            header, tensors = recv_msg(proto_in)
        except ProtocolError:
            return
        op = header.get("op")
        if op == "exit":
            return
        if load_error is not None:
            send_msg(proto_out, {"ok": False, "error": "policy failed to load:\n" + load_error})
            continue
        try:
            if op == "plan" and role == "select":
                plan = policy.plan(dict(header["info"]))
                send_msg(proto_out, {"ok": True, "plan": json.loads(json.dumps(plan))})
            elif op == "summarize" and role == "summarize":
                out = policy.summarize(int(header["layer"]), int(header["kv_head"]), tensors[0], tensors[1],
                                       dict(header["info"]))
                kind, ts = _as_tensor_list(out)
                send_msg(proto_out, {"ok": True, "kind": kind}, ts)
            elif op == "begin" and role == "select":
                summaries.clear()
                cursor = 0
                for layer, kv_head, kind, count in header["heads"]:
                    part = tensors[cursor : cursor + count]
                    cursor += count
                    summaries[(int(layer), int(kv_head))] = part[0] if kind == "single" else tuple(part)
                if hasattr(policy, "begin"):
                    policy.begin(dict(header["info"]))
                send_msg(proto_out, {"ok": True})
            elif op == "select" and role == "select":
                layer, step = int(header["layer"]), int(header["step"])
                pages = []
                for g, q in zip(header["kv_heads"], tensors):
                    pages.append(_pages_to_list(policy.select(layer, int(g), step, q, summaries.get((layer, int(g))))))
                send_msg(proto_out, {"ok": True, "pages": pages})
            elif op == "end" and role == "select":
                if hasattr(policy, "end"):
                    policy.end()
                summaries.clear()
                send_msg(proto_out, {"ok": True})
            else:
                send_msg(proto_out, {"ok": False, "error": f"operation {op!r} not allowed for role {role!r}"})
        except Exception:
            send_msg(proto_out, {"ok": False, "error": traceback.format_exc()})


if __name__ == "__main__":
    main()
