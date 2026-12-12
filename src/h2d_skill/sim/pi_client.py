"""Client of an openpi policy server (Physical Intelligence's pi0 / pi0.5, `scripts/serve_policy.py`).

The wire format of openpi_client (websocket, msgpack with numpy arrays), written out here
because the openpi_client package pins numpy < 2. Adapted from openpi's
`packages/openpi-client` (Apache License 2.0, Physical Intelligence).
"""

from __future__ import annotations

import functools

import msgpack
import numpy as np
import websockets.sync.client


def _pack(obj):
    if isinstance(obj, np.ndarray):
        if obj.dtype.kind in ("V", "O", "c"):
            raise ValueError(f"unsupported dtype: {obj.dtype}")
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack)


class PolicyClient:
    def __init__(self, uri: str = "ws://localhost:8000"):
        self.ws = websockets.sync.client.connect(uri, compression=None, max_size=None)
        self.metadata = unpackb(self.ws.recv())

    def infer(self, obs: dict) -> dict:
        self.ws.send(packb(obs))
        reply = self.ws.recv()
        if isinstance(reply, str):
            raise RuntimeError(f"policy server error:\n{reply}")
        return unpackb(reply)

    def close(self) -> None:
        self.ws.close()
