# Copyright 2025 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Loopback backend: the same contract over a socket, so CI can exercise it without a fabric.

The point is not speed. Everything above :class:`~verl.plugin.platform.p2p.base.P2PEngine` --
slab layouts, read plans, leases, the torn-read fence, a publisher restarting under a reader --
is hardware-independent, and without this backend none of it could be tested on a CPU runner.

It is a real target/initiator split: a target serves the bytes of its registered regions from a
background thread, an initiator reads them by address, and a read of an unregistered address is
refused rather than quietly dereferenced. That makes it the one backend where ``role`` is
observable, which is also what keeps the asymmetry HIXL needs honest.
"""

from __future__ import annotations

import asyncio
import ctypes
import logging
import os
import pickle
import socket
import struct
import threading
from typing import Optional, Sequence

import torch

from .base import MemHandle, P2PEngine, ReadRange, RemoteRegion, Role
from .registry import P2PBackendRegistry

logger = logging.getLogger(__name__)

__all__ = ["LoopbackEngine"]

_HEADER = struct.Struct("!I")
_RANGE = struct.Struct("!QQ")


def _recv_exactly(sock: socket.socket, nbytes: int) -> bytes:
    chunks, got = [], 0
    while got < nbytes:
        chunk = sock.recv(min(1 << 20, nbytes - got))
        if not chunk:
            raise ConnectionError(f"peer closed after {got} of {nbytes} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


class _LoopbackMem(MemHandle):
    def __init__(self, tensor: torch.Tensor):
        super().__init__(tensor)
        # Device buffers are served through a host staging copy: the server thread has no
        # stream of its own, and the point here is correctness, not bandwidth.
        self.host = tensor if tensor.device.type == "cpu" else None


@P2PBackendRegistry.register("loopback")
class LoopbackEngine(P2PEngine):
    """One-sided reads over TCP, for tests and for platforms with no RDMA library.

    Args:
        role: ``target`` binds a port and serves its registered regions; ``initiator`` only reads.
        device: Where this engine's buffers live.
        host: Address the target binds and advertises.
        port: Target port; 0 (the default) picks a free one, which is what a target should do.
    """

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        host: Optional[str] = None,
        port: int = 0,
        **options,
    ):
        super().__init__(role=role, device=device, **options)
        self.host = host or os.environ.get("VERL_P2P_HOST", "127.0.0.1")
        self.mems: list[_LoopbackMem] = []
        self._lock = threading.Lock()
        self._server: Optional[socket.socket] = None
        self._clients: dict[str, socket.socket] = {}
        self._peers: set[str] = set()
        self._closing = threading.Event()
        if role == "target":
            self._server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server.bind((self.host, port))
            self._server.listen(64)
            self.name = "{}:{}".format(*self._server.getsockname())
            threading.Thread(target=self._serve, name="verl-p2p-loopback", daemon=True).start()
        else:
            self.name = f"{self.host}:0-{os.getpid()}-{id(self):x}"

    # -- target side -------------------------------------------------------------------------

    def _serve(self) -> None:
        while not self._closing.is_set():
            try:
                conn, _addr = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve_one, args=(conn,), daemon=True).start()

    def _serve_one(self, conn: socket.socket) -> None:
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while not self._closing.is_set():
                try:
                    header = _recv_exactly(conn, _HEADER.size)
                    count = _HEADER.unpack(header)[0]
                    payload = _recv_exactly(conn, count * _RANGE.size)
                except (ConnectionError, OSError):
                    return
                try:
                    for i in range(count):
                        addr, nbytes = _RANGE.unpack_from(payload, i * _RANGE.size)
                        conn.sendall(self._bytes_at(addr, nbytes))
                except (ConnectionError, OSError):
                    return
                except ValueError as e:
                    logger.error("loopback target %s refused a read: %s", self.name, e)
                    return

    def _bytes_at(self, addr: int, nbytes: int) -> bytes:
        with self._lock:
            mems = list(self.mems)
        for mem in mems:
            if mem.addr <= addr and addr + nbytes <= mem.addr + mem.nbytes:
                if mem.host is not None:
                    return ctypes.string_at(addr, nbytes)
                offset = addr - mem.addr
                return mem.tensor[offset : offset + nbytes].cpu().numpy().tobytes()
        raise ValueError(f"[{addr:#x}, {addr + nbytes:#x}) is in no registered region")

    # -- contract ----------------------------------------------------------------------------

    def register(self, tensor: torch.Tensor) -> _LoopbackMem:
        mem = _LoopbackMem(tensor)
        with self._lock:
            self.mems.append(mem)
        return mem

    def unregister(self, mem: _LoopbackMem) -> None:
        with self._lock:
            if mem in self.mems:
                self.mems.remove(mem)

    def remote_region(self, mem: _LoopbackMem) -> RemoteRegion:
        if self._server is None:
            raise RuntimeError("an initiator has nothing to offer: build the publisher with role='target'")
        return RemoteRegion(self.name, mem.addr, mem.nbytes, mem.kind, mem.dev_id)

    def connect_info(self) -> bytes:
        return pickle.dumps(self.name)

    def add_peer(self, info: bytes) -> str:
        peer = pickle.loads(info)
        self._peers.add(peer)
        return peer

    def invalidate_peer(self, peer: str) -> None:
        self._peers.discard(peer)
        sock = self._clients.pop(peer, None)
        if sock is not None:
            sock.close()

    def _client(self, peer: str) -> socket.socket:
        sock = self._clients.get(peer)
        if sock is None:
            host, port = peer.split(":")[0], int(peer.split(":")[1].split("-")[0])
            if port == 0:
                raise RuntimeError(f"peer {peer} never bound a port; it was built as an initiator")
            sock = socket.create_connection((host, port))
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._clients[peer] = sock
        return sock

    def _read_blocking(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        sock = self._client(region.peer)
        request = [_HEADER.pack(len(ranges))]
        for _lo, ro, n in ranges:
            request.append(_RANGE.pack(region.addr + ro, n))
        sock.sendall(b"".join(request))
        for lo, _ro, n in ranges:
            data = _recv_exactly(sock, n)
            mem.tensor[lo : lo + n].copy_(torch.frombuffer(bytearray(data), dtype=torch.uint8))

    async def read_ranges(self, mem: _LoopbackMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        ranges = self.split(ranges)
        if not ranges:
            return
        if region.peer not in self._peers:
            raise RuntimeError(f"loopback: peer {region.peer} is unknown; add_peer() before reading")
        await asyncio.get_running_loop().run_in_executor(None, self._read_blocking, mem, region, ranges)

    def close(self) -> None:
        self._closing.set()
        for peer in list(self._clients):
            self.invalidate_peer(peer)
        if self._server is not None:
            self._server.close()
            self._server = None
        with self._lock:
            self.mems = []
