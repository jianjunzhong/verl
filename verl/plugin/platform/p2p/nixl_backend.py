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
"""NIXL backend: the CUDA default, inherited by ROCm (which has a ``nixl_rocm`` wheel).

NIXL is symmetric -- an agent is addressed by its name plus an opaque metadata blob, and only the
reader calls ``add_remote_agent`` -- so ``role`` changes nothing here. What does matter is the
container's RoCE devices: a NIC whose GID table is all zeros is visible but unusable, and
``nixl_agent()`` dies inside ``uct_iface_open(rc_verbs/mlx5_bond_7:1): Address not valid`` when
UCX tries to open it. Filtering those out, and binding one NIC per local rank, is the difference
between 20-28 GiB/s per reader and 1.3-2.1 GiB/s with every bond shared by every rank.
"""

from __future__ import annotations

import asyncio
import logging
import os
import pickle
import time
import uuid
from typing import Optional, Sequence

import nixl._api as nixl_api
import torch

from .base import MemHandle, P2PEngine, ReadRange, RemoteRegion, Role
from .nic import configure_ucx
from .registry import P2PBackendRegistry

logger = logging.getLogger(__name__)

__all__ = ["NixlEngine"]


class _NixlMem(MemHandle):
    def __init__(self, agent, tensor: torch.Tensor):
        super().__init__(tensor)
        self.descs = agent.register_memory(tensor)
        self.mem_type = "DRAM" if self.kind == "host" else "VRAM"


@P2PBackendRegistry.register("nixl")
class NixlEngine(P2PEngine):
    """One NIXL agent, reading by ``(address, length)`` descriptors built from offsets.

    Args:
        role: Unused by NIXL, part of the contract for HIXL's sake.
        device: Where this engine's buffers live; NIXL learns the memory type per registration.
        backends: NIXL plugins to load, ``("UCX",)`` by default.
        name: Agent name; a fresh unique one by default.
        local_rank: The accelerator's index on this node, which picks this process's NIC;
            ``LOCAL_RANK`` by default.
        xfer_timeout: Seconds one batched READ may take before it is abandoned and the peer
            dropped. Without it a half-open peer would hang the read, and the lease the reader
            keeps renewing meanwhile would stall the publisher until its reclaim timeout.
    """

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        backends: Sequence[str] = ("UCX",),
        name: Optional[str] = None,
        local_rank: Optional[int] = None,
        xfer_timeout: float = float(os.getenv("VERL_P2P_XFER_TIMEOUT", 300)),
        **options,
    ):
        super().__init__(role=role, device=device, **options)
        configure_ucx(local_rank)
        if torch.cuda.is_available():
            # UCX reads the active CUDA context on this thread when opening its CUDA transport
            # to pick the nearest NIC (verl PR #8395 / 1fe78ada); with no context it falls back to
            # "unknown" and spreads lanes across remote PCIe switches at a fraction of line rate.
            torch.zeros(1, device=torch.cuda.current_device())
        self.xfer_timeout = xfer_timeout
        self.name = name or f"verl-p2p-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self.agent = nixl_api.nixl_agent(self.name, nixl_api.nixl_agent_config(backends=list(backends)))
        self.peers: set[str] = set()
        self.mems: list[_NixlMem] = []

    def register(self, tensor: torch.Tensor) -> _NixlMem:
        mem = _NixlMem(self.agent, tensor)
        self.mems.append(mem)
        return mem

    def unregister(self, mem: _NixlMem) -> None:
        try:
            self.agent.deregister_memory(mem.descs)
        except Exception as e:  # NIXL reports no backend for DRAM_SEG on teardown in some setups
            logger.warning("NIXL deregister_memory failed, continuing: %s", e)
        if mem in self.mems:
            self.mems.remove(mem)

    def remote_region(self, mem: _NixlMem) -> RemoteRegion:
        return RemoteRegion(self.name, mem.addr, mem.nbytes, mem.kind, mem.dev_id)

    def connect_info(self) -> bytes:
        return pickle.dumps((self.name, self.agent.get_agent_metadata()))

    def add_peer(self, info: bytes) -> str:
        name, metadata = pickle.loads(info)
        if name not in self.peers:
            self.agent.add_remote_agent(metadata)
            self.peers.add(name)
        return name

    def invalidate_peer(self, peer: str) -> None:
        if peer in self.peers:
            try:
                self.agent.remove_remote_agent(peer)
            except Exception as e:
                logger.warning("NIXL remove_remote_agent(%s) failed, continuing: %s", peer, e)
            self.peers.discard(peer)

    async def read_ranges(self, mem: _NixlMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        ranges = self.split(ranges)
        if not ranges:
            return
        if region.peer not in self.peers:
            raise RuntimeError(f"NIXL: peer {region.peer} is unknown; add_peer() before reading")
        local = self.agent.get_xfer_descs([(mem.addr + lo, n, mem.dev_id) for lo, _ro, n in ranges], mem.mem_type)
        remote = self.agent.get_xfer_descs(
            [(region.addr + ro, n, region.dev_id) for _lo, ro, n in ranges],
            "DRAM" if region.kind == "host" else "VRAM",
        )
        handle = self.agent.initialize_xfer("READ", local, remote, region.peer, b"")
        deadline = time.monotonic() + self.xfer_timeout if self.xfer_timeout > 0 else None
        try:
            state = self.agent.transfer(handle)
            while state != "DONE":
                if state == "ERR":
                    raise RuntimeError(f"NIXL READ from {region.peer} failed")
                if deadline is not None and time.monotonic() > deadline:
                    # Tear the connection down so the RNIC stops writing into a buffer the
                    # caller is about to treat as garbage.
                    self.invalidate_peer(region.peer)
                    raise TimeoutError(f"NIXL READ from {region.peer} took longer than {self.xfer_timeout}s")
                await asyncio.sleep(0)
                state = self.agent.check_xfer_state(handle)
        finally:
            try:
                self.agent.release_xfer_handle(handle)
            except Exception as e:  # an abandoned transfer may refuse to be released
                logger.warning("NIXL release_xfer_handle failed, continuing: %s", e)

    def close(self) -> None:
        for mem in list(self.mems):
            self.unregister(mem)
        for peer in list(self.peers):
            self.invalidate_peer(peer)
