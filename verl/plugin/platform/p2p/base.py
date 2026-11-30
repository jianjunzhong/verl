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
"""One-sided RDMA READ, as much of it as every platform's library agrees on.

The contract is the *intersection* of NIXL (CUDA, ROCm, and the vendor NIXL builds) and HIXL
(Ascend), not their union, so that neither needs a shim the other cannot honour:

    init -> register every local buffer -> connect_info/add_peer -> read_ranges -> close

The order is HIXL's, which requires every local region registered before ``connect``; NIXL
tolerates it. A remote buffer is a :class:`RemoteRegion` -- a peer id, a base address and a length
-- plus offsets into it, because that is what both libraries can turn into descriptors, while
neither can consume the other's descriptor objects.

Policy that is the same everywhere lives here rather than in the backends: a backend splits no
batches (HIXL does that itself, in order) but every backend caps a single descriptor at
:attr:`P2PEngine.max_read_bytes`, since one oversized descriptor serialises on some fabrics.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import torch

__all__ = ["MemHandle", "P2PEngine", "ReadRange", "RemoteRegion", "Role"]

ReadRange = tuple[int, int, int]
"""``(local offset, remote offset, nbytes)``, relative to a local :class:`MemHandle` and a
:class:`RemoteRegion`."""

Role = Literal["target", "initiator"]
"""A ``target`` is read from and must be reachable; an ``initiator`` only issues reads. The
distinction is not cosmetic: HIXL listens only when its engine string carries a port > 0, so a
publisher built as an initiator never establishes a link."""


@dataclass(frozen=True)
class RemoteRegion:
    """A registered region on a peer: everything needed to read any box inside it.

    Travels through the control plane (a Ray actor), so it holds no handles and pickles cleanly.
    It is valid only while the peer that registered it is alive and has not re-registered --
    see :meth:`P2PEngine.invalidate_peer`.
    """

    peer: str
    """Opaque peer id: a NIXL agent name, a HIXL ``"ip:port"`` engine string, ..."""
    addr: int
    nbytes: int
    kind: str
    """``"host"`` or ``"device"``."""
    dev_id: int = 0


class MemHandle:
    """A local registration. Backends subclass this; callers only pass it back."""

    def __init__(self, tensor: torch.Tensor):
        self.tensor = tensor
        self.addr = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        self.kind = "host" if tensor.device.type == "cpu" else "device"
        self.dev_id = 0 if tensor.device.index is None else tensor.device.index


class P2PEngine(ABC):
    """One-sided RDMA READ over whatever fabric the platform has.

    Register everything before connecting, read by offsets, and treat a peer id as opaque.
    ``role`` is fixed at construction because a target must bind a real, reachable port.
    """

    max_read_bytes = int(os.getenv("VERL_P2P_MAX_READ_BYTES", 512 << 20))
    """Largest single descriptor. Mooncake serialises one huge descriptor and NIXL pipelines
    better across several, so the split is policy for every backend rather than a backend's
    choice. Batch size is not capped here: HIXL splits oversized batches itself, in order."""

    def __init__(self, role: Role = "initiator", device: str = "cpu", **options: Any):
        self.role = role
        self.device = device
        self.options = options

    # -- memory ------------------------------------------------------------------------------

    @abstractmethod
    def register(self, tensor: torch.Tensor) -> MemHandle:
        """Register one local buffer. Register slabs, never single tensors: HIXL recommends at
        most ~4K regions per engine, which a 1,811-tensor model would blow through at once."""

    @abstractmethod
    def unregister(self, mem: MemHandle) -> None:
        """Release a registration. Failure is logged, never raised: NIXL reports
        ``no available backends for mem type 'DRAM_SEG'`` on teardown in some containers."""

    @abstractmethod
    def remote_region(self, mem: MemHandle) -> RemoteRegion:
        """How a peer addresses this registration."""

    # -- peers -------------------------------------------------------------------------------

    @abstractmethod
    def connect_info(self) -> bytes:
        """Everything a peer needs to read from this engine, exchanged out of band.

        Each distinct engine instance must produce distinct bytes (for example via a unique agent
        name or listening port) so readers can detect a restarted or re-registered target from
        ``connect_info`` alone.
        """

    @abstractmethod
    def add_peer(self, info: bytes) -> str:
        """Learn a peer from its :meth:`connect_info`; returns its id, as in ``RemoteRegion.peer``."""

    def invalidate_peer(self, peer: str) -> None:  # noqa: B027
        """Forget a peer: it restarted, or a transfer against it failed.

        Every region of that peer is stale afterwards, which is the only defence against a
        restarted publisher handing out a virtual address that is still mapped but now holds
        something else.
        """

    # -- transfer ----------------------------------------------------------------------------

    @abstractmethod
    async def read_ranges(self, mem: MemHandle, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        """One batched one-sided READ of `ranges` out of `region` into `mem`.

        Returns when every range has landed. Raises on a failed or timed-out transfer, after
        which the local buffer holds undefined bytes and the caller must not use them.
        """

    @abstractmethod
    def close(self) -> None:
        """Deregister everything, drop every peer, and shut the engine down."""

    # -- shared policy -----------------------------------------------------------------------

    def split(self, ranges: Sequence[ReadRange]) -> list[ReadRange]:
        """`ranges` with every descriptor cut down to :attr:`max_read_bytes`."""
        out: list[ReadRange] = []
        for local, remote, nbytes in ranges:
            offset = 0
            while offset < nbytes:
                chunk = min(self.max_read_bytes, nbytes - offset)
                out.append((local + offset, remote + offset, chunk))
                offset += chunk
        return out
