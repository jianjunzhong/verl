#!/usr/bin/env python3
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
"""Single-file Ascend NPU verification & debug harness for verl's HIXL P2P backend.

The file has three kinds of content:

1. ``VERL-SECTION`` blocks: byte-for-byte copies of the verl code under test
   (``verl/plugin/platform/p2p/base.py``, ``verl/plugin/platform/p2p/hixl_backend.py`` and the
   NPU host-allocation helpers). Bugs are fixed HERE. The blocks are exported back into verl
   mechanically, so inside them:
     * a line ``# [single-file] <code>`` is ``<code>`` in verl (e.g. relative imports);
     * a line ending in ``# [single-file-only]`` does not exist in verl;
     * everything else is copied verbatim, so write it exactly as it should land in verl.
2. The HARNESS: a hardware test-suite that only drives the public ``P2PEngine`` contract. You may
   add tests and diagnostics; never weaken or delete an assertion to make the suite pass.
3. ``DEBUG LOG`` / ``HARDWARE-RESULTS`` blocks that travel back with the file.

Requirements: python >= 3.10, torch, torch_npu, CANN with the ``hixl`` python module. No verl.

Usage::

    python hixl_p2p_selftest.py --env                       # environment + HIXL API introspection
    python hixl_p2p_selftest.py --list                      # list tests
    python hixl_p2p_selftest.py                             # full suite, one subprocess per test
    python hixl_p2p_selftest.py -k contract -k peer_death   # substring filter (OR)
    python hixl_p2p_selftest.py -k prod.timeout --inproc -v --trace-hixl   # debug one test in-process
    python hixl_p2p_selftest.py --record-results            # final run: embed results into this file
    python hixl_p2p_selftest.py --export OUT_DIR            # maintainer: write VERL-SECTIONs back out

Exit code 0 means every selected test is PASS or SKIP. Per-test logs land in ``--logdir``.
"""

from __future__ import annotations

# >>>>>> DEBUG-LOG BEGIN
# Filled in by whoever debugs this on NPU. One entry per change; keep it factual and short.
#
# Environment: chip=?  CANN=?  hixl=?  torch=?  torch_npu=?  driver=?  NPUs/node=?  nodes used=?
#
# Entry template:
# [1] where: VERL-SECTION verl/plugin/platform/p2p/hixl_backend.py :: HixlEngine._xfer_ranges
#     kind: BUG-FIX | API-MISMATCH | CONTRACT-ISSUE | HARNESS-CHANGE | KNOWN-LIMITATION
#     symptom: <failing test id + exact error text / return code>
#     root cause: <what HIXL/CANN actually does; evidence: signature/doc/header/trace line>
#     fix: <what changed and why this is the minimal correct change>
#     verified by: <test ids that now pass>
#
# Open questions to answer before handing back (write the answers here):
# Q1 Does register() after the first transfer (connect) work on initiator / target? What did you choose?
# Q2 Does HixlEngine work with target and initiator in the SAME process (contract.* tests)?
# Q3 Which comm_mode values work (auto / hixl_cs / comm), and which did auto pick?
# Q4 Is the alloc_pinned_host() choice (pinned on A2/A3, malloc on A5) right for this chip?
# Q5 Does connect() block the asyncio loop, and for how long (prod.peer_death details)?
# Q6 Bandwidth numbers from bench.bandwidth, and whether they look sane for this fabric.
# Q7 Does WRITE completion guarantee remote visibility and immediate source-buffer reuse
#    (prod.write_visibility_and_buffer_reuse), and does one process support simultaneous
#    target+initiator talking to another process (prod.multi_slab_and_bidirectional_mesh)?
# <<<<<< DEBUG-LOG END

import argparse
import asyncio
import concurrent.futures
import contextlib
import dataclasses
import faulthandler
import gc
import glob
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import logging
import multiprocessing as mp
import os
import pickle
import platform
import queue
import random
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum, unique
from types import ModuleType
from typing import Any, Callable, Literal, Optional, Sequence

_LICENSE = """\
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
"""


_EXPECTED_SECTIONS = (
    "verl/plugin/platform/p2p/base.py",
    "verl/utils/device.py",
    "verl/plugin/platform/platform_npu.py",
    "verl/plugin/platform/p2p/hixl_backend.py",
)


def _extract_comment_block(text: str, begin: str, end: str) -> Optional[str]:
    pat = re.compile("^" + re.escape(begin) + "$\n(.*?)^" + re.escape(end) + "$", re.S | re.M)
    m = pat.search(text)
    if not m:
        return None
    out = []
    for ln in m.group(1).splitlines():
        if ln.startswith("# "):
            out.append(ln[2:])
        elif ln == "#":
            out.append("")
        else:
            out.append(ln)
    return "\n".join(out).strip() + "\n"


def export_sections(out_dir: str) -> list:
    """Write every VERL-SECTION back as verl source (whole files) or snippets (partial sections),
    plus ``_report/DEBUG-LOG.txt`` and ``_report/HARDWARE-RESULTS.json`` for the maintainer."""
    with open(os.path.abspath(__file__)) as f:
        full_text = f.read()
    lines = full_text.splitlines(keepends=True)
    begin = re.compile(r"^# >>>>>> VERL-SECTION BEGIN: (\S+)(?: :: (.+))?$")
    written, found_paths, i = [], [], 0
    while i < len(lines):
        m = begin.match(lines[i].rstrip("\n"))
        if not m:
            i += 1
            continue
        path, symbol = m.group(1), m.group(2)
        end = f"# <<<<<< VERL-SECTION END: {path}"
        body, i = [], i + 1
        while i < len(lines) and lines[i].rstrip("\n") != end:
            line = lines[i]
            i += 1
            if line.rstrip().endswith("# [single-file-only]"):
                continue
            body.append(re.sub(r"^(\s*)# \[single-file\] ", r"\1", line))
        if i >= len(lines):
            raise ValueError(f"Unclosed VERL-SECTION: missing {end!r}")
        found_paths.append(path)
        if symbol:
            dest = os.path.join(out_dir, "snippets", path.replace("/", "__"))
            text = f"# snippet of {path} :: {symbol}\n" + "".join(body)
        else:
            dest = os.path.join(out_dir, path)
            text = _LICENSE + "".join(body)
            compile(text, dest, "exec")  # verify exported verl module syntax immediately
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        with open(dest, "w") as f:
            f.write(text)
        written.append(dest)
    missing = [p for p in _EXPECTED_SECTIONS if p not in found_paths]
    if missing:
        raise ValueError(f"Missing VERL-SECTION(s) in {__file__}: {missing}")
    report_dir = os.path.join(out_dir, "_report")
    os.makedirs(report_dir, exist_ok=True)
    debug_log = _extract_comment_block(full_text, "# >>>>>> DEBUG-LOG BEGIN", "# <<<<<< DEBUG-LOG END")
    if debug_log is not None:
        dest = os.path.join(report_dir, "DEBUG-LOG.txt")
        with open(dest, "w") as f:
            f.write(debug_log)
        written.append(dest)
    hw_res = _extract_comment_block(full_text, "# >>>>>> HARDWARE-RESULTS BEGIN", "# <<<<<< HARDWARE-RESULTS END")
    if hw_res is not None:
        dest = os.path.join(report_dir, "HARDWARE-RESULTS.json")
        with open(dest, "w") as f:
            f.write(hw_res)
        written.append(dest)
    return written


def _early_export_dir(argv: list) -> Optional[str]:
    for idx, arg in enumerate(argv[1:], start=1):
        if arg == "--export":
            if idx + 1 >= len(argv):
                print("error: --export requires an output directory", file=sys.stderr)
                sys.exit(2)
            return argv[idx + 1]
        if arg.startswith("--export="):
            val = arg.split("=", 1)[1]
            if not val:
                print("error: --export requires an output directory", file=sys.stderr)
                sys.exit(2)
            return val
    return None


if __name__ == "__main__":
    _export_dir = _early_export_dir(sys.argv)
    if _export_dir is not None:
        # Before importing torch/torch_npu/hixl, so a returned file can be exported on any machine.
        for _path in export_sections(_export_dir):
            print(_path)
        sys.exit(0)

if "--ascend-log" in sys.argv:
    # CANN reads these at process start; children inherit them.
    os.environ.setdefault("ASCEND_GLOBAL_LOG_LEVEL", "1")
    os.environ.setdefault("ASCEND_SLOG_PRINT_TO_STDOUT", "1")

import torch

try:
    import torch_npu  # noqa: F401

    _TORCH_NPU_IMPORT_ERROR: Optional[str] = None
except Exception as _e:  # noqa: BLE001
    _TORCH_NPU_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"

try:
    import hixl

    _HIXL_IMPORT_ERROR: Optional[str] = None
except Exception as _e:  # noqa: BLE001
    _HIXL_IMPORT_ERROR = f"{type(_e).__name__}: {_e}"
    # Placeholder so the VERL-SECTION below imports; new_engine() refuses to build a HIXL engine.
    hixl = ModuleType("hixl")
    sys.modules["hixl"] = hixl


class P2PBackendRegistry:
    """Stand-in for ``verl/plugin/platform/p2p/registry.py``: registration is a no-op here."""

    @staticmethod
    def register(backend: str, vendor: Optional[str] = None):
        return lambda cls: cls


# >>>>>> VERL-SECTION BEGIN: verl/plugin/platform/p2p/base.py
"""One-sided RDMA READ / WRITE, as much of it as every platform's library agrees on.

The contract is the *intersection* of NIXL (CUDA, ROCm, and vendor NIXL builds) and asymmetric
client/server fabrics such as Ascend CANN HIXL, not their union, so that neither needs a shim
the other cannot honour:

    init -> register every local buffer -> connect_info/add_peer -> read_ranges / write_ranges -> close

Registering local buffers before connecting satisfies fabrics that exchange their memory table at
``connect`` time; symmetric fabrics such as NIXL tolerate it transparently. A remote buffer is a
:class:`RemoteRegion` -- a peer id, a base address and a length -- plus offsets into it, because
that is what every library can turn into descriptors, while none can consume another's descriptor
objects.
"""

# [single-file] from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

import torch

__all__ = ["MemHandle", "P2PEngine", "ReadRange", "RemoteRegion", "Role", "WriteRange"]

ReadRange = tuple[int, int, int]
"""``(local offset, remote offset, nbytes)``, relative to a local :class:`MemHandle` and a
:class:`RemoteRegion`."""

WriteRange = tuple[int, int, int]
"""``(local offset, remote offset, nbytes)``, relative to a local :class:`MemHandle` and a
:class:`RemoteRegion` (same tuple layout as :data:`ReadRange`)."""

Role = Literal["target", "initiator"]
"""A ``target`` exposes registered memory via :attr:`MemHandle.remote_region` and must be
reachable (binding a listening port on asymmetric fabrics); an ``initiator`` only issues
one-sided operations."""


@dataclass(frozen=True)
class RemoteRegion:
    """A registered region on a peer: everything needed to read or write any box inside it.

    Travels through the control plane (ZMQ or a Ray actor), so it holds no handles and pickles
    cleanly. It is valid only while the peer that registered it is alive and has not
    re-registered -- see :meth:`P2PEngine.invalidate_peer`.
    """

    peer: str
    """Opaque peer id: a NIXL agent name, a ``"host:port"`` endpoint string, ..."""
    addr: int
    nbytes: int
    kind: str
    """``"host"`` or ``"device"``."""
    dev_id: int = 0


class MemHandle:
    """A local registration. Backends subclass this; callers pass it back to transfer and
    unregister calls, and targets expose it to peers via :attr:`remote_region`."""

    def __init__(self, tensor: torch.Tensor, region: Optional[RemoteRegion] = None):
        self.tensor = tensor
        self.addr = tensor.data_ptr()
        self.nbytes = tensor.numel() * tensor.element_size()
        self.kind = "host" if tensor.device.type == "cpu" else "device"
        self.dev_id = 0 if tensor.device.index is None else tensor.device.index
        self._region: Optional[RemoteRegion] = region
        self._unregistered: bool = False

    @property
    def remote_region(self) -> RemoteRegion:
        """How a peer addresses this registration (valid only on a live ``target`` handle)."""
        if self._unregistered:
            raise RuntimeError("this registration has been unregistered and has no remote_region")
        if self._region is None:
            raise RuntimeError("an initiator has nothing to offer: build the target with role='target'")
        return self._region

    def _invalidate(self) -> None:
        self._region = None
        self._unregistered = True


class P2PEngine(ABC):
    """One-sided RDMA READ and WRITE over whatever fabric the platform has.

    Register slabs before connecting, address peers by byte offsets, and treat a peer id as
    opaque. ``role`` is fixed at construction because a ``target`` on asymmetric fabrics must
    bind a reachable port.
    """

    max_read_bytes = int(os.getenv("VERL_P2P_MAX_READ_BYTES", 512 << 20))
    """Largest single descriptor. Some fabrics serialise one oversized descriptor while NIXL
    pipelines better across several, so the split is shared policy rather than backend-specific."""

    def __init__(self, role: Role = "initiator", device: str = "cpu", **options: Any):
        self.role = role
        self.device = device
        self.options = options

    # -- memory ------------------------------------------------------------------------------

    @abstractmethod
    def register(self, tensor: torch.Tensor) -> MemHandle:
        """Register one local buffer. Register slabs/buckets rather than individual model
        tensors so fabrics with bounded registration tables stay within budget.

        When ``self.role == "target"``, the returned :class:`MemHandle` exposes its
        :attr:`~MemHandle.remote_region`; on an ``initiator``, accessing it raises.
        """

    @abstractmethod
    def unregister(self, mem: MemHandle) -> None:
        """Release a registration. Failure is logged, never raised: NIXL reports
        ``no available backends for mem type 'DRAM_SEG'`` on teardown in some containers."""

    def _bind_region(self, mem: MemHandle, peer: str) -> None:
        """Attach a :class:`RemoteRegion` to ``mem`` when this engine is a ``target``."""
        if self.role == "target":
            mem._region = RemoteRegion(peer, mem.addr, mem.nbytes, mem.kind, mem.dev_id)

    # -- peers -------------------------------------------------------------------------------

    @abstractmethod
    def connect_info(self) -> bytes:
        """Everything a peer needs to address this engine, exchanged out of band.

        Each distinct engine instance must produce distinct bytes (for example via a unique agent
        name or instance nonce) so peers can detect a restarted target from ``connect_info`` alone.
        """

    @abstractmethod
    def add_peer(self, info: bytes) -> str:
        """Learn a peer from its :meth:`connect_info`; returns its id, as in ``RemoteRegion.peer``."""

    def invalidate_peer(self, peer: str) -> None:  # noqa: B027
        """Forget a peer: it restarted, or a transfer against it failed.

        Every region of that peer is stale afterwards, which defends against a restarted peer
        handing out a virtual address that is still mapped but now holds different data.
        """

    # -- transfer ----------------------------------------------------------------------------

    @abstractmethod
    async def read_ranges(self, mem: MemHandle, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        """One batched one-sided READ of ``ranges`` out of ``region`` into ``mem``.

        Returns when every range has landed. Raises on a failed or timed-out transfer, after
        which the local buffer holds undefined bytes and the caller must not use them.
        """

    @abstractmethod
    async def write_ranges(self, mem: MemHandle, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        """One batched one-sided WRITE of ``ranges`` out of ``mem`` into ``region``.

        Returns only after every range has completed (hardware ACK observed), so any out-of-band
        notification sent afterwards on TCP/ZMQ cannot overtake the RDMA payload.
        """

    def quiesce(self, timeout: float = 60.0) -> None:  # noqa: B027
        """Synchronously wait up to ``timeout`` seconds for any cancelled or abandoned in-flight
        transfers to stop touching local registered buffers; raise ``RuntimeError`` if still active.
        """

    @abstractmethod
    def close(self) -> None:
        """Deregister everything, drop every peer, and shut the engine down."""

    # -- shared policy -----------------------------------------------------------------------

    def split(self, ranges: Sequence[tuple[int, int, int]]) -> list[tuple[int, int, int]]:
        """``ranges`` with every descriptor cut down to :attr:`max_read_bytes``."""
        out: list[tuple[int, int, int]] = []
        for local, remote, nbytes in ranges:
            offset = 0
            while offset < nbytes:
                chunk = min(self.max_read_bytes, nbytes - offset)
                out.append((local + offset, remote + offset, chunk))
                offset += chunk
        return out
# <<<<<< VERL-SECTION END: verl/plugin/platform/p2p/base.py


# >>>>>> VERL-SECTION BEGIN: verl/utils/device.py :: AscendHardwareVersion, get_npu_versions
@unique
class AscendHardwareVersion(IntEnum):
    NONE = 0
    A2 = 2
    A3 = 3
    A5 = 5
    MAX_VERSION = 999


def get_npu_versions() -> tuple[AscendHardwareVersion, str, str]:
    """Get the NPU chip generation, software version and CANN toolkit version.

    Returns:
        tuple[AscendHardwareVersion, str, str]: A tuple of
        (hardware_version, software_version, cann_version)

    Raises:
        RuntimeError: If unable to retrieve version information
    """
    try:
        import torch_npu

        device_name = torch_npu.npu.get_device_name()
    except Exception:
        hardware_version = AscendHardwareVersion.NONE
    else:
        if "Ascend910_95" in device_name or "Ascend950" in device_name:
            hardware_version = AscendHardwareVersion.A5
        elif "Ascend910_93" in device_name:
            hardware_version = AscendHardwareVersion.A3
        elif "Ascend910B" in device_name or "A2G" in device_name:
            hardware_version = AscendHardwareVersion.A2
        else:
            hardware_version = AscendHardwareVersion.MAX_VERSION

    # Check npu-smi software version
    try:
        result = subprocess.run(
            ["npu-smi", "info", "-t", "board", "-i", "1"], capture_output=True, text=True, check=True
        )
    except subprocess.CalledProcessError:
        # Card 1 not found (common in K8s with non-consecutive device IDs)
        # Try first device from ASCEND_VISIBLE_DEVICES env var
        visible_devices = os.environ.get("ASCEND_VISIBLE_DEVICES")
        if not visible_devices:
            raise  # Re-raise original error if env var not set

        try:
            npu_id = int(visible_devices.split(",")[0])
        except (ValueError, IndexError):
            raise  # Re-raise original error if env var format invalid

        # Retry with the first available device from K8s
        try:
            result = subprocess.run(
                ["npu-smi", "info", "-t", "board", "-i", str(npu_id)], capture_output=True, text=True, check=True
            )
        except subprocess.CalledProcessError:
            # On A3 machines with one-card-two-die, the device ID is a die index.
            # Try using the physical card index (npu_id // 2) instead.
            physical_card_id = npu_id // 2
            result = subprocess.run(
                ["npu-smi", "info", "-t", "board", "-i", str(physical_card_id)],
                capture_output=True,
                text=True,
                check=True,
            )

    # Parse software version from output
    software_version = None
    for line in result.stdout.split("\n"):
        if "Software Version" in line:
            # Extract version from line like: "Software Version : 25.3.rc1.2"
            parts = line.split(":")
            if len(parts) > 1:
                software_version = parts[1].strip().lower()
            break

    if not software_version:
        raise RuntimeError("Could not find Software Version in npu-smi output")

    # Check CANN toolkit version
    arch = platform.machine()
    if arch not in ["arm64", "aarch64", "x86_64"]:
        raise RuntimeError(f"Unsupported architecture: {arch}")

    ascend_home = os.environ.get("ASCEND_HOME_PATH", "/usr/local/Ascend/ascend-toolkit/latest")
    cann_path = os.path.join(ascend_home, f"{arch}-linux")

    if not os.path.exists(cann_path):
        raise RuntimeError(f"CANN toolkit path does not exist: {cann_path}")

    info_file = os.path.join(cann_path, "ascend_toolkit_install.info")
    if not os.path.exists(info_file):
        raise RuntimeError(f"CANN toolkit info file does not exist: {info_file}")

    # Parse version from info file
    cann_version = None
    with open(info_file) as f:
        for line in f:
            if line.startswith("version="):
                cann_version = line.split("=", 1)[1].strip().lower()
                break

    if not cann_version:
        raise RuntimeError("Could not find version in CANN toolkit info file")

    return hardware_version, software_version, cann_version
# <<<<<< VERL-SECTION END: verl/utils/device.py


# >>>>>> VERL-SECTION BEGIN: verl/plugin/platform/platform_npu.py :: PlatformNPU (Point-to-point RDMA block)
class PlatformNPU:  # [single-file-only]
    def is_available(self) -> bool:  # [single-file-only]
        return hasattr(torch, "npu") and torch.npu.is_available()  # [single-file-only]
  # [single-file-only]
    # ------------------------------------------------------------------
    # Point-to-point RDMA
    # ------------------------------------------------------------------

    def default_p2p_backend(self) -> Optional[str]:
        return "hixl"

    def alloc_pinned_host(self, nbytes: int):
        """Host memory HIXL can register, which is not the same allocation on every generation.

        A2/A3 require ``aclrtMallocHost`` memory, which is what torch_npu's ``pin_memory`` gives.
        Ascend 950 over host RoCE is the other way round: that memory cannot be registered there,
        and a plain ``malloc`` is required. ``VERL_P2P_HOST_ALLOC=pinned|malloc`` overrides the
        probe for a deployment whose protocol this does not predict.
        """
        # [single-file] from verl.utils.device import AscendHardwareVersion, get_npu_versions

        choice = os.environ.get("VERL_P2P_HOST_ALLOC")
        if choice is None:
            try:
                hardware_version, _software, _cann = get_npu_versions()
            except Exception as e:
                logger.warning("Could not read the NPU generation (%s); allocating pinned host memory", e)
                hardware_version = AscendHardwareVersion.NONE
            choice = "malloc" if hardware_version == AscendHardwareVersion.A5 else "pinned"
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=choice == "pinned" and self.is_available())
# <<<<<< VERL-SECTION END: verl/plugin/platform/platform_npu.py


# >>>>>> VERL-SECTION BEGIN: verl/plugin/platform/p2p/hixl_backend.py
"""Ascend HIXL backend (``hixl``, CANN >= 8.5): the NPU default.

Checked against CANN's ``hixl_py.cc`` bindings and ``HixlServer::Initialize``:

* Asymmetric server/client role: HIXL listens only when ``local_engine`` carries ``port > 0``.
  Passing ``port == 0`` creates a pure client that never registers server processors, so a
  ``role="target"`` engine binds a real free port while ``role="initiator"`` omits the port.
* Registration order: all local memory must be registered before ``connect()``. :meth:`add_peer`
  therefore only records the peer, and ``connect()`` is deferred to the first transfer.
* Status enum: ``get_transfer_status`` returns ``WAITING``, ``COMPLETED``, ``TIMEOUT`` or
  ``FAILED`` (there is no ``DONE``), and HIXL frees the request record once a terminal status is
  observed.
* Timeout & cancellation safety: an overdue or cancelled ``WAITING`` transfer may still be
  DMA-touching the local buffer. On timeout we ``disconnect`` the peer to tear down the link,
  drain/track the orphan request handle until HIXL observes a terminal state, and raise
  :class:`TimeoutError`; on cancellation we park the handle so :meth:`quiesce` can wait for it
  before the caller reuses or frees registered buffers.
"""

# [single-file] from __future__ import annotations

import asyncio
import concurrent.futures
import json
import logging
import os
import pickle
import socket
import time
import uuid
from typing import Any, Literal, Optional, Sequence

import hixl
import torch

# [single-file] from .base import MemHandle, P2PEngine, ReadRange, RemoteRegion, Role, WriteRange
# [single-file] from .registry import P2PBackendRegistry

logger = logging.getLogger(__name__)

__all__ = ["HixlEngine"]

_TERMINAL_FAIL = frozenset({"FAILED", "TIMEOUT"})


def _default_host() -> str:
    env_host = os.environ.get("VERL_P2P_HOST")
    if env_host:
        return env_host.strip("[]")
    try:
        import ray

        if ray.is_initialized():
            ip = ray.util.get_node_ip_address().strip("[]")
            if ip and ip != "127.0.0.1":
                return ip
    except Exception:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            return sock.getsockname()[0]
    except OSError:
        pass
    try:
        return socket.gethostbyname(socket.gethostname())
    except OSError:
        return "127.0.0.1"


def _pick_free_port(host: str) -> int:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    bind_host = "::" if family == socket.AF_INET6 else ""
    try:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, 0))
            return int(sock.getsockname()[1])
    except OSError:
        with socket.socket(family, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, 0))
            return int(sock.getsockname()[1])


def _format_endpoint(host: str, port: int = 0) -> str:
    clean = host.strip("[]")
    wrapped = f"[{clean}]" if ":" in clean else clean
    return f"{wrapped}:{port}" if port > 0 else wrapped


def _status_name(status: Any) -> str:
    name = getattr(status, "name", None)
    if name is not None:
        return str(name)
    return str(status).split(".")[-1]


def _normalize_hixl_options(raw: Optional[dict[str, Any]], comm_mode: str = "auto") -> dict[str, str]:
    opts: dict[str, str] = {}
    for key, val in (raw or {}).items():
        if val is None:
            continue
        opts[str(key)] = json.dumps(val, separators=(",", ":")) if isinstance(val, dict | list) else str(val)

    lcr_key = getattr(hixl, "OPTION_LOCAL_COMM_RES", "LocalCommRes")
    grc_key = getattr(hixl, "OPTION_GLOBAL_RESOURCE_CONFIG", "GlobalResourceConfig")
    if comm_mode == "comm" or lcr_key in opts or grc_key in opts:
        return opts

    if comm_mode == "hixl_cs":
        opts[lcr_key] = '{"version":"1.3"}'
        return opts

    # Auto-enable HixlCS (version 1.3, removing the 512-link comm-domain limit) when supported.
    get_cap = getattr(hixl, "get_capability", None)
    feat_type = getattr(getattr(hixl, "FeatureType", None), "CLIENT_SERVER_COMM", None)
    feat_ok = getattr(hixl, "FEATURE_SUPPORTED", 1)
    if callable(get_cap) and feat_type is not None:
        try:
            ret, supported = get_cap(feat_type)
            if ret == hixl.SUCCESS and supported == feat_ok:
                opts[lcr_key] = '{"version":"1.3"}'
        except Exception as e:
            logger.debug("HIXL get_capability(CLIENT_SERVER_COMM) probe skipped: %s", e)
    return opts


class _HixlMem(MemHandle):
    def __init__(self, engine, tensor: torch.Tensor):
        super().__init__(tensor)
        mem_type = hixl.MemType.MEM_HOST if self.kind == "host" else hixl.MemType.MEM_DEVICE
        ret, handle = engine.register_mem(hixl.MemDesc(self.addr, self.nbytes), mem_type)
        if ret != hixl.SUCCESS:
            raise RuntimeError(f"HIXL register_mem({self.nbytes} bytes, {mem_type}) failed: code={ret}")
        self.handle = handle


@P2PBackendRegistry.register("hixl")
class HixlEngine(P2PEngine):
    """One CANN ``hixl.Hixl`` engine implementing :class:`P2PEngine`.

    Args:
        role: ``target`` binds a non-zero TCP port so HIXL starts its server processors;
            ``initiator`` stays client-only.
        device: Where this engine's buffers live (``"cpu"`` or ``"npu"``).
        host: Reachable IP of this node; defaults to ``VERL_P2P_HOST`` or an auto-detected
            non-loopback IP.
        port: Explicit target port; ``0`` picks a free port when ``role == "target"``.
        hixl_options: String key-value options forwarded to ``Hixl.initialize``.
        comm_mode: ``"auto"`` (default, probes ``CLIENT_SERVER_COMM``), ``"hixl_cs"``, or ``"comm"``.
        connect_timeout: Link establishment / teardown timeout in seconds (defaults to
            ``VERL_P2P_CONNECT_TIMEOUT`` or ``60.0``).
        xfer_timeout: Soft deadline in seconds for one batched transfer before disconnecting the
            peer (defaults to ``VERL_P2P_XFER_TIMEOUT`` or ``300.0``).
        orphan_drain_timeout: Extra seconds after ``xfer_timeout`` to poll an abandoned handle so
            HIXL can release its internal request record once ``disconnect`` aborts the DMA
            (defaults to ``VERL_P2P_HIXL_ORPHAN_DRAIN`` or ``5.0``).
    """

    def __init__(
        self,
        role: Role = "initiator",
        device: str = "cpu",
        host: Optional[str] = None,
        port: int = 0,
        hixl_options: Optional[dict[str, Any]] = None,
        comm_mode: str = "auto",
        connect_timeout: float = float(os.getenv("VERL_P2P_CONNECT_TIMEOUT", 60.0)),
        xfer_timeout: float = float(os.getenv("VERL_P2P_XFER_TIMEOUT", 300.0)),
        orphan_drain_timeout: float = float(os.getenv("VERL_P2P_HIXL_ORPHAN_DRAIN", 5.0)),
        local_rank: Optional[int] = None,  # accepted for symmetry with NixlEngine
        **options: Any,
    ):
        super().__init__(role=role, device=device, local_rank=local_rank, **options)
        self.host = (host or _default_host()).strip("[]")
        if role == "target":
            self.port = int(port) if int(port) > 0 else _pick_free_port(self.host)
        else:
            self.port = 0
        self.endpoint = _format_endpoint(self.host, self.port)
        self._instance_id = uuid.uuid4().hex[:8]
        self.connect_timeout_ms = max(1, int(connect_timeout * 1000))
        self.xfer_timeout = xfer_timeout
        self.orphan_drain_timeout = max(0.0, orphan_drain_timeout)

        self._npu_device: Optional[int] = None
        if hasattr(torch, "npu") and torch.npu.is_available():
            # Ensure the active ACL primary context exists on this thread before HIXL captures it.
            self._npu_device = int(torch.npu.current_device())
            torch.zeros(1, device=f"npu:{self._npu_device}")

        init_opts = _normalize_hixl_options(hixl_options, comm_mode=comm_mode)
        self.engine = hixl.Hixl()
        ret = self.engine.initialize(self.endpoint, init_opts)
        if ret != hixl.SUCCESS:
            raise RuntimeError(f"HIXL initialize({self.endpoint}, {init_opts}) failed: code={ret}")

        self.mems: list[_HixlMem] = []
        self._known_peers: dict[str, str] = {}
        self._connected: set[str] = set()
        self._active_handles: set[int] = set()
        self._orphan_handles: set[int] = set()
        self._inflight_futs: set[concurrent.futures.Future] = set()
        self._executor: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._closed = False

    # -- memory ------------------------------------------------------------------------------

    def register(self, tensor: torch.Tensor) -> _HixlMem:
        mem = _HixlMem(self.engine, tensor)
        if self.port > 0:
            self._bind_region(mem, self.endpoint)
        self.mems.append(mem)
        return mem

    def unregister(self, mem: _HixlMem) -> None:
        try:
            ret = self.engine.deregister_mem(mem.handle)
            if ret != hixl.SUCCESS:
                logger.warning("HIXL deregister_mem(%s) returned code=%s, continuing", mem.handle, ret)
        except Exception as e:
            logger.warning("HIXL deregister_mem failed, continuing: %s", e)
        mem._invalidate()
        if mem in self.mems:
            self.mems.remove(mem)

    # -- peers -------------------------------------------------------------------------------

    def connect_info(self) -> bytes:
        # Include a per-instance nonce so a restarted target reusing the same ip:port still
        # produces distinct connect_info bytes.
        return pickle.dumps((self.endpoint, self._instance_id))

    def add_peer(self, info: bytes) -> str:
        unpacked = pickle.loads(info)
        if isinstance(unpacked, tuple) and len(unpacked) == 2:
            peer, instance_id = str(unpacked[0]), str(unpacked[1])
        else:
            peer, instance_id = str(unpacked), ""
        prev_id = self._known_peers.get(peer)
        if prev_id is not None and prev_id != instance_id and peer in self._connected:
            # Peer restarted on the same endpoint: drop the cached link so the next transfer reconnects.
            self._disconnect_peer(peer)
        self._known_peers[peer] = instance_id
        return peer

    def _disconnect_peer(self, peer: str) -> None:
        if peer in self._connected:
            self._connected.discard(peer)
            if not self._closed:
                try:
                    self.engine.disconnect(peer, timeout_in_millis=self.connect_timeout_ms)
                except Exception as e:
                    logger.warning("HIXL disconnect(%s) failed, continuing: %s", peer, e)

    def invalidate_peer(self, peer: str) -> None:
        self._known_peers.pop(peer, None)
        self._disconnect_peer(peer)

    def _ensure_connected(self, peer: str) -> None:
        if peer in self._connected:
            return
        host_part, _, port_part = peer.rpartition(":")
        if not host_part or not port_part.isdigit() or int(port_part) <= 0:
            raise RuntimeError(f"HIXL peer {peer!r} has no listening port; build the target with role='target'")
        ret = self.engine.connect(peer, timeout_in_millis=self.connect_timeout_ms)
        already = getattr(hixl, "ALREADY_CONNECTED", None)
        if ret != hixl.SUCCESS and (already is None or ret != already):
            raise RuntimeError(f"HIXL connect({peer}) failed: code={ret}")
        self._connected.add(peer)

    # -- orphan drain & transfer -------------------------------------------------------------

    def _reap_orphans(self, include_active: bool = False) -> None:
        candidates = set(self._orphan_handles)
        if include_active:
            candidates |= self._active_handles
        if not candidates or self._closed or not hasattr(self.engine, "get_transfer_status"):
            return
        param_invalid = getattr(hixl, "PARAM_INVALID", None)
        for handle in list(candidates):
            try:
                ret, st = self.engine.get_transfer_status(handle)
            except Exception:
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)
                continue
            if (param_invalid is not None and ret == param_invalid) or ret != hixl.SUCCESS:
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)
            elif _status_name(st) != "WAITING":
                self._orphan_handles.discard(handle)
                self._active_handles.discard(handle)

    async def _drain_orphan(self, handle: int) -> None:
        if self.orphan_drain_timeout <= 0 or not hasattr(self.engine, "get_transfer_status"):
            return
        param_invalid = getattr(hixl, "PARAM_INVALID", None)
        end = time.monotonic() + self.orphan_drain_timeout
        while time.monotonic() < end:
            try:
                ret, st = self.engine.get_transfer_status(handle)
            except Exception:
                self._orphan_handles.discard(handle)
                return
            if (param_invalid is not None and ret == param_invalid) or ret != hixl.SUCCESS:
                self._orphan_handles.discard(handle)
                return
            if _status_name(st) != "WAITING":
                self._orphan_handles.discard(handle)
                return
            await asyncio.sleep(0.001)

    def quiesce(self, timeout: float = 60.0) -> None:
        """Wait for cancelled/abandoned HIXL transfers to leave ``WAITING`` before reusing buffers."""
        deadline = time.monotonic() + max(0.0, timeout)
        while True:
            self._reap_orphans(include_active=True)
            pending_futs = set(self._inflight_futs)
            if not self._orphan_handles and not self._active_handles and not pending_futs:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                n = len(self._orphan_handles | self._active_handles) + len(pending_futs)
                raise RuntimeError(f"HIXL transfers still running after {timeout}s ({n} handle(s))")
            if pending_futs and not self._orphan_handles and not self._active_handles:
                concurrent.futures.wait(pending_futs, timeout=remaining)
            else:
                time.sleep(min(0.001, remaining))

    async def _xfer_ranges(
        self,
        op: Literal["READ", "WRITE"],
        mem: _HixlMem,
        region: RemoteRegion,
        ranges: Sequence[tuple[int, int, int]],
    ) -> None:
        ranges = self.split(ranges)
        if not ranges:
            return
        if region.peer not in self._known_peers:
            raise RuntimeError(f"HIXL: peer {region.peer} is unknown; add_peer() before {op.lower()}ing")

        self._reap_orphans()
        self._ensure_connected(region.peer)
        hixl_op = hixl.TransferOp.READ if op == "READ" else hixl.TransferOp.WRITE
        descs = [
            hixl.TransferOpDesc(local_addr=mem.addr + lo, remote_addr=region.addr + ro, len=n) for lo, ro, n in ranges
        ]

        if hasattr(self.engine, "transfer_async"):
            ret, req = self.engine.transfer_async(region.peer, hixl_op, descs)
            if ret != hixl.SUCCESS:
                self.invalidate_peer(region.peer)
                raise RuntimeError(f"HIXL transfer_async {op} against {region.peer} failed: code={ret}")

            self._active_handles.add(req)
            terminal = False
            deadline = time.monotonic() + self.xfer_timeout if self.xfer_timeout > 0 else None
            param_invalid = getattr(hixl, "PARAM_INVALID", None)
            try:
                while True:
                    if req not in self._active_handles:
                        # Already drained by a synchronous quiesce() after cancellation.
                        terminal = True
                        return
                    ret, st = self.engine.get_transfer_status(req)
                    if param_invalid is not None and ret == param_invalid:
                        terminal = True
                        self.invalidate_peer(region.peer)
                        raise RuntimeError(f"HIXL transfer record for {region.peer} disappeared before COMPLETED")
                    if ret != hixl.SUCCESS:
                        terminal = True
                        self.invalidate_peer(region.peer)
                        raise RuntimeError(f"HIXL get_transfer_status({region.peer}) failed: code={ret}")

                    name = _status_name(st)
                    if name == "COMPLETED":
                        terminal = True
                        return
                    if name in _TERMINAL_FAIL:
                        terminal = True
                        self.invalidate_peer(region.peer)
                        if name == "TIMEOUT":
                            raise TimeoutError(f"HIXL {op} against {region.peer} reported status=TIMEOUT")
                        raise RuntimeError(f"HIXL {op} against {region.peer} failed: status={name}")
                    if name != "WAITING":
                        terminal = True
                        self.invalidate_peer(region.peer)
                        raise RuntimeError(f"HIXL {op} against {region.peer} returned unexpected status={name!r}")

                    if deadline is not None and time.monotonic() > deadline:
                        self._active_handles.discard(req)
                        self._orphan_handles.add(req)
                        terminal = True
                        self.invalidate_peer(region.peer)
                        await self._drain_orphan(req)
                        raise TimeoutError(f"HIXL {op} against {region.peer} took longer than {self.xfer_timeout}s")
                    await asyncio.sleep(0.0005)
            finally:
                self._active_handles.discard(req)
                if not terminal:
                    self._orphan_handles.add(req)

        # Fallback for older CANN builds that expose only blocking transfer_sync: pin to a single
        # worker thread so the ACL context stays attached across transfers.
        if self._executor is None:
            npu_dev = self._npu_device

            def _init_worker() -> None:
                if npu_dev is not None and hasattr(torch, "npu"):
                    torch.npu.set_device(npu_dev)

            self._executor = concurrent.futures.ThreadPoolExecutor(
                max_workers=1, thread_name_prefix="verl-p2p-hixl", initializer=_init_worker
            )
        timeout_ms = max(1, int(self.xfer_timeout * 1000)) if self.xfer_timeout > 0 else 600_000
        fut = self._executor.submit(
            self.engine.transfer_sync, region.peer, hixl_op, descs, timeout_in_millis=timeout_ms
        )
        self._inflight_futs.add(fut)
        fut.add_done_callback(self._inflight_futs.discard)
        ret = await asyncio.wrap_future(fut)
        if ret != hixl.SUCCESS:
            self.invalidate_peer(region.peer)
            raise RuntimeError(f"HIXL transfer_sync {op} against {region.peer} failed: code={ret}")

    async def read_ranges(self, mem: _HixlMem, region: RemoteRegion, ranges: Sequence[ReadRange]) -> None:
        await self._xfer_ranges("READ", mem, region, ranges)

    async def write_ranges(self, mem: _HixlMem, region: RemoteRegion, ranges: Sequence[WriteRange]) -> None:
        await self._xfer_ranges("WRITE", mem, region, ranges)

    def close(self) -> None:
        if self._closed:
            return
        for peer in list(self._connected):
            self._disconnect_peer(peer)
        self._known_peers.clear()
        self._reap_orphans(include_active=True)
        self._orphan_handles.clear()
        self._active_handles.clear()
        for mem in list(self.mems):
            self.unregister(mem)
        if self._executor is not None:
            self._executor.shutdown(wait=True)
            self._executor = None
        self._closed = True
        try:
            self.engine.finalize()
        except Exception as e:
            logger.warning("HIXL finalize(%s) failed, continuing: %s", self.endpoint, e)
# <<<<<< VERL-SECTION END: verl/plugin/platform/p2p/hixl_backend.py


# ================================================================================================
# HARNESS. Add tests/diagnostics freely; never weaken or delete an assertion to get a PASS.
# Log every change below this line in the DEBUG LOG as HARNESS-CHANGE.
# ================================================================================================

log = logging.getLogger("hixl_selftest")

MiB = 1 << 20
BOX = MiB
BOXES = 32
VIEW_OFFSET = 4099  # odd byte offset used for "tensor view" registrations
VIEW_ALIGNED_OFFSET = 65536  # 64 KiB aligned offset inside a larger allocation
RESULT_MARK = "@@RESULT@@ "


class SkipTest(Exception):
    pass


@dataclass
class Cfg:
    backend: str = "hixl"
    device: str = "auto"
    devices: Optional[list] = None
    timeout_scale: float = 1.0
    trace: bool = False
    verbose: bool = False
    big: bool = False
    verl_src: Optional[str] = None
    engine_kw: Optional[dict] = None


CFG = Cfg()
DEV: "_Device" = None  # type: ignore[assignment]
_CURRENT_TEST: Optional[str] = None


# ---------------------------------------------------------------- device abstraction


class _Device:
    """npu (the real target), cuda (harness self-check with --backend nixl), cpu (fake-hixl self-check)."""

    def __init__(self, name: str):
        self.name = name
        self.mod = getattr(torch, name) if name in ("npu", "cuda") else None

    def count(self) -> int:
        return self.mod.device_count() if self.mod is not None else 1

    def set(self, idx: int) -> None:
        if self.mod is not None:
            self.mod.set_device(idx)

    def current(self) -> int:
        return self.mod.current_device() if self.mod is not None else 0

    def sync(self, idx: Optional[int] = None) -> None:
        if self.mod is not None:
            self.mod.synchronize(idx)

    def torch_device(self, idx: Optional[int] = None) -> torch.device:
        if self.mod is None:
            return torch.device("cpu")
        return torch.device(self.name, self.current() if idx is None else idx)

    def alloc_host(self, nbytes: int) -> torch.Tensor:
        """What verl uses for RDMA host slabs: ``platform.alloc_pinned_host``."""
        if self.name == "npu":
            return PlatformNPU().alloc_pinned_host(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=self.mod is not None)

    def alloc_dev(self, nbytes: int, idx: Optional[int] = None) -> torch.Tensor:
        return torch.empty(nbytes, dtype=torch.uint8, device=self.torch_device(idx))


def _resolve_device(name: str) -> str:
    if name != "auto":
        return name
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _setup(cfg: dict) -> None:
    global CFG, DEV
    CFG = Cfg(**cfg)
    logging.basicConfig(
        level=logging.DEBUG if CFG.verbose else logging.INFO,
        format="%(asctime)s pid=%(process)d %(name)s %(levelname)s %(message)s",
        force=True,
    )
    DEV = _Device(_resolve_device(CFG.device))
    if not CFG.devices:
        CFG.devices = list(range(DEV.count()))
    if CFG.verl_src and CFG.verl_src not in sys.path:
        sys.path.insert(0, CFG.verl_src)
    if CFG.trace and CFG.backend == "hixl" and _HIXL_IMPORT_ERROR is None:
        _install_hixl_trace()


def _scaled(seconds: float) -> float:
    return seconds * CFG.timeout_scale


def _d(i: int) -> int:
    """The i-th selected device (wraps around)."""
    return CFG.devices[i % len(CFG.devices)]


def _need_devices(n: int) -> None:
    if len(CFG.devices) < n:
        raise SkipTest(f"needs >= {n} devices, have {len(CFG.devices)} ({CFG.devices})")


def _placement(placement: str) -> tuple[int, int]:
    """(target device, initiator device) for a cross-process test."""
    if placement == "same_device" or len(CFG.devices) < 2:
        return _d(0), _d(0)
    return _d(0), _d(1)


# ---------------------------------------------------------------- HIXL call tracing (--trace-hixl)

_T0 = time.monotonic()


def rc_name(rc: Any) -> str:
    """``0`` -> ``0(SUCCESS)``, using every upper-case int constant the hixl module exports."""
    if _HIXL_IMPORT_ERROR is not None or not isinstance(rc, int) or isinstance(rc, bool):
        return repr(rc)
    names = [
        k
        for k in dir(hixl)
        if k.isupper()
        and not k.startswith(("FEATURE_", "OPTION_"))
        and isinstance(getattr(hixl, k), int)
        and getattr(hixl, k) == rc
    ]
    return f"{rc}({'|'.join(names)})" if names else str(rc)


def _fmt_obj(obj: Any) -> str:
    if isinstance(obj, (list, tuple)) and obj and hasattr(obj[0], "len"):
        head = ", ".join(_fmt_obj(o) for o in obj[:2])
        return f"[{len(obj)} descs: {head}{', ...' if len(obj) > 2 else ''}]"
    if all(hasattr(obj, a) for a in ("local_addr", "remote_addr", "len")):
        return f"Op(l={obj.local_addr:#x}, r={obj.remote_addr:#x}, n={obj.len})"
    if all(hasattr(obj, a) for a in ("addr", "len")) and not isinstance(obj, (int, str)):
        return f"Mem(a={obj.addr:#x}, n={obj.len})"
    if isinstance(obj, int) and not isinstance(obj, bool):
        return str(obj) if abs(obj) < 1 << 20 else hex(obj)
    if isinstance(obj, tuple):
        return "(" + ", ".join(_fmt_obj(o) for o in obj) + ")"
    text = repr(obj)
    return text if len(text) < 160 else text[:157] + "..."


def _fmt_ret(out: Any) -> str:
    """HIXL calls return ``rc`` or ``(rc, value)``: name the return code."""
    if isinstance(out, int) and not isinstance(out, bool):
        return rc_name(out)
    if isinstance(out, tuple) and out and isinstance(out[0], int):
        return "(" + ", ".join([rc_name(out[0])] + [_fmt_obj(o) for o in out[1:]]) + ")"
    return _fmt_obj(out)


def _trace(msg: str) -> None:
    sys.stderr.write(f"[hixl-trace pid={os.getpid()} tid={threading.get_ident() % 100000} +{time.monotonic() - _T0:.3f}s] {msg}\n")
    sys.stderr.flush()


class _TracedHixl:
    """Delegates to a real ``hixl.Hixl`` and logs every call (status polls only on change)."""

    def __init__(self, real_cls, *args, **kwargs):
        object.__setattr__(self, "_real", real_cls(*args, **kwargs))
        object.__setattr__(self, "_tag", f"Hixl#{id(self) & 0xFFFF:04x}")
        object.__setattr__(self, "_last", {})

    def __getattr__(self, name):
        attr = getattr(self._real, name)
        if not callable(attr):
            return attr

        def call(*args, **kwargs):
            shown = ", ".join([_fmt_obj(a) for a in args] + [f"{k}={_fmt_obj(v)}" for k, v in kwargs.items()])
            t0 = time.monotonic()
            try:
                out = attr(*args, **kwargs)
            except BaseException as e:
                _trace(f"{self._tag}.{name}({shown}) RAISED {e!r} after {1e3 * (time.monotonic() - t0):.1f}ms")
                raise
            if name == "get_transfer_status":
                key, val = (args[0] if args else None), _fmt_ret(out)
                if self._last.get(key) == val:
                    return out
                self._last[key] = val
            _trace(f"{self._tag}.{name}({shown}) -> {_fmt_ret(out)} [{1e3 * (time.monotonic() - t0):.1f}ms]")
            return out

        return call


def _install_hixl_trace() -> None:
    if getattr(hixl, "_selftest_traced", False):
        return
    real_cls = hixl.Hixl
    hixl._selftest_real_Hixl = real_cls
    hixl.Hixl = lambda *a, **k: _TracedHixl(real_cls, *a, **k)
    if callable(getattr(hixl, "get_capability", None)):
        real_cap = hixl.get_capability
        hixl._selftest_real_get_capability = real_cap

        def get_capability(*a, **k):
            out = real_cap(*a, **k)
            _trace(f"hixl.get_capability({', '.join(map(_fmt_obj, a))}) -> {_fmt_ret(out)}")
            return out

        hixl.get_capability = get_capability
    hixl._selftest_traced = True


# ---------------------------------------------------------------- data helpers


def pattern(nbytes: int, seed: int) -> torch.Tensor:
    """Deterministic bytes in which every 1 MiB box differs, so misplaced boxes are caught."""
    gen = torch.Generator().manual_seed(seed)
    base = torch.randint(0, 256, (MiB,), dtype=torch.uint8, generator=gen)
    rows = (torch.arange((nbytes + MiB - 1) // MiB) % 256).to(torch.uint8).view(-1, 1)
    return (base.view(1, -1) + rows).view(-1)[:nbytes].clone()


def check_equal(got: torch.Tensor, exp: torch.Tensor, what: str) -> None:
    got, exp = got.detach().cpu().reshape(-1), exp.detach().cpu().reshape(-1)
    if got.numel() != exp.numel():
        raise AssertionError(f"{what}: size {got.numel()} != expected {exp.numel()}")
    if torch.equal(got, exp):
        return
    bad = (got != exp).nonzero().view(-1)
    first, last = int(bad[0]), int(bad[-1])
    hints = []
    if int(got[bad].count_nonzero()) == 0:
        hints.append("every wrong byte is 0: the data probably never landed")
    window = exp[max(0, first - 4096) : first + 4096]
    probe = got[first : first + 16]
    if probe.numel() == 16:
        for shift in range(-4096, 4097):
            lo = first + shift - max(0, first - 4096)
            if 0 <= lo and lo + 16 <= window.numel() and shift and torch.equal(window[lo : lo + 16], probe):
                hints.append(f"got[{first}:] equals expected[{first + shift}:] (shifted by {shift} bytes)")
                break
    raise AssertionError(
        f"{what}: {bad.numel()}/{got.numel()} bytes differ, first at {first}, last at {last}; "
        f"got[{first}:+8]={got[first : first + 8].tolist()} expected={exp[first : first + 8].tolist()}"
        + (f"; hints: {'; '.join(hints)}" if hints else "")
    )


def check_untouched(got: torch.Tensor, base: torch.Tensor, spans: Sequence[tuple[int, int]], what: str) -> None:
    """Bytes outside ``spans`` (offset, nbytes) must still equal ``base``."""
    got, base = got.detach().cpu().reshape(-1), base.detach().cpu().reshape(-1)
    mask = torch.ones(got.numel(), dtype=torch.bool)
    for off, n in spans:
        mask[off : off + n] = False
    if bool(mask.any()):
        check_equal(got[mask], base[mask], f"{what} (bytes outside the transferred ranges; offsets are masked indices)")


def reverse_every_other(nboxes: int, box: int = BOX) -> list[tuple[int, int, int]]:
    """Every other box, in reverse order: a plan that is neither sorted nor dense."""
    return [(i * box, (nboxes - 1 - i) * box, box) for i in range(0, nboxes, 2)]


def make_buf(kind: str, nbytes: int, seed: Optional[int], dev_idx: Optional[int] = None) -> torch.Tensor:
    """kind: host (platform.alloc_pinned_host) | host_pinned | host_malloc | device | device_view | device_view_aligned."""
    if kind == "host":
        t = DEV.alloc_host(nbytes)
    elif kind == "host_pinned":
        t = torch.empty(nbytes, dtype=torch.uint8, pin_memory=DEV.mod is not None)
    elif kind == "host_malloc":
        t = torch.empty(nbytes, dtype=torch.uint8)
    elif kind == "device":
        t = DEV.alloc_dev(nbytes, dev_idx)
    elif kind == "device_view":
        t = DEV.alloc_dev(nbytes + VIEW_OFFSET, dev_idx)[VIEW_OFFSET:]
    elif kind == "device_view_aligned":
        t = DEV.alloc_dev(nbytes + VIEW_ALIGNED_OFFSET, dev_idx)[VIEW_ALIGNED_OFFSET:]
    else:
        raise ValueError(f"unknown buffer kind {kind!r}")
    if seed is None:
        t.zero_()
    else:
        t.copy_(pattern(nbytes, seed))
    DEV.sync(dev_idx)
    return t


def xfer(eng, op: str, mem, region, ranges) -> None:
    coro = eng.read_ranges(mem, region, ranges) if op == "READ" else eng.write_ranges(mem, region, ranges)
    asyncio.run(coro)


def assert_idle(eng, what: str = "") -> None:
    """No transfer handle may be left behind once every awaited transfer returned."""
    left = {a: len(getattr(eng, a)) for a in ("_active_handles", "_orphan_handles", "_orphans", "_inflight_futs") if getattr(eng, a, None)}
    if left:
        raise AssertionError(f"{what or 'engine'} not idle after transfers completed: {left}")


def expect_error(fn: Callable[[], Any], what: str) -> str:
    try:
        fn()
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {e}"
    raise AssertionError(f"{what}: expected an exception, the call succeeded")


def outcome(fn: Callable[[], Any]) -> str:
    """``"ok"`` or the exception text; for probes that record behaviour."""
    try:
        fn()
        return "ok"
    except Exception as e:  # noqa: BLE001
        return f"error: {type(e).__name__}: {str(e)[:300]}"


def _proc_counts() -> dict:
    out = {"threads": threading.active_count()}
    with contextlib.suppress(OSError):
        out["fds"] = len(os.listdir("/proc/self/fd"))
        out["os_threads"] = len(os.listdir("/proc/self/task"))
    return out


@contextlib.contextmanager
def watchdog(seconds: float, what: str):
    """Fail the current test (not just time it out) when ``what`` hangs, with all thread stacks.

    Runs the guarded code on the calling thread, so thread-bound device contexts are not disturbed.
    """
    done = threading.Event()

    def fire():
        if done.wait(seconds):
            return
        sys.stderr.write(f"\n!!! HANG: {what} still running after {seconds:.0f}s; thread stacks:\n")
        faulthandler.dump_traceback(file=sys.stderr, all_threads=True)
        _emit_result({"id": _CURRENT_TEST, "status": "FAIL", "msg": f"HANG: {what} still running after {seconds:.0f}s"})
        os._exit(3)

    threading.Thread(target=fire, daemon=True, name="selftest-watchdog").start()
    t0 = time.monotonic()
    try:
        yield
    finally:
        done.set()
        log.debug("%s took %.3fs", what, time.monotonic() - t0)


async def measure_loop_stall(coro):
    """Await ``coro`` while a heartbeat measures the longest asyncio-loop stall it caused."""
    stall, stop = [0.0], [False]

    async def heartbeat():
        last = time.monotonic()
        while not stop[0]:
            await asyncio.sleep(0.02)
            now = time.monotonic()
            stall[0] = max(stall[0], now - last - 0.02)
            last = now

    hb = asyncio.ensure_future(heartbeat())
    await asyncio.sleep(0.05)
    try:
        result = await coro
        return result, stall[0]
    except BaseException as e:
        e.loop_stall = stall[0]  # type: ignore[attr-defined]
        raise
    finally:
        stop[0] = True
        await hb


# ---------------------------------------------------------------- engines


_NIXL_IGNORED_KW = ("port", "host", "comm_mode", "connect_timeout", "orphan_drain_timeout", "hixl_options")


def new_engine(role: str, dev_idx: Optional[int] = None, **kw):
    """Build an engine the way ``platform.new_p2p_engine`` does (``device=platform.device_name``)."""
    kw = {**(CFG.engine_kw or {}), **kw}
    if CFG.backend == "hixl":
        if _HIXL_IMPORT_ERROR is not None:
            raise RuntimeError(f"cannot import hixl: {_HIXL_IMPORT_ERROR}")
        return HixlEngine(role=role, device=DEV.name, local_rank=dev_idx, **kw)
    if CFG.backend == "nixl":
        from verl.plugin.platform.p2p.nixl_backend import NixlEngine

        for key in _NIXL_IGNORED_KW:
            kw.pop(key, None)
        return NixlEngine(role=role, device=DEV.name, local_rank=dev_idx, **kw)
    raise ValueError(f"unknown backend {CFG.backend!r}")


@contextlib.contextmanager
def inproc_pair(**kw):
    """Target and initiator in this process on the first device, like test_p2p_contract_on_gpu.py."""
    DEV.set(_d(0))
    target = new_engine("target", _d(0), **kw)
    initiator = None
    try:
        initiator = new_engine("initiator", _d(0), **kw)
        yield target, initiator
    finally:
        if initiator is not None:
            initiator.close()
        target.close()


# ---------------------------------------------------------------- remote target process


def _target_server_main(cfg: dict, dev_idx: int, slabs: list, eng_kw: dict, cmd_q, rep_q) -> None:
    """A target engine in its own process; serves commands until "exit" (or until it is killed)."""
    state: dict[str, Any] = {"eng": None, "bufs": {}, "mems": {}, "spec": {}}
    try:
        _setup(cfg)
        faulthandler.enable(all_threads=True)
        DEV.set(dev_idx)

        def build(port: int = 0):
            kw = dict(eng_kw)
            if port:
                kw["port"] = port
            return new_engine("target", dev_idx, **kw)

        def add_slab(name, kind, nbytes, seed):
            state["bufs"][name] = make_buf(kind, nbytes, seed, dev_idx)
            state["spec"][name] = [kind, nbytes, seed]

        def register(name):
            mem = state["eng"].register(state["bufs"][name])
            state["mems"][name] = mem
            return mem.remote_region

        def hello():
            eng = state["eng"]
            regions = {name: register(name) for name in state["bufs"]}  # register before connect_info()
            return {
                "info": eng.connect_info(),
                "regions": regions,
                "endpoint": getattr(eng, "endpoint", getattr(eng, "name", None)),
                "pid": os.getpid(),
            }

        state["eng"] = build()
        for slab in slabs:
            add_slab(*slab)
        rep_q.put(("ok", hello()))

        while True:
            cmd, *args = cmd_q.get()
            try:
                out: Any = None
                if cmd == "get":
                    name, off, n = args
                    DEV.sync(dev_idx)
                    out = state["bufs"][name][off : off + n].cpu().numpy().tobytes()
                elif cmd == "fill":
                    name, seed = args
                    buf = state["bufs"][name]
                    buf.copy_(pattern(buf.numel(), seed))
                    DEV.sync(dev_idx)
                    state["spec"][name][2] = seed
                elif cmd == "verify_pattern":
                    name, seed = args
                    DEV.sync(dev_idx)
                    buf = state["bufs"][name]
                    check_equal(buf, pattern(buf.numel(), seed), f"target verify_pattern({name}, seed={seed})")
                    out = True
                elif cmd == "verify_ranges":
                    name, src_seed, ranges, base_seed = args
                    DEV.sync(dev_idx)
                    got = state["bufs"][name].cpu()
                    exp_src = pattern(got.numel(), src_seed)
                    for lo, ro, sz in ranges:
                        check_equal(got[ro : ro + sz], exp_src[lo : lo + sz], f"target verify_ranges({name}) ({lo},{ro},{sz})")
                    if base_seed is not None:
                        check_untouched(got, pattern(got.numel(), base_seed), [(ro, sz) for _, ro, sz in ranges], f"target verify_ranges({name})")
                    out = True
                elif cmd == "register":
                    name, kind, nbytes, seed = args
                    add_slab(name, kind, nbytes, seed)
                    out = {"region": register(name), "info": state["eng"].connect_info()}
                elif cmd == "unregister":
                    (name,) = args
                    state["eng"].unregister(state["mems"].pop(name))
                    out = {"info": state["eng"].connect_info()}
                elif cmd == "restart":
                    reuse_port, seed_bump = args
                    old = state["eng"]
                    port = getattr(old, "port", 0) if reuse_port else 0
                    state["eng"] = None
                    state["mems"].clear()
                    old.close()
                    state["eng"] = build(port)
                    for name, (_kind, nbytes, seed) in state["spec"].items():
                        state["bufs"][name].copy_(pattern(nbytes, (seed or 0) + seed_bump))
                        state["spec"][name][2] = (seed or 0) + seed_bump
                    DEV.sync(dev_idx)
                    out = hello()
                elif cmd == "close_engine":
                    eng, state["eng"] = state["eng"], None
                    state["mems"].clear()
                    eng.close()
                elif cmd == "stats":
                    out = _proc_counts()
                elif cmd == "exit":
                    rep_q.put(("ok", None))
                    return
                else:
                    raise ValueError(f"unknown command {cmd!r}")
                rep_q.put(("ok", out))
            except BaseException:  # noqa: BLE001
                rep_q.put(("err", traceback.format_exc()))
    except BaseException:  # noqa: BLE001
        rep_q.put(("err", traceback.format_exc()))
    finally:
        if state["eng"] is not None:
            try:
                state["eng"].close()
            except Exception:  # noqa: BLE001
                traceback.print_exc()


class RemoteTarget:
    """Client for :func:`_target_server_main`. Slabs: ``[(name, kind, nbytes, seed|None), ...]``."""

    def __init__(self, dev_idx: int, slabs: list, **eng_kw):
        ctx = mp.get_context("spawn")
        self.dev_idx = dev_idx
        self.spec = {name: [kind, nbytes, seed] for name, kind, nbytes, seed in slabs}
        self.cmd_q, self.rep_q = ctx.Queue(), ctx.Queue()
        self.proc = ctx.Process(
            target=_target_server_main,
            args=(dataclasses.asdict(CFG), dev_idx, slabs, eng_kw, self.cmd_q, self.rep_q),
            daemon=True,
            name=f"selftest-target-dev{dev_idx}",
        )
        self.proc.start()
        self._hello(self._reply(_scaled(180), "startup"))

    def _hello(self, hello: dict) -> None:
        self.info, self.regions, self.endpoint, self.pid = hello["info"], hello["regions"], hello["endpoint"], hello["pid"]

    def _reply(self, timeout: float, what: str):
        deadline = time.monotonic() + timeout
        while True:
            try:
                status, payload = self.rep_q.get(timeout=1.0)
            except queue.Empty:
                if not self.proc.is_alive():
                    raise RuntimeError(
                        f"target server (dev {self.dev_idx}) died during {what!r}, exitcode={self.proc.exitcode}; "
                        "its stderr is in this test's log"
                    ) from None
                if time.monotonic() > deadline:
                    raise TimeoutError(f"target server (dev {self.dev_idx}) did not answer {what!r} within {timeout:.0f}s") from None
                continue
            if status == "err":
                raise RuntimeError(f"target server (dev {self.dev_idx}) failed {what!r}:\n{payload}")
            return payload

    def call(self, *cmd, timeout: float = 120.0):
        self.cmd_q.put(cmd)
        return self._reply(_scaled(timeout), cmd[0])

    def expected(self, name: str) -> torch.Tensor:
        _kind, nbytes, seed = self.spec[name]
        return torch.zeros(nbytes, dtype=torch.uint8) if seed is None else pattern(nbytes, seed)

    def get(self, name: str, off: int = 0, n: Optional[int] = None) -> torch.Tensor:
        n = self.spec[name][1] - off if n is None else n
        return torch.frombuffer(bytearray(self.call("get", name, off, n)), dtype=torch.uint8)

    def fill(self, name: str, seed: int) -> None:
        self.call("fill", name, seed)
        self.spec[name][2] = seed

    def verify_pattern(self, name: str, seed: int) -> None:
        self.call("verify_pattern", name, seed)

    def verify_ranges(self, name: str, src_seed: int, ranges: list, base_seed: Optional[int] = None) -> None:
        self.call("verify_ranges", name, src_seed, ranges, base_seed)

    def register(self, name: str, kind: str, nbytes: int, seed: Optional[int]):
        """Register a new slab; ``self.info`` is refreshed (a peer must re-add it to see the slab)."""
        out = self.call("register", name, kind, nbytes, seed)
        self.spec[name] = [kind, nbytes, seed]
        self.regions[name], self.info = out["region"], out["info"]
        return out["region"]

    def unregister(self, name: str) -> None:
        self.info = self.call("unregister", name)["info"]
        self.regions.pop(name, None)

    def restart(self, reuse_port: bool, seed_bump: int) -> None:
        self._hello(self.call("restart", reuse_port, seed_bump, timeout=180))
        for spec in self.spec.values():
            spec[2] = (spec[2] or 0) + seed_bump

    def kill(self) -> None:
        if self.proc.is_alive():
            os.kill(self.proc.pid, signal.SIGKILL)
        self.proc.join(10)

    def stop(self) -> None:
        if self.proc.is_alive():
            try:
                self.call("exit", timeout=60)
            except Exception as e:  # noqa: BLE001
                log.warning("target server (dev %s) did not exit cleanly: %s", self.dev_idx, e)
            self.proc.join(_scaled(30))
        if self.proc.is_alive():
            log.warning("target server (dev %s) still alive after exit; killing", self.dev_idx)
            self.kill()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stop()


def _initiator_worker_main(cfg: dict, dev_idx: int, info: bytes, ro_region, ro_seed: int, rw_region, seg, seg_seed: int, rep_q) -> None:
    """One of several concurrent initiators: re-read a read-only slab, then write its own segment."""
    eng = None
    try:
        _setup(cfg)
        faulthandler.enable(all_threads=True)
        DEV.set(dev_idx)
        eng = new_engine("initiator", dev_idx)
        n = ro_region.nbytes
        lo, size = seg
        dst = make_buf("device", n, None, dev_idx)
        src = make_buf("device", size, seg_seed, dev_idx)
        dst_mem, src_mem = eng.register(dst), eng.register(src)
        eng.add_peer(info)
        expected = pattern(n, ro_seed)
        for it in range(3):
            dst.zero_()
            DEV.sync(dev_idx)
            xfer(eng, "READ", dst_mem, ro_region, [(0, 0, n)])
            check_equal(dst, expected, f"initiator dev{dev_idx} read #{it}")
        xfer(eng, "WRITE", src_mem, rw_region, [(0, lo, size)])
        eng.quiesce(30)
        assert_idle(eng, f"initiator dev{dev_idx}")
        rep_q.put(("ok", dev_idx))
    except BaseException:  # noqa: BLE001
        rep_q.put(("err", f"initiator dev{dev_idx}:\n{traceback.format_exc()}"))
    finally:
        if eng is not None:
            eng.close()


# ---------------------------------------------------------------- environment report


def _doc(obj) -> str:
    text = inspect.getdoc(obj) or ""
    try:
        sig = str(inspect.signature(obj))
    except (TypeError, ValueError):
        sig = ""
    lines = ([f"signature: {sig}"] if sig else []) + text.splitlines()[:16]
    return "\n".join(lines)


def _enum_members(cls) -> Optional[dict]:
    members_map = getattr(cls, "__members__", None)
    if members_map:
        out = {}
        for k, v in members_map.items():
            try:
                out[k] = int(v)
            except Exception:  # noqa: BLE001
                out[k] = repr(getattr(v, "value", v))
        return out
    return None


def _safe_member_doc(cls, attr_name: str) -> str:
    try:
        return _doc(getattr(cls, attr_name))
    except Exception as e:  # noqa: BLE001
        return f"<error {type(e).__name__}: {e}>"


def _hixl_api_surface() -> Optional[dict]:
    if _HIXL_IMPORT_ERROR is not None:
        return None
    out: dict[str, Any] = {"constants": {}, "enums": {}, "functions": {}, "classes": {}, "other": {}}
    for name in sorted(dir(hixl)):
        if name.startswith("_"):
            continue
        try:
            obj = getattr(hixl, f"_selftest_real_{name}", getattr(hixl, name))
        except Exception as e:  # noqa: BLE001
            out["other"][name] = f"<error {type(e).__name__}: {e}>"
            continue
        if isinstance(obj, (int, float, str)) and not isinstance(obj, bool):
            out["constants"][name] = obj
        elif isinstance(obj, type) and _enum_members(obj) is not None:
            out["enums"][name] = _enum_members(obj)
        elif isinstance(obj, type):
            out["classes"][name] = {
                "doc": _doc(obj),
                "__init__": _safe_member_doc(obj, "__init__"),
                "members": {m: _safe_member_doc(obj, m) for m in dir(obj) if not m.startswith("_")},
            }
        elif callable(obj):
            out["functions"][name] = _doc(obj)
        else:
            out["other"][name] = repr(obj)[:200]
    return out


def _cann_version_files() -> dict:
    roots = {os.environ.get("ASCEND_HOME_PATH", ""), "/usr/local/Ascend/ascend-toolkit/latest", "/usr/local/Ascend/cann"}
    found = {}
    for root in filter(None, roots):
        for path in glob.glob(os.path.join(root, "*", "ascend_toolkit_install.info")) + glob.glob(os.path.join(root, "version.cfg")):
            with contextlib.suppress(OSError):
                found[path] = [ln.strip() for ln in open(path) if "version" in ln.lower()][:6]
    return found


def _hixl_related_files(limit: int = 80) -> list:
    roots = [os.environ.get("ASCEND_HOME_PATH", ""), "/usr/local/Ascend/ascend-toolkit/latest"]
    if _HIXL_IMPORT_ERROR is None and getattr(hixl, "__file__", None):
        roots.insert(0, os.path.dirname(hixl.__file__))
    hits: list[str] = []
    for root in dict.fromkeys(filter(os.path.isdir, roots)):
        base_depth = root.rstrip("/").count("/")
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            if dirpath.count("/") - base_depth >= 6:
                dirnames[:] = []
            for fn in filenames:
                if "hixl" in fn.lower():
                    hits.append(os.path.join(dirpath, fn))
                    if len(hits) >= limit:
                        return hits
    return hits


def _packages() -> dict:
    keys = ("hixl", "torch", "npu", "cann", "llm", "vllm", "sglang", "nixl", "mindspeed", "datadist")
    out = {}
    for dist in importlib.metadata.distributions():
        name = (dist.metadata["Name"] or "").lower()
        if any(k in name for k in keys):
            out[name] = dist.version
    return dict(sorted(out.items()))


def _run_cmd(cmd: list, max_lines: int = 80) -> list:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    return (proc.stdout + proc.stderr).splitlines()[:max_lines]


def collect_env() -> dict:
    env: dict[str, Any] = {}

    def safe(key, fn):
        try:
            env[key] = fn()
        except Exception as e:  # noqa: BLE001
            env[key] = f"<error {type(e).__name__}: {e}>"

    safe("python", lambda: sys.version)
    safe("os", platform.platform)
    safe("hostname", socket.gethostname)
    safe("torch", lambda: torch.__version__)
    safe("torch_npu", lambda: getattr(sys.modules.get("torch_npu"), "__version__", None) or f"<not imported: {_TORCH_NPU_IMPORT_ERROR}>")
    safe("backend", lambda: CFG.backend)
    safe("device", lambda: {"type": DEV.name, "count": DEV.count(), "selected": CFG.devices})
    safe("device_name", lambda: DEV.mod.get_device_name(_d(0)) if DEV.mod is not None else None)
    safe("get_npu_versions", lambda: [str(v) for v in get_npu_versions()])
    safe("alloc_pinned_host_choice", _alloc_choice)
    safe("cann_version_files", _cann_version_files)
    safe("packages", _packages)
    safe("hixl_import", lambda: {"error": _HIXL_IMPORT_ERROR, "file": getattr(hixl, "__file__", None), "version": getattr(hixl, "__version__", None)})
    def _find_mod(m: str):
        try:
            spec = importlib.util.find_spec(m)
            return getattr(spec, "origin", None) if spec else None
        except Exception as e:  # noqa: BLE001
            return f"<error {type(e).__name__}: {e}>"

    safe("module_candidates", lambda: {m: _find_mod(m) for m in ("hixl", "hixl_py", "llm_datadist", "llm_datadist_v1", "adxl")})
    safe("hixl_api", _hixl_api_surface)
    safe("hixl_capability_client_server_comm", _probe_capability)
    safe("hixl_related_files", _hixl_related_files)
    safe("default_host", _default_host)
    safe("host_ips", lambda: _run_cmd(["hostname", "-I"]))
    safe("rdma_devices", lambda: sorted(os.listdir("/sys/class/infiniband")) if os.path.isdir("/sys/class/infiniband") else [])
    safe("hccn_conf", lambda: open("/etc/hccn.conf").read().splitlines()[:64])
    safe("npu_smi_info", lambda: _run_cmd(["npu-smi", "info"]))
    safe("npu_smi_topo", lambda: _run_cmd(["npu-smi", "info", "-t", "topo"]))
    safe("npu_smi_board_0", lambda: _run_cmd(["npu-smi", "info", "-t", "board", "-i", "0"]))
    safe(
        "env_vars",
        lambda: {k: v for k, v in sorted(os.environ.items()) if k.startswith(("ASCEND", "HCCL", "HIXL", "VERL_P2P", "ACL", "LLM", "UCX", "LOCAL_RANK", "RANK"))},
    )
    return env


def _alloc_choice() -> str:
    if DEV.name != "npu":
        return f"n/a on {DEV.name}"
    t = PlatformNPU().alloc_pinned_host(16)
    return f"is_pinned={t.is_pinned()} (VERL_P2P_HOST_ALLOC={os.environ.get('VERL_P2P_HOST_ALLOC')})"


def _probe_capability():
    if _HIXL_IMPORT_ERROR is not None or not callable(getattr(hixl, "get_capability", None)):
        return "hixl.get_capability not available"
    feat = getattr(getattr(hixl, "FeatureType", None), "CLIENT_SERVER_COMM", None)
    if feat is None:
        return "hixl.FeatureType.CLIENT_SERVER_COMM not available"
    return repr(hixl.get_capability(feat))


# ================================================================================================
# TESTS
#   env       environment report (always passes unless the harness itself breaks)
#   contract  test_p2p_contract_on_gpu.py ported 1:1 plus HIXL API assumptions; must PASS
#   prod      what verl needs in production (cross-process, failures, concurrency, churn); must PASS
#   probe     records behaviour for decisions; FAILS only on crash, hang or silently wrong data
#   bench     bandwidth / latency numbers; must run to completion
# ================================================================================================


@dataclass
class TestCase:
    id: str
    fn: Callable
    kwargs: dict
    cat: str
    doc: str
    timeout: float
    xproc: bool
    hixl_only: bool


TESTS: list[TestCase] = []


def case(name: str, cat: str, *, params: Optional[list] = None, timeout: float = 240, xproc: bool = False, hixl_only: bool = False):
    def deco(fn):
        doc = (fn.__doc__ or "").strip().splitlines()[0] if fn.__doc__ else ""
        for p in params or [{}]:
            tid = name + ("[" + ",".join(f"{k}={v}" for k, v in p.items()) + "]" if p else "")
            TESTS.append(TestCase(tid, fn, dict(p), cat, doc, timeout, xproc, hixl_only))
        return fn

    return deco


# ---------------------------------------------------------------- env / API


@case("env.report", "env", timeout=180)
def t_env_report():
    """Versions, chip, CANN, hixl module location and full API surface (signatures, enums, constants)."""
    return collect_env()


@case("contract.hixl_api_assumptions", "contract", timeout=120, hixl_only=True)
def t_api_assumptions():
    """Every hixl symbol / signature HixlEngine relies on exists and behaves as assumed."""
    if _HIXL_IMPORT_ERROR is not None:
        raise AssertionError(f"cannot import hixl: {_HIXL_IMPORT_ERROR}")
    problems, notes = [], {}

    def need(cond, msg):
        if not cond:
            problems.append(msg)

    need(isinstance(getattr(hixl, "SUCCESS", None), int), "hixl.SUCCESS (int) missing")
    for name in ("PARAM_INVALID", "ALREADY_CONNECTED"):
        notes[name] = getattr(hixl, name, "<missing: backend falls back to None>")
    for enum_name, members in (("MemType", ("MEM_HOST", "MEM_DEVICE")), ("TransferOp", ("READ", "WRITE"))):
        enum_cls = getattr(hixl, enum_name, None)
        need(enum_cls is not None, f"hixl.{enum_name} missing")
        for m in members:
            need(enum_cls is not None and hasattr(enum_cls, m), f"hixl.{enum_name}.{m} missing")
    status_cls = getattr(hixl, "TransferStatus", None)
    status_names = sorted(
        (getattr(status_cls, "__members__", None) or [a for a in dir(status_cls) if a.isupper()])
        if status_cls is not None
        else []
    )
    notes["TransferStatus"] = status_names
    if status_cls is not None:
        for m in ("WAITING", "COMPLETED", "FAILED", "TIMEOUT"):
            need(m in status_names, f"hixl.TransferStatus.{m} missing (members: {status_names})")
    try:
        md = hixl.MemDesc(0x1000, 64)
        need(getattr(md, "addr", None) == 0x1000 and getattr(md, "len", None) == 64, f"MemDesc(addr, len) fields differ: {md!r}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"hixl.MemDesc(addr, len) failed: {e!r}")
    try:
        od = hixl.TransferOpDesc(local_addr=1, remote_addr=2, len=3)
        need((od.local_addr, od.remote_addr, od.len) == (1, 2, 3), f"TransferOpDesc kwargs/fields differ: {od!r}")
    except Exception as e:  # noqa: BLE001
        problems.append(f"hixl.TransferOpDesc(local_addr=, remote_addr=, len=) failed: {e!r}")
    cls = getattr(hixl, "_selftest_real_Hixl", getattr(hixl, "Hixl", None))
    need(cls is not None, "hixl.Hixl missing")
    if cls is not None:
        for m in ("initialize", "register_mem", "deregister_mem", "connect", "disconnect", "finalize"):
            need(hasattr(cls, m), f"hixl.Hixl.{m} missing")
        has_async = hasattr(cls, "transfer_async") and hasattr(cls, "get_transfer_status")
        need(has_async or hasattr(cls, "transfer_sync"), "neither transfer_async+get_transfer_status nor transfer_sync exists")
        notes["transfer_path"] = "transfer_async + get_transfer_status" if has_async else "transfer_sync (thread-pool fallback)"
        for m in ("connect", "disconnect", "transfer_sync"):
            doc = inspect.getdoc(getattr(cls, m, None)) or ""
            if doc:
                need("timeout_in_millis" in doc, f"Hixl.{m} doc does not mention keyword 'timeout_in_millis': {doc.splitlines()[:3]}")
        for m in (
            "initialize",
            "register_mem",
            "deregister_mem",
            "connect",
            "disconnect",
            "transfer_async",
            "get_transfer_status",
            "transfer_sync",
            "finalize",
        ):
            if hasattr(cls, m):
                notes[f"doc:{m}"] = (inspect.getdoc(getattr(cls, m, None)) or "<no doc>").splitlines()[:4]
    notes["OPTION_LOCAL_COMM_RES"] = getattr(hixl, "OPTION_LOCAL_COMM_RES", "<missing>")
    notes["OPTION_GLOBAL_RESOURCE_CONFIG"] = getattr(hixl, "OPTION_GLOBAL_RESOURCE_CONFIG", "<missing>")
    notes["capability(CLIENT_SERVER_COMM)"] = _probe_capability()
    notes["auto options"] = _normalize_hixl_options(None, "auto")
    if problems:
        raise AssertionError("HIXL API differs from what HixlEngine assumes:\n  - " + "\n  - ".join(problems) + f"\nnotes: {notes}")
    return notes


# ---------------------------------------------------------------- contract (test_p2p_contract_on_gpu.py)


@case("contract.error_and_lifecycle_semantics", "contract")
def t_error_and_lifecycle_semantics():
    """Core P2PEngine contract invariants: empty ranges, remote_region lifecycle, unknown/invalidated/portless peers."""
    with inproc_pair() as (target, initiator):
        info_t1, info_t2 = target.connect_info(), target.connect_info()
        assert info_t1 == info_t2, "connect_info() must be stable on the same engine instance"
        assert info_t1 != initiator.connect_info(), "distinct engines must emit distinct connect_info()"

        tgt_buf = make_buf("host", 4096, 10)
        ini_buf = make_buf("host", 4096, None)
        tgt_mem = target.register(tgt_buf)
        ini_mem = initiator.register(ini_buf)

        region = tgt_mem.remote_region
        assert region.nbytes == 4096 and region.kind == "host"
        expect_error(lambda: ini_mem.remote_region, "initiator MemHandle.remote_region must raise")

        # Empty ranges must be a no-op (even before add_peer / connect) and leave engine idle.
        xfer(initiator, "READ", ini_mem, region, [])
        xfer(initiator, "WRITE", ini_mem, region, [])
        assert_idle(initiator, "after empty ranges")

        # Unknown peer must raise RuntimeError without hanging.
        stranger = RemoteRegion("127.0.0.1:9", region.addr, region.nbytes, "host", 0)
        expect_error(lambda: xfer(initiator, "READ", ini_mem, stranger, [(0, 0, 64)]), "READ unknown peer")
        expect_error(lambda: xfer(initiator, "WRITE", ini_mem, stranger, [(0, 0, 64)]), "WRITE unknown peer")

        # Invalidated peer must raise RuntimeError.
        peer = initiator.add_peer(info_t1)
        assert peer == region.peer
        initiator.invalidate_peer(peer)
        expect_error(lambda: xfer(initiator, "READ", ini_mem, region, [(0, 0, 64)]), "READ invalidated peer")
        expect_error(lambda: xfer(initiator, "WRITE", ini_mem, region, [(0, 0, 64)]), "WRITE invalidated peer")

        # Portless initiator peer must be rejected cleanly on asymmetric fabrics (HIXL).
        if CFG.backend == "hixl":
            ini_peer = initiator.add_peer(initiator.connect_info())
            portless = RemoteRegion(ini_peer, ini_mem.addr, ini_mem.nbytes, "host", 0)
            expect_error(lambda: xfer(initiator, "READ", ini_mem, portless, [(0, 0, 64)]), "READ portless peer")
            initiator.invalidate_peer(ini_peer)

        # Unregister invalidates remote_region and second unregister never raises.
        target.unregister(tgt_mem)
        expect_error(lambda: tgt_mem.remote_region, "unregistered target MemHandle.remote_region must raise")
        target.unregister(tgt_mem)  # must not raise

        initiator.quiesce(5.0)
        assert_idle(initiator, "final")


@case("contract.batched_read", "contract", params=[{"destination": "host"}, {"destination": "device"}])
def t_batched_read(destination):
    """Batched READ of every other box, reversed, from a host slab into host or device memory."""
    with inproc_pair() as (target, initiator):
        slab = make_buf("host", BOXES * BOX, 1)
        region = target.register(slab).remote_region
        initiator.add_peer(target.connect_info())
        dst = make_buf(destination, BOXES * BOX, None, _d(0))
        dst_mem = initiator.register(dst)
        ranges = reverse_every_other(BOXES)
        xfer(initiator, "READ", dst_mem, region, ranges)
        got = dst.cpu()
        for lo, ro, n in ranges:
            check_equal(got[lo : lo + n], slab[ro : ro + n], f"local box {lo // BOX} <- remote box {ro // BOX}")
        check_untouched(got, torch.zeros_like(got), [(lo, n) for lo, _, n in ranges], "local")
        assert_idle(initiator)


@case(
    "contract.batched_write",
    "contract",
    params=[{"source": s, "destination": d} for s in ("host", "device") for d in ("host", "device")],
)
def t_batched_write(source, destination):
    """Batched WRITE of every other box, reversed, between every host/device source and destination."""
    with inproc_pair() as (target, initiator):
        dst = make_buf(destination, BOXES * BOX, None, _d(0))
        region = target.register(dst).remote_region
        initiator.add_peer(target.connect_info())
        src = make_buf(source, BOXES * BOX, 2, _d(0))
        src_mem = initiator.register(src)
        ranges = reverse_every_other(BOXES)
        xfer(initiator, "WRITE", src_mem, region, ranges)
        DEV.sync(_d(0))
        got, exp = dst.cpu(), src.cpu()
        for lo, ro, n in ranges:
            check_equal(got[ro : ro + n], exp[lo : lo + n], f"remote box {ro // BOX} <- local box {lo // BOX}")
        check_untouched(got, torch.zeros_like(got), [(ro, n) for _, ro, n in ranges], "remote")
        assert_idle(initiator)


@case("contract.whole_slab_read_and_write", "contract")
def t_whole_slab():
    """One 16 MiB READ then one 16 MiB WRITE of a whole host slab."""
    n = 1 << 24
    with inproc_pair() as (target, initiator):
        slab = make_buf("host", n, 3)
        region = target.register(slab).remote_region
        initiator.add_peer(target.connect_info())
        dst = make_buf("host", n, None)
        flipped = make_buf("host", n, None)
        flipped.copy_(slab ^ 0xA5)
        dst_mem, flip_mem = initiator.register(dst), initiator.register(flipped)
        xfer(initiator, "READ", dst_mem, region, [(0, 0, n)])
        check_equal(dst, slab, "whole-slab READ")
        xfer(initiator, "WRITE", flip_mem, region, [(0, 0, n)])
        check_equal(slab, flipped, "whole-slab WRITE")
        assert_idle(initiator)


@case("contract.recreating_initiator_after_close", "contract", params=[{"destination": "host"}, {"destination": "device"}])
def t_recreate_initiator(destination):
    """Close the initiator and build a fresh one in the same process, three times; each reads bit-exact."""
    DEV.set(_d(0))
    target = new_engine("target", _d(0))
    try:
        slab = make_buf("host", BOX * 4, 4)
        region = target.register(slab).remote_region
        for i in range(3):
            initiator = new_engine("initiator", _d(0))
            try:
                dst = make_buf(destination, BOX * 4, None, _d(0))
                dst_mem = initiator.register(dst)
                initiator.add_peer(target.connect_info())
                xfer(initiator, "READ", dst_mem, region, [(0, 0, BOX * 4)])
                check_equal(dst, slab, f"initiator #{i}")
            finally:
                initiator.close()
    finally:
        target.close()


@case("contract.recreating_target_after_close", "contract")
def t_recreate_target():
    """Replace a closed target with a fresh one; the existing initiator invalidates, reconnects, reads bit-exact."""
    DEV.set(_d(0))
    initiator = new_engine("initiator", _d(0))
    try:
        dst = make_buf("host", BOX * 4, None)
        dst_mem = initiator.register(dst)
        for seed in (101, 202, 303):
            target = new_engine("target", _d(0))
            try:
                slab = make_buf("host", BOX * 4, seed)
                region = target.register(slab).remote_region
                initiator.add_peer(target.connect_info())
                dst.zero_()
                xfer(initiator, "READ", dst_mem, region, [(0, 0, BOX * 4)])
                check_equal(dst, slab, f"target seed={seed}")
                initiator.invalidate_peer(region.peer)
            finally:
                target.close()
    finally:
        initiator.close()


@case("contract.cross_process_two_device_read_and_write", "contract", xproc=True)
def t_xproc_two_device():
    """Target on device 0, initiator on device 1 in another process: Host->Device READ, Device->Device WRITE."""
    _need_devices(2)
    nboxes, n = 8, 8 * BOX
    with RemoteTarget(_d(0), [("host", "host", n, 11), ("dev", "device", n, 22)]) as srv:
        DEV.set(_d(1))
        initiator = new_engine("initiator", _d(1))
        try:
            dst = make_buf("device", n, None, _d(1))
            src = make_buf("device", n, 33, _d(1))
            dst_mem, src_mem = initiator.register(dst), initiator.register(src)
            initiator.add_peer(srv.info)
            ranges = reverse_every_other(nboxes)
            xfer(initiator, "READ", dst_mem, srv.regions["host"], ranges)
            got, exp = dst.cpu(), srv.expected("host")
            for lo, ro, sz in ranges:
                check_equal(got[lo : lo + sz], exp[ro : ro + sz], f"H->D READ box {lo // BOX} <- {ro // BOX}")
            xfer(initiator, "WRITE", src_mem, srv.regions["dev"], ranges)
            initiator.quiesce(30)
            assert_idle(initiator)
        finally:
            initiator.close()
        got, written = srv.get("dev"), pattern(n, 33)
        for lo, ro, sz in ranges:
            check_equal(got[ro : ro + sz], written[lo : lo + sz], f"D->D WRITE box {ro // BOX} <- {lo // BOX}")
        check_untouched(got, srv.expected("dev"), [(ro, sz) for _, ro, sz in ranges], "target device slab")


# ---------------------------------------------------------------- production


@case("prod.xproc_matrix", "prod", params=[{"placement": "two_devices"}, {"placement": "same_device"}], xproc=True, timeout=300)
def t_xproc_matrix(placement):
    """READ and WRITE for every (remote host|device) x (local host|device) pair across processes."""
    if placement == "two_devices":
        _need_devices(2)
    tdev, idev = _placement(placement)
    nboxes, n = 8, 8 * BOX
    seeds = {"h": 101, "d": 102}
    details = {"target_dev": tdev, "initiator_dev": idev}
    with RemoteTarget(tdev, [("h", "host", n, seeds["h"]), ("d", "device", n, seeds["d"])]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            bufs = {("dst", k): make_buf(k, n, None, idev) for k in ("host", "device")}
            bufs.update({("src", k): make_buf(k, n, 200 + i, idev) for i, k in enumerate(("host", "device"))})
            mems = {key: ini.register(t) for key, t in bufs.items()}
            ini.add_peer(srv.info)
            ranges = reverse_every_other(nboxes)
            for remote in ("h", "d"):
                for local in ("host", "device"):
                    tag = f"READ remote={remote} local={local}"
                    dst = bufs[("dst", local)]
                    dst.zero_()
                    DEV.sync(idev)
                    t0 = time.monotonic()
                    xfer(ini, "READ", mems[("dst", local)], srv.regions[remote], ranges)
                    details[tag] = f"{1e3 * (time.monotonic() - t0):.1f}ms"
                    got, exp = dst.cpu(), srv.expected(remote)
                    for lo, ro, sz in ranges:
                        check_equal(got[lo : lo + sz], exp[ro : ro + sz], f"{tag} box {lo // BOX} <- {ro // BOX}")
                    check_untouched(got, torch.zeros(n, dtype=torch.uint8), [(lo, sz) for lo, _, sz in ranges], f"{tag} local")
            for remote in ("h", "d"):
                for local in ("host", "device"):
                    tag = f"WRITE local={local} remote={remote}"
                    src = bufs[("src", local)]
                    t0 = time.monotonic()
                    xfer(ini, "WRITE", mems[("src", local)], srv.regions[remote], ranges)
                    details[tag] = f"{1e3 * (time.monotonic() - t0):.1f}ms"
                    got, exp = srv.get(remote), src.cpu()
                    for lo, ro, sz in ranges:
                        check_equal(got[ro : ro + sz], exp[lo : lo + sz], f"{tag} box {ro // BOX} <- {lo // BOX}")
                    check_untouched(got, srv.expected(remote), [(ro, sz) for _, ro, sz in ranges], f"{tag} remote")
                    srv.fill(remote, seeds[remote])
            ini.quiesce(30)
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("prod.unaligned_offsets_and_sizes", "prod", xproc=True)
def t_unaligned():
    """Odd offsets and sizes (1 B, 5 B, 4097 B, exact end-of-buffer) for READ and WRITE, host and device."""
    n = 1 << 20
    ranges = [
        (0, 0, 1),
        (1, 3, 5),
        (7, 4093, 4097),
        (8191, 65537, 12345),
        (100003, 200003, 77777),
        (n - 17, n - 17, 13),
        (n - 1, n - 1, 1),
    ]
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("h", "host", n, 501), ("d", "device", n, 502)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dsts = {k: make_buf(k, n, None, idev) for k in ("host", "device")}
            srcs = {k: make_buf(k, n, 600 + i, idev) for i, k in enumerate(("host", "device"))}
            dmem = {k: ini.register(t) for k, t in dsts.items()}
            smem = {k: ini.register(t) for k, t in srcs.items()}
            ini.add_peer(srv.info)
            for remote in ("h", "d"):
                for local in ("host", "device"):
                    tag = f"READ remote={remote} local={local}"
                    dsts[local].zero_()
                    DEV.sync(idev)
                    xfer(ini, "READ", dmem[local], srv.regions[remote], ranges)
                    got, exp = dsts[local].cpu(), srv.expected(remote)
                    for lo, ro, sz in ranges:
                        check_equal(got[lo : lo + sz], exp[ro : ro + sz], f"{tag} ({lo},{ro},{sz})")
                    check_untouched(got, torch.zeros(n, dtype=torch.uint8), [(lo, sz) for lo, _, sz in ranges], tag)
                    details[tag] = "ok"
            for remote in ("h", "d"):
                for local in ("host", "device"):
                    tag = f"WRITE local={local} remote={remote}"
                    xfer(ini, "WRITE", smem[local], srv.regions[remote], ranges)
                    got, exp = srv.get(remote), srcs[local].cpu()
                    for lo, ro, sz in ranges:
                        check_equal(got[ro : ro + sz], exp[lo : lo + sz], f"{tag} ({lo},{ro},{sz})")
                    check_untouched(got, srv.expected(remote), [(ro, sz) for _, ro, sz in ranges], tag)
                    srv.fill(remote, srv.spec[remote][2])
                    details[tag] = "ok"
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("prod.many_descriptors", "prod", params=[{"count": 4096, "size": 4096}, {"count": 1024, "size": 65536}], xproc=True, timeout=300)
def t_many_descriptors(count, size):
    """Thousands of small scattered ranges in a single call (weight buckets are many small tensors)."""
    n = count * size
    perm = list(range(count))
    random.Random(count).shuffle(perm)
    ranges = [(i * size, perm[i] * size, size) for i in range(count)]
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("d", "device", n, 701)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            src = make_buf("device", n, 702, idev)
            dmem, smem = ini.register(dst), ini.register(src)
            ini.add_peer(srv.info)
            t0 = time.monotonic()
            xfer(ini, "READ", dmem, srv.regions["d"], ranges)
            t_read = time.monotonic() - t0
            got = dst.cpu().view(count, size)
            exp = srv.expected("d").view(count, size)
            check_equal(got, exp[torch.tensor(perm)], f"{count} scattered READ ranges")
            t0 = time.monotonic()
            xfer(ini, "WRITE", smem, srv.regions["d"], ranges)
            t_write = time.monotonic() - t0
            got = srv.get("d").view(count, size)
            exp = torch.empty_like(got)
            exp[torch.tensor(perm)] = src.cpu().view(count, size)
            check_equal(got, exp, f"{count} scattered WRITE ranges")
            assert_idle(ini)
        finally:
            ini.close()
    return {"read_s": round(t_read, 4), "write_s": round(t_write, 4)}


@case("prod.split_large_transfers", "prod", xproc=True, timeout=600)
def t_split_large():
    """Ranges larger than max_read_bytes are split: 64 MiB+123 B at 1 MiB chunks, and 512 MiB+4097 B at default."""
    small_n = 64 * MiB + 123
    big_n = 512 * MiB + 4097
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("s", "device", small_n, 801), ("b", "device", big_n, 802)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            s_dst = make_buf("device", small_n, None, idev)
            s_src = make_buf("device", small_n, 803, idev)
            b_dst = make_buf("device", big_n, None, idev)
            mems = [ini.register(t) for t in (s_dst, s_src, b_dst)]
            ini.add_peer(srv.info)
            ini.max_read_bytes = 1 * MiB
            details["descs_small"] = len(ini.split([(0, 0, small_n)]))
            xfer(ini, "READ", mems[0], srv.regions["s"], [(0, 0, small_n)])
            check_equal(s_dst, srv.expected("s"), "64 MiB+123 B READ split into 1 MiB descriptors")
            xfer(ini, "WRITE", mems[1], srv.regions["s"], [(0, 0, small_n)])
            check_equal(srv.get("s"), s_src, "64 MiB+123 B WRITE split into 1 MiB descriptors")
            del ini.max_read_bytes  # back to the class default
            details["descs_big"] = len(ini.split([(0, 0, big_n)]))
            t0 = time.monotonic()
            xfer(ini, "READ", mems[2], srv.regions["b"], [(0, 0, big_n)])
            details["big_read_GBps"] = round(big_n / (time.monotonic() - t0) / 1e9, 2)
            check_equal(b_dst, srv.expected("b"), "512 MiB+4097 B READ at default max_read_bytes")
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("prod.concurrent_transfers_one_loop", "prod", xproc=True, timeout=300)
def t_concurrent_gather():
    """16 concurrent READs and 8 concurrent WRITEs to one peer via asyncio.gather, 5 rounds."""
    n, chunk = 64 * MiB, 4 * MiB
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("r", "device", n, 901), ("w", "device", 8 * chunk, 902)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            src = make_buf("device", 8 * chunk, 903, idev)
            dmem, smem = ini.register(dst), ini.register(src)
            ini.add_peer(srv.info)
            half = chunk // 2
            for rnd in range(5):
                dst.zero_()
                DEV.sync(idev)
                srv.fill("w", 902 + rnd)

                async def round_():
                    reads = [
                        ini.read_ranges(dmem, srv.regions["r"], [(i * chunk, (15 - i) * chunk + half, half), (i * chunk + half, (15 - i) * chunk, half)])
                        for i in range(16)
                    ]
                    writes = [ini.write_ranges(smem, srv.regions["w"], [(i * chunk, (7 - i) * chunk, chunk)]) for i in range(8)]
                    await asyncio.gather(*reads, *writes)

                asyncio.run(round_())
                got, exp = dst.cpu(), srv.expected("r")
                for i in range(16):
                    r0 = (15 - i) * chunk
                    check_equal(got[i * chunk : i * chunk + half], exp[r0 + half : r0 + chunk], f"round {rnd} read {i} first half")
                    check_equal(got[i * chunk + half : (i + 1) * chunk], exp[r0 : r0 + half], f"round {rnd} read {i} second half")
                got_w, exp_w = srv.get("w"), src.cpu()
                for i in range(8):
                    check_equal(got_w[(7 - i) * chunk : (8 - i) * chunk], exp_w[i * chunk : (i + 1) * chunk], f"round {rnd} write {i}")
            assert_idle(ini)
        finally:
            ini.close()


@case("prod.fan_in_one_initiator_many_targets", "prod", xproc=True, timeout=420)
def t_fan_in():
    """One initiator reads from / writes to N targets (one per other device) concurrently."""
    _need_devices(3)
    n = 32 * MiB
    tdevs = CFG.devices[1:]
    servers = []
    try:
        for i, dev in enumerate(tdevs):
            servers.append(RemoteTarget(dev, [("d", "device", n, 1000 + i)]))
        DEV.set(_d(0))
        ini = new_engine("initiator", _d(0))
        try:
            dsts = [make_buf("device", n, None, _d(0)) for _ in servers]
            src = make_buf("device", n, 1100, _d(0))
            dmems = [ini.register(t) for t in dsts]
            smem = ini.register(src)
            for srv in servers:
                ini.add_peer(srv.info)

            async def all_reads():
                await asyncio.gather(*[ini.read_ranges(m, s.regions["d"], [(0, 0, n)]) for m, s in zip(dmems, servers)])

            async def all_writes():
                await asyncio.gather(*[ini.write_ranges(smem, s.regions["d"], [(0, 0, n)]) for s in servers])

            t0 = time.monotonic()
            asyncio.run(all_reads())
            t_read = time.monotonic() - t0
            for dst, srv, dev in zip(dsts, servers, tdevs):
                check_equal(dst, srv.expected("d"), f"fan-in READ from target on dev {dev}")
            asyncio.run(all_writes())
            for srv, dev in zip(servers, tdevs):
                check_equal(srv.get("d"), src, f"fan-in WRITE to target on dev {dev}")
            assert_idle(ini)
        finally:
            ini.close()
    finally:
        for srv in servers:
            srv.stop()
    return {"targets": tdevs, "aggregate_read_GBps": round(len(servers) * n / t_read / 1e9, 2)}


@case("prod.fan_out_many_initiators_one_target", "prod", xproc=True, timeout=420)
def t_fan_out():
    """N initiator processes (one per other device) read one target concurrently and write disjoint segments."""
    _need_devices(3)
    n, seg = 32 * MiB, 4 * MiB
    idevs = CFG.devices[1:]
    with RemoteTarget(_d(0), [("ro", "device", n, 1200), ("rw", "device", len(idevs) * seg, 1201)]) as srv:
        ctx = mp.get_context("spawn")
        rep_q = ctx.Queue()
        procs = []
        for i, dev in enumerate(idevs):
            args = (dataclasses.asdict(CFG), dev, srv.info, srv.regions["ro"], 1200, srv.regions["rw"], (i * seg, seg), 1300 + i, rep_q)
            procs.append(ctx.Process(target=_initiator_worker_main, args=args, daemon=True, name=f"selftest-initiator-dev{dev}"))
        for p in procs:
            p.start()
        errors, done = [], 0
        deadline = time.monotonic() + _scaled(300)
        while done < len(procs):
            try:
                status, payload = rep_q.get(timeout=1.0)
            except queue.Empty:
                if time.monotonic() > deadline:
                    errors.append(f"only {done}/{len(procs)} initiators reported within the deadline")
                    break
                dead = [p.name for p in procs if not p.is_alive() and p.exitcode not in (0, None)]
                if dead and rep_q.empty():
                    errors.append(f"initiator processes died without reporting: {dead}")
                    break
                continue
            done += 1
            if status != "ok":
                errors.append(payload)
        for p in procs:
            p.join(30)
            if p.is_alive():
                p.kill()
        if errors:
            raise AssertionError("\n".join(errors))
        got = srv.get("rw")
        for i, dev in enumerate(idevs):
            check_equal(got[i * seg : (i + 1) * seg], pattern(seg, 1300 + i), f"segment written by initiator on dev {dev}")
    return {"initiators": idevs}


@case("prod.transfers_from_other_threads", "prod", xproc=True)
def t_thread_affinity():
    """Engine built on the main thread, used from a fresh thread and from a long-lived background event loop."""
    n = 8 * MiB
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("d", "device", n, 1400)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            exp = srv.expected("d")

            box: dict[str, Any] = {}

            def worker():
                try:
                    xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
                except BaseException as e:  # noqa: BLE001
                    box["error"] = traceback.format_exc()
                    box["exc"] = e

            th = threading.Thread(target=worker, name="selftest-fresh-thread")
            with watchdog(_scaled(120), "transfer from a fresh thread"):
                th.start()
                th.join()
            if "error" in box:
                raise AssertionError(f"transfer from a fresh thread (no set_device there) failed:\n{box['error']}")
            check_equal(dst, exp, "READ issued from a fresh thread")
            details["fresh_thread"] = "ok"

            loop = asyncio.new_event_loop()
            loop_thread = threading.Thread(target=loop.run_forever, name="selftest-bg-loop", daemon=True)
            loop_thread.start()
            try:
                with watchdog(_scaled(180), "transfers on a background event loop"):
                    for i in range(10):
                        dst.zero_()
                        DEV.sync(idev)
                        fut = asyncio.run_coroutine_threadsafe(ini.read_ranges(dmem, srv.regions["d"], [(0, 0, n)]), loop)
                        fut.result()
                        check_equal(dst, exp, f"READ #{i} on a background event loop")
            finally:
                loop.call_soon_threadsafe(loop.stop)
                loop_thread.join(10)
            details["background_loop"] = "ok"
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("prod.peer_restart_same_endpoint", "prod", params=[{"invalidate_first": False}, {"invalidate_first": True}], xproc=True)
def t_peer_restart(invalidate_first):
    """A target restarts on the same port with the same buffer addresses but new data; the initiator must not read stale bytes."""
    n = 4 * MiB
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("h", "host", n, 1500), ("d", "device", n, 1501)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            old_info, old_endpoint = srv.info, srv.endpoint
            ini.add_peer(srv.info)
            for name in ("h", "d"):
                xfer(ini, "READ", dmem, srv.regions[name], [(0, 0, n)])
                check_equal(dst, srv.expected(name), f"before restart: {name}")
            old_peer = srv.regions["d"].peer
            srv.restart(reuse_port=True, seed_bump=7)
            details["endpoint_before"], details["endpoint_after"] = old_endpoint, srv.endpoint
            details["connect_info_changed"] = srv.info != old_info
            if not details["connect_info_changed"]:
                raise AssertionError("a restarted target produced identical connect_info bytes; peers cannot detect the restart")
            if invalidate_first:
                ini.invalidate_peer(old_peer)
            ini.add_peer(srv.info)
            for name in ("h", "d"):
                dst.zero_()
                DEV.sync(idev)
                xfer(ini, "READ", dmem, srv.regions[name], [(0, 0, n)])
                check_equal(dst, srv.expected(name), f"after same-endpoint restart: {name} (stale data means the old link was reused)")
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("prod.peer_death_is_bounded_and_recoverable", "prod", xproc=True, timeout=420)
def t_peer_death():
    """A SIGKILLed target makes add_peer/READ fail in bounded time (never hang or return garbage); the engine then recovers."""
    n = 4 * MiB
    connect_t, xfer_t, drain_t = _scaled(10), _scaled(10), _scaled(2)
    bound = connect_t + xfer_t + drain_t + _scaled(20)
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {"bound_s": bound}
    DEV.set(idev)
    ini = new_engine("initiator", idev, connect_timeout=connect_t, xfer_timeout=xfer_t, orphan_drain_timeout=drain_t)
    try:
        dst = make_buf("device", n, None, idev)
        dmem = ini.register(dst)

        def failing_read(tag, region, info=None, last_contents=None):
            """add_peer(info) (if given) + READ must fail within the bound; either step may be the one that fails.

            With ``last_contents``, a READ that still succeeds is accepted only if it returns exactly those
            bytes: same-node transports (e.g. CUDA IPC) keep a dead peer's memory mapped, which is stale but
            never garbage. Anything else read from a dead peer fails the test.
            """
            t0 = time.monotonic()
            stage = "add_peer"
            with watchdog(bound + _scaled(30), f"{tag}: transfer against a dead peer"):
                try:
                    if info is not None:
                        ini.add_peer(info)
                    stage = "read"
                    dst.zero_()
                    DEV.sync(idev)
                    _, stall = asyncio.run(measure_loop_stall(ini.read_ranges(dmem, region, [(0, 0, n)])))
                    if last_contents is not None:
                        check_equal(dst, last_contents, f"{tag}: READ from a dead peer succeeded but returned other bytes")
                        details[tag] = {
                            "outcome": "succeeded with the dead peer's last bytes (memory still mapped by the transport)",
                            "elapsed_s": round(time.monotonic() - t0, 2),
                            "max_event_loop_stall_s": round(stall, 2),
                        }
                        return
                except AssertionError:
                    raise
                except Exception as e:  # noqa: BLE001
                    elapsed = time.monotonic() - t0
                    details[tag] = {
                        "failed_at": stage,
                        "error": f"{type(e).__name__}: {str(e)[:300]}",
                        "elapsed_s": round(elapsed, 2),
                        "max_event_loop_stall_s": round(getattr(e, "loop_stall", -1), 2),
                    }
                    if elapsed > bound:
                        raise AssertionError(f"{tag}: failed only after {elapsed:.1f}s (bound {bound:.0f}s)") from e
                    return
            raise AssertionError(f"{tag}: READ from a SIGKILLed target succeeded")

        srv = RemoteTarget(tdev, [("d", "device", n, 1600)])
        region = srv.regions["d"]
        srv.kill()
        failing_read("dead_before_connect", region, info=srv.info)
        ini.invalidate_peer(region.peer)

        srv = RemoteTarget(tdev, [("d", "device", n, 1601)])
        try:
            ini.add_peer(srv.info)
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
            check_equal(dst, srv.expected("d"), "read before the kill")
            srv.kill()
            failing_read("dead_after_connect", srv.regions["d"], last_contents=srv.expected("d"))
            ini.invalidate_peer(srv.regions["d"].peer)
        finally:
            srv.kill()

        with watchdog(_scaled(60), "quiesce after peer death"):
            ini.quiesce(_scaled(30))
        with RemoteTarget(tdev, [("d", "device", n, 1602)]) as srv:
            ini.add_peer(srv.info)
            dst.zero_()
            DEV.sync(idev)
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
            check_equal(dst, srv.expected("d"), "read from a fresh target after two peer deaths")
            dst.copy_(pattern(n, 1699))
            DEV.sync(idev)
            xfer(ini, "WRITE", dmem, srv.regions["d"], [(0, 0, n)])
            check_equal(srv.get("d"), dst, "write to a fresh target after two peer deaths")
            assert_idle(ini)
        details["recovered"] = True
    finally:
        with watchdog(_scaled(60), "initiator.close() after peer deaths"):
            ini.close()
    return details


@case("prod.timeout_then_recover", "prod", xproc=True, timeout=420)
def t_timeout_recover():
    """An overdue transfer raises TimeoutError, quiesce() drains it, and the same engine then transfers bit-exact again."""
    n = 256 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {"rounds": []}
    with RemoteTarget(tdev, [("d", "device", n, 1700)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev, xfer_timeout=60.0, orphan_drain_timeout=_scaled(5))
        try:
            dst = make_buf("device", n, None, idev)
            src = make_buf("device", n, 1701, idev)
            dmem, smem = ini.register(dst), ini.register(src)
            ini.add_peer(srv.info)
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, 4096)])
            exp = srv.expected("d")
            timed_out = 0
            for rnd, op in enumerate(("READ", "READ", "WRITE")):
                info: dict[str, Any] = {"op": op}
                ini.xfer_timeout = 1e-4
                with watchdog(_scaled(120), f"round {rnd}: overdue {op}"):
                    try:
                        xfer(ini, op, dmem if op == "READ" else smem, srv.regions["d"], [(0, 0, n)])
                        info["overdue"] = "completed before the deadline"
                    except TimeoutError as e:
                        info["overdue"] = f"TimeoutError: {e}"
                        timed_out += 1
                ini.xfer_timeout = 60.0
                with watchdog(_scaled(90), f"round {rnd}: quiesce after timeout"):
                    ini.quiesce(_scaled(60))
                assert_idle(ini, f"round {rnd} after quiesce")
                if op == "WRITE":
                    srv.fill("d", 1700)
                ini.add_peer(srv.info)
                dst.zero_()
                DEV.sync(idev)
                xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
                check_equal(dst, exp, f"round {rnd}: READ after a timed-out {op}")
                xfer(ini, "WRITE", smem, srv.regions["d"], [(0, 0, n)])
                check_equal(srv.get("d"), src, f"round {rnd}: WRITE after a timed-out {op}")
                srv.fill("d", 1700)
                details["rounds"].append(info)
            details["timed_out_rounds"] = timed_out
            if timed_out == 0:
                details["note"] = "256 MiB always finished within 0.1 ms; the timeout path was not exercised"
        finally:
            ini.close()
    return details


@case("prod.cancel_then_quiesce", "prod", xproc=True, timeout=420)
def t_cancel_quiesce():
    """Cancelling an in-flight READ never leaves DMA running after quiesce(); the buffer is reusable bit-exact."""
    n = 512 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {"cancelled_in_flight": 0, "completed_before_cancel": 0}
    with RemoteTarget(tdev, [("d", "device", n, 1800)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            exp = srv.expected("d")
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, 4096)])
            for rnd, delay in enumerate((0.0, 0.0002, 0.0005, 0.001, 0.003)):

                async def start_and_cancel():
                    task = asyncio.ensure_future(ini.read_ranges(dmem, srv.regions["d"], [(0, 0, n)]))
                    await asyncio.sleep(delay)
                    task.cancel()
                    try:
                        await task
                        details["completed_before_cancel"] += 1
                    except asyncio.CancelledError:
                        details["cancelled_in_flight"] += 1

                with watchdog(_scaled(120), f"round {rnd}: cancel + quiesce"):
                    asyncio.run(start_and_cancel())
                    ini.quiesce(_scaled(60))
                assert_idle(ini, f"round {rnd} after quiesce")
                dst.fill_(0x5A)
                DEV.sync(idev)
                time.sleep(0.02)
                if not bool((dst == 0x5A).all().item()):
                    raise AssertionError(f"round {rnd}: a cancelled READ still wrote into the 512 MiB buffer after quiesce()")
                xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
                check_equal(dst, exp, f"round {rnd}: READ after cancel + quiesce")
            assert_idle(ini)
            if details["cancelled_in_flight"] == 0:
                details["note"] = "every 512 MiB READ finished before cancel(); the cancellation path was not exercised"
        finally:
            ini.close()
    return details


@case("prod.long_run_random_plans", "prod", xproc=True, timeout=600)
def t_long_random():
    """Hundreds of random READ/WRITE plans (sizes 1 B..256 KiB, scattered) checked against a shadow copy."""
    box, nboxes = 256 * 1024, 128
    n = box * nboxes
    iters = 1000 if CFG.big else 200
    rng = random.Random(1234)
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("d", "device", n, 1900), ("h", "host", n, 1901)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            loc = make_buf("device", n, None, idev)
            src = make_buf("device", n, 1902, idev)
            lmem, smem = ini.register(loc), ini.register(src)
            ini.add_peer(srv.info)
            shadow = {name: srv.expected(name).clone() for name in ("d", "h")}
            shadow_loc = torch.zeros(n, dtype=torch.uint8)
            src_cpu = src.cpu()
            stats = {"READ": 0, "WRITE": 0, "ranges": 0, "bytes": 0}
            for it in range(iters):
                op = rng.choice(("READ", "WRITE"))
                name = rng.choice(("d", "h"))
                k = rng.randint(1, 16)
                lboxes, rboxes = rng.sample(range(nboxes), k), rng.sample(range(nboxes), k)
                ranges = []
                for lb, rb in zip(lboxes, rboxes):
                    sub = rng.randrange(box)
                    size = rng.randint(1, box - sub)
                    ranges.append((lb * box + sub, rb * box + sub, size))
                xfer(ini, op, lmem if op == "READ" else smem, srv.regions[name], ranges)
                for lo, ro, sz in ranges:
                    if op == "READ":
                        shadow_loc[lo : lo + sz] = shadow[name][ro : ro + sz]
                    else:
                        shadow[name][ro : ro + sz] = src_cpu[lo : lo + sz]
                stats[op] += 1
                stats["ranges"] += len(ranges)
                stats["bytes"] += sum(sz for _, _, sz in ranges)
                if op == "READ" or it % 25 == 0:
                    check_equal(loc, shadow_loc, f"iteration {it}: local buffer vs shadow")
                if it % 50 == 49 or it == iters - 1:
                    for nm in ("d", "h"):
                        check_equal(srv.get(nm), shadow[nm], f"iteration {it}: remote {nm} vs shadow")
            assert_idle(ini)
        finally:
            ini.close()
    return stats


@case("prod.lifecycle_churn_no_leaks", "prod", xproc=True, timeout=600)
def t_churn():
    """Create/use/close initiators 20x (target restarted every 5) and targets 10x in-process; fds/threads must not leak."""
    n = 1 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    with RemoteTarget(tdev, [("d", "device", n, 2000)]) as srv:
        DEV.set(idev)
        dst = make_buf("device", n, None, idev)
        spare = make_buf("host", n, None)

        def one_cycle(i):
            ini = new_engine("initiator", idev)
            try:
                dmem = ini.register(dst)
                ini.register(spare)
                ini.add_peer(srv.info)
                dst.zero_()
                DEV.sync(idev)
                xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
                check_equal(dst, srv.expected("d"), f"cycle {i} READ")
                xfer(ini, "WRITE", dmem, srv.regions["d"], [(0, 0, n // 2)])  # writes back identical bytes
                ini.quiesce(10)
                ini.quiesce(10)
            finally:
                ini.close()
            ini.close()  # idempotent

        one_cycle(-1)
        gc.collect()
        before, srv_before = _proc_counts(), srv.call("stats")
        t0 = time.monotonic()
        for i in range(20):
            if i and i % 5 == 0:
                srv.restart(reuse_port=bool(i % 10), seed_bump=1)
            one_cycle(i)
        details["initiator_cycle_avg_s"] = round((time.monotonic() - t0) / 20, 3)
        gc.collect()
        after, srv_after = _proc_counts(), srv.call("stats")
        details.update(initiator_before=before, initiator_after=after, target_before=srv_before, target_after=srv_after)

    DEV.set(_d(0))
    for _ in range(1):
        tgt = new_engine("target", _d(0))
        tgt.register(make_buf("host", 4096, None))
        tgt.close()
    gc.collect()
    tgt_before = _proc_counts()
    t0 = time.monotonic()
    for i in range(10):
        tgt = new_engine("target", _d(0))
        tgt.register(make_buf("host", 4096, None))
        tgt.close()
        tgt.close()
    details["target_cycle_avg_s"] = round((time.monotonic() - t0) / 10, 3)
    gc.collect()
    tgt_after = _proc_counts()
    details.update(inproc_target_before=tgt_before, inproc_target_after=tgt_after)

    leaks = []
    for side, b, a in (("initiator", before, after), ("target", srv_before, srv_after), ("inproc_target", tgt_before, tgt_after)):
        for key, limit in (("fds", 64), ("os_threads", 32), ("threads", 8)):
            if key in b and key in a and a[key] - b[key] > limit:
                leaks.append(f"{side} {key}: {b[key]} -> {a[key]} over the churn (limit +{limit})")
    if leaks:
        raise AssertionError("resource leak:\n  " + "\n  ".join(leaks) + f"\n{details}")
    return details


@case("prod.write_visibility_and_buffer_reuse", "prod", xproc=True, timeout=300)
def t_write_visibility_and_reuse():
    """WRITE return guarantees remote visibility (hardware ACK) and safe immediate local source-buffer overwrite."""
    n = 32 * MiB
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("d", "device", n, 3300)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            src = make_buf("device", n, None, idev)
            smem = ini.register(src)
            ini.add_peer(srv.info)
            # Warm up connection first so the tight loop measures pure steady-state WRITE completion.
            src.copy_(pattern(n, 3301))
            DEV.sync(idev)
            xfer(ini, "WRITE", smem, srv.regions["d"], [(0, 0, n)])
            srv.verify_pattern("d", 3301)

            # 20 tight whole-slab WRITEs: immediately overwrite local src with 0xFF (no sleep/sync)
            # and immediately notify target over control plane to check full payload visibility.
            for rnd in range(20):
                seed = 3400 + rnd
                src.copy_(pattern(n, seed))
                DEV.sync(idev)
                xfer(ini, "WRITE", smem, srv.regions["d"], [(0, 0, n)])
                src.fill_(0xFF)  # must not corrupt in-flight DMA reading from src
                srv.verify_pattern("d", seed)

            # 10 tight scattered multi-range WRITEs with immediate source clobber.
            ranges = reverse_every_other(32, MiB)
            for rnd in range(10):
                base_seed = 3500 + rnd
                src_seed = 3600 + rnd
                srv.fill("d", base_seed)
                src.copy_(pattern(n, src_seed))
                DEV.sync(idev)
                xfer(ini, "WRITE", smem, srv.regions["d"], ranges)
                src.fill_(0xFF)
                srv.verify_ranges("d", src_seed, ranges, base_seed)
            assert_idle(ini)
        finally:
            ini.close()
    return {"whole_slab_rounds": 20, "scattered_rounds": 10, "slab_MiB": n // MiB}


def _bidir_peer_main(cfg: dict, dev_idx: int, n: int, b_info_q, a_info_q, b_done_q, a_done_q, err_q) -> None:
    tgt, ini = None, None
    sent_info = False
    try:
        _setup(cfg)
        faulthandler.enable(all_threads=True)
        DEV.set(dev_idx)
        tgt = new_engine("target", dev_idx)
        ini = new_engine("initiator", dev_idx)
        ro = make_buf("device", n, 4100, dev_idx)
        rw = make_buf("device", n, 4101, dev_idx)
        dst = make_buf("device", n, None, dev_idx)
        src = make_buf("device", n, 4102, dev_idx)
        ro_reg = tgt.register(ro).remote_region
        rw_reg = tgt.register(rw).remote_region
        dmem, smem = ini.register(dst), ini.register(src)

        b_info_q.put(("ok", (tgt.connect_info(), ro_reg, rw_reg)))
        sent_info = True
        status, payload = a_info_q.get(timeout=_scaled(120))
        if status != "ok":
            return
        a_info, a_ro, a_rw = payload
        ini.add_peer(a_info)

        exp_a = pattern(n, 4000)
        for rnd in range(3):
            dst.zero_()
            DEV.sync(dev_idx)
            xfer(ini, "READ", dmem, a_ro, [(0, 0, n)])
            check_equal(dst, exp_a, f"bidir peer B READ round {rnd}")
            xfer(ini, "WRITE", smem, a_rw, [(0, 0, n)])
        ini.quiesce(_scaled(30))
        assert_idle(ini, "bidir peer B")
        b_done_q.put("ready")
        if a_done_q.get(timeout=_scaled(120)) != "check":
            raise RuntimeError("bidir peer A aborted before check")
        DEV.sync(dev_idx)
        check_equal(rw, pattern(n, 4002), "bidir peer B received WRITE from A")
        err_q.put(("ok", None))
    except BaseException:  # noqa: BLE001
        if not sent_info:
            b_info_q.put(("err", traceback.format_exc()))
        else:
            b_done_q.put("err")
        err_q.put(("err", traceback.format_exc()))
    finally:
        if ini is not None:
            ini.close()
        if tgt is not None:
            tgt.close()


@case("prod.multi_slab_and_bidirectional_mesh", "prod", xproc=True, timeout=360)
def t_multi_slab_and_bidir():
    """Part 1: 16 remote + 8 local registered slabs interleaved. Part 2: both processes hold target+initiator concurrently."""
    tdev, idev = _placement("two_devices")
    slab_n = 2 * MiB
    specs = [(f"h{i}", "host", slab_n, 4200 + i) for i in range(8)] + [(f"d{i}", "device", slab_n, 4300 + i) for i in range(8)]
    with RemoteTarget(tdev, specs) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            lbufs = [make_buf("host" if i < 4 else "device", slab_n, 4400 + i, idev) for i in range(8)]
            lmems = [ini.register(t) for t in lbufs]
            ini.add_peer(srv.info)
            names = [s[0] for s in specs]
            rng = random.Random(42)
            rng.shuffle(names)
            for idx, name in enumerate(names):
                li = idx % 8
                lbufs[li].zero_()
                DEV.sync(idev)
                xfer(ini, "READ", lmems[li], srv.regions[name], [(0, 0, slab_n)])
                check_equal(lbufs[li], srv.expected(name), f"multi-slab READ {name} into local[{li}]")
                wseed = 4500 + idx
                lbufs[li].copy_(pattern(slab_n, wseed))
                DEV.sync(idev)
                xfer(ini, "WRITE", lmems[li], srv.regions[name], [(0, 0, slab_n)])
                srv.verify_pattern(name, wseed)
            assert_idle(ini, "multi-slab")
        finally:
            ini.close()

    # Part 2: bidirectional dual-role cross-process mesh (each process has target + initiator).
    n = 8 * MiB
    ctx = mp.get_context("spawn")
    a_info_q, b_info_q, a_done_q, b_done_q, err_q = ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue(), ctx.Queue()
    proc = ctx.Process(
        target=_bidir_peer_main,
        args=(dataclasses.asdict(CFG), idev, n, b_info_q, a_info_q, b_done_q, a_done_q, err_q),
        daemon=True,
        name="selftest-bidir-peer",
    )
    proc.start()
    tgt, ini = None, None
    try:
        DEV.set(tdev)
        tgt = new_engine("target", tdev)
        ini = new_engine("initiator", tdev)
        ro = make_buf("device", n, 4000, tdev)
        rw = make_buf("device", n, 4001, tdev)
        dst = make_buf("device", n, None, tdev)
        src = make_buf("device", n, 4002, tdev)
        ro_reg = tgt.register(ro).remote_region
        rw_reg = tgt.register(rw).remote_region
        dmem, smem = ini.register(dst), ini.register(src)

        a_info_q.put(("ok", (tgt.connect_info(), ro_reg, rw_reg)))
        status, payload = b_info_q.get(timeout=_scaled(120))
        if status != "ok":
            raise RuntimeError(f"bidir peer B failed startup:\n{payload}")
        b_info, b_ro, b_rw = payload
        ini.add_peer(b_info)

        exp_b = pattern(n, 4100)
        for rnd in range(3):
            dst.zero_()
            DEV.sync(tdev)
            xfer(ini, "READ", dmem, b_ro, [(0, 0, n)])
            check_equal(dst, exp_b, f"bidir peer A READ round {rnd}")
            xfer(ini, "WRITE", smem, b_rw, [(0, 0, n)])
        ini.quiesce(_scaled(30))
        assert_idle(ini, "bidir peer A")
        a_done_q.put("check")
        if b_done_q.get(timeout=_scaled(120)) != "ready":
            raise RuntimeError("bidir peer B failed during transfer")
        DEV.sync(tdev)
        check_equal(rw, pattern(n, 4102), "bidir peer A received WRITE from B")
        st, tb = err_q.get(timeout=_scaled(60))
        if st != "ok":
            raise AssertionError(f"bidir peer B failed:\n{tb}")
        proc.join(_scaled(30))
        assert not proc.is_alive() and proc.exitcode == 0, f"bidir peer B exited abnormally: {proc.exitcode}"
    finally:
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        if ini is not None:
            ini.close()
        if tgt is not None:
            tgt.close()
    return {"remote_slabs": len(specs), "local_slabs": 8, "bidirectional_mesh": "ok"}


@case("prod.target_reregister_new_slab", "prod", xproc=True)
def t_target_reregister():
    """Target swaps a slab (unregister + register a new address); initiator invalidates, re-adds the peer and reads it."""
    n = 4 * MiB
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("a", "device", n, 2100)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            xfer(ini, "READ", dmem, srv.regions["a"], [(0, 0, n)])
            check_equal(dst, srv.expected("a"), "slab a")
            peer = srv.regions["a"].peer
            srv.unregister("a")
            region_b = srv.register("b", "device", n, 2101)
            ini.invalidate_peer(peer)
            ini.add_peer(srv.info)
            dst.zero_()
            DEV.sync(idev)
            xfer(ini, "READ", dmem, region_b, [(0, 0, n)])
            check_equal(dst, srv.expected("b"), "slab b registered after a was unregistered")
            assert_idle(ini)
        finally:
            ini.close()


# ---------------------------------------------------------------- probes


@case("probe.register_after_connect_initiator", "probe", xproc=True)
def t_late_register_initiator():
    """Initiator registers a new buffer after its first transfer: works, or fails cleanly without poisoning old buffers."""
    n = 2 * MiB
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("d", "device", n, 2200)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            early = make_buf("device", n, None, idev)
            emem = ini.register(early)
            ini.add_peer(srv.info)
            xfer(ini, "READ", emem, srv.regions["d"], [(0, 0, n)])
            late = make_buf("device", n, None, idev)
            late_mem = None

            def do_register():
                nonlocal late_mem
                late_mem = ini.register(late)

            details["late_register"] = outcome(do_register)
            if late_mem is not None:
                details["late_read"] = outcome(lambda: xfer(ini, "READ", late_mem, srv.regions["d"], [(0, 0, n)]))
                if details["late_read"] == "ok":
                    check_equal(late, srv.expected("d"), "READ into a buffer registered after connect")
            early.zero_()
            DEV.sync(idev)
            details["early_buffer_after"] = outcome(lambda: xfer(ini, "READ", emem, srv.regions["d"], [(0, 0, n)]))
            if details["early_buffer_after"] != "ok":
                raise AssertionError(f"a late register() broke transfers on buffers registered before connect: {details}")
            check_equal(early, srv.expected("d"), "early buffer after a late register()")
        finally:
            ini.close()
    return details


@case("probe.register_after_connect_target", "probe", xproc=True)
def t_late_register_target():
    """Target registers a slab after the initiator connected: visible without reconnect? With invalidate+add_peer?"""
    n = 2 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    with RemoteTarget(tdev, [("d", "device", n, 2300)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
            late = None

            def do_target_reg():
                nonlocal late
                late = srv.register("late", "device", n, 2301)

            details["target_late_register"] = outcome(do_target_reg)
            if late is not None:
                dst.zero_()
                DEV.sync(idev)
                details["late_slab_without_reconnect"] = outcome(lambda: xfer(ini, "READ", dmem, late, [(0, 0, n)]))
                if details["late_slab_without_reconnect"] == "ok":
                    check_equal(dst, srv.expected("late"), "late target slab read without reconnect")
                ini.invalidate_peer(late.peer)
                ini.add_peer(srv.info)
                dst.zero_()
                DEV.sync(idev)
                details["late_slab_after_reconnect"] = outcome(lambda: xfer(ini, "READ", dmem, late, [(0, 0, n)]))
                if details["late_slab_after_reconnect"] == "ok":
                    check_equal(dst, srv.expected("late"), "late target slab after invalidate_peer + add_peer")
            else:
                # Even if late target register is rejected, previously registered slab must remain usable.
                dst.zero_()
                DEV.sync(idev)
                xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
                check_equal(dst, srv.expected("d"), "existing target slab after rejected late register()")
            peer = srv.regions["d"].peer
            stale = srv.regions["d"]
            srv.unregister("d")
            ini.invalidate_peer(peer)
            ini.add_peer(srv.info)
            dst.zero_()
            DEV.sync(idev)
            details["read_unregistered_target_slab"] = outcome(lambda: xfer(ini, "READ", dmem, stale, [(0, 0, n)]))
            assert_idle(ini)
        finally:
            ini.close()
    return details


@case("probe.register_tensor_views", "probe", xproc=True)
def t_tensor_views():
    """Registering tensor views inside a larger allocation on both sides: 64 KiB aligned view and odd-offset view."""
    n = 2 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    for label, kind in (("aligned_64KiB", "device_view_aligned"), ("odd_4099B", "device_view")):
        row: dict[str, Any] = {}
        try:
            srv = RemoteTarget(tdev, [("v", kind, n, 2400)])
        except Exception as e:  # noqa: BLE001
            row["target_register"] = f"error: {str(e)[-400:]}"
            details[label] = row
            continue
        with srv:
            DEV.set(idev)
            ini = new_engine("initiator", idev)
            try:
                dst = make_buf(kind, n, None, idev)
                dmem = None

                def reg():
                    nonlocal dmem
                    dmem = ini.register(dst)

                row["initiator_register"] = outcome(reg)
                if dmem is not None:
                    ini.add_peer(srv.info)
                    row["read_view_to_view"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["v"], [(0, 0, n)]))
                    if row["read_view_to_view"] == "ok":
                        check_equal(dst, srv.expected("v"), f"{label} view-to-view READ")
            finally:
                ini.close()
        details[label] = row
    return details


@case("probe.comm_mode", "probe", params=[{"mode": "hixl_cs"}, {"mode": "comm"}], xproc=True, hixl_only=True)
def t_comm_mode(mode):
    """Non-default HIXL comm_mode on both sides: does it work, and does it transfer correctly?"""
    n = 4 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {"options": _normalize_hixl_options(None, mode)}
    try:
        srv = RemoteTarget(tdev, [("d", "device", n, 2500)], comm_mode=mode)
    except Exception as e:  # noqa: BLE001
        details["target"] = f"error: {str(e)[-400:]}"
        return details
    with srv:
        DEV.set(idev)
        try:
            ini = new_engine("initiator", idev, comm_mode=mode)
        except Exception as e:  # noqa: BLE001
            details["initiator"] = f"error: {type(e).__name__}: {e}"
            return details
        try:
            dst = make_buf("device", n, None, idev)
            dmem = None

            def reg():
                nonlocal dmem
                dmem = ini.register(dst)

            details["initiator_register"] = outcome(reg)
            if dmem is not None:
                ini.add_peer(srv.info)
                details["read"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)]))
                if details["read"] == "ok":
                    check_equal(dst, srv.expected("d"), f"comm_mode={mode} READ")
                    details["write"] = outcome(lambda: xfer(ini, "WRITE", dmem, srv.regions["d"], [(0, 0, n)]))
        finally:
            ini.close()
    return details


@case("probe.host_alloc_modes", "probe", params=[{"kind": "host_pinned"}, {"kind": "host_malloc"}], xproc=True)
def t_host_alloc(kind):
    """Which host allocation can be registered and transferred (verifies the alloc_pinned_host() choice)."""
    n = 4 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {"alloc_pinned_host_choice": _alloc_choice()}
    try:
        srv = RemoteTarget(tdev, [("h", kind, n, 2600)])
    except Exception as e:  # noqa: BLE001
        details["target_register"] = f"error: {str(e)[-400:]}"
        return details
    with srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf(kind, n, None, idev)
            dmem = None

            def reg():
                nonlocal dmem
                dmem = ini.register(dst)

            details["initiator_register"] = outcome(reg)
            if dmem is not None:
                ini.add_peer(srv.info)
                details["read_host_to_host"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["h"], [(0, 0, n)]))
                if details["read_host_to_host"] == "ok":
                    check_equal(dst, srv.expected("h"), f"{kind} host->host READ")
        finally:
            ini.close()
    return details


@case("probe.localhost_endpoint", "probe", xproc=True, hixl_only=True)
def t_localhost():
    """Both engines bound to 127.0.0.1 (single-node setups / containers without a routable IP)."""
    n = 1 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    try:
        srv = RemoteTarget(tdev, [("d", "device", n, 2700)], host="127.0.0.1")
    except Exception as e:  # noqa: BLE001
        return {"target": f"error: {str(e)[-400:]}"}
    with srv:
        DEV.set(idev)
        try:
            ini = new_engine("initiator", idev, host="127.0.0.1")
        except Exception as e:  # noqa: BLE001
            details["initiator"] = f"error: {type(e).__name__}: {e}"
            return details
        try:
            dst = make_buf("device", n, None, idev)
            dmem = None

            def reg():
                nonlocal dmem
                dmem = ini.register(dst)

            details["initiator_register"] = outcome(reg)
            if dmem is not None:
                ini.add_peer(srv.info)
                details["endpoint"] = srv.endpoint
                details["read"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)]))
                if details["read"] == "ok":
                    check_equal(dst, srv.expected("d"), "127.0.0.1 READ")
        finally:
            ini.close()
    return details


@case("probe.engine_built_in_fresh_thread", "probe", xproc=True)
def t_engine_in_thread():
    """Engine built and used inside a thread that never called set_device (e.g. a Ray/vLLM helper thread)."""
    n = 4 * MiB
    tdev, idev = _placement("two_devices")
    details = {}
    with RemoteTarget(tdev, [("d", "device", n, 2800)]) as srv:
        DEV.set(idev)
        dst = make_buf("device", n, None, idev)
        box: dict[str, Any] = {}

        def worker():
            ini = None
            try:
                ini = new_engine("initiator", idev)
                dmem = ini.register(dst)
                ini.add_peer(srv.info)
                box["read"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)]))
            except Exception as e:  # noqa: BLE001
                box["build"] = f"error: {type(e).__name__}: {e}"
            finally:
                if ini is not None:
                    ini.close()

        th = threading.Thread(target=worker, name="selftest-engine-thread")
        with watchdog(_scaled(120), "engine built in a fresh thread"):
            th.start()
            th.join()
        details.update(box)
        if box.get("read") == "ok":
            check_equal(dst, srv.expected("d"), "READ by an engine built in a fresh thread")
    return details


@case("probe.multithread_same_engine", "probe", xproc=True)
def t_multithread():
    """4 threads, each with its own event loop, share one initiator and issue 20 READs each."""
    n, nthreads = 16 * MiB, 4
    part = n // nthreads
    tdev, idev = _placement("two_devices")
    with RemoteTarget(tdev, [("d", "device", n, 2900)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            exp = srv.expected("d")
            errors: list[str] = []

            def worker(t):
                try:
                    DEV.set(idev)
                    for _ in range(20):
                        xfer(ini, "READ", dmem, srv.regions["d"], [(t * part, n - (t + 1) * part, part)])
                except Exception:  # noqa: BLE001
                    errors.append(f"thread {t}:\n{traceback.format_exc()}")

            threads = [threading.Thread(target=worker, args=(t,)) for t in range(nthreads)]
            with watchdog(_scaled(180), "4 threads sharing one initiator"):
                for th in threads:
                    th.start()
                for th in threads:
                    th.join()
            details = {"errors": [e[-600:] for e in errors]}
            if not errors:
                for t in range(nthreads):
                    check_equal(dst[t * part : (t + 1) * part], exp[n - (t + 1) * part : n - t * part], f"thread {t} part")
                assert_idle(ini)
        finally:
            ini.close()
    return details


@case("probe.close_with_transfer_in_flight", "probe", xproc=True)
def t_close_inflight():
    """close() while a large READ is in flight must neither crash nor hang; the target stays usable by a new initiator."""
    n = 512 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    with RemoteTarget(tdev, [("d", "device", n, 3000)]) as srv:
        DEV.set(idev)
        dst = make_buf("device", n, None, idev)
        ini = new_engine("initiator", idev)
        dmem = ini.register(dst)
        ini.add_peer(srv.info)
        xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, 4096)])
        dst.zero_()
        DEV.sync(idev)

        async def race():
            task = asyncio.ensure_future(ini.read_ranges(dmem, srv.regions["d"], [(0, 0, n)]))
            await asyncio.sleep(0.0005)
            details["close"] = outcome(ini.close)
            try:
                await asyncio.wait_for(task, _scaled(60))
                details["inflight_task"] = "completed"
                details["dst_matched_if_completed"] = bool(torch.equal(dst.cpu(), srv.expected("d")))
            except Exception as e:  # noqa: BLE001
                details["inflight_task"] = f"error: {type(e).__name__}: {str(e)[:200]}"

        with watchdog(_scaled(120), "close() with a transfer in flight"):
            asyncio.run(race())
        ini2 = new_engine("initiator", idev)
        try:
            dst2 = make_buf("device", 4 * MiB, None, idev)
            m2 = ini2.register(dst2)
            ini2.add_peer(srv.info)
            xfer(ini2, "READ", m2, srv.regions["d"], [(0, 0, 4 * MiB)])
            check_equal(dst2, srv.expected("d")[: 4 * MiB], "new initiator after the racing close()")
        finally:
            ini2.close()
    return details


@case("probe.read_after_target_engine_close", "probe", xproc=True)
def t_read_after_target_close():
    """Target closes its engine (process alive): the initiator's next READ should fail in bounded time, not hang."""
    n = 2 * MiB
    tdev, idev = _placement("two_devices")
    details: dict[str, Any] = {}
    with RemoteTarget(tdev, [("d", "device", n, 3100)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev, connect_timeout=_scaled(10), xfer_timeout=_scaled(10))
        try:
            dst = make_buf("device", n, None, idev)
            dmem = ini.register(dst)
            ini.add_peer(srv.info)
            xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)])
            srv.call("close_engine")
            t0 = time.monotonic()
            with watchdog(_scaled(90), "READ after the target closed its engine"):
                details["read_after_close"] = outcome(lambda: xfer(ini, "READ", dmem, srv.regions["d"], [(0, 0, n)]))
            details["elapsed_s"] = round(time.monotonic() - t0, 2)
        finally:
            with watchdog(_scaled(60), "initiator.close() after the target closed"):
                ini.close()
    return details


# ---------------------------------------------------------------- bench


@case("bench.bandwidth", "bench", xproc=True, timeout=900)
def t_bandwidth():
    """GB/s and small-op latency across processes/devices for the transfer directions verl uses."""
    sizes = [4096, MiB, 16 * MiB, 256 * MiB] + ([1024 * MiB] if CFG.big else [])
    n = max(sizes)
    tdev, idev = _placement("two_devices")
    out: dict[str, Any] = {"target_dev": tdev, "initiator_dev": idev}
    with RemoteTarget(tdev, [("h", "host", n, 3200), ("d", "device", n, 3201)]) as srv:
        DEV.set(idev)
        ini = new_engine("initiator", idev)
        try:
            ldev = make_buf("device", n, 3202, idev)
            lhost = make_buf("host", n, 3203)
            mdev, mhost = ini.register(ldev), ini.register(lhost)
            ini.add_peer(srv.info)
            directions = [
                ("READ remote host -> local device", "READ", mdev, "h"),
                ("READ remote device -> local device", "READ", mdev, "d"),
                ("READ remote device -> local host", "READ", mhost, "d"),
                ("WRITE local device -> remote device", "WRITE", mdev, "d"),
                ("WRITE local device -> remote host", "WRITE", mdev, "h"),
            ]
            for label, op, mem, remote in directions:
                row = {}
                for size in sizes:
                    iters = 200 if size <= MiB else max(3, min(50, (2 << 30) // size))

                    async def run(size=size, iters=iters):
                        call = ini.read_ranges if op == "READ" else ini.write_ranges
                        await call(mem, srv.regions[remote], [(0, 0, size)])
                        lat = []
                        for _ in range(iters):
                            t0 = time.perf_counter()
                            await call(mem, srv.regions[remote], [(0, 0, size)])
                            lat.append(time.perf_counter() - t0)
                        return lat

                    lat = sorted(asyncio.run(run()))
                    if size <= MiB:
                        row[_human(size)] = f"p50 {1e6 * lat[len(lat) // 2]:.0f}us p99 {1e6 * lat[int(len(lat) * 0.99)]:.0f}us"
                    else:
                        row[_human(size)] = f"{size * len(lat) / sum(lat) / 1e9:.2f} GB/s"
                out[label] = row
            batch = [(i * 4096, i * 4096, 4096) for i in range(1024)]
            t0 = time.perf_counter()
            xfer(ini, "READ", mdev, srv.regions["d"], batch)
            out["READ 1024 x 4 KiB in one call"] = f"{1e3 * (time.perf_counter() - t0):.2f}ms"
            srv.fill("d", 3299)
            ldev[: 16 * MiB].zero_()
            DEV.sync(idev)
            xfer(ini, "READ", mdev, srv.regions["d"], [(0, 0, 16 * MiB)])
            check_equal(ldev[: 16 * MiB], srv.expected("d")[: 16 * MiB], "post-bench sanity READ")
        finally:
            ini.close()
    return out


def _human(n: int) -> str:
    return f"{n // MiB}MiB" if n >= MiB else f"{n // 1024}KiB"


# ================================================================================================
# RUNNER
# ================================================================================================


def _emit_result(res: dict) -> None:
    sys.stdout.flush()
    sys.stdout.write(RESULT_MARK + json.dumps(res, default=str) + "\n")
    sys.stdout.flush()


def _skip_reason(tc: TestCase) -> Optional[str]:
    if tc.hixl_only and CFG.backend != "hixl":
        return f"HIXL-only test (backend={CFG.backend})"
    if tc.xproc and DEV.name == "cpu":
        return "cross-process tests need a real device (fake-hixl self-check runs on cpu)"
    return None


def _run_test_here(tc: TestCase) -> dict:
    global _CURRENT_TEST
    _CURRENT_TEST = tc.id
    res: dict[str, Any] = {"id": tc.id, "cat": tc.cat}
    reason = _skip_reason(tc)
    t0 = time.monotonic()
    if reason:
        res.update(status="SKIP", msg=reason)
    else:
        try:
            details = tc.fn(**tc.kwargs)
            res.update(status="PASS", msg="", details=details)
        except SkipTest as e:
            res.update(status="SKIP", msg=str(e))
        except BaseException as e:  # noqa: BLE001
            tb = traceback.format_exc()
            sys.stderr.write(tb)
            res.update(status="FAIL", msg=f"{type(e).__name__}: {e}", traceback=tb[-6000:])
    res["secs"] = round(time.monotonic() - t0, 2)
    return res


def _child_main(tid: str, cfg: dict) -> None:
    _setup(cfg)
    faulthandler.enable(all_threads=True)
    tc = next(t for t in TESTS if t.id == tid)
    timeout = _scaled(tc.timeout)
    faulthandler.dump_traceback_later(max(5.0, timeout - 15), exit=False)
    res = _run_test_here(tc)
    faulthandler.cancel_dump_traceback_later()
    _emit_result(res)


def _parse_child_log(path: str) -> Optional[dict]:
    found = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith(RESULT_MARK):
                with contextlib.suppress(json.JSONDecodeError):
                    found = json.loads(line[len(RESULT_MARK) :])
    return found


def _tail(path: str, n: int) -> str:
    with open(path, errors="replace") as f:
        lines = [ln for ln in f.readlines() if not ln.startswith(RESULT_MARK)]
    return "".join(lines[-n:])


def _run_test_subprocess(tc: TestCase, cfg: dict, logdir: str) -> dict:
    path = os.path.join(logdir, re.sub(r"[^A-Za-z0-9_.=,-]+", "_", tc.id) + ".log")
    timeout = _scaled(tc.timeout)
    cmd = [sys.executable, os.path.abspath(__file__), "--_child", tc.id, "--_cfg", json.dumps(cfg)]
    t0 = time.monotonic()
    with open(path, "w") as logf:
        logf.write(f"# {' '.join(cmd[:4])} ...\n# cfg={json.dumps(cfg)}\n")
        logf.flush()
        proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, start_new_session=True)
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        finally:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    secs = round(time.monotonic() - t0, 2)
    res = _parse_child_log(path)
    if res is not None and timed_out:
        res.update(status="FAIL", msg=f"EXIT-HANG: test finished ({res.get('status')}) but the process did not exit within {timeout:.0f}s")
    elif res is None and timed_out:
        res = {"id": tc.id, "cat": tc.cat, "status": "TIMEOUT", "msg": f"no result after {timeout:.0f}s (thread stacks in log)"}
    elif res is None:
        sig = -proc.returncode if proc.returncode < 0 else None
        what = f"killed by signal {signal.Signals(sig).name}" if sig else f"exit code {proc.returncode}"
        res = {"id": tc.id, "cat": tc.cat, "status": "CRASH", "msg": f"process died without a result ({what})"}
    elif res.get("status") == "PASS" and proc.returncode not in (0, None):
        res.update(status="FAIL", msg=f"test passed but the process exited with code {proc.returncode} (crash at teardown?)")
    res["secs"], res["log"] = secs, path
    return res


def _select(args) -> list[TestCase]:
    tests = TESTS
    if args.k:
        tests = [t for t in tests if any(k in t.id for k in args.k)]
    if args.skip:
        tests = [t for t in tests if not any(s in t.id for s in args.skip)]
    return tests


def _summary_line(res: dict) -> str:
    msg = (res.get("msg") or "").splitlines()
    first = msg[0][:160] if msg else ""
    return f"{res['status']:<8} {res['id']:<62} {res.get('secs', 0):>7.1f}s  {first}"


def _gate(results: list) -> bool:
    return all(r["status"] in ("PASS", "SKIP") for r in results)


def _record_results(payload: dict) -> None:
    path = os.path.abspath(__file__)
    with open(path) as f:
        text = f.read()
    body = json.dumps(payload, indent=1, default=str, sort_keys=False)
    block = "\n".join("# " + ln for ln in body.splitlines())
    begin, end = "# >>>>>> HARDWARE-RESULTS BEGIN", "# <<<<<< HARDWARE-RESULTS END"
    pat = re.compile("^" + re.escape(begin) + "$.*?^" + re.escape(end) + "$", re.S | re.M)
    new = pat.sub(lambda _m: f"{begin}\n{block}\n{end}", text, count=1)
    with open(path, "w") as f:
        f.write(new)
    print(f"recorded results into {path}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env", action="store_true", help="print the environment / HIXL API report and exit")
    ap.add_argument("--list", action="store_true", help="list tests and exit")
    ap.add_argument("-k", action="append", help="run tests whose id contains this substring (repeatable, OR)")
    ap.add_argument("--skip", action="append", help="skip tests whose id contains this substring (repeatable)")
    ap.add_argument("--inproc", action="store_true", help="run tests in this process (for pdb / full logs); no crash isolation")
    ap.add_argument("-v", "--verbose", action="store_true", help="DEBUG logging, including the backend's logger")
    ap.add_argument("--trace-hixl", action="store_true", help="log every hixl.Hixl call with arguments, return codes and timing")
    ap.add_argument("--ascend-log", action="store_true", help="set ASCEND_GLOBAL_LOG_LEVEL=1 and print CANN logs to stdout")
    ap.add_argument("--backend", default="hixl", choices=("hixl", "nixl"), help="nixl only validates the harness on CUDA")
    ap.add_argument("--device", default="auto", choices=("auto", "npu", "cuda", "cpu"))
    ap.add_argument("--devices", default="", help="comma-separated device indices to use (default: all visible)")
    ap.add_argument("--engine-kw", default="", help='JSON kwargs added to every engine, e.g. \'{"comm_mode": "comm"}\'')
    ap.add_argument("--timeout-scale", type=float, default=1.0, help="multiply every timeout / bound")
    ap.add_argument("--big", action="store_true", help="larger and longer variants (1 GiB bench, 1000 random plans)")
    ap.add_argument("--repeat", type=int, default=1, help="run the selection N times (flake hunting)")
    ap.add_argument("--fail-fast", action="store_true")
    ap.add_argument("--logdir", default="", help="per-test logs (default: ./hixl_selftest_logs/<timestamp>)")
    ap.add_argument("--json", default="", help="write full results as JSON")
    ap.add_argument("--record-results", action="store_true", help="run the full suite and embed results into this file")
    ap.add_argument("--export", default="", metavar="DIR", help="write VERL-SECTIONs back out as verl files and exit")
    ap.add_argument("--verl-src", default="", help="verl checkout for --backend nixl")
    ap.add_argument("--_child", default="", help=argparse.SUPPRESS)
    ap.add_argument("--_cfg", default="", help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args._child:
        _child_main(args._child, json.loads(args._cfg))
        return 0
    if args.export:
        for _path in export_sections(args.export):
            print(_path)
        return 0
    if args.list:
        for t in TESTS:
            print(f"{t.cat:<9} {t.id:<62} {t.doc}")
        return 0

    cfg = dataclasses.asdict(
        Cfg(
            backend=args.backend,
            device=args.device,
            devices=[int(x) for x in args.devices.split(",") if x.strip()] or None,
            timeout_scale=args.timeout_scale,
            trace=args.trace_hixl,
            verbose=args.verbose,
            big=args.big,
            verl_src=args.verl_src or None,
            engine_kw=json.loads(args.engine_kw) if args.engine_kw else None,
        )
    )
    _setup(cfg)
    cfg = dataclasses.asdict(CFG)

    if args.env:
        print(json.dumps(collect_env(), indent=1, default=str))
        return 0

    if args.record_results and (args.k or args.skip or args.inproc):
        print("--record-results runs the whole suite in subprocesses; drop -k/--skip/--inproc", file=sys.stderr)
        return 2
    if args.record_results and args.timeout_scale != 1.0:
        print(
            f"WARNING: --record-results with --timeout-scale {args.timeout_scale} != 1.0; "
            "final submission must use default --timeout-scale 1.0",
            file=sys.stderr,
        )
    tests = _select(args)
    if not tests:
        print("no test matches", file=sys.stderr)
        return 2
    logdir = args.logdir or os.path.join(os.getcwd(), "hixl_selftest_logs", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(logdir, exist_ok=True)
    print(f"backend={CFG.backend} device={DEV.name} devices={CFG.devices} tests={len(tests)} logs={logdir}")

    results = []
    for rep in range(args.repeat):
        for tc in tests:
            print(f"--> {tc.id}" + (f" (repeat {rep + 1}/{args.repeat})" if args.repeat > 1 else ""), flush=True)
            if args.inproc or _skip_reason(tc):
                res = _run_test_here(tc)
            else:
                res = _run_test_subprocess(tc, cfg, logdir)
            results.append(res)
            print(_summary_line(res), flush=True)
            if res["status"] not in ("PASS", "SKIP"):
                for ln in (res.get("msg") or "").splitlines()[1:15]:
                    print(f"         {ln}")
                if res.get("log") and res["status"] in ("CRASH", "TIMEOUT", "FAIL"):
                    print(f"         log: {res['log']}")
                    if res["status"] in ("CRASH", "TIMEOUT"):
                        print("         " + _tail(res["log"], 25).replace("\n", "\n         "))
                if args.fail_fast:
                    break
        else:
            continue
        break

    counts: dict[str, int] = {}
    for r in results:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    ok = _gate(results)
    print("\n" + "=" * 100)
    for r in results:
        print(_summary_line(r))
    print("=" * 100)
    print(f"{'GATE PASSED' if ok else 'GATE FAILED'}: {counts}")

    env = next((r.get("details") for r in results if r["id"] == "env.report" and r.get("details")), None)
    payload = {
        "when": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "gate": "PASSED" if ok else "FAILED",
        "non_default_timeout_scale": args.timeout_scale != 1.0,
        "counts": counts,
        "cfg": cfg,
        "argv": sys.argv[1:],
        "results": [{k: v for k, v in r.items() if k not in ("log", "traceback")} for r in results],
        "env": env,
    }
    if args.json:
        with open(args.json, "w") as f:
            json.dump({**payload, "results": results}, f, indent=1, default=str)
        print(f"wrote {args.json}")
    if args.record_results:
        _record_results(payload)
    return 0 if ok else 1


# >>>>>> HARDWARE-RESULTS BEGIN
# (empty: run `python hixl_p2p_selftest.py --record-results` on the final code)
# <<<<<< HARDWARE-RESULTS END

if __name__ == "__main__":
    sys.exit(main())
