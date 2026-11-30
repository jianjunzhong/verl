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
"""The P2P contract, on the loopback backend: no accelerator and no fabric needed.

What a backend must get right is exercised here against ``loopback``; ``nixl`` and ``hixl`` are
the same tests on hardware. The container-NIC filtering that keeps ``nixl_agent()`` from dying in
``uct_iface_open`` is tested against a fake sysfs tree, since a CI runner has neither a good nor
a bad RoCE device.
"""

import asyncio

import pytest
import torch

from verl.plugin.platform.p2p import P2PBackendRegistry, P2PEngine, RemoteRegion
from verl.plugin.platform.p2p.loopback import LoopbackEngine
from verl.plugin.platform.p2p.nic import local_rdma_devices, select_rdma_device


@pytest.fixture
def pair():
    """A target holding 1 MiB of known bytes and an initiator connected to it."""
    target, initiator = LoopbackEngine(role="target"), LoopbackEngine(role="initiator")
    slab = torch.arange(1 << 20, dtype=torch.int32).view(torch.uint8).clone()
    mem = target.register(slab)
    region = target.remote_region(mem)
    initiator.add_peer(target.connect_info())
    try:
        yield target, initiator, slab, region
    finally:
        initiator.close()
        target.close()


def _read(initiator, dst_mem, region, ranges):
    asyncio.run(initiator.read_ranges(dst_mem, region, ranges))


def test_read_ranges_lands_exactly_the_requested_bytes(pair):
    _target, initiator, slab, region = pair
    dst = torch.zeros(4096, dtype=torch.uint8)
    mem = initiator.register(dst)
    _read(initiator, mem, region, [(0, 1024, 2048), (2048, 1 << 19, 2048)])
    assert torch.equal(dst[:2048], slab[1024:3072])
    assert torch.equal(dst[2048:], slab[1 << 19 : (1 << 19) + 2048])


def test_empty_read_is_a_no_op(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(16, dtype=torch.uint8))
    _read(initiator, mem, region, [])


def test_reading_from_an_unknown_peer_is_refused(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    stranger = RemoteRegion("127.0.0.1:1", region.addr, region.nbytes, "host", 0)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, stranger, [(0, 0, 64)])


def test_reading_outside_a_registered_region_is_refused(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    beyond = RemoteRegion(region.peer, region.addr + region.nbytes, 64, "host", 0)
    # the target refuses and drops the connection rather than dereferencing the address
    with pytest.raises((ConnectionError, OSError)):
        _read(initiator, mem, beyond, [(0, 0, 64)])


def test_invalidate_peer_drops_the_connection(pair):
    _target, initiator, _slab, region = pair
    mem = initiator.register(torch.zeros(64, dtype=torch.uint8))
    _read(initiator, mem, region, [(0, 0, 64)])
    initiator.invalidate_peer(region.peer)
    with pytest.raises(RuntimeError, match="unknown"):
        _read(initiator, mem, region, [(0, 0, 64)])


def test_an_initiator_has_nothing_to_offer():
    engine = LoopbackEngine(role="initiator")
    mem = engine.register(torch.zeros(64, dtype=torch.uint8))
    with pytest.raises(RuntimeError, match="initiator"):
        engine.remote_region(mem)
    engine.close()


def test_split_caps_one_descriptor_and_keeps_the_bytes():
    engine = LoopbackEngine(role="initiator")
    engine.max_read_bytes = 1024
    assert engine.split([(0, 100, 2500)]) == [(0, 100, 1024), (1024, 1124, 1024), (2048, 2148, 452)]
    assert sum(n for _lo, _ro, n in engine.split([(0, 0, 4097)])) == 4097
    engine.close()


def test_oversized_read_is_split_and_still_correct(pair):
    _target, initiator, slab, region = pair
    initiator.max_read_bytes = 4096
    dst = torch.zeros(1 << 16, dtype=torch.uint8)
    mem = initiator.register(dst)
    _read(initiator, mem, region, [(0, 0, 1 << 16)])
    assert torch.equal(dst, slab[: 1 << 16])


# ---------------------------------------------------------------- registry


def test_registry_resolution_order():
    @P2PBackendRegistry.register("test-vendor-backend", vendor="test-vendor")
    class _Vendor(P2PEngine):
        def register(self, tensor): ...
        def unregister(self, mem): ...
        def remote_region(self, mem): ...
        def connect_info(self): ...
        def add_peer(self, info): ...
        async def read_ranges(self, mem, region, ranges): ...
        def close(self): ...

    assert P2PBackendRegistry.resolve("test-vendor-backend") is _Vendor
    assert P2PBackendRegistry.resolve("auto", vendor="test-vendor") is _Vendor
    # the vendor's own backend wins over the platform default
    assert P2PBackendRegistry.resolve("auto", vendor="test-vendor", default="loopback") is _Vendor
    assert P2PBackendRegistry.resolve("auto", vendor="nobody", default="loopback") is LoopbackEngine
    assert P2PBackendRegistry.resolve("auto", vendor="nobody") is None


def test_an_unknown_backend_is_an_error_rather_than_a_fallback():
    with pytest.raises(ValueError, match="not available"):
        P2PBackendRegistry.resolve("no-such-backend", default="loopback")


def test_platform_hands_out_the_engine_it_has(monkeypatch):
    from verl.plugin.platform import get_platform

    platform = get_platform()
    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: "loopback", raising=False)
    engine = platform.new_p2p_engine(role="initiator")
    assert isinstance(engine, LoopbackEngine)
    engine.close()
    monkeypatch.setattr(type(platform), "default_p2p_backend", lambda self: None, raising=False)
    assert platform.new_p2p_engine(role="initiator") is None


def test_alloc_pinned_host_is_a_flat_byte_buffer():
    from verl.plugin.platform import get_platform

    slab = get_platform().alloc_pinned_host(4096)
    assert slab.dtype == torch.uint8 and slab.numel() == 4096 and slab.device.type == "cpu"


# ---------------------------------------------------------------- container NICs


def _fake_sysfs(tmp_path, devices):
    for device, gids in devices.items():
        port = tmp_path / device / "ports" / "1" / "gids"
        port.mkdir(parents=True)
        for i, gid in enumerate(gids):
            (port / str(i)).write_text(gid + "\n")
    return str(tmp_path)


def test_empty_gid_devices_are_dropped(tmp_path):
    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    root = _fake_sysfs(
        tmp_path,
        {
            "mlx5_bond_0": [zero, "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"],
            "mlx5_bond_1": [zero, zero],
        },
    )
    assert local_rdma_devices(root) == ["mlx5_bond_0:1"]


def test_no_usable_device_at_all(tmp_path):
    zero = "0000:0000:0000:0000:0000:0000:0000:0000"
    root = _fake_sysfs(tmp_path, {"mlx5_bond_0": [zero]})
    assert local_rdma_devices(root) == []
    assert select_rdma_device(0, root) is None


def test_one_nic_per_local_rank(tmp_path):
    gid = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"
    root = _fake_sysfs(tmp_path, {f"mlx5_bond_{i}": [gid] for i in range(4)})
    assert [select_rdma_device(rank, root) for rank in range(5)] == [
        "mlx5_bond_0:1",
        "mlx5_bond_1:1",
        "mlx5_bond_2:1",
        "mlx5_bond_3:1",
        "mlx5_bond_0:1",
    ]


def test_missing_sysfs_is_not_an_error(tmp_path):
    assert local_rdma_devices(str(tmp_path / "nothing-here")) == []


def test_host_nics_without_a_uverbs_device_are_dropped(tmp_path):
    """sysfs shows a container the host's NICs, GIDs and all; only /dev/infiniband says which
    ones it can open. This is the 4x H20 container: a live GID on mlx5_0, which is not mapped."""
    gid = "fe80:0000:0000:0000:5054:00ff:fe60:9505"
    root = _fake_sysfs(tmp_path / "class" / "infiniband", {"mlx5_0": [gid], "mlx5_bond_1": [gid]})
    dev = tmp_path / "dev"
    dev.mkdir()
    for uverbs, ibdev in (("uverbs0", "mlx5_bond_1"), ("uverbs5", "mlx5_0")):
        (tmp_path / "class" / "infiniband_verbs" / uverbs).mkdir(parents=True)
        (tmp_path / "class" / "infiniband_verbs" / uverbs / "ibdev").write_text(ibdev + "\n")
    (dev / "uverbs0").touch()
    assert local_rdma_devices(root, str(dev)) == ["mlx5_bond_1:1"]


def test_inactive_ports_are_dropped_and_devices_sort_naturally(tmp_path):
    gid = "fe80:0000:0000:0000:0a00:27ff:fe4e:66a1"
    root = _fake_sysfs(tmp_path, {f"mlx5_{i}": [gid] for i in (10, 2, 3)})
    (tmp_path / "mlx5_2" / "ports" / "1" / "state").write_text("4: ACTIVE\n")
    (tmp_path / "mlx5_3" / "ports" / "1" / "state").write_text("1: DOWN\n")
    assert local_rdma_devices(root) == ["mlx5_2:1", "mlx5_10:1"]
