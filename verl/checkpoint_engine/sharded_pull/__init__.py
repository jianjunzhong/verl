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
"""Sharded D2H publish, one-sided pull: see :mod:`.engine`.

The words used throughout, from one tensor out to one version:

- ``Box``: ``(offset, shape)`` of a dense region of a tensor, in its global HF coordinates.
- ``meta`` (:class:`~verl.workers.engine.hf_shard.HFShardMeta`): the box of a named HF tensor one
  trainer rank holds. Local shards are the ``(hf_name, tensor, meta)`` its shard source yields.
- :class:`~.layout.Segment`: a meta placed in a buffer, at a byte ``start``, maybe transposed.
- :class:`~.layout.SlabLayout`: one publisher's segments in order, stored in the registry once and
  read directly by every reader. A slab is the registered memory it describes; a publisher keeps
  ``num_slots`` of them, each a ``_Slot`` holding one version at a time.
- :class:`~.registry.ShardManifest`: the registry's record of one publisher's slot for one
  version. This is the only rank-level "shard".
"""

from .engine import ShardedPullCheckpointEngine
from .layout import SlabLayout, build_read_plan, build_slab_layout
from .publisher import SnapshotPublisher
from .puller import PulledSnapshot, SnapshotPuller, TornReadError
from .receiver import BoxSource, PullReceiver, RankLocalBakeSource
from .registry import LeaseError, RaySnapshotRegistry, WeightSnapshotRegistry

__all__ = [
    "BoxSource",
    "LeaseError",
    "PullReceiver",
    "PulledSnapshot",
    "RankLocalBakeSource",
    "RaySnapshotRegistry",
    "ShardedPullCheckpointEngine",
    "SlabLayout",
    "SnapshotPublisher",
    "SnapshotPuller",
    "TornReadError",
    "WeightSnapshotRegistry",
    "build_read_plan",
    "build_slab_layout",
]
