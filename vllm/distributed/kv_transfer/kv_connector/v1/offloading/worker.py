# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections import defaultdict, deque
from dataclasses import replace

import torch

from vllm.config import VllmConfig
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
    layerwise_load_unsupported_reason,
)
from vllm.logger import init_logger
from vllm.model_executor.models.utils import extract_layer_index
from vllm.platforms import current_platform
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    DevicePointers,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

logger = init_logger(__name__)


class OffloadingConnectorWorker:
    """Implementation of Worker side methods."""

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: "VllmConfig",
        kv_cache_config: KVCacheConfig,
    ):
        self.spec = spec
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.worker: OffloadingWorker | None = None
        # In the direct replicated layout the first mp rank on each host writes
        # its shared copy. Other ranks still ack since pending_count is world_size.
        parallel = self.spec.config.parallel
        self._is_store_writer = (
            not self.spec.replicated_layout
            or self.spec.config.canonical_layout
            or parallel.rank == 0
            or (
                self.spec.config.replicated_layout
                and parallel.rank % parallel.local_world_size == 0
            )
        )

        # job_id -> req_id for in-flight loads (None for sync loads).
        self._load_jobs: dict[int, ReqId | None] = {}
        self._failed_recving: set[ReqId] = set()
        self._unsubmitted_store_jobs: list[
            tuple[int, GPULoadStoreSpec, LoadStoreSpec]
        ] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        # Under async_init, report readiness once.
        self._report_ready = self.spec.async_init

        # Layer-wise sync loads: copy one layer at a time and let each
        # attention layer wait (on the GPU) only for its own KV, instead of
        # blocking the host until the whole load is done. Recurrent (Mamba)
        # state has no per-layer hook: it is copied first, and the compute
        # stream waits for all of it before the step's state preparation.
        self._layerwise_requested = bool(
            self.spec.extra_config.get("layerwise_load", False)
        )
        self._layerwise = False
        # Opt-in: submit attention-layer copies at the first layer hook, after
        # the step's small host-to-device copies (attention metadata).
        self._defer_kv = bool(
            self.spec.extra_config.get("layerwise_defer_kv", False)
        )
        self._deferred_layer_events: dict[tuple[int, int], torch.Event] | None = (
            None
        )
        # (group_idx, data_ref_idx) keys of Mamba state layers, then of
        # attention layers, each in forward (layer index) order
        self._state_keys: list[tuple[int, int]] = []
        self._attn_keys: list[tuple[int, int]] = []
        # Copy order of a layer-wise load: _state_keys + _attn_keys
        self._layer_order: list[tuple[int, int]] = []
        # key -> layer names that read the KV of that data ref
        self._key_layers: dict[tuple[int, int], list[str]] = {}
        # layer name -> events of this step's layer-wise loads
        self._pending_layer_events: dict[str, list[torch.Event]] = {}
        # Forward-time events of the steps the scheduler asked to time (feeds
        # its layer-wise cost model): the current step's start, and
        # (step_id, start, end) of the timed steps not yet reported.
        self._step_start: tuple[int, torch.Event] | None = None
        self._timed_steps: deque[tuple[int, torch.Event, torch.Event]] = deque()

    def _init_worker(self, kv_caches: CanonicalKVCaches) -> None:
        self._kv_caches = kv_caches
        self.worker = self.spec.get_worker(kv_caches)
        self.worker.start_deferred_setup()

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        kv_cache_config = self.kv_cache_config
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in selected_group_ids
        )
        mappings = derive_canonical_mappings(
            self.vllm_config, kv_cache_config, kv_caches
        )

        # layer_name -> (num_blocks, page_size_bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of (un-padded) page in bytes
        unpadded_page_size_bytes: dict[str, int] = {}
        # layer_name -> size of page in bytes
        page_size_bytes: dict[str, int] = {}
        for kv_cache_group in selected_groups:
            assert not kv_cache_group.host_resident
            num_blocks = kv_cache_config.num_blocks
            per_layer_specs = kv_cache_group.kv_cache_specs
            for layer_name, layer_kv_cache_spec in per_layer_specs.items():
                ref = group_kernel_blocks(kv_caches[layer_name], num_blocks)
                page = layer_kv_cache_spec.page_size_bytes
                # A padded page split into kernel blocks spreads its padding
                # over them, but offloading copies the payload from page start.
                if (
                    isinstance(layer_kv_cache_spec, AttentionSpec)
                    and page > layer_kv_cache_spec.unpadded_page_size_bytes
                    and kv_caches[layer_name].shape[0] != num_blocks
                ):
                    raise NotImplementedError(
                        "KV offloading does not support padded KV pages split "
                        f"into kernel blocks (layer {layer_name}). Use an "
                        "attention backend that takes the full block size."
                    )
                elem_size = ref.element_size()
                byte_offset = ref.storage_offset() * elem_size
                # Packed layouts (e.g. DSv4) interleave layers per block, so the
                # attention tensor's stride(0) (the manager-block stride) exceeds
                # page_size_bytes; other layouts have stride(0) == page_size_bytes.
                block_stride_bytes = (
                    ref.stride(0) * elem_size
                    if isinstance(layer_kv_cache_spec, AttentionSpec)
                    else page
                )
                tensors_per_block[layer_name] = (
                    torch.tensor([], dtype=torch.int8, device=ref.device).set_(
                        ref.untyped_storage(),
                        byte_offset,
                        (num_blocks, page),
                        (block_stride_bytes, 1),
                    ),
                )
                page_size_bytes[layer_name] = page

                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    unpadded_page_size_bytes[layer_name] = (
                        layer_kv_cache_spec.unpadded_page_size_bytes
                    )
                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    unpadded_page_size_bytes[layer_name] = replace(
                        layer_kv_cache_spec, page_size_padded=None
                    ).page_size_bytes
                else:
                    raise NotImplementedError

        # Packed layouts (e.g. DSv4) interleave all layers within each manager
        # block: a layer view's block stride exceeds its page size. Offload the
        # whole packed block as a single transfer region.
        packed_layer_name = next(
            (
                layer_name
                for layer_name, (tensor,) in tensors_per_block.items()
                if tensor.stride(0) != tensor.shape[1]
            ),
            None,
        )
        if (
            packed_layer_name is not None
            and kv_cache_config.hisparse_host_num_blocks is None
        ):
            (tensor,) = tensors_per_block[packed_layer_name]
            num_blocks = tensor.shape[0]
            block_stride = tensor.stride(0)
            packed_tensor = tensor.as_strided(
                (num_blocks, block_stride),
                (block_stride, 1),
                storage_offset=0,
            )
            self._init_worker(
                CanonicalKVCaches(
                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],
                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],
                )
            )
            return

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Layers that alias the same bytes (cache groups overlay each other) share
        # one transfer region: exactly the views with equal address and strides.
        aliased_layers: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
        for layer_name, layer_tensors in tensors_per_block.items():
            view = layer_tensors[0]
            aliased_layers[(view.data_ptr(), view.stride())].append(layer_name)

        for tensor_layer_names in aliased_layers.values():
            assert len({len(tensors_per_block[n]) for n in tensor_layer_names}) == 1

            first_layer_name = tensor_layer_names[0]
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=page_size_bytes[first_layer_name],
                    )
                )

                curr_tensor_idx = len(block_tensors) - 1
                for layer_name in tensor_layer_names:
                    mapping = (
                        mappings.get(layer_name)
                        if len(tensors_per_block[first_layer_name]) == 1
                        else None
                    )
                    assert (
                        mapping is None
                        or mapping.local_page_size_bytes
                        == unpadded_page_size_bytes[layer_name]
                    )
                    block_data_refs[layer_name].append(
                        CanonicalKVCacheRef(
                            tensor_idx=curr_tensor_idx,
                            page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                            mapping=mapping,
                        )
                    )

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        key_layers: dict[tuple[int, int], list[str]] = defaultdict(list)
        for g_idx, kv_cache_group in enumerate(selected_groups):
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                for ref in block_data_refs[layer_name]:
                    key_layers[(g_idx, len(group_refs))].append(layer_name)
                    group_refs.append(ref)
            group_data_refs.append(group_refs)
        self._setup_layerwise(selected_groups, key_layers)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
        )

        self._init_worker(canonical_kv_caches)

    def _setup_layerwise(self, selected_groups, key_layers) -> None:
        if not self._layerwise_requested:
            return
        # Same check as the scheduler's (state._layerwise_load_enabled).
        reason = layerwise_load_unsupported_reason(
            selected_groups, self.spec.config.canonical_layout
        )
        if reason is None and any(len(layers) != 1 for layers in key_layers.values()):
            reason = "layers that share one KV transfer region"
        if reason is not None:
            logger.warning(
                "layerwise_load is not supported with %s; using whole-prefix "
                "sync loads",
                reason,
            )
            return
        self._key_layers = dict(key_layers)

        def forward_order(keys):
            return sorted(
                keys,
                key=lambda k: (extract_layer_index(self._key_layers[k][0]), k),
            )

        is_state = {
            key: isinstance(
                selected_groups[key[0]].kv_cache_specs[layers[0]], MambaSpec
            )
            for key, layers in self._key_layers.items()
        }
        self._state_keys = forward_order(k for k, s in is_state.items() if s)
        self._attn_keys = forward_order(k for k, s in is_state.items() if not s)
        self._layer_order = self._state_keys + self._attn_keys
        self._layerwise = True
        logger.info(
            "KV offload layer-wise loads enabled for %d attention layers "
            "(and %d recurrent state layers, loaded first)",
            len(self._attn_keys),
            len(self._state_keys),
        )

    def _submit_layerwise_loads(
        self,
        jobs: list[tuple[int, LoadStoreSpec, DevicePointers]],
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ) -> None:
        """Copy the step's sync loads layer by layer, all jobs' recurrent state
        first. Each attention layer waits (on the GPU) for its own copies; the
        compute stream waits for all state copies right away."""
        assert self.worker is not None
        layer_events: dict[tuple[int, int], torch.Event] = {}
        # A FULL replay runs no per-layer hooks, so nothing could submit the
        # deferred layers in time: submit everything now.
        defer = (
            self._defer_kv
            and cudagraph_runtime_mode != CUDAGraphMode.FULL
            and bool(self._attn_keys)
        )
        if defer:
            success = self.worker.submit_layerwise_loads(  # type: ignore[attr-defined]
                jobs,
                self._layer_order,
                layer_events,
                defer_after=len(self._state_keys),
            )
        else:
            success = self.worker.submit_layerwise_loads(  # type: ignore[attr-defined]
                jobs, self._layer_order, layer_events
            )
        assert success
        # Recurrent state is read without a per-layer hook, and by the Mamba
        # prefix-cache pre-copy before the forward pass. The state copies come
        # first on one ordered stream, so the event after the last one covers
        # them all; attention copies keep overlapping the forward pass.
        last_state_event = None
        for key in self._state_keys:
            last_state_event = layer_events.pop(key, last_state_event)
        if last_state_event is not None:
            current_platform.current_stream().wait_event(last_state_event)
        if defer:
            # Attention events appear when submit_deferred_layers() runs.
            self._deferred_layer_events = layer_events
            return
        self._register_layer_events(layer_events)

    def _register_layer_events(
        self, layer_events: dict[tuple[int, int], torch.Event]
    ) -> None:
        for key, event in layer_events.items():
            for layer_name in self._key_layers[key]:
                self._pending_layer_events.setdefault(layer_name, []).append(event)

    def submit_deferred_layers(self) -> None:
        """Submit attention-layer copies deferred by _submit_layerwise_loads,
        ordered after everything the compute stream has enqueued so far."""
        layer_events = self._deferred_layer_events
        if layer_events is None:
            return
        self._deferred_layer_events = None
        assert self.worker is not None
        assert self.worker.submit_deferred_layerwise()  # type: ignore[attr-defined]
        self._register_layer_events(layer_events)

    def wait_for_layer_load(self, layer_name: str) -> None:
        self.submit_deferred_layers()
        events = self._pending_layer_events.pop(layer_name, None)
        if not events:
            return
        stream = current_platform.current_stream()
        for event in events:
            stream.wait_event(event)

    def flush_layer_waits(self) -> None:
        """Order the compute stream after any layer-wise copy no attention
        layer waited for (e.g. a forward pass that skipped the hooks)."""
        self.submit_deferred_layers()
        if not self._pending_layer_events:
            return
        stream = current_platform.current_stream()
        for events in self._pending_layer_events.values():
            for event in events:
                stream.wait_event(event)
        self._pending_layer_events.clear()

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        assert self.worker is not None

        # Pop jobs_to_flush from store_jobs into _unsubmitted_store_jobs
        # so the existing submission loop below submits them before wait().
        if kv_connector_metadata.jobs_to_flush:
            for job_id in kv_connector_metadata.jobs_to_flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is not None:
                    if not self._is_store_writer:
                        self._connector_worker_meta.mark_completed(job_id)
                        continue
                    assert isinstance(entry.src_spec, GPULoadStoreSpec)
                    self._unsubmitted_store_jobs.append(
                        (job_id, entry.src_spec, entry.dst_spec)
                    )

        # Submit deferred stores from previous step (and jobs_to_flush above).
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        if kv_connector_metadata.jobs_to_flush:
            self.worker.wait(kv_connector_metadata.jobs_to_flush)

        # Last hook before the forward pass, after the host-side submissions.
        if kv_connector_metadata.timed_step_id is not None:
            start = torch.Event(enable_timing=True)
            start.record()
            self._step_start = (kv_connector_metadata.timed_step_id, start)

    def finish_forward(self) -> None:
        if self._step_start is not None:
            end = torch.Event(enable_timing=True)
            end.record()
            self._timed_steps.append((*self._step_start, end))
            self._step_start = None

    def start_kv_transfers(
        self,
        metadata: OffloadingConnectorMetadata,
        cudagraph_runtime_mode: CUDAGraphMode = CUDAGraphMode.NONE,
    ):
        assert self.worker is not None
        self.flush_layer_waits()
        if not metadata.offloading_enabled:
            assert not metadata.store_jobs and not metadata.load_jobs
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        sync_job_ids: set[int] = set()
        layerwise_jobs: list[tuple[int, LoadStoreSpec, DevicePointers]] = []
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            if entry.sync and self._layerwise:
                # Its request already runs this step: no finished_recving.
                # Submitted together below.
                self._load_jobs[job_id] = None
                layerwise_jobs.append((job_id, entry.src_spec, device_ptrs))
                continue
            if entry.sync:
                # Its request already runs this step: no finished_recving.
                sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None
                success = self.worker.submit_load(
                    job_id, entry.src_spec, device_ptrs, expedited=True
                )
            else:
                self._load_jobs[job_id] = entry.req_id
                success = self.worker.submit_load(job_id, entry.src_spec, device_ptrs)
            assert success
        if layerwise_jobs:
            self._submit_layerwise_loads(layerwise_jobs, cudagraph_runtime_mode)
        if sync_job_ids:
            self.worker.wait(sync_job_ids)
        if cudagraph_runtime_mode == CUDAGraphMode.FULL:
            # A full cudagraph replay runs no per-layer hooks.
            self.flush_layer_waits()

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                self._connector_worker_meta.mark_completed(job_id)
                continue
            # NOTE(orozery): defer the store to the beginning of the next
            # engine step, so that offloading starts AFTER transfers related
            # to token sampling, thereby avoiding delays to token generation.
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            self._unsubmitted_store_jobs.append(
                (job_id, entry.src_spec, entry.dst_spec)
            )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Returns:
        tuple of (finished_sending, finished_recving). Stores never
        emit finished_sending — the scheduler tracks store completion
        via kv_connector_worker_meta.completed_jobs and fences any
        block reuse via jobs_to_flush. Loads still emit
        finished_recving so the base scheduler can resume requests
        blocked on remote KV (and free aborted-during-load reqs).

        """
        assert self.worker is not None
        finished_recving: set[str] = set()
        for transfer_result in self.worker.get_finished():
            job_id = transfer_result.job_id
            is_load = job_id in self._load_jobs
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(job_id, success=False)
                req_id = self._load_jobs.pop(job_id, None)
                if is_load and req_id is None:
                    # Its request already ran this step on the unloaded KV,
                    # which failed_recving cannot undo.
                    raise RuntimeError(f"KV offload sync load job {job_id} failed")
                if req_id is not None:
                    self._failed_recving.add(req_id)
                    finished_recving.add(req_id)
                continue
            if (
                transfer_result.transfer_time is not None
                and transfer_result.transfer_size is not None
            ):
                if is_load:
                    stats = self._connector_worker_meta.transfer_stats.load
                else:
                    stats = self._connector_worker_meta.transfer_stats.store
                stats.record(
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )

            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)

        return set(), finished_recving

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return job completions, and readiness under async_init, since the
        last call."""
        if self._report_ready and self.worker is not None and self.worker.is_ready():
            self._connector_worker_meta.ready_ranks = {self.spec.config.parallel.rank}
            self._report_ready = False
        while self._timed_steps and self._timed_steps[0][2].query():
            step_id, start, end = self._timed_steps.popleft()
            # elapsed_time is in milliseconds
            self._connector_worker_meta.step_times[step_id] = (
                start.elapsed_time(end) * 1e-3
            )
        if (
            not self._connector_worker_meta.completed_jobs
            and not self._connector_worker_meta.ready_ranks
            and not self._connector_worker_meta.step_times
        ):
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = OffloadingWorkerMetadata()
        return meta

    def shutdown(self) -> None:
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._failed_recving.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        self._step_start = None
        self._timed_steps.clear()
        if self.worker is not None:
            self.worker.shutdown()
