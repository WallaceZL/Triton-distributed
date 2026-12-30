# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Grouped-MatMul fused with AllToAllV on the CCU engine (Ascend 950, v1.2).

Optimized operator-layer path without changing the CCU library:
  - persistent send buffers + ``index_select(out=...)``;
  - prebuilt ``[3, W]`` GM descriptors fed to ``ccu_all_to_all_v_gm``;
  - CCU writes directly into the receiver ``output`` slice; self segments are
    copied on the control stream while CCU transfers remote segments;
  - for large payloads the local experts are split into chunks: grouped GEMM
    chunks run on a compute stream while pack + CCU transfer of earlier chunks
    run on a control stream (two-stream compute/communication pipeline).
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from dataclasses import dataclass, field

import torch
import torch.distributed as dist
import torch_npu  # noqa: F401
import triton
import triton.language as tl

import triton.language.extra.ccu as ccu
from triton.language.extra.ccu import CcuContext, CcuPipelinedMailbox, MAX_CCU_WRITE_BYTES


def _load_sibling(name: str):
    path = pathlib.Path(__file__).with_name(f"{name}.py")
    mod_name = f"_tutorials_ascend_{name.replace('-', '_')}"
    module = sys.modules.get(mod_name)
    if module is not None:
        return module
    spec = importlib.util.spec_from_file_location(mod_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(mod_name, None)
        raise
    return module


_udma = _load_sibling("gmm-alltoallv-udma")

# Re-export the shared route / golden helpers so tests can load either tutorial.
RouteSample = _udma.RouteSample
prepare_route = _udma.prepare_route
build_receive_buffer = _udma.build_receive_buffer
parse_dtype = _udma.parse_dtype
validate_against_torch_npu = _udma.validate_against_torch_npu
_effective_tiles = _udma._effective_tiles
_baseline_offsets = _udma._baseline_offsets
build_baseline_plan = _udma.build_baseline_plan
baseline_output = _udma.baseline_output

# Chunked two-stream pipeline thresholds (global send bytes).
_PIPELINE_2_CHUNKS_BYTES = 8 * 1024 * 1024
_PIPELINE_4_CHUNKS_BYTES = 64 * 1024 * 1024


def require_ccu_device(local_rank: int) -> None:
    """Reject non-950 systems instead of silently running an unsupported path."""
    name = os.environ.get("ASCEND_SOC_VERSION", "")
    get_device_name = getattr(torch.npu, "get_device_name", None)
    if get_device_name is not None:
        name = str(get_device_name(local_rank)) or name
    if "950" not in name:
        raise RuntimeError(
            "GMM-AllToAllV CCU requires Ascend 950; detected "
            f"{name or 'an unknown SoC'}."
        )


@triton.jit(do_not_specialize=["epoch"])
def _publish_mailbox_chunk_kernel(
    ctrl,
    meta,
    epoch,
    RANK: tl.constexpr,
    R: tl.constexpr,
    READY_BASE_WORD: tl.constexpr,
):
    """Publish this chunk's per-peer CCU put descriptors and wake the mailbox."""
    for dest in tl.static_range(0, R):
        if dest != RANK:
            src_off = tl.load(meta + dest)
            dst_off = tl.load(meta + R + dest)
            nbytes = tl.load(meta + 2 * R + dest)
            ccu.putmem_nbi(
                ctrl, dst_off, src_off, nbytes, dest, RANK, R, SLOT=0
            )
    ccu.commit(ctrl, epoch, READY_BASE_WORD=READY_BASE_WORD, SLOTS=1)


@dataclass
class A2AChunk:
    """One expert chunk of the two-stream pipeline."""

    e0: int
    e1: int
    order: torch.Tensor
    descriptors: tuple[torch.Tensor, ...]
    total_send: int
    self_src_row: int
    self_dst_row: int
    self_rows: int
    packed_base_row: int = 0
    send_buffer: torch.Tensor | None = None


@dataclass
class CcuPlan:
    """Host / device tables and persistent buffers for one route."""

    gemm_sizes: tuple[int, ...]
    order: torch.Tensor
    input_split_sizes: tuple[int, ...]
    receive_split_sizes: tuple[int, ...]
    valid_rows: int
    output_rows: int
    columns: int
    descriptors: tuple[torch.Tensor, ...]
    self_src_row: int
    self_dst_row: int
    self_rows: int
    chunks: tuple[A2AChunk, ...] = ()
    send_buffer: torch.Tensor | None = None
    _cached_recv: torch.Tensor | None = field(default=None, repr=False)
    _cached_x_list: list | None = field(default=None, repr=False)
    _cached_weights: torch.Tensor | None = field(default=None, repr=False)
    _cached_weight_list: list | None = field(default=None, repr=False)
    _compute_stream: object = field(default=None, repr=False)
    _start_event: object = field(default=None, repr=False)
    _gmm_events: list | None = field(default=None, repr=False)
    _mailbox: object = field(default=None, repr=False)
    _mailbox_output: object = field(default=None, repr=False)
    _mailbox_calls: int = field(default=0, repr=False)


def _build_descriptor(
    rank: int,
    world_size: int,
    send_splits: list[int],
    dst_dst_rows: list[int],
    row_bytes: int,
    device: torch.device,
) -> torch.Tensor:
    """Build a single-wave ``[3, W]`` GM descriptor tensor."""
    send_offsets = [0]
    for size in send_splits:
        send_offsets.append(send_offsets[-1] + size)
    src_offs, dst_offs, nbytes = [], [], []
    for dest in range(world_size):
        count = send_splits[dest]
        if dest == rank or count == 0:
            src_offs.append(0)
            dst_offs.append(0)
            nbytes.append(0)
        else:
            src_offs.append(send_offsets[dest] * row_bytes)
            dst_offs.append(dst_dst_rows[dest] * row_bytes)
            nbytes.append(count * row_bytes)
    return (
        torch.tensor([src_offs, dst_offs, nbytes], dtype=torch.int64)
        .contiguous()
        .to(device)
    )


def build_ccu_plan(
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    device: torch.device,
    columns: int = 1,
    element_bytes: int = 2,
) -> CcuPlan:
    """Build GEMM splits, pack order, descriptors and pipeline chunk tables."""
    ws_offsets, dst_offsets = _udma._baseline_offsets(
        token_counts, rank, world_size, experts_per_rank
    )
    baseline_plan = _udma.build_baseline_plan(
        token_counts, rank, world_size, experts_per_rank, ws_offsets, dst_offsets
    )
    segments = [
        torch.arange(start, start + count, dtype=torch.int64)
        for slices in baseline_plan.payload_slices
        for start, count in slices
        if count
    ]
    order = torch.cat(segments) if segments else torch.empty(0, dtype=torch.int64)
    valid_rows = sum(int(v) for v in token_counts[rank].tolist())
    input_splits = tuple(int(v) for v in baseline_plan.input_split_sizes)
    receive_splits = tuple(int(v) for v in baseline_plan.receive_split_sizes)

    row_bytes = columns * element_bytes
    max_rows_per_wave = max(1, MAX_CCU_WRITE_BYTES // max(1, row_bytes))
    send_offsets = [0]
    for size in input_splits:
        send_offsets.append(send_offsets[-1] + size)
    dst_rows = [
        sum(int(v) for v in token_counts[d][: rank * experts_per_rank].tolist())
        for d in range(world_size)
    ]
    local_send_rows = sum(input_splits)
    local_max = max(list(input_splits) + list(receive_splits) + [0])
    global_max_rows = torch.tensor([local_max], dtype=torch.int64, device=device)
    global_max_bytes = torch.tensor(
        [local_send_rows * row_bytes], dtype=torch.int64, device=device
    )
    if dist.is_initialized() and world_size > 1:
        dist.all_reduce(global_max_rows, op=dist.ReduceOp.MAX)
        dist.all_reduce(global_max_bytes, op=dist.ReduceOp.MAX)
    num_waves = max(1, triton.cdiv(int(global_max_rows.item()), max_rows_per_wave))

    descriptors = []
    for wave in range(num_waves):
        base = wave * max_rows_per_wave
        src_offs, dst_offs, nbytes = [], [], []
        for dest in range(world_size):
            chunk = max(0, min(max_rows_per_wave, input_splits[dest] - base))
            if dest == rank or chunk == 0:
                src_offs.append(0)
                dst_offs.append(0)
                nbytes.append(0)
            else:
                src_offs.append((send_offsets[dest] + base) * row_bytes)
                dst_offs.append((dst_rows[dest] + base) * row_bytes)
                nbytes.append(chunk * row_bytes)
        descriptors.append(
            torch.tensor([src_offs, dst_offs, nbytes], dtype=torch.int64)
            .contiguous()
            .to(device)
        )

    # Build expert chunks for the two-stream compute/communication pipeline.
    # Every rank must use the same chunk count because each CCU launch executes
    # a cross-peer barrier.
    global_bytes = int(global_max_bytes.item())
    wanted_chunks = 1
    if global_bytes >= _PIPELINE_4_CHUNKS_BYTES:
        wanted_chunks = 4
    elif global_bytes >= _PIPELINE_2_CHUNKS_BYTES:
        wanted_chunks = 2
    num_chunks = min(wanted_chunks, experts_per_rank)
    chunks: list[A2AChunk] = []
    chunk_packed_base = 0
    if num_chunks > 1:
        base_expert = rank * experts_per_rank
        expert_rows = [
            sum(int(token_counts[s][base_expert + le].item()) for s in range(world_size))
            for le in range(experts_per_rank)
        ]
        expert_offsets = [0]
        for rows in expert_rows:
            expert_offsets.append(expert_offsets[-1] + rows)
        for chunk_index in range(num_chunks):
            e0 = chunk_index * experts_per_rank // num_chunks
            e1 = (chunk_index + 1) * experts_per_rank // num_chunks
            chunk_offsets = [0]
            for le in range(e0, e1):
                chunk_offsets.append(chunk_offsets[-1] + expert_rows[le])
            segs = []
            for dest in range(world_size):
                for offset_idx, le in enumerate(range(e0, e1)):
                    global_le = base_expert + le
                    source_start = sum(
                        int(token_counts[s][global_le].item())
                        for s in range(dest)
                    )
                    count = int(token_counts[dest][global_le].item())
                    if count:
                        start = chunk_offsets[offset_idx] + source_start
                        segs.append(
                            torch.arange(start, start + count, dtype=torch.int64)
                        )
            chunk_order = (
                torch.cat(segs) if segs else torch.empty(0, dtype=torch.int64)
            )
            chunk_splits = [
                sum(
                    int(token_counts[dest][base_expert + le].item())
                    for le in range(e0, e1)
                )
                for dest in range(world_size)
            ]
            prefix_before_e0 = [
                sum(
                    int(token_counts[dest][base_expert + le].item())
                    for le in range(e0)
                )
                for dest in range(world_size)
            ]
            chunk_dst_rows = [
                dst_rows[dest] + prefix_before_e0[dest]
                for dest in range(world_size)
            ]
            chunk_send_offsets = [0]
            for size in chunk_splits:
                chunk_send_offsets.append(chunk_send_offsets[-1] + size)
            if any(size > max_rows_per_wave for size in chunk_splits):
                chunks = []
                break
            src_offs, dst_offs, nbytes = [], [], []
            for dest in range(world_size):
                count = chunk_splits[dest]
                if dest == rank or count == 0:
                    src_offs.append(0)
                    dst_offs.append(0)
                    nbytes.append(0)
                else:
                    src_offs.append(
                        (chunk_packed_base + chunk_send_offsets[dest]) * row_bytes
                    )
                    dst_offs.append(chunk_dst_rows[dest] * row_bytes)
                    nbytes.append(count * row_bytes)
            desc = (
                torch.tensor([src_offs, dst_offs, nbytes], dtype=torch.int64)
                .contiguous()
                .to(device)
            )
            chunks.append(
                A2AChunk(
                    e0=e0,
                    e1=e1,
                    order=chunk_order.to(device),
                    descriptors=(desc,),
                    total_send=sum(chunk_splits),
                    self_src_row=chunk_send_offsets[rank],
                    self_dst_row=chunk_dst_rows[rank],
                    self_rows=chunk_splits[rank],
                    packed_base_row=chunk_packed_base,
                )
            )
            chunk_packed_base += sum(chunk_splits)

    if dist.is_initialized() and world_size > 1:
        chunk_flag = torch.tensor(
            [1 if len(chunks) > 1 else 0], dtype=torch.int64, device=device
        )
        dist.all_reduce(chunk_flag, op=dist.ReduceOp.MIN)
        if int(chunk_flag.item()) == 0:
            chunks = []

    return CcuPlan(
        gemm_sizes=baseline_plan.gemm_sizes,
        order=order.to(device),
        input_split_sizes=input_splits,
        receive_split_sizes=receive_splits,
        valid_rows=valid_rows,
        output_rows=world_size * valid_rows,
        columns=columns,
        descriptors=tuple(descriptors),
        self_src_row=send_offsets[rank],
        self_dst_row=dst_rows[rank],
        self_rows=input_splits[rank],
        chunks=tuple(chunks),
    )


def _ensure_views(
    plan: CcuPlan, receive_buffer: torch.Tensor, weights: torch.Tensor
) -> None:
    if plan._cached_recv is not receive_buffer:
        plan._cached_recv = receive_buffer
        plan._cached_x_list = list(receive_buffer.split(plan.gemm_sizes, dim=0))
    if plan._cached_weights is not weights:
        plan._cached_weights = weights
        plan._cached_weight_list = list(weights.unbind(0))


def _ensure_buffers(plan: CcuPlan, output: torch.Tensor) -> None:
    if plan.send_buffer is None or plan.send_buffer.device != output.device:
        plan.send_buffer = torch.empty(
            (max(1, sum(plan.input_split_sizes)), plan.columns),
            dtype=output.dtype,
            device=output.device,
        )


def _ensure_streams(plan: CcuPlan) -> None:
    if plan._compute_stream is not None:
        return
    device = torch.device("npu", torch.npu.current_device())
    plan._compute_stream = torch.npu.Stream(device=device)
    plan._start_event = torch.npu.Event()
    plan._gmm_events = [torch.npu.Event() for _ in plan.chunks]


def _run_pipelined(
    plan: CcuPlan,
    receive_buffer: torch.Tensor,
    output: torch.Tensor,
) -> torch.Tensor:
    caller_stream = torch.npu.current_stream()
    _ensure_streams(plan)
    compute_stream = plan._compute_stream
    packed = plan.send_buffer
    num_chunks = len(plan.chunks)

    if plan._mailbox is None or plan._mailbox_output is not output:
        if plan._mailbox is not None:
            torch.npu.synchronize()
        plan._mailbox = CcuPipelinedMailbox(
            CcuContext.get(),
            packed,
            output,
            num_local_slots=1,
            num_stages=2 * num_chunks,
            stages_per_launch=num_chunks,
            sync_on_start=False,
            sync_on_complete=True,
            num_channels=1,
        )
        plan._mailbox_output = output

    call_idx = plan._mailbox_calls
    base_stage = (call_idx & 1) * num_chunks
    epoch = call_idx + 1
    work = None
    if call_idx > 0:
        work = plan._mailbox.prelaunch(base_stage, flush_host_queue=False)

    plan._start_event.record(caller_stream)
    compute_stream.wait_event(plan._start_event)

    results = []
    with torch.npu.stream(compute_stream):
        for index, chunk in enumerate(plan.chunks):
            x_part = plan._cached_x_list[chunk.e0:chunk.e1]
            w_part = plan._cached_weight_list[chunk.e0:chunk.e1]
            if chunk.total_send:
                if len(x_part) == 1:
                    result = torch.matmul(x_part[0], w_part[0])
                else:
                    result = torch_npu.npu_grouped_matmul(
                        x=x_part, weight=w_part, group_type=0, split_item=2
                    )[0]
            else:
                result = receive_buffer.new_empty((0, plan.columns))
            results.append(result)
            plan._gmm_events[index].record(compute_stream)

    ctx = CcuContext.get()
    ranksize = ctx.world_size
    rank = ctx.rank
    prepare_base_word = plan._mailbox.ready_base_word
    for index, chunk in enumerate(plan.chunks):
        caller_stream.wait_event(plan._gmm_events[index])
        result = results[index]
        base_row = chunk.packed_base_row
        if chunk.total_send:
            torch.index_select(
                result,
                0,
                chunk.order,
                out=packed[base_row:base_row + chunk.total_send],
            )
        if chunk.self_rows:
            dst = chunk.self_dst_row
            src = base_row + chunk.self_src_row
            output[dst:dst + chunk.self_rows].copy_(
                packed[src:src + chunk.self_rows]
            )
        ctrl = plan._mailbox.stage_ctrl(base_stage + index)
        meta = chunk.descriptors[0]
        _publish_mailbox_chunk_kernel[(1,)](
            ctrl,
            meta,
            epoch,
            RANK=rank,
            R=ranksize,
            READY_BASE_WORD=prepare_base_word,
        )

    if work is None:
        work = plan._mailbox.prelaunch(base_stage, flush_host_queue=False)
    work.wait(caller_stream)
    plan._mailbox_calls += 1
    return output


def gmm_alltoallv_ccu(
    receive_buffer: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
    plan: CcuPlan,
) -> torch.Tensor:
    """GMM -> destination-major pack -> direct-to-output CCU AllToAllV."""
    _ensure_views(plan, receive_buffer, weights)
    _ensure_buffers(plan, output)

    if len(plan.chunks) > 1:
        return _run_pipelined(plan, receive_buffer, output)

    # 1) Grouped GEMM over local experts.
    local_result = torch_npu.npu_grouped_matmul(
        x=plan._cached_x_list,
        weight=plan._cached_weight_list,
        group_type=0,
        split_item=2,
    )[0]

    # 2) Pack expert-major rows into destination-major order.
    total_send = sum(plan.input_split_sizes)
    send_buf = plan.send_buffer
    if total_send:
        torch.index_select(
            local_result, 0, plan.order, out=send_buf[:total_send]
        )

    # 3) Zero-AIV CCU AllToAllV writing remote segments straight into output.
    works = [
        ccu.ccu_all_to_all_v_gm(output, send_buf, desc, async_op=True)
        for desc in plan.descriptors
    ]

    # 4) Copy the local self segment while CCU transmits the remote segments.
    if plan.self_rows:
        dst = plan.self_dst_row
        src = plan.self_src_row
        output[dst:dst + plan.self_rows].copy_(
            send_buf[src:src + plan.self_rows]
        )

    if works and works[-1] is not None:
        works[-1].wait()
    return output


def run() -> None:
    """Initialize distributed state and run the fixed-seed self-test."""
    dtype = parse_dtype()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    require_ccu_device(local_rank)
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dist.barrier(device_ids=[local_rank])
    m = int(os.environ.get("TRITON_M", "4096"))
    k = int(os.environ.get("TRITON_K", "4096"))
    n = int(os.environ.get("TRITON_N", "4096"))
    experts_per_rank = int(os.environ.get("TRITON_EXPERTS_PER_RANK", "2"))
    sparse = _udma._env_flag("TRITON_SPARSE", "1")
    route_mode = os.environ.get("TRITON_ROUTE_MODES", "random")

    output = torch.zeros((world_size * m, n), dtype=dtype).npu()
    try:
        torch.manual_seed(20260811 + rank)
        weights = torch.randn((experts_per_rank, k, n), dtype=dtype).npu()
        sample = prepare_route(
            m, k, world_size, experts_per_rank, rank, 0, route_mode, sparse, dtype=dtype
        )
        recv = build_receive_buffer(
            sample.activations, sample.token_counts, rank, world_size, experts_per_rank
        )
        plan = build_ccu_plan(
            sample.token_counts,
            rank,
            world_size,
            experts_per_rank,
            output.device,
            columns=n,
            element_bytes=dtype.itemsize,
        )
        ws_offsets, dst_offsets = _udma._baseline_offsets(
            sample.token_counts, rank, world_size, experts_per_rank
        )
        baseline_plan = _udma.build_baseline_plan(
            sample.token_counts, rank, world_size, experts_per_rank, ws_offsets, dst_offsets
        )
        baseline_buffer = torch.zeros((world_size * m, n), dtype=dtype).npu()
        expected = _udma.baseline_output(recv, weights, baseline_buffer, baseline_plan)
        CcuContext.get()
        actual = gmm_alltoallv_ccu(recv, weights, output, plan)
        torch.npu.synchronize()
        dist.barrier()
        validate_against_torch_npu(
            actual,
            expected,
            sample.activations,
            weights,
            sample.token_counts,
            rank,
            world_size,
            experts_per_rank,
            plan.valid_rows,
            f"validation M={m} K={k} N={n} dtype={'bf16' if dtype == torch.bfloat16 else 'fp16'}",
        )
        if rank == 0:
            print("GMM-AllToAllV CCU tutorial passed", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    run()
