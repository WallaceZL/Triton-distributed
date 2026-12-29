# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Grouped-MatMul fused with AllToAllV on the CCU engine (Ascend 950, v1.1).

Optimized v1 path without changing the CCU library:
  - persistent send buffer + ``index_select(out=...)`` (no per-call allocation);
  - prebuilt ``[3, W]`` GM descriptor fed to ``ccu_all_to_all_v_gm`` (no per-call
    split all-gather or tensor handle re-exchange);
  - CCU writes directly into the receiver ``output`` slice (no receive buffer
    and no final placement copy); the self segment is copied on the caller
    stream while the CCU kernel transfers the remote segments (``async_op``).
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

import triton.language.extra.ccu as ccu
from triton.language.extra.ccu import CcuContext, MAX_CCU_WRITE_BYTES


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
    send_buffer: torch.Tensor | None = None
    _cached_recv: torch.Tensor | None = field(default=None, repr=False)
    _cached_x_list: list | None = field(default=None, repr=False)
    _cached_weights: torch.Tensor | None = field(default=None, repr=False)
    _cached_weight_list: list | None = field(default=None, repr=False)


def build_ccu_plan(
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    device: torch.device,
    columns: int = 1,
    element_bytes: int = 2,
) -> CcuPlan:
    """Build GEMM splits, pack order, exchange descriptors and self-copy info."""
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

    # Send offsets inside the destination-major packed buffer.
    send_offsets = [0]
    for size in input_splits:
        send_offsets.append(send_offsets[-1] + size)
    # Receiver d's output segment for this rank's (writer) expert block starts
    # at prefix over global experts < rank * experts_per_rank.
    dst_rows = [
        sum(int(v) for v in token_counts[d][: rank * experts_per_rank].tolist())
        for d in range(world_size)
    ]

    row_bytes = columns * element_bytes
    max_rows_per_wave = max(1, MAX_CCU_WRITE_BYTES // max(1, row_bytes))
    local_max = max(list(input_splits) + list(receive_splits) + [0])
    global_max = torch.tensor([local_max], dtype=torch.int64, device=device)
    if dist.is_initialized() and world_size > 1:
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
    num_waves = max(1, triton.cdiv(int(global_max.item()), max_rows_per_wave))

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
    )


def gmm_alltoallv_ccu(
    receive_buffer: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
    plan: CcuPlan,
) -> torch.Tensor:
    """GMM -> destination-major pack -> direct-to-output CCU AllToAllV."""
    # Cache the split/unbind views across repeated calls with the same tensors.
    if plan._cached_recv is not receive_buffer:
        plan._cached_recv = receive_buffer
        plan._cached_x_list = list(receive_buffer.split(plan.gemm_sizes, dim=0))
    if plan._cached_weights is not weights:
        plan._cached_weights = weights
        plan._cached_weight_list = list(weights.unbind(0))

    # 1) Grouped GEMM over local experts.
    local_result = torch_npu.npu_grouped_matmul(
        x=plan._cached_x_list,
        weight=plan._cached_weight_list,
        group_type=0,
        split_item=2,
    )[0]

    # 2) Pack expert-major rows into destination-major order into a persistent
    #    send buffer (no per-call allocation).
    total_send = sum(plan.input_split_sizes)
    if plan.send_buffer is None or plan.send_buffer.device != output.device:
        plan.send_buffer = torch.empty(
            (max(1, total_send), plan.columns),
            dtype=output.dtype,
            device=output.device,
        )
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

    # 4) Copy the local self segment on the caller stream while CCU transmits
    #    the remote segments.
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
