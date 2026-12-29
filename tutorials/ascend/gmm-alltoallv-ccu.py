# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""Grouped-MatMul fused with AllToAllV on the CCU engine (Ascend 950, v1).

First generalized CCU version: the grouped GEMM, destination-major pack and
output placement stay in Triton / torch_npu, while the result exchange uses the
existing zero-AIV CCU ``ccu_all_to_all_single`` collective (no UDMA / aclshmem
required).  The fp32 golden and the same-semantics torch_npu reference are
shared with ``gmm-alltoallv-udma.py``.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys
from dataclasses import dataclass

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


@dataclass(frozen=True)
class CcuPlan:
    """Host / device tables for one route on the CCU path."""

    gemm_sizes: tuple[int, ...]
    order: torch.Tensor
    input_split_sizes: tuple[int, ...]
    receive_split_sizes: tuple[int, ...]
    valid_rows: int
    output_rows: int
    num_waves: int
    max_rows_per_wave: int


def build_ccu_plan(
    token_counts: torch.Tensor,
    rank: int,
    world_size: int,
    experts_per_rank: int,
    device: torch.device,
    columns: int = 1,
    element_bytes: int = 2,
) -> CcuPlan:
    """Build GEMM splits, destination-major pack order and exchange splits."""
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
    # CCU hardware caps one write at MAX_CCU_WRITE_BYTES (256 MiB); split the
    # exchange into waves of whole rows when a peer segment exceeds that.
    max_rows_per_wave = max(1, MAX_CCU_WRITE_BYTES // max(1, columns * element_bytes))
    local_max = max(list(input_splits) + list(receive_splits) + [0])
    global_max = torch.tensor([local_max], dtype=torch.int64, device=device)
    if dist.is_initialized() and world_size > 1:
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
    num_waves = max(1, triton.cdiv(int(global_max.item()), max_rows_per_wave))
    return CcuPlan(
        gemm_sizes=baseline_plan.gemm_sizes,
        order=order.to(device),
        input_split_sizes=input_splits,
        receive_split_sizes=receive_splits,
        valid_rows=valid_rows,
        output_rows=world_size * valid_rows,
        num_waves=num_waves,
        max_rows_per_wave=max_rows_per_wave,
    )


def _ccu_all_to_all_chunked(
    incoming: torch.Tensor,
    send_buf: torch.Tensor,
    input_splits: tuple[int, ...],
    output_splits: tuple[int, ...],
    num_waves: int,
    max_rows_per_wave: int,
    columns: int,
) -> None:
    """Variable-split CCU AllToAll, split into <= MAX_CCU_WRITE_BYTES waves."""
    if num_waves <= 1:
        ccu.ccu_all_to_all_single(
            incoming,
            send_buf,
            output_split_sizes=list(output_splits),
            input_split_sizes=list(input_splits),
        )
        return
    in_offsets = [0]
    for size in input_splits:
        in_offsets.append(in_offsets[-1] + size)
    out_offsets = [0]
    for size in output_splits:
        out_offsets.append(out_offsets[-1] + size)
    for wave in range(num_waves):
        base = wave * max_rows_per_wave
        wave_in = [
            max(0, min(max_rows_per_wave, size - base)) for size in input_splits
        ]
        wave_out = [
            max(0, min(max_rows_per_wave, size - base)) for size in output_splits
        ]
        parts = [
            send_buf[in_offsets[p] + base:in_offsets[p] + base + count]
            for p, count in enumerate(wave_in)
            if count
        ]
        if parts:
            wave_send = torch.cat(parts, dim=0)
        else:
            wave_send = torch.empty(
                (1, columns), dtype=send_buf.dtype, device=send_buf.device
            )
        total_recv = sum(wave_out)
        wave_recv = torch.empty(
            (max(1, total_recv), columns), dtype=incoming.dtype, device=incoming.device
        )
        ccu.ccu_all_to_all_single(
            wave_recv,
            wave_send,
            output_split_sizes=wave_out,
            input_split_sizes=wave_in,
        )
        recv_cursor = 0
        for p, count in enumerate(wave_out):
            if count:
                dst = out_offsets[p] + base
                incoming[dst:dst + count].copy_(wave_recv[recv_cursor:recv_cursor + count])
                recv_cursor += count


def gmm_alltoallv_ccu(
    receive_buffer: torch.Tensor,
    weights: torch.Tensor,
    output: torch.Tensor,
    plan: CcuPlan,
) -> torch.Tensor:
    """GMM -> destination-major pack -> CCU AllToAll -> output placement."""
    # 1) Grouped GEMM over local experts (same call as the torch_npu baseline).
    x_list = list(receive_buffer.split(plan.gemm_sizes, dim=0))
    weight_list = list(weights.unbind(0))
    local_result = torch_npu.npu_grouped_matmul(
        x=x_list, weight=weight_list, group_type=0, split_item=2
    )[0]

    # 2) Pack expert-major GMM rows into destination-major send order.
    packed = torch.index_select(local_result, 0, plan.order)
    total_send = sum(plan.input_split_sizes)
    total_recv = sum(plan.receive_split_sizes)

    # 3) Zero-AIV CCU variable-split AllToAll.  Keep at least one row so the
    #    tensor always has a valid storage pointer / row size on empty routes.
    num_cols = output.shape[1]
    if total_send == 0:
        send_buf = torch.empty((1, num_cols), dtype=packed.dtype, device=packed.device)
    else:
        send_buf = packed
    incoming = torch.empty(
        (max(1, total_recv), num_cols), dtype=output.dtype, device=output.device
    )
    _ccu_all_to_all_chunked(
        incoming,
        send_buf,
        plan.input_split_sizes,
        plan.receive_split_sizes,
        plan.num_waves,
        plan.max_rows_per_wave,
        num_cols,
    )

    # 4) Place received rows at the start of the padded output.
    if total_recv:
        output[:total_recv].copy_(incoming[:total_recv])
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
