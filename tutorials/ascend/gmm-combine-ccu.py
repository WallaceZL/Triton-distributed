# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

r"""Experimental mixed Cube/Vector FC2, CCU return and token combine (v1).

First generalized CCU version: grouped GEMM, source-major pack, CCU
``ccu_all_to_all_single`` return exchange and Triton scatter-reduce.  Only the
Triton operator side changes relative to ``gmm-combine-udma.py``; the golden
and accuracy helpers are shared with that tutorial.

Example for case002 (two NPUs):
    ASCEND_RT_VISIBLE_DEVICES=0,3 \
    HCCL_NPU_SOCKET_PORT_RANGE=auto \
    torchrun --standalone --nproc-per-node=2 \
        tutorials/ascend/gmm-combine-ccu.py \
        --M 2040 --hidden-size 1536 \
        --ffn-size 480 --topk 8 --num-experts 640
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import pathlib
import sys
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
import torch_npu  # noqa: F401
import torch.distributed as dist
import triton
import triton.language as tl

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


_udma = _load_sibling("gmm-combine-udma")

# Re-export shared definitions for the test harness.
GmmCombineShape = _udma.GmmCombineShape
ACCURACY_TOLERANCES = _udma.ACCURACY_TOLERANCES
SMALL_VALUE_THRESHOLDS = _udma.SMALL_VALUE_THRESHOLDS
SMALL_ERROR_THRESHOLD = _udma.SMALL_ERROR_THRESHOLD
gmm_combine_golden = _udma.gmm_combine_golden
_fp64_reference = _udma._fp64_reference
_error_metrics = _udma._error_metrics
_metric_ratio = _udma._metric_ratio
_assert_accuracy = _udma._assert_accuracy
MARE_RATIO_LIMIT = _udma.MARE_RATIO_LIMIT
MERE_RATIO_LIMIT = _udma.MERE_RATIO_LIMIT
RMSE_RATIO_LIMIT = _udma.RMSE_RATIO_LIMIT
SMALL_ERROR_COUNT_RATIO_LIMIT = _udma.SMALL_ERROR_COUNT_RATIO_LIMIT


@triton.jit(do_not_specialize=["M", "start_idx", "end_idx"])
def _scatter_reduce_kernel(
    combined,
    scatter,
    output,
    M,
    start_idx,
    end_idx,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
):
    """Gather topk rows per token from the returned buffer and sum them."""
    pid = tl.program_id(0)
    num_h = tl.cdiv(H, BH)
    token_block = pid // num_h
    col_block = pid % num_h
    tokens = token_block * BT + tl.arange(0, BT)
    cols = col_block * BH + tl.arange(0, BH)
    acc = tl.zeros((BT, BH), tl.float32)
    for k in range(TOPK):
        row = tl.load(
            scatter + tokens * TOPK + k, mask=tokens < M, other=-1
        ).to(tl.int64)
        valid = (tokens < M) & (row >= start_idx) & (row < end_idx)
        row_safe = tl.where(valid, row, 0)
        value = tl.load(
            combined + row_safe[:, None] * H + cols[None, :],
            mask=valid[:, None] & (cols[None, :] < H),
            other=0.0,
        )
        acc += value.to(tl.float32)
    tl.store(
        output + tokens.to(tl.int64)[:, None] * H + cols[None, :],
        acc.to(output.dtype.element_ty),
        mask=(tokens < M)[:, None] & (cols[None, :] < H),
    )


@dataclass
class CombineCcuPlan:
    """Precomputed host / device tables and persistent buffers for one case."""

    expert_counts: tuple[int, ...]
    order: torch.Tensor
    input_split_sizes: tuple[int, ...]
    output_split_sizes: tuple[int, ...]
    weights_t: torch.Tensor
    total_send: int
    total_recv: int
    columns: int
    descriptors: tuple[torch.Tensor, ...]
    self_src_row: int
    self_dst_row: int
    self_rows: int
    packed_buffer: torch.Tensor | None = None
    combined_buffer: torch.Tensor | None = None
    _cached_x: torch.Tensor | None = field(default=None, repr=False)
    _cached_x_list: list | None = field(default=None, repr=False)
    _cached_weight_list: list | None = field(default=None, repr=False)


def build_combine_plan(
    weighted_silu_output: torch.Tensor,
    fc2_weight: torch.Tensor,
    a2a_splits: torch.Tensor,
    splits: torch.Tensor,
    world_size: int,
) -> CombineCcuPlan:
    """Build GMM group sizes, source-major pack order and exchange splits."""
    num_local_experts = fc2_weight.shape[0]
    split_matrix = a2a_splits.detach().cpu().to(torch.int64).view(
        world_size, num_local_experts
    )
    splits_matrix = splits.detach().cpu().to(torch.int64).view(
        world_size, num_local_experts
    )
    expert_counts = [int(v) for v in split_matrix.sum(dim=0).tolist()]
    if sum(expert_counts) != weighted_silu_output.shape[0]:
        raise ValueError(
            "weighted_silu_output rows must equal sum(experts_a2a_splits)"
        )

    # Expert-major chunks arrive in order (local_expert, source); the source-
    # major send order groups (source, local_expert) chunks.
    flat_counts = split_matrix.transpose(0, 1).contiguous().flatten()
    starts = (flat_counts.cumsum(0) - flat_counts).tolist()
    segments = []
    for source in range(world_size):
        for expert in range(num_local_experts):
            idx = expert * world_size + source
            count = int(flat_counts[idx].item())
            if count:
                start = starts[idx]
                segments.append(torch.arange(start, start + count, dtype=torch.int64))
    order = torch.cat(segments) if segments else torch.empty(0, dtype=torch.int64)

    input_split_sizes = [int(v) for v in split_matrix.sum(dim=1).tolist()]
    output_split_sizes = [int(v) for v in splits_matrix.sum(dim=1).tolist()]
    device = weighted_silu_output.device
    columns = fc2_weight.shape[1]
    element_bytes = weighted_silu_output.element_size()
    rank = dist.get_rank() if dist.is_initialized() else 0

    # Receiver d's combined buffer orders chunks by sender rank; this rank's
    # (writer) chunk starts after all chunks from lower-ranked senders.
    gathered_splits = [torch.empty_like(splits) for _ in range(world_size)]
    if dist.is_initialized() and world_size > 1:
        dist.all_gather(gathered_splits, splits.contiguous())
    else:
        gathered_splits = [splits]
    all_splits = [
        g.detach().cpu().to(torch.int64).view(world_size, num_local_experts)
        for g in gathered_splits
    ]
    dst_rows = [int(all_splits[d][:rank].sum().item()) for d in range(world_size)]

    send_offsets = [0]
    for size in input_split_sizes:
        send_offsets.append(send_offsets[-1] + size)
    row_bytes = columns * element_bytes
    max_rows_per_wave = max(1, MAX_CCU_WRITE_BYTES // max(1, row_bytes))
    local_max = max(input_split_sizes + output_split_sizes + [0])
    global_max = torch.tensor([local_max], dtype=torch.int64, device=device)
    if dist.is_initialized() and world_size > 1:
        dist.all_reduce(global_max, op=dist.ReduceOp.MAX)
    num_waves = max(1, triton.cdiv(int(global_max.item()), max_rows_per_wave))

    descriptors = []
    for wave in range(num_waves):
        base = wave * max_rows_per_wave
        src_offs, dst_offs, nbytes = [], [], []
        for dest in range(world_size):
            chunk = max(0, min(max_rows_per_wave, input_split_sizes[dest] - base))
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

    return CombineCcuPlan(
        expert_counts=tuple(expert_counts),
        order=order.to(device),
        input_split_sizes=tuple(input_split_sizes),
        output_split_sizes=tuple(output_split_sizes),
        weights_t=fc2_weight.transpose(1, 2).contiguous(),
        total_send=sum(input_split_sizes),
        total_recv=sum(output_split_sizes),
        columns=columns,
        descriptors=tuple(descriptors),
        self_src_row=send_offsets[rank],
        self_dst_row=dst_rows[rank],
        self_rows=input_split_sizes[rank],
    )


def launch_combine_ccu(
    plan: CombineCcuPlan,
    weighted_silu_output: torch.Tensor,
    scatter_index: torch.Tensor,
    output: torch.Tensor,
    start_idx: int,
    end_idx: int,
) -> torch.Tensor:
    """GMM -> source-major pack -> direct-to-combined CCU AllToAll -> reduce."""
    # Cache the per-expert input/weight views across repeated calls.
    if plan._cached_x is not weighted_silu_output:
        plan._cached_x = weighted_silu_output
        x_list = []
        offset = 0
        for count in plan.expert_counts:
            if count:
                x_list.append(weighted_silu_output[offset:offset + count])
            offset += count
        plan._cached_x_list = x_list
        plan._cached_weight_list = [
            plan.weights_t[expert]
            for expert, count in enumerate(plan.expert_counts)
            if count
        ]

    # 1) Grouped GEMM: x @ w[e]^T over the local experts.
    if plan._cached_x_list:
        local_result = torch_npu.npu_grouped_matmul(
            x=plan._cached_x_list,
            weight=plan._cached_weight_list,
            group_type=0,
            split_item=2,
        )[0]
    else:
        local_result = weighted_silu_output.new_empty((0, plan.columns))

    # 2) Source-major pack into a persistent send buffer.
    hidden = output.shape[1]
    if plan.packed_buffer is None or plan.packed_buffer.device != output.device:
        plan.packed_buffer = torch.empty(
            (max(1, plan.total_send), hidden), dtype=output.dtype, device=output.device
        )
        plan.combined_buffer = torch.empty(
            (max(1, plan.total_recv), hidden),
            dtype=output.dtype,
            device=output.device,
        )
    packed = plan.packed_buffer
    combined = plan.combined_buffer
    if plan.total_send:
        torch.index_select(local_result, 0, plan.order, out=packed[:plan.total_send])

    # 3) Zero-AIV CCU AllToAll writing remote chunks directly into combined.
    works = [
        ccu.ccu_all_to_all_v_gm(combined, packed, desc, async_op=True)
        for desc in plan.descriptors
    ]

    # 4) Copy the local self chunk while CCU transfers the remote chunks.
    if plan.self_rows:
        dst = plan.self_dst_row
        src = plan.self_src_row
        combined[dst:dst + plan.self_rows].copy_(
            packed[src:src + plan.self_rows]
        )
    if works and works[-1] is not None:
        works[-1].wait()

    # 4) Scatter-reduce topk routes into the token output.
    tokens, topk = scatter_index.shape
    hidden = output.shape[1]
    if tokens > 0:
        bt, bh = 8, 256
        grid = (triton.cdiv(tokens, bt) * triton.cdiv(hidden, bh),)
        _scatter_reduce_kernel[grid](
            combined,
            scatter_index,
            output,
            tokens,
            int(start_idx),
            int(end_idx),
            H=hidden,
            TOPK=topk,
            BT=bt,
            BH=bh,
        )
    return output


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-experts", type=int, default=64)
    parser.add_argument("--M", "--tokens-per-rank", dest="M", type=int, default=512)
    parser.add_argument("--topk", type=int, default=8)
    parser.add_argument("--hidden-size", type=int, default=1536)
    parser.add_argument("--ffn-size", type=int, default=480)
    parser.add_argument("--seed", type=int, default=20260903)
    parser.add_argument("--rtol", type=float, default=None)
    parser.add_argument("--atol", type=float, default=None)
    parser.add_argument("--dtype", choices=("bf16", "fp16"), default="bf16")
    args = parser.parse_args()
    for name in ("num_experts", "M", "topk", "hidden_size", "ffn_size"):
        if getattr(args, name) <= 0:
            raise ValueError(f"{name} must be positive")
    args.dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    if args.rtol is None:
        args.rtol = ACCURACY_TOLERANCES[args.dtype]
    if args.atol is None:
        args.atol = ACCURACY_TOLERANCES[args.dtype]
    return args


# Compatibility shims: the CCU path needs no aclshmem heap.
def required_ash_size_mb(shape: GmmCombineShape, rank_size: int) -> int:
    return 0


def initialize_shmem(shape: GmmCombineShape) -> int:
    return 0


def finalize_shmem() -> None:
    pass


def run_case(
    shape: GmmCombineShape,
    case_executor: Optional[Callable] = None,
    seed: int = 20260903,
    rtol: Optional[float] = None,
    atol: Optional[float] = None,
    verify: bool = True,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Run one shape (CcuContext is created lazily by the CCU ops)."""
    rank = dist.get_rank()
    rank_size = dist.get_world_size()
    if rtol is None:
        rtol = ACCURACY_TOLERANCES[dtype]
    if atol is None:
        atol = ACCURACY_TOLERANCES[dtype]
    if shape.num_experts % rank_size:
        raise ValueError(
            f"num_experts={shape.num_experts} must be divisible by rank_size={rank_size}"
        )
    if shape.topk > shape.num_experts:
        raise ValueError("topk must not exceed num_experts")
    args = argparse.Namespace(
        M=shape.M,
        hidden_size=shape.hidden_size,
        ffn_size=shape.ffn_size,
        topk=shape.topk,
        num_experts=shape.num_experts,
        seed=seed,
        rtol=rtol,
        atol=atol,
        dtype=dtype,
    )
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device(f"npu:{local_rank}")
    _run_single_case(args, rank, rank_size, device, shape.name, case_executor, verify)


def _run_single_case(args, rank, ranks, device, name, case_executor=None, verify=True):
    case = _udma._build_case(args, rank, ranks, device)
    plan = build_combine_plan(
        case["weighted_silu_output"],
        case["fc2_weight"],
        case["a2a_splits"],
        case["splits"],
        ranks,
    )
    output = torch.empty_like(case["hidden_states"])
    CcuContext.get()

    def triton_op():
        return launch_combine_ccu(
            plan,
            case["weighted_silu_output"],
            case["scatter_index"],
            output,
            case["start_idx"],
            case["end_idx"],
        )

    def golden():
        return _udma.gmm_combine_golden(
            dist.group.WORLD,
            case["weighted_silu_output"],
            case["fc2_weight"],
            case["a2a_splits"],
            case["splits"],
            case["hidden_states"],
            case["scatter_index"],
            case["start_idx"],
            case["end_idx"],
        )

    case_info = {
        "name": name,
        "M": args.M,
        "hidden_size": args.hidden_size,
        "ffn_size": args.ffn_size,
        "topk": args.topk,
        "num_experts": args.num_experts,
        "rank_count": ranks,
    }
    if case_executor is None:
        truth = golden()
        output = triton_op()
    else:
        truth = case_executor(golden, triton_op, case_info)
    if truth is None:
        raise AssertionError("golden recipe must return its output state")

    torch.npu.synchronize()
    dist.barrier()
    if verify:
        direct_passed = True
        try:
            _assert_accuracy(truth["output"], output, args.rtol, args.atol)
        except AssertionError:
            direct_passed = False
        accuracy = torch.tensor([int(direct_passed)], dtype=torch.int32, device=device)
        dist.all_reduce(accuracy, op=dist.ReduceOp.MIN)
        method = "assert_close"
        if not accuracy.item():
            method = "error_ratio_fallback"
            fp64 = _fp64_reference(case, ranks, args.hidden_size)
            small_threshold = SMALL_VALUE_THRESHOLDS[args.dtype]
            limits = {
                "mare": MARE_RATIO_LIMIT,
                "mere": MERE_RATIO_LIMIT,
                "rmse": RMSE_RATIO_LIMIT,
                "small_errors": SMALL_ERROR_COUNT_RATIO_LIMIT,
            }
            try:
                custom = _error_metrics(output, fp64, small_threshold)
                golden_errors = _error_metrics(
                    truth["output"], fp64, small_threshold
                )
                ratios = {
                    key: _metric_ratio(custom[key], golden_errors[key])
                    for key in limits
                }
                ratio_passed = all(
                    ratios[key] <= limit
                    or abs(ratios[key] - limit) <= 1e-12 * max(1.0, abs(limit))
                    for key, limit in limits.items()
                )
                summary = " ".join(
                    f"{key}={value:.10g}" for key, value in ratios.items()
                )
                print(
                    f"FP64_RATIOS case={name} rank={rank} "
                    f"direct={'PASS' if direct_passed else 'FAIL'} "
                    f"ratios={'PASS' if ratio_passed else 'FAIL'} {summary}",
                    flush=True,
                )
                passed = direct_passed or ratio_passed
            except AssertionError as exc:
                passed = False
                print(f"FP64_RATIOS case={name} rank={rank} ERROR {exc}", flush=True)
            accuracy.fill_(int(passed))
            dist.all_reduce(accuracy, op=dist.ReduceOp.MIN)
        if not accuracy.item():
            raise AssertionError(f"GMM Combine accuracy failed for case={name}")
        if rank == 0:
            print(f"[PASS] case={name} ranks={ranks} method={method}", flush=True)


if __name__ == "__main__":
    cli_args = _parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(local_rank)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    dist.init_process_group(backend="hccl")
    try:
        run_case(
            GmmCombineShape(
                "single",
                cli_args.M,
                cli_args.hidden_size,
                cli_args.ffn_size,
                cli_args.topk,
                cli_args.num_experts,
            ),
            seed=cli_args.seed,
            rtol=cli_args.rtol,
            atol=cli_args.atol,
            dtype=cli_args.dtype,
        )
    finally:
        dist.destroy_process_group()
