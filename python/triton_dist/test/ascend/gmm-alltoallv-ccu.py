# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

"""CCU GMM-AllToAllV cases from the fixed gmm-alltoallv-cases.csv table.

The correctness path lives in tutorials/ascend/gmm-alltoallv-ccu.py; this
script re-uses its CCU plan/kernel, route helpers and the same-semantics
torch_npu reference.

    ASCEND_RT_VISIBLE_DEVICES=0,3 \
    torchrun --standalone --nproc_per_node=2 \
      python/triton_dist/test/ascend/gmm-alltoallv-ccu.py
"""

import csv
import os
import statistics
import sys
from pathlib import Path

import torch
import torch_npu
import torch.distributed as dist
from prof import (
    load_tutorial,
    perf_enabled,
    prof,
    prof_report,
    run_options,
    select_cases,
    verify_enabled,
)
from triton.language.extra.ccu import CcuContext


tut = load_tutorial("gmm-alltoallv-ccu")


def read_test_cases():
    """Read the fixed 300-case table; M is original tokens, E is per rank."""
    path = Path(__file__).with_name("gmm-alltoallv-cases.csv")
    with path.open(newline="", encoding="utf-8") as stream:
        return [
            tuple(int(row[key]) for key in ("M", "K", "N", "topk", "experts_per_rank"))
            for row in csv.DictReader(stream)
        ]


def local_topk_route(m, k, ranks, experts, rank, epoch, topk, dtype=torch.float16):
    generator = torch.Generator().manual_seed(20260828 + rank * 1000003 + epoch * 10007)
    ids = torch.rand((m, ranks * experts), generator=generator).topk(topk, dim=1).indices.flatten()
    x = torch.randn((m, k), generator=generator, dtype=dtype)
    order = torch.argsort(ids, stable=True)
    activations = x[order // topk]
    counts = torch.bincount(ids, minlength=ranks * experts).to(torch.int32)
    return activations, counts


def prepare_topk_route(tutorial, m, k, ranks, experts, rank, epoch, topk, dtype=torch.float16):
    activations, counts = local_topk_route(m, k, ranks, experts, rank, epoch, topk, dtype)
    global_counts = tutorial._udma._exchange_counts(counts, ranks)
    return tutorial.RouteSample(activations.npu(), global_counts)


# Prepared torch reference: grouped GEMM, destination-major pack, HCCL all-to-all
# and output placement, with views and buffers allocated outside the timed call.
def prepare_reference(receive_buffer, weights, output, plan):
    x_list = list(receive_buffer.split(plan.gemm_sizes, dim=0))
    weight_list = list(weights.unbind(0))
    input_splits = list(plan.input_split_sizes)
    receive_splits = list(plan.receive_split_sizes)
    total_send = sum(input_splits)
    total_recv = sum(receive_splits)
    columns = output.shape[1]
    packed = torch.empty((max(1, total_send), columns), dtype=output.dtype, device=output.device)
    incoming = torch.empty((max(1, total_recv), columns), dtype=output.dtype, device=output.device)
    packed_view = packed[:total_send]
    incoming_view = incoming[:total_recv]
    valid_output = output[:total_recv]

    def invoke():
        local_result = torch_npu.npu_grouped_matmul(
            x=x_list, weight=weight_list, group_type=0, split_item=2
        )[0]
        if total_send:
            torch.index_select(local_result, 0, plan.order, out=packed_view)
        if total_send or total_recv:
            dist.all_to_all_single(
                incoming_view,
                packed_view,
                output_split_sizes=receive_splits,
                input_split_sizes=input_splits,
            )
        if total_recv:
            valid_output.copy_(incoming_view)
        return output

    return invoke


# Row permutation from the source-major receive buffer to the expert-major
# order the grouped GEMM expects.
def reference_layout(token_counts, rank, world_size, experts_per_rank):
    counts = token_counts.to(device="cpu", dtype=torch.int64)
    begin = rank * experts_per_rank
    local_counts = counts[:, begin:begin + experts_per_rank]
    send_splits = counts[rank].reshape(world_size, experts_per_rank).sum(1).tolist()
    receive_splits = local_counts.sum(1).tolist()
    flat_counts = local_counts.flatten()
    starts = flat_counts.cumsum(0) - flat_counts
    segments = []
    for expert in range(experts_per_rank):
        for source in range(world_size):
            slot = source * experts_per_rank + expert
            start, count = int(starts[slot]), int(flat_counts[slot])
            segments.append(torch.arange(start, start + count, dtype=torch.int64))
    order = torch.cat(segments)
    return send_splits, receive_splits, local_counts.sum(0).tolist(), order


def build_receive_buffer(activations, token_counts, rank, world_size, experts_per_rank):
    send_splits, receive_splits, _, order = reference_layout(
        token_counts, rank, world_size, experts_per_rank
    )
    received = torch.empty((sum(receive_splits), activations.shape[1]),
                           dtype=activations.dtype, device=activations.device)
    dist.all_to_all_single(received, activations, output_split_sizes=receive_splits,
                           input_split_sizes=send_splits)
    return torch.index_select(received, 0, order.to(activations.device))


SEED = 20260811


def weight_seed(case_index: int, owner_rank: int) -> int:
    return SEED + owner_rank * 1000003 + case_index * 10007


def main() -> int:
    dtype = tut.parse_dtype()
    run_options()
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.npu.set_device(local_rank)
    os.environ.setdefault("HCCL_NPU_SOCKET_PORT_RANGE", "auto")
    tut.require_ccu_device(local_rank)
    dist.init_process_group("hccl")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    dist.barrier(device_ids=[local_rank])
    CcuContext.get()

    route_mode = "random"
    cases = select_cases(read_test_cases())

    def generate_weights(case_index, owner_rank, experts_per_rank, k, n):
        torch.manual_seed(weight_seed(case_index, owner_rank))
        return torch.randn((experts_per_rank, k, n), dtype=dtype).npu()

    if rank == 0:
        print(
            f"[CONFIG] GMM_ALLTOALLV_CASES mode=ccu dtype={dtype} cases={len(cases)} "
            f"route={route_mode} engine=ccu",
            flush=True,
        )

    def ccu_barrier() -> None:
        dist.barrier()

    speedups = []
    try:
        for case_index, (tokens, k, n, topk, experts_per_rank) in enumerate(cases):
            m = tokens * topk
            if rank == 0:
                print(
                    f"[CASE] {case_index + 1}/{len(cases)} M={tokens} K={k} N={n} "
                    f"topk={topk} E_local={experts_per_rank} routed_rows={m}",
                    flush=True,
                )
            weights = generate_weights(case_index, rank, experts_per_rank, k, n)
            sample = prepare_topk_route(
                tut, m // topk, k, world_size, experts_per_rank, rank, case_index, topk, dtype=dtype
            )
            recv = build_receive_buffer(
                sample.activations, sample.token_counts, rank, world_size, experts_per_rank
            )
            plan = tut.build_ccu_plan(
                sample.token_counts,
                rank,
                world_size,
                experts_per_rank,
                recv.device,
                columns=n,
                element_bytes=dtype.itemsize,
            )
            torch.npu.synchronize()

            output = torch.zeros((world_size * m, n), dtype=dtype, device=recv.device)
            baseline_buffer = torch.zeros((world_size * m, n), dtype=dtype, device=recv.device)

            def invoke(recv=recv, weights=weights, output=output, plan=plan):
                return tut.gmm_alltoallv_ccu(recv, weights, output, plan)

            @prof(label="gmm_alltoallv_ccu", barrier=ccu_barrier)
            def run_kernel():
                return invoke()

            reference_invoke = prepare_reference(recv, weights, baseline_buffer, plan)

            @prof(label="torch_npu_reference")
            def run_reference():
                return reference_invoke()

            if perf_enabled() or verify_enabled():
                reference_actual = run_reference()
            actual = run_kernel()
            if perf_enabled():
                prof_report(run_reference, run_kernel, context=f"m{m}_k{k}_n{n}")
                speedups.append(run_reference.prof.mean / run_kernel.prof.mean)
            if verify_enabled():
                torch.npu.synchronize()
                tag_suffix = (
                    f"m{m}_k{k}_n{n} "
                    f"dtype={'bf16' if dtype == torch.bfloat16 else 'fp16'}"
                )
                tut.validate_against_torch_npu(
                    actual,
                    reference_actual,
                    sample.activations,
                    weights,
                    sample.token_counts,
                    rank,
                    world_size,
                    experts_per_rank,
                    plan.valid_rows,
                    f"cases_validation_{case_index} {tag_suffix}",
                )
                if rank == 0:
                    print(f"[PASS] m{m} k{k} n{n}: output matches the torch_npu golden", flush=True)
            torch.npu.synchronize()
            del weights, sample, recv, output, baseline_buffer
            dist.barrier()

        if rank == 0:
            print(f"GMM_ALLTOALLV_CASES_DONE mode=ccu cases={len(cases)}", flush=True)
            if speedups:
                print(
                    f"[AVERAGE] ranks={world_size} cases={len(speedups)} "
                    f"mean_speedup={statistics.mean(speedups):.4f} "
                    f"geomean_speedup={statistics.geometric_mean(speedups):.4f}",
                    flush=True,
                )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    sys.exit(main())
