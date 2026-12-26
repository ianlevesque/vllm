# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bounded FP32 MQA scoring and stable block selection for Ling CSA prefill."""

import torch

from vllm.models.bailing_v3.nvidia.ops.csa import gather_csa_keys
from vllm.models.bailing_v3.nvidia.ops.csa_decode import _emit_csa_row
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import (
    fp8_fp4_mqa_logits,
    mqa_logits_mx_inputs,
    mqa_logits_use_mx_scales,
)
from vllm.utils.math_utils import round_down, round_up


@triton.jit
def _select_prefill_rows(
    scores,
    out,
    prefix,
    score_stride,
    out_stride: tl.constexpr,
    R: tl.constexpr,
    K: tl.constexpr,
    OUT_BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    length = (prefix + row + 1).to(tl.int32)
    dest = out + row * out_stride
    if scores is None:
        t = tl.arange(0, OUT_BLOCK)
        tl.store(dest + t, tl.where(t < length, t, -1), t < K * R + R - 1)
    else:
        # DeepGEMM leaves padding and invisible columns uninitialized.
        _emit_csa_row(
            scores + row * score_stride,
            dest,
            length,
            length // R,
            R,
            K,
            OUT_BLOCK,
            1024,
        )


def _select(scores, out, prefix, ratio, budget):
    _select_prefill_rows[(out.shape[0],)](
        scores,
        out,
        prefix,
        scores.stride(0) if scores is not None else 0,
        out.stride(0),
        ratio,
        budget // ratio,
        triton.next_power_of_2(budget + ratio - 1),
        num_warps=8,
    )


def csa_prefill_indices(
    query,
    weights,
    cache,
    block_table,
    page_size,
    prefix,
    ratio,
    budget,
    out,
):
    """Fill this request's output rows after its completed keys have been stored."""
    rows, heads, dim = query.shape
    # No completed block needs to be excluded in these rows.
    short = min(rows, max(0, budget + ratio - 1 - prefix))
    if short:
        _select(None, out[:short], prefix, ratio, budget)
    if short == rows:
        return

    blocks = (prefix + rows) // ratio
    keys, k_scales = gather_csa_keys(cache, block_table, page_size, blocks, dim)
    if mqa_logits_use_mx_scales():
        # Single per-block exponent replicated for the SM100 MX kernel.
        k_scales = (k_scales.view(torch.int32) >> 23) * 0x01010101
    q_scales, weights = mqa_logits_mx_inputs(query, None, weights, torch.float32)
    ends = (
        torch.arange(
            prefix + short + 1,
            prefix + rows + 1,
            device=query.device,
            dtype=torch.int32,
        )
        // ratio
    )
    starts = torch.zeros_like(ends)

    # Bound the score tensor to 16 MiB, including DeepGEMM's aligned rows
    # and column stride. Head reduction happens inside the MQA kernel.
    padded_cols = round_up(blocks + 512, 768)
    step = round_down((16 << 20) // (4 * padded_cols), 128 // heads)
    for lo in range(short, rows, step):
        hi = min(lo + step, rows)
        bounds = slice(lo - short, hi - short)
        logits = fp8_fp4_mqa_logits(
            (
                query[lo:hi],
                q_scales[lo:hi] if q_scales is not None else None,
            ),
            (keys, k_scales),
            weights[lo:hi],
            starts[bounds],
            ends[bounds],
            blocks,
            logits_dtype=torch.float32,
        )
        _select(logits, out[lo:hi], prefix + lo, ratio, budget)
        # Free before the next tile's logits are allocated.
        del logits


def csa_prefill_indices_bf16(
    query,
    weights,
    cache,
    block_table,
    page_size,
    prefix,
    ratio,
    budget,
    out,
):
    """Fill prefill rows via bounded BF16 Tensor-Core scoring + Triton radix top-k.

    Used on SM12x/non-DeepGEMM GPUs so long-context prefill avoids the tiny
    FP32 einsum tile loop and full argsort fallback while keeping scratch <= 64 MiB.
    """
    rows, heads, dim = query.shape
    short = min(rows, max(0, budget + ratio - 1 - prefix))
    if short:
        _select(None, out[:short], prefix, ratio, budget)
    if short == rows:
        return

    blocks = (prefix + rows) // ratio
    keys, k_scales = gather_csa_keys(cache, block_table, page_size, blocks, dim)
    k_bf16 = keys.to(torch.bfloat16)
    k_scales_f = k_scales.float()
    t_step = max(1, min(128, (32 << 20) // (4 * max(1, blocks))))
    for lo in range(short, rows, t_step):
        hi = min(lo + t_step, rows)
        t_cur = hi - lo
        q_cur = query[lo:hi].to(torch.bfloat16).reshape(t_cur * heads, dim)
        w_cur = weights[lo:hi].to(torch.float32).unsqueeze(-1)
        b_step = max(1024, min(8192, (32 << 20) // (2 * max(1, t_cur * heads))))
        scores = torch.empty((t_cur, blocks), dtype=torch.float32, device=query.device)
        for b_lo in range(0, blocks, b_step):
            b_hi = min(b_lo + b_step, blocks)
            dots = torch.matmul(q_cur, k_bf16[b_lo:b_hi].t())
            dots = dots.view(t_cur, heads, b_hi - b_lo).relu_()
            part = (dots.float() * w_cur).sum(dim=1)
            part.mul_(k_scales_f[b_lo:b_hi])
            scores[:, b_lo:b_hi] = part
        _select(scores, out[lo:hi], prefix + lo, ratio, budget)
        del scores
