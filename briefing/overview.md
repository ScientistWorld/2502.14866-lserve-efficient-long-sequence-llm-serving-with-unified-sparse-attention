# Overview

- **Paper ID:** 2502.14866
- **Title:** LServe: Efficient Long-Sequence LLM Serving with Unified Sparse Attention
- **Domain:** LLM serving systems / sparse attention
- **TL;DR:** LServe accelerates long-context LLM inference by combining static
  streaming heads, dynamic query-aware KV page pruning, reusable page selection,
  and KV quantization in a unified serving stack.

## Short Summary

Long-context LLM serving is bottlenecked by attention during both prefill and
decode, especially when prompts and generated reasoning traces are long. LServe
reduces this cost by skipping attention blocks rather than individual elements:
some heads are converted to sink-plus-local streaming heads, while retrieval
heads dynamically select a fixed budget of important KV pages. A hierarchical
logical/physical paging design lets the selector use fine-grained key statistics
without giving up hardware-friendly physical page sizes.

This workspace reproduces the paper's core sparse-attention computation in a
scaled PyTorch environment. It evaluates whether the sparse output remains close
to dense attention while reducing attention-token work.

## Key Results

- The paper reports LongBench and RULER accuracy close to dense attention while
  using 50% streaming heads and fixed dynamic KV budgets.
- The paper reports up to 2.9x prefill acceleration and 1.3x-2.1x average decode
  speedups over vLLM, depending on model and setting.
- This gym focuses on the core algorithmic claim rather than reproducing the
  paper's fused CUDA serving throughput numbers.
