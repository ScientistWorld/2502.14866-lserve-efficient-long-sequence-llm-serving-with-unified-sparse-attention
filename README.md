# LServe: Efficient Long-sequence LLM Serving with Unified Sparse Attention

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2502.14866"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2502.14866-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2502.14866](https://arxiv.org/abs/2502.14866) |
|:---|:---|
| **Domain** | LLM serving systems / sparse attention |
| **TL;DR** | LServe accelerates long-context LLM inference by combining static |

## Summary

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

## Problem

Long-context language models are useful only if they can serve long prompts and
long generations without making inference prohibitively slow or memory hungry.
The research question for this gym is: can a serving system reduce the amount of
attention-related work needed during inference while preserving the model's
answers on long-context understanding, synthetic long-context stress tests, and
reasoning tasks?

The benchmark is intentionally scaled for repeatable experimentation. It should
still expose the same tradeoff as full-scale long-context serving: a scientist
must improve efficiency without degrading output fidelity.

## The paper's method

LServe is a long-context LLM serving system that unifies several structured
sparse-attention patterns in one block/page-oriented attention framework. Its
central claim is that attention work can be skipped in hardware-friendly blocks
while preserving long-context accuracy.

## Key results of the paper

- The paper reports LongBench and RULER accuracy close to dense attention while
- The paper reports up to 2.9x prefill acceleration and 1.3x-2.1x average decode
- This gym focuses on the core algorithmic claim rather than reproducing the

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | -99.3 |
| `gpt-5.6-terra-xhigh` | -99.8 |
| `gpt-5.6-luna-xhigh` | -100.2 |
| `gpt-5.5-xhigh` | -100.7 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2502.14866 --mode innovate --agent claude-code
sw evaluate 2502.14866
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

