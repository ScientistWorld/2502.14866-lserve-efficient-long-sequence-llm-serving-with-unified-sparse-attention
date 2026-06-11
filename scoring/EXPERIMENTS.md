# Experiment Overview

## attention_fidelity_efficiency

Tests the central long-context serving tradeoff: whether an efficient candidate
can produce outputs close to a dense reference while doing substantially less
attention work. The fixture stresses information located far from the current
query so overly aggressive context reduction causes measurable output drift.
The retention diagnostic checks that a candidate kept the required distant
context rather than matching the dense output accidentally. A simple sparse
baseline is included to verify that generic context truncation is not enough to
solve the fixture.

## attention_fidelity_efficiency_8k

Repeats the same test at doubled context length. This checks that the sparse
attention policy remains accurate when dense attention work grows while the
candidate is still constrained to a fixed context budget. The same simple sparse
baseline is scored to keep the additional setting non-trivial.

## selector_reuse_efficiency

Compares two candidate variants on the same long-context fixture while changing
how often expensive auxiliary context-choice decisions are recomputed. This
tests whether that overhead can be reduced without materially changing output
fidelity.
