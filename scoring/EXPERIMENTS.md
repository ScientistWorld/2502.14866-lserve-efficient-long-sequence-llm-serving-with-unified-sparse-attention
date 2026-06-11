# Experiment Overview

## attention_fidelity_efficiency

Tests the central long-context serving tradeoff: whether an efficient candidate
can produce outputs close to a dense reference while doing substantially less
attention work. The fixture stresses retrieval from distant context positions
so overly aggressive context reduction causes measurable output drift. The
selection-recall diagnostic verifies that the candidate retained the planted
distant target pages rather than matching the dense output accidentally.
A static sink-plus-local sparse baseline is included to verify that simple
context truncation is not enough to solve the fixture.

## attention_fidelity_efficiency_8k

Repeats the same test at doubled context length. This checks that the sparse
attention policy remains accurate when dense attention work grows but the fixed
selected-token budget stays constant. The same static sparse baseline is scored
to keep the additional setting non-trivial.

## selector_reuse_efficiency

Compares two candidate variants on the same long-context fixture while changing
how often page-selection decisions are recomputed. This tests the secondary
serving-system claim that selector overhead can be reduced without materially
changing output fidelity.
