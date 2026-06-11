# Experiment Overview

## attention_fidelity_efficiency

Tests the central long-context serving tradeoff: whether an efficient candidate
can produce outputs close to a dense reference while doing substantially less
attention work. The fixture stresses retrieval from distant context positions
so overly aggressive context reduction causes measurable output drift. The
selection-recall diagnostic verifies that the candidate retained the planted
distant target pages rather than matching the dense output accidentally.

## attention_fidelity_efficiency_8k

Repeats the same test at doubled context length. This checks that the sparse
attention policy remains accurate when dense attention work grows but the fixed
selected-token budget stays constant.
