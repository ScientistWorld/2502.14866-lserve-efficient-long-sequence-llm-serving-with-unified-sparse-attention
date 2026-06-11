# Experiment Overview

## attention_fidelity_efficiency

Tests the central long-context serving tradeoff: whether an efficient candidate
can produce outputs close to a dense reference while doing substantially less
attention work. The fixture stresses retrieval from distant context positions
so overly aggressive context reduction causes measurable output drift. The
selection-recall diagnostic verifies that the candidate retained the planted
distant target pages rather than matching the dense output accidentally.
