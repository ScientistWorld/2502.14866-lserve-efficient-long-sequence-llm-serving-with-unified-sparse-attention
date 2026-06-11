# Scientist Constraints

## Fixed Fixture

Use the provided long-context attention fixture or generate it with the same
script, dimensions, seed, and page size. Do not replace it with an easier
fixture or remove distant retrieval anchors.

## Dense Reference

Compare every candidate against the dense attention output for the same query,
key, and value tensors. Do not tune the reference, change normalization, or use
different tensors for candidate and dense runs.

## Candidate Artifact

Candidates must write the same artifact fields consumed by
`eval/evaluate_attention.py`: candidate output, dense-reference output, and
attention-work statistics. Evaluation must read the artifact rather than
rerunning the candidate method.

## Resource Accounting

Report attention-token work over the same batch, head, query length, and context
length. A candidate cannot claim improvement by silently shortening the context
or evaluating fewer heads or queries.

## Fidelity Preservation

Efficiency improvements must be paired with output-fidelity metrics. A method
that skips more context but drifts far from dense attention should score worse,
not better.

## Selector Reuse

When comparing selector-reuse variants, keep the fixture, selected-token budget,
page size, head count, and dense reference fixed. Only the selector recomputation
schedule may change.
