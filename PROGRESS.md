# Progress

## What Works

- Paper analysis completed for LServe.
- Added a scaled PyTorch implementation of the paper's attention-level method:
  static streaming heads, hierarchical logical/physical page scoring, top-K
  physical page pruning, and reusable page selection.
- Added a dense attention baseline, method artifacts, and method-agnostic
  evaluation code that reads artifacts from `checkpoints/`.
- `python validate.py` passes before job submission.
- Continuation audit on 2026-06-04 confirmed that `eval/` and `data/` do not
  import from `method/`, the method code contains the paper-specific sparse
  attention computation rather than a learned surrogate, and no score artifacts
  have been produced yet.

## Results

- No reproduced scores yet. The first compute job will run
  `bash scripts/reproduce.sh` and write `scoring/scores.json`.

## Remaining

- Run the reproduction inside the container so PyTorch dependencies are
  installed through `environment/setup.sh`.
- Inspect `scoring/scores.json`; if sparse output fidelity is too low, adjust
  the scaled fixture or token budget while preserving the algorithm.
- After a successful run, update milestones and compare scores with
  `python validate.py --compare`.

## Issues

- Local login-node Python does not have PyTorch, so the full script was not run
  locally. This should be resolved by the container setup step.
- Job `ae55c3ac-d4d` generated the synthetic fixture and dense baseline artifact
  but failed before running LServe because `python method/run_lserve.py` could
  not import the `method` package from inside the script directory. Fixed by
  adding package initializers and invoking modules with `python -m`.

## Deviations from Paper

<!-- Do not edit this section unless you deviated from the paper's original setup.
     For each deviation, document: what the paper used, what you substituted, and why.

     ACCEPTABLE deviations (data/resource/scale substitutions — milestones still valid):
       - Replaced a proprietary dataset with a public one
       - Used a smaller model of the same architecture
       - Scaled down training (fewer epochs, smaller batch)
       - Used a different library for the same algorithm

     UNACCEPTABLE deviations (algorithm substitutions — milestones above 'none' are void):
       - Replaced the paper's algorithm with a fundamentally different one
       - Wrote a generic model trained to approximate the method's outputs
         instead of implementing the method's computational steps

     The test: could someone reading your code identify which algorithm from
     the paper you implemented? If not, you replaced the method. -->

- The paper implements fused CUDA/PTX kernels inside a production serving stack
  and evaluates full LLM benchmarks. This workspace implements the same
  attention-level sparse computation in PyTorch on a deterministic scaled
  fixture because reproducing the full CUDA serving system and 7B/8B model
  benchmarks is outside the initial test-node scope.
- The current scored metric is output fidelity against dense attention plus
  attention-token work reduction, rather than wall-clock speed. This follows the
  gym instruction to avoid hardware-dependent speed scoring.
