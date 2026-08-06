# Benchmark methodology

## What a result must identify

Every retained run needs the production artifact SHA-256, repository commit, GPU and driver, Python/Torch/Triton versions, exact command, input suite, warmup policy, repeat limit, correctness policy and raw per-case rows.

## Current public-suite runs

QR and Eigh use their self-contained evaluator-compatible harnesses. Cholesky uses the public reference contract plus the locally reconstructed timing harness described below. All three runs recheck outputs and retain every public benchmark shape. The stored 20-repeat-cap measurements reproduce the visible suites locally; they are not claims about secret tests or a universal latency guarantee.

Geometric means are recomputed from successful rows only, and a suite is called complete only if the expected case count is present and every row has `status=pass` and `correctness=true`.

## Cholesky boundary

The imported snapshot omitted `eval.py`. The input generator and checker in `task.py` mirror `gpu-mode/reference-kernels` commit `51e22db671d36c1c76091c43c36a44546ba324a1`; this recap supplies a compact timing loop with CUDA events, an L2 flush, an input pool and correctness rechecks. It closes the executable local workflow, but results remain labeled **local evaluator-compatible** rather than official because the omitted evaluator cannot be byte-for-byte compared.

## Timing versus profiling

CUDA event timing answers “how long did the submitted call take?” A profiler timeline answers “where did device time and launch gaps go?” They are complementary. Profiler traces are never substituted for scored timing, and synthetic task durations are never substituted for either.
