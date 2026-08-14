# Benchmark methodology

## What a result must identify

Every retained run needs the production artifact SHA-256, repository commit, GPU and driver, Python/Torch/Triton versions, exact command, input suite, warmup policy, repeat limit, correctness policy and raw per-case rows.

## Current public-suite runs

QR and Eigh use their self-contained evaluator-compatible harnesses, recheck outputs, and use a 20-repeat cap. Cholesky uses the public reference contract plus the locally reconstructed timing harness described below; it performs the harness's obligatory initial output check and uses a 200-repeat cap without repeating the checker inside the timed loop. All three retain every public benchmark shape. These measurements reproduce the visible suites locally; they are not claims about secret tests or a universal latency guarantee.

Geometric means are recomputed from successful rows only, and a suite is called complete only if the expected case count is present and every row has `status=pass` and `correctness=true`. Cholesky's case numbers 0–14 and every `(batch, n, cond, seed)` tuple are additionally checked against the retained GPU MODE problem-776 API snapshot and the harness definition.

## Cholesky boundary

The imported snapshot omitted `eval.py`. The input generator and checker in `task.py` mirror `gpu-mode/reference-kernels` commit `51e22db671d36c1c76091c43c36a44546ba324a1`; this recap supplies a compact timing loop with CUDA events, an L2 flush, an input pool and an obligatory initial correctness check. It closes the executable local workflow, but results remain labeled **local evaluator-compatible** rather than official because the omitted evaluator cannot be byte-for-byte compared. In particular, the current local successor's 0.207054 ms mean is kept separate from online submission 923166's 0.201531 ms score.

The same retained rows have a 0.195673 ms best geomean, which is numerically
below the historical online score. It is shown only as evidence that the
post-competition implementation can reach lower latency: best-versus-mean and
local-versus-online are different comparisons. Direct improvement claims use
the same-allocation, same-process large-route A/B instead.

## Timing versus profiling

CUDA event timing answers “how long did the submitted call take?” A profiler timeline answers “where did device time and launch gaps go?” They are complementary. Profiler traces are never substituted for scored timing, and synthetic task durations are never substituted for either.
