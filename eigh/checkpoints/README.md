# Checkpoints

This directory contains small, tracked identity manifests.  A manifest locks
the canonical readable source and generated submission by SHA256; raw timing
and correctness output remains under the ignored `results/` directory.

Checkpoint states are deliberately narrow:

- `stable`: every promotion gate is complete for the exact manifest hashes.
- `candidate`: correctness gates are complete, but performance or cold-start
  evidence is incomplete.
- `provisional`: an active worktree snapshot; it must not be submitted or
  described as fully gated.

Verify the current stable identity:

```bash
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json --stage verify
```

Run public gates, or public gates plus the four official rotations:

```bash
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json \
  --stage quick --json-out results/checkpoints/e3156/quick.json
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json \
  --stage correctness --json-out results/checkpoints/e3156/correctness.json
PYTHONPATH=. .venv/bin/python scripts/checkpoint_audit.py \
  --manifest checkpoints/e3156-stable-online6960.json \
  --stage regression --json-out results/checkpoints/e3156/regression.json
```

The regression stage reads `historical-failure-corpus.json` and records both
checker status and full-size `torch.linalg.eigh` calls.  This makes robustness
and fallback-tail changes visible in the same evidence file.

The audit checks hashes both before and after the gates.  If source changes
during a run, the evidence is rejected rather than attached to the wrong
checkpoint.
