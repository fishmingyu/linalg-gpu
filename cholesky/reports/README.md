# Cholesky reports

[`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) is the maintained account of the
production artifact. It covers artifact identity, algorithm families,
Blackwell-specific engineering, numerical requirements, validation, and the
limits of the retained evidence.

The previous numbered reports mixed durable explanations with intermediate
checkpoints, rejected candidates, and measurements from older hashes. They are
preserved without modification on the `research-history` branch. For example:

```sh
git show research-history:cholesky/reports/FINAL_REPORT.md
git show research-history:cholesky/reports/03_fp4_research.md
```

Historical timings are not results for the frozen production SHA unless a
document says so explicitly.
