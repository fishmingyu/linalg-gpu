# Research 全量地图与证据索引

> 状态说明（2026-07-29）：文件计数和 `current` 文件名会随实验变化。
> 最终保留证据以 [`FINAL_REPORT.md`](FINAL_REPORT.md) 和
> [`../research/README.md`](../research/README.md) 为准。

## 1. 快照规模

截至 2026-07-24，`research/` 顶层共有 3,835 个文件：

| 类型 | 数量 | 主要作用 |
|---|---:|---|
| Markdown | 335 | 结论、checkpoint、边界说明 |
| Python | 1,638 | probe、scan、gate、oracle、candidate |
| text log | 1,723 | benchmark、correctness、profile、graph replay |
| JSON | 76 | KernelGuard 与结构化结果 |
| patch | 50 | 已集成、候选或拒绝的差异 |
| 其他 | 13 | PTX、diff、NumPy 数据、`.orig` |

按文件名前缀统计：

| 前缀 | 数量 |
|---|---:|
| `results` | 1,669 |
| `probe` | 552 |
| `scan` | 259 |
| `gate` | 197 |
| `submission` | 176 |
| `oracle` | 99 |
| `bench` | 96 |
| `search` | 46 |
| `profile` | 34 |
| `optimize` | 18 |
| `notes` | 330 |

FP4 是研究重点：

- 文件名直接含 `fp4`：187 个；
- 内容含 `fp4`、`mxfp4`、`nvfp4` 或 `e2m1`：697 个。

按明确的 `_n<size>_` 命名统计，最大研究群是：

| n | 文件数 |
|---:|---:|
| 32 | 14 |
| 64 | 20 |
| 128 | 35 |
| 256 | 237 |
| 512 | 278 |
| 1024 | 277 |
| 2048 | 352 |
| 4096 | 531 |
| 8192 | 647 |
| 16384 | 667 |
| 32768 | 524 |

总数不能相加，因为有跨尺寸文件；另有不带标准 n 标签的通用研究。

## 2. 文件角色

### `notes_*.md`

这是最适合先读的层。好的 note 应包含：

- 问题和假设；
- production 是否被修改；
- 使用的 generator/checker；
- 数学参数；
- kernel resources；
- A/B protocol；
- correctness/graph/KernelGuard；
- promote、research 或 closed 决策；
- 对应脚本与日志。

### `oracle_*.py`

高层数学上界或精确/近似模拟。适合回答“这个方向理论上能否通过”，不等于
真实 kernel 可上线。常见风险：

- 使用理想 FP32 state；
- 忽略实际量化顺序；
- 只模拟一个 update；
- 选择了实现中拿不到的 top-error；
- 不计 pack、scale 和 state traffic。

### `probe_*.py`

实现一个组件、一个 tile、一个固定 panel 或一个完整候选。用于验证：

- 指令是否可生成；
- barrier 语义是否正确；
- resources；
- bitwise equality；
- 真实组件时间。

固定 pair probe 通过后还必须做 many-CTA/full-grid gate。

### `scan_*.py` / `search_*.py` / `optimize_*.py`

扫描 geometry、step、root curve、precision、K subset 或 resource cap。
输出通常写入同主题 `results_*.txt`。扫描结果要在 unseen seeds 上复验，
避免把官方 seed 拟合进参数。

### `gate_*.py`

面向 promote 的独立验证，通常不修改 production。优先级高于普通 probe，
尤其是：

- external official generator；
- fresh/hard seeds；
- structured family parity；
- alternating graph；
- cold-L2 A/B；
- cross-shape transition。

### `submission_*candidate*.py`

冻结候选或历史 production。只有 hash 与目标候选一致时才能使用它的日志。
当前 root `submission.py` 的 byte-identical archive 是
[`submission_n2048_fused_n8192_g0_join32_candidate_root.py`](../research/submission_n2048_fused_n8192_g0_join32_candidate_root.py)。

### `UNSAFE_REJECTED_*`

明确禁止重新集成的 race、不安全同步或错误路径。目录中目前有 5 个此类
文件。它们不是“也许能用的旧版本”。

## 3. 当前状态的最短阅读路径

1. [`CURRENT.md`](../research/CURRENT.md)：当前 artifact、正确性、性能和最新
   promotion。
2. [`results_n2048_fused_n8192_g0_join32_candidate_full15_root.txt`](../research/results_n2048_fused_n8192_g0_join32_candidate_full15_root.txt)：
   与当前 artifact byte-identical 的完整 15-case 结果。
3. [`results_compat_tmem_layout_official17_root.txt`](../research/results_compat_tmem_layout_official17_root.txt)：
   当前 compatibility shim 的 correctness。
4. [`results_compat_tmem_layout_kernelguard_default_root.json`](../research/results_compat_tmem_layout_kernelguard_default_root.json)
   和
   [`results_compat_tmem_layout_kernelguard_strict_root.json`](../research/results_compat_tmem_layout_kernelguard_strict_root.json)。
5. 当前 [`submission.py`](../submission.py) 的 `custom_kernel`、目标 host
   route 与它们直接调用的 kernels。

`research/README.md` 是历史总览，但其中顶部 checkpoint 可能早于
`CURRENT.md`，不能只看第一段。

## 4. 数学主题入口

### Jacobi、步长与 bridge

- [`notes_jacobi_aitken_math_gpu0.md`](../research/notes_jacobi_aitken_math_gpu0.md)
- [`notes_global_triangular_precondition_math_gpu0.md`](../research/notes_global_triangular_precondition_math_gpu0.md)
- [`notes_n4096_six_wave_quadratic_start16_audit_gpu2.md`](../research/notes_n4096_six_wave_quadratic_start16_audit_gpu2.md)
- [`notes_n4096_sparse_fifth_tail10_gpu1.md`](../research/notes_n4096_sparse_fifth_tail10_gpu1.md)
- [`notes_n16384_stratified_history_math_gpu3.md`](../research/notes_n16384_stratified_history_math_gpu3.md)

### polynomial factor/inverse

- [`notes_n256_b64_factor_schedule12_gpu1.md`](../research/notes_n256_b64_factor_schedule12_gpu1.md)
- [`notes_n256_b64_blocked32_damped_invnewton_gpu1.md`](../research/notes_n256_b64_blocked32_damped_invnewton_gpu1.md)
- [`notes_n512_b640_chebyshev_exact32_gpu3.md`](../research/notes_n512_b640_chebyshev_exact32_gpu3.md)
- [`notes_n1024_b60_blocked32_polynomial_gpu3.md`](../research/notes_n1024_b60_blocked32_polynomial_gpu3.md)

### 低秩与结构化

- [`notes_large_less_gram_breakthrough_gpu1.md`](../research/notes_large_less_gram_breakthrough_gpu1.md)
- [`notes_large_state_delete_gpu1.md`](../research/notes_large_state_delete_gpu1.md)
- [`notes_n2048_b2_global_lyapunov_gpu3.md`](../research/notes_n2048_b2_global_lyapunov_gpu3.md)
- `oracle_*lowrank*`、`probe_*lowrank*` 和 `mobius` 相关源码。

### 分发器与适用边界

- 总结报告：[`06_dispatch_and_validity.md`](06_dispatch_and_validity.md)
- [`notes_n8192_dense_spectrum_safe_dispatch_gpu3.md`](../research/notes_n8192_dense_spectrum_safe_dispatch_gpu3.md)
- [`notes_n8192_device_dispatch_launch_profile_gpu0.md`](../research/notes_n8192_device_dispatch_launch_profile_gpu0.md)
- [`notes_n4096_descriptor_pair_reuse_gate_gpu1.md`](../research/notes_n4096_descriptor_pair_reuse_gate_gpu1.md)
- [`notes_n32768_hybrid5_frozen_gate_gpu1.md`](../research/notes_n32768_hybrid5_frozen_gate_gpu1.md)

### 完整精度阶梯

- 总结报告：[`07_precision_ladder.md`](07_precision_ladder.md)
- [`notes_n1024_b4_precision_reblock_gpu0.md`](../research/notes_n1024_b4_precision_reblock_gpu0.md)
- [`notes_n1024_b60_packed_fp16_k64s6_outfirst_gpu2.md`](../research/notes_n1024_b60_packed_fp16_k64s6_outfirst_gpu2.md)
- [`notes_n8192_fp16_state_causal_breakthrough_gpu3.md`](../research/notes_n8192_fp16_state_causal_breakthrough_gpu3.md)
- [`notes_n2048_int8_strict_lower_gpu3.md`](../research/notes_n2048_int8_strict_lower_gpu3.md)

## 5. Kernel 主题入口

### 小矩阵静态 kernel

- [`notes_n32_b4096_nvvm_ptx_gpu1.md`](../research/notes_n32_b4096_nvvm_ptx_gpu1.md)
- [`notes_n32_rsqrt_raw_gpu0.md`](../research/notes_n32_rsqrt_raw_gpu0.md)
- [`notes_n64_b1024_nvvm_ptx_gpu3.md`](../research/notes_n64_b1024_nvvm_ptx_gpu3.md)
- [`notes_n64_b1024_rsqrt_leafmask_gpu2.md`](../research/notes_n64_b1024_rsqrt_leafmask_gpu2.md)
- [`notes_n128_b256_rsqrt_pivot_gpu1.md`](../research/notes_n128_b256_rsqrt_pivot_gpu1.md)

### PDL、owner 与 wavefront

- [`notes_n256_b64_pdl_wavefront_gpu1.md`](../research/notes_n256_b64_pdl_wavefront_gpu1.md)
- [`notes_n512_b640_cross_panel_wavefront_gpu1.md`](../research/notes_n512_b640_cross_panel_wavefront_gpu1.md)
- [`notes_n1024_b60_owner_history_chain_gpu2.md`](../research/notes_n1024_b60_owner_history_chain_gpu2.md)
- [`notes_n2048_b8_pdl_fused_inner_gpu2.md`](../research/notes_n2048_b8_pdl_fused_inner_gpu2.md)
- [`notes_n2048_b8_no_polling_fused_early_owner_gpu0.md`](../research/notes_n2048_b8_no_polling_fused_early_owner_gpu0.md)

### TMA、TMEM 与资源边界

- [`notes_n4096_n8192_shared_critical_gpu1.md`](../research/notes_n4096_n8192_shared_critical_gpu1.md)
- [`notes_n16384_local_e4_singlecol_three_stage_gpu0.md`](../research/notes_n16384_local_e4_singlecol_three_stage_gpu0.md)
- [`notes_n16384_local_e4_cluster2_multicast_gpu0.md`](../research/notes_n16384_local_e4_cluster2_multicast_gpu0.md)
- [`notes_n32768_cluster2_mxfp4_tma_gpu1.md`](../research/notes_n32768_cluster2_mxfp4_tma_gpu1.md)
- [`notes_n32768_current_clear_fusion_gpu1.md`](../research/notes_n32768_current_clear_fusion_gpu1.md)

## 6. FP4 重点阅读路径

### 总体精度/成本边界

- [`notes_lowprecision_big_update_fp8_nvfp4_gpu2.md`](../research/notes_lowprecision_big_update_fp8_nvfp4_gpu2.md)
- [`notes_gluon_raw_mxf6_native.md`](../research/notes_gluon_raw_mxf6_native.md)
- [`notes_sparse_prefix30_hardware_economics_gpu1.md`](../research/notes_sparse_prefix30_hardware_economics_gpu1.md)

### n=8192

- [`notes_n8192_cut2304_state_semantics_gpu2.md`](../research/notes_n8192_cut2304_state_semantics_gpu2.md)
- [`notes_n8192_state_elision_cut_boundary_gpu2.md`](../research/notes_n8192_state_elision_cut_boundary_gpu2.md)
- [`notes_n8192_state_elision_g2_fp4_boundary_gpu2.md`](../research/notes_n8192_state_elision_g2_fp4_boundary_gpu2.md)
- [`notes_n8192_p1024_fused_e4_fp4_pack_gpu1.md`](../research/notes_n8192_p1024_fused_e4_fp4_pack_gpu1.md)
- [`notes_n8192_dual_nvf4_oracle_gpu1.md`](../research/notes_n8192_dual_nvf4_oracle_gpu1.md)
- [`notes_n8192_e4_fp16_epilogue_gpu2.md`](../research/notes_n8192_e4_fp16_epilogue_gpu2.md)

### n=16384

- [`notes_n16384_dynamic_fp4_scaling.md`](../research/notes_n16384_dynamic_fp4_scaling.md)
- [`notes_n16384_local_fp4_narrow_correction.md`](../research/notes_n16384_local_fp4_narrow_correction.md)
- [`notes_n16384_two_step_fp4_fp8_gate_gpu2.md`](../research/notes_n16384_two_step_fp4_fp8_gate_gpu2.md)
- [`notes_n16384_resident_wavefront_fp4_fp8.md`](../research/notes_n16384_resident_wavefront_fp4_fp8.md)
- [`notes_n16384_twostep_first_fp4_gpu0.md`](../research/notes_n16384_twostep_first_fp4_gpu0.md)
- [`notes_n16384_iterated_fixed_fp4_oracle_gpu3.md`](../research/notes_n16384_iterated_fixed_fp4_oracle_gpu3.md)

### n=32768

- [`notes_n32768_hybrid5_3584_fixed10_gpu0.md`](../research/notes_n32768_hybrid5_3584_fixed10_gpu0.md)
- [`notes_n32768_hybrid5_frozen_gate_gpu1.md`](../research/notes_n32768_hybrid5_frozen_gate_gpu1.md)
- [`notes_n32768_nvf4_tail20480_subset_gpu2.md`](../research/notes_n32768_nvf4_tail20480_subset_gpu2.md)
- [`notes_n32768_nvf4_tail20480_triton_bridge_gpu2.md`](../research/notes_n32768_nvf4_tail20480_triton_bridge_gpu2.md)
- [`notes_n32768_cluster2_mxfp4_tma_gpu1.md`](../research/notes_n32768_cluster2_mxfp4_tma_gpu1.md)
- [`notes_n32768_sparse_e4_late_schur_gpu2.md`](../research/notes_n32768_sparse_e4_late_schur_gpu2.md)
- [`notes_large_panel_schedule_onepass_gpu2.md`](../research/notes_large_panel_schedule_onepass_gpu2.md)
- [`notes_n32768_raw_wide_tail_snapshot_budget_gpu2.md`](../research/notes_n32768_raw_wide_tail_snapshot_budget_gpu2.md)

## 7. Checkpoint 与性能历史入口

- [`notes_geomean_300_budget.md`](../research/notes_geomean_300_budget.md)
- [`notes_geomean_292_checkpoint.md`](../research/notes_geomean_292_checkpoint.md)
- [`notes_geomean_289_checkpoint.md`](../research/notes_geomean_289_checkpoint.md)
- [`notes_geomean_232_checkpoint.md`](../research/notes_geomean_232_checkpoint.md)
- [`notes_geomean_230_checkpoint.md`](../research/notes_geomean_230_checkpoint.md)
- [`notes_geomean_225_573_checkpoint.md`](../research/notes_geomean_225_573_checkpoint.md)
- [`notes_geomean_206_195_cross_call_checkpoint.md`](../research/notes_geomean_206_195_cross_call_checkpoint.md)
- [`notes_compact_checkpoint_59282b.md`](../research/notes_compact_checkpoint_59282b.md)
- [`CURRENT.md`](../research/CURRENT.md)

这些 checkpoint 是不同时间的冻结快照。比较时要同时核对 artifact SHA、
结果文件、repeats 和 GPU。

## 8. 如何快速检索全量研究

在仓库根目录使用：

```sh
# 某个尺寸的所有结论
rg -l 'n=8192|n8192' research/*.md

# FP4/MXFP4/NVFP4/E2M1 的所有结论
rg -l -i 'fp4|mxfp4|nvfp4|e2m1' research/*.md

# 已明确关闭或拒绝的方向
rg -l -i 'reject|closed|do not promote|no candidate' research/*.md

# 一个 kernel symbol 的所有研究出处
rg -l '_raw_e4m3_singlecol_three_stage_gpu0' research

# 一个 frozen artifact 的所有 gate/result
rg -l '1c1c3e8efcce690824948ab0a97ed5a988f799d415d840ae8f34e05569c8f56b' research
```

不要只按 `fp4` 文件名过滤：很多 E2M1、state-elision、raw E4 mixed 和
terminal 研究没有把 `fp4` 写在文件名里。

## 9. 结果可信度检查

阅读任何日志或 note 时依次确认：

1. 它引用的 artifact SHA 是否与讨论对象一致；
2. generator 是本地便利版还是外部官方版；
3. 是单 seed、fit seeds 还是 unseen/hard seeds；
4. residual 是原始 relative 还是 scaled；
5. 是 math oracle、组件 kernel 还是完整 route；
6. timing 是否包含 cold-L2、graph、recheck；
7. 是否交替 A/B 顺序；
8. 是否记录 resources 和 spills；
9. 是否通过 cross-shape/alternating graph；
10. note 最后的决定是 promote、research-only 还是 closed。

## 10. 新研究的归档模板

建议新方向至少生成：

```text
research/
  oracle_<topic>_<gpu>.py          # 可选：数学边界
  probe_<topic>_<gpu>.py           # 真实组件
  gate_<topic>_<gpu>.py            # 独立完整 gate
  results_<topic>_<protocol>.txt
  results_<topic>_kernelguard_*.json
  submission_<topic>_candidate_<gpu>.py
  notes_<topic>_<gpu>.md
```

note 中固定写：

```text
日期
production/candidate SHA 和大小
是否修改 submission.py
generator/checker 路径
数学方程和常量
kernel geometry/resources
correctness seeds 与最坏 residual
graph replay protocol
cold-L2 A/B protocol 与完整数据
full17/full15/KernelGuard
最终 decision 与下一步
```

这样 `reports/` 负责稳定的综合知识，`research/` 保留每个结论的可执行证据；
两者通过相对链接关联，而不复制 1,700 多份原始日志。
