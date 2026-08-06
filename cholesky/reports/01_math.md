# 数学模型与算法优化

> 状态说明（2026-07-29）：本篇是较早技术附录，公式和失败边界仍有参考
> 价值。最终项目结论以 [`FINAL_REPORT.md`](FINAL_REPORT.md) 为准；
> 历史 SHA 和路线叙事见 [`00_overview.md`](00_overview.md)。

## 1. 问题、输出与验收指标

对每个对称正定矩阵 \(A\in\mathbb{R}^{n\times n}\)，目标是返回下三角
矩阵 \(L\)，使

\[
A \approx LL^\mathsf{T},\qquad L_{ii}>0,\qquad L_{ij}=0\;(j>i).
\]

输出必须与输入同 shape、同 device，dtype 必须是 FP32。checker 使用
FP64 重建并计算矩阵 1-范数相对残差

\[
\rho(A,L)=
\frac{\left\lVert A-LL^\mathsf{T}\right\rVert_1}
     {\max(\lVert A\rVert_1,10^{-30})}.
\]

通过条件是

\[
\rho(A,L)\le 20n\epsilon_{32},
\quad
\epsilon_{32}=2^{-23}.
\]

研究日志常用 scaled residual

\[
s=\frac{\rho(A,L)}{n\epsilon_{32}},
\]

因此统一门槛是 \(s\le 20\)。几个大尺寸的原始相对残差门槛为：

| n | \(20n\epsilon_{32}\) |
|---:|---:|
| 4096 | 0.009765625 |
| 8192 | 0.01953125 |
| 16384 | 0.0390625 |
| 32768 | 0.078125 |

实现和本地 checker 见 [`task.py`](../task.py)。官方研究使用外部 reference
generator/checker；本地 `task.py` 的 dense generator 还会额外做行列缩放，
所以两者残差不能混用，详见
[`notes_n8192_cut2304_state_semantics_gpu2.md`](../research/notes_n8192_cut2304_state_semantics_gpu2.md)。

## 2. 精确 Cholesky 与分块形式

标量左看 Cholesky 的递推是

\[
L_{jj}=
\sqrt{A_{jj}-\sum_{k<j}L_{jk}^2},
\]

\[
L_{ij}=
\frac{A_{ij}-\sum_{k<j}L_{ik}L_{jk}}{L_{jj}},
\qquad i>j.
\]

把矩阵按 panel 分块，

\[
A=
\begin{bmatrix}
A_{00} & A_{10}^{\mathsf T}\\
A_{10} & A_{11}
\end{bmatrix},
\qquad
L=
\begin{bmatrix}
L_{00} & 0\\
L_{10} & L_{11}
\end{bmatrix},
\]

则一次精确 blocked step 为

\[
L_{00}=\operatorname{chol}(A_{00}),
\]

\[
L_{10}=A_{10}L_{00}^{-\mathsf T},
\]

\[
S=A_{11}-L_{10}L_{10}^{\mathsf T},
\qquad
L_{11}=\operatorname{chol}(S).
\]

生产实现不会显式形成完整 \(S\)。owner CTA 负责局部 POTRF/逆，trailing
CTA 读取历史因子并直接写当前 panel。`_leftlooking_cholesky`、
`_blocked32_direct_high_batch_cholesky` 和 `_diagonal_block_cholesky`
都是这一结构的不同实现。

### 2.1 为什么显式逆仍然出现

数学上 TRSM 比显式求逆稳定，但这里的逆只针对 32、64 或 128 的小块，
并驻留在寄存器、upper scratch 或紧邻 workspace 中。将

\[
X=B L_{00}^{-\mathsf T}
\]

改写为小块 GEMM 可以使用 tensor core，并让一个 owner 的逆被多个 trailing
tile 重用。生产代码用：

- 精确/递归 4、8、16、32、64 叶子；
- Newton 或 Neumann 型多项式逆；
- 只对敏感 diagonal/首叶使用更高精度；
- 最终统一清理临时写在上三角的 inverse scratch。

这里的关键不是“全矩阵求逆”，而是将很小的三角 solve 转换成吞吐更高、
依赖更短的局部矩阵乘。

## 3. 全局 Jacobi 型近似

### 3.1 初始化

`_jacobi_initialize_kernel` 使用

\[
L^{(0)}_{jj}=\sqrt{A_{jj}},
\qquad
L^{(0)}_{ij}=\frac{A_{ij}}{L^{(0)}_{jj}}\;(i>j).
\]

也可以先精确 factor 每个独立 diagonal tile，再用独立 TRSM 初始化
strict-lower tile。两者都牺牲跨 tile 因果关系，以换取全下三角并行。

### 3.2 一次迭代

对 \(i\ge j\)，定义当前 Gram

\[
G^{(t)}_{ij}=\sum_{k\le j}
L^{(t)}_{ik}L^{(t)}_{jk},
\qquad
R^{(t)}_{ij}=A_{ij}-G^{(t)}_{ij}.
\]

off-diagonal 更新是

\[
L^{(t+1)}_{ij}
=L^{(t)}_{ij}
+\alpha_{t,ij}\frac{R^{(t)}_{ij}}{L^{(t)}_{jj}},
\qquad i>j.
\]

diagonal 不能用同一线性式，代码使用保持正值的平方更新

\[
L^{(t+1)}_{jj}
=\sqrt{\max\left(
(L^{(t)}_{jj})^2+\alpha^{d}_{t,j}R^{(t)}_{jj},
\mathrm{tiny}
\right)}.
\]

这正是 `_jacobi_cholesky_iteration_kernel` 的数学。因为一次 wave 中所有
tile 只读旧状态并写新状态，整个下三角可以并行。

### 3.3 拟合步长不是随意常数

中大尺寸使用依赖 iteration、列位置和行列距离的步长：

\[
\alpha_{t,j}
=a_t+b_t x+c_t x(1-x)+d_t x(1-x)(2x-1),
\quad x=j/n,
\]

并为 diagonal 单独拟合一组系数。有些路径再加入

\[
\beta_t\bigl(L^{(t)}-L^{(t-1)}\bigr)
\]

的 momentum，或只对尾部 tile 做一次 sparse bridge。n=4096 当前路径
采用 5 个 packed-FP16 全 wave 和一个后部 hybrid-history bridge，具体
系数位于 `_late_packed_jacobi_sparse_tail10_bridge`。

拟合的本质是把有限的 Gram wave 预算分配给最容易成为最坏残差的列，
而不是追求渐近收敛。每减少一个全 wave，就删除一次 \(O(n^3)\) 工作和
一次全状态读写；因此它是大矩阵最有价值的算法优化之一。

### 3.4 已关闭的全局加速

- 元素级 Aitken/Anderson 或 secant momentum 不能消除公共标量误差模态；
  n=4096 在第八 wave 后反而从 scaled 25.60 退化到 26.72 以上。见
  [`notes_jacobi_aitken_math_gpu0.md`](../research/notes_jacobi_aitken_math_gpu0.md)。
- 全局三角 Neumann 预条件
  \((R-RN^\mathsf T+RN^\mathsf TN^\mathsf T)/\operatorname{diag}(L)\)
  每多一阶就多一个完整 MMA，改善却小于同成本的普通 wave。见
  [`notes_global_triangular_precondition_math_gpu0.md`](../research/notes_global_triangular_precondition_math_gpu0.md)。

## 4. Causal panel 近似

大矩阵低精度路径不执行精确 panel POTRF，而是对已完成历史做 Gram：

\[
H_{ij}^{(p)}
=\sum_{k<p}\widehat L_{ik}\widehat L_{jk},
\]

再构造当前 panel 的目标

\[
T_{ij}^{(p)}
=\frac{A_{ij}-w_{p,j}H_{ij}^{(p)}}{r_{p,j}},
\]

其中 \(r_{p,j}\) 是由 \(A_{jj}\) 和列位置曲线得到的近似 root，
\(w_{p,j}\) 是拟合的 history gain。当前 panel 内还可以使用距离修正

\[
1+\gamma_p\frac{i-j}{w_p}
\]

或额外一轮 local Gram 修正。

这种方法的三个重要性质是：

1. 只有已完成 panel 进入 history，因而能够按 panel 串行、panel 内大规模
   并行。
2. root curve 和 history gain 共同补偿“缺少精确局部 POTRF”与量化偏差；
   单独调 scale 往往无效。
3. 每个 panel 的误差会进入之后所有 history，所以单个 Schur update
   的量化 oracle 不能代表完整 factorization。

n=8192、16384 和 32768 的当前大矩阵路径都是这个模型的不同特化，FP4
细节见 [`03_fp4_research.md`](03_fp4_research.md)。

## 5. 多项式 factor 与 inverse

高 batch 的 n=512、1024、2048 路径更受 launch、owner 串行和小块 TRSM
限制。实现以 32 或 64 的 block 为单位，对 residual block 反复做近似
factor/inverse：

\[
X_{k+1}=X_k(2I-LX_k)
\]

或等价的有限阶 Neumann/Newton 多项式，并用少量 Gram refinement 修正
factor。优化点包括：

- diagonal 与 off-diagonal 使用不同 refinement 数；
- 第一叶保留高精度，后续 pivot 才使用 `rsqrt.approx` 加 Newton；
- 逆写入当前输出的 dead upper 区域，避免单独 scratch；
- panel owner 在发布 factor 的同时发布下一阶段依赖；
- final owner 允许 cleanup 与最后一个 factor 重叠。

这些近似只用于局部块，完整输出仍经过全矩阵 reconstruction gate。

## 6. 低秩和结构化输入

`custom_kernel` 不把所有输入都送入 dense 快路径。

### 6.1 输入族探测

前 32×32 block 的归一化相关性分数为

\[
c=\frac{1}{32\cdot31/2}
\sum_{i>j}
\frac{A_{ij}^2}{A_{ii}A_{jj}}.
\]

首尾 diagonal 比值编码动态范围；右上角为零则识别为结构化带状矩阵。
另一个 rank-32 certificate 检测

\[
A\approx D+UU^\mathsf T,
\]

其中 \(D\) 是已知 cond-2 damping 曲线。

### 6.2 低秩递推

对 \(A=D+UU^\mathsf T\)，实现先从 pivot rows 恢复 rank-32 因子，再维护
小矩阵状态。按行的生成器递推可写为

\[
v_i=S_i u_i,
\qquad
p_i=d_i+u_i^\mathsf T v_i,
\]

\[
g_i=\frac{v_i}{\sqrt{p_i}},
\qquad
S_{i+1}=S_i-\frac{v_iv_i^\mathsf T}{p_i}.
\]

最后通过 rank-32 dot 生成 strict-lower 因子，并写入 \(\sqrt{p_i}\)
作为 diagonal。大 n 时对 chunk 的 \(U^\mathsf D^{-1}U\) 做 prefix，
把串行状态限制在 32×32。

### 6.3 三对角结构

三对角 SPD Cholesky 只有

\[
L_{00}=\sqrt{A_{00}},
\quad
L_{i,i-1}=A_{i,i-1}/L_{i-1,i-1},
\]

\[
L_{ii}=\sqrt{A_{ii}-L_{i,i-1}^2}.
\]

代码把这类一维递推表示成 Möbius 变换并做 tile aggregate/scan，
避免调用通用 \(O(n^3)\) dense kernel。

## 7. 混合精度的数学预算

设内部状态量化为

\[
\widehat L=L+E.
\]

则 Gram 误差为

\[
\widehat L\widehat L^\mathsf T-LL^\mathsf T
=LE^\mathsf T+EL^\mathsf T+EE^\mathsf T.
\]

对 Cholesky 而言，危险的不只是元素级量化误差，而是相关的
\(LE^\mathsf T+EL^\mathsf T\) 在 principal/diagonal 附近累积。生产路径
因此采用以下策略：

- diagonal/root 保持 FP32；
- FP8/FP4 Gram 累加到 FP32 TMEM；
- principal column 使用精确值或显式 correction；
- 最近历史使用 E4M3/FP16，较老历史才使用 FP4；
- 最后一轮或尾部 tile 提升到 TF32x3/FP16；
- 量化之后的实际状态才是下一轮 recurrence 的权威状态，不能用理想 FP32
  状态验证后直接替换存储格式。

这也是 FP4 研究中“math oracle 通过、native state 失败”最常见的根因。

## 8. 数学优化的验收原则

一个数学候选只有同时满足以下条件才可能上线：

1. 使用外部官方 generator/checker，而不是只过本地便利测试；
2. 在多个 seed、cond 和相关输入族上有余量，不以 rounded 20.0 为目标；
3. 用真实存储舍入顺序复现，特别是 FP16/E4/FP4 state commit；
4. 完整递归路线通过，而不是只看单个 Schur update；
5. 算术减少能够转化为真实 kernel critical-path 改善；
6. CUDA Graph 重放中无跨调用残留、死锁或非确定性；
7. dispatch 不把 spectrum、lowrank、rowscale、tridiagonal 等输入错误送入
   dense 专用近似。
