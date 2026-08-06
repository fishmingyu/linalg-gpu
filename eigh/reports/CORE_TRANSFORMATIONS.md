# 核心数学变换地图

## 1. 一页结论

本项目真正使用过并得到正面证据的核心变换只有三族：

1. **通用对称 EVD**：缩放后用 Householder 把 dense symmetric matrix 化为 tridiagonal，使用 divide-and-conquer/Cuppen secular merge 求小问题，再通过 compact-WY 恢复特征向量。
2. **结构 specialist**：利用数值低秩、谱簇、对角或窄带结构，把一般 `O(n^3)` 问题变成更小的 range/projector/child problems。
3. **低秩广义 EVD**：利用 `M=I+CC^T` 的低秩形式构造 `M^{-1/2}`，把 `Hv=lambda Mv` whitening 成普通对称 EVD，不做 dense n96 POTRF。

FP16 shadow、TF32、half2、FP8、resident kernel、compact layout 和 graph 都不是新的数学分解；它们是表示、执行或调度层。这个区分是后续贡献归因的基础。

| 路线 | 数学变换 | 主要适用对象 | 当前证据 |
|---|---|---|---|
| Tridiagonal floor | `A -> T -> (S,Lambda) -> Q S` | 任意 dense symmetric | r1 mixed512/1024 的鲁棒 general floor |
| Spectral divide | matrix sign -> projectors -> child EVDs | dense、可稳定分裂的谱 | e3629 多个 dense/specialist 路线 |
| Range/low-rank | `A -> U(U^T A U)U^T` + null completion | PSD、rankdef、nearrank | e3629 structured specialists |
| Cluster projector | invariant projector + complement basis | repeated/clustered eigenspaces | H4 clustered512 specialist |
| Low-rank whitening | `M^{-1/2}=I+C B(C^TC)C^T` | `M=I+CC^T`, rank <= 32 | n64/n96 generalized solver |

## 2. 通用 symmetric EVD：dense 到 tridiagonal

对 FP32 symmetric input `A`，先按每个 matrix 的绝对最大值缩放：

\[
\widehat A=A/\alpha,\qquad \alpha=\max_{ij}|A_{ij}|.
\]

缩放不改变 eigenvectors，最终只需把 eigenvalues 乘回 `alpha`。它避免 FP16 shadow 和中间 recurrence 的幅值溢出。

Householder reflector 为

\[
H_k=I-\tau_k v_kv_k^T,
\]

连续相似变换得到

\[
T=Q_H^T\widehat A Q_H,\qquad Q_H=H_0H_1\cdots H_{n-2},
\]

其中 `T` 只有 diagonal `d` 与 off-diagonal `e`。这一步不近似改变 eigenproblem；它把 dense EVD 分成规则的 `O(n^3)` reduction、`O(n^2)` tridiagonal solve 和一次 eigenvector backtransform。

```mermaid
flowchart LR
    A[FP32 symmetric A] --> SC[per-matrix amax scale]
    SC --> HH[blocked Householder similarity]
    HH --> T[tridiagonal d/e]
    T --> DC[D&C / secular merge]
    DC --> TS[T = S Lambda S^T]
    TS --> WY[compact-WY apply Q_H S]
    WY --> NS[optional Newton-Schulz polar correction]
    NS --> OUT[FP32 Q and rescaled Lambda]
```

### 2.1 Tridiagonal divide-and-conquer / Cuppen

把 tridiagonal problem 在中点拆成两个 child problems 后，可以写成 diagonalized children 加一次 rank-one update：

\[
T = \operatorname{diag}(T_1,T_2)+\rho zz^T.
\]

若 children 已经 diagonalized，merge 的 eigenvalues 是 secular equation 的根：

\[
1+\rho\sum_i\frac{z_i^2}{d_i-\lambda}=0.
\]

接近零的 `z_i`、重复 poles 和已经分离的 roots 可以 deflate。求根后用 Cauchy-like weights 恢复 merge eigenvectors，再逐层向上组合。数学上的关键收益是：dense matrix 已经被 reduction 消去，D&C 只携带 `O(n^2)` 状态；kernel 的关键收益是 leaf、secular roots 和 merge vectors 可以按固定 `n` 烘焙。

### 2.2 Compact-WY backtransform

逐个回放 reflector 会产生长 launch/barrier chain。把一个 panel 的 reflectors 聚合成

\[
Q_p=I-V_p T_p V_p^T
\]

后，backtransform 变成 block matrix operations：

\[
X\leftarrow X-V_p\bigl(T_p(V_p^T X)\bigr).
\]

这与逐 reflector 数学等价，但更适合 GEMM/WMMA，并减少同步。FP16 carrier 只用于存储/乘法输入，accumulation 与最终输出保持 FP32。

### 2.3 Newton-Schulz 正交修正

低精度 backtransform 后可做一次 polar/Newton-Schulz step：

\[
Q\leftarrow \tfrac12 Q(3I-Q^TQ).
\]

它在 `Q^TQ` 已接近 `I` 时二次压低正交误差，但不能修复错误 eigenspace、NaN 或严重不收敛的 tridiagonal solve。因此 finite/residual certificate 仍然不可取消。

## 3. Spectral divide 与结构 specialist

对 shift `mu`，matrix sign 给出低/高谱 projector：

\[
P_-\approx\tfrac12(I-\operatorname{sign}(A-\mu I)),\qquad
P_+\approx\tfrac12(I+\operatorname{sign}(A-\mu I)).
\]

从 projectors 提取 orthonormal bases `Q_-`,`Q_+`，形成两个 projected children：

\[
A_-=Q_-^TAQ_-,\qquad A_+=Q_+^TAQ_+.
\]

分别求解 children 后回变换并拼接。这条路线把大 dense tensor-core operations 放在 root，并让 children 并行；但 split inertia、range quality、CQR 和 backtransform 都必须可靠。shift 错一个 eigenvalue 就可能让固定 child size 与真实 invariant subspace 不匹配。

```mermaid
flowchart TD
    A[A] --> SH[A - mu I]
    SH --> SG[polynomial / Newton matrix sign]
    SG --> PM[P- and P+]
    PM --> QR[range basis + CholeskyQR]
    QR --> CH[Q_i^T A Q_i]
    CH --> EV[child eigensolves]
    EV --> BT[Q_i times child vectors]
    BT --> SO[concatenate and sort]
```

结构 specialist 是同一思想的更强版本：

- **Rank-deficient / PSD**：只在 range basis `U` 内求 `U^TAU`，再构造 null-space complement；工作约为 `O(n^2r+r^3)`。
- **Near-rank**：保留弱小但非零的谱方向，并用 certificate 决定是否需要更大 range 或 repair。
- **Clustered/repeated**：checker 不要求簇内某一组特定 vectors，因此只需准确恢复 invariant projector 和任意正交 complement。
- **Diagonal/banded**：直接排序 diagonal，或先利用窄带结构降低 reduction 工作；一旦需要 dense backtransform，仍要计算完整 eigenvectors。

这些路线解释了为什么 e3629 在 dense512、dense2048 和 LAPACK-geometric1024 明显快于统一 r1 路线，也解释了为什么 mixed batch 会被复杂分类、packing、certificate 和 fallback 税拖慢。

## 4. `M=I+CC^T` 的低秩 generalized EVD whitening

目标问题为

\[
Hv=\lambda Mv,\qquad M=I+CC^T,\qquad r=\operatorname{rank}(C)\le 32.
\]

令

\[
G=C^TC,
\qquad
B(G)=\frac{(I+G)^{-1/2}-I}{G},
\]

其中零 eigenvalue 处使用连续极限。则 symmetric inverse square root 可以写成

\[
X=M^{-1/2}=I+C B(G)C^T.
\]

代码令 `D=C`、`E=CB(G)`，所以 `X=I+ED^T`；`D` 直接 alias input，只物化 `E`。whitened symmetric matrix 为

\[
\widetilde H=X^T H X=XHX.
\]

为了不物化多个 n-by-n temporaries，使用

\[
P=HE,\qquad S=E^TP,\qquad Z=P+\tfrac12DS,
\]

得到

\[
\widetilde H=H+ZD^T+DZ^T.
\]

然后求普通 symmetric EVD

\[
\widetilde Hq=\lambda q,
\]

并恢复 generalized eigenvectors：

\[
v=Xq=q+E(D^Tq).
\]

由 `XMX=I` 可得

\[
V^TMV=I,
\]

所以正确的正交性指标是 M-orthogonality，而不是 `V^TV=I`。

```mermaid
flowchart LR
    HC[H and C] --> G[G = C^T C]
    G --> BG[B(G) approx inverse-square-root response]
    BG --> E[E = C B(G)]
    E --> WH[Htilde = H + Z C^T + C Z^T]
    WH --> SE[small symmetric EVD]
    SE --> REC[V = Q + E C^T Q]
    REC --> GE[H V = M V Lambda]
```

热路径在观测到的 `spectrum(G) in [0,3]` 上用 degree-6 polynomial 和 Paterson-Stockmeyer schedule 逼近 `B(G)`；其他 rank bucket 使用 ordered rank-one compact recurrence。它只分解 r-by-r Gram response，不做通用 n96 POTRF。完整性能与 FP64 oracle 数字保存在 `research-history` 分支的 `eigh/reports/GENERALIZED_EIGH_LOWRANK.md`。

## 5. 精度变换与数学变换的边界

| 机制 | 属于哪一层 | 改变数学问题吗 | 主要风险 |
|---|---|---|---|
| amax prescale | 数值条件/表示 | 只按比例改变 eigenvalues | scale 恢复错误 |
| FP16 trailing shadow | 数据表示 | 理论上不改变 | accumulated reduction error、overflow |
| TF32/FP16 tensor cores | kernel precision | 近似同一 operation | subspace/orthogonality margin |
| half2 | load/store 和 SIMD 表示 | 不改变 | alignment/layout 错误 |
| FP8 matrix-sign steps | 近似迭代 | 改变迭代误差 | convergence basin 和 rotated seeds |
| compact-WY | 等价代数重排 | 不改变 | T convention/order 错误 |
| Newton-Schulz | 后处理变换 | 改善近似 Q | 只在近正交时有效 |
| graph/streams | 调度 | 不改变 | 资格、计时依赖和 race |

特别注意：`tensor.view(torch.float16)` 不是 FP32 到 FP16 的数值转换，而是位模式重解释。r2 的 n2048 路线把 generic kernel 产生的 FP32 `U/L` 直接这样解释，第一次 trailing update 后即产生 NaN。这是 layout/dtype 实现错误，不是上述数学路线本身的失败。

## 6. 各实现真正采用的路线

| 实现 | 主数学路线 | 正面资产 | 不可迁移部分 |
|---|---|---|---|
| e3629 upload | 多个 spectral/range/cluster specialists | dense512、dense2048、geometric1024 峰值 | mixed 控制面复杂、接近 1 MB |
| r1 | unified tridiagonal D&C + 少量 specialists | mixed512/1024 general floor、稳定 accuracy | graph/current-stream API 资格风险 |
| r2 | tridiagonal D&C + dedicated small kernels | n32/n176/n352 kernel 思路 | explicit streams、shape 免检、n2048 dtype bug |
| generalized candidate | low-rank symmetric whitening + n64/n96 EVD | 2,976 pencils 2.275 ms | degree-6 hot path依赖已验证 Gram spectrum |

## 7. 当前应迁移什么

1. 迁移 r1 的数学骨架：prescale、blocked Householder、native tridiagonal D&C、compact-WY 和一次 terminal NS。
2. 保留 e3629 已经证明有大倍数收益的结构 specialist，而不是让统一路线覆盖所有 easy cases。
3. 优先迁移 SYTRD 的 FP16 shadow、panel ownership、fused trailing update 和 tail finisher；它占串行新路线的 72%–79%。
4. 不迁移 r2 的 explicit streams、benchmark-shape 免检或位模式 half reinterpretation。
5. FP8 只保留为局部 matrix-sign iteration 资产；目前 projected Full13 收益约 0.035%，不是主路线。
6. 所有路线保留 device-side finite、residual 和结构 certificate；固定 shape 可以 specialization，不能取消数值不变量。

数学、kernel 与调度的量化贡献见 [`REFERENCE_R1_R2_REVIEW_20260716.md`](REFERENCE_R1_R2_REVIEW_20260716.md) 的 2.2 节。
