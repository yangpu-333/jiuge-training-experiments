# 九格训练、微调与算子优化成果

九格 4B 在 BI-V150 上完成了四卡和八卡端到端对照。**四卡 TP2/PP2 CPT 吞吐提升 16.38%，耗时减少 14.08%；八卡 TP4/PP2 CPT 吞吐提升 16.73%，耗时减少 14.33%。** 两组均达到各自的均值和 95% 区间下界目标。LoRA 已测最大端到端吞吐提升为 **15.65%**，距离微调目标仍有差距。

## 九格 4B 端到端成绩

固定 BF16、S512、MBS1/GBS16、DP1、seed 1234，关闭激活重计算。每次 50 步、409,600 个处理 token，计时覆盖启动、加载、训练、完整 checkpoint、同步落盘和退出。每行使用同配置、同批次的 Megatron 适配 local 基线，采用原生 attention、九格 reference RMSNorm 和必要的模型语义适配。四卡使用 CoreX 4.4 和持久化网盘，八卡使用 CoreX 5.0 和容器本地盘。

| 卡数与布局 | 任务 | 基线 → 优化（秒） | 吞吐提升 | 耗时减少 | 目标达成 |
|---|---|---:|---:|---:|---|
| 四卡 TP2/PP2 | **CPT** | **403.86 → 347.01** | **16.38%** | **14.08%** | **均值、区间均达标** |
| 四卡 TP2/PP2 | LoRA | 361.55 → 334.43 | 8.11% | 7.50% | 六对均更快，未达标 |
| 八卡 TP2/PP4 | CPT | 269.03 → 233.09 | 15.42% | 13.36% | 均值达标 |
| 八卡 TP2/PP4 | LoRA | 177.02 → 153.07 | 15.65% | 13.53% | 未达标 |
| 八卡 TP4/PP2 | **CPT** | **315.00 → 269.86** | **16.73%** | **14.33%** | **均值、区间均达标** |
| 八卡 TP4/PP2 | LoRA | 248.14 → 221.81 | 11.87% | 10.61% | 未达标 |
| 八卡 TP8/PP1 | CPT | 448.50 → 413.27 | 8.52% | 7.85% | 未达标 |
| 八卡 TP8/PP1 | LoRA | 418.89 → 384.97 | 8.81% | 8.10% | 未达标 |

CPT 目标为吞吐至少提升 15%、耗时至少减少 12%，LoRA 为至少提升 17%、减少 15%。LoRA 八卡三种布局按表中顺序还需分别缩短 2.60、10.89、28.92 秒才能达到两项均值目标。八卡结果基于 84 次完整任务、14 项十步数值审计和 12 组原生保存恢复对照。50 步结果适用于已准备数据和编译缓存、一次完整保存的固定工作量。 [四卡 CPT 报告](WEEKLY_REPORT_20261110.md) · [四卡 LoRA 六对原始计时](results/optimization-history/20261106-e2e.json) · [八卡报告与区间](REPORT_20261116.md) · [八卡精确结果 CSV](results/20261116/stage2-all-layouts-e2e-summary.csv)

## 九格 4B 单项优化

下列收益采用各自同轮的直接对照，覆盖训练步、完整任务和局部保存阶段。组合的端到端收益见上表。

| 优化 | 已验证结果 | 证据 |
|---|---|---|
| RMSNorm 数值对齐与 Triton 归约 | 校正 BF16 舍入和梯度累加顺序，保留两条反向边。归约迁移阶段峰值 allocated 显存减少约 0.60 GiB（LoRA）和 0.95 GiB（CPT）。 | [归约迁移](TRITON_REDUCTIONS_20261031.md) · [性能与显存](PERFORMANCE_COMPARISON_20261031.md) |
| RMSNorm 前后向融合 | 四卡融合前向统计与输出、反向行归约与双梯度输出。相对未融合 Triton，LoRA/CPT 整步速度分别提升 **2.81% / 2.62%**。 | [融合与数值报告](FUSED_RMSNORM_20261031.md) |
| CPT RMSNorm 权重梯度 | 融合 FP32 梯度乘积，四卡 CPT 整步速度提升约 **0.80%**。 | [权重梯度报告](NORM_DW_20261101.md) |
| SwiGLU 前后向融合与初始化绑定 | 保留中间舍入与运算顺序，初始化时绑定融合实现。四卡增量筛选 LoRA/CPT 整步速度提升 **2.33% / 1.80%**，均四对更快。 | [增量原始计时](results/optimization-history/20261106-swiglu.json) · [融合源码及绑定](reproduction/20261110/tools/swiglu_fast_patch_20261106.py) |
| LoRA A/B 小矩阵乘的 C++ autograd | 减少主机及 autograd 调度，四卡 LoRA 整步速度提升 **2.47%**。 | [前后向实现与对照](LORA_CPP_AUTOGRAD_20261101.md) |
| LoRA A 与低秩 TP 路径合并 | 四卡 LoRA 整步速度再提升 **2.23%**，每 rank 约少 1,984 个 autograd 节点，沿用原 GEMM 和集合通信。 | [配对结果与 trace](LORA_TP_20261102.md) |
| CPT DP1 状态组装与 GPU 分块搬运 | 四卡 direct 组装版相对同期基线吞吐提升 **14.43%**（含原训练优化）；256 MiB 分块版相对 direct 再提升 **1.71%**，保存前组装从 9.91 秒降至 4.02 秒，完整任务再省 5.93 秒。 | [四卡三臂对照及恢复](WEEKLY_REPORT_20261110.md) · [分块实现](reproduction/20261110/tools/coalesced_state_20261109.py) |
| 限制 Inductor 编译池线程 | 八卡 TP2/PP4 完整组合设为单线程后，CPT/LoRA 端到端吞吐再提升 **4.45% / 4.01%**，主要节省启动和退出等待。 | [八卡三臂对照](REPORT_20261116.md) |

早期四卡整步组合相对适配 local 基线，LoRA/CPT 的同步训练步速度分别提升 **8.51% / 6.49%**。Profiler 定位了小算子占比、低秩 GEMM、TP 通信及发射开销。完整原生 RMSNorm 路径在两任务的短程数值检查未过线，端到端对照采用上文的适配基线。 [训练步时对照](local_spec_baseline_20261102/README.md) · [Profiler 归因](TRACE_DIAGNOSIS_20261031.md)

<details>
<summary>查看早期迁移、未推广试验及其结果</summary>

| 阶段 | 结果 |
|---|---|
| 四卡早期 CPT 完整任务 | 11 月 6 日吞吐 +5.70%、耗时减少 5.39%，后续发现该批部分优化器文件 CRC 异常。11 月 7 日 direct 候选吞吐 +13.74%、耗时减少 12.08%，最终精确恢复未通过。11 月 10 日重新完成保存、原生恢复及三臂测速。 [11 月 6 日计时](results/optimization-history/20261106-e2e.json) · [11 月 10 日审计](WEEKLY_REPORT_20261110.md) |
| 八卡 RMSNorm 单项复测 | TP2/PP4 CPT 完整任务吞吐 +2.01%、耗时减少 1.97%，4/6 对更快，95% 速度比区间跨过 1。 [历史数据](results/optimization-history/20261114-15-e2e.json) |
| 八卡完整组合迁移 | 11 月 15 日六组、36 对均加速。按 TP2/PP4、TP4/PP2、TP8/PP1 顺序，CPT 吞吐 +12.75% / +12.67% / +12.23%，LoRA +7.99% / +6.95% / +6.82%，当轮均未达目标。 [各布局计时](results/optimization-history/20261114-15-e2e.json) |
| CPT 批量保存、LoRA Triton epilogue | 11 月 15 日组合试验相对当前版，CPT 端到端吞吐 +0.68%，区间跨过 1；LoRA 耗时增加 1.34%。后续采用单独的编译池设置。 [三臂数据](results/optimization-history/20261114-15-e2e.json) |
| 其他算子与系统试验 | LoRA 独立 scale/add、B GEMM 后融合、CPT 权重梯度列归约合并、Graph 捕获、CPU 绑核、pinned 预分配与分块 writer 均未通过各自的性能或正确性筛选。 [scale/add 对照](SCALE_ADD_20261101.md) · [列归约对照](norm_dw_reduce_20261102/README.md) · [筛选记录](results/optimization-history/README.md) |

</details>

## 九格 7B 早期成果

| 环境与工作 | 已验证结果 |
|---|---|
| 双 A100 · CPU AdamW offload | 修复 FP32 主参数复制后丢失 pinned 属性的问题。TP2、BF16、S2048 下，CPT 平均步时 **6.581 → 3.592 秒**、SFT **6.563 → 3.413 秒**。三种子配对吞吐提升分别为 **84.4% / 92.9%**（几何平均），短程原生保存恢复和下一步对照通过。 [CPT 正式测量](https://github.com/yangpu-333/gpgpu-cake#appendix-cpt) · [SFT 正式测量](https://github.com/yangpu-333/gpgpu-cake#appendix-sft) |
| 双 BI-V150 · scale/mask/softmax | 独立前后向算子以 FP32 输出，S2048/S4096 的 BF16 输入加速 **4.16× / 4.66×**，FP32 输入加速 **2.90× / 3.16×**。保留原生 softmax 规约的 BF16 attention 接入另有 24 组逐元素对齐及真实 7B 三步数值与 SFT 检查，整模型恢复与测速仍待验收。 [独立算子基准](https://github.com/yangpu-333/gpgpu-cake#appendix-operator) · [真实 attention 接入](https://github.com/yangpu-333/gpgpu-cake#appendix-attention-integration) |

## 4B 下一轮通信候选

- **TP8 QKV 两卡聚合。** 九格 4B 的 4 个 KV 组各跨两个 rank。候选只在所属两卡聚合，单卡前向聚合结果从 3 MiB 减至 0.75 MiB。CPU 模拟中八个逻辑 rank 的 Q/K/V 输出及输入梯度逐字节一致。
- **固定形状输入广播。** S512/MBS1 下直接生成尺寸表，每微批广播从四次减至两次，CPU 模拟中的数据载荷一致。

两项候选已完成离线验证。实际 BI-V150 通信、整模型数值、保存恢复和端到端收益待测。 [离线结果与实现](results/optimization-history/README.md#11-月-18-日通信候选)

## 复现入口

```bash
git clone https://github.com/yangpu-333/jiuge-training-experiments.git
cd jiuge-training-experiments
python reproduction/20261116/verify.py --full
python scripts/check_links.py
```

CPU 可复算八卡统计、逐步标量和恢复指纹，核验归档及成员 SHA。GPU 重跑使用对应的 BI-V150/CoreX 环境、固定源码和上游输入，指南提供完整命令和校验值。 [四卡复现指南](REPRODUCE.md) · [八卡复现指南](REPRODUCE_20261116.md) · [八卡证据包及 SHA](results/20261116/PACKAGES.json) · [仓库资料索引](REPOSITORY_CONTENTS.md)
