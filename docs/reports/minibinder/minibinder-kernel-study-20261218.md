# Minibinder 多会话公开观测上的跨通道模型与序列核对照

## 1. 研究目的与数据范围

本研究使用已有 C（ipSAE）、B（上清二元回执）、Q（纯化定量或检测界限）评估代理模型，不重新执行六轮实验，不生成新的结构评分请求。实验必须区分两个维度：跨通道模型决定 C/B/Q 如何共享信息，序列核决定两条序列之间的相似性。组合序列核可以用于独立 GP、ICM 或 LMC；LMC 本身不是一种序列核。

**修正说明（2026-12-18）：** 已完成的 117 次拟合属于 12 种 ICM 序列核配置与 1 种五分量 LMC 配置的初筛，不是完整的“跨通道模型 × 序列核”交叉实验。原报告将 LMC 与序列核混合排名，现撤回由此作出的模型类别优劣归因。原始数值保留，ICM 内部的序列核对照仍可解释，跨通道模型的完整对照尚未完成。

数据范围不限定为 Carbon。已读取当前 Hub 的全部已登记会话以及可找到的历史 Hub 数据库，并核对本地历史公开回执导出。完成和中止的会话均可贡献合规观测；运行状态本身不构成排除条件。历史报告导出缺少协议指纹的记录单独登记，不能直接补写一个指纹合并。

第一批严格同协议主数据集包含 **1,946 条不同序列、941 条 C、659 条 B、669 条 Q**，来源于 19 个会话。这里的 C/B/Q 数量是去重后的有效观测数，不是三个互斥序列集合。缓存复用、同一确定性回执的重复提交不增加样本量；相同序列的来源会话仍全部保留。质控失败不转为阴性。

以下七个完整会话轮流作为测试会话：

| 会话 | 方法类别 |
|---|---|
| `bo-portfolio-weighted-seed42` | 脚本 BO，C/B/Q portfolio |
| `ldm-gpt63-astra-max-overrideq32-weighted-seed42-r2` | Astra Research LDM，允许数据不足时覆盖名单 |
| `ldm-gpt63-astra-max-weighted-seed42` | Astra Research LDM |
| `ldm-research-boltz-prodigy-weighted-seed42` | DeepSeek Research LDM |
| `pure-deepseek-boltz-prodigy-weighted-seed42` | Pure DeepSeek |
| `pure-gemini4-carbon-high-astra-compact-weighted-seed42` | Pure Carbon，独立压缩模型 |
| `pure-gpt63-astra-max-weighted-seed42` | Pure Astra |

其他来源包括早期 Pure DeepSeek、脚本 GP、Astra 6.2、已中止的 Carbon 会话以及协议一致的接口核查。来源计数可能重叠，不能将各会话数量直接相加得到独立样本量。

### 1.1 评分协议分组

同一个靶点不意味着同一个响应函数。主组的 B/Q 来自加权多构象协议；早期单构象 PRODIGY、最弱构象 PRODIGY 分别保留为独立组。经指纹验证一致的公开 ipSAE 可以跨这些会话合并。不同 B/Q 协议不能在当前三输出模型里被混作同一通道。

历史 Hub 扫描另找到单构象公开请求 B=289、Q=289，以及最弱构象 B=61、Q=3，均为去重前请求数。本地早期五方法公开导出还包含完整六轮记录，已列入清单；没有完整协议元数据的记录暂不进入严格同协议主组。最弱构象 Q 太少，不能据此宣称稳定的核排名。

这些数据来自经过优化的候选，不能拿总体均值替代随机序列先验。本轮保持模型先验固定，避免将测试分布用于先验校准。

## 2. 两个实验维度

令 \(a,b\in\{C,B,Q\}\) 为通道，\(x,x'\) 为序列。跨通道模型可写为：

\[
\begin{aligned}
\text{独立 GP}:\quad &K_{ab}(x,x')=\mathbf1[a=b]k_{\theta_a}(x,x'),\\
\text{ICM}:\quad &K_{ab}(x,x')=B_{ab}k_\theta(x,x'),\\
\text{LMC}:\quad &K_{ab}(x,x')=\sum_{q=1}^{Q}(B_q)_{ab}k_{\theta_q}(x,x').
\end{aligned}
\]

独立 GP 分别拟合各通道，不通过共享超参数或变分后验传递观测信息。ICM 用一个通道协方差与一个序列核相乘。LMC 用多个分量的通道协方差与序列核乘积之和。序列核 \(k_\theta\) 可以是单核、可学习加权和或门控乘积；这些选择与是否采用 ICM/LMC 分开登记。

LMC 分量数 \(Q\) 不是反馈通道数，也不必等于序列表示的种类数。若所有分量使用完全相同的固定核，则 \(\sum_q B_qk=(\sum_q B_q)k\)，退化为 ICM。完整交叉实验必须事先写明各分量如何具有不同参数或尺度，不能把相同固定核重复几次当作有效的 LMC 对照。

### 2.1 已执行的配置及可比较范围

所有基础核均归一化为单位对角线，方差尺度由输出协方差负责。比较范围如下。

| 标识 | 跨通道模型 | 序列核或分量基底 |
|---|---|---|
| `kmer_icm` | ICM，Q=1 | 归一化 2/3-mer 联合特征内积 |
| `kmer_radial_icm` | ICM，Q=1 | 同一特征空间的 RBF |
| `gap_icm` | ICM，Q=1 | 现有有界间隔特征，作为旧实现对照 |
| `ssk05_icm` / `ssk09_icm` | ICM，Q=1 | BOSS 全间隔 SSK，阶数 1–3，gap decay 为 0.5/0.9 |
| `splitssk05_icm` / `splitssk09_icm` | ICM，Q=1 | 四段同位置 SSK 近似 |
| `hamming_icm` | ICM，Q=1 | 同长度位置 Hamming 指数核，跨长度相似性为零 |
| `protbert_icm` | ICM，Q=1 | 冻结 ProtBERT 残基均值表示 + RBF |
| `protbert_matern_icm` | ICM，Q=1 | 同一 ProtBERT 表示 + Matérn-5/2 |
| `mixture_icm` | ICM，Q=1 | 五种基础核的可学习非负加权和 |
| `product_icm` | ICM，Q=1 | 五种基础核的可学习门控乘积 |
| `mixture_lmc` | LMC，Q=5 | 五个不同基础核分别配一个可学习通道协方差；不是五个“组合核”分量 |

组合采用 k-mer、全 SSK（gap=0.5）、四段 SSK（gap=0.5）、Hamming 和 ProtBERT RBF。加权和为

\[
k_\Sigma(x,x')=\sum_j w_jk_j(x,x'),\quad w=\operatorname{softmax}(a).
\]

门控乘积为

\[
k_\Pi(x,x')=\prod_j[(1-g_j)+g_jk_j(x,x')],\quad g_j=\operatorname{sigmoid}(a_j).
\]

该构造利用正半定核对非负加和与乘积的封闭性。没有对任意核使用任意实数次幂，因为后者不能一般性保证正半定。组合权重反映当前模型拟合，不是独立、因果意义的特征重要性。

### 2.2 SSK 的文献与实现对应

SSK 参考 [BOSS 论文](https://proceedings.neurips.cc/paper_files/paper/2020/file/b19aa25ff58940d974234b48391b9549-Paper.pdf) 和 [官方实现，固定提交 f19eaf7](https://github.com/henrymoss/BOSS/blob/f19eaf7231ed007cce9e12fba0f7f936eb48cfdb/boss/code/kernels/string/np_string_kernel.py)。本实现计算阶数 1–3 的显式特征，计入所有间隔，没有有界 gap 截断。官方代码的权重约定为

\[
\phi_u(x)=\lambda_m^{|u|}\sum_{i:x_i=u}\lambda_g^{\operatorname{span}(i)-|u|}.
\]

这里 gap 指跳过的字符数；论文的 span 写法与代码参数约定不能直接混用。本轮固定 gap 外层网格，连续学习 match decay，各阶系数固定为 1。因而这不是完整复现 BOSS 所有阶数与超参数搜索，而是采用其核定义的明确子集。

四段近似参考 [BOSS SplitStringKernel](https://github.com/henrymoss/BOSS/blob/f19eaf7231ed007cce9e12fba0f7f936eb48cfdb/boss/code/GPy_wrappers/GPy_split_string_kernel.py)：前三段取整，余数放在最后一段，各段归一化后平均。为支持变长序列，段界按每条序列自身长度计算；这是显式适配，不依赖输入的第一行长度。已用官方代码生成的九组参数测试值及 match 梯度核对。

Hamming 本轮只是同长度位置对照，不能解释为已知同骨架对齐的 TK。无骨架证据时不生成骨架标签。

### 2.3 蛋白预训练表示

使用 `Rostlab/prot_bert`，revision `7a894481acdc12202f0a415dd567f6cfdb698908`，冻结编码器，对实际残基做均值池化。只缓存向量，不用响应标签微调。各训练划分的特征标准化与距离尺度初始化只使用该划分训练序列。旧缓存只有模型与 revision 一致时才复用。

## 3. 共同 GP 设置与测试协议

模型沿用 GPyTorch 变分多输出 GP 与混合似然。C 为高斯观测，B 为 probit Bernoulli，Q 在绝对 pKd 空间使用精确或删失似然。ICM 使用一个可学习的通道协方差；LMC 各分量使用独立的尺度–相关矩阵参数化。

本轮比较控制项：C 均值 0.5，B 边际先验 5%，Q 均值 5.5；初始 CQ/CB/BQ 相关性分别 0.25/0.15/0.7；C/Q 观测噪声标准差 0.2/0.25。初筛统一 Adam、学习率 0.035、200 步、每个有效通道至多 48 个诱导位置、拟合种子 42。保存每一步 ELBO loss、学习权重和相关矩阵。200 步属于等预算初筛，不能未经收敛核查便宣称找到了最佳核。

采用两类互补测试：

1. **留一会话测试**：七个会话分别留出；该会话涉及的任意序列，其所有通道观测均从训练中排除，即使其他会话重复提交过。测试指标仅统计被留出会话对应观测。其他会话可参与训练，不把 Carbon 永久排除在外。
2. **序列簇测试**：按归一化编辑距离、complete-linkage、阈值 0.1 聚类，整簇留出约 20%，使用种子 42 和 43。三个通道随序列共同划分，用于检验近邻之外的泛化。

另保留随机唯一序列划分入口作为插值诊断，但不与序列簇泛化混为一谈。当前主要测试是新序列预测；它不等同于“已经看到该序列 C/B 后补全 Q”的任务，后者需要单独的时间截断协议。

C 报告预测负对数似然、RMSE、Spearman 和区间覆盖；B 报告 Brier 与 log loss；Q 报告包含删失读数的预测负对数似然、精确读数上的 RMSE/Spearman、10 nM 达标 Brier 与 top-32 确认达标数。只读公开回执，检测界限不冒充精确值，隐藏 PRODIGY 原始答案不进入特征、训练或评价。

## 4. 执行状态与解释限制

2026-12-18 H20 CPU 初筛已完成：13 种具体配置 ×（7 个会话留出 + 2 个序列簇划分），共 **117 次拟合，全部成功**，总墙钟约 39 分钟。其中 ICM 内的序列核对照为 108 次拟合，五分量 LMC 附加配置为 9 次。使用 12 个 worker、每个 2 个 CPU 线程；本研究不占 GPU，不新增 Hub 评分请求，不修改线上实验。

### 4.1 固定 ICM 后比较序列核

七个留出会话等权平均的 ICM 初筛结果如下。Q NLL 包含检测界限；Brier 是概率预测误差，越低越好，不是命中率。下表不混入两个序列簇划分，也不混入 LMC。

| 核 | Q 预测 NLL ↓ | Q 达标 Brier ↓ | B 阳性 Brier ↓ |
|---|---:|---:|---:|
| k-mer + RBF | 2.036 | 0.287 | 0.230 |
| 门控乘积 ICM | 2.101 | 0.270 | 0.224 |
| 旧有界间隔特征 | 2.173 | 0.397 | 0.260 |
| k-mer 内积 | 2.255 | 0.420 | 0.280 |
| ProtBERT + Matérn | 2.456 | 0.288 | 0.216 |
| ProtBERT + RBF | 2.628 | 0.303 | 0.220 |
| 可学习加权和 ICM | 3.035 | 0.314 | 0.238 |
| 全 SSK，gap=0.5 | 3.153 | 0.340 | 0.234 |
| 四段 SSK，gap=0.9 | 3.297 | 0.384 | 0.262 |
| 四段 SSK，gap=0.5 | 3.298 | 0.389 | 0.259 |
| 全 SSK，gap=0.9 | 3.423 | 0.358 | 0.239 |
| Hamming | 4.116 | 0.536 | 0.287 |

**仅在本轮 ICM 配置内**：k-mer RBF 的 Q NLL 最低，门控乘积的 Q 达标 Brier 最低，ProtBERT + Matérn 的 B Brier 最低。此前仅三个会话完成时 ProtBERT 暂时领先的观察，不能替代全七个会话结果。各模型最后 50 步 loss 仍有下降，须继续检查训练预算和诱导点敏感性；本表是等预算初筛，不是已收敛的最终模型排名。

### 4.2 LMC 附加配置：只报告具体配置结果

| 跨通道模型 | 序列核配置 | Q 预测 NLL ↓ | Q 达标 Brier ↓ | B 阳性 Brier ↓ |
|---|---|---:|---:|---:|
| LMC，Q=5 | k-mer、全 SSK、四段 SSK、Hamming、ProtBERT RBF 各占一个分量 | 2.596 | 0.314 | 0.212 |

该配置的 B Brier 数值较低，但不能推导出“LMC 一般优于 ICM”或“LMC 是最佳序列核”。它与单核 ICM 的比较同时改变了跨通道结构和序列相似性配置。

与 `mixture_icm` 对照时，两者共享五种基础核，可以提出更窄的问题：将一个共同的 B 改为每种基础核各自的 B_q，这个具体放宽是否改善预测。但此时分量数、可学习参数量及拟合难度同时变化，仍不能替代固定序列核族、固定 LMC 分量设计的完整交叉对照。

### 4.3 修正后的交叉实验矩阵（643/648 成功，5 项补跑）

| 跨通道模型 ↓ / 序列核 → | k-mer | 全 SSK | 分段 SSK | Hamming | ProtBERT | 加权和 | 门控乘积 |
|---|---|---|---|---|---|---|---|
| 独立 C/B/Q GP | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 |
| 可学习 ICM | 重跑核对 | 重跑核对 | 重跑核对 | 重跑核对 | 重跑核对 | 重跑核对 | 重跑核对 |
| 共享 B 的双尺度 ICM | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 |
| LMC，Q=2 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 |
| 共享 B 的三尺度 ICM | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 |
| LMC，Q=3 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 | 已排入 |

表中列是核族，实际展开为第 2.1 节的 12 种 ICM 序列核配置，排除原来的异质五分量 `mixture_lmc`。每个配置均交叉六种跨通道设置，七个会话留出加两个序列簇划分，共 648 次正式拟合。所有 72 种模型/核组合先在真实公开数据上做 2 步接口验收；全部成功才自动开始 200 步正式初筛。短程验收不计入正式成绩。

本次已冻结分量规则。给定每列的基础核 \(k_\theta\)，双尺度使用 \(k_\theta,k_\theta^2\)，三尺度使用 \(k_\theta,k_\theta^2,k_\theta^4\)。这些是逐元素正整数幂，按 Schur 乘积性质保持正半定和单位对角。各分量共享同一组基础核参数；对组合核，组合权重也共享，避免 LMC 同时重新选择一套不同表示。整数幂负责区分相似尺度，通道协方差负责跨通道结构。

配对的多尺度 ICM 为 \(B\sum_q w_q k_\theta^{p_q}\)，其中 \(w\) 为可学习 softmax 权重；LMC 为 \(\sum_q B_q k_\theta^{p_q}\)。二者使用相同的幂次和基础核。ICM 初始权重为 \(1/Q\)，LMC 每分量初始尺度为 \(1/\sqrt Q\)，因此配对模型初始联合协方差完全一致。比较单尺度 ICM 与多尺度 ICM 检验尺度组合；比较同尺度 ICM 与 LMC 才检验允许各分量不同通道关系的效果。

独立 GP 每通道分别训练，使用独立的核参数、变分后验和优化器；不通过共享核超参数隐式传递辅助观测。三个通道的均值和边际方差与共享模型一致，但相关性按定义为零。诱导位置、划分及拟合种子保持一致，不把共享候选位置当成共享观测。

后续分析分别做两种配对：固定序列核配置比较跨通道模型，固定跨通道模型比较序列核。数据划分、均值和边际方差先验、似然、诱导点选择及随机种子保持一致；独立模型的通道相关性按定义为零。训练步数相同只表示等步数预算，还需报告参数量、耗时和收敛情况。只有补齐交叉结果后，才能分析二者交互，不能把选出的完整配置优势单独归给某个维度。

交叉批次使用 H20 的 32 个单线程 CPU worker。部署目录为 `/Aidata/shared/ldm/antibody-poc/deployments/kernel-factorial-20261218/`；共享只读特征文件，新的结果写在该目录 `data/factorial/results/`。旧 117 份结果和线上服务保持原样。新结果保存两个独立维度、幂次、种子、先验、数据哈希、拟合参数量、逐步损失、协方差及预测结果，配置摘要参与文件名，避免不同训练预算静默复用旧结果。

### 4.4 交叉初筛进展与同范围分数（2026-12-19）

主批次已结束，643/648 次成功，5 次达到单任务 3600 秒时限。超时均为三尺度加权和/乘积相关配置；不是返回了一个较差的分数。已仅针对这 5 项启动补跑，使用 5 个单线程 worker，时限改为 7200 秒；200 步、数据、种子、模型与核参数均不变。

完整矩阵、CSV 与机器可读摘要见[交叉分数](assets/kernel-factorial-20261219/scores.md)。当前表格全部使用相同的五个已完成留出会话：`session_00`（BO portfolio）、`session_01`（Astra LDM 覆盖变体）、`session_03`（DeepSeek LDM）、`session_05`（Pure Carbon）、`session_06`（Pure Astra）。`session_02` 与 `session_04` 对所有配置暂时一律排除，避免每个模型使用不同测试集。该统计不能与前文七会话初筛数值直接比较；补跑结束后需统一重算。

固定 k-mer RBF 后的跨通道模型比较：

| 跨通道模型 | Q 预测 NLL ↓ | Q 达标 Brier ↓ | B 阳性 Brier ↓ |
|---|---:|---:|---:|
| 独立 GP | 1.485 | 0.264 | 0.248 |
| ICM | 1.612 | 0.283 | 0.246 |
| 双尺度 ICM | 1.578 | 0.273 | 0.245 |
| LMC，Q=2 | 1.549 | 0.258 | 0.242 |
| 三尺度 ICM | 1.555 | 0.263 | 0.244 |
| LMC，Q=3 | 1.542 | 0.245 | 0.244 |

这些初筛显示指标间有差异：同一基础核下，独立 GP 的 Q NLL 更低，LMC3 的达标概率误差更低。多输出并非所有情况下都有收益；应进一步区分辅助观测的负迁移和有限拟合预算造成的差异。固定三尺度时，加权和核的 LMC3 Q NLL 为 2.205，低于配对三尺度 ICM 的 2.403，但仍未优于 k-mer RBF。不能把跨通道灵活性带来的局部收益表述成组合核普遍最佳。

此前较小数据集且单独预留 Carbon 的结果仅属探索性预检，已被本轮协议取代，不用于最终核选择。初筛后应检查 ELBO 收敛、增加拟合步数和诱导点的敏感性，并报告不同会话上的差异，不能只挑最有利的一次划分。

本轮数据仍只有一个靶点，且大部分来自同一个实验种子和主动优化过程。跨会话验证比训练误差更有解释力，但不能据此证明跨靶点泛化，也不能因组合核更复杂便预设它一定优于单核。

## 附录：复现与数据索引

- 入口：`tasks/minibinder/repro/diagnostics/kernel_benchmark.py`，阶段 `prepare → features → boss_features → evaluate`。
- 并发入口：`tasks/minibinder/repro/diagnostics/kernel_benchmark_workers.py`。
- 主数据：`F:/Research/LDM-data/kernel-study-all-sessions-v2-20261218/dataset.json`。
- 全部来源核查：`F:/Research/LDM-data/kernel-study-20261218/historical-hub-public.json`、`historical-public-inventory.json`、`all-public-snapshot.json`。
- 早期五方法公开导出：`F:/Research/LDM-data/minibinder-onestep-seed42-20261213/public-methods.json`，协议元数据不完整，单独保留。
- H20 运行目录：`/Aidata/shared/ldm/antibody-poc/deployments/kernel-study-all-sessions-v2-20261218/`。
- 结果：`data/results/steps200-<split>-<method>.json`；会话对应表 `data/split-sessions.json`；逐任务日志 `data/worker-logs/`。
- 修正后的双维度索引与重算统计：[factor-audit.json](assets/kernel-study-20261218/factor-audit.json)。该文件为 117 份原结果记录 SHA-256 与跨通道模型、序列核、分量数，不改写原始实验结果。新结果将直接保存 `experiment_factors` 字段。
- 代码验证：59 项模型、核、先验与划分测试通过。SSK 官方数值/梯度、组合核正半定、同序列跨通道泄漏及各完整会话轮流留出均有测试。
- 先前仅作分类修正时，核及实验元数据相关的 8 项测试通过；原始结果未被改写，未运行的交叉组合没有填入成绩。
- 后续交叉实验实现验收：71 项相关测试通过，覆盖配对 ICM/LMC 初始协方差一致、整数幂正半定及梯度、独立模型参数/数据隔离、六类模型的混合及删失似然。

示例命令：

```bash
python -m tasks.minibinder.repro.diagnostics.kernel_benchmark_workers \
  --output <data-directory> --workers 12 --threads 2 --steps 200 \
  --splits cluster_dev_42 cluster_dev_43 \
    session_00 session_01 session_02 session_03 session_04 session_05 session_06
```

完整交叉实验入口：

```bash
python -m tasks.minibinder.repro.diagnostics.kernel_benchmark_workers \
  --output <factorial-data-directory> --design factorial \
  --workers 32 --threads 1 --steps 200 --inducing 48 \
  --channel-models independent icm icm_ms2 lmc2 icm_ms3 lmc3 \
  --fit-seed 42 --hit-threshold-nm 10 \
  --splits cluster_dev_42 cluster_dev_43 \
    session_00 session_01 session_02 session_03 session_04 session_05 session_06
```

单个交叉单元也沿用统一入口，例如 `kernel_benchmark factorial --output <data> --split session_00 --channel-model lmc2 --sequence-kernels protbert_matern --steps 200 --threads 1`。原 `evaluate` 入口保留历史初筛复现。
