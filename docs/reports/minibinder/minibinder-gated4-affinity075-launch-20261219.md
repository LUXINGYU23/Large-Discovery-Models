# 四分量 ICM 与新亲和力协议：三组六轮对照启动记录

## 1. 实验范围与运行状态

本次启动三个全新 seed 42 会话。初始化均为同一份 64 条序列，无历史实验标签、
无旧 Agent 记忆；物理计算缓存可以共享。实验正在运行，本文不是完成后的成绩报告。

| 方法 | Session | 名单与计算决策 |
|---|---|---|
| Pure DeepSeek | `pure-deepseek-affinity075-seed42` | Agent 自主设计、计算及送测，无 GP |
| DeepSeek LDM | `ldm-deepseek-gated4-affinity075-seed42` | 启动调研、四分支各目标 128 条；GP 整批局部搜索与 rollout；Agent 审阅计算建议 |
| BO | `bo-gated4-affinity075-seed42` | 脚本离散扩池；C/B/Q rollout portfolio；C32 独立复核新增命中严格大于 0.1 才计算 |

两组 Agent 使用相同 `deepseek-flash` 配置：总调用上限 4,000、每 turn 3,600 秒、
原 turn 加三次修复 turn、bash 300 秒，九种已验收设计后端、设计额度 64。
FreeBindCraft 禁用。LDM 的 `research-wet-override-until-q=0`，不能替换 GP 名单。
每组计算保护上限 100,000，外层 supervisor 设 24 小时保护，不自动追加预算。

共享 Hub 地址为 `http://127.0.0.1:52414`（服务器本机），本机转发看板为
[LDM Hub](http://127.0.0.1:46151/)。三组在看板使用中文别名，独立验收会话默认隐藏。

## 2. 评分、先验与选点协议

靶点为已验收 IL-7Rα 构建体 `il7ra-7opb-public-benchmark-v1`。
第 1–3 轮上清、第 4–6 轮纯化，每轮 32 条；上清序列允许随后纯化，纯化跨轮去重。
纯化达标阈值为 10 nM，即潜在 pKd≥8。

正式低保真 C 为 ESMFold2＋PRODIGY 的 pKd。ipSAE 是独立结构置信度工具，
不进入 C、不用于噪声缩放。隐藏反馈使用三个 Boltz 构象的 PRODIGY pKd，
由最弱到最强加权 0.75／0.25／0；仍预测三个构象再排序，不减少成两个构象。
上清概率为 `min(1,10/Kd_nM)`；纯化保留 0.2 pKd 测量噪声及原检测界限。
隐藏原始分不向 Agent 或 GP 返回。

C/Q 先验均值均为 5.5；C 是未校准的保守假设。B 边际阳性率 5%，
单位潜变量方差下对应 probit 均值 −2.32617。相关矩阵按 C/B/Q 排序为

```text
1     0.15  0.25
0.15  1     0.70
0.25  0.70  1
```

无数据通道维持实际先验相关性与尺度，有有效观测后开放学习。
两组 GP 的 rollout 效用累计第 4–6 轮的纯化命中，比例分母是 96；
第六轮采用达标概率 top-32，无 fantasy。LDM 每轮最多一批 C32，0.1 仅是建议；
BO 达到门槛时可在回流后继续判断下一批。

## 3. 核与拟合

正式核为 `gated_kmer_splitssk_hamming_protbert`：归一化 2/3-mer、
四段 BOSS SSK（gap=0.5，学习 match decay）、同长度 Hamming 指数核、
冻结 ProtBERT＋RBF。每个门控初始 0.5，乘积为 `∏[(1-gᵢ)+gᵢkᵢ]`。
没有完整 SSK，没有使用骨架证据不成立的 TK 项。

ProtBERT 为 `Rostlab/prot_bert`，revision
`7a894481acdc12202f0a415dd567f6cfdb698908`，仅实际残基平均池化。
每次拟合固定表示变换；新序列只使用已固定的变换。

ICM 使用 GPyTorch 双精度混合似然变分推断，所有已观测序列／通道位置参与；
不压缩为 12 个序列位置，也不生成三通道笛卡尔积。C/Q 高斯噪声标准差固定 0.2，
B 为 probit Bernoulli，Q 支持删失。Adam 0.03，至少 200、最多 2,000 步；
每 50 步检查最佳 ELBO，连续三次相对改善低于 1e-5。拟合和名单决策分别限时 300 秒。
到上限不标记为收敛；有限最佳状态可以继续，非有限后验报错。

## 4. 验收与已知限制

- 在线核与离线同表示变换下的核矩阵一致，包括变长 Hamming、单位对角及梯度。
- 动态加入序列不改变已有核值，缓存复用不读取标签；全观测位置和缺通道先验检查通过。
- 原子名单、恢复、研究权限、二元／删失回填及隐藏权重的既有回归检查已执行。
- 独立真实验收返回 C=6.60206 pKd；结构复用、单独 ipSAE 不入 C、重复请求一致、B/Q 回填均通过。
  验收回执未加入三个正式会话的训练历史。
- 真实编码 64 条序列约 12.95 秒，峰值 CUDA 分配约 1.67 GiB。
  独立人工观测拟合 8 个位置约 20.98 秒，达到 2,000 步仍为 `max_steps`。
  这只是接线测速，不是完整六轮训练耗时或收敛保证。

启动后的审计发现旧记录字段的命名冲突：计算协议常量覆盖了纯化检测名，导致
启动摘要 `rollout_denominator` 显示为 0。实际 rollout 从 `ExperimentSettings.purified_slots`
读取 96，不使用该摘要字段；已增加修复与回归测试。部署版本保留原记录，不把
该显示错误解释成实际收益除以零。另一个旧摘要 `fit_steps=80` 未用于这次全观测拟合，
真正的上限为记录中的 `fit_max_steps=2000`；整理后的配置统一由 `bo-fit-steps=2000` 控制。
这些元数据修复没有改变本次会话的科学策略，运行部署与本地后续修复版本应区分。

旧核对比使用历史 ipSAE C 和旧隐藏权重；本次 C 和隐藏协议均改变，不能把新旧成绩差异
全归因于核。三个会话的计算量、设计工具使用量、token 及未收敛拟合需分别报告。

## 5. 溯源与后续产物

部署代码目录：`/Aidata/shared/ldm/antibody-poc/deployments/gated-four-launch-20261219`。
启动源文件清单 SHA256：`333781b42f4545936bbe68486aef6c0bb880bbb95050f970612d8abce616024b`。
没有为本次启动自动创建 Git 提交。

运行根目录：`/Aidata/shared/ldm/antibody-poc/runs/gated-four-affinity075-20261219`。
各会话保存 `run.yaml`、`frozen-launch.json`、`hub-routing.json`、日志和 checkpoint。
新路由固定为 11，旧会话固定为此前路由版本；没有修改旧评分结果。

`monitor.py` 每 30 秒只读取公开 Hub 回执，更新 `progress.json` 与 `progress.png`，
记录各轮阳性率、纯化逐点值和检测界限、可确定的中位数区间、10/30/100/300/1000 nM
达标数、计算和工具请求、调用数及基础序列多样性。只有三个进程都结束才停止汇总。
在最终数据齐备前，不报告方法排名；token、完整序列距离分析和最终报告仍需据实际产物汇总。

### BO 批量核广播修复

BO 完成首批 32 条 C 并入账后，在带观测后验的批量搜索中退出。分段 SSK 的归一化
分母没有将搜索 batch 轴与四个片段轴分开：16 组查询与无 batch 的观测位置交叉计算时，
触发 16 与 4 的维度冲突。修复仅补齐归一化项的 batch 广播轴，不改变核公式或参数。

新增回归覆盖批量与逐条核计算一致、双向交叉协方差、多 batch 轴、对角线、有限梯度，
以及已拟合全观测 GP 的批量后验与逐条后验一致。本地核与运行恢复相关 13 项测试通过；
云端原版本上排除仅针对本地元数据修复的测试后，12 项通过。

BO 从原 32 条 C 检查点恢复，使用独立代码目录
`/Aidata/shared/ldm/antibody-poc/deployments/gated-four-bo-broadcast-fix-20261219`。
运行目录中的 `broadcast-repair.json` 保存原进程、配置和检查点哈希、修复文件哈希；
`broadcast-repair-tests.log` 保存云端验收。沿用原 24 小时保护起点和已用预算。
Pure、LDM 和 Hub 的部署未随此次 BO 修复改动。

恢复后已通过此前失败的选点阶段：第二批 C32 复核预计新增命中为 0.28 条，大于 0.1
门槛，决策耗时 117.46 秒，32 条请求已提交。截至本次核对第二批已回 12 条，累计
44 条计算回执入账，仍处于第 1 轮计算阶段。运行配置哈希与修复前一致。

### LDM 同步设计版重新启动

按用户要求，停止并删除 `ldm-deepseek-gated4-affinity075-seed42`。取消其 17 条排队请求，
等待最后一条运行中评分结束后，删除独立运行目录及其 128 条 Hub 请求记录、会话登记。
保留 Pure、BO、共享 Hub、模型和结构缓存；这次清理没有另行归档旧 LDM。

新会话为 `ldm-deepseek-gated4-affinity075-sync-seed42`，看板别名
`LDM DeepSeek | 4-kernel ICM | sync`。从相同初始化、空观测和空 Agent 记忆开始，
显式设置 `protein-design-mode=sync`，名单覆盖仍为 0。设计工具等待整批完成后返回，
中断后查询同一请求；未完成的设计阻止候选提交。Hub 内部仍可排队并发。
`async` 接口保留，由同一个启动参数选择，不修改已有 Pure 或 BO 会话。

新部署目录为 `/Aidata/shared/ldm/antibody-poc/deployments/gated-four-sync-20261219`，
源文件清单 SHA256 为 `9ecef90a6430077f3f250567b03827d68ad8aa818cb6514f944d38275d80e5ae`。
已包含此前 BO 的分段 SSK batch 广播修复，正式启动前云端 77 项回归通过。
新运行保存 `frozen-launch.json`、`protein-design-interface.json`，主会话和研究分支的
工具配置与公开上下文均核对为 `sync`。独立 24 小时保护重新计时；评分路由仍固定为 11。

首次启动核对：已进入第 1 轮研究扩池并发起设计请求，尚未冻结湿实验名单；
7 次设计工具请求包含 36 个候选作业，6 个运行、30 个排队。此计数是启动时快照，
不能视为已完成设计或正式 C 计算。监控脚本已切换到新 LDM，会继续汇总 Pure、BO
和新同步 LDM 的公开回执。
