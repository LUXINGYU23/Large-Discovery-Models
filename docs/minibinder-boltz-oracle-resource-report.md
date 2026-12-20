# Boltz-2／PRODIGY 隐藏评分资源与并发验收

日期：2026-12-15。范围：真实结构评分小试；未启动新的 DeepSeek 六轮实验。

## 评分协议

靶点沿用 `il7ra-7opb-public-benchmark-v1`，196 aa。使用原初始化中的前三条候选，
长度分别为 75、65、77 aa。每条候选独立生成三份 Boltz-2 复合物结构，种子为
19、43、101，3 次 recycling、200 次 diffusion steps、每种子 1 个样本。
两条链显式使用空 MSA，无模板，不复用设计工具给出的姿势。

安装版本为 Boltz 2.2.1、PyTorch 2.7.1+cu126，使用 Boltz-2 confidence checkpoint。
结构的 A/B 链逐残基核对后，以 PRODIGY 2.5.1、25°C 分别计算 Kd。
三个结果全部有效才聚合，取 **最大 Kd，即最弱结合构象**。
原始结构和分数保存于私有目录；HTTP 回执不包含原始 Kd、ΔG 或构象明细。

## 实测结果

通过独立 Hub 的正式实验 HTTP 接口发单，配置 `oracle_workers=2`，GPU 池为 `[0,1]`。
原 ipSAE 服务仍在 GPU 6；没有调整其他用户的 GPU 任务。

| 测试 | 评分数量 | 墙钟时间 | GPU 采样峰值 | 结果 |
|---|---:|---:|---|---|
| 单条冷缓存 | 1 条 × 3 构象 | 156.3 秒 | GPU 0：4022 MiB（3.93 GiB） | 成功 |
| 两条并发冷缓存 | 2 条 × 3 构象 | 128.3 秒，共计 | GPU 0：3922 MiB；GPU 1：3930 MiB | 均成功 |
| 同序列转纯化检测 | 3 条 | 6.0 秒，共计 | 两卡恢复到约 1 MiB | 复用隐藏分，无新增预测 |
| Hub 重启后重提 | 1 条 | 4.0 秒 | 两卡约 1 MiB | 复用缓存 |

两条并发请求不只是同时标记为 RUNNING：逐秒监控中，有 19 个采样时点两张卡同时
占用超过 1 GiB。全部阶段结束后，共有 **9 次结构预测、9 次 PRODIGY、3 份聚合结果**，
没有因跨检测项目和重启增加计算次数。7 条测试请求全部成功，试验 Hub 和评分子进程均已退出。

每份构象含进程启动与模型加载约 **40.9–57.3 秒**，PRODIGY 每份约 **0.39–0.60 秒**。
单个 Boltz 进程采样到的主机 RSS 峰值约 **4.91 GiB**。进程使用 2 个 OpenMP/MKL 线程；
`ps` 记录的是进程生命周期平均 CPU 使用率，不作为严格的瞬时 CPU 峰值。

本轮采样约每秒一次，因此显存为观测峰值，并非 CUDA 分配器记录的瞬时最大值。
并发阶段还受益于已热的系统文件缓存；两组序列也不同，不能据此宣称精确的并行加速比。

## 调度结论

已确认 Router 可以并发执行这类隐藏评估。当前可复用配置为 **2 个评分 worker、每卡 1 个**，
每个 worker 串行完成同一序列的三个构象。私有评分此前强制串行的限制现已参数化，
并通过调度锁防止同时提交突破名额。

按本次小样本吞吐估算，32 条全新候选的隐藏评分约需 **34–42 分钟**，192 条约需
**3.4–4.2 小时**；这是两卡配置的粗略外推，不包括 Agent 设计、公开 ipSAE、其他排队及失败重试。
序列长度、预测协议和系统负载变化后应重新测量。

当前每个构象都重新启动 Boltz 进程，加载开销明显。后续可测试常驻加载或同卡多进程，
但本次没有验证同卡多个 Boltz worker，不应仅以 96 GiB 除以约 4 GiB 推断安全并发数。
资源小试成功也不等于新 oracle 已证明具有足够区分力；本轮没有校准或修改分数分布。

## 实现、测试和数据溯源

- 新后端：`tasks/minibinder/boltz_prodigy_oracle.py`；旧 `mock.prodigy` 保留。
- Hub 启动参数：`--oracle-workers`，默认 1；Python：`running(..., oracle_workers=2)`。
- 路由、profile 与命令说明见 [Hub 文档](ldm-hub.md#boltz-多构象隐藏评分与并发)。
- 小试入口：`python -m tasks.minibinder.repro.benchmarks.boltz_oracle_resources`。
- 单元和回归检查覆盖最大 Kd、失败构象重试、成功阶段缓存、回执隔离、并发名额以及既有 Hub／PRODIGY 行为。
- 服务端记录：`/Aidata/shared/ldm/antibody-poc/runs/boltz-worst-resources-20261215/`。
- 本地原始记录：[资源汇总](F:/Research/LDM-data/boltz-worst-resource-probe/resource-summary.json)、[HTTP 回执](F:/Research/LDM-data/boltz-worst-resource-probe/results.json)、[逐秒资源记录](F:/Research/LDM-data/boltz-worst-resource-probe/resources.jsonl)。

![GPU 显存时间曲线](F:/Research/LDM-data/boltz-worst-resource-probe/gpu-memory.png)

## 加权版本验收与首轮分支（2026-12-15）

本次新增 `mock.boltz_prodigy_weighted`。三个构象按最弱到最强排列，在 pKd 上
以 0.6、0.3、0.1 加权，得到统一的 B/Q 潜在亲和力。上清检出概率采用
`min(1, 10 / Kd_nm)`；纯化仍使用标准差 0.2 的 pKd 噪声和原检测量程。
原最弱构象版本和单构象版本均保留。加权规则没有改变三构象预测的资源需求。

H20 共通过 36 项测试（另两项无关自适应序列测试未运行）。Windows 本地通过 19 项，
其中 Pure Agent 六轮恢复测试依赖 Unix socket，改在 H20 运行并通过。
独立临时 Hub 使用真实结构缓存分别完成一条 B 和一条 Q 回执及重复提交验证，
没有增加结构计算。临时 Hub 已退出，不加入正式对比页。

旧会话 `pure-deepseek-boltz-prodigy-worst3-seed42` 已协作停止，已提交任务全部结束。
其数据、Checkpoint 和结构缓存保留。从 `round-01-wet_frozen` 创建
`pure-deepseek-boltz-prodigy-weighted-seed42`，沿用原首轮 32 条名单，继承节点前
2 条公开计算及 115 次模型调用的状态/成本记录，没有继承任何旧 B/Q 回执。
新会话恢复后的调用独立记账，保持六轮各 32 条及 10 nM 达标阈值。

| 首轮同一 32 条 | 原最弱构象＋log-window | 加权 pKd＋inverse-Kd |
| --- | ---: | ---: |
| 预期阳性数 | 1.0000 | 1.1803 |
| 固定随机抽样后的阳性数 | 1 | 1 |

新规则对这一批的放宽幅度有限，不能由公式改变直接推断后续命中率一定改善。
32 条全部已回流，验证请求 ID 为子会话独立 ID，没有使用父会话回执缓存；
逐条标签与新规则重算一致。首轮结构和 PRODIGY 新增执行量均为零。
截至该验收记录，新会话已进入第 2 轮 DeepSeek 研究，尚未完成全部六轮。

- 新部署：`/Aidata/shared/ldm/antibody-poc/runs/boltz-weighted-deepseek-20261215/`。
- `tests.log`：测试结果；`interface-acceptance.json`：HTTP 接口验收。
- `first32-comparison-private.json`：评测端逐条比较，不能作为 Agent 输入。
- `round1-verification.json`：首轮名单、反馈、隔离及新请求核对。
- 看板：[LDM Hub](http://127.0.0.1:46152/)，搜索新会话 ID。
