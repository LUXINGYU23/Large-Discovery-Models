# Session 节点快照与分支

Pure Agent 和 Minibinder Research LDM 使用同一套不可变节点记录。分支保留来源运行，创建独立的 session ID、请求与新增预算。它不是撤销已经发生的实验。

## 创建与启动

通过 Hub 的 CLI 查询节点，并从送测前节点建立 CRO 分支：

```bash
python -m ldm_tts.hub --url "$HUB" session checkpoints --session pure-gpt62-astra-max-seed42
python -m ldm_tts.hub --url "$HUB" session fork \
  --session pure-gpt62-astra-max-seed42 \
  --checkpoint round-01-wet_frozen \
  --new-session pure-gpt62-astra-cro \
  --assay-backend wet
```

分支默认暂停，以上命令不送测。需要进入实验交接流程时，显式启动：

```bash
python -m ldm_tts.hub --url "$HUB" sessions resume pure-gpt62-astra-cro
```

也可以直接指定服务器上的运行目录，不依赖原进程存活：

```bash
python -m ldm_tts.session checkpoints --session /absolute/source/run
python -m ldm_tts.session fork --session /absolute/source/run \
  --checkpoint round-01-wet_frozen --new-session cro-branch \
  --out-dir /absolute/new/run --assay-backend wet
python -m ldm_tts.session run --session /absolute/new/run
```

直接文件命令创建的分支在显式运行时注册到原配置的 Hub。Hub 命令创建的分支会立即作为暂停的子 session 显示。HTTP 对应 `GET /api/v1/sessions/{id}/checkpoints` 和 `POST /api/v1/sessions/{id}/fork`。

## 节点含义

| 阶段 | 恢复行为 |
|---|---|
| `design_start` | 使用当时公开历史继续本轮设计 |
| `compute_advice` | LDM 已得到 GP 建议，由主 Agent 审阅 |
| `compute_ingested` | 计算反馈已入账，继续选择湿实验名单 |
| `wet_frozen` | 名单已冻结且尚未发单，直接复用名单 |
| `feedback_ingested` | 本轮反馈已入账，进入下一轮 |

Pure Agent 没有 GP 计算建议节点；其计算结果在 Agent turn 完成、作业结算后形成可恢复节点。LDM 节点 ID 包含决策 epoch，请使用查询返回的 ID。运行中的 session 可以从已完成节点分叉，不支持模型调用或未提交事务内部的任意时刻分叉。

## 继承边界

节点清单引用内容寻址的文件对象，只包含运行器显式登记的公开状态，不复制完整运行目录或 Hub／oracle 数据库。分支校验对象哈希，恢复该时刻的候选、名单、公开观测、Agent 原生对话与工作区。LDM 同时保留研究树、GP 参数、训练历史及确定性重拟合配置。

父节点之后的反馈、候选和研究记忆不会进入子 session。Agent 会话通过原生 Pi fork 创建新身份；不沿用旧 campaign 的初始化清单。节点前已完成的计算可以作为继承证据，物理结构缓存共享。继承成本在 lineage 单列；新调用独立记账。

`wet` 子 session 只将上清、纯化路由切换为 `manual.cro`，计算仍走 Hub。原模拟 session 的路由和数据库保持不变。回执使用既有 HTTP／CSV／JSON 流程。第一轮送测前分支不含模拟实验历史；较晚节点若继承模拟回执，Hub 明确标注“含模拟历史”。

旧运行没有完整节点时拒绝分叉，不能用最终目录猜测或还原历史。分支配置不自动改变算法、先验或成功阈值。修改算法属于新实验配置，不是节点恢复。

## GPT6.2-Astra Pure Agent

配置入口为 `config/minibinder/pure_astra62.yaml`。部署 profile 必须明确设置 `model=gpt-6.2-astra`、`thinking=max`、`optional_public_compute=true`、`active_time_budget=true`、`per_round_model_budget=false`。模型调用上限4,000，活跃预算86,400秒（等待回执不计入）；另有持久化24小时总运行保护，单 turn 3,600秒，bash 300秒，输出16,384 tokens，原 turn 加3次修复 turn，每个 turn 最多4次提交。启动前通过实际 Harness 检查参数与工具调用，不允许静默降级。

前三轮上清、后三轮纯化，各32条；达标参数10 nM。ipSAE由 Agent 自主调用，设计工具额度64，FreeBindCraft禁用。运行者使用真实结构计算与隐藏PRODIGY产生模拟回执；Agent技能不暴露隐藏评测后端。


## 本次部署与验收（2026-12-15）

- 服务器运行根目录：`/Aidata/shared/ldm/antibody-poc/runs/session-branch-20261215/`。
- 当前正式 session：`pure-deepseek-tools-seed42`；原 `pure-gpt62-astra-max-seed42` 已作废。Hub 本机监听地址 `http://127.0.0.1:52414/`。
- 本机 SSH 隧道入口：[Hub 看板](http://127.0.0.1:46152/)。隧道失效时运行：

```bash
ssh -N -T -p 10522 -L 127.0.0.1:46152:127.0.0.1:52414 zsgpu@120.133.37.228
```

实际 Harness 验收使用 `gpt-6.2-astra`、`thinking=max`，完成登记和提交，3次模型调用；原生对话分支后也完成了下一轮设计工具验收。上述验收没有创建真实 CRO 订单。真实 ipSAE、PRODIGY 上清回执和定量回执各验收一条成功。过程记录在运行根目录的 `preflight-result.json`、`fork-preflight-result.json`、`backend-preflight/results.json`。

正式会话六轮运行状态以 `hub-status.json` 为准；只有出现 `summary.json` 且已入库192条实验回执才算全部完成。节点快照在 `checkpoints/nodes/`，第一轮冻结后可查询 `round-01-wet_frozen`。本次未自动创建 CRO 分支。


验收数据已拉回 [本地验收目录](/F:/Research/LDM-data/pure-gpt62-astra-max-seed42/acceptance/)。节点与分支专项9项通过，包含 Pure／Research 六轮续跑、名单和请求隔离、CRO 分支保持待回填且导入不影响父会话。设计工具回归9项通过。Hub 回归中的两处旧会话注册兼容失败已修复并单独复测通过。

运行开始时 PXDesign 有4次环境失败：不同 Python 版本的 worker 继承了 BO 的 PyTorch 路径。后端启动已改为仅传项目源码路径，由各自虚拟环境提供原生依赖；原失败记录和消耗保留。该部署修正写入 `operator-changes.json`，不改变模型或实验反馈协议。部署源码逐文件哈希保存在 `deployment-code-hashes.json`。


### 运行顺序调整

按用户最新决定，`pure-gpt62-astra-max-seed42` 已停止并标记作废，从正式对比中排除，记录保留。先运行新的 `pure-deepseek-tools-seed42`，同为 Pure Agent，无 GP；使用既有 `deepseek-flash` profile、修复后的工具环境、相同六轮／10 nM 协议与额度。DeepSeek 完成端到端验收后，才再启动新的 GPT6.2-Astra 会话，不恢复或复用作废会话的实验历史。

对应配置为 `config/minibinder/pure_deepseek_tools.yaml`。PXDesign 修复后的一条真实设计也已验收成功，记录在服务器运行根目录的 `pxdesign-repair-check/`。


DeepSeek 第一轮冻结后，CRO 分支示例改用：

```bash
python -m ldm_tts.hub --url http://127.0.0.1:52414 session checkpoints   --session pure-deepseek-tools-seed42
python -m ldm_tts.hub --url http://127.0.0.1:52414 session fork   --session pure-deepseek-tools-seed42 --checkpoint round-01-wet_frozen   --new-session pure-deepseek-tools-cro --assay-backend wet
```

只有查询确实返回该冻结节点时才能执行分支命令。此示例仍默认创建暂停分支，不启动、不发单。


### DeepSeek 完成与 Astra 重启

`pure-deepseek-tools-seed42` 于 2026-12-15 13:40（北京时间）完成六轮，192 条回执均有效。上清三轮分别 19/32、29/32、26/32 阳性；纯化按 10 nM 计，分别 29/32、31/32、32/32 达标，共 92/96，纯化序列跨轮不重复。三批中位数均低于 3.16 nM 检测下限。以上为 PRODIGY 结构评分模拟回执，并非真实 CRO 实验。Agent 共 218 次模型调用、55 次 ipSAE 以及 64 个设计输出。

第一轮发单曾因 Hub 查询设计来源时访问缺失的 sequence 字段而暂停；已修复并通过 9 项测试，沿用原冻结名单恢复。第一轮 `round-01-wet_frozen` 节点现已存在，可用上述命令创建暂停 CRO 分支，本次未创建订单。

汇总与逐条回执：[public-results.json](/F:/Research/LDM-data/pure-deepseek-tools-seed42/public-results.json)、[public-receipts.csv](/F:/Research/LDM-data/pure-deepseek-tools-seed42/public-receipts.csv)。

随后启动全新 `pure-gpt62-astra-max-seed42-r2`，使用 `gpt-6.2-astra` / `thinking=max`，相同工具、预算及六轮协议。不继承 DeepSeek 或作废 Astra 的实验历史，仅共享物理计算缓存。


按用户随后指示，`pure-gpt62-astra-max-seed42-r2` 已停止并清理：自动启动配置、Hub 会话与请求记录及独立运行目录均已删除，未另行归档。DeepSeek 完整结果、其他对照和共享计算缓存保留。当前不再自动启动 Astra。

### 三构象最弱结合后端的 Pure DeepSeek

2026-12-15 启动独立会话 `pure-deepseek-boltz-prodigy-worst3-seed42`。Pure DeepSeek 自主设计、
调用公开 ipSAE 和提交六批实验，不使用 GP。沿用前三轮上清、后三轮纯化，每轮 32 条，
达标阈值 10 nM。隐藏后端改为三个 Boltz-2 构象分别运行 PRODIGY，取最大 Kd；
两个隐藏 worker 分别使用 GPU 0、1，设计工具使用 GPU 2、3，公开 ipSAE 使用 GPU 6。
本次从新历史开始，旧 DeepSeek 保留；两次实验 oracle 不同，不可直接作为算法优劣对照。

启动核对已确认真实模型调用、设计工具请求和 `round-01-design_start` 快照，后续每轮按相同
规则保存名单冻结节点。启动时尚无第一轮 `wet_frozen`，须查询节点实际存在后才能分支。
详细配置和代码包哈希见 [启动记录](F:/Research/LDM-data/boltz-worst-resource-probe/launch-record.json)。
Hub 仍使用本地隧道 [http://127.0.0.1:46152/](http://127.0.0.1:46152/)。

## GPT6.3 Astra max（2026-12-16）

新增配置 `config/minibinder/pure_astra63.yaml`，模型部署 profile 显式设
`model=gpt-6.3-astra`、`thinking=max`。H20 网关列出该模型；实际 Pure Harness
用 3 次模型调用完成 `register_candidates` 和 `submit_designs` 验收，并生成首轮冻结节点。
验收位于独立临时 Hub，未创建正式评分请求。

正式会话 `pure-gpt63-astra-max-weighted-seed42` 从空实验历史开始，沿用六轮各32条、
10 nM 达标目标、九个已验收设计工具、64条设计额度、100000次公开计算保护上限。
隐藏后端为 `mock.boltz_prodigy_weighted`，与已完成的 DeepSeek/LDM 加权对照一致。
模型额度4000次、单turn3600秒、bash300秒、输出上限16384 tokens，思考档位固定为max。

启动时初始参考文件误作为固定送测名单被校验拒绝；在零模型调用、零评分请求时修正。
参考序列通过 profile 提供，正式名单由 Agent 自主提交。修正前配置和失败记录保留在
会话根目录的 `startup-config-before-correction.json`、`startup-panel-validation.json`。
当前已进入第一轮研究，尚不能宣称六轮通过。部署及验收记录在
`/Aidata/shared/ldm/antibody-poc/runs/astra63-weighted-20261216/`。

## GPT6.3 Astra max LDM（2026-12-16）

新会话 `ldm-gpt63-astra-max-weighted-seed42` 使用统一
`config/minibinder/research_protein_tools.yaml`，运行时 profile 设置
`model=gpt-6.3-astra`、`thinking=max`。主会话和四个研究分支共用该模型配置。
与 `ldm-research-boltz-prodigy-weighted-seed42` 的已解析配置逐字段比较，
只改变 campaign ID 和 Agent profile 摘要；保留可学习 ICM、kmer_tk、四分支各128条、
整批局部搜索/剩余轮次 rollout、Agent 计算控制、B=5%与Q=5.5先验、10 nM阈值。
六轮各32条，评分为公开 ipSAE 和隐藏三构象加权 PRODIGY。

本次从空实验历史启动，共享物理缓存，不继承旧实验反馈。模型总额度4000次，
单turn3600秒、bash300秒、设计额度64；现有独立文献检索凭据保持不变，
不作为研究主/分支模型的凭据。部署、参数核对及日志目录为
`/Aidata/shared/ldm/antibody-poc/runs/ldm-astra63-weighted-20261216/`。
