# Minibinder assay contract and sequence models

[Session 节点快照与 CRO 分支操作](../../docs/session-branching.md)：Pure Agent 与 Research LDM 共用。

## 决策编码与时间保护

四分量正式配置使用 `--encoder-device hub`。同机运行器向 Hub 的 `encoder` 资源池
申请 GPU，和设计／评分作业统一排队；没有设备时等待，不静默改用 CPU。
显式 `cpu` 或 `cuda:<设备>` 仍可用于隔离离线验收。Hub 模式释放 GPU 后才归还租约；
进程被硬超时终止时，Hub 按 PID 和启动时间回收，避免 PID 复用导致误释放。
表征缓存仅包含冻结编码器产物，不含评分或实验标签。

`--bo-decision-timeout` 包含子进程启动、候选搜索与编码、联合后验、组批和 rollout。
portfolio 在推演前回传基准名单，超时可返回已有基准，并记录未知收益与超时阶段；
若连基准都未生成则暂停报错。不会在超时后重新做无时间限制的扩池。
日志分别记录 `search_s`、`posterior_s`、`batch_s`、`rollout_s` 和编码统计。

## 序列长度参与搜索

正式离散搜索使用反馈契约定义的完整合法域（当前40–100 aa），不再配置40/60/80/100等长度档位。
全局提案先在所有合法整数长度上均匀采样；局部邻域做1–2次替换、插入或删除。
每次搜索仍为64条全局提案、最多192条局部提案；扩展长度范围不会扩大评估预算。
含插入或删除的提案不继承亲本的位置对齐信息，避免将移位残基当作已有骨架对齐。

`--bo-search-lengths` 已退役，显式传入时报告错误。内部长度集合由任务契约推导，
供在线选点、前瞻代表集和离线诊断共同使用。运行记录保存
`sequence_search_domain.version=task-domain-substitution-insertion-deletion-v1`。
旧长度网格实验保留原部署与结果；新算法不能在旧会话中途无标记切换。
这解除长度搜索限制，但累计命中目标本身不要求家族或长度多样性，仍可能集中到高收益邻域。

## 运行级纯化达标目标

`--bo-hit-kd-nm` 是 GP 和 Pure Agent 共用的运行参数，单位 nM，关系为 `Kd <= 参数值`。
标准 runner 用 `--set args.bo-hit-kd-nm=10`。当前四份 BO/LDM 配置及 `pure_agent.yaml`
显式设置 10 nM（pKd≥8）；需要复现历史实验时显式传100（pKd≥7）。解析器的100默认值
仅为历史兼容，正式运行清单必须写出该参数，不能靠默认值推断目标。

该参数统一影响末轮达标概率、one-step推荐价值、rollout各轮累计命中，以及主Agent和研究
分支读取的公开实验目标。第4–5轮固定UCB不直接使用达标阈值。Pure Agent直接读取同一目标，
不引入GP。参数写入会话配置；修改目标必须新建session，不能接续原阈值下的历史。
上清检出窗口、定量检测量程和观测标准化属于独立协议，不随目标阈值改变。

公开回执报告用 `--hit-kd-nm 10`，并输出 `confirmed_hits` 与 `hit_kd_nm`。
历史100 nM导出仍提供 `confirmed_le100`；10 nM导出不使用这个旧字段。
方法对照报告保留 100 nM 历史运行，并单独比较 10 nM 组。


## 一步多保真 Research 对照

`config/minibinder/research_one_step.yaml` 通过统一 runner 启动。
使用 `--bo-acquisition-horizon=one_step`、`--compute-stop-rule=agent`：
DeepSeek 决定是否计算，GP 选择具体名单。该组合拒绝额外的计算收益阈值，
不执行剩余轮次 rollout，不向 Agent 提供自动执行建议。

C 与 B 的采集目标是：取得当前整批反馈后，重新推荐一批未纯化序列，
该名单的预期达标数相对观测前增加多少。C 使用高斯条件化，B 使用 probit
矩匹配。目标名单大小取下一轮纯化配额（本实验为 32），不是三轮的 96。
该一步目标与旧 `mfkg` 的最佳单条预测亲和力目标不同。
Q4–5 按 UCB 每四条做均值 fantasy；Q6 按达标概率 top-32，无 fantasy。

名单搜索保留 16 组共同假想反馈、最多 32 份名单、独立 100 组复核及 60 秒保护。
超时返回已复核结果，否则返回原名单并标记性能回退。计算是否执行始终由 Agent 决定。
一步采集值和抽样误差只保存在宿主的 selection 记录；Agent 只读取公开观测、
名单及预测摘要。实际预算、回执和恢复仍由 runtime 管理。

```powershell
python -m ldm_tts.cli.runner config/minibinder/research_one_step.yaml `
  --set args.hub-url=http://127.0.0.1:46151 `
  --set args.target-construct=<项目靶点配置ID> `
  --set args.agent-profile=<DeepSeek研究配置绝对路径> `
  --set args.candidates=<共享初始化JSON绝对路径> `
  --set args.features=<序列特征JSON绝对路径> `
  --set args.out-dir=<新会话绝对路径>
```

离线同池比较可在同一入口加 `args.bo-diagnostic=one_step`，使用
`args.backend=mock`、`args.research-driver=fixture` 和 `args.rollout-snapshot`
指定公开快照列表，不传 Hub。每份快照包含绝对 pKd 的公开 `history`、
`sequences`、`features`、`round`，以及冻结的 `candidates`。两种方法拟合同一模型后，
在同一候选池比较；收益目标不同，报告名单重合度及各自目标，不直接相减两种收益。

## 查看已结束的实验

Hub 可按服务器数据库路径只读链接历史 session，不需要重新启动原 Agent 或 BO 进程：

```bash
ldm-hub --url http://127.0.0.1:46151 sources link historical \
  --db /absolute/path/to/hub.sqlite3 --session session-id --state completed
```

随后在看板「对比分析」勾选 `historical::session-id` 与当前实验。同一协议的上清标签和纯化回执可同图比较。省略 `--session` 链接全库；`sources list/show/unlink` 管理来源。`--state` 是操作者对历史终态的明确声明，源库已保存终态时可省略。详见 [Hub 历史数据库操作与 H20 验收](../../docs/ldm-hub.md#用-cli-链接历史数据库)。

## 方法与接口组织（2026-12-11）

所有正式方法仍由 `scripts/run_ldm_tts.py` → `ldm_task/procedure.py` 进入。
`bo/config.py` 集中注册参数、默认值与组合校验，`bo/registry.py` 声明保留方法和退役选项。
**portfolio 不自动替代 C32 默认策略**，计算名单、湿实验名单和停止规则可以分别配置。

| 分组 | 内容与依赖 |
|---|---|
| `bo/modeling/` | GPyTorch 变分 ICM/LMC、混合似然、Schur 协方差、核、冻结 ProtBERT、后验与回执解析；不导入策略或运行器 |
| `bo/search/` | 离散多起点局部搜索、湿实验启发式及 fantasy；不调用评分服务 |
| `bo/policies/` | MF-KG/MF-MES、C32、C/B/Q portfolio、前瞻条件化与停止判断；不持有 Hub 客户端 |
| `bo/runtime/` | 模型更新、六轮执行、持久化名单、Hub 发单与回执核对 |
| `simulation/` | 共用合成反馈、候选与 mock Agent；不是正式方法实现目录 |
| `repro/diagnostics/` | 公开快照离线验收；从统一入口显式分派 |
| `repro/benchmarks/`、`repro/reports/` | 实验编排、评分核对、图表与报告 |
| `repro/legacy/`、`repro/synthetic_mf/` | 历史 Laplace、固定池、单条 rollout、合成消融；正式模块不得反向依赖它们 |

```mermaid
flowchart LR
    Runner[标准 runner / 参数校验] --> Runtime[运行器：冻结名单、发单、恢复]
    Runtime --> Policy[策略：MF-KG / MF-MES / C32 / portfolio]
    Policy --> Search[离散搜索与组批]
    Policy --> Model[GP、核、后验条件化]
    Search --> Model
    Runtime --> Hub[共享 Hub：计算与实验回执]
    Diagnostic[离线诊断] --> Policy
```

`bo/contracts.py` 定义 `DecisionContext`、`BatchProposal`、`DecisionResult`：上下文只含公开历史、冻结后验、轮次、候选范围、去重状态和种子；名单记录策略与 fantasy；结果记录是否执行、收益、误差和诊断。portfolio 的运行边界使用这些对象，落盘时保持原 JSON 字段与版本号，不改变历史请求 ID。

`bo/channels.py` 固定 C/B/Q 的编号为 0/1/2。正式 BO 的 Q 始终是绝对 `pKd=-log10(Kd/M)`，100 nM 对应 7。旧 Laplace `Datum` 的中心化表示为 `pKd-7`，只在 `bo/modeling/observations.py` 的明确转换边界使用，不能直接写入正式训练历史。

## 正式方法与配置

| 方法 | 配置 / 参数 | 说明 |
|---|---|---|
| MF-KG | `config/minibinder/mfkg.yaml` | `compute-stop-rule=mf_ratio`，单次计算与定量参照收益按成本比较 |
| MF-MES | `config/minibinder/mfmes.yaml` | 最优定量值的信息收益；数值加密及 midpoint/optimistic/pessimistic 回退 |
| 原 C32 | `config/minibinder/rollout_batch.yaml` | `remaining_rounds_batch`，单份 MF-KG C32，湿实验 heuristic |
| 名单 portfolio | `config/minibinder/rollout_portfolio.yaml` | C 与湿实验名单分别设为 `rollout_portfolio`；独立复核，末轮概率 top-32 |
| 零／固定计算 | MF-KG 配置加 `compute-policy=zero` 或 `fixed` | 固定计算量由 `fixed-per-round` 指定；湿实验仍按外部计划 |
| Pure Agent | `--llm-agent=pure` 或 Hub `llm-pure` | Agent 自行调用工具和提交名单；共享工具、准入、预算与回执 |
| 外部实验 | `config/minibinder/mock.yaml` / 外部候选名单 | 保留 HTTP 回填、导入、看板与实验协议 |

保留可学习 ICM（1 分量）和 LMC（2/3 分量），以及 `kmer`、`kmer_tk`、`subsequence`、`protbert_rbf`、`protbert_matern52`。
`kmer_tk` 的全局项为归一化 2/3-mer；只有明确同骨架对齐的候选才增加 TK 局部项。没有映射时使用全局项，不从同长度推断同骨架。
GP 拟合仍用原 GPyTorch 变分 ELBO/Adam；离散采集搜索使用 `discrete_local`，最多 64 条全局及 192 条局部提案。重构没有改变拟合优化器。

```bash
# 只检查配置；不评分。
python scripts/run_ldm_tts.py config/minibinder/mfkg.yaml \
  --set args.backend=mock --set args.dry-run=true

# 已安装 Hub 的真实结构评分；使用新的 session ID 和绝对输出目录。
python scripts/run_ldm_tts.py config/minibinder/rollout_portfolio.yaml \
  --set "args.hub-url=$HUB_URL" --set "args.target-construct=$TARGET" \
  --set "args.candidates=$PANEL_FILE" --set "args.campaign-id=$SESSION_ID" \
  --set "args.out-dir=$RUN_DIR"
```

初始名单为 JSON 数组，含 `candidate_id`、`sequence`，可选 `round`（默认 1）。TK 的 `features` 文件提供 `scaffold_id`、`alignment`。Hub 负责结构预测、缓存和评分队列；算法只收到公开 ipSAE 和实验回执。隐藏 PRODIGY 原始值不进入策略。未做公开计算的候选仍可送实验，需在服务端开启按需结构预测。

成本比由 `compute-cost` 与 `quantitative-cost` 指定，MF 收益比门槛为 `mf-ratio-threshold`。C32 的 `batch-gain-threshold-hits=0.1` 是**整批计算预计增加的纯化命中条数**，不是比例或 MF 收益比。两个单位不能互换。具体策略和日志见下文。

C32 与 portfolio 在发单前保存整批名单，恢复时核对每个已有请求和回执，完成会话不会重新发单。MF-KG/MF-MES 单次门控运行器仍保留原来的进度记录方式，尚不支持任意中断的自动重放；不要把其旧目录当新会话启动。Hub 可只读链接已完成数据库，不要求原进程存活。

## 退役迁移表

| 旧选择 | 当前处理 |
|---|---|
| `compute-acquisition=local/mes/pes` | 在线明确拒绝。旧局部互信息与分箱熵仅用于 `repro/synthetic_mf` 离线复现；正式请显式选择 `mfkg/mfmes` |
| `compute-stop-rule=next_batch/remaining_rounds` | 单条在线 rollout 退役；历史离线诊断仍可用，在线整批用 `remaining_rounds_batch` |
| `bo-search=panel` | 在线退役；旧有限池实现位于 `repro/legacy/panel_bo.py` |
| `bo-acquisition-optimizer=relaxed_lbfgs` | 删除在线连续松弛实现；精确旧版本在 `f6cc5b35`，正式用离散搜索 |
| `--model-config`、`--fast-acquisition`、`mock-agent/llm-agent=ldm` | 旧 Laplace/Agent+GP 在线入口退役；模型及离线 selector 留在 `repro/legacy` |
| Hub `mock-ldm`、`llm-ldm` | 不再提供新建或恢复运行；已完成历史仍可读取和对比。Pure Agent 保留 |
| `sequence_bo.yaml`、`rollout.yaml`、`model_mock.yaml` | 删除失效在线配置；旧命令请检出 `f6cc5b35`，不会自动换算法 |

历史结果不重新标记成新方法。portfolio 的已完成实验代码保存在本次第一笔提交 `f6cc5b35`，报告见 [portfolio 结果](../../docs/reports/minibinder/minibinder-portfolio-rollout-report.md)。此前方法的精确旧入口与配置也可从该提交复现；本分支的历史目录用于保留模型/数值诊断，不保留旧在线服务兼容层。


## Research Loop：主 Agent、研究分支和 GP（2026-12-12）

配置为 `config/minibinder/research.yaml`，由标准 runner 启动。首轮前主会话完成一次
`target_review`。随后每轮主会话先提出研究方向，四个分支扩池。候选冻结后，GP 给出
计算建议，主会话在 `compute_review` 决定执行或跳过。第六轮也有这个机会。
每轮最多执行一批计算。回执返回后基于同一池更新湿实验名单，跳过时直接从该池选点。
再次扩池不重置已使用的计算机会。新运行使用 `research-agent-gp-batches-v2`，旧记录可查，
不能直接用新版续跑 v1 的中途状态。
`+0.1` 是整批预计新增纯化命中条数的建议，不是主 Agent 的硬门控。实验轮次与预算仍由宿主控制。
湿实验名单由 GP 冻结，主 Agent 可以要求重新扩池，不能提交替换序列绕过选点。

| 参数 | 作用 |
|---|---|
| `bo-candidate-source=scripted/research` | 脚本扩池或持续研究主会话＋四个 snapshot fork 分支 |
| `bo-batch-optimizer=portfolio/local_search` | 启发式完整名单，或增加 1/4 条替换的多起点局部搜索 |
| `bo-compute-controller=policy/agent` | policy 按收益门槛执行；agent 将收益作为建议并记录自己的决定 |
| `research-driver=pi/fixture` | 真正 Harness 或显式的离线验收 fixture；fixture 仅允许 mock 后端 |
| `research-candidates-per-branch=128` | 每支目标数；四支合并、校验、去重，默认本次池为 512 条 |

`agent` 控制要求 research 候选来源；不会复活旧的 `llm-agent=ldm` Laplace 路径。
原 C32、脚本 portfolio、MF-KG/MF-MES 和 Pure Agent 配置保持独立。

候选每次冻结，训练序列索引、研究候选与前瞻代表集在 `DecisionContext` 中分别保存。
首版以当次研究候选作为共同代表集；历史始终全部用于拟合，不因候选退出当前池而丢失观测。
候选不足以完成后续轮次时要求补充，不能解释成“计算收益为零”。上清与纯化可复用同一序列，
同检测项目内去重。没有明确结构证据时，不赋予同骨架或对齐标签。

名单搜索最多四代、每代八个邻居，总共最多 32 份不同名单（含初始名单）。
16 组共同后验样本用于搜索，独立 100 组用于一次复核；失败后不再改挑第二名。
`mean_gain_hits` 是被复核名单相对参照的增益；`selected_gain_hits` 是最终采用名单的增益，
湿实验复核失败、保留原名单时后者为 0。末轮直接取达标概率 top-32，无 fantasy。
候选编码、后验构造和选点在 60 秒子进程期限内；超时优先返回已保存的原名单，
无复核时标记 `time_protection_unconfirmed`、收益为空。计算建议不可用时显示
`timeout`、`insufficient_budget`、`insufficient_candidates` 或 `unconfirmed`，
仅允许跳过。实际计算失败计入 `compute_results.failed`，缺失分不参与拟合。
若湿实验连合法基准名单都未能构造，显式失败并保留状态。非法数值与协方差错误仍报错。

### Agent 可见信息和工具

专用 skill 为 `resources/harness/skills/minibinder-research/SKILL.md`。配置使用 `skill_dirs`
及目录哈希，角色指令要求读取正文。Agent 接收正常实验口径：检测项目、已回测量、检测界限、
质量状态；**skill、提示词和公开回执均不透露模拟来源、隐藏打分器或检测模型**。
宿主日志和报告保留真实后端来源，不把模拟结果对用户报告成真实湿实验。

主会话用 `submit_research_action` 提交以下决定。工具和提示只展示当前阶段的比较对象。

| 阶段 | 可选动作 | 返回信息 |
|---|---|---|
| 启动调研 | `submit_target_review` | 文献事实、已有数据各附来源 URL，假设单列 |
| 每轮计划 | `prepare_pool` | 给研究分支的方向，尚无计算建议 |
| 计算建议 | `execute_compute` / `skip_compute` | `compute_advice.compute_gain_hits` 比较追加一批计算与直接送测 |
| 湿实验名单 | `accept_wet` / `research_wet` | `wet_recommendation.challenger_gain_hits` 比较备选与原湿实验名单，末轮直接推荐 |

同一提交协议也承载 `research_brief`，由适配层交给 ResearchCoordinator；协议和主会话指令哈希
跨阶段保持固定，宿主按阶段校验允许的动作，避免持久会话初始化身份发生变化。
这是分阶段工具协议：提交动作即结束当前 turn，宿主持久化动作后执行，完成后用新证据续接同一主会话。
`get_public_observations`、`get_gp_recommendation`、`get_research_status` 均为只读工具。
分支用 `submit_candidates` 提交 `candidates.json`；每条含 sequence、parent_sequence、
hypothesis_id、modification、evidence、artifact_refs，碰撞退回原分支修改。
分支没有 Hub 评分工具。guest 仅挂载公开工作区、skill 和只读工具，不挂载 oracle 或项目运行目录。

沿用已有 Pi provider profile 的连接、guest 和预算字段，额外显式提供：

```json
{
  "research_task": {
    "target": "团队确认的靶点名称",
    "accession": "公开数据库编号，可省略",
    "target_sequence": "团队提供的序列",
    "construct": "团队提供的构建体说明",
    "description": "构建体、序列、实验条件和设计要求；仅包含给研究者的任务信息"
  }
}
```

旧 profile 的 task_description 可能暴露后端实现，因此不自动复制到 research_task。
API 凭据继续由原 credential 配置读取，不写入任务描述。
128 条带元数据的候选文件可能超过短响应限制。profile 可设置 `max_output_tokens`，并用
`research_tool_budgets` 指定正整数 `read`／`write`／`bash` 上限（例如各 48）。

首次启动时从宿主环境读取 Pi 检索专用的 `DEEPSEEK_API_KEY`，仅主会话启动调研阶段
可用 `web_search`（4 次）和 `web_fetch`（8 次）。检索只用公开名称或编号。
未提供编号时标记 `not provided`。未配置检索凭据时标记 `unavailable`，
与检索后未找到资料的 `no_sources` 分开。检索开关在新会话首次初始化时固定。
摘要保存在 `research-progress.json` 的 `target_review`，后续分支继承，恢复时复用。
外部资料不写入 GP 观测，缺失引用的事实或数据须修正后再提交。

分支应分块写入或用简短脚本构造其设计，提交前检查保存的 JSON 恰好包含 128 条合法、不同序列。
单轮校验耗尽后，仅为被拒绝的分支默认开启最多三次补提 turn；成功分支重放已提交记录。
补提 ID、历史游标和输入固定，恢复不会重复生成成功分支，也不放宽数量或去重要求。

```bash
# 在线准备完成后才执行；需要实际 profile、Hub 和任务输入。
python scripts/run_ldm_tts.py config/minibinder/research.yaml \
  --set "args.agent-profile=$PROFILE" --set "args.hub-url=$HUB_URL" \
  --set "args.target-construct=$TARGET" --set "args.candidates=$PANEL_FILE" \
  --set "args.out-dir=$RUN_DIR" --set "args.campaign-id=$SESSION_ID"

# 本地完整协议验收：使用真正 GP/名单优化器，研究者和反馈明确为 fixture/mock。
python scripts/run_ldm_tts.py config/minibinder/research.yaml \
  --set args.backend=mock --set args.research-driver=fixture \
  --set args.compute-ceiling=64 --set args.bo-fit-steps=40 \
  --set "args.out-dir=$ABSOLUTE_TEST_DIR"
```

`research-progress.json` 保存阶段、模型版本、候选版本、已冻结名单和请求 ID；
`research-decisions/` 保存公开输入、主决策、候选和完整 GP 诊断。请求先整批持久化再提交，
结果逐条入账，恢复读取已提交动作和名单，已完成会话不重新发单。
同一公开快照比较使用 `--bo-diagnostic research --rollout-snapshot ...`，禁止 Hub 与网络调用。
验收范围和结果见 [Research Loop 验收记录](../../docs/reports/minibinder/minibinder-research-loop-report.md)。

### 数据不足时允许主 Agent 覆盖湿实验名单（可选）

在已有 research 启动命令上增加一个参数即可启用：

```bash
python -m ldm_tts.cli.runner config/minibinder/research.yaml --set args.research-wet-override-until-q=32
```

实际运行仍需提供上文的 profile、Hub、靶点及独立运行目录。直接任务入口对应
`--research-wet-override-until-q 32`；`research_one_step.yaml` 同样适用。
默认 `0` 表示关闭。正整数同时启用权限并指定门槛，不需要另一个开关。
仅支持 research 候选源、Agent 计算控制的 sequence BO；参数不能用于 Pure Agent 或脚本 BO。

每次 `wet_review` 按当时已入账的有效 Q 回执计数。少于门槛时，主 Agent 可接受
GP 名单、要求重新研究，或用 `override_wet` 提交自己的完整湿实验名单。
合法单侧／双侧检测界限计入有效 Q；失败、待回和同一回执的重复入账不计。
达到 32 条（含恰好 32）后关闭覆盖；若首轮纯化有失败，下一轮可能仍允许覆盖。
B、C 的数量不触发此权限，计算名单始终由 GP 产生。

`get_gp_recommendation` 提供当次 `wet_override` 权限和 `model_evidence`：

- C/B/Q 的有效、失败及独立序列数，B 阳性／阴性数，Q 精确／单侧界限／区间数。
- 原 GP 名单逐条预测，以及只读 `candidate_table.path` 指向的全候选 JSON 文件。
  文件包含候选 ID、序列、本检测项目是否可选、已有公开测量及各通道预测。
  文件发布到 `/workspace/.ldm-resources/model-evidence/<sha256>.json`，通过既有
  guest 只读资源挂载访问。只复制当次引用且哈希校验通过的公开表，不挂载整个运行目录。
  旧回执中的外层容器路径在实时工具响应中转换，冻结决策和对话记录不重写。
- 预测均值、方差和标准差均为正式拟合后、fantasy 前的潜变量统计量。
  C 单位为 ipSAE，B 为 probit 潜变量并另外提供边际阳性概率，Q 为绝对 pKd，
  另提供运行阈值下的达标概率及换算的 Kd **中位数**（nM），不是 Kd 均值。
- 先验通道均值、当前相关矩阵、尺度、可学习通道和仍固定先验的项。
  数据少与模型方差小都不是预测可靠性的保证，Agent 应结合已回实验记录判断。

真实沙箱证据接线验收（Linux、已安装 sidecar 和 guest 缓存）：

```bash
python -m tasks.minibinder.repro.diagnostics.guest_evidence_smoke \
  --profile /path/to/research-profile.json \
  --out /path/to/new/guest-evidence-acceptance
```

验收使用512条数字测试记录，调用真实沙箱的注册 `read`／`write`／`bash` 工具，
检查完整文件哈希、禁止修改及两次沙箱启动后的读取。不会调用模型或评估服务；
profile只用于选择镜像和缓存，凭据不复制进验收目录或沙箱。

覆盖动作必须提供非空理由、当前候选版本／模型版本，以及恰好等于本轮配额的
`candidate_ids`（当前协议为 32 条）。只可选本次冻结池内的合法候选；检测项目内去重，
允许 B→Q 复用。新序列应先请求 `research_wet`，不能直接绕过候选校验。
校验逐条报告错误位置、原因和修复提示；不会因 GP 不赞同 Agent 的判断而否决合法覆盖。

提交字段示意（ID 列表须补齐本轮配额）：

```json
{
  "action": "override_wet",
  "reason": "定量数据尚不足，优先选择已有上清证据支持的候选。",
  "candidate_version": "从 wet_override 原样读取",
  "model_version": 8,
  "candidate_ids": ["从只读候选表选取的 ID"]
}
```

`research-decisions/` 保存候选预测表及摘要哈希；决策记录同时保留原 GP 名单、最终名单、
增删序列、理由、权限计数和模型版本。名单在发单前持久化，恢复沿用已冻结动作。
门槛写入 experiment settings 和运行身份，不能在原 session 恢复时改变；新变体使用新目录。
此参数不影响已部署的当前 Astra 会话，也不会自行启动新实验。

## LDM Hub 操作

The independent [LDM Hub](../../docs/ldm-hub.md) is the current live dashboard and
evaluation router. Start it outside the repository, then connect runners with
`--hub-url`, or create sessions from its UI/CLI. Computation and assay requests
share the experiment API. Hub supports arbitrary batch sizes, optional shared
measurements, and platform-controlled mock providers. The six-round/32-slot
examples below are reproducible legacy presets, not platform limits.

The research harness can call `predict_complex` (ESMFold2),
`predict_affinity` (PRODIGY), and `simulate_binding` (formal ipSAE scoring)
through the same Hub. The first two return auxiliary evidence. The formal score
enters the model snapshot. See [tool routing and deployment](../../docs/ldm-hub.md#工具请求-api).

The task connects a candidate panel to the shared asynchronous LDM controller and Experiment Service. The default schedule uses three rounds of qualitative supernatant assays followed by three rounds of quantitative purified-sample affinity assays, with 32 distinct sequences per round. A sequence can have any integer length from 40 to 100 and use any of the 20 standard amino acids. The construct identifies the assay under a fixed task. The model takes the sequence as its design variable. Structural and novelty checks are upstream panel responsibilities.

## 1. Start the service and issue requests

Run these examples from the repository root on H20 with Python 3.12 and the shared runner dependencies. The automatic dry run uses a deterministic mock oracle.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$PWD/runs/minibinder-dry"
```

For mock HTTP receipts, set the same absolute `RUN_DIR`, `CAMPAIGN_ID` and `MINIBINDER_TOKEN` in the service and runner shells. Use a fresh directory for a new campaign. Start the service in one shell.

```bash
export RUN_DIR=/Aidata/shared/ldm/antibody-poc/runs/minibinder-manual-mock
export CAMPAIGN_ID=minibinder-wp01
python3 -m tasks.minibinder serve --run-dir "$RUN_DIR" --backend mock
```

Start the runner in the other shell after the service writes `endpoints.json`.

```bash
python3 scripts/run_ldm_tts.py config/minibinder/mock.yaml \
  --set "args.out-dir=$RUN_DIR" --set "args.campaign-id=$CAMPAIGN_ID" \
  --set args.backend=mock --set args.embedded=false \
  --set args.wait-seconds=null
```

Both service listeners bind to loopback. On restart the service reuses the stored ports by default. Resume an interrupted campaign with the same arguments and run directory. For a real lab panel, set the backend to `wet` in both commands and supply the runner with an explicit `args.target-construct` and `args.candidates` JSON path. Export `MINIBINDER_TOKEN` in both shells. The candidate file is an array of objects containing `sequence`, `round` and an optional `candidate_id`.

## 2. List requests and submit one receipt

Once the runner issues requests, fetch the pending list for the active round. Match the lab report to the `sample_id` in that list. The Experiment Service can show `RUNNING` while waiting for a lab result.

```bash
LAB_URL=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["lab_url"])' "$RUN_DIR/endpoints.json")
ROUND=1
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  "$LAB_URL/v1/lab-requests?campaign_id=$CAMPAIGN_ID&round=$ROUND"
```

Save one receipt object as `receipt.json` and submit it. The examples below use mock IDs. Set both IDs to the values returned for your pending sample and use that sample's assay.

```bash
curl --fail-with-body -sS -H "Authorization: Bearer $MINIBINDER_TOKEN" \
  -H 'Content-Type: application/json' --data-binary @receipt.json \
  "$LAB_URL/v1/lab-results"
```

### Complete JSON receipts

The examples show a valid supernatant negative, an exact affinity, an affinity bound, and a QC failure, in that order. Use one object for `curl`. Save the array as `receipts.json` for batch import. Submit each receipt once its sample has been issued.

```json
[
  {
    "experiment_id": "minibinder-wp01.d000002.s0",
    "sample_id": "minibinder-wp01.d000002.s0",
    "assay": "supernatant_binding",
    "outcome": "valid",
    "measurement": {"binding_detected": false},
    "report_ref": "reports/round-01.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000098.s0",
    "sample_id": "minibinder-wp01.d000098.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "eq"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000128.s0",
    "sample_id": "minibinder-wp01.d000128.s0",
    "assay": "purified_affinity",
    "outcome": "valid",
    "measurement": {"kd": {"value": 12.4, "unit": "nM", "relation": "gt"}},
    "report_ref": "reports/round-04.pdf"
  },
  {
    "experiment_id": "minibinder-wp01.d000097.s0",
    "sample_id": "minibinder-wp01.d000097.s0",
    "assay": "purified_affinity",
    "outcome": "qc_failed",
    "reason": "Reference control outside the accepted range",
    "report_ref": "reports/round-04.pdf"
  }
]
```

The third example means `K_D > 12.4 nM`. The supported bound operators are `lt`, `le`, `gt` and `ge`. A two-sided interval uses `{"kd":{"lower":10,"upper":20,"unit":"nM","relation":"interval"}}` as its measurement. An `expression_failed` or `not_quantifiable` receipt uses the same shape as the QC failure, with its own outcome and reason.

Optional `report_ref` holds a report identifier or path. Optional `details` holds additional fields such as lot, expression and purity. The service assigns the source from the run configuration. New receipts return HTTP 201 after durable storage. Identical resends return HTTP 200 and the original receipt time. An unknown experiment returns 404, a mismatched sample or assay returns 422, and a conflicting terminal receipt returns 409.

## 3. Preflight and import a batch

Use a JSON array of receipt objects or a CSV with one sample per row. Leave measurement columns empty for failures. `details_json` optionally holds the same object as `details` in JSON. The following CSV expresses the same four examples.

```csv
experiment_id,sample_id,assay,outcome,binding_detected,kd_value,kd_unit,kd_relation,kd_lower,kd_upper,reason,report_ref,details_json
minibinder-wp01.d000002.s0,minibinder-wp01.d000002.s0,supernatant_binding,valid,false,,,,,,,reports/round-01.pdf,
minibinder-wp01.d000098.s0,minibinder-wp01.d000098.s0,purified_affinity,valid,,12.4,nM,eq,,,,reports/round-04.pdf,
minibinder-wp01.d000128.s0,minibinder-wp01.d000128.s0,purified_affinity,valid,,12.4,nM,gt,,,,reports/round-04.pdf,
minibinder-wp01.d000097.s0,minibinder-wp01.d000097.s0,purified_affinity,qc_failed,,,,,,,Reference control outside the accepted range,reports/round-04.pdf,
```

Choose the CSV or JSON pair of commands. Preflight checks each receipt against the live run without writing it.

```bash
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.csv
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.csv

python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" --check-only receipts.json
python3 -m tasks.minibinder import-results --run-dir "$RUN_DIR" receipts.json
```

The importer prints the CSV line number or JSON array item number with each result. A nonzero exit means at least one row was rejected. Successful rows in an actual import are already stored. Fix the rejected rows, run preflight again, then replay the file. Previously accepted, identical rows return `duplicate`. If the new receipt conflicts with an existing terminal record, reconcile the source report and stored receipt before proceeding. The service preserves the first accepted record.

## 4. Generate, download and read the snapshot

On H20, generate a point-in-time HTML file for the campaign.

```bash
python3 -m tasks.minibinder dashboard --run-dir "$RUN_DIR" --campaign-id "$CAMPAIGN_ID"
```

From your local shell, use the same absolute H20 `RUN_DIR`. Set `H20_SSH_HOST` to your SSH login in `user@host` form and `H20_SSH_PORT` to your project SSH port.

```bash
scp -P "$H20_SSH_PORT" "$H20_SSH_HOST:$RUN_DIR/dashboard.html" ./minibinder-dashboard.html
```

In PowerShell, set the corresponding local variables and delimit the host variable before the colon.

```powershell
scp -P $H20_SSH_PORT "${H20_SSH_HOST}:$RUN_DIR/dashboard.html" .\minibinder-dashboard.html
```

Open the downloaded file in a browser. **Receipt saved** means the lab service has stored the return. **Ingested** means the LDM controller has added it to its observation history. A QC failure is included in `Ingested` and counted separately under `Non-valid`. A valid negative enters the numeric history as `binding_detected=0`. Exact affinity enters numeric history in molar units, while bounds and failures stay in typed receipt metadata.

Run the HTTP and restart acceptance checks with `python3 -m unittest -v tasks.minibinder.tests.test_procedure`. The tests use `curl` and preserve their run directories when `MINIBINDER_ACCEPTANCE_DIR` is set.

## Independent dashboard and experiment handoff

Use [LDM Hub](../../docs/ldm-hub.md) for current session monitoring and evaluations.
The runner no longer starts a live dashboard with `--dashboard-port`.
The Hub stays alive independently, accepts multiple registered sessions, and can
create or stop sessions from installed presets. External runners use `--hub-url`.

```bash
ldm-hub serve --data-dir /path/outside/repo/hub --port 52400
ldm-hub sessions create run-a --preset mock-pure --rounds 2 --quota 4
```

Install the `[hub]` extra in a virtual environment on the **LDM execution device**.
Administrators SSH into that device and run `ldm-hub` there; their desktop only
opens the public dashboard and enters the configured credential. See the Hub
guide for listen address, public origin, credentials and port configuration.
Mock availability is part of the versioned route configuration, with no dedicated
dashboard toggle. Apply a suitable configuration before creating a mock-scored run.
The live preset leaves real computation unconfigured. Stopping a session preserves
accepted experiment requests and their eventual results.

`export-cro` and `import-cro` are compatibility command names for the Hub API;
use the new Hub arguments, not the old per-service campaign/manifest arguments:

```bash
python -m tasks.minibinder export-cro --batch-id batch-a --experiment-id run-a.d000001.s0 --plate96 --preview
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --check-only
python -m tasks.minibinder import-cro results.csv --batch-id batch-a --commit
```

Batches have arbitrary size. Optional 96-well layouts span multiple plates.
Deduplication shares one measurement among compatible requests without topping up
shortlists. Per-candidate `conditions` and optional `repeat_id` can be included in
candidate-panel JSON. Requests with undeclared conditions are not merged.

The feedback contracts and CRO column parsers are reused by the Hub. The old
`run-oracle`, local fast cache and CRO Python helpers remain for isolated WP03
regression/reproduction; they are not the Hub execution or handoff path.
`reconcile-cro` is a legacy fixed 3-by-32 reproduction command, not a prerequisite
for Hub export. See [feedback/README.md](feedback/README.md).

Select a round, assay or status to filter the live table. Open a pending sample to enter a receipt. The browser updates progress every five seconds and distinguishes stored receipts from observations ingested by LDM. Dry oracle results appear with their own source.

Use the current-round CSV or JSON template to get the pending IDs. Complete the outcome and measurement fields, then paste the text or upload the file. The preview resolves each `sample_id` or `experiment_id` within the current session. When both are present, they must agree. Click confirm to submit the acceptable rows. The server rechecks each row at submission and reports saved, duplicate or rejected. Correct rejected rows and preview again. The same typed measurements and receipt rules apply to browser, CLI and `curl` submissions.

Run `python3 -m unittest -v tasks.minibinder.tests.test_live_dashboard` to check dashboard HTTPS authentication, manual submission, CSV preview and commit, ID mismatches and restart persistence.

### Stop or resume a session

The runner owns the live dashboard. Stop a foreground runner with `Ctrl+C` in its launch terminal. Closing the browser leaves the session running.

For a background session, find the process listening on its H20 dashboard port, then verify that the process is for your run directory before sending `SIGTERM`.

```bash
DASHBOARD_PORT=52306
ss -ltnp "sport = :$DASHBOARD_PORT"
read -rp 'Runner PID: ' RUNNER_PID
ps -p "$RUNNER_PID" -o pid,args
```

Once the command line shows the intended run directory, stop the verified process and check that the listener is gone.

```bash
if [[ "$RUNNER_PID" =~ ^[1-9][0-9]*$ ]]; then kill -TERM "$RUNNER_PID"; fi
ss -ltnp "sport = :$DASHBOARD_PORT"
```

Stopping the runner closes the dashboard and the LDM session. With `args.embedded=true`, it also stops the embedded lab and Experiment Service listeners. A separately started `python3 -m tasks.minibinder serve` process has its own lifecycle. Stop it in its own launch terminal or send `SIGTERM` to that service's verified PID when you want to close those listeners too.

Keep the run directory to retain saved receipts and observation history. Restart with the same campaign ID, run directory and task arguments to resume. To resume LDM without a live dashboard, omit `args.dashboard-port` from the runner command.

### Offline structure scoring

The [Changjiang Cup](https://aiprotein.sjtu.edu.cn/) describes ESMFold2 with
one seed, one sample, no templates and target-only MSA, followed by ipSAE. Keep the event's
prediction and scoring settings with each run. Supply explicit cutoffs from the
relevant protocol. The example below uses exploratory cutoffs.

Run from the repository root with a pinned copy of
[DunbrackLab ipSAE](https://github.com/DunbrackLab/IPSAE) that supports your
predictor:

```sh
python -m tasks.minibinder.core.structure_scoring \\
  --model boltz2 --model-version YOUR_MODEL_VERSION \\
  --structure model.cif --pae pae_model.npz --plddt plddt_model.npz --ipsae-script /path/to/ipsae.py \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15
```

Select the chain IDs from the actual model. Score each pose separately.
Use native Boltz2 NPZ and CIF/PDB, AF3 full confidence JSON and CIF, or
AF2 JSON and PDB. For ESMFold2, prefer the native run directory shown below. Explicit inputs
can also use matched AF2-format JSON/PDB or the existing ESMFold2 converter’s
JSON paired with the original mmCIF. The branch's Boltz2 predictor entry point
is `tasks/antibody/tools/complex_screening/boltz.py`.

The report includes both directional ipSAE values, the upstream pair
maximum, LIS, pDockQ, pDockQ2 and per-chain Cα contact residue counts. Input hashes identify the exact artifacts
and scoring script. Compare model ranks on the same candidate panel and
retain the individual model reports. The scores describe structural
confidence and interface geometry. Experimental affinity is reported
separately by the assay workflow.

### Structure prediction followed by protein–protein affinity

Run the existing native predictor for one candidate–target complex, then pass
its successful run directory to the scorer. ESMFold2 uses the existing native
PAE converter with residue-order checks. Boltz2 reads all poses from its run
manifest and scores each pose individually.

```sh
python -m tasks.antibody.tools.complex_screening.esmfold2 \\
  --input complex.json --out esm-run --model-dir /path/to/esmfold2 --gpu 0

python -m tasks.minibinder.core.structure_scoring \\
  --model esmfold2 --model-version YOUR_MODEL_VERSION --prediction-run esm-run \\
  --binder-chain B --target-chain A --pae-cutoff 10 --distance-cutoff 15 \\
  --ipsae-script /path/to/ipsae.py \\
  --prodigy /path/to/prodigy --prodigy-version 2.5.1 --temperature-c 25
```

For Boltz2, use the existing `complex_screening.boltz` predictor and pass its
output directory with `--model boltz2`. For AlphaFold2/3, use the explicit
`--structure` and `--pae` arguments with the same PRODIGY flags.

[PRODIGY](https://github.com/haddocking/prodigy) is installed separately as
`prodigy-prot`. Its output provides per-pose predicted ΔG in kcal/mol and
predicted Kd in mol/L at the supplied temperature. Use identical chain pairs
and temperatures across the panel and preserve the relation between poses,
candidates and assay conditions. Treat these estimates as a computational
baseline and compare them with Carterra measurements before using them for
affinity decisions. Boltz2's own affinity head is specific to protein–small
molecule complexes.

### Target-only MSA and independent structure predictors

The competition screenshot specifies ESMFold2 with one seed, one sample, no
templates and MSA on the target only. To run that input policy, add the
following flags to the ESMFold2 command above:

```sh
--target-chain A --target-msa /path/to/target.a3m
```

Use a local A3M with the exact target construct in its first row. The runner
records its depth, chain ID and SHA-256. Keep the A3M, its database provenance
and all scoring settings with the run. Use the same target alignment and
query-only binder for cross-model comparisons. An exploratory homolog
alignment should be identified separately from any organizer-provided MSA.

For official AlphaFold 3, generate a native job with
`python -m tasks.minibinder.core.af3_input`, using `--name`, `--target`,
`--binder`, `--seed` and optional `--target-msa`. This emits one seed, disables
templates and paired MSA, and keeps the binder query-only. Run AlphaFold 3
with `--num_diffusion_samples=1` when matching the one-sample protocol. Score its
native mmCIF and full confidence JSON with `--model af3`.

For Protenix, use its native atom-confidence JSON with `--model protenix`
and pass the matching mmCIF. The scorer checks token-to-atom alignment through
the existing Protenix converter before calculating the same metrics.

When an experimental complex is available, add
`--dockq /path/to/DockQ --reference reference.pdb --reference-target-chain A
--reference-binder-chain D` for reference-based validation. The result
records the fixed chain mapping and reference hash, DockQ, interface RMSD,
ligand RMSD, native and non-native contact fractions, F1 and clashes.

### Cross-seed and cross-model pose agreement

For one candidate and target construct, pass a JSON array of objects with
`name`, `structure`, `target_chain`, and `binder_chain` to
`python -m tasks.minibinder.core.pose_agreement /path/to/poses.json`.
Relative structure paths resolve beside the manifest. Use one observed
target and binder sequence across all structures. The output reports
pairwise binder Cα RMSD after target alignment and Cα contact Jaccard.
An absent Jaccard value indicates that neither pose has a contact at
the chosen cutoff. Use geometry agreement alongside the individual ipSAE
reports. A reproducible pose can still disagree with experimental structure.

### Optional campaign feature export

Run `python -m tasks.minibinder.core.export_features` with `--panel`,
`--scores`, `--metric ipTM` or `--metric ipSAE`, and `--source`. The panel
uses the campaign candidate JSON format with explicit IDs. The score CSV
contains `candidate_id` and the selected score column for a single target
construct, predictor version and inference protocol. Record these in
`--source`. Save stdout and pass it as `args.features` with a model config.
Rows without a score leave that sequence's compute feature missing. The
exporter rejects duplicate IDs, duplicate canonical sequences and score IDs
outside the panel. Treat compute scores as optional model features while the
target-specific assay validation is pending.

### MF-KG / MF-MES：按定量收益决定是否计算

统一使用标准入口 `python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml`；
将配置换为 `config/minibinder/mfmes.yaml` 即使用连续最优值熵搜索。
真实运行另传 `args.hub-url`、`args.target-construct`、`args.candidates`、
`args.features`、`args.out-dir`。Hub 负责结构预测和缓存，session 不加载评估模型。
配置默认 `backend=prodigy`，mock 仅用于显式指定的接口测试。

- 固定计算成本 1、定量成本 1000。比较 `1000 * G_compute - G_quantitative`，
  收益比大于 1 才继续计算；旧 `information-threshold` 对这两种策略不生效。
  定量参照是假想观测，不会实际送出定量请求；实际检测仍服从六轮外部计划。
- 学习 ICM（`bo-components=1`）或 LMC；每新增 8 条有效计算结果及下一轮开始时重拟合。
  GP 使用混合似然的变分 ELBO/Adam；序列采集默认使用离散多起点邻域搜索，旧 L-BFGS-B 序列松弛已退出正式入口，模型拟合不变。
  已回计算值先临时条件化，重拟合吸收后清除临时条件，避免重复计入。
- MF-KG 对精确、上界和下界回执分别积分，比较新观测后的最优推荐均值。
  MF-MES 使用高斯最大值约束近似和连续积分；量程外结果合并为删失事件，
  不使用旧的八档最大值离散化。动态代表点近似序列域的最优值，不提供全局收敛证明。
- `bo-events.jsonl` 区分 `decision`、`refit`、`request_submitted`、`request_completed`
  和 `wet_submitted`。只有 request 事件代表真实 Hub 调用。
  `decision` 包含两路收益、数值误差、成本比、相关矩阵、硬序列复算和搜索诊断。
  数值加密固定模型、pending、查询及代表点；默认采样 128→512→2048，
  积分节点 32→64→128。拟停止时另外进行独立搜索复核。
  `--mf-uncertain-policy midpoint`（默认）在仍跨阈值时采用点估计；
  `optimistic` / `pessimistic` 分别采用误差范围上端 / 下端。
  有限不确定性不再中断 session，日志不宣称全局收敛。
  `precision_refinement` 分开记录配对采样误差和积分误差。100,000 次保护上限单列原因。

新版通道协方差使用 `D R D`，序列核归一化为单位对角线。
无有效观测通道的实际相关系数和尺度固定为先验，首次有效回流（含合法定量界限）
后才开放学习。默认先验相关系数沿用 `--bo-prior-correlation 0.1`；
可用 `--bo-prior-matrix prior.json` 提供 C、B、Q 顺序的完整 3×3 相关矩阵，
例如 `[[1,0.2,-0.1],[0.2,1,0.1],[-0.1,0.1,1]]`。
启动时校验对称、单位对角线和正定下界，不会自动修正非法先验。
日志和结果记录 `separated-schur-v2` / `paired-refinement-fallback-v2`，
以及各分量的尺度、相关矩阵、开放通道、最小特征值和配置的变分 jitter。
旧模型参数不直接载入新版；复核使用公开观测重新拟合。正式比较另建 session。

标准 runner 示例（成本比仍可独立指定）：

```text
python -m ldm_tts.cli.runner config/minibinder/mfmes.yaml --set args.mf-uncertain-policy=midpoint --set args.quantitative-cost=4000 --set args.mf-ratio-threshold=1
```

上例还需与原部署一样提供 Hub、构建体及初始序列路径。

复算审计图：

```text
python -m tasks.minibinder.repro.reports.mf_report RUN_DIRECTORY --output REPORT_DIRECTORY
```

两张图分别显示收益比与重拟合位置、实际计算请求数与湿实验交接位置。
`repro.mf_trial` 提供 H20 的独立 Hub、旧公开快照诊断、真实小试和标准 runner 启动助手；
其 `manifest.json` 显式记录原初始化、CPU/GPU、Hub 数据目录及配置，不把旧观测导入新试跑。

完成六轮后可在相同部署环境执行 `python -m tasks.minibinder.repro.reports.mf_audit manifest.json`。
该只读审计要求 session 已完成，核对 192 条回执与模型台账，随后读取隐藏 PRODIGY
作事后评分，产物保存在运行根目录的 `evaluation-audit/`，不回流到模型或公开工具。
当前试跑及数值方法的完整记录见 [MF-KG / MF-MES 报告](../../docs/reports/minibinder/minibinder-mfkg-mes-report.md)。

### 离线前瞻：下一批与剩余六轮

同一标准 runner 支持 `args.bo-diagnostic=rollout`。此模式拒绝 `hub-url`，
不构造评分 provider、不注册 session、不读取隐藏 PRODIGY。现有线上运行不受影响。
输入为公开历史快照：`target_value_scale=absolute_pKd`、`sequences`、`history`、
可选 `features`（显式骨架／对齐映射）和下一轮 `round`。
`history` 行为 `[sequence_index, channel, value, lower, upper]`，通道顺序 C/B/Q。
上清为 0/1；定量为绝对 pKd，删失记录使用 NaN value 和对应界限。
可直接读取 `sequence-bo-progress.json`；复核早期历史时必须同时剔除未来观测和未来提出的序列。

PowerShell 示例（runner 的工作目录是 task 目录，数据路径使用绝对路径）：

```powershell
$repo = (Get-Location).Path
python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml `
  --set args.bo-diagnostic=rollout `
  --set "args.rollout-snapshot=$repo/output/rollout-diagnostic/snapshots/kg-C0.json" `
  --set 'args.rollout-horizons=["next_batch","remaining_rounds"]' `
  --set 'args.rollout-sizes=[256,512,1024]' `
  --set 'args.rollout-paths=[8,32,128]' `
  --set args.quantitative-cost=4000 `
  --set "args.out-dir=$repo/output/rollout-diagnostic/reproduction"
```

多个快照可通过 `args.rollout-snapshot` 的 JSON 路径数组传入。
每个快照独立重新拟合公开历史，然后固定超参数。两条路径共享同一个序列代表集和联合潜变量样本：
直接继续送测，或先获得一次假想 C 回执再继续。后续不新增计算，固定走每轮 32 条的三快三慢策略。
下一批收益为该批最佳潜在 pKd；长前瞻收益为当前轮至第六轮所有送测序列的最佳潜在 pKd。
只有模拟标签／带界限的回执进入策略，潜变量仅用于事后计算终端收益。

Gaussian 条件化为精确更新；probit 与删失回执采用逐条矩匹配，回执按代表集索引排序。
代表集覆盖历史、后验均值／UCB 搜索及新生成序列，查询位置同时加入两条路径。
前瞻内部采用有限代表集上的选点近似，不能据此声称全空间最优或重现线上模型优化器状态。
根计算位置为 KG 搜索 4 条、定量均值搜索 2 条、新序列 2 条；去重不足时以新序列补齐并标注来源。

采样分为 8 条路径测速、32 条筛选，以及每种深度收益最高两个根动作的独立 128 条路径确认。
记录配对差值和标准误差，允许负收益；固定启发式策略不保证信息增益的决策收益非负。
成本 1/4000 只记账，不在此模式触发在线继续或停止。
输出 `rollout-results.json`、`report.md`、`rollout-diagnostic.png`。
图中置信区间仅反映蒙特卡洛误差，模型误差、矩匹配误差和代表集截断误差需单独看。
## 历史单条 rollout（仅离线）

旧 `next_batch` / `remaining_rounds` 在线门控已退役。相关单条前瞻、成本门槛与旧最佳亲和力目标仅保留离线诊断，在线运行使用 C32 或 portfolio；精确历史命令参见提交 `f6cc5b35`。

# 第六轮推荐：达标概率与悲观 fantasy

同一 sequence BO 入口支持 `--bo-final-policy`：

| 值 | 第六轮选择方式 |
|---|---|
| `mean`（旧配置默认） | 继续使用后验均值 |
| `hit_probability` | 按潜在定量亲和力的达标概率选择；不加入 fantasy |
| `pessimistic_hit` | 每次按达标概率选一条，加入悲观虚拟观测，再选下一条 |

默认 `--bo-hit-kd-nm=100`，对应潜在 pKD ≥7；
`--bo-pessimistic-quantile=0.1` 指定带定量观测噪声预测分布的第 10 百分位。
达标概率来自潜在亲和力后验，虚拟观测来自带噪预测；两者分别用于排名和条件化。
悲观值为 `mu + NormalQuantile(0.1) * sqrt(var + target_sd²)`，在固定超参数下同时更新均值和协方差。
它是组批内部的连续虚拟值，不裁到检测量程，不伪装为真实或模拟实验回执。

```powershell
# 先核对配置；正式运行另指定已有 Hub、task、初始名单和独立输出目录。
python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml --set args.backend=mock --set args.bo-final-policy=pessimistic_hit --set args.dry-run=true
```

前五轮不变。第六轮悲观组批强制每次一条，直到满足外部名额；
同项目不重复，跨检测项目仍可复用。Fantasy 不进入正式观测、训练集或预算。
`final_selection` 日志保存序列、次序、选择时均值/标准差/达标概率、悲观值，
以及不含组批 fantasy 的原始预测。评估名单的期望命中数必须使用原始预测。

前瞻内部第六轮也使用这一配置。旧 `best_pkd` 效用的成本门槛仍为 pKD 单位；
新的累计纯化达标效用及其不同单位见下节。
已运行 session 使用独立冻结源码，不会因本地新增选项而改变策略。

从已有公开快照离线比较三种推荐方式，不创建评估请求：

```powershell
python -m ldm_tts.cli.runner config/minibinder/mfkg.yaml --set args.bo-diagnostic=final_policy --set args.rollout-snapshot=F:/Research/Large-Discovery-Models/output/final-policy/before-round6.json --set args.rollout-sizes=512 --set args.out-dir=F:/Research/Large-Discovery-Models/output/final-policy/comparison
```

该诊断禁止 `--hub-url`，要求快照位于第六轮之前。输出三份 32 条名单及预测、
相似性和预测相关性摘要。它在同一动态构造的有限备选集上对照，不能代替真实效果评测，
也不是原运行 warm-start 优化器的精确重放。

# 三轮纯化累计达标占比：离线验收与入口

历史离线 `--rollout-utility=purified_hit_fraction` 与 `remaining_rounds` 配合；正式 C32 使用 `remaining_rounds_batch`，目标为第 4–6 轮
共 96 条纯化序列中潜在 pKD≥7（Kd≤100 nM）的占比。前三轮上清不直接贡献收益；
已冻结的纯化名单在两条路径中相同，贡献抵消。进入第六轮，分母仍为 96。
上清与纯化允许复用序列，同一纯化项目跨轮去重。

新目标默认第六轮 `pessimistic_hit`，前五轮保持原策略。`best_pkd` 保留旧语义：
所有未来送测名单（包括上清）中最佳潜在 pKD；用于历史复现，不与新目标混用单位。

离线诊断通过标准 runner 调用，只读公开快照，禁止提供 Hub URL：

```powershell
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-replay/S1
```

快照字段为 `target_value_scale: absolute_pKd`、`round`、`sequences`、`history` 和可选 `features`、
`provenance`。历史每行为 `[sequence_index, channel, value, lower, upper]`，通道 0/1/2 对应
计算／上清／纯化；沿用现有内部快照的 NaN、Infinity 表示缺失值及无界区间。仅使用截断时刻已回流的公开记录。

每个快照只拟合一次；两个收益在同一批潜在联合样本、假想回执和名单路径上统计。
代表集为嵌套 256/512/1024 条；8 路径测速、32 路径筛选两个目标各自前两名的并集，
128 路径独立确认；最大代表集再做两次独立的 512 路径复核，不按确认结果重新选赢家。
输出 `rollout-results.json`、`summary.json`、`report.md`、`hit-gain.png` 和 `sensitivity.png`。
结果包含每轮预期命中、逐轮名单替换数、配对路径差、误差、拟合与前瞻耗时。

历史单条收益门槛使用 `--rollout-cost-threshold`（已退役在线入口），单位是**达标比例／计算成本**。
例如每单位成本至少增加 0.1 条预期命中，对应 `0.1/96`；不沿用旧 0.01 pKD 阈值。
当前诊断只比较额外命中要求 0、0.05、0.1、0.25、0.5 条，不自动选择线上阈值，
不启动或重启线上实验。实际停止日志通过 `utility_version`、`unit` 和 `denominator` 区分口径。

## Kernel与表征的运行记录

`--bo-kernel=kmer_tk` 是“归一化2/3-mer＋有条件的同谱系对齐TK”配置，不保证TK实际启用。
没有显式对齐输入时，实际只有8400维归一化计数内积。谱系标识本身不证明相同结构骨架；
ProtBERT仅在明确选择对应核且加载冻结编码器时使用。

新运行的 `sequence-bo-config.json.kernel_specification` 保存配置核、表征、维数、归一化、
核分量幂次、对齐输入数量、特征文件SHA-256和实现SHA-256。`bo-events.jsonl` 的
`kernel_startup`、`kernel_fit`、`refit`及选点事件分别记录启动、拟合及实际名单覆盖。
Research的冻结selection记录另存 `kernel_audit`，区分模型输入域、已观测训练序列、
候选池和最终名单，不把它们混成同一个覆盖比例。

`TK_diagonal_active` 与 `TK_distinct_sequence_pairs` 分别表示TK对角贡献和不同序列的
同谱系配对数。后者为0不代表前者为0；初始参考／诱导点的TK也不能因候选无映射而忽略。
恢复旧配置不改写原始JSON；补充信息记录在带时间的事件中，并注明原配置是否有审计字段。
历史实验证据与限制见 [核审计](../../docs/reports/minibinder/minibinder-kernel-audit-20261217.md)。

## B／Q 先验参数

序列 BO、Research LDM 与离线诊断共用以下运行参数。默认值集中定义于
`bo/modeling/priors.py`，当前在线启动模板继承这些默认值；显式参数覆盖默认值。

| 参数 | 新运行默认值 | 含义 |
|---|---:|---|
| `--bo-prior-binding-probability` | **0.05** | 无观测时，上清边际阳性概率为 5%，要求在 0 与 1 之间 |
| `--bo-prior-pkd` | **5.5** | 定量潜在 pKd 的先验均值，必须有限；对应 Kd 中位数约 3.16 µM |

B 的参数不是 probit 潜变量均值。初始总潜变量方差为 1，B 均值按
`sqrt(2) * NormalQuantile(0.05)` 换算，约为 −2.326。ICM 与 LMC 各分量合计
先验方差均为 1，边际概率换算一致。Q 初始标准差为 1 时，潜在 pKd ≥ 8
（Kd ≤ 10 nM）的先验概率约为 **0.62%**。收到反馈后后验仍正常更新。

C 均值保持 0.5；尺度、相关矩阵和采集策略不因这两个参数改变。
达标阈值由独立的 `--bo-hit-kd-nm` 指定，当前在线模板明确使用 10 nM。
Pure Agent 不使用 GP，当前运行中的 Pure DeepSeek 不受影响。

```powershell
# 配合其余必需的 Hub、候选及 Agent 配置，显式指定新先验。
python -m ldm_tts.cli.runner config/minibinder/research.yaml --set args.bo-prior-binding-probability=0.05 --set args.bo-prior-pkd=5.5

# 对历史公开快照使用新先验做离线诊断，不创建评估请求。
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.bo-prior-binding-probability=0.05 --set args.bo-prior-pkd=5.5 --set args.bo-hit-kd-nm=10 --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-b05-q55/S1
```

`batch_compute_diagnostic.yaml`、`compute_history_replay.yaml`、`final_policy_compare.yaml`
及 `rollout_hits_diagnostic.yaml` 保留历史复现用途，明确固定 **B=0.1、Q=6**；
需要新先验时必须同时覆盖这两个值。旧实验的实际配置和报告不改写。

运行元数据保存 `prior_binding_probability`、`prior_binding_latent_variance`、
转换后的 `prior_channel_means` 及版本 `marginal-probit-probability-v1`，并记录定量均值。
probit 变换没有改变，因此保留其版本号；复现以保存的实际参数为准。
会话快照保存已解析参数，恢复时沿用原值，不使用新默认值覆盖既有会话。

## 指定先验相关矩阵的离线对照

另有两条独立入口，分别验证计算决策与末轮推荐：

- `config/minibinder/batch_compute_diagnostic.yaml`：从零观测开始，每轮用 MF-KG 先组出 32 条 C，再用 100 组多输出 GP 后验 oracle 对比整批执行／跳过。外层模拟环境独立，前三轮 B、后三轮 Q 各 32 条。未来前瞻不追加 C；按累计纯化新增命中的点估计大于零决定执行。`--batch-gain-threshold-hits` 是**整批新增命中数**门槛，轻量版每轮构造一次动态代表集，在单个可终止的 CPU 子进程内完成 100 组矩阵推演；路径内部不搜索、不编码、不重拟合。`--batch-oracle-workers` 仅供旧连续版复现，轻量版固定 1 个单线程估计 worker。此入口禁止 Hub 和历史快照。
- `config/minibinder/final_policy_compare.yaml`：用 KG256 第六轮之前的公开快照，统一拟合模型，通过实际序列搜索分别冻结均值、命中概率、悲观 fantasy 三组各 32 条。`--bo-diagnostic final_policy_score` 只读取冻结名单，通过共享 Hub 评分，不再运行推荐或追加主动 ipSAE。

统一 runner 内的路径建议使用绝对路径，例如：

```powershell
python -m ldm_tts.cli.runner config/minibinder/batch_compute_diagnostic.yaml --set args.out-dir=F:/Research/Large-Discovery-Models/output/batch32-lightweight-new-run
python -m ldm_tts.cli.runner config/minibinder/final_policy_compare.yaml --set args.rollout-snapshot=F:/Research/Large-Discovery-Models/output/final-policy/before-round6.json --set args.out-dir=F:/Research/Large-Discovery-Models/output/final-policy-real-20261210
```

评分入口须配置 `--hub-url`、`--final-policy-manifest` 和 `--final-reference-root`（Hub 数据根目录，供评测端读取私有原始 PRODIGY 结果），并保持靶点、种子与冻结名单一致。评分进程运行在 H20；Hub 复用结构缓存，缺结构时由已有 worker 预测。各策略独立计 32 个名额，跨策略相同序列允许缓存复用。输出 `final-scores.json`、Kd 散点图和报告；以原始预测 Kd≤100 nM 判定达标，失败不补选。

批次诊断逐组保存 `round-N/oracle-XXX.json`，每轮更新 `batch-diagnostic.json`，用相同配置和输出目录重启可恢复。外层模拟 oracle 的潜在值只供模拟环境与事后评价使用，不作为拟合历史；模型仅接收查询得到的回执。初始 64 条是按四种长度生成的未评分序列，没有显式骨架映射，因而 `kmer_tk` 的 TK 局部项不启用。这里的结果是模型内部模拟，不代表真实结构评分有效性。

`config/minibinder/prior_cq025_cb015_bq070.json` 使用 C/B/Q 顺序，
对应 C–Q=0.25、C–B=0.15、B–Q=0.70。通过现有 `--bo-prior-matrix` 读取，
该完整矩阵覆盖统一相关系数的初值。B 先验阳性率仍为 10%，C/Q 均值为 0.5/6，
初始各通道方差为 1。没有观测的通道保持指定实际相关性；有数据后仍允许学习。

```powershell
python -m ldm_tts.cli.runner config/minibinder/rollout_hits_diagnostic.yaml --set args.bo-prior-matrix=config/minibinder/prior_cq025_cb015_bq070.json --set args.rollout-snapshot=output/rollout-hits-acceptance/snapshots/S1.json --set args.out-dir=output/rollout-hits-correlation-replay/S1
```

S1–S5 分别运行后，用 `tasks.minibinder.repro.reports.rollout_hit_report` 的
`--compare-correlation-report <上一组 rollout-results.json>` 生成同图比较。
比较入口核对快照哈希、B 先验、均值、方差初值及其他实验参数一致；
对照组为 B=10%、三对相关性初值均为 0.1 的已完成离线结果。
两组各自重新拟合并搜索，在筛选阶段确定根动作，独立确认不重新选择赢家。
原有 `--compare-prior-report` 继续用于仅改变 B 均值的对照。


### 轻量前瞻验收（2026-12-10）

统一入口 `config/minibinder/batch_compute_diagnostic.yaml` 默认使用
`--bo-acquisition-optimizer discrete_local`。每轮先以 MF-KG 在离散空间搜索，随后
用相同提案集合和 pending 均值条件化组出 32 条 C；全批收益另由六轮配对推演判断。
计算提案不读取 oracle。前瞻代表集默认 512 条，仅用于数值近似，每轮重新构造。

100 组后验 oracle 内部共用候选、潜在函数和测量噪声。收益累计三轮纯化命中数除以 96，
上清反馈仅参与更新。第六轮继续使用 `pessimistic_hit`。上清可在后续纯化复用，纯化跨轮去重。
当前采用整批新增命中均值大于零的门槛，不等同于成本最优停止规则。

估计由可终止子进程执行，总估计预算 60 秒（包括构造联合后验）；超时抛出明确的性能失败，
不返回零收益。该入口是离线验收，失败时保留诊断文件，不会请求 Hub 或继续真实实验。
未来接入在线送测时，调用者可捕获此超时，记作时间保护回退并跳过额外 C；本次未改线上会话。

复现必须使用新目录，以免与旧连续搜索产物混合。正式结果、逐轮输入、100 组配对路径、
嵌套代表集敏感性及计时见 [原诊断报告](../../docs/reports/minibinder/minibinder-purified-hit-rollout-report.md)。


### 正式 C32 前瞻：+0.1 门槛与末轮达标概率

统一配置为 `config/minibinder/rollout_batch.yaml`。`remaining_rounds_batch` 与旧的
单条 `remaining_rounds` 停止方式分别可选，不再需要切换代码版本。正式模式通过
Hub 使用真实 ipSAE 与隐藏 PRODIGY 模拟回执；不会把历史其他 session 的评分导入训练。

```bash
python -m ldm_tts.cli.runner config/minibinder/rollout_batch.yaml \
  --set args.hub-url=http://127.0.0.1:46151 \
  --set args.target-construct=il7ra-7opb-public-benchmark-v1 \
  --set args.candidates=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/initial.json \
  --set args.features=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/features.json \
  --set args.out-dir=/absolute/new/run-directory
```

每轮使用离散 MF-KG 组出32条新计算序列，构造512条动态代表序列，以100组配对后验
oracle 估计第4–6轮的新增达标条数。`batch-gain-threshold-hits=0.1` 的单位是
**整批32条计算带来的预期新增纯化命中条数**，严格大于才执行，等于时停止。
误差区间跨阈值仍按点估计；60秒估计超时标记 `time_protection_not_convergence`，
进入本轮湿实验。100000次仅为保护上限。旧收益比与单条成本阈值不参与这个判断。

实际湿实验与前瞻共用 `select_batch`：前三轮阳性概率，第4–5轮UCB，第六轮
`hit_probability`，按潜在 `pKd >= 7` 的概率选32条，无悲观 fantasy。代表集每次
重新生成，历史已送纯化的序列排除，上清序列可以随后做纯化。每批C全部返回后用
累计公开数据确定性重拟合，前瞻内部冻结模型。

每批的整份名单在提交前写入 `sequence-bo-progress.json`；请求ID逐项保存。
使用完全相同的配置和输出目录重新执行即可恢复：核对原Hub请求，收集未入账回执，
失败也计入计算尝试；成功观测只入账一次。已完成的六轮恢复不会再次送测。
修改配置必须使用新目录，不能把不同算法混入同一条轨迹。

`bo-events.jsonl` 记录决策、重拟合和真实请求；`c32/` 保存每次C32、代表集与100条
配对路径。`sequence-bo-config.json` 明确保存先验、单位和实现版本。

通过SSH取得当前 `bo-events.jsonl` 后，可直接从Hub公开回执更新对照图：

```bash
python -m tasks.minibinder.repro.reports.batch_report \
  --events /local/path/bo-events.jsonl \
  --hub-url http://127.0.0.1:46151 \
  --session gp-icm-c32-hit01-seed42 \
  --baseline-session deepseek::private_prodigy-42-pure \
  --out /local/path/report
```

图包含C32收益和实际请求数、逐轮上清阳性率、纯化回执散点与累计最低精确Kd、
三轮累计确认达标数。仅使用公开回执，量程外结果保留界限；未完成轮次不能解释为
零命中。`summary.json` 和 `public-methods.json` 可逐条核对统计口径。

### 历史真实 C 的停止曲线（离线回放）

`config/minibinder/compute_history_replay.yaml` 使用同一历史 Campaign 的零观测快照与公开评分快照。
每次只揭示前 N 条实际 ipSAE，N 默认为 0、32、…、256。四条曲线分别固定 B/Q 为
0/0、96/0、96/32、96/64；各曲线内的 B/Q 回执完全相同。不用隐藏 PRODIGY 分数。
这些是固定 B/Q 后遮蔽 C 的回顾性诊断，不冒充原时间线上的实际运行。

每个状态用离散 MF-KG 提出新的 C32，然后以两次独立、各 100 组后验 oracle 估计
后续纯化名单的累计新增命中数。已揭示的 C 是真实计算观测；追加 C 仅是假想结果。
拟合采用初始序列中的同一组诱导点，避免随 N 更换诱导点造成额外差异。

```powershell
python -m ldm_tts.cli.runner config/minibinder/compute_history_replay.yaml --set args.out-dir=F:/Research/Large-Discovery-Models/output/real-C-replay-new
```

此配置里的两个快照是本地诊断产物；换机器运行时用 `args.rollout-snapshot` 指定对应文件。
不连接 Hub，不创建真实评分请求。`--replay-compute-counts` 支持重复参数和多个值，
`--replay-replicates` 默认 2。结果区分首次两次点估计均建议停止、后续观测范围持续建议停止、
以及误差区间上端也持续不大于零。没有更长的真实 C 历史时，不外推“最终收敛点”。

### C／B／Q 名单 portfolio

`config/minibinder/rollout_portfolio.yaml` 在现有 C32 入口上启用
`--bo-compute-list-policy rollout_portfolio` 和 `--bo-wet-policy rollout_portfolio`。
旧配置默认分别为 `mfkg`、`heuristic`，可独立开关做消融。

每次先从公开后验做离散搜索，交替合并不同策略的候选，形成共同的512条序列。
计算比较 MF-KG、C-UCB、首组UCB后续方差；上清比较阳性概率、二元熵、两者各半、
首组UCB后续方差；定量第4–5轮比较UCB、达标概率、方差、首组UCB后续方差。
首组及后续mini-batch均为4条，方差属于当前检测通道，C／Q使用均值fantasy，
B使用二元曲率近似。达标概率top-32无fantasy，第6轮只使用该策略。

使用100组共同后验oracle筛选，另100组独立oracle复核唯一赢家。C相对“不计算”
新增纯化命中严格大于0.1条才执行；湿实验相对原策略新增命中大于0才替换。
潜在Q只用于评价第4–6轮累计命中，不进入策略历史。路径内部仍采用原来的
B阳性概率／Q4–5 UCB／Q6达标概率，没有嵌套portfolio、序列搜索或未来C调用。
这是固定后续策略的近似，并非对完整在线算法的精确预测。

`--bo-diagnostic portfolio --rollout-snapshot <绝对路径>` 可在同一入口做离线验收，
支持重复指定公开快照，禁止Hub连接。报告保存在指定的绝对 `--out-dir`，包括
各名单、独立复核、误差和256／512／1024代表集敏感性。不读取隐藏评分。
诊断同时在相同后验、候选和随机样本下关闭当前动作的portfolio：C恢复单份MF-KG
及原门槛，湿实验恢复原策略，记录名单与执行判断的变化。

每次在线名单决策有60秒硬超时，包含搜索、编码和后验构建；超时C跳过额外计算，
湿实验用原策略名单继续，日志明确标记性能回退。`portfolio/` 保存完整决策产物，
`bo-events.jsonl` 保存 C 与湿实验的策略选择。名单在Hub提交前冻结，恢复时复用原ID。
新旧算法须使用不同运行目录和session，不在已完成的旧会话上覆盖配置。

H20启动示例（在已安装GP依赖的环境中，从部署代码目录运行）：

```bash
python -m ldm_tts.cli.runner config/minibinder/rollout_portfolio.yaml \
  --set args.hub-url=http://127.0.0.1:46151 \
  --set args.target-construct=il7ra-7opb-public-benchmark-v1 \
  --set args.campaign-id=gp-icm-portfolio-seed42 \
  --set args.candidates=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/initial.json \
  --set args.features=/Aidata/shared/ldm/antibody-poc/services/ldm-hub/features.json \
  --set args.out-dir=/Aidata/shared/ldm/antibody-poc/runs/minibinder-portfolio-seed42-20261211/gp-icm-portfolio-seed42
```

运行前检查空闲物理核，绑定两个逻辑CPU，设置Torch／BLAS单线程。
复现完整冷启动应使用新的session ID与目录；同名同配置入口用于恢复已有名单。

已完成的seed42试跑、逐轮策略与三方法结果见
[C／B／Q名单前瞻报告](../../docs/reports/minibinder/minibinder-portfolio-rollout-report.md)。


### Research 运行契约与故障恢复（2026-12-12）

运行目录的 `experiment-settings.json` 保存解析后的唯一数量契约。
`--research-candidates-per-branch` 控制每分支交付数，分支列表决定分支数；总池大小由两者推导。
`--bo-compute-batch-size` 单独控制计算批大小；湿实验配额以 `--schedule` 的每轮 quota 为准。
纯化收益分母由所有纯化轮 quota 累加，不因当前轮次改变。
`--bo-wet-group`、`--batch-oracle-count` 和 `--bo-hit-kd-nm` 同时传到实际组批及前瞻子进程。
脚本模式的 `--bo-rollout-support-size` 控制近似代表集；research 模式直接使用冻结研究池。

Agent 的 `experiment` 字段与状态工具使用同一契约。分支必须一次提交完整的
`required_count` 条，而不是最终送测名额。主 Agent 的自由文本不能改变数量。

提交恢复耗尽时只给未完成分支创建修复 turn，成功分支重放已提交记录。
`candidate-recovery.json` 在调用模型前保存修复计划；修复不重置 Campaign 的调用或耗时预算。
未知 Harness 异常仍报错，不盲目重试。默认每个分支有一次原始 turn 和三个修复 turn，
每个 turn 最多提交四次。重试、最终拒绝和后续修复均返回字段路径、错误码、原因和修复提示。
长报告的 `full_report` 指向该分支工作区的完整 JSON。候选编号从 1 起，JSON Pointer 的数组索引从 0 起。

Research profile 的 `bash_timeout_seconds` 默认为 **300 秒**，`branch_repairs` 默认为 **3**。
主 Agent、研究分支和修复 turn 共用这两个配置；示例：

```json
{"bash_timeout_seconds": 300, "branch_repairs": 3}
```

脚本未指定超时时采用宿主上限，指定更短值时采用更短值，指定更长值不能突破上限。
guest watchdog 负责终止命令进程组；宿主取消时也清理该组，保留已写文件和输出。
超时结果返回 Agent，由它检查脚本、增加有限尝试次数后修改重试，不原样自动重放。
这与 profile 的 `turn_seconds`（分支会话总时限）及 Hub 异步计算作业的等待相互独立。

分支会话超时与提交恢复耗尽一样，只修复未成功的分支；修复次数先持久化，再调用模型。
至少完成三个修复 turn 且已用完配置的修复次数后，若最后一次提交仍有局部错误，
宿主复核该次提交的不可变快照，只保留字段完整、合规、去重后的记录。超额时按文件顺序
保留至分支配额。原始拒绝记录不变，分支目录的 `admissions/<turn_id>.json` 保存快照摘要、
保留及剔除行号、超额行号和完整校验报告。研究池允许缩小，正式批次仍须满足原有名额。
不跨版本拼接，不随机补齐。旧配置显式限制为两次时不会自动追加第三次。

文件损坏、完整性或权限错误、无合规记录、剩余轮次容量不足或研究预算耗尽时，
保留进度并等待人工处理。再次启动不重置修复或调用预算，追加额度由实验负责人决定。

升级已有会话需显式记录旧镜像的 `prior_sidecar_implementation_sha256`。
兼容检查只允许 Harness 实现升级及首次添加脚本时限，其余模型、工具、资源和历史契约必须一致。
Harness 保存 `implementation-upgrade-*.json`，不覆盖旧提交；外层 profile 哈希变更也须保存迁移记录。

已有会话升级时，`research_resume_assets` 可显式指向原部署的 harness 资源目录。
各 pool 按自己的 manifest 校验工具和 skill 哈希，从当前资源或旧资源中选择匹配版本，
允许旧主会话与较新的分支共存；新分支使用当前资源。旧输入仍精确重放，
新的决策和修复消息携带宿主数量契约。迁移不得覆盖历史回执或已接受候选。


## 蛋白设计工具

### 同步与异步调用

统一启动参数 `--protein-design-mode=sync|async` 控制 Pure Agent、Research LDM
主会话和所有研究分支的设计工具行为；不是 Agent 自行选择的工具参数。

| 模式 | 设计工具返回 | 候选提交 |
|---|---|---|
| `sync` | 等整批完成，返回每项成功、失败或取消结果 | 存在未完成设计请求时拒绝提交；中断用原请求 ID 恢复 |
| `async` | 立即返回请求 ID，允许 `pending`；用 `tool_status` 查询当前状态 | 保留异步研究行为，不因设计仍在途施加同步提交限制 |

Hub 两种模式均使用同一队列和物理缓存；同步模式的内部查询不会再次提交设计，
也不增加模型调用。异步接口和查询能力没有删除。评分协议、GP选点规则和实验轮次
不受该参数影响；它控制的是 `design_binder`、`design_sequence`、`tool_status`。

为保留旧配置语义，未指定参数时使用 `async`。本次四分量新亲和力对照的
`gated4_ldm_affinity.yaml`、`gated4_bo_affinity.yaml`、`pure_deepseek_affinity.yaml`
均显式指定 `sync`；脚本 BO 不调用设计工具，因此该设置不改变其计算门控。

```bash
python -m ldm_tts.cli.runner config/minibinder/gated4_ldm_affinity.yaml \
  --set args.protein-design-mode=sync
```

Agent运行保存 `protein-design-interface.json`，主会话／分支上下文、工具说明、
提交校验均读取同一配置；文件随检查点保存。已有会话不能在恢复时切换模式，
没有此记录的旧运行按异步处理，切换同步须启动独立会话。配置模板的修改不会
自动改变当前云端会话或重跑已完成轮次。

### 可选的模拟 benchmark 语境说明

主模型与历史摘要模型也可独立配置：在 runtime profile 中设置
`"compaction_profile": "summary-profile.json"`。Pure Agent 与 Research LDM 共用该接口，
支持 Responses／Chat 两种协议交叉组合，摘要调用计入同一预算。
参见 [Pi 独立摘要模型](../../docs/pi-compaction-profile.md)。

Research Agent 与 Pure Agent 的 profile 均可设置以下字段，按模型全名精确启用，默认关闭：

```json
"research_benchmark_context": {"models": ["gpt-6.3-astra"]}
```

它向启动调研、持续主会话、全部研究分支（包括 `explore_alternatives`）以及修复 turn
提供同一份事实说明：这是使用模拟 oracle 回执的算法 benchmark，不下发 CRO 订单。
靶点、序列优化目标、工具权限、校验和停止机制不变；不向模型提供隐藏分或评分实现。
该说明不是要求模型忽略安全限制，模型仍可明确报告限制或拒绝。

仅允许在 `mock`／`prodigy` 后端启用；启动方还须核对 Hub 的实际实验路由为模拟回执。
不能将此配置用于真实 CRO 会话。最终说明保存到 `research-agent/benchmark-context.json`，
可通过 `get_research_status` 读取。已有会话改变说明配置时拒绝恢复，须使用新 session ID。
重新开始研究必须从空历史启动，不继承旧研究记忆、GP 状态、名单或实验反馈。
已有公共物理缓存可继续复用，逻辑请求按新 session 记账。

Pure Agent 同样将说明注入系统提示、每轮输入及修复 turn；其记录位于运行目录根部的
`benchmark-context.json`。例如 Carbon 使用 `{"models": ["google/gemini-4-carbon"]}`。
已有 Pure Agent 会话也不能在恢复时增删或改变说明，必须新建独立 session；
可以在 provider 请求产物中核对系统消息和用户消息实际携带的说明。

现有 Research Loop 和 Pure Agent 可通过 Hub 调用结构生成与序列设计工具。
工具目录、安装 profile、session 额度、产物引用与实际验收状态见
[蛋白设计工具指南](protein_tools/README.md)。生成结果不自动进入 GP 的正式评分历史。

### 加权三构象隐藏评分（2026-12-15）

Router 新增 `mock.boltz_prodigy_weighted`，配置示例见
[`boltz-prodigy-weighted.example.json`](../../config/hub/boltz-prodigy-weighted.example.json)。
它复用 `mock.boltz_prodigy_worst` 的三个 Boltz-2 预测及逐构象 PRODIGY 缓存；
所有构象必须成功，失败不能通过丢弃构象降级。

将三个预测按最弱到最强排序：`q = sorted(-log10(Kd_M))`，
`q_weighted = 0.6*q[0] + 0.3*q[1] + 0.1*q[2]`。
`affinity_weights_worst_to_best` 可配置，必须为三个非负有限数且和为 1。
加权 Kd 为 `10**(-q_weighted)` M（加权的是 pKd，不是对 Kd 做算术平均）。

上清使用 `detection_rule=inverse_kd`：`p = min(1, binding_certain_nm / Kd_nm)`，
默认 `binding_certain_nm=10`。10、100、1000 nM 对应 100%、10%、1%；
1000 nM 以上仍保留递减概率。每次检测只返回一次 Bernoulli 标签。
纯化在同一加权 pKd 上加标准差 0.2 的测量噪声，保留原 pKd 5.5–8.5 的量程与检测界限。
实验达标阈值仍单独配置为 10 nM。

物理缓存与聚合缓存分开：更改权重不重新预测已有构象；聚合版本、权重及检测规则
参与相应缓存/请求身份。原单构象 `mock.prodigy` 和最弱构象路由的科学行为保持不变。
隐藏的三个 Kd、加权值及概率只留在 oracle 私有产物中，不作为 Agent 工具结果返回。

更换实验回执协议时，从 `round-01-wet_frozen` 建立独立分支，再显式启动。
首轮名单、节点前 Agent 状态及公开计算可以继承；旧上清/纯化反馈不继承。
父会话保留，继承成本和子会话新增成本分别统计，不能把两个版本拼成同一条运行轨迹。

## 小数据多保真 GP 离线对照

历史 session 仅用于收集公开数据；当前小数据实验不要求恢复 C 的入账顺序。
按协议汇总后随机构造嵌套 C32/C64 和六轮规模的 B/Q 训练集，交叉比较序列核与跨通道模型。
入口为 `python -m tasks.minibinder.repro.diagnostics.kernel_benchmark small_data`，子命令依次是
`design`、`features`、`pilot`、`run`、`report`。不会创建 Hub 评分请求。
配置、数据隔离与指标详见 [实验设计](../../docs/reports/minibinder/minibinder-small-data-gp-design.md)。

新版公开计算：结构／ipSAE／PRODIGY 独立工具，正式 C 为 ESMFold2＋PRODIGY pKd。接口、参数和验收见 [公开计算说明](../../docs/minibinder-public-compute.md)。旧配置保持 ipSAE 协议。

## 四分量正式 ICM

`gated4_ldm_affinity.yaml` 与 `gated4_bo_affinity.yaml` 使用共同模型入口。
`--bo-kernel gated_kmer_splitssk_hamming_protbert` 表示归一化 2/3-mer、
四段 BOSS SSK（gap=0.5）、同长度位置 Hamming 指数核、冻结 ProtBERT RBF
的 `∏((1-gᵢ)+gᵢkᵢ)`；门控由 0.5 开始学习，不含完整 SSK 或 TK。
序列注册表支持动态扩池，原始特征按序列缓存；每次拟合固定 ProtBERT 的
中心、尺度及距离中位数，后续候选使用同一个变换。

该核要求 `--bo-acquisition-optimizer discrete_local --bo-full-observed`。
变分位置覆盖全部实际观测的序列／通道对，重复位置合并，但保留各条似然。
`--bo-fit-steps` 是最大拟合步数（此模式默认 2000，至少 200），Adam 0.03；
每 50 步检查最佳 ELBO，连续三次相对改善低于 1e-5 才报告收敛。
`--bo-fit-timeout 300` 限制拟合，`--bo-decision-timeout 300` 单独限制名单决策。
到步数／时间上限可以使用有限的最佳训练状态，并记录 `max_steps`／`timeout`；
非有限损失、梯度或后验显式报错。C/Q 噪声标准差均固定为 0.2 pKd。

新配置显式采用 C/Q 先验均值 5.5、B 边际阳性率 0.05、10 nM 达标阈值，
并关闭名单覆盖（`research-wet-override-until-q=0`）。Pure Agent 不使用 GP。
运行目录的 `hub-routing.json` 固定已安装路由版本；更换评分协议应创建新会话。
部署验收与会话索引见 [启动记录](../../docs/reports/minibinder/minibinder-gated4-affinity075-launch-20261219.md)。
