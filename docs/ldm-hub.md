# LDM Hub：运行监控与统一评估服务平台

LDM Hub 独立于 LDM session 运行，统一接收计算评分和实验测量，按平台配置路由，记录反馈，并提供 CLI 和看板。Evaluation Router 是路由模块；Virtual LIMS 描述人工实验交接能力，不是平台的全部范围。

## 当前能力与边界

Hub 与 CLI 部署在 **LDM 真正运行的设备** 上；管理员 SSH 登录该设备操作，个人电脑只通过浏览器访问公网看板。第一版对接该设备上的 `minibinder`：40–100 个标准氨基酸的单链候选、结合二分类及带界限的 Kd。它不等同于完整 VH/VL 抗体设计工具。候选生成、GP 和采集函数仍由任务负责。

- 多 session 注册、基于预设创建、摘要监控及按需过程浏览。
- Campaign 的计算评分与湿实验共用 `/v1/experiments`，分开执行通道与预算。Agent 的批量工具调用通过 `/api/v1/tool-requests` 进入同一执行队列。
- 执行器包括本机 `local.structure`、mock 与人工外部回填。安装模型并应用对应靶点的路由后可启用真实计算。
- 任意数量实验交接，可选共测去重和 96 孔分板；不固定三方法、32 个或六轮。
- 路由、模拟配置、执行来源、结果导入均由平台控制；没有专用 Mock 按钮或开关命令。

本机结构计算支持 ESMFold2、ipSAE、PRODIGY 和 Rosetta 模拟实验。执行进程由 Hub 在本机启动。

```mermaid
flowchart LR
  A[Agent 工具 / 实验控制器] -->|候选＋评价需求| H[LDM Hub]
  C[CLI / 看板] --> H
  H --> R[版本化路由]
  R --> X[计算评分]
  R --> Y[Mock 实验]
  R --> Z[合作方交接]
  X --> D[(统一记录)]
  Y --> D
  Z -->|结果导入| D
  D -->|状态和反馈| A
```

## 启动及 Session 管理

以下命令都在 **SSH 登录 LDM 运行设备后的终端** 执行。本机无需安装 CLI、启动 Hub 或建立浏览器 SSH 隧道。Hub 不随某个 session 退出；它监控该设备上的注册目录，评估器可位于本设备或后续接入的下游服务。

在设备上使用 Python 3.10–3.12 建立独立虚拟环境并安装命令（以下使用 3.12，路径由部署者选择）：

```bash
python3.12 -m venv /path/to/hub-venv
source /path/to/hub-venv/bin/activate
python -m pip install '/path/to/Large-Discovery-Models[hub]'
ldm-hub --help
```

开发部署可改用 `pip install -e '/path/to/Large-Discovery-Models[hub]'`。安装产物包含 Hub、实验服务、当前 minibinder 适配和看板资源；从任意工作目录都可运行命令。服务使用同一个虚拟环境中的 Python 创建 session。

监听地址、端口、数据目录和公网浏览器来源均为部署参数，不在代码里写入服务器地址或端口映射规则。以下是通用示例，实际替换变量值：

```bash
export HUB_PORT=52400
export LDM_HUB_URL="http://127.0.0.1:${HUB_PORT}"
export LDM_HUB_TOKEN_FILE=/path/to/private/hub-credential
export LDM_HUB_PUBLIC_ORIGIN=https://dashboard.example.org
ldm-hub serve --credential "<访问凭证>" --host 0.0.0.0 --port "$HUB_PORT" --data-dir /path/outside/repo/hub
```

凭证可直接通过启动参数 `--credential` 指定，没有内置默认值；显式参数优先于凭证文件和环境变量。也兼容 `--token-file`／`LDM_HUB_TOKEN_FILE` 及 `LDM_HUB_TOKEN`，文件优先于环境令牌。凭证文件中只放指定令牌并限制读取权限；不把实际凭证写进源码或日志。`ldm-hub serve` 启动时必须配置凭证。`--token-file`、`--public-origin` 可替代对应环境变量；`--tls-cert`、`--tls-key` 支持设备端 TLS，也可沿用部署环境已有的公网入口。设备上使用自签或私有 CA 证书时，CLI 和 session 通过 `LDM_HUB_CA_FILE` 指定信任的证书文件，继续校验主机名和证书，不关闭 TLS 校验。

`--public-origin` 填浏览器看到的协议、主机和可选端口，不含路径；通过端口映射或反向代理访问时用于来源校验。Hub 不信任请求随意携带的转发头，也不自动推算公网端口。内部 CLI 和 Hub 创建的 session 始终使用设备侧地址；绑定 `0.0.0.0` 时子进程使用 `127.0.0.1`。

外部浏览器打开已配置公网地址时先显示凭证登录页，验证通过才显示看板；退出后重新锁定，凭证只保留在当前页面内存。设备上来自 `127.0.0.1` 的无凭证请求可直接访问；判断依据为连接来源，不信任 `X-Forwarded-For` 等请求头。若使用设备上的反向代理转发公网请求，须启用 `--require-local-auth`，避免外部请求因代理来自回环地址而被视为本地。CLI 和看板调用同一管理 API；CLI 的文件路径是 **LDM 设备上的路径**，浏览器上传／下载则发生在个人电脑与设备之间。数据目录、数据库、session 和正式交接原件保存在 LDM 设备的仓库外。服务常驻应使用设备已有进程管理方式，SSH 断开不应结束 Hub。

连接关系：外部 runner 带 `--hub-url` 主动注册；Hub 创建的 runner 自动带连接信息；登记旧目录只能查看数据，不能自动接管不支持 Hub 的旧 runner。

```bash
ldm-hub sessions create experiment-a --preset mock-pure --rounds 2 --quota 4
ldm-hub sessions list
ldm-hub sessions show experiment-a
ldm-hub sessions stop experiment-a
```

`mock-pure` 是不调用真实 LLM 的脚本化直接选择预设。旧 `mock-ldm` 已退役；GP 正式方法通过统一 sequence BO runner 注册。它们不会自行开启平台 mock。脚本 Agent 等待共享计算队列的默认上限为 300 秒；外部 runner 可通过 `--simulation-wait-seconds` 调整，超时后用原运行目录恢复会复用已有请求。`candidate-panel` 使用给定的 `--candidates` 和 `--schedule`，启动时冻结输入副本。

### 真实研究 Agent

`llm-pure` 使用真实 Pi 研究 harness，由持续研究 Agent 直接提交名单，可登记序列、调用 Hub 计算评分并根据回执继续下一轮。旧 Laplace `llm-ldm` 新建入口已退役，历史记录仍可查询。模型来源与评估来源独立：真实 LLM 可以使用模拟评分，但界面和结果仍标记评分为模拟。

管理员在 Hub 数据目录的 `profiles/<名称>.json` 安装配置，网页只选择配置名。必需项为 `base_url`、`model`、`api_key_env`（或设备上的 `api_key_file`）、`sidecar_image`、`cache_root`、`guest_runtime`、`target` 和 `task_description`。不支持配置内直接写 `api_key`。`guest_runtime` 使用 `PiGuestRuntime` 的四个字段：`image_ref`、`recipe_sha256`、`rootfs_size`、`install_policy`。按现有 Pi 构建流程构建 `tasks/minibinder/resources/harness/image`；配置必须指向已经构建并校验的 minibinder guest。

可选项包括 `reference_candidates`、`schedule`（assay/quota 列表）、`model_settings`、`thinking`、`candidates_per_branch`、`max_candidates_per_round`。配置中的实验计划优先于创建页面的轮数和配额。目标和任务说明由配置确定，页面的脚本靶标输入不覆盖真实任务。

预算默认每 session 最多 32 次模型请求，每次最多 4096 输出 token，累计墙钟 2700 秒，每研究 turn 600 秒。配置项分别为 `max_provider_calls`、`max_output_tokens`、`wall_time_seconds`、`turn_seconds`。总调用额度按计划轮数均分，为后续反馈迭代保留额度；可用 `max_calls_per_turn` 限制单个研究 turn，用 `tool_budgets` 配置工具调用次数。多分支研究需要为主 Agent 和各分支预留调用，默认额度不保证任意计划完成。

Vertex Gemini 可用 `wire_api=chat_completions`、`provider_auth=google_api_key` 接入同一 Harness；默认仍为 Responses 与 Bearer。H20 配置、网络代理及工具签名验收见 [Vertex Gemini 接入说明](vertex-gemini-integration.md)。

调用前持久化授权；新的 provider 请求（包括使用新请求编号的重试）计入预算，同一授权编号和内容的重复校验不重复扣减。恢复不重置开始时间或调用数量。额度到期保留记录，不自动转为脚本或随机候选。计算工具对快速返回合并等待最多两秒，较慢任务仍返回任务编号并异步查询。

```bash
ldm-hub sessions create research-a --preset llm-pure --profile minibinder-study --rounds 2 --quota 2
ldm-hub sessions create research-b --preset llm-pure --profile minibinder-study --rounds 2 --quota 2
ldm-hub sessions stop research-a
ldm-hub sessions resume research-a
```

真实 session 的配置和轮次上下文在创建／研究时冻结。反馈来自控制器已消费的观察；未测、失败和阴性保持区别。计算队列完成后冻结评分，LDM 只选择分支已接受的候选；Pure Agent 使用明确提交名单。Hub 重启不自动重启研究进程；`resume` 仅适用于已退出的 Hub 管理真实 session，复用原目录和提交记录。运行中的进程不能重复启动。研究过程、分支谱系、调用账目和工具轨迹可在 session 详情中按需读取。

停止通过 session 目录内的持久化停止请求让 runner 协作退出，不删除数据、不撤销已交接实验。外部进程不能通过 Hub 停止。Hub 重启不重新启动已有 session；同一 ID 重复创建被拒绝，过期心跳标记为陈旧，不能当成完成。

Hub 客户端对查询、幂等提交及 session 注册提供短暂断线重连（runner 默认 30 秒）；管理端创建／导入等操作不会盲目自动重放。长时间停机后，应以原运行目录和配置恢复外部 runner；已接受请求及反馈留在 Hub 中。主动停止的 Hub session 不自动重启。

外部 runner 示例：

```bash
python -m tasks.minibinder.ldm_task.procedure --hub-url http://127.0.0.1:52400 --campaign-id external-a --method my-agent --backend wet --target-construct HSA-v1 --out-dir /path/outside/repo/external-a --candidates candidates.json --schedule schedule.json
```

计划格式为 `[{"assay":"supernatant_binding","quota":8}, ...]`；配额为任意正整数。实时看板不再通过 runner 的 `--dashboard-port` 启动。独立 mock/dry 服务继续用于旧测试和基准。

## Task 如何注册评价工具

task 定义“评价是什么”，执行器定义“如何执行”，路由定义“当前交给谁”。Agent 的 `simulate_binding` 等工具仍由 task 提供，但通过 Hub 请求计算。

安装入口是 `ldm_tts.hub.registry.installed_tasks()`；当前 task 适配位于 `tasks/minibinder/hub_adapter.py`。注册包含 task／版本、评价类型、输入规范、校验器、结果解析、指标单位与方向、失败含义和已安装执行器。

```bash
ldm-hub tasks list
ldm-hub routes show
```

| 评价 | kind | 结果含义 |
|---|---|---|
| `compute.score` | `minibinder.compute` | 评分或不可用，附方向、单位、执行来源 |
| `supernatant_binding` | `minibinder.assay` | 有效阳性／阴性，或实验失败 |
| `purified_affinity` | `minibinder.assay` | Kd 数值或界限、单位，或实验失败 |

session 注册不安装执行代码。模块、命令和远程服务必须在 Hub 部署端配置，不能由 session 上传后直接执行。评价物理含义变化时需区分指标或版本，不能只换后端而混用分数。

Task 在 harness 中注册工具及说明。客户端解析已登记候选的 ID，通过 Hub 发起工具请求，再用 `simulation_status(job_ids)` 查询异步结果。`submit_designs` 用于候选选择，控制器随后提交实验请求。

```mermaid
flowchart LR
  T[Task 注册 Agent 工具] --> C[Task 客户端：候选＋评价类型＋靶标]
  C --> H[Hub 记录工具请求并校验任务契约]
  H --> R[按平台路由选择执行器]
  R --> F[统一状态／结果／来源]
  F --> P[Task 解析后交给 Agent 或控制器]
```

### 工具请求 API

| 接口 | 用途 |
|---|---|
| `GET /api/v1/tools` | 列出已安装 task 声明的工具与对应计算类型。靶点路由可用性查 `POST /api/v1/tasks/check` |
| `PUT /api/v1/tool-requests/{id}` | 提交一个批次。同 ID、同请求体重试返回原记录。请求体冲突返回 409 |
| `GET /api/v1/tool-requests` | 列出摘要，支持 `session_id`、`tool`、`status`、`source`、`limit`、`cursor` |
| `GET /api/v1/tool-requests/{id}` | 读取按提交顺序排列的候选状态、错误、产物和关联评估 |

例如，向 Hub 提交 `predict_complex` 或 `simulate_binding` 时，请求体为 `{"session_id":"research-a","tool":"predict_complex","arguments":{"candidates":[...]}}`。候选项包含 `candidate_id`、`sequence`、`round`。用 `predict_affinity` 时，参数用 `{"structure_ids":[...]}`，每个结构 ID 必须来自当前 session 的已完成请求。有效批次中各候选独立完成，单项失败保留在原批次。

| Agent 工具 | 执行 | 结果用途 |
|---|---|---|
| `predict_complex` | ESMFold2 | 结构 ID 与 CIF 引用 |
| `predict_affinity` | 在已有复合物上运行 PRODIGY | 预测 Kd（M）、`delta_g_kcal_mol`、温度和报告引用，作为 Agent 证据 |
| `simulate_binding` | 正式 `compute.score`，复用同协议结构或先跑 ESMFold2，再跑 ipSAE | 冻结时将 `max.ipSAE` 写入 GP 评分快照，保留原始分项 |

Campaign 直接提交 `compute.score` 时也走同一正式计算路由。两种结构相关工具产物由 Agent 查询，湿实验纯化 Kd 由独立的实验回执提交。

看板的 **工具请求** 页每 5 秒刷新摘要，点击一批再读取逐项详情。Session 详情显示工具请求数、涉及的实际执行数、缓存命中与失败／不可用数。工具请求按批次计数，候选复用已有任务或阶段产物时记为命中。实际执行按执行 ID 去重，同一个物理步骤被结构预测、PRODIGY 和正式评分引用时，只计一次。报告及结构引用相对于 Hub 数据目录的 `compute/artifacts/`。

### 配置本机结构计算

在 Hub 环境安装 `Large-Discovery-Models[hub-structure]`。ESMFold2 使用已安装的独立 GPU 环境，PRODIGY 可使用独立 CPU 环境。复制 [路由模板](../config/hub/structure-tools.example.json)，把三个计算路由的 `target` 和 `config.profile` 指向同一个部署配置，再执行 `ldm-hub routes validate` 和 `ldm-hub routes apply`。一个 GPU 使用一个计算 worker 时，用 `ldm-hub serve --compute-workers 1 ...`。

部署配置由管理员保存在服务器。用实际路径和已确认的靶点构建体替换以下示例值。

```json
{
  "target": "example-construct-v1",
  "target_sequence": "<canonical target construct sequence>",
  "python": "/path/to/esmfold2/bin/python",
  "model_dir": "/path/to/esmfold2/checkpoint",
  "model_version": "<installed checkpoint release>",
  "gpu": 0,
  "ipsae_script": "/path/to/ipsae.py",
  "prodigy": "/path/to/prodigy/bin/prodigy",
  "prodigy_version": "2.5.1"
}
```

可选字段包括 `target_msa`、`seed`、`loops`、`steps`、`pae_cutoff`、`distance_cutoff`、`temperature_c`、`fold_timeout_s`。结构缓存以靶点、序列、模型标识、预测参数和输入资产摘要为键。界面评分参数与 PRODIGY 温度分别影响各自结果缓存。更新配置时使用新文件并重新应用路由，让已经受理的工作仍能读取原配置。配置文件、模型和产物都保存在仓库外。

用已有、双链的 ESMFold2 原生输入复现实机验收。A 链是与部署配置一致的靶点，B 链是已知参考 minibinder。

```bash
python -m tasks.minibinder.repro.accept_hub_structure_tools \
  --profile /path/to/construct-profile.json \
  --fixture /path/to/validated-complex-input.json \
  --out /path/to/new-acceptance-run
```

加 `--score-first` 验证冷缓存时直接提交 `compute.score`。两个顺序各用新目录。验收记录保存在 `acceptance.json`，包含 Hub 请求 ID、逐步骤执行 ID、评分报告及快照检查结果。

H20 隔离验收使用 [PDB 7OPB 的人 IL7R 参考复合物](https://www.rcsb.org/structure/7OPB)、GPU 4、单计算 worker 和两个逻辑 CPU。两次都用 seed 43、20 loops、200 sampling steps。每次分别执行一次 ESMFold2、ipSAE、PRODIGY，三条工具记录共命中两次已有结构。GP 快照各含一条与原始评分报告一致的 ipSAE。

| 调用顺序 | ESMFold2 | ipSAE | PRODIGY 预测 Kd | 账目（请求／执行／缓存／失败） |
|---|---:|---:|---:|---:|
| 先预测结构，再预测亲和力和正式评分 | 168.5 秒 | 0.805835 | 3.2 µM | 3／3／2／0 |
| 冷缓存先正式评分，再查询结构和预测亲和力 | 154.0 秒 | 0.806068 | 3.2 µM | 3／3／2／0 |

两次独立 GPU 推断的 ipSAE 相差约 0.00023。同一次运行内，三个工具引用同一份结构。H20 原始记录位于 `/Aidata/shared/ldm/antibody-poc/runs/hub-tools-i3eQWH/{smoke,score-first}/acceptance.json`。

看板验收用 51 条 mock 请求连接本地 HTTP 服务，在 DOM 中核对首页 50 条、次页 1 条、详情按需读取、来源筛选和 5 秒刷新。真实浏览器的渲染验收受当前测试环境限制。

### Rosetta 隐藏 oracle

在 H20 上部署官方 Rosetta 3.15 Linux amd64 单进程镜像，按用户确认的非商业用途运行。Docker 使用服务器配置的镜像源并校验内容摘要。无法直接获取时，从团队授权的内部机器传入同一镜像，校验传输包 SHA256 和镜像版本后导入。 [官方镜像](https://hub.docker.com/layers/rosettacommons/rosetta/serial-v3.15/images/sha256-588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064) · [许可](https://docs.rosettacommons.org/docs/latest/LICENSE)

```bash
image=docker.io/rosettacommons/rosetta@sha256:588a22e88da87790b44f3ef640072b1562b9605faa5f1b8435a7b4584f206064
docker pull --platform linux/amd64 "$image"
docker image inspect "$image"
```

从 [Rosetta 模拟路线模板](../config/hub/rosetta-simulation.example.json) 复制配置，替换靶点 ID 和结构配置文件路径。用 `ldm-hub routes validate` 和 `ldm-hub routes apply` 应用。结构预测、正式 ipSAE、辅助 PRODIGY 各有独立路由，两个实验项目可配置 `mock.rosetta`。旧的 `local.structure` 计算路由继续可用。模拟配置需要 `mock_enabled: true`，真实 CRO 配置使用人工回填路由。

Rosetta 从 ESMFold2 缓存取复合物，校验 A/B 链与序列，再运行一轮带起始坐标约束的 FastRelax 和 ref2015 InterfaceAnalyzer。`dG_separated` 的单位是 REU，越低越好。相同结构字节、镜像、精修协议与 Rosetta 种子共用一份分数。一个 worker 串行执行 Rosetta 作业，每个容器限两个逻辑 CPU 的算力。

模拟回执使用 `energy_center_reu` 和 `energy_scale_reu` 转换能量。初始默认值为 −20 和 10 REU，用于工程验收。上清回执以 logistic 概率采样布尔标签，定量回执用带噪的模拟 pKd 生成浓度或检测界限。回执标记为模拟来源，同一请求重试返回原回执。正式对照前用独立开发数据冻结转换参数。

Rosetta 原始 REU、精修结构和执行日志存放在 Hub 数据目录的 `oracle-private/`，管理员通过 SSH 查看。看板和 Agent 查询只返回模拟回执及复用状态。GP 的计算评分通道仍读取正式 ipSAE。

用已有 ESMFold2 阶段的 `completed.json` 带入缓存，启动一个新目录运行三路验收。

```bash
python -m tasks.minibinder.repro.accept_rosetta_oracle \
  --profile /path/to/construct-profile.json \
  --fixture /path/to/validated-complex-input.json \
  --fold-manifest /path/to/existing/esmfold2/completed.json \
  --routes config/hub/rosetta-simulation.example.json \
  --out /path/to/new-rosetta-acceptance
```

验收用同一参考候选走两个实验项目，检查隐藏分缓存复用。正式实验仍由 Campaign 管理轮次、配额和两阶段候选互斥。

### PRODIGY 模拟上清定性

用一个新 Hub 数据目录加载 [隐藏 PRODIGY 路由模板](../config/hub/prodigy-supernatant.example.json)，填入靶点 ID 和已部署的结构配置。`compute.score` 继续提供可见 ipSAE。`supernatant_binding` 走 `mock.prodigy`，同一靶点关闭公开亲和力路由。需要复用已有结果时，仅从其他运行带入 ESMFold2 结构缓存。

设 `q = −log10(Kd / 1 M)`，检出概率为 `sigmoid((q − tau) / s)`。模板的 `tau=6`、`s=0.5` 用于链路验收，对 100 nM、1 µM、10 µM 给出约 88%、50%、12% 的检出概率。模拟器用种子、靶点、规范序列、上清检测项和可选 `repeat_id` 固定抽样。同一条件下，各方法对同一序列收到一致反馈。可选的 `expression_fail_rate` 和 `qc_fail_rate` 默认均为 0，失败使用原有实验状态。

Hub 返回模拟来源及 `binding_detected`。原始预测 `Kd`、`delta_g_kcal_mol`、检出概率和执行回执由管理员在 `oracle-private/artifacts/` 查看。改变 `tau` 或 `s` 可复用原亲和力分。正式模拟先固定 `s`，再对独立开发集执行和正式实验相同的计算粗筛。在筛后拟送上清的名单上，求使平均检出概率达到 15% 的 `tau`，将 10–20% 作为预期阳性率范围。冻结参数后用独立候选验收，报告每轮和各随机种子的实际阳性率。较宽的灰区用同样方法重新校准，以便在接近的平均阳性率下比较。7OPB 单结构验收只验证结果回流，无法确定项目的 `tau`。

```bash
python -m tasks.minibinder.repro.accept_prodigy_supernatant \
  --profile /path/to/construct-profile.json \
  --fixture /path/to/validated-complex-input.json \
  --fold-manifest /path/to/existing/esmfold2/completed.json \
  --routes config/hub/prodigy-supernatant.example.json \
  --out /path/to/new-acceptance-run
```

H20 工程验收使用 7OPB 已有参考结构。标准 runner 的 LDM 与固定候选对照各入库一条模拟上清回执。同一序列跨方法的标签一致，附加重放请求复用原结果。两组及重放检查共执行一次隐藏 PRODIGY，LDM 快照只收到了 ipSAE。公开验收记录在 `/Aidata/shared/ldm/antibody-poc/runs/hub-hidden-prodigy-elo1y9/smoke-fixed/acceptance.json`。

### 隐藏 PRODIGY 六轮结构评分对照

人工选阈值前，用 `python -m tasks.minibinder.repro.reports.prodigy_distribution run` 在独立目录跑一批固定的 100 条。传入结构 profile、候选面板和已有计算缓存目录，默认 `--fold-workers-per-gpu 6`，以重复的 `--cpu-set` 为各 worker 指定 CPU。Hub 一次登记整批 ipSAE 请求，常驻 worker 复用已加载的模型。PRODIGY 只读已完成的结构并保存到私有记录。用该模块的 `render` 子命令生成分布图、逐条评分表和阈值预览。该批次在产出数据后结束，由实验负责人选定阈值。

```bash
python -m tasks.minibinder.repro.reports.prodigy_distribution run \
  --structure-profile "$STRUCTURE_PROFILE" --panel "$DEV_POOL" \
  --cache-from "$PREVIOUS_COMPUTE_ARTIFACTS" --out "$CALIBRATION_PANEL_DIR" \
  --fold-workers-per-gpu 6 \
  --cpu-set "$CPU_SET_0" --cpu-set "$CPU_SET_1" --cpu-set "$CPU_SET_2" \
  --cpu-set "$CPU_SET_3" --cpu-set "$CPU_SET_4" --cpu-set "$CPU_SET_5"
python -m tasks.minibinder.repro.reports.prodigy_distribution render \
  --report "$CALIBRATION_PANEL_DIR/distribution.json" --out "$FIGURE_DIR"
```

#### 六轮对照与历史自动校准入口

人工设置的 `log_kd_window` 使用隐藏 PRODIGY 的预测 Kd。在以 nM 表示的 Kd 上，10 nM 及以下返回 100% 的模拟检出概率，100 nM 及以上返回 0%，两者之间按对数插值。实验回执只回流抽样后的布尔结果。seed 42 的单种子对照可用 `prodigy_benchmark run --binding-window-nm 100 10 --seeds 42 --warmup 8 --between 4 --compute-batch 8 --quota 32`，并提供 `--calibration-panel` 排除已参与制定规则的序列。单卡运行时加 `--fold-workers-per-gpu 6` 和六个 `--cpu-set`。脚本 GP 固定 224 次公开计算请求。Pure DeepSeek 自行决定是否查 ipSAE，Hub 可为其未公开评分的送测候选在后台准备结构。每组固定 192 条模拟送测。运行目录保存规则、每组实际工具用量、各轮请求耗时，以及可传给 `search_report` 的 `report-plots.json`。

同一预测复合物的 ipSAE 是公开计算分，PRODIGY 只对模拟送测的候选生成隐藏参考。前三轮回传上清布尔结果，后三轮回传定量亲和力。定量回执在原始预测 pKd 上加标准差为 0.2 的高斯噪声，再按约 3.16 nM–3.16 µM 的范围返回数值或检测界限。两种回执共享原始评分缓存。同一个靶点和种子下，同一序列在不同方法中的模拟反馈一致。

正式入口以同一份结构 profile 配置 `local.ipsae` 和两条 `mock.prodigy` 路由。送测候选须有公开 ipSAE 计算结果，实验评分复用已保存的结构。运行期间公开接口只返回模拟回执。评测程序结束配对后从 `hub/oracle-private/` 读取原始分。绘图数据只含模拟读数及按轮聚合的隐藏分指标。

候选文件为含 `candidate_id` 和 `sequence` 的 JSON 数组，可以加 `family`。开发、验证和实验初始池分开。下方旧自动校准入口对开发及验证候选各计算 256 条 ipSAE，取前 32 条做隐藏评分。开发名单校准到 15% 模拟期望阳性率，验证通过 10–20% 才允许六轮。校准与正式运行都需使用同一结构 profile。

```bash
python -m tasks.minibinder.repro.benchmarks.prodigy_benchmark pilot \
  --structure-profile "$STRUCTURE_PROFILE" --initial-pool "$INITIAL_POOL" --out "$PILOT_DIR"
python -m tasks.minibinder.repro.benchmarks.prodigy_benchmark calibrate \
  --structure-profile "$STRUCTURE_PROFILE" --development "$DEV_POOL" \
  --validation "$VALIDATION_POOL" --out "$CALIBRATION_DIR"
python -m tasks.minibinder.repro.benchmarks.prodigy_benchmark run \
  --structure-profile "$STRUCTURE_PROFILE" --calibration "$CALIBRATION_DIR/calibration.json" \
  --initial-pool "$INITIAL_POOL" --profile-dir "$HUB_PROFILE_DIR" --profile "$DEEPSEEK_PROFILE" \
  --seeds 42 43 44 --out "$RUN_DIR"
python -m tasks.minibinder.repro.synthetic_mf.search_report \
  --report "$RUN_DIR/report-plots.json" --out "$FIGURE_DIR"
```

六轮默认每方法、每种子 416 次公开计算尝试和 192 次模拟送测。脚本 GP 和 Pure DeepSeek 在同一 Hub 上运行。上清使用模拟回执阳性率和基于隐藏分的期望阳性率。定量显示各轮回执散点、批末累计最低 Kd 和只测到界限的比例，同时汇总原始预测 Kd 的达标数。此前使用 `MockOracleV2` 的合成对照见 [合成实验报告](reports/minibinder/minibinder-heterogeneous-fidelity-mock-report.md#8-mock-v2-的校准与区分度)。

本次公开结构基准使用 IL‑7Rα。开发、验证和初始池分别从 32、32、31 条不同的已发表候选出发。保留序列并加入用于搜索的变体，保证三份名单没有重复序列。没有载入公开湿实验标签。[候选来源](https://github.com/adaptyvbio/rfdiff_il7ra/tree/4ecf4f5b731b0d6d57ff85e6a4c9c652ad4abd40/original_data) · [参考复合物](https://www.rcsb.org/structure/7OPB)

H20 冷缓存小试两条序列分别耗时约 137 秒和 132 秒，隐藏 PRODIGY 回执各约 2.6 秒。上清返回阳性，定量返回约 582 nM 的模拟读数。完整校准及六轮运行保存在 `/Aidata/shared/ldm/antibody-poc/runs/minibinder-prodigy-20261208-nyEtjP/`。

### 六轮计算粗筛与合单

用 [六轮检测计划](../config/minibinder/six_round_schedule.json)、公开 `compute.score` 的 ipSAE 路由和 CRO 实验路由。三组给标准 runner 设置同一 `--compute-screen-budget 64`、同一 `--handoff-dir` 和同一组 `--handoff-methods llm-ldm llm-pure third`，各进程的 `--method` 对应自己的组名。该上限按每轮不同序列的正式计算请求计，缓存复用和失败作业分别记账。正式使用前以项目靶点的吞吐小试冻结预算。

- 该段记录的是历史固定池粗筛流程；旧 `--model-config` 在线入口已退役。当前 GP 使用 [统一方法配置](../tasks/minibinder/README.md#正式方法与配置)，不要将其与历史固定预算流程混作同一方法。
- Pure Agent 用 `--llm-agent pure` 提交有序主名单和备选。第三组可用 `--candidates` 提供其按偏好排序的候选面板。已有 Hub 管理的真实 Agent 也可在运行 profile 中配置 `compute_screen_budget` 和 `screened_handoff`，后者包含绝对 `directory` 与三组 `methods`。
- runner 为每轮写入 `round-N-feedback.json`，记录进入本次决策的实验观测 ID。各组的短名单与决策记录位于共享目录的 `shortlists/`。三组齐备后在 `approved/` 发布跨组和跨轮去重后的名单，优先从各组自己的备选补齐。任一组备选不足时，该轮暂停在合单前。名单发布后，CRO 管理员仍通过 Hub 的实验交接功能操作。
- 六轮受限 session 的 Agent 时间预算累计研究时段，单独记录队列等待和湿实验等待。64 条规模的默认评分等待上限为 3 小时 33 分；可按实测吞吐用 `--simulation-wait-seconds` 调整。

用 compute-only 准备会话在等待 CRO 时预计算备选，或用三份实际项目候选面板做 64×3 吞吐小试。每组使用独立的准备会话和输出目录，Hub 会按同一序列与协议复用缓存。将同一候选面板用于后续设计会话即可重新读取这些计算产物。

```bash
python -m tasks.minibinder.repro.prepare_screening \
  --hub-url "$LDM_HUB_URL" --target "$TARGET_CONSTRUCT" \
  --session-id "$PREP_SESSION" --out "$PREP_DIR" \
  --panel "$CANDIDATE_PANEL" --schedule config/minibinder/six_round_schedule.json \
  --round 1 --budget 64
```

固定池消融先用种子生成 12 个不同长度的序列原型，再对原型做随机位点替换。六轮候选在启动时一次性生成，两组每轮共享同一批候选。GP 根据已回反馈从中选点。这个对照测的是固定候选池上的多保真选点，Agent 扩池和依据反馈生成新序列需要另行验证。`use_compute_score=false` 只关闭公开连续分进入 GP，其他反馈与选点口径一致。

合成上清默认以 15% 为校准目标。用 12 个独立开发种子，按每轮相同的候选池大小和配额取公开计算分最高的一批，在这些候选上拟合二元检测的 logit 偏移。两组和所有评估种子共用偏移及确定性抽样规则。每组、每轮的实际命中数由选点和回执决定。该设置只作用于这个 benchmark 的合成上清，保持合成定量反馈不变。

```bash
python -m tasks.minibinder.repro.synthetic_mf.screening \
  --out /path/to/new-screening-run --pool-size 64 --quota 32 --seed 42 \
  --target-supernatant-rate 0.15
```

H20 隔离验收用合成反馈跑了六轮完整合单。三组每轮各 32 条，共 576 条不同序列，各组回流 192 条有效模拟观测。另用 7OPB 缓存复核了 compute-only 入口及隐藏 PRODIGY 上清回执。合单验收记录见 `/Aidata/shared/ldm/antibody-poc/runs/hub-screening-fSEFzf/handoff-acceptance.json`。

外部 runner 和 Hub 创建入口都提交 `requirements`：task、版本、靶标、必需／可选评价。`POST /api/v1/tasks/check` 返回每项是否可用及原因。新 session 缺少必需路由时拒绝启动；可选能力不阻塞。查询不会触发实验或冻结路由；每次真正提交仍重新校验并冻结当前路由。已注册 session 恢复不因新路由关闭而丢失旧反馈，新请求则遵守新配置。仅登记旧目录用于监控时可以不声明评价需求。

```json
{"task":"minibinder","version":"1","target":"target-v1","required":["compute.score","supernatant_binding"],"optional":["purified_affinity"]}
```

将该对象保存为配置文件，可用 `ldm-hub tasks check requirements.json` 检查。第一版明确安装 minibinder 适配器；新增其他 task 仍需部署适配器和执行器，不能仅靠声明评价名获得可执行能力。

## 路由与模拟配置

平台先匹配评价类型和专用靶标，再使用 `*` 默认靶标。未知评价、重复规则、未安装 provider 以及未配置真实计算都明确拒绝。

```bash
ldm-hub routes validate config/hub/mock.json
ldm-hub routes apply config/hub/mock.json
ldm-hub routes show
```

`mock.json` 是全模拟；`hybrid.json` 是 mock 计算加合作方交接；`live.json` 是真实交接加未配置计算，绝不自动生成假评分。

`mock_enabled` 是配置文件的一部分，随路由共同版本化；看板仅提供通用配置文件校验与应用。关闭后拒绝新模拟请求，在途任务按冻结配置完成。手工回传演练使用 `feedback_source: "simulated"`，导入文件无法把它改成真实结果。路由修改只影响新请求；同一实验 ID 重试不重新路由；真实执行失败不回退为 mock。每次请求保存 provider、版本、路由版本、参数和 `is_mock`。混合流程另存 `design_sources`，保留候选曾使用 mock 评分的来源。

Mock 支持 `seed`、`scenario`（positive／unrelated／compute_misleading／fast_misleading）、延迟范围、失败率、缺失率、表达失败、QC 失败、Kd 区间、暂时故障次数及超时。重试复用原观察；`repeat_id` 区分独立重复测量。隐藏参考真值不进入 Agent 结果。

## 评估请求、管理员待办与交接清单

三个维度独立：**评价类型**（如计算评分、结合检测）、**交接方式**（Hub 自动提交、管理员手工交接）和 **流程状态**。手工交接可送到计算软件；实验检测也可由下游接口自动接收。第一版自动执行器是模拟实现，真实下游服务仍是扩展边界。

- **评估请求**：所有 session 的请求总账，展示评价、交接方式、目标、状态、来源及消费情况。流程为待交接 → 交接中／等待反馈 → 已反馈，也有失败／取消；已反馈不代表结合阳性。
- **管理员待办**：待整理的手工请求，按 session、轮次、评价、靶标、条件、接收方分组；可整组选、逐个选、跨 session 选。刷新保留选择、筛选和展开状态，新到请求不自动选中。
- **交接清单**：选定请求后形成的冻结清单，可下载、标记已交接和导入返回。清单生成后仍待管理员实际交出；标记后才显示等待反馈。“批次”只是 API 中这份清单的标识，不是 LDM 的固定轮次。

```bash
ldm-hub todos
ldm-hub requests list --delivery manual --state pending_handoff
ldm-hub requests show session-a.d000001.s0
```

按 session、轮次、靶标和条件选择待交接请求。不同实验条件分组；对外 CSV 隐藏方法名，内部 manifest 保留全部来源。

```bash
ldm-hub export --batch-id batch-001 --experiment-id session-a.d000001.s0 --experiment-id session-b.d000001.s0 --dedup --preview
ldm-hub export --batch-id batch-001 --experiment-id session-a.d000001.s0 --experiment-id session-b.d000001.s0 --dedup --out-dir /path/to/handoffs/batch-001
ldm-hub batches mark-sent batch-001
```

跨接收方选择使用 `export --group-by-destination`，先预览再确认，按目标生成不同编号清单；相同编号重试复用冻结映射。计算评分的手工清单与实验测量一样流转，但不可排 96 孔。重复下载用 `batches download <清单编号> --out-dir <设备目录>`。

`--plate96` 可选，自动分板且允许不满板；`--no-dedup` 保留独立样品。共测要求序列、靶标、明确条件和重复编号一致；缺少条件时不假定可共测。去重后不补齐；历史重复只提示，不复用旧结果。下载不等于合作方收到，需要单独标记交接。

候选 panel 每行可附 `conditions`（例如构建体、实验协议版本）及 `repeat_id`；这些内容会进入冻结的实验请求。`python -m tasks.minibinder export-cro`／`import-cro` 是同一 Hub CLI 的包装，使用 `--hub-url`、`--batch-id` 和请求 ID；旧多服务参数不再用于实时交接。

```bash
ldm-hub import results.csv --batch-id batch-001 --check-only
ldm-hub import results.csv --batch-id batch-001 --commit --report-ref report-001
```

手工计算返回使用 `outcome=completed/unavailable`、`compute_score`、`unit` 和 `direction=maximize`，单位必须符合冻结配置；不可用须说明原因。实验返回 CSV 以 `cro_sample_id` 匹配，支持 outcome、binding_detected、kd_value／unit／relation／lower／upper、reason；可传 `--column-map` 使用 WP03 列映射。

全文件校验后，测量和全部关联请求的回传记录在同一事务保存。缺行保持待返回；有效阴性不是缺失；失败必须有原因。重复导入幂等，矛盾终态拒绝覆盖。session 离线时反馈保留，恢复后通过原接口领取。“结果已保存”和“session 已消费”分别展示。

## 演练、恢复与可视化

```bash
ldm-hub demo --data-dir /path/outside/repo/hub-demo-new --path both
```

demo 要求仓库外全新目录。自动路径创建脚本化 sessions，经 HTTP 完成至少两轮，检查下一轮上下文含已有反馈。模拟返回文件仅由验收脚本生成，没有看板按钮或公开生成接口。

管理员验收在 LDM 设备的虚拟环境中执行：

```bash
python scripts/accept_hub_admin.py --cli "$(command -v ldm-hub)" --data-dir /path/outside/repo/hub-admin-acceptance
```

脚本扮演管理员，通过真实 CLI 完成配置、三 session 启动、待办查询、跨 session 选择、分接收方生成清单、下载、标记交接、预览导入、部分返回、幂等重放及冲突拒绝。三 session 消费第一轮反馈后继续第二轮；额外验证计算／实验与自动／手工的四种组合。返回数据明确为模拟，结果文件和完整 CLI 操作记录存于验收目录，不直接写数据库代替管理操作。

Hub 数据库拥有执行和交接记录；session 控制器拥有搜索历史。计算并发通过 `--compute-workers` 配置，外部等待不占计算容量。缓存按候选、靶标、评价、provider 版本、参数、接收目标、单位和模拟配置隔离；逻辑请求与物理执行分别统计。冻结评分不包含未完成任务，也不混合不兼容配置。

看板的「对比分析」页先勾选需要比较的 Session，支持搜索、按靶点筛选、全选筛选结果和清空。首次进入不自动选中所有实验。每个 Session 使用固定颜色，所选实验按相同靶点、检测条件、执行器版本与配置、反馈来源分面展示，避免混合不同评分协议。

- **逐轮上清命中率**：每轮按 Session 并排画柱，纵轴固定 0–100%，标注阳性数／有效二元回执数。待返回和质控失败分别列出，不计入分母。尚无有效回执显示「暂无结果」。
- **逐轮纯化定量散点**：每轮一个散点组，使用公开纯化回执中的 Kd，统一换算为 nM，并采用对数轴。圆点为精确值，向下／向上三角表示低于／高于检测界限，竖线表示双侧区间。短横线是精确值中位数，悬停可查看序列、样品、实验 ID 和原始单位及关系符。可勾选「显示批末累计最低精确 Kd」叠加批末阶梯线；此项默认关闭。

状态数量集中放入紧凑表格，逐轮计数和检测条件可展开。图表高度约 360 px，宽屏并排、笔记本窄屏或较多 Session 时上下排列，密集图可横向滚动。页面每 5 秒更新，也可点击「立即刷新」；刷新保留 Session 勾选、筛选、图例颜色、展开状态和滚动位置。隐藏 PRODIGY 原始分与检出概率不进入图表。

同一个独立测量被多个请求引用时只绘制一次。同序列的真实重复测量，只要测量 ID 不同就分别保留；跨检测项目的测量也分别记录。图中的模拟与外部回执明确标注，不能将模拟 Kd 解读为湿实验实测。

### 页面元数据与按需加载

浏览器总览使用 `/api/v1/overview`。请求、待办、session 和清单列表使用 `view=summary`，不传序列、原始结果、执行记录或清单映射；请求列表默认 50 条，最大 100 条，服务端筛选并返回 `next_cursor`。完整单条记录由 `/api/v1/requests/<id>` 按需读取。对比页的目录及紧凑总表仍使用 `/api/v1/comparisons?view=summary`；勾选之后才读取 `/api/v1/comparisons?view=rounds&sessions=<URL编码的JSON字符串数组>`。例如 `sessions=["gp-icm-local-seed42"]`。新增视图返回所选 Session 的逐轮计数、测量标识、序列、公开回执和 nM 换算值，保留旧汇总接口不变。

为更新正在执行实验的旧 Hub，新页面可识别尚未支持 `view=rounds` 的服务，临时使用既有 `/api/v1/requests?session_id=…` 只读接口投影相同统计。这样可先替换静态页面，运行中的实验和 worker 无需重启；下次服务加载新版后自动使用专用明细接口。兼容路径仅查询选中的 Session，浏览器和服务端投影有一致性测试。

比较页验收入口为 `scripts/check_hub_comparison.py`。使用 `uv run --no-project --with playwright python scripts/check_hub_comparison.py --output output/hub-comparison/fixture-ui` 检查双 Session 示例、上下界、区间、失败、待回、5 秒刷新、勾选与展开状态保留及宽屏／笔记本截图。可追加 `--requests <公开requests快照.json> --legacy` 验证已有回执和旧服务兼容路径。测试使用本地隔离只读服务，不发起评估。

待办分组只返回分组信息和数量，展开才读取当前页候选标识。跨页选择可使用分组 key、单条 ID 和排除 ID。`handoffs/preview-summary` 在服务端解析并冻结选择，返回计数和 `preview_token`；`handoffs/export-summary` 确认同一选择后形成清单。预览之后新增请求不加入该清单，选择改变必须重新预览。完整序列与映射只在下载 CSV／manifest 时传输。旧 CLI／完整 API 保持兼容。

页面切换取消过期读取；隐藏页面暂停轮询，上一轮刷新完成后再等待 5 秒，避免公网请求堆积。HTTP 支持 gzip 和经过认证的 ETag 条件读取。公网转发和设备地址仍完全由部署参数决定。

`tests/test_hub.py` 覆盖路由、缓存、任意数量交接、部分回传、冲突拒绝及恢复。旧 Unix socket 测试在 Linux 运行。Windows 测试用短临时目录，避免系统临时目录超过传统路径长度限制。

验收区分软件流程与科学效果：模拟流程不构成湿实验有效性证据；真实计算 provider 未配置时明确显示未配置。公网入口、凭证和实际设备可达性须在部署时另行验证。

## 用 CLI 链接历史数据库

Hub 可以只读链接服务器任意目录下、具有兼容 Experiment Service / Hub 表结构的 SQLite 数据库。路径在 **Hub 所在服务器**解析，不是上传 CLI 机器的文件。不启动原 session、模型或 worker，不重放请求。

```bash
ldm-hub --url http://127.0.0.1:46151 sources link deepseek \
  --db /absolute/path/to/results/hub/hub.sqlite3 \
  --session private_prodigy-42-pure --state completed
ldm-hub --url http://127.0.0.1:46151 sources list
ldm-hub --url http://127.0.0.1:46151 sources show deepseek
ldm-hub --url http://127.0.0.1:46151 sources unlink deepseek
```

`python -m ldm_tts.hub` 与 `ldm-hub` 等价。H20 另提供 `/Aidata/shared/ldm/antibody-poc/services/ldm-hub/ldm-hub` 包装命令，已设置环境与源码路径。

- `--session` 可重复，省略时链接库内全部 session。`--state` 可省略，默认使用数据库已有状态；缺少终态证据时显示历史状态未知，可由操作者声明 `completed`、`stopped` 或 `failed`。没有进程或没有待评请求不等于完成。
- API：`PUT /api/v1/sources/{name}`，请求体为 `{"db":"/absolute/path/hub.sqlite3","sessions":["session-id"],"state":"completed"}`；查询为 `GET /api/v1/sources`、`GET /api/v1/sources/{name}`；解除为 `POST /api/v1/sources/{name}/unlink`。
- 相同来源和配置重复链接幂等；同一数据库不能用多个别名重复计数，变更配置先解除再链接。来源注册保存在当前 Hub 数据库，重启后仍可查询。解除仅删除链接，不删除源文件。
- 看板 ID 为 `来源::原SessionID`，请求 ID 同样区分来源。Session、公开请求详情和对比页均可读取链接记录。链接不暴露源目录文件或隐藏 oracle 数据，不允许给历史 session 发新实验或工具任务。
- 使用 SQLite `mode=ro` 事务快照，支持源库 WAL；源文件缺失、权限不足或表结构不兼容时明确报错，不显示成零结果。链接本身不复制或修改源数据库。
- 已保存的完成／停止／失败状态不依赖心跳或 `run_dir` 是否存在。反馈消费只按已有入库证据计数，缺少证据显示“未知”。
- 对比按评分协议分面。存在协议内容 `fingerprint` 时忽略 profile 文件的物理路径，仍保留指纹、检测参数和种子；文件迁移不会把相同实验分成两个图。

### 2026-12-10 H20 验收

共享服务迁入 `/Aidata/shared/ldm/antibody-poc/services/ldm-hub/`，数据库为 `data/hub.sqlite3`。源码、评分 profile、初始候选及服务配置独立于旧实验目录。端口仍为 `46151`，通过 SSH 隧道访问 `http://127.0.0.1:46151/`。

DeepSeek 只读来源为：

```text
/Aidata/shared/ldm/antibody-poc/runs/minibinder-prodigy-20261208-nyEtjP/pure-seed42-repeat-PTPbzJ/results/hub/hub.sqlite3
```

已核对 DeepSeek 的 192 条模拟湿实验、32 条计算请求，以及共享库中 KG256 的 192 条模拟湿实验、256 条计算请求。两组进入同一上清／纯化比较面板；DeepSeek 源库 SHA256 在链接前后不变。KG256 原始 run 目录按要求删除，公开回执与完成状态仍保存在共享数据库。旧 GP、MES 和前瞻记录标记已停止，默认不列入比较目录。

迁移后保留 2,900 条原有成功记录。服务目录保存 `migration.json`、`history-acceptance.json`、`cleanup-manifest.json`、`source-hashes.json`。清理删除 7 个旧目录，没有建立旧 run 归档；共享结构缓存和 DeepSeek 原目录保留。

新版 `gp-icm-rollout-pessimistic-hit-seed42` 从原初始化开始，不导入旧训练历史：剩余轮次前瞻、256 次计算上限，第六轮按 100 nM 达标概率逐条选择，以 0.1 分位悲观 fantasy 组批。DeepSeek 不重跑。

本次 34 项 Hub、历史链接、比较页、工具路由与最后一批策略测试通过。真实页面在 1680 px 与 1366 px 宽度下检查了勾选、手动刷新、累计最低精确 Kd 和横向溢出。下图为链接历史数据后的实时页面；不是重跑 DeepSeek 的结果。

![历史 DeepSeek 与 KG256 同图比较](../assets/hub-history-comparison.png)

`tests/test_hub_sources.py` 覆盖幂等、路径验证、命名空间、分页、只读拒绝发单、重启恢复、缺失源报错、终态持久化及协议迁移。真实看板的只读 UI 检查：

```bash
uv run --no-project --with playwright python scripts/check_hub_comparison.py \
  --url http://127.0.0.1:46151 \
  --session deepseek::private_prodigy-42-pure \
  --session gp-icm-mfkg-v2-c4000-budget256-seed42 \
  --output output/hub-history-ui
```

## 长期通用评估服务设计（后续建设）

| 后端 | Hub 负责适配 |
|---|---|
| 人工写回 | 待处理项、页面录入／文件导入，校验后形成结果 |
| 下游服务 | 提交任务、保存远端 ID、轮询或回调、幂等恢复 |
| 固定命令 | 执行部署端预注册模板，参数作为数据输入，管理工作目录、超时、日志和产物 |
| 计算 provider | 版本化评分函数、资源配额、缓存和标准结果 |
| Mock | 同一生命周期下的确定性评分与故障注入 |

沿用执行器 `validate/start/poll/cancel` 及恢复能力声明。命令返回零不等于科学评估有效，仍需任务解析与校验。外部服务结果不明时先核对远端任务，不能无条件重复发起实验。

跨机器、远程 worker、不同任务适配和通用命令／下游服务执行器不在第一版实现。LDM 始终提交候选和评价需求，不负责执行地址、命令和回传细节；评价类型、版本、单位和来源仍然可见。


## 蛋白设计工具路由

Minibinder 新增 `design_binder` 和 `design_sequence`，仍经
`PUT /api/v1/tool-requests/{id}` 异步提交。目标来自 session 配置；生成请求不需要伪造
输入候选或空序列。每个输出尝试建立独立执行和产物记录。

- `GET /api/v1/design-tools?session_id=…`：安装状态、session 启用状态及尝试额度。
- `GET /api/v1/design-artifacts/{id}?session_id=…`：仅返回该 session 可访问的公开设计产物。
- 评分器、实验回执和设计产物各自保留定义；设计结果不会自动转为 GP 评分。

部署 profile、原生模型兼容性及真实验收记录见
[蛋白设计工具指南](../tasks/minibinder/protein_tools/README.md)。未安装或未验收的后端不能仅因出现在 catalog 中就宣称已调通。

## Boltz 多构象隐藏评分与并发

`mock.boltz_prodigy_worst` 为上清和纯化提供独立隐藏后端。相同靶点和候选分别用
Boltz-2 的固定种子 19、43、101 预测三个复合物，不使用设计姿势、模板或远程 MSA。
每份结构校验 A/B 链序列后分别运行 PRODIGY，以最大的 Kd（最弱结合）作为共同隐藏参考。
任一构象失败均使该次评估失败，不丢弃失败构象后聚合；重试可复用已经成功的阶段。
上清继续使用 100–10 nM 的对数概率窗口，纯化继续使用 pKd 噪声和检测界限。
模型、结构、原始分只保存在私有 oracle 目录，公开回执仅含相应实验测量。

路由与安装配置分别见 [路由模板](../config/hub/boltz-prodigy-worst.example.json) 和
[profile 模板](../config/hub/boltz-oracle-profile.example.json)。模板须填写已确认靶点序列和本机路径。
它与 `mock.prodigy` 是不同评分协议；不能混合解释为同一 oracle 下的方法优劣。

未启用资源调度时，Hub 的 `serve --oracle-workers N` 控制私有评分子进程并发，
默认1；Python入口对应 `running(..., oracle_workers=N)`。该旧模式按profile的
`gpu_pool`对每张卡加独占锁。一条候选的三个种子仍串行完成。

启用 `--resource-config` 后，由Hub统一分配GPU和资源租约，按session轮转并
同时检查显存、worker名额、CPU及主机内存。私有执行器上限也从资源配置推导，
不再被旧的 `oracle_workers` 参数限制。Boltz可配置共享同卡，设计池仍独占；
公开ESMFold2常驻池保留独立容量。每次实际启动前复核资源，不依赖显存除法推断安全并发。
2026-12-20的H20实测选择GPU7八并发，完整三构象评分约107.4条/小时，
相同八条冷缓存单并发基线约26.6条/小时。配置、适用范围及验收记录见
[Hub资源调度](hub-resource-scheduling.md)和
[实测资源配置](../config/hub/h20-resources.measured-20261220.json)。

可用以下入口做资源验收；它创建隔离 Hub，依次测试单条冷计算、两条并发、跨检测复用和
Hub 重启后的缓存，不启动 Agent 或正式六轮实验：

```bash
python -m tasks.minibinder.repro.benchmarks.boltz_oracle_resources \
  --out /path/to/probe --profile /path/to/boltz-oracle-profile.json \
  --initial /path/to/initial.json
```

输出包括逐秒 GPU/进程资源记录、HTTP 逐条回执和分阶段耗时。显存统计为采样峰值，
不是 CUDA 分配器的精确瞬时最大值；尚未实测的同卡多进程容量不能仅按显存除法推断。

### 三构象加权协议

`mock.boltz_prodigy_weighted` 使用与最弱构象版本相同的三构象物理缓存，
按弱到强将 pKd 以 0.6/0.3/0.1 加权。上清按 `min(1,10/Kd_nm)` 产生标签，
纯化沿用加权 pKd 的带噪、删失回执。B/Q 必须配置同一权重和结构协议。
公开亲和力路由仍禁止与该隐藏评分同时对相同靶点开放。
参数与缓存语义见 [Minibinder README](../tasks/minibinder/README.md#加权三构象隐藏评分2026-12-15)，
路由模板见 [weighted example](../config/hub/boltz-prodigy-weighted.example.json)。

### Session 别名与默认监控范围

在 **Sessions → 点击会话 → 显示别名／方法说明** 中编辑并保存。
勾选“从默认监控隐藏”后，会话从总览、默认会话列表及对比选择器移出；
在 Sessions 或对比页勾选“显示隐藏历史”即可再次查阅。
隐藏是显示设置，不停止运行、不删除请求、回执或缓存。停止运行仍须单独操作。

命令行同样可设置：

```bash
python -m ldm_tts.hub --url http://127.0.0.1:52414 sessions display \
  bo-portfolio-weighted-seed42 --alias 'BO｜Rollout选点' \
  --note '无 LLM；C/B/Q 名单比较；C32 增益 >0.1 才计算'
python -m ldm_tts.hub --url http://127.0.0.1:52414 sessions display SESSION_ID --hidden
python -m ldm_tts.hub --url http://127.0.0.1:52414 sessions display SESSION_ID --no-hidden
```

HTTP：`PUT /api/v1/sessions/{id}/display`，JSON 字段为 `alias`、`note`、`hidden`，
支持部分更新。别名上限120字符，说明上限1000字符；空别名恢复显示原 ID。
设置保存在当前 Hub，链接的历史数据库保持只读。别名不作为请求、缓存或预算标识；
恢复、重新注册及 Hub 重启不覆盖设置。界面搜索同时匹配别名、原 ID 和说明。
原始 `/api/v1/sessions` 和 CLI `sessions list` 仍返回全部登记记录；
摘要视图默认隐藏，`?view=summary&include_hidden=1` 返回完整列表。
对比摘要同样支持 `include_hidden=1`；原有 `exclude_comparison` 排除规则继续生效。

2026-12-17 当前加权三构象对照保留以下六组（seed 42、10 nM 达标口径）：

| 显示别名 | Session ID | 方法 |
|---|---|---|
| BO｜Rollout选点 | `bo-portfolio-weighted-seed42` | 脚本 BO；计算、上清和定量备选名单以 rollout 比较 |
| LDM Astra｜允许覆盖 | `ldm-gpt63-astra-max-overrideq32-weighted-seed42` | Astra 6.3 max 研究扩池；有效 Q 少于32条时允许覆盖湿实验名单 |
| LDM Astra｜GP名单 | `ldm-gpt63-astra-max-weighted-seed42` | Astra 6.3 max 研究扩池；GP 决定湿实验名单 |
| LDM DeepSeek｜GP名单 | `ldm-research-boltz-prodigy-weighted-seed42` | DeepSeek 研究扩池；GP 决定湿实验名单 |
| Pure Astra｜自主决策 | `pure-gpt63-astra-max-weighted-seed42` | Astra 6.3 max 自主计算与提交名单，无 GP |
| Pure DeepSeek｜自主决策 | `pure-deepseek-boltz-prodigy-weighted-seed42` | DeepSeek 自主计算与提交名单，无 GP |

覆盖版从第二轮起补充了 benchmark 语境说明，不能当作仅改变覆盖权限的严格消融。
默认隐藏：单构象版 `pure-deepseek-tools-seed42`、最弱构象版
`pure-deepseek-boltz-prodigy-worst3-seed42`、三个预检
`astra62-backend-preflight`／`astra62-pxdesign-check`／`deepseek-tools-preflight`，
以及已停止作废的 `pure-gpt62-astra-max-seed42`。

## 2026-12-19：独立结构评分与亲和力 C 通道

新增 `score_ipsae` 和 `local.esmfold2_prodigy`，公开 ESMFold2／Boltz 结构均可独立运行 PRODIGY。此页较早的 `compute.score=max.ipSAE` 描述适用于历史协议；新版接口、路由、单位和兼容边界见 [Minibinder 公开计算说明](minibinder-public-compute.md)。现有线上路由不会自动切换。
## 启动时限定跟踪的 Session

`serve --track-session ID` 可重复指定。省略该参数时跟踪全部已登记会话；指定时仅采集这些会话的运行状态，并在 Session、对比分析、请求、工具请求、待办和交接列表及汇总中使用同一范围。历史数据库仍完整保留，不写入或修改 Session 的 `hidden` 属性。`include_hidden=1` 也不会扩大启动范围。

```bash
python -m ldm_tts.hub serve --data-dir /data/hub --port 52414 \
  --track-session experiment-pure \
  --track-session experiment-ldm \
  --track-session experiment-bo
```

认证沿用 `LDM_HUB_TOKEN_FILE` 等既有配置。链接数据库的会话使用 `来源ID::会话ID`。程序接口为 `running(..., tracked_sessions=[...])`；`None` 表示全部，空列表表示不跟踪任何会话。`GET /api/v1/health` 的 `tracking` 字段返回实际范围。启动参数可以列出尚未登记的会话，登记后自动纳入。

这是监控范围，不是权限或任务取消机制。共享资源调度继续处理所有已接受的请求，已知 ID 的回执查询和历史详情仍可访问。更改跟踪列表需更新启动参数并重启 Hub；不会停止实验进程、删除数据或清理共享缓存。
