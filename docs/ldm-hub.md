# LDM Hub：运行监控与统一评估服务平台

LDM Hub 独立于 LDM session 运行，统一接收计算评分和实验测量，按平台配置路由，记录反馈，并提供 CLI 和看板。Evaluation Router 是路由模块；Virtual LIMS 描述人工实验交接能力，不是平台的全部范围。

## 当前能力与边界

Hub 与 CLI 部署在 **LDM 真正运行的设备** 上；管理员 SSH 登录该设备操作，个人电脑只通过浏览器访问公网看板。第一版对接该设备上的 `minibinder`：40–100 个标准氨基酸的单链候选、结合二分类及带界限的 Kd。它不等同于完整 VH/VL 抗体设计工具。候选生成、GP 和采集函数仍由任务负责。

- 多 session 注册、基于预设创建、摘要监控及按需过程浏览。
- 计算与湿实验共用 `/v1/experiments`，分开执行通道与预算。
- `mock.compute`、`mock.lab`、`manual.external`（兼容 `manual.cro`） 执行器；`unconfigured` 表示真实计算尚未配置。
- 任意数量实验交接，可选共测去重和 96 孔分板；不固定三方法、32 个或六轮。
- 路由、模拟配置、执行来源、结果导入均由平台控制；没有专用 Mock 按钮或开关命令。

真实结构预测／对接、远程 worker、多任务通用部署尚未实现。演示是工程闭环验证，不代表真实抗体结合成功。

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
ldm-hub sessions create experiment-a --preset mock-ldm --rounds 2 --quota 4
ldm-hub sessions list
ldm-hub sessions show experiment-a
ldm-hub sessions stop experiment-a
```

`mock-ldm`、`mock-pure` 是不调用真实 LLM 的脚本化流程预设，分别使用现有 GP／采集选择与公开评分直接选择。它们不会自行开启平台 mock。脚本 Agent 等待共享计算队列的默认上限为 300 秒；外部 runner 可通过 `--simulation-wait-seconds` 调整，超时后用原运行目录恢复会复用已有请求。`candidate-panel` 使用给定的 `--candidates` 和 `--schedule`，启动时冻结输入副本。

### 真实研究 Agent

`llm-ldm` 和 `llm-pure` 使用真实 Pi 研究 harness。前者为主研究 Agent 与四个分支，经 shared GP / k-mer / UCB 选择；后者由一个持续研究 Agent 直接提交名单。两者均可登记新序列，调用 Hub 计算评分，并在收到实验反馈后继续下一轮。模型来源与评估来源独立：真实 LLM 可以使用模拟评分，但界面和结果仍标记评分为模拟。

管理员在 Hub 数据目录的 `profiles/<名称>.json` 安装配置，网页只选择配置名。必需项为 `base_url`、`model`、`api_key_env`（或设备上的 `api_key_file`）、`sidecar_image`、`cache_root`、`guest_runtime`、`target` 和 `task_description`。不支持配置内直接写 `api_key`。`guest_runtime` 使用 `PiGuestRuntime` 的四个字段：`image_ref`、`recipe_sha256`、`rootfs_size`、`install_policy`。按现有 Pi 构建流程构建 `tasks/minibinder/resources/harness/image`；配置必须指向已经构建并校验的 minibinder guest。

可选项包括 `reference_candidates`、`schedule`（assay/quota 列表）、`model_settings`、`thinking`、`candidates_per_branch`、`max_candidates_per_round`。配置中的实验计划优先于创建页面的轮数和配额。目标和任务说明由配置确定，页面的脚本靶标输入不覆盖真实任务。

预算默认每 session 最多 32 次模型请求，每次最多 4096 输出 token，累计墙钟 2700 秒，每研究 turn 600 秒。配置项分别为 `max_provider_calls`、`max_output_tokens`、`wall_time_seconds`、`turn_seconds`。总调用额度按计划轮数均分，为后续反馈迭代保留额度；可用 `max_calls_per_turn` 限制单个研究 turn，用 `tool_budgets` 配置工具调用次数。多分支研究需要为主 Agent 和各分支预留调用，默认额度不保证任意计划完成。

调用前持久化授权；新的 provider 请求（包括使用新请求编号的重试）计入预算，同一授权编号和内容的重复校验不重复扣减。恢复不重置开始时间或调用数量。额度到期保留记录，不自动转为脚本或随机候选。计算工具对快速返回合并等待最多两秒，较慢任务仍返回任务编号并异步查询。

```bash
ldm-hub sessions create research-a --preset llm-ldm --profile minibinder-study --rounds 2 --quota 2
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

这与 Agent 工具注册是两层：task 在自己的 harness 中注册 `simulate_binding(candidate_ids)` 等工具及其说明；工具客户端把调用转成评价请求。Hub 不生成 Agent 提示词，也不根据执行器名称给 Agent 增加工具。`submit_designs` 仍负责候选选择，控制器再提交实验请求。

```mermaid
flowchart LR
  T[Task 注册 Agent 工具] --> C[Task 客户端：候选＋评价类型＋靶标]
  C --> H[Hub 校验任务评价契约]
  H --> R[按平台路由选择执行器]
  R --> F[统一状态／结果／来源]
  F --> P[Task 解析后交给 Agent 或控制器]
```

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

看板按 session、靶标、条件、执行器及来源分组比较，展示有效数、缺失、失败、阳性率、Kd 和迭代结果。界限值不当作精确值，共享测量不当作独立重复。摘要每 5 秒读取；对话与分支只在打开时读取注册目录内的文本。

### 页面元数据与按需加载

浏览器总览使用 `/api/v1/overview`。请求、待办、session 和清单列表使用 `view=summary`，不传序列、原始结果、执行记录或清单映射；请求列表默认 50 条，最大 100 条，服务端筛选并返回 `next_cursor`。完整单条记录由 `/api/v1/requests/<id>` 按需读取。图表使用 `/api/v1/comparisons?view=summary` 的聚合计数、Kd 分箱和轮次统计，不传逐测量数值数组。

待办分组只返回分组信息和数量，展开才读取当前页候选标识。跨页选择可使用分组 key、单条 ID 和排除 ID。`handoffs/preview-summary` 在服务端解析并冻结选择，返回计数和 `preview_token`；`handoffs/export-summary` 确认同一选择后形成清单。预览之后新增请求不加入该清单，选择改变必须重新预览。完整序列与映射只在下载 CSV／manifest 时传输。旧 CLI／完整 API 保持兼容。

页面切换取消过期读取；隐藏页面暂停轮询，上一轮刷新完成后再等待 5 秒，避免公网请求堆积。HTTP 支持 gzip 和经过认证的 ETag 条件读取。公网转发和设备地址仍完全由部署参数决定。

`tests/test_hub.py` 覆盖路由、缓存、任意数量交接、部分回传、冲突拒绝及恢复。旧 Unix socket 测试在 Linux 运行。Windows 测试用短临时目录，避免系统临时目录超过传统路径长度限制。

验收区分软件流程与科学效果：模拟流程不构成湿实验有效性证据；真实计算 provider 未配置时明确显示未配置。公网入口、凭证和实际设备可达性须在部署时另行验证。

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
