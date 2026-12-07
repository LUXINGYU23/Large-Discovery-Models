# LDM Hub：运行监控与统一评估服务平台

LDM Hub 独立于 LDM session 运行，统一接收计算评分和实验测量，按平台配置路由，记录反馈，并提供 CLI 和看板。Evaluation Router 是路由模块；Virtual LIMS 描述人工实验交接能力，不是平台的全部范围。

## 当前能力与边界

第一版对接同机 `minibinder`：40–100 个标准氨基酸的单链候选、结合二分类及带界限的 Kd。它不等同于完整 VH/VL 抗体设计工具。候选生成、GP 和采集函数仍由任务负责。

- 多 session 注册、基于预设创建、摘要监控及按需过程浏览。
- 计算与湿实验共用 `/v1/experiments`，分开执行通道与预算。
- `mock.compute`、`mock.lab`、`manual.cro` 执行器；`unconfigured` 表示真实计算尚未配置。
- 任意数量实验交接，可选共测去重和 96 孔分板；不固定三方法、32 个或六轮。
- 路由、mock 开关、执行来源、结果导入均由平台控制。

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

从仓库根目录运行，Python 需安装根项目和 minibinder 依赖。数据目录必须在源码仓库外。

```powershell
python -m ldm_tts.hub serve --data-dir F:/Research/LDM-data/ldm-hub --port 52400
```

打开 `http://127.0.0.1:52400`。默认本机绑定。设置 `LDM_HUB_TOKEN` 后，CLI、session 和页面使用同一令牌；不将令牌写入命令参数或版本库。可通过 `--tls-cert`、`--tls-key` 使用受信任证书，客户端不关闭证书验证。

CLI 默认连接本机 52400；可设置 `LDM_HUB_URL` 或在子命令前传 `--url`。

连接关系：外部 runner 带 `--hub-url` 主动注册；Hub 创建的 runner 自动带连接信息；登记旧目录只能查看数据，不能自动接管不支持 Hub 的旧 runner。

```powershell
python -m ldm_tts.hub sessions create experiment-a --preset mock-ldm --rounds 2 --quota 4
python -m ldm_tts.hub sessions list
python -m ldm_tts.hub sessions show experiment-a
python -m ldm_tts.hub sessions stop experiment-a
```

`mock-ldm`、`mock-pure` 是不调用真实 LLM 的脚本化流程预设，分别使用现有 GP／采集选择与公开评分直接选择。它们不会自行开启平台 mock。`candidate-panel` 使用给定的 `--candidates` 和 `--schedule`，启动时冻结输入副本。

停止通过 session 目录内的持久化停止请求让 runner 协作退出，不删除数据、不撤销已交接实验。外部进程不能通过 Hub 停止。Hub 重启不重新启动已有 session；同一 ID 重复创建被拒绝，过期心跳标记为陈旧，不能当成完成。

Hub 客户端对查询、幂等提交及 session 注册提供短暂断线重连（runner 默认 30 秒）；管理端创建／导入等操作不会盲目自动重放。长时间停机后，应以原运行目录和配置恢复外部 runner；已接受请求及反馈留在 Hub 中。主动停止的 Hub session 不自动重启。

外部 runner 示例：

```powershell
python -m tasks.minibinder.ldm_task.procedure --hub-url http://127.0.0.1:52400 --campaign-id external-a --method my-agent --backend wet --target-construct HSA-v1 --out-dir F:/Research/LDM-data/external-a --candidates candidates.json --schedule schedule.json
```

计划格式为 `[{"assay":"supernatant_binding","quota":8}, ...]`；配额为任意正整数。实时看板不再通过 runner 的 `--dashboard-port` 启动。独立 mock/dry 服务继续用于旧测试和基准。

## Task 如何注册评价工具

task 定义“评价是什么”，执行器定义“如何执行”，路由定义“当前交给谁”。Agent 的 `simulate_binding` 等工具仍由 task 提供，但通过 Hub 请求计算。

安装入口是 `ldm_tts.hub.registry.installed_tasks()`；当前 task 适配位于 `tasks/minibinder/hub_adapter.py`。注册包含 task／版本、评价类型、输入规范、校验器、结果解析、指标单位与方向、失败含义和已安装执行器。

```powershell
python -m ldm_tts.hub tasks list
python -m ldm_tts.hub routes show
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

将该对象保存为配置文件，可用 `python -m ldm_tts.hub tasks check requirements.json` 检查。第一版明确安装 minibinder 适配器；新增其他 task 仍需部署适配器和执行器，不能仅靠声明评价名获得可执行能力。

## 路由及 Mock 开关

平台先匹配评价类型和专用靶标，再使用 `*` 默认靶标。未知评价、重复规则、未安装 provider 以及未配置真实计算都明确拒绝。

```powershell
python -m ldm_tts.hub routes validate config/hub/mock.json
python -m ldm_tts.hub routes apply config/hub/mock.json
python -m ldm_tts.hub mock on
python -m ldm_tts.hub mock status
python -m ldm_tts.hub mock off
```

`mock.json` 是全模拟；`hybrid.json` 是 mock 计算加合作方交接；`live.json` 是真实交接加未配置计算，绝不自动生成假评分。

开启 mock 不改写其他路由。关闭后拒绝新 mock 请求，在途任务按冻结配置完成。路由修改只影响新请求；同一实验 ID 重试不重新路由；真实执行失败不回退为 mock。每次请求保存 provider、版本、路由版本、参数和 `is_mock`。混合流程另存 `design_sources`，保留候选曾使用 mock 评分的来源。

Mock 支持 `seed`、`scenario`（positive／unrelated／compute_misleading／fast_misleading）、延迟范围、失败率、缺失率、表达失败、QC 失败、Kd 区间、暂时故障次数及超时。重试复用原观察；`repeat_id` 区分独立重复测量。隐藏参考真值不进入 Agent 结果。

## 实验交接及返回

按 session、轮次、靶标和条件选择待交接请求。不同实验条件分组；对外 CSV 隐藏方法名，内部 manifest 保留全部来源。

```powershell
python -m ldm_tts.hub export --batch-id batch-001 --experiment-id session-a.d000001.s0 --experiment-id session-b.d000001.s0 --dedup --preview
python -m ldm_tts.hub export --batch-id batch-001 --experiment-id session-a.d000001.s0 --experiment-id session-b.d000001.s0 --dedup --out-dir F:/Research/LDM-data/handoff/batch-001
python -m ldm_tts.hub batches mark-sent batch-001
```

`--plate96` 可选，自动分板且允许不满板；`--no-dedup` 保留独立样品。共测要求序列、靶标、明确条件和重复编号一致；缺少条件时不假定可共测。去重后不补齐；历史重复只提示，不复用旧结果。下载不等于合作方收到，需要单独标记交接。

候选 panel 每行可附 `conditions`（例如构建体、实验协议版本）及 `repeat_id`；这些内容会进入冻结的实验请求。`python -m tasks.minibinder export-cro`／`import-cro` 是同一 Hub CLI 的包装，使用 `--hub-url`、`--batch-id` 和请求 ID；旧多服务参数不再用于实时交接。

```powershell
python -m ldm_tts.hub import results.csv --batch-id batch-001 --check-only
python -m ldm_tts.hub import results.csv --batch-id batch-001 --commit --report-ref report-001
```

默认 CSV 以 `cro_sample_id` 匹配，支持 outcome、binding_detected、kd_value／unit／relation／lower／upper、reason；可传 `--column-map` 使用 WP03 列映射。

全文件校验后，测量和全部关联请求的回传记录在同一事务保存。缺行保持待返回；有效阴性不是缺失；失败必须有原因。重复导入幂等，矛盾终态拒绝覆盖。session 离线时反馈保留，恢复后通过原接口领取。“结果已保存”和“session 已消费”分别展示。

## 演练、恢复与可视化

```powershell
python -m ldm_tts.hub demo --data-dir F:/Research/LDM-data/hub-demo-new --path both
```

demo 要求仓库外的全新目录。自动路径创建两个脚本化 session，经真实 HTTP 完成至少两轮，检查第二轮上下文含第一轮反馈。交接路径启动两个真正的候选 panel runner，经过导出、mock CSV、预览、确认和控制器消费；第一轮消费后才产生第二轮请求，两轮各验证共享样品回传。`batches mock-csv` 的测试身份持久化，即使删除 CSV 的 mock 列也不能变成真实反馈。

Hub 数据库拥有执行和交接记录；session 控制器拥有搜索历史。计算并发通过 `--compute-workers` 配置，外部等待不占计算容量。缓存按候选、靶标、评价、provider 版本、参数和 mock 配置隔离；逻辑请求与物理执行分别统计。冻结评分不包含未完成任务，也不混合不兼容配置。

看板按 session、靶标、条件、执行器及来源分组比较，展示有效数、缺失、失败、阳性率、Kd 和迭代结果。界限值不当作精确值，共享测量不当作独立重复。摘要每 5 秒读取；对话与分支只在打开时读取注册目录内的文本。

`tests/test_hub.py` 覆盖路由、缓存、任意数量交接、部分回传、冲突拒绝及恢复。旧 Unix socket 测试在 Linux 运行。Windows 测试用短临时目录，避免系统临时目录超过传统路径长度限制。

2026-12-07 验证：Windows Hub 专项 16 项通过；Linux Hub、实验服务、异步控制器、采集接口与 minibinder 回归共 241 项及 7 个子测试通过，1 项依赖可选 Torch 的采集测试因环境未安装而跳过。两条演示各完成两轮；真实浏览器验证了路由、创建 session、导出／下载、导入、图表筛选和按需记录读取。以上均为工程验证，未接通真实结构预测／对接 provider，也不构成湿实验有效性证据。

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
