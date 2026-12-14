# Minibinder 蛋白设计工具接入与验收记录

日期：2026-12-14。代码位于 `antibody-poc-wet` 工作区。此记录区分接口实现、原生模型验收和 Agent 验收，不把工具名称登记或 mock 测试算作真实模型通过。

## 1. 接入范围

新增统一的 `design_binder`、`design_sequence`、`list_design_tools`、`tool_status`、`get_artifact`。十个后端共享 Hub 队列、会话额度、幂等请求、缓存、产物索引及工具看板。模型在各自环境中运行，Agent 不能传入 shell 命令、宿主路径或模型权重路径。

```mermaid
flowchart TD
    Main[持久主 Agent：研究计划] --> Branch[四个研究分支]
    Branch --> Tool[设计工具：生成骨架／序列]
    Tool --> Hub[Hub：任务路由、额度、排队、缓存]
    Hub --> Native[安装的原生模型]
    Native --> Artifact[产物 ID、序列、结构类型及来源]
    Artifact --> Check[宿主：准入、去重、产物与序列匹配]
    Check --> Pool[研究候选池]
    Pool --> GP[GP：选择实验名单]
    Pool --> Compute[主会话决定的正式 ipSAE 计算]
    Compute --> History[公开评分历史]
    History --> GP
```

设计工具不自动产生 GP 观测，不绕过主会话的 ipSAE 决策，也不占用湿实验名额。Pure Agent 通过同一桥接接口获得这些工具。原有 ESMFold2、ipSAE 与亲和力路由保留；隔离验收没有启用公开 PRODIGY。

## 2. 原生验收状态

靶点为项目的 `il7ra-7opb-public-benchmark-v1`。输入是现有任务中与 196 aa 靶点序列一致的预测结构，不是替换成上游示例靶点。此次每个生成请求为 60 aa、一个输出尝试。

| 后端 | 原生结果 | 已验证的用途 |
|---|---|---|
| RFdiffusion3 | 通过 | 原生 200 步生成靶点条件骨架 |
| PXDesign | 通过 | 原生生成骨架；不虚构成熟序列 |
| BoltzGen | 通过 | 原生结构生成＋inverse folding，返回序列与结构 |
| Genie 3 | 通过 | 原生生成 Cα 骨架；随后由 ProteinMPNN CA 模型设计序列 |
| ProteinMPNN | 通过 | 完整骨架和 Cα 骨架两条路径；固定靶点链 |
| SolubleMPNN | 通过 | 使用 soluble 权重在完整骨架上设计序列 |
| SolubleCaliby | 通过 | 原生模型和 Potts 采样，固定靶点链 |
| RFdiffusion | 通过 | Complex_base 权重、原生完整 50 步 GPU 推理；约 104.45 秒返回 60 aa 骨架 |
| Proteina-Complexa | 通过 | 官方生成模型＋autoencoder，400 步原生单次生成，返回完整骨架和序列 |
| FreeBindCraft | 暂时禁用（用户确认） | 官方环境要求驱动 ≥575.57.08；当前 H20 为 550.163.01，未更改共享驱动 |

这九条成功路径均运行了真实模型，没有以随机序列或其它模型替代。通过表示技术链路成功，不表示产物具有实测结合活性。BoltzGen 这次没有运行其全部后处理筛选；Complexa 使用 single-pass，不包含 AF2 奖励引导的优化流程。

RFdiffusion 的首次 CPU 验证超过 30 分钟时限，记录为失败。最终使用独立的 Python 3.11、PyTorch 2.3.1、DGL 0.9.1 CUDA 11.7 环境，通过 ctypes 接口和独立 CUDA 运行库执行，没有更改共享驱动。其首次 CUDA 内核编译耗时不包含在上述 104.45 秒中；编译缓存已持久保存，缓存空间上限为 4 GiB。

Genie 3 产物保留 `backbone_atoms=CA`。完整骨架序列模型会拒绝这种输入，ProteinMPNN CA 权重单独校验；不通过补造坐标伪装完整结构。

FreeBindCraft 驱动要求来自其[官方安装说明](https://github.com/cytokineking/FreeBindCraft#installation)。不兼容的后端没有注册为可用路由。RFdiffusion 的 binder 权重类型依据[官方模型说明](https://sites.google.com/omsf.io/rfdiffusion/reference-docs/model-checkpoints)，没有用 monomer 权重代替。

## 3. Agent 与 Hub 验收

隔离 Hub 位于 H20 本机 `127.0.0.1:52412`，数据目录为
`/Aidata/shared/ldm/antibody-poc/runs/design-tools-integration-20261214/hub`。
此次没有修改正在使用的公共 Hub 数据库或重跑六轮实验。

真实 DeepSeek 会话 `protein-design-deepseek-check` 使用持久主会话和四个研究分支，每支验收一条候选。四支均通过提交校验，共得到四条不同的、可追溯至原生设计产物的序列。其工具记录覆盖能力查询、设计请求、异步状态查询和产物读取；一次错误使用查询 ID 后，Agent 使用返回的请求 ID 完成重试。

宿主另取其中一条设计序列，经同一 Hub 的 `simulate_binding` 送入真实 ESMFold2 与 ipSAE，得到 **ipSAE=0.53874**：结构预测约 133.4 秒，ipSAE 约 0.73 秒。它验证设计产物能够进入既有正式评分链路，不是结合活性的验收。这次检查不把生成结构直接冒充 ESMFold2 评分协议的产物。

| 检查 | 结果 |
|---|---|
| 当前 Hub/研究/工具相关回归测试 | H20 63 项通过（74.93 秒）；本地工具与 Hub 子集 12 项通过 |
| Agent 四分支候选提交 | 4/4 通过 |
| 跨 session 产物访问 | 拒绝 |
| 引用产物与提交序列不一致 | 拒绝，报告对应候选行与字段 |
| 同请求重试、冲突参数、额度耗尽 | 已覆盖 |
| Hub 重启后的结果查询 | 已覆盖 |
| BoltzGen 跨轮物理缓存 | 相同种子与协议命中同一 artifact，约 2.85 秒返回 |
| Genie Cα → ProteinMPNN CA | 真实模型通过 |
| ProteinMPNN 批量输出与固定残基 | 2/2 真实输出通过，B 链第 1、2、60 位保留 |
| 设计序列 → ESMFold2/ipSAE | 真实模型通过 |
| Python wheel 打包 | 通过，包含新适配器、PXDesign 依赖入口和 Agent 工具扩展 |

机器可读结果见 [acceptance.json](assets/protein-design-tools/acceptance.json)。该文件保留调试失败记录、成功记录与缓存命中，失败调试请求不被删除以制造全部成功的统计。

## 4. 工程与使用约定

- 所有后端枚举与工具 schema 来自同一 catalog；通过运行参数启用后端和 session 总设计额度。
- 每条输出尝试分别记账，包括失败和物理缓存命中。重复提交同一个请求不会重复扣额度。
- 正式评分与设计产物分别持久化；工具输出不包含隐藏 oracle 数据。
- 模型路径、权重哈希、协议版本、种子和父产物可追溯。Agent 提交的是 artifact ID，不是任意文件路径。
- GPU 2–5 用于此次设计验收，GPU 6 用于独立折叠评分。常驻折叠进程与设计进程应使用分开的 GPU 配置。
- 工具成功不保证符合赛事全部新颖性约束；候选仍需经过项目原有的最终送测审核。

安装 profile、运行参数、缓存和产物引用规则见[工具操作指南](../../../tasks/minibinder/protein_tools/README.md)。完整轨迹与模型权重保留在云端运行目录，不加入 Git。

本次新增的 [research_protein_tools.yaml](../../../config/minibinder/research_protein_tools.yaml) 只启用已通过原生验收的后端；继续使用现有 research、GP 和六轮协议。启动时仍须显式提供 Hub URL 与模型 runtime profile。没有在本次工具验收中启动新的完整六轮实验。

验收数据库、原生日志、安装 profile、模型权重及编译依赖保存在上述云端部署目录和各 profile 指定位置。该目录目前承载隔离工具服务，不能按普通已结束 smoke run 删除。机器可读记录包含九个原生环境的版本、权重哈希及源码校验值；FreeBindCraft 未安装为可用路由。下一次完整实验应使用带这些适配器的新部署，并为同一 Hub 配齐现有评分和实验回执路由。
