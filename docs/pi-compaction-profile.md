# Pi 独立摘要模型

`compaction_profile` 让研究模型与历史摘要模型分别配置。它适用于 Pure Agent 和 Research LDM；没有该字段时仍使用原来的同模型压缩。配置按 provider 协议处理，不根据厂商或模型名选择实现。

在主模型 runtime profile 中加入：

```json
"compaction_profile": "summary-profile.json"
```

相对路径以主 profile 所在目录为基准。摘要配置示例见 [compaction-profile.example.json](../config/hub/compaction-profile.example.json)。该文件只提供模型传输设置，不需要研究工具、任务或 guest 配置，也不能继续引用另一份 `compaction_profile`。

| 设置 | 规则 |
|---|---|
| `base_url`、`model` | 摘要模型独立设置 |
| `wire_api` | `responses` 或 `chat_completions`，与主模型可不同 |
| `provider_auth` | `bearer` 或 `google_api_key`，与主模型可不同 |
| `api_key_file`／`api_key_env` | 通过秘密通道传给 sidecar；文件相对路径以摘要 profile 为基准 |
| `thinking` | `off`、`minimal`、`low`、`medium`、`high`、`xhigh`、`max`；必须由所选端点支持，不静默降级 |
| `context_window` | 必须显式声明；启动检查能否容纳主模型的待压缩历史及输出预留 |
| `max_output_tokens` | 默认16384；独立于主模型输出上限 |
| `timeout_seconds` | 默认300秒，覆盖本次摘要及重试 |
| `provider_request_body` | 可附加普通采样设置，不能覆盖模型、消息、工具、思考档位或输出上限 |

两路传输运行在同一个 sidecar 网络环境中；主 profile 的 `sidecar_network` 和 `provider_proxy_url` 作用于该进程。部署时必须验证两个端点均能访问。

## 调用、预算和恢复

普通研究请求使用主模型；原生 Pi 压缩 hook 使用独立的摘要 SDK 模型和 `/compaction` 路由。摘要仅整理当前可见历史，不取得实验服务工具，不产生新设计。模型不会因为另一模型拒绝而自动切换。

摘要调用、重试和恢复均走原有预算授权，共享 session 总调用上限。每条授权及 provider 交换记录增加 `purpose`、`model`、`wireApi`；turn 结束时的 `provider-usage.json` 按模型和用途汇总 token。输入缓存和思考 token 分别是输入与输出的子集，不重复加总。

成功并完整返回的摘要才写入压缩节点。拒绝、内容过滤、空摘要、超时和无法修复的输出截断会保留原始历史并阻止继续派发。代理在发出每条摘要请求前，估算该请求中的文本（包括摘要指令和上一份摘要），再加上该请求的输出预留和安全余量。Pi 将历史和当前轮前缀分开发送时，两条请求分别检查。估算值记录在 provider 日志中。这个估算仍依赖文本字节数，实际 token 计数以模型端点为准。

有效的主／摘要模型配置保存为 `provider-configuration.json`；sidecar 的初始化指纹也包含摘要设置。恢复时改变配置会被拒绝。节点快照会冻结摘要 profile，凭据仍是外部引用；子 session 不依赖可变的来源摘要配置。

## 验收与实验标注

自动测试覆盖两种协议的四种主／摘要组合、跨端点认证隔离、拒绝、超时、截断、容量不足、预算及恢复统计。真实 smoke 入口为 `harnesses/pi/dist/compaction-smoke.js`：通过标准输入接收配置和凭据，只执行通用文件审计、长历史压缩及恢复后的读取操作，不连接实验服务。

使用独立摘要模型的实验必须标注两种模型。例如“Carbon 主 Agent＋Astra 摘要”，不能作为单模型 Carbon 的 token 或性能结果。

## 2026-12-18 实测

独立镜像 `ldm-pi-harness:compaction-profile-20261218` 的47项 TypeScript 回归通过；云端92项相关 Python 测试已逐项通过（初次90项通过，补齐部署包清单及旧夹具模型字段后，剩余2项通过）。本机包含 NumPy 的扩展回归因本地原生库中止，改在 H20 隔离测试目录完成；这些测试没有操作共享实验数据库。

真实验收使用 Carbon `high` / Chat / Google API key 与 Astra `max` / Responses / Bearer。Astra 输入120307 tokens，约18秒完成摘要；Carbon 随后读取文件，重新打开会话后再次读取成功。整个验收约85秒，共5次调用，零实验评分请求。原始统计见 [acceptance.json](assets/compaction-profile-20261218/acceptance.json)。这是一个长输入实测点，不代表已测得模型的最大上下文容量。

新六轮 session 为 `pure-gemini4-carbon-high-astra-compact-weighted-seed42`，看板别名 **Pure Carbon high · Astra摘要**。已核对运行 manifest 的两种模型与协议，以及首条实际研究请求的 Carbon/high 和模拟 benchmark 说明。启动时仍处于第一轮研究；自然触发压缩与六轮完成状态须按运行记录继续核对，不能由 smoke 成功推断全部实验成功。

### 容量检查修复与原会话恢复

第一轮第二次摘要被本地容量检查误判：旧检查使用主会话的249862 tokens，而非实际送入摘要的历史片段。修复将检查移到每条序列化摘要请求，分别记录输入估算、输出预留和安全余量。已持久化的这类本地容量错误允许重新摘要，但只有新摘要成功提交才能解除暂停；拒绝和内容过滤不会因此自动放行。

恢复同时修正了 JSON 上下文字段重排引起的 turn 指纹不匹配。逐项确认身份、历史范围和消息内容相同后，复用保存的原始消息文本；真实内容变化或原始摘要校验失败仍拒绝恢复。相关 TypeScript 回归和新增 Python 恢复测试通过。

本会话部署修复镜像 `sha256:dc26a031002808b3a5db9019459e845e65df3df7a95e3824c64ba31877fe8452`，保留原模型、预算、公开历史及请求台账。云端部署与恢复记录位于 `deployments/compaction-capacity-fix-20261218/deployment.json` 和 `runs/carbon-astra-compaction-20261218/capacity-fix-resume.json`。

北京时间2026-12-18 14:14:41，恢复摘要成功提交，日志记录 `history_repaired`。实际摘要输入32142 tokens、输出2911 tokens，耗时50.5秒；随后主模型发起下一次研究请求，累计模型调用27次。此时仍为第一轮研究，不代表六轮完成。
