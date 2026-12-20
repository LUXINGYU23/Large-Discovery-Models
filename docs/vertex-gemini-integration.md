# Vertex Gemini 接入与验收

2026-12-17。接入 Minibinder 的 Pure Agent 与 Research LDM 共用 Harness；本次仅做接口与工具会话验收，没有启动六轮实验。

## 配置

配置模板：[vertex-gemini-profile.example.json](../config/hub/vertex-gemini-profile.example.json)。使用 OpenAI 兼容协议：

```json
{
  "base_url": "https://aiplatform.googleapis.com/v1/projects/gemini-api-svc-261214/locations/global/endpoints/openapi",
  "model": "google/gemini-4-carbon",
  "wire_api": "chat_completions",
  "provider_auth": "google_api_key",
  "api_key_file": "/Aidata/shared/ldm/antibody-poc/private/vertex-gemini-api.key",
  "thinking": "high"
}
```

Harness 转发至 `/chat/completions`，用 `x-goog-api-key` 请求头鉴权，不发送 Bearer，不在 URL 写入密钥。该请求头已在本项目端点实测；不将此结论泛化为所有 Vertex 身份认证方式。密钥文件在 H20 以 `0600` 保存，配置只引用路径。

`thinking=high` 映射为 `reasoning_effort=high`。2026-12-17 的工具验收使用此档位；2026-12-18 的补充档位实测见下文。Chat 协议用 `max_tokens` 控制输出额度。额度过小时可能全部用于推理，从而出现 HTTP 200 但没有可见答案；普通连通性测试用 1024，工具验收用 4096。

## H20 安装位置

隔离部署目录为 `/Aidata/shared/ldm/antibody-poc/deployments/vertex-integration-20261217`，其中 `profiles/` 已安装以下配置。配置文件名中的小数点改为下划线，以满足 runtime profile 名称约束；实际模型 ID 保留小数点。

| Profile 文件 | 实际模型 ID | 验收范围 |
|---|---|---|
| `vertex-gemini-4-neon.json` | `google/gemini-4-neon` | 普通请求与完整 Agent 工具会话 |
| `vertex-gemini-4-carbon.json` | `google/gemini-4-carbon` | 普通请求与完整 Agent 工具会话 |
| `vertex-gemini-4-hydrogen.json` | `google/gemini-4-hydrogen` | 普通请求 HTTP 200、非空答案 |
| `vertex-gemini-4-argon.json` | `google/gemini-4-argon` | 普通请求 HTTP 200、非空答案 |
| `vertex-gemini-3_8-flash.json` | `google/gemini-3.8-flash` | 普通请求 HTTP 200、非空答案 |
| `vertex-gemini-3_5-flash.json` | `google/gemini-3.5-flash` | 普通请求 HTTP 200、非空答案 |
| `vertex-gemini-3_1-pro-preview.json` | `google/gemini-3.1-pro-preview` | 普通请求 HTTP 200、非空答案 |

使用这份部署的 runner，给现有实验配置增加以下覆盖即可选择 Carbon；Neon 替换文件名。Hub 路由、靶点、六轮协议及 session ID 仍由具体实验配置指定。

```text
--set args.agent-profile=/Aidata/shared/ldm/antibody-poc/deployments/vertex-integration-20261217/profiles/vertex-gemini-4-carbon.json
```

2026-12-18 已将共享 Hub 升级到此部署，并将七份配置安装到 Hub 的 `profiles/`，可在网页模型配置列表中查看。升级前做了数据库副本验收与备份；保留2446条实验记录、路由版本10及共享计算缓存。旧 Hub 和其六个空闲结构 worker 已退出，新 Hub 按原配置管理 worker，按需加载。服务继续监听本机52414端口。

## 代理、签名和记账

H20 对 Google 的访问依赖本机 HTTP 代理。此部署显式设置 `sidecar_network=host`、`provider_proxy_url=http://127.0.0.1:7897`。Harness 容器启用 Node 的环境代理，同时对 `localhost`、`127.0.0.1`、`::1` 设置直连，保留内部授权代理。默认配置仍使用 bridge，不自动改变其他运行的网络。该设置只作用于 sidecar 的模型传输，不向 Agent guest 开放网络工具。

Google 的思考工具调用需要原样回传不透明的 `thought_signature`。当前固定的 Pi SDK 0.85.1 未处理 OpenAI 兼容响应中的这一扩展字段，因此增加了可重复执行、检查源码匹配的兼容补丁 `harnesses/pi/patch-google-chat.mjs`：将签名存入 SDK 的 `ToolCall.thoughtSignature`，在后续请求中恢复 `extra_content.google.thought_signature`。签名随会话序列化、恢复和分支保存；不伪造签名，也不使用跳过验证的占位值。SDK 升级导致补丁不匹配时构建失败，要求重新审查。

Google 本次响应将可见 completion 与 reasoning 分开给出。记账使用 `max(completion_tokens, total_tokens - prompt_tokens)` 记录全部输出，reasoning 作为其中的子集；OpenAI 原有口径不重复加 reasoning。输入缓存仍为输入的子集。模型调用预算包含重试，并与实际评分请求分开统计。

## 验收与边界

Neon、Carbon 的隔离 Agent 流程为：给定参考序列 → `register_candidates` → 读取工具结果 → `submit_designs` → 宿主校验并保存冻结节点。验收不调用 ipSAE、PRODIGY 或设计模型。最终检查全部 provider 交换的 HTTP 状态，不能仅凭提交成功忽略中间失败。

此前验收发现工具回传丢失签名导致 HTTP 400；记录保留在隔离目录，最终验收使用修复后的 `ldm-pi-harness:vertex-chat-sig2-20261217`。对应代码测试覆盖鉴权、原协议兼容、输出设置、token 统计、签名序列化回传及代理配置。

最终结果见 [机器可读验收记录](assets/vertex-gemini-20261217/acceptance-summary.json)：Neon 3次模型请求全部 HTTP 200，无修复；Carbon 授权6次，其中5次完成并返回 HTTP 200，另1次在180秒验收 turn 内超时，随后通过1个修复 turn 完成。修复版没有再出现签名 HTTP 400。云端运行配置仍使用3600秒 turn 上限。两个验收 Hub 均为零评估请求、零评分任务；运行产物未检出 API key 明文。Python 回归50项、Harness TypeScript 回归28项通过。

`gemini-nano-banana-3` 未做图像生成验收，也未注册为文本 Agent。其他五个文本模型尚未逐个验证工具循环。账户赠金余额和“95 美元硬停”未独立核验，LDM 的调用次数限制不等价于账单金额限制。

## 2026-12-18：思考档位与正式运行

Neon 的 Chat 端点实测 `low`、`medium`、`high`、`xhigh` 均返回200和非空答案；`minimal` 返回400。`none` 也返回200，但仍产生14个推理 token，不能解释为关闭思考；`max` 返回200，但未证实其对应比 `xhigh` 更高的模型档位。非法值对照返回400。[原始实测](assets/vertex-gemini-20261217/thinking-levels-20261218.json)

官方将 Carbon 定位为复杂长程工作的旗舰，其正式档位为 `low`、`medium`、`high`；Neon 与 Hydrogen 额外支持 `xhigh`。不同模型的档位名称不能作为模型能力排名。[Google Gemini 4说明](https://docs.cloud.google.com/gemini/platform/models/start/get-started-with-gemini-4)

用户指定使用旗舰及 Pure Agent，因此本轮选择 **Gemini 4 Carbon / high**。运行配置为 [pure_gemini_carbon.yaml](../config/minibinder/pure_gemini_carbon.yaml)，不是 Research LDM，不使用GP。

| 项目 | 本轮配置 |
|---|---|
| Session | `pure-gemini4-carbon-high-weighted-seed42` |
| 看板别名 | `Pure Gemini 4 Carbon · high` |
| 随机种子与协议 | 42；前三轮上清、后三轮纯化，每轮32条 |
| 选点 | Agent自主生成、决定计算、提交名单 |
| 计算与回执 | 真实ipSAE；原有加权多构象PRODIGY（最弱到最强权重0.6/0.3/0.1） |
| 达标参数 | 10 nM |
| 预算 | 4000次模型请求；每turn最多128次；计算保护上限100000；设计额度64 |
| 超时与输出 | 每turn3600秒；活跃时间86400秒；bash300秒；每次输出16384 tokens |
| 运行目录 | `/Aidata/shared/ldm/antibody-poc/runs/gemini-carbon-weighted-20261218/` |
| Hub升级记录 | `/Aidata/shared/ldm/antibody-poc/deployments/hub-vertex-20261218/upgrade-complete.json` |

启动已确认进入第一轮研究，首次模型请求HTTP 200；这不是六轮完成报告。模型profile、启动命令与CPU分配分别保存于运行目录的 `carbon-profile.json`、`launch.json`。共享Hub的旧会话和缓存不作为本轮额外训练反馈。

### R1 停止与明确模拟背景的 R2

R1 随后在第一轮的历史压缩请求中收到 `finish_reason=content_filter` 并停止，尚未提交湿实验名单。它未启用模拟 benchmark 背景说明；不能据此认定这是过滤的原因。旧会话保留，别名改为 `Pure Carbon high · R1已停止`。

用户要求明确提供背景后重跑。Pure Agent 已接入共享的可选说明，profile 增加：

```json
"research_benchmark_context": {"models": ["google/gemini-4-carbon"]}
```

系统提示、每轮输入和修复 turn 均明确：这是比较模型与算法的计算序列优化 benchmark，定性和定量回执由模拟 oracle 产生，不创建 CRO 订单。靶点、优化目标、工具权限及正常校验不变，隐藏评分不向模型提供。更改说明不得恢复旧会话，须新建 session。相关回归测试18项通过。

新会话 `pure-gemini4-carbon-high-weighted-seed42-r2` 使用同一模型 `high` 档、六轮协议及预算，从空历史启动。看板别名为 `Pure Carbon high · 模拟背景明确 · R2`。独立代码部署在 `/Aidata/shared/ldm/antibody-poc/deployments/carbon-benchmark-context-20261218`；启动记录与 profile 位于 `/Aidata/shared/ldm/antibody-poc/runs/gemini-carbon-benchmark-20261218`。

已核对 R2 实际发出的第一条 provider 请求：系统消息和用户消息都包含模拟 oracle 说明，`reasoning_effort=high`；前三次已完成请求均为 HTTP 200。核对时处于第一轮研究阶段，尚非六轮完成验收。

R2 后续也在历史摘要阶段收到 `content_filter`，停在第一轮。随后按用户确认接入独立摘要 profile：新 session `pure-gemini4-carbon-high-astra-compact-weighted-seed42` 使用 Carbon/high 主 Agent 和 Astra/max 摘要，从空历史启动。配置、协议互换测试和真实长历史验收见 [Pi 独立摘要模型](pi-compaction-profile.md)。该新运行是明确记录的混合模型配置，R1、R2 的失败记录保留。
