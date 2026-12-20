# Harness 单 turn 时限与无时限续跑

`turn` 是一次要求 Agent 完成提交的工作阶段，可能包含多次模型调用和工具等待。
它不是一次 HTTP 请求，也不等于整个六轮 session。

## 运行设置

启动宿主进程时设置环境变量：

```bash
LDM_HARNESS_TURN_TIMEOUT=off python -m ldm_tts.cli.runner <config.yaml>
```

`off` 同时关闭两处时限：宿主 `run_turn` 响应等待期限和 Pi 内部 prompt 工作循环期限。
两处均不创建 turn 截止时间，不用一个更大的常数冒充无限。
环境变量未设置或为 `configured` 时，保持原配置。其他值报配置错误。
此设置不依赖模型名称或接口协议。

初始化握手、关闭操作、单次 provider 请求和 bash 等工具的超时保持不变。
总模型调用额度、总活跃时间预算及运行监督器的总时限也保持不变。
运行记录 `turn-timeout-policy.json` 保存实际生效模式；冻结的初始提示和模型配置不改写。

## 已超时会话的恢复

已经写入超时失败标记的会话还需显式授权恢复指定 turn，沿用现有
`LDM_PI_RECOVER_TIMEOUT_TURN` 与实现版本校验流程。
恢复先修复历史状态，再继续保存的上下文，不删除失败标记来绕过恢复校验。
关闭 turn 时限后的恢复保留原工具权限，包括 bash。

2026-12-20，Pure Carbon R2
`pure-gemini4-carbon-high-astra-compact-affinity075-zeroenergy-r2-seed42`
从 `researcher_round_0001` 的已保存工作继续。保留原83次模型调用、约3669.8秒
已计活跃时间以及全部工具请求。总运行保护仍沿用原启动时间。
模型仍为 Carbon high，摘要仍为 Astra max；模型总额度4000，bash上限300秒，
总运行保护24小时。

本次恢复镜像基于该会话原 compaction 镜像，仅修改 turn 时限处理；保持摘要协议兼容。
部署与恢复记录位于云端
`/Aidata/shared/ldm/antibody-poc/runs/carbon-turn-timeout-20261220/`。

恢复时另遇到旧 `macsg.sock` 代理上游失效，摘要请求未能建立连接。
已将原有7897转发服务恢复到其健康检查发布的 `current.sock` 上游，并验证
Google 与 Astra 网关的 TLS 连接。失败调用仍保留计账，未重置调用台账。
这次网络修复不改变主模型、摘要模型或实验数据。

## 验证

### 指定 turn 的临时调用额度

人工批准继续提交时，可在运行目录保存 `llm-budget-overrides.json`：

```json
{"per_turn": {"researcher:researcher_round_0001": 160}, "reason": "用户要求完成首轮提交"}
```

键为 `profile_id:turn_id`，值为该 turn 累计调用上限，不是新增调用数。
此文件在恢复时读取，仅覆盖指定 turn；总调用数、分轮预算、时间预算和已有记账
仍然有效。冻结的模型配置不改写。临时指令通过原生 Pi `SessionManager`
追加用户消息，并单独保存操作记录；不手改模型输出或代替 Agent 生成名单。

摘要传输失败的续跑也必须经过原生压缩：对带有
`ldm_harness_transport_error` 的压缩失败，恢复时重新请求摘要，只有新压缩节点
成功提交后才解除阻塞。再次失败时保留原历史和失败标记；不将内容拒绝或其他
错误当作网络故障。Carbon R2 的对应恢复镜像为
`ldm-pi-harness:compaction-transport-resume-20261220`，仍沿用原模型与调用记账。
历史恢复相关13项测试通过，包含再次断网、没有提交摘要以及成功提交三种路径。

- Python 宿主、容器及客户端相关测试49项通过。
- TypeScript 编译通过；两项针对性测试通过。
- 实际 Pi prompt 循环测试：关闭时限后允许工作跨过原截止时间；配置模式仍触发超时。
- 云端恢复镜像中重跑上述两项测试通过。
- 测试验证控制接口仍保留超时，且运行时覆盖传递到 sidecar 并记入文件。
