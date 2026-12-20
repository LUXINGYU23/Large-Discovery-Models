# PXDesign 部署依赖修复与验收（2026-12-20）

## 问题与修复范围

Carbon 的一条 PXDesign 请求返回了此前缓存的基础设施失败：
`ModuleNotFoundError: No module named 'tasks.antibody'`。
原始执行使用 `vertex-integration-20261217` 部署，该目录遗漏了 PXDesign
worker 所调用的 `tasks.antibody.tools.complex_screening.pxdesign` 模块。
这不是模型拒绝、显存不足或无有效结合的评分结果。

从已有完整部署 `ldm-zero-energy-20261220` 按文件校验和补入四个文件：

- `tasks/antibody/__init__.py`
- `tasks/antibody/tools/__init__.py`
- `tasks/antibody/tools/complex_screening/__init__.py`
- `tasks/antibody/tools/complex_screening/pxdesign.py`

本次未改变设计算法、模型权重、路由参数或运行中的 Agent 配置。
仓库 `pyproject.toml` 的 wheel 和 sdist 文件清单已包含这些模块；遗漏发生于旧云端部署。
以后部署裁剪包时，应在**实际 worker 解释器和实际部署目录**中执行导入检查，不能只核对主 Hub 环境。

## 失败缓存处理

仅修复 job `sha256:8fbdb9bfaf23a699d7a10055a3b358dfb159f41ba81cfa252023d22beb490bbb`
的基础设施失败缓存。操作前核对该 job 的所有关联请求均已失败、没有在途执行，
并取得 worker 文件锁和数据库事务锁。

原 worker 目录、失败日志与缓存状态另存到修复记录目录；清除缓存的 failure 标记，
使今后的新请求可以重新执行。两个既有 FAILED 回执和原执行计数均保留，
没有向 Carbon 注入新候选或修改已读反馈。Hub 审计事件为
`compute_failure_cache_repaired`。

## 验收

已使用实际 `pxdesign311` 解释器验证 wrapper、worker 和原生推理库导入，
确认安装版本为 `pxdesign==0.1.0`、`pxdbench==0.1.2`。

真实验收通过正常 Hub 队列提交，使用独立 session
`pxdesign-deployment-acceptance-20261220`，请求 ID 为
`pxdesign-deployment-acceptance-20261220.compute.design`。
该 session 不加入正式实验的跟踪列表，结果不进入 Agent/GP 的训练历史。
验收参数为一份 65 aa 设计，seed 为 20261220。

真实推理已成功：Hub 返回 `SUCCEEDED`，产生并通过校验的 65 aa 骨架，
完整设计阶段耗时约 61.1 秒（不含排队），未复用已有产物。
产物 ID 为 `24195ed6eea0e2651dda014c3fae3a9a3042bc06dbe97bdc164f5ec01337d4dd`。
PXDesign 此入口提供骨架，不将其称为已经完成序列设计的候选。
重复提交同一请求返回相同成功结果，物理执行次数仍为 1。

## 记录位置

云端操作记录：
`/Aidata/shared/ldm/antibody-poc/runs/pxdesign-deployment-repair-20261220/`。
其中 `deployment.json` 保存复制文件的 SHA-256，`native-import-check.json`
保存原生导入检查，`cache-repair.json` 保存缓存修复前状态及关联回执，
`acceptance-request.json` 和 `acceptance-artifacts.json` 保存独立验收请求与产物标识。
`acceptance-summary.json` 保存成功状态、耗时及幂等重试检查。

## Carbon 检查点恢复

按用户选择，将旧 Carbon 停止并保留，从 `round-01-design_start` 完整检查点
创建恢复分支 `pure-gemini4-carbon-high-astra-compact-affinity075-zeroenergy-r2-seed42`。
使用统一 `ldm_tts.session fork/run` 机制；不在原会话中截断或改写工具历史。
核对初始候选、六轮计划、模型与摘要 profile、实验目标的文件校验和与检查点一致。
该节点尚无研究上下文、模型调用或观测，新分支不继承节点之后的产物与反馈。
物理缓存继续由 Hub 共享，但需要新分支自行请求，才形成它可见的工具结果。

新分支保持 Carbon high、Astra max 摘要和路由版本 12。
Hub 启动参数的跟踪列表已用新分支替换旧 Carbon；其余四个正式会话继续跟踪。
恢复操作、来源节点及启动记录位于上述云端目录中的
`carbon-checkpoint-recovery.json` 和 `carbon-recovery-launch.json`。
