# 运行与交付

在计算节点使用提交快照运行；记录代码 commit、配置、实际模型版本、镜像、种子、线程数、起止时间与 diff 结果。现有自动化从本地工作树调用 `scripts/remote_run.sh`，以独立快照在 H20 执行并显示 `HEAD` 和真实 `REMOTE_RC`。例如：

```sh
scripts/remote_run.sh --threads 4 --timeout 5400 -- bash scripts/smoke_clean.sh
scripts/remote_run.sh --threads 4 --timeout 5400 -- python -m pytest -q
```

## 依赖与镜像

Python 3.12，项目依赖见 `pyproject.toml`（Harbor 0.27.0、numpy、PyYAML、aiohttp），还需 LDM 的 `ldm_tts` 和 Discovery Suite；`scripts/remote_run.sh` 使用本仓 LDM、准备 Discovery Suite 缓存及 venv。需 Docker、Compose、KVM、Pi 0.85.1 及 Gondolin guest 缓存。H20 禁用 GPU，限制线程数并使用 nice；远程入口处理这些设置。

- d085 评分镜像 `ldm-discovery-bench100:d085`：由 Discovery Bench 环境提供；本仓无构建脚本。
- d085 黑盒基础镜像 `ldmrl-blackbox:d085` 和 agent `ldmrl-dev-agent:d085`：`scripts/build_agent_image.sh`，以前述评分镜像为基础，剥离评分器后构建 agent。
- sidecar `ldm-pi-harness:ldmrl-<本仓 commit 前 8 位>`：`scripts/build_sidecar_image.sh`，固定 Dockerfile 为 `scripts/sidecar.pinned.Dockerfile`；版本依实际构建的仓库提交变化。
- d085 Gondolin guest：`scripts/build_guest.sh`；配方与元数据在 `src/ldm_rl/cases/dev_d085/guest/`，构建缓存默认 `/Aidata/shared/xingyulu/ldm-rl/cache/gondolin`。本仓 d313 配置尚未提供完整的镜像和 guest 构建流程。

教师 TTS 设置 `LDM_TTS_SIDECAR_IMAGE`、`LDM_TTS_GUEST_TASK_ID=dev_d085`、`LDM_TTS_GUEST_DIR=src/ldm_rl/cases/dev_d085/guest`、`LDM_TTS_GUEST_CACHE`、`LDM_TTS_KEY_FILE`。真实教师 key 文件约定为 H20 `/Aidata/shared/xingyulu/ldm-rl/secrets/deepseek_api_key`；只传文件路径，不把密钥写入命令、日志或产物。Episode 学生端点必须是已启动的记录代理地址，代理也从 key 文件读密钥。假模型冒烟自行创建临时假 key、假端点和代理，无真实调用。

## 入口及续跑

```sh
python -m ldm_rl.cli campaign --case src/ldm_rl/cases/dev_d085/case.yaml --run-dir "$DATA_ROOT/campaigns/dev_d085/run" --endpoint "$TEACHER_ENDPOINT" --resume
python -m ldm_rl.cli export-tree --run-dir "$DATA_ROOT/campaigns/dev_d085/run" --output "$DATA_ROOT/tts_export/dev_d085/run"
python -m ldm_rl.cli export-snapshots --run-dir "$DATA_ROOT/campaigns/dev_d085/run" --output "$DATA_ROOT"
python -m ldm_rl.cli pipeline --cases src/ldm_rl/cases/dev_d085/case.yaml --sampling tts --teacher-endpoint "$TEACHER_ENDPOINT" --student-endpoint "$RECORDING_PROXY_ENDPOINT" --data-root "$DATA_ROOT" --run-id run --reward measured --gpus 0 --from-stage campaign --through-stage reward
```

`campaign` 初次运行去掉 `--resume`；中断后加上。pipeline 按 campaign、export、sample、reward、train 运行，`--from-stage` 选择起点，`--through-stage` 选择终点；已完成 campaign、episode 和奖励复用，导出可安全重做。`--sampling sequential` 先用教师从 r0 组采（教师端点须为记录代理）、结算生成 r1，再由学生组采；需 r1 已达到 GP 最小观测数。奖励选 `qei_single`、`qei_marginal` 或 `measured`，后者自动结算并要求已有 incumbent。用同一 run ID 从 reward 续跑可追加其他类型。训练尚未接入；训练阶段必须提供 `--train-cmd '实际训练命令'`，其环境包含 `LDM_RL_DATA_ROOT`、`LDM_RL_RUN_ID` 和 `CUDA_VISIBLE_DEVICES`。未配置时非零退出。调用方负责训练命令自己的续跑和完成判断。

## 数据与限制

数据根包含 `campaigns/<case>/<run>/` 原始教师运行、`tts_export/<case>/<run>/` 四表、`snapshots/<case>/<run>/r*/` 与 `snapshots/index.jsonl`、`tasks/`、`episodes/<run>/<snapshot>/<group>/`、`groups/<run>/<snapshot>/<group>/`、`rewards/<run>.jsonl`。只导出 GP 可用且剩余额度足够的快照；r0 没有 incumbent，不能计算 measured。未知评估结果不会自动重试，需人工处理。不要复用 run ID 改变配置。导出的 TTS 表引用原始运行的绝对路径，迁移时需保留或重导出。

`smoke_clean.sh` 在新建空目录执行上述 pipeline，使用两轮 d085 TTS（每轮 k=2，保证第二轮 GP 有两次观测）、导出、m=2 组采以及三种奖励；脚本只验证假模型与现有评分镜像。两 case 的 SFT/RL 权重回采、真实训练命令、第二 case 的完整运行环境属于后续交付，尚未完成。


学生捕获代理须与本地记录代理串联：`--student-endpoint` 指向捕获代理，
`--student-recording-endpoint` 指向其前面的本地记录代理。记录中的 `capture.session_id`
区分 case、快照、组、路径和补采次数；`rollout_id` 保留训练框架标识。直接捕获仅供测试，
必须显式设置 `LDM_ALLOW_DIRECT_CAPTURE=1`。中断的未完成目录会保留为
`p<i>-a<k>.interrupted-<n>`，重试从干净目录开始。

从原始代理记录重建 episode 调用表（会覆盖派生的 `calls.jsonl`，不改原始记录）：

```sh
python -m ldm_rl.cli rebuild-calls "$DATA_ROOT/episodes"
```

训练前 pipeline 核对每组全部路径的补采终态及所选奖励，未完成的组不会进入训练；
确认的基础设施失败路径排除，策略失败路径保留。`--reward all` 计算三种正式奖励。
串行采样在下一快照剩余额度不足以送评 k 个候选时停止。
