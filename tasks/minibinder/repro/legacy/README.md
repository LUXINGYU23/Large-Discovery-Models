# 历史离线方法

手写 Laplace、固定池、旧单条 rollout 在此保留离线模型与数值复现。正式 `bo/`、`core/` 不导入本目录。

- `models.py`、`coregionalization*.py`：旧 Laplace / ICM / LMC。
- `model_selection.py`、`acquisition.py`：旧固定池选择；`model_shared.json` 为其历史设置。
- `panel_bo.py`：旧有限候选池信息门控。
- `policy_simulation.py`、`rollout_stop.py`：旧单根动作前瞻。
- `../synthetic_mf/`：合成消融与局部/分箱信息目标；共用 GP、核和 mock 已提取。

这些不是受支持的在线入口。精确复现旧 Agent+GP / 连续松弛及其命令，请使用提交 `f6cc5b35`。正式方法入口见 [任务 README](../../README.md)。
