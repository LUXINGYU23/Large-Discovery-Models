# Minibinder 公开计算工具与低保真评分

## 接口与信息归属

新版正式 C 通道使用 **ESMFold2 复合物结构＋PRODIGY**。结构置信度 ipSAE 是独立工具输出，不是 C 训练观测。本次不实现 Noise Scaling，不改变噪声拟合、核或采集函数。

| Agent 工具 | Hub evaluation／provider | 输入 | 输出与归属 |
|---|---|---|---|
| `predict_complex`，默认 `model=esmfold2` | `compute.structure`／`local.structure` | 已登记候选 | 公开结构 ID、模型来源、链映射、匹配的置信度文件 |
| `predict_complex(model=boltz2)` | `compute.structure.boltz2`／`local.boltz_structure` | 已登记候选 | 单个公开 Boltz 构象及匹配 PAE、pLDDT；需要安装独立公开路由 |
| `predict_affinity` | `compute.affinity_prediction`／`local.prodigy` | 已授权公开 `structure_ids` | PRODIGY Kd（M）、ΔG（kcal/mol）、温度和报告；不自动入 GP |
| `score_ipsae` | `compute.ipsae`／`local.ipsae_tool` | 已授权公开 `structure_ids` | ipSAE、LIS、pDockQ、pDockQ2 等分项；不自动入 GP |
| `simulate_binding` | `compute.score`／`local.esmfold2_prodigy` | 已登记候选 | 正式 C：ESMFold2＋PRODIGY 预测 pKd，进入公开观测台账 |

独立评分读取结构本身，不以当前 ESMFold2 profile 重新计算其身份。因此 **PRODIGY 和 ipSAE 均可处理公开 Boltz 结构**。PRODIGY 只要求有效复合物和链映射；ipSAE 另需匹配的 PAE，Boltz 的完整指标还需要 pLDDT。缺失或不匹配时报告具体问题，不隐式启动折叠。

结构描述符绑定模型版本、链信息、文件相对路径和 SHA-256。Hub 根据当前 session 的成功公开请求验证所有权，再把受信描述符传给执行器；Agent 不能提交任意服务器文件路径。其他结构生产器可按相同描述符契约返回公开产物。

## 正式 C 的单位和配置

\[
\mathrm{compute\_score}=pK_D=-\log_{10}(K_D/1\,\mathrm M).
\]

结果包含 `unit=pKd`、`direction=maximize`、`score_protocol=esmfold2-prodigy-pkd-v1`，并保留原始 Kd、ΔG、温度、结构 ID 和报告。pKd 不限制在 0–1。零、负值、NaN 或无穷的 Kd 不产生有效 C 观测。

统一入口新增：

```text
--compute-score-protocol ipsae|esmfold2_prodigy
--bo-prior-compute-mean <C通道先验均值>
```

旧配置默认 `ipsae`，保留旧 C 均值 0.5。新版 GP 必须显式提供 pKd 单位的 C 先验均值；没有值时启动报错，避免把旧 0.5 当作亲和力先验。Pure Agent 不需要 GP 均值参数。

例如，在已安装新版 Hub 路由并填写候选、靶点及 Agent profile 后，沿用原 Research 运行入口：

```bash
python -m ldm_tts.cli.runner config/minibinder/research_affinity.yaml \
  --set args.bo-prior-compute-mean=5.5 \
  --set args.campaign-id=research-affinity-new \
  --set args.out-dir=runs/research-affinity-new
```

新版模板：[Research LDM](../config/minibinder/research_affinity.yaml)、[Pure DeepSeek](../config/minibinder/pure_deepseek_affinity.yaml)。旧模板未改动。Pure 模板不需要 GP 均值参数。

这里的 **5.5 仅展示显式传参，不是本次用数据校准的结论**。启动前仍需决定 C 先验。现有 B/Q 均值、相关性、噪声常数和 10 nM 目标参数不因换评分器而自动调整。

Hub 模板：[affinity-compute-tools.example.json](../config/hub/affinity-compute-tools.example.json)。ESMFold2 profile 沿用已有安装配置，并提供 PRODIGY 可执行文件及版本。CPU 独立评分可使用不含模型目录或 GPU 参数的 [public-scorers-profile.example.json](../config/hub/public-scorers-profile.example.json)。公开 Boltz 使用 [public-boltz-profile.example.json](../config/hub/public-boltz-profile.example.json)，GPU 资源由部署方配置；本次没有启动 Boltz 折叠来测试吞吐。

## 缓存、历史与隐藏评分隔离

结构预测、PRODIGY 与 ipSAE 分阶段缓存、按执行 ID 记账。先用工具预测结构和亲和力，随后调用 `simulate_binding`，相同 ESMFold2／PRODIGY 协议可直接复用两个产物。单独 `predict_affinity` 不增加正式 C 数据；显式调用 `simulate_binding` 后才入账。

新版 Hub session 必须声明 `compute_score_protocol=esmfold2_prodigy`。同一新版 session 中途改变 C provider、单位或评分配置会被拒绝。旧 ipSAE 数据不改名为 pKd，也不重新导入新版 GP；新实验使用独立 session，旧会话继续使用原部署和协议。

隐藏的最弱／加权 Boltz 多构象评分使用独立私有目录。公开工具不能通过猜测 ID 或文件路径查询隐藏结构。公开 ESMFold2＋PRODIGY 可以与该隐藏协议共存；旧的**同一 ESMFold2 单构象作为隐藏 PRODIGY 答案**配置仍禁止公开亲和力，以免直接暴露答案。B/Q 的概率、噪声、界限和聚合规则未修改。

Research 的主 Agent 和分支可使用独立结构工具，但正式 C32 和湿实验发单仍由 runtime 决策入口控制。工具注册本身不自动把候选加入冻结研究池；候选仍需通过原提案校验流程。正式协议与单位同时写入 Agent 上下文、GP 配置、回执及看板数据。

## 验收

新增测试覆盖单位转换、先验必填、旧协议保留、异构公开结构评分、缺失 PAE、文件篡改／路径越界、缓存复用、Hub 转发、重启查询、协议混用拒绝以及 Research 工具权限。

2026-12-19 在 H20 的独立目录，用一份已有公开 ESMFold2 结构完成真实 CPU 验收：PRODIGY 返回 `4.8e-12 M`，正式 C 为 `11.318758762624412 pKd`；独立 ipSAE 成功。全程约 **4.90 秒**，正式 C 与工具 Kd 一致，重试复用产物。此单点仅验证接口，不是模型准确度或吞吐基准。

记录：[真实验收摘要](reports/minibinder/assets/compute-decoupling-20261219/acceptance.json)。新增 Hub 请求 **0**、GPU 预测 **0**、隐藏答案读取 **0**。没有修改线上 Hub 路由、重启已有 session 或启动六轮实验。

复验命令（输出目录必须不存在）：

```bash
python -m tasks.minibinder.repro.accept_affinity_compute \
  --profile /path/to/installed/structure-profile.json \
  --public-cache /path/to/hub/data/compute/artifacts \
  --out /path/to/fresh/isolated-acceptance
```
