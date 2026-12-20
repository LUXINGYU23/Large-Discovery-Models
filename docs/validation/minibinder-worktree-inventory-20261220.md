# Minibinder 工作区 JSON 盘点（2026-12-20）

盘点开始时：84 个已跟踪文件修改，180 个未跟踪文件（共约 6.27 MiB），暂存区为空。以下是当时新增 JSON 的去向；没有提交、删除运行数据或改动云端服务。

## 应忽略的运行状态

| 文件 | 判断依据 |
| --- | --- |
| `branch/design-visible.json` | 测试中的固定 `branch` 路径生成的工具可见状态；含测试夹具 artifact ID。现已改用 `tmp_path`，旧文件精确忽略，保留本地。 |

## 应随对应功能或报告提交的 JSON

| 文件 | 用途 |
| --- | --- |
| `config/hub/affinity-compute-tools.example.json` | 可复用的脱敏配置模板 |
| `config/hub/boltz-oracle-profile.example.json` | 可复用的脱敏配置模板 |
| `config/hub/boltz-prodigy-weighted-075-025.example.json` | 可复用的脱敏配置模板 |
| `config/hub/boltz-prodigy-weighted.example.json` | 可复用的脱敏配置模板 |
| `config/hub/boltz-prodigy-worst.example.json` | 可复用的脱敏配置模板 |
| `config/hub/compaction-profile.example.json` | 可复用的脱敏配置模板 |
| `config/hub/h20-resources.example.json` | 可复用的脱敏配置模板 |
| `config/hub/h20-resources.measured-20261220.json` | 历史 H20 实测资源配置；作为证据保留，不作为通用默认值 |
| `config/hub/no-contact-penalty.zero-energy.json` | 无接触罚项协议及历史范围依据 |
| `config/hub/public-boltz-profile.example.json` | 可复用的脱敏配置模板 |
| `config/hub/public-scorers-profile.example.json` | 可复用的脱敏配置模板 |
| `config/hub/resources.auto.example.json` | 可复用的脱敏配置模板 |
| `config/hub/vertex-gemini-profile.example.json` | 可复用的脱敏配置模板 |
| `docs/assets/compaction-profile-20261218/acceptance.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/hub-resource-concurrency-20261220/calibration.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/hub-resource-concurrency-20261220/code-manifest.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/hub-resource-concurrency-20261220/deployment.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/hub-resource-concurrency-20261220/failure-diagnostic.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/hub-resource-concurrency-20261220/online-observation.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/vertex-gemini-20261217/acceptance-summary.json` | 指南配套的验收或资源测量证据 |
| `docs/assets/vertex-gemini-20261217/thinking-levels-20261218.json` | 指南配套的验收或资源测量证据 |
| `docs/reports/minibinder/assets/agent-trajectory-20261218/summary.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/compute-decoupling-20261219/acceptance.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/full-ssk-hamming-20261219/gated-factorial-effects.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/full-ssk-hamming-20261219/summary.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/gated-icm-subsets-20261219/comparison.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/gated-icm-subsets-20261219/component-gains.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/gated-icm-subsets-20261219/cross-study.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/gated-icm-subsets-20261219/final-comparison.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/ipsae-oracle-audit-20261219/summary.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/kernel-factorial-20261219/summary.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/kernel-study-20261218/factor-audit.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/kernel-audit.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/manifest.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/method-settings.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/metrics.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/override-completed.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/multiview-20261217/public-snapshot-with-override.json` | 重算报告所需的公共回执快照；非完整运行目录 |
| `docs/reports/minibinder/assets/multiview-20261217/public-snapshot.json` | 重算报告所需的公共回执快照；非完整运行目录 |
| `docs/reports/minibinder/assets/multiview-20261217/pure-astra-token-usage.json` | 调用量与成本审计明细；应与报告证据索引一起提交 |
| `docs/reports/minibinder/assets/multiview-20261217/validation-with-override.json` | 报告统计一致性验收记录 |
| `docs/reports/minibinder/assets/small-data-interim-20261219/comparison.json` | 报告的参数、指标、来源或对照汇总 |
| `docs/reports/minibinder/assets/weighted-075-025/sensitivity.json` | 报告的参数、指标、来源或对照汇总 |
| `tests/fixtures/boss_ssk_f19eaf7.json` | BOSS SSK 固定参考测试夹具 |

当前清单保留 44 个新增 JSON：13 个配置、30 个报告/验收证据、1 个测试夹具。报告数据总量有限，公共快照被报告复现命令直接使用，不应因名称包含 snapshot 就忽略。

## 其他文件

- 源码、测试、YAML、构建脚本：审查功能后提交。
- 报告 Markdown、PNG/SVG：与其输入数据和生成脚本一起提交。
- `docs/reports/minibinder/minibinder-small-data-gp-design.pdf`：已明确要求的报告交付，可与同名 Markdown 保留；`output/` 中的重复导出继续忽略。
- `config/hub/h20-resources.measured-20261220.json` 中的 GPU 编号只解释历史 H20 验收；通用部署使用 `resources.auto.example.json`。
- 未发现常见 API token、Bearer 长串或私钥标记；这是本次差异的基础模式检查，不代替提交前审阅。

## 本次整理和验证

- 新增仅针对本地部署配置和已确认测试落地文件的忽略规则。
- 修复设计工具测试的根目录写入。
- 不全局忽略 JSON、PDF 或 assets；不改变已有报告数据。
- 具体代码分组见 [版本管理规则](../repository-artifact-policy.md)。

验证结果：12 项忽略/保留路径检查通过；修复后的设计工具回归测试通过（1 项）。暂存区保持为空。

## 后续提交验收

用户随后批准提交。实现、配置与测试保存在 `0f2294f6`，报告和证据作为下一笔独立提交。

- 本次选定范围共266个文件：实现/配置/测试184个，文档及证据82个；未纳入运行数据库、临时状态或本地凭据配置。
- Python 变更相关36个测试文件首次运行384项通过、3项初始化错误、1项平台失败。将辅助函数 `setup` 改名，避免被旧版 pytest 当作 xunit 钩子后，3项复测通过。
- Pure Agent 完整检查点测试依赖 Unix-domain socket server，在不提供 `UnixStreamServer` 的 Windows Python 上明确跳过，不声称在本机通过。合计387项通过、1项平台跳过。
- TypeScript 编译和选定的48项 Harness 测试通过，覆盖摘要协议、历史恢复、provider 代理和 turn 时限。
- 45个纳入提交范围的 JSON 解析通过；常见凭据模式扫描未发现命中；暂存范围核对及 `git diff --cached --check` 通过。
- 本次不重跑云端实验、不推送远程仓库。
