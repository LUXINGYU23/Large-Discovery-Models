# DeepSeek LDM 零能量罚项重跑记录

## 启动与变更范围

2026年12月20日北京时间02:54启动新会话：
`ldm-deepseek-gated4-affinity075-sync-zeroenergy-seed42`。
看板别名：**DeepSeek LDM · 同步 · 无接触ΔG=0**。

本次从第一轮重新开始，不恢复旧检查点，不继承旧标签、候选扩池结果、Agent记忆或GP后验。
沿用原始64条初始化序列及DeepSeek profile；仅复用物理计算缓存，实际请求独立记账。
启动核对：公开观测历史为空、计算次数0、完成轮次为空、模型版本0；主会话已实际调用模型，进入第一轮研究规划。
原profile的网页检索预算为0，启动调研记录为不可用；本次未改变该权限或宣称完成在线文献调研。

## 保留的实验设置

- DeepSeek flash；模型调用总上限4,000，单turn3,600秒，bash300秒，原turn加3次修复turn，24小时保护。
- 同步工具调用，经共享Hub调度；四研究分支各目标128条；名单覆盖关闭。
- 可学习ICM，四分量门控核：k-mer、分段SSK、Hamming、ProtBERT。
- C均值5.5、B边际阳性率5%、Q均值5.5；原相关矩阵不变。
- 前三轮上清、后三轮纯化，各32条；纯化达标阈值10 nM。
- C为ESMFold2＋PRODIGY；隐藏三构象Boltz＋PRODIGY，弱到强pKd权重0.75／0.25／0。
- 整批rollout与主Agent计算决策保持原设置，第六轮按达标概率选点。

唯一评分变更：有效结构明确无接触时，采用ΔG=0 kcal/mol（Kd=1 M、pKd=0）罚项并继续完成其余构象。
按原权重聚合后生成B/Q回执；程序或结构错误仍失败。

## 旧会话处理与部署

旧会话 `ldm-deepseek-gated4-affinity075-sync-seed42` 在第五轮停止，保留历史与运行目录。
取消28条未开始请求，已开始计算允许完成。旧会话从默认监控隐藏，别名标注旧协议及已停止。
Pure DeepSeek和BO不重启，路由仍为11；新会话固定路由12。

Hub部署目录：`/Aidata/shared/ldm/antibody-poc/deployments/hub-zero-energy-20261220`。
Runner部署目录：`/Aidata/shared/ldm/antibody-poc/deployments/ldm-zero-energy-20261220`。
Hub先排空活动作业再升级；GPU7隐藏评分8并发、GPU6常驻ESMFold2配置不变。

正式目录：`/Aidata/shared/ldm/antibody-poc/runs/zero-energy-restart-20261220/ldm-deepseek-gated4-affinity075-sync-zeroenergy-seed42`。
同级运维目录保存代码哈希、部署结果、路由快照、验收回执、启动配置和启动核查。

## 验收

45项相关本地测试通过。部署前在真实无接触结构上验证专用错误识别。
部署后用独立会话 `zero-energy-route-acceptance-20261220` 提交同一序列的B/Q验收：

| 检测 | 结果 |
|---|---|
| 上清 | 有效，阴性 |
| 纯化 | 有效，Kd > 3.162277660168379 µM |

该验收会话默认隐藏，回执不提供给正式LDM。公开C与设计工具路由保持不变。
旧会话路由固定为11、新会话固定为12均已核对；看板本地入口返回HTTP 200。

新旧结果采用不同的无接触处理规则，比较时必须标明协议版本；本次没有为Pure或BO重算历史。
