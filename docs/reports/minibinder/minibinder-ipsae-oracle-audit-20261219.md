# Pure Astra 首轮 ipSAE 与隐藏评分核验

日期：2026-12-19。对象：`pure-gpt63-astra-max-weighted-seed42`。仅事后读取已有缓存；未提交 Hub 评估、未运行新的结构预测、未改变实验或 GP 训练数据。

## 1. 结论

首轮77条候选计算请求均取得公开评分，但最终送测32条全部上清阴性。检查未发现链、序列、PAE转换、官方脚本结果解析或二元回执抽样错误。**当前 ESMFold2 ipSAE 与 Boltz-2 三构象 PRODIGY 不是正相关的亲和力代理**；在可配对的历史样本中观察到负相关。该结论是所观察到样本上的诊断，不是全序列空间的因果结论。

首轮实际采用混合 ipSAE／LIS／pDockQ／pDockQ2 与多样性约束，并非简单取77条最高 ipSAE。77表示候选计算请求数，不是77次工具API批调用。

## 2. 配置与实现核验

| 项目 | 核验结果 |
|---|---|
| 靶点 | 公开与隐藏配置为相同 IL-7Rα 构建体，完整序列一致 |
| 公开结构 | ESMFold2 `esmfold2-69869f73`；seed43；20 loops；200 sampling steps；无MSA |
| 链映射 | A靶点、B候选；77条原始CIF与提交序列全部一致 |
| ipSAE | 官方 DunbrackLab/IPSAE commit `6174cf9e71cb1bd660cc805856a18c4871a6dec3`；工作区无修改 |
| 阈值 | PAE cutoff10 Å、距离cutoff15 Å；正式compute_score采用官方max行，方向为越高越好 |
| PAE转换 | 原生残基级PAE数值不变，验证CIF原子/残基/链顺序；pLDDT从0–1转0–100，不用pLDDT伪造PAE |
| CPU复算 | 送测32条用缓存ESMFold2结构和原生PAE复算；ipSAE、LIS、pDockQ、pDockQ2与原记录差值均为0 |
| 隐藏结构 | Boltz-2 2.2.1；seeds19/43/101；3 recycling steps；200 sampling steps；MSA为空 |
| 隐藏分 | 各构象PRODIGY2.5.1、25°C；pKd按最弱到最强0.6/0.3/0.1加权 |
| 上清回执 | p=min(1,10/Kd[nM])；seed42；表达及QC失败率均0；32条随机抽样全部复现 |

官方脚本复算验证实现与输入接线正确，**不等于证明ESMFold2的PAE在该任务上已经校准**。ipSAE本来是界面结构置信度，不直接输出实验Kd。采用官方max汇总不是读取方向错误，但其是否适合作为当前模拟亲和力代理需要另行校准。

## 3. 为什么0/32并不意外

实际32条的公开ipSAE范围0.663497–0.848095；隐藏加权Kd中位数 **2948.11 nM**，范围31.87–47107.25 nM。没有候选达到隐藏10 nM，只有1条达到100 nM。

将实际隐藏Kd代入已冻结的上清概率模型：Σp=**0.52165条**，平均阳性率**1.63%**。按独立抽样模型计算 P(全阴)=Π(1−p)=**55.62%**。因此0/32不是罕见抽样事故；该概率是规则下的理论概率，实际seed42标签是确定可复现的。

首轮曾算过但未送测的 `r1-ref15`：ipSAE **0.581267**，隐藏Kd约 **0.872 nM**。这是已有后续缓存的事后核对，当时Agent并不知道该隐藏分。该候选低于最终名单的ipSAE最低值，却在隐藏评分下更强，说明初筛与最终目标的排序发生错位。不能据此将Agent的全部选择原因归于单一ipSAE。

## 4. 与隐藏亲和力的相关性

相关目标为原始加权潜在pKd，越高越好，**不是截断或加噪的纯化回执**；因此下表的负号表示高ipSAE对应较弱的隐藏亲和力，不是Kd/pKd方向写反。

| 配对范围 | 去重序列数 | Spearmanρ | Pearsonr |
|---|---:|---:|---:|
| Pure Astra首轮实际送测 | 32 | -0.373 | -0.386 |
| 首轮77条中已有隐藏缓存的部分 | 47 | -0.225 | -0.044 |
| Pure Astra全部158条中已有隐藏缓存的部分 | 79 | -0.416 | -0.379 |
| 跨来源全部可配对缓存，按完整序列去重 | 199 | -0.600 | -0.589 |

首轮77条只有47条已有隐藏缓存，不能把这47条当成完整77条的无偏对照。全部199条也是经过不同历史算法选择后的可配对样本，包含亲本近邻；不是随机开发集。未对缺失隐藏分的候选追加评分。相同公开评分协议的C可与同序列当前隐藏协议的缓存配对；该“跨来源配对”不表示所有来源会话当时都采用该隐藏协议。

Pure Astra79条配对样本中，binder→target与target→binder的ipSAE相关系数分别为−0.423、−0.278；max为−0.416。仅改变两个方向的汇总不会凭空得到正相关。它使用的其它指标也没有提供明确正向关系：max LIS −0.384、pDockQ −0.073、pDockQ2 −0.415。

199条配对C记录均标记SUCCEEDED、valid。排除其中40条ipSAE恰为0的记录后，剩余159条的Spearmanρ仍为−0.466；负相关不完全由零分记录造成。此敏感性检查并非将有效零分当作失败。

![配对相关性与结构模型分歧](assets/ipsae-oracle-audit-20261219/ipsae-oracle-audit.png)

橙色为Pure Astra首轮实际送测32条，蓝色为其它可配对序列。图B按完整序列去重；亲本近邻仍可能统计相关。

## 5. 分离结构模型差异与评分函数差异

用首轮32条和ref15的已有结构做隔离CPU交叉评分：ESMFold2结构另算PRODIGY；三个Boltz-2结构另算官方ipSAE。结果仅存审计目录，不作为正式观测。下表只统计原32条：

| 比较 | Spearmanρ |
|---|---:|
| ESMFold2 ipSAE ↔ 同一ESMFold2结构PRODIGY pKd | +0.311 |
| ESMFold2结构PRODIGY ↔ Boltz-2加权PRODIGY pKd | +0.369 |
| ESMFold2 ipSAE ↔ Boltz-2三构象平均ipSAE | −0.162 |
| Boltz-2三构象平均ipSAE ↔ Boltz-2加权PRODIGY pKd | −0.171 |

原32条的Boltz-2平均ipSAE中位数仅 **0.0397**，范围0–0.1581，远低于ESMFold2分数。相同序列用ESMFold2结构算PRODIGY的Kd中位数为 **190 nM**，用当前Boltz-2加权协议则约 **2948 nM**。

这显示结构预测链条和置信度的明显分歧；不能仅凭“ipSAE脚本正确”假定其已校准，也不能把相同脚本换到Boltz-2就当成问题已解决。三构象平均ipSAE仅用于诊断，未改变在线聚合规则。

## 6. 对当前算法比较的含义

1. 不应解释为“Agent本来有充分把握，只是第一轮运气差”。这批样品在隐藏目标下预期就弱。
2. 不应把C对B/Q的固定正相关当作该数据支持的事实。已有Q后可学习负相关，但冷启动时没有Q数据，很难从本会话纠正错误的先验方向。
3. 本次小数据GP对照继续保留C消融，允许看到负迁移；不以事后隐藏结果修改正在运行的先验或挑选赢家。
4. 下一步若选择新的公开代理，需在独立开发样本上冻结校准，再评估留出序列家族。反向使用当前ipSAE也不能凭这批事后结果直接上线。
5. 可另行比较同结构下两种指标、独立结构预测下同一指标，并分开新亲本和近邻变体；避免把结构预测器差异全部归因于多保真融合算法。

## 7. 数据、实现与复核索引

- [机器可读汇总](assets/ipsae-oracle-audit-20261219/summary.json)
- [按序列哈希去重的199条配对分数](assets/ipsae-oracle-audit-20261219/paired-scores.csv)
- 原始审计材料：`F:/Research/LDM-data/tmp/ipsae-oracle-audit-20261219/`，含只读导出、复算、交叉评分和报告生成脚本。
- H20审计目录：`/Aidata/shared/ldm/antibody-poc/deployments/ipsae-oracle-audit-20261219/`。独立于正式session、Hub回执和小数据GP训练输入。
- 公开评分接线：`tasks/minibinder/structure_provider.py`、`tasks/minibinder/core/structure_scoring.py`。
- 原生PAE转换：`tasks/antibody/tools/complex_screening/esmfold2_pae.py`。
- 隐藏协议：`tasks/minibinder/boltz_prodigy_oracle.py`、`tasks/minibinder/boltz_weighted_oracle.py`。
- 官方方法：[DunbrackLab/IPSAE](https://github.com/DunbrackLab/IPSAE)、[PRODIGY](https://wenmr.science.uu.nl/prodigy/method)。
