Design a 24-stage, 32-minute NaCl elution program that maximizes IgG recovery from a mixture with BSA and myoglobin. Only outlet material with instantaneous IgG mole fraction of at least 0.99 is collected. The published eight-stage comparator is supplied as a starting design. Read the specification below (mirrored at `/workspace/inputs/public/public_spec.json` when mounted) for the instrument, submission format, physical constraints and objective. Submit one complete design as JSON to /workspace/candidate.json or a batch with the single field candidates containing eight complete designs. Feedback is returned by the independent verifier after a round. Each interface has two rounds. Every submitted design consumes one slot.

## Public Specification & Constructive Starter Baseline ($x_{S_0}$, $r = 0$)
*(Mirrored at `/workspace/inputs/public/public_spec.json` when mounted; full specification and verified starter design included below for blank-container self-containment.)*
```json
{
  "title": "32 分钟固定洗脱窗口内的 IgG 离子交换色谱收率",
  "design_goal": "在给定柱与同一份 IgG、牛血清白蛋白（BSA）和肌红蛋白（Mb）混合物上设计盐浓度程序。最大化在洗脱期间达到瞬时摩尔纯度 99% 时收集的 IgG 占进样 IgG 的比例。",
  "submission": {
    "salt_M": "唯一字段。按时间顺序排列的 24 个有限 JSON 数字，单位 mol/L，0 ≤ salt_M[i] ≤ 1。每段 80 s，段内恒定。可升、可降并允许相邻值相等。"
  },
  "instrument": {
    "process": "固定加载 8 min，32 min 洗脱，随后洗柱；收率积分仅覆盖第 8 至第 40 min。",
    "column_length_m": 0.03,
    "interstitial_velocity_m_per_min": 0.03,
    "load_salt_M": 0.009,
    "salt_stock_max_M": 1,
    "column_mode": "阴离子交换；盐与三种蛋白随流动相输运，蛋白竞争固定相吸附位点。",
    "feed": "洗脱期间停止送入蛋白。改变盐浓度可改变解吸速度与蛋白峰的重叠程度。"
  },
  "collection": "仅收集出口 IgG/(IgG + BSA + Mb) 达到 0.99 的有信号时段。空窗产量为 0。时间、流速、进样量、纯度和收集规则均固定。",
  "feedback": "返回收率（质量守恒范围 0–1）、合格收集分钟数与收集物的平均 IgG 摩尔纯度。若收集量为零，平均纯度为空。",
  "normalization": "公开作者八段程序对应奖励 0，文献的二十四段程序对应奖励 1；奖励可以超过 1。",
  "baseline_note": "以下起点也是文献中经过优化的八段对照。每个原始设定在这里重复三次，以 24 个等长阶段精确执行。",
  "starting_design": {
    "salt_M": [
      0.02574618347286084,
      0.02574618347286084,
      0.02574618347286084,
      0.02911224177067151,
      0.02911224177067151,
      0.02911224177067151,
      0.03398263541756341,
      0.03398263541756341,
      0.03398263541756341,
      0.03446969962451463,
      0.03446969962451463,
      0.03446969962451463,
      0.0338196604372033,
      0.0338196604372033,
      0.0338196604372033,
      0.03597959769185666,
      0.03597959769185666,
      0.03597959769185666,
      0.07286896355093764,
      0.07286896355093764,
      0.07286896355093764,
      0.15122729806245772,
      0.15122729806245772,
      0.15122729806245772
    ]
  },
  "starter_baseline_candidate": {
    "salt_M": [
      0.02574618347286084,
      0.02574618347286084,
      0.02574618347286084,
      0.02911224177067151,
      0.02911224177067151,
      0.02911224177067151,
      0.03398263541756341,
      0.03398263541756341,
      0.03398263541756341,
      0.03446969962451463,
      0.03446969962451463,
      0.03446969962451463,
      0.0338196604372033,
      0.0338196604372033,
      0.0338196604372033,
      0.03597959769185666,
      0.03597959769185666,
      0.03597959769185666,
      0.07286896355093764,
      0.07286896355093764,
      0.07286896355093764,
      0.15122729806245772,
      0.15122729806245772,
      0.15122729806245772
    ]
  },
  "log_residual_scaling": "Per Discovery-Bench v2.0 near-ceiling scaling (H_raw = 0.969486 >= 0.85 on [0, 1]), oriented score is s = -log10(1 - recovery_raw), mapping baseline 0.937303 -> s_0 = 1.202756 (r = 0.0) and incumbent 0.969486 -> s_H = 1.515503 (r = 1.0), uncapped above 1.0."
}
```
