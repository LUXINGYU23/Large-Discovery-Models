"""Render the interleaved mock search curves and per-evaluation affinity trace."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from matplotlib import font_manager
from matplotlib.lines import Line2D

from tasks.minibinder.repro.synthetic_mf.screening_figure import kd_interval, plot_samples, plt
from tasks.minibinder.repro.synthetic_mf.search import ARMS

COLORS = {method: plt.get_cmap("tab10")(index) for index, method in enumerate(ARMS)}
COLORS.update(pure="#007B68", **{"mock-gp": "#7449B0"})
MARKERS = dict(zip(ARMS, ("o", "s", "D", "^", "P", "X", "v", "h", "*", "<")))
MARKERS.update(pure="o", **{"mock-gp": "s"})
METHOD_LABELS = {
    "pool64": "固定候选池（每批 64 条备选）",
    "pool256": "固定候选池（每批 256 条备选）",
    "hill": "邻域搜索 · 逐条选点",
    "hill-tk": "邻域搜索 · 加看同家族位点",
    "hill-subsequence": "邻域搜索 · 比较有间隔片段",
    "hill-topk": "邻域搜索 · 按模型分数一次选满",
    "hill-grouped": "邻域搜索 · 每选 4 条更新排序",
    "compute-only": "仅按计算分选送测名单",
    "independent": "独立模型（上清与定量分别拟合）",
    "no-compute": "共享模型（送测选点关闭计算分）",
    "mock-gp": "脚本 GP（邻域搜索，每组 4 条）",
    "pure": "Pure DeepSeek（模型直接选）",
}
SCENARIO_LABELS = {
    "private_prodigy": "公开 ipSAE · 隐藏 PRODIGY",
    "moderate": "计算分通常有参考价值",
    "proxy_bias": "计算高分可能误导排序",
    "positive": "计算分与亲和力正相关",
    "compute_misleading": "计算分与亲和力负相关",
    "fast_misleading": "上清信号与亲和力负相关",
    "unrelated": "计算分与上清均不提供亲和力信息",
}


def set_style():
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "Noto Sans SC", "PingFang SC", "SimHei"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    else:
        raise RuntimeError("install a Simplified Chinese font such as Noto Sans CJK SC")
    plt.rcParams.update({"font.size": 10.5, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#BFCAD2", "text.color": "#152432", "axes.labelcolor": "#152432"})


def summary_figure(groups, output):
    scenarios = list(dict.fromkeys(key[0] for key in groups))
    structural = scenarios == ["private_prodigy"]
    figure, axes = plt.subplots(5, len(scenarios), figsize=(13 if len(scenarios) > 1 else 10, 12.8),
                                squeeze=False, sharey="row")
    panels = (("expected_positive_rate", "上清模拟期望阳性率", range(1, 4)),
              ("positive", "上清模拟回执阳性率", range(1, 4)),
              ("observed_hits_at_most_100_nm", "定量达标率（≤100 nM）", range(4, 7)),
              ("censored_rate", "定量只测到界限的比例", range(4, 7)),
              ("best_reference_pkd_so_far",
               r"累计最低 PRODIGY $K_D$（nM）" if structural else "累计最佳模拟参考分", range(4, 7)))
    for column, scenario in enumerate(scenarios):
        for row, (field, ylabel, rounds) in enumerate(panels):
            axis = axes[row, column]
            for (case, method), trials in groups.items():
                if case != scenario:
                    continue
                def value(result):
                    if field != "censored_rate":
                        return result[field]
                    quantitative = [item["measurement"]["kd"] for item in result["wet"] if item["measurement"] is not None]
                    return (sum(kd["relation"] != "eq" for kd in quantitative) / len(quantitative)
                            if quantitative else np.nan)

                values = np.array([[value(trial["rounds"][n - 1]) for n in rounds] for trial in trials], dtype=float)
                if field in {"positive", "observed_hits_at_most_100_nm"}:
                    counts = np.array([[len(trial["rounds"][n - 1]["wet"]) for n in rounds] for trial in trials])
                    values = values / counts
                if structural and field == "best_reference_pkd_so_far":
                    values = np.power(10.0, 9 - values)
                    axis.set_yscale("log")
                axis.plot(rounds, values.mean(axis=0), marker=MARKERS[method], label=METHOD_LABELS[method],
                          color=COLORS[method], linewidth=1.6, markersize=5)
            axis.set(xticks=list(rounds), ylabel=ylabel if column == 0 else None)
            axis.set_xticklabels([f"第 {n} 轮" for n in rounds])
            axis.grid(axis="y", alpha=.24)
            if row == 0:
                axis.set_title(SCENARIO_LABELS[scenario], fontweight="bold", pad=9)
    for row, (field, _, _) in enumerate(panels):
        if field != "best_reference_pkd_so_far":
            axes[row, 0].set_ylim(bottom=0)
            axes[row, 0].yaxis.set_major_formatter(lambda value, _: f"{value * 100:g}%")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, ncols=min(3, len(labels)), loc="lower center", bbox_to_anchor=(.5, .045), frameon=False)
    paired = {method for _, method in groups} == {"pure", "mock-gp"}
    if structural:
        title = "结构评分模拟 · 脚本 GP 与 Pure DeepSeek"
    else:
        title = "H20 模拟对照 · 脚本 GP 与 Pure DeepSeek" if paired else "CPU 模拟对照 · 候选从哪里来，怎样选送测名单"
    figure.suptitle(title, fontsize=17, fontweight="bold", y=.985)
    seeds = sorted({trial['seed'] for trials in groups.values() for trial in trials})
    figure.text(.5, .949, f"种子 {', '.join(map(str, seeds))} 的均值   ｜   前 3 轮上清定性，后 3 轮定量亲和力",
                ha="center", color="#465665")
    if not paired:
        figure.text(.5, .923, "固定池每批提供 64 或 256 条备选，实际都只计算 8 条。邻域搜索从已评分序列附近提案。",
                    ha="center", color="#465665", fontsize=10)
    footer = ("期望阳性率由隐藏 PRODIGY 推得，回执阳性率来自二元抽样。原始 PRODIGY 分用于事后评估。"
              if structural else "两种阳性率都来自模拟器。期望取检出概率的平均，回执统计随机抽出的阳性。参考分只用于事后评估。")
    figure.text(.5, .02, footer,
                ha="center", color="#465665", fontsize=10)
    figure.tight_layout(rect=(0, .125, 1, .925))
    figure.savefig(output, dpi=170)
    plt.close(figure)


def affinity_panel(axis, trials):
    for index, trial in enumerate(trials):
        boundaries, best_values = [0], []
        best = float("inf")
        color = COLORS[trial["method"]]
        for row in trial["rounds"][3:]:
            points = [(i, *kd_interval(item["measurement"]["kd"])) for i, item in enumerate(row["wet"], 1)
                      if item["measurement"] is not None]
            offset = 0 if len(trials) == 1 else 0.6 * index / (len(trials) - 1) - .3
            plot_samples(axis, points, boundaries[-1] - .5 + offset, color, MARKERS[trial["method"]])
            boundaries.append(boundaries[-1] + len(row["wet"]))
            best = min(best, *(point[2] for point in points)) if points else best
            best_values.append(best if np.isfinite(best) else np.nan)
        axis.stairs(best_values, boundaries, baseline=None, color=color, linewidth=1.7, zorder=4)
    for left, right, n in zip(boundaries, boundaries[1:], range(4, 7)):
        if n % 2 == 0:
            axis.axvspan(left, right, facecolor="#F2F6F8", zorder=0)
        axis.axvline(left, color="#9DAEB7", linewidth=.8)
        axis.text((left + right) / 2, 1.025, f"第 {n} 轮", ha="center", transform=axis.get_xaxis_transform())
    axis.set(yscale="log", ylabel=r"$K_D$（nM，越低越好）",
             xlim=(0, boundaries[-1]), xticks=boundaries)
    axis.grid(axis="y", alpha=.25)
    axis.set_title(SCENARIO_LABELS[trials[0]['scenario']], loc='left', pad=19, fontweight="bold")
    wet = [item["measurement"]["kd"] for trial in trials for row in trial["rounds"][3:]
           for item in row["wet"] if item["measurement"] is not None]
    if wet:
        censored = sum(kd["relation"] != "eq" for kd in wet)
        axis.text(.985, 1.09, f"只测到界限：{censored}/{len(wet)} 条", transform=axis.transAxes,
                  ha="right", va="center", fontsize=9, color="#384A59")


def affinity_figure(trials, output):
    cases = defaultdict(list)
    for run in trials:
        cases[run['scenario']].append(run)
    figure, axes = plt.subplots(len(cases), 1, figsize=(12, 1.5 + 4.3 * len(cases)), squeeze=False, sharey=True)
    for axis, cohort in zip(axes[:, 0], cases.values()):
        affinity_panel(axis, cohort)
    axes[-1, 0].set_xlabel("累计定量送测的序列数（每种方法）")
    methods = list(dict.fromkeys(trial['method'] for trial in trials))
    handles = [Line2D([], [], color=COLORS[method], marker=MARKERS[method], label=METHOD_LABELS[method]) for method in methods]
    figure.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .065), ncols=min(3, len(handles)), frameon=False)
    source = "结构评分模拟" if trials[0]["scenario"] == "private_prodigy" else "模拟"
    figure.suptitle(f"{source}定量亲和力与累计最好值 · 种子 {trials[0]['seed']}", fontsize=16, fontweight="bold")
    figure.text(.5, .025, "每个点是一条序列的定量回执。阶梯线表示每轮结束后的累计最好值。空心三角表示只测到上界或下界。",
                ha="center", fontsize=10, color="#465665")
    figure.tight_layout(rect=(0, .15, 1, .92))
    figure.savefig(output, dpi=170)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trace-seed", type=int)
    parser.add_argument("--trace-methods", nargs="+")
    args = parser.parse_args()
    inputs = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    if all(isinstance(body, list) for body in inputs):
        paired = {}
        for body in inputs:
            for trial in body:
                if trial['exit_code'] == 0 and len(trial['rounds']) == 6:
                    paired[trial['seed'], trial['method']] = {"scenario": "positive", **trial}
        seeds = sorted({seed for seed, method in paired if method == 'pure' and (seed, 'mock-gp') in paired})
        results = [paired[seed, method] for seed in seeds for method in ('pure', 'mock-gp')]
        trace_methods = args.trace_methods or ['pure', 'mock-gp']
    elif all(isinstance(body, dict) and not body['errors'] for body in inputs):
        results = [trial for body in inputs for trial in body['results']]
        if len({(trial['scenario'], trial['method'], trial['seed']) for trial in results}) != len(results):
            parser.error("CPU reports contain overlapping trials")
        trace_methods = args.trace_methods or ['pool64', 'pool256', 'hill', 'hill-grouped', 'compute-only']
    else:
        parser.error("supply complete CPU reports or paired Harness reports")
    if not results:
        parser.error("no completed paired runs to plot")
    set_style()
    groups = defaultdict(list)
    for trial in results:
        groups[trial["scenario"], trial["method"]].append(trial)
    args.out.mkdir(parents=True, exist_ok=True)
    summary_figure(groups, args.out / "search-summary.png")
    trace_seed = args.trace_seed if args.trace_seed is not None else min(trial['seed'] for trial in results)
    trials = [trial for trial in results if trial["seed"] == trace_seed and trial["method"] in trace_methods]
    if trials:
        affinity_figure(trials, args.out / "search-affinity-trace.png")


if __name__ == "__main__":
    main()
