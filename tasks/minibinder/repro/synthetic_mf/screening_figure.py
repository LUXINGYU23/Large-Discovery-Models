"""Plot paired results from the six-round mock screening benchmark."""

import argparse
import json
import sqlite3
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullLocator, PercentFormatter, StrMethodFormatter

from tasks.minibinder.feedback.contracts import AFFINITY, MOLAR


METHODS = {
    "gp-compute": ("共享 GP + 计算分", "#007B68", "o"),
    "gp-no-compute": ("共享 GP · 关闭计算分", "#7449B0", "s"),
    "gp-independent": ("独立 GPC / GPR", "#375F90", "^"),
    "compute-only": ("仅按计算分排序", "#B35414", "D"),
    "random": ("随机选点", "#646A73", "X"),
}
STATIC_METHODS = {"compute-only", "random"}


def kd_interval(kd):
    scale = MOLAR[kd["unit"]] * 1e9
    relation = kd["relation"]
    if relation == "interval":
        return kd["lower"] * scale, kd["upper"] * scale
    value = kd["value"] * scale
    if relation in {"lt", "le"}:
        return 0, value
    if relation in {"gt", "ge"}:
        return value, float("inf")
    return value, value


def load_affinity_batches(folder, report):
    database = (folder / "hub" / "hub.sqlite3").resolve()
    observations = defaultdict(list)
    positions = defaultdict(int)
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute("""SELECT b.session_id, e.spec, e.state, e.result FROM experiments e
                             JOIN hub_bindings b USING (experiment_id)
                             WHERE e.kind='minibinder.assay' ORDER BY e.seq""")
        for method, spec, state, result in rows:
            spec = json.loads(spec)
            if method not in METHODS or spec["assay"] != AFFINITY:
                continue
            key = method, spec["round"]
            positions[key] += 1
            if state != "SUCCEEDED":
                continue
            receipt = json.loads(result)["receipt"]
            if receipt["outcome"] == "valid":
                bounds = kd_interval(receipt["measurement"]["kd"])
                observations[key].append((positions[key], *bounds))

    batches = {}
    for method in METHODS:
        lower = upper = float("inf")
        batches[method] = []
        for row in report["methods"][method]["rounds"][3:]:
            intervals = observations[method, row["round"]]
            if positions[method, row["round"]] != row["sent"] or len(intervals) != row["valid"]:
                raise ValueError(f"affinity request or receipt count differs from report for {method}, round {row['round']}")
            for _, left, right in intervals:
                lower, upper = min(lower, left), min(upper, right)
            batches[method].append({"samples": intervals, "best": upper, "best_is_bound": lower < upper})
    return batches


def load_reports(paths):
    reports = []
    for path in paths:
        report = json.loads(path.read_text(encoding="utf-8"))
        if report["source"] != "synthetic" or report["methods"].keys() != METHODS.keys():
            raise ValueError("reports must include all five synthetic benchmark methods")
        report["affinity_batches"] = load_affinity_batches(path.parent, report)
        reports.append(report)
    reports.sort(key=lambda row: row["seed"])
    common = ("scenario", "pool_size", "proposal_mode", "supernatant_calibration", "kd_threshold_molar")
    first = reports[0]
    if len({r["seed"] for r in reports}) != len(reports):
        raise ValueError("reports must have distinct seeds")
    for report in reports:
        if any(report[key] != first[key] for key in common):
            raise ValueError("reports must be from the same synthetic protocol")
    return reports


def plot_supernatant(reports, curve, dots, quota):
    rounds = np.arange(1, 4)
    curve.set_title("A   上清阳性率 · 逐轮均值", loc="left", fontweight="bold", pad=11)
    curve.grid(axis="y", color="#E2E7EB")
    curve.set(xticks=rounds, xlim=(.78, 3.22), ylim=(0, .35), yticks=np.arange(0, .35, .05))
    curve.set_xticklabels([f"第 {n} 轮" for n in rounds])
    curve.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    curve.axhspan(.10, .20, facecolor="#E4F2EB", alpha=.9, zorder=0)
    dots.set_title("B   上清阳性数 · 每个种子三轮合计", loc="left", fontweight="bold", pad=11)
    dots.grid(axis="x", color="#E2E7EB")
    dots.set(xlim=(-2, quota * 3 + 2), ylim=(len(METHODS) - .55, -.55), yticks=range(len(METHODS)))
    dots.set_yticklabels(["共享＋计算分", "共享 · 关计算分", "独立 GPC/GPR", "仅计算分", "随机"], fontsize=10)
    dots.set_xticks(np.linspace(0, quota * 3, 5))
    for index, (key, (_, color, marker)) in enumerate(METHODS.items()):
        method_rounds = [r["methods"][key]["rounds"][:3] for r in reports]
        counts = np.array([[r["positive"] for r in group] for group in method_rounds])
        sent = np.array([[r["sent"] for r in group] for group in method_rounds])
        if not np.all(sent == quota):
            raise ValueError("paired runs must use the same per-round assay quota")
        curve.plot(rounds, (counts / sent).mean(axis=0), color=color, marker=marker, markersize=7,
                   linewidth=2.1, linestyle="--" if key in STATIC_METHODS else "-")
        totals = counts.sum(axis=1)
        offsets = np.linspace(-.15, .15, len(totals)) if len(totals) > 1 else [0]
        dots.scatter(totals, index + np.array(offsets), marker=marker, color=color, s=46, alpha=.84, zorder=3)
        dots.plot([totals.mean()] * 2, [index - .28, index + .28], color="#17242F", linewidth=2, zorder=4)
        dots.axhline(index + .5, color="#EEF1F3", linewidth=.8)


def plot_affinity(reports, axes, quota):
    values = [value for report in reports for batches in report["affinity_batches"].values()
              for batch in batches for _, lower, upper in batch["samples"]
              for value in (lower, upper) if 0 < value < float("inf")]
    if not values:
        raise ValueError("no quantitative affinity results with a finite value or bound")
    low, high = min(values), max(values)
    for index, (report, axis) in enumerate(zip(reports, axes)):
        rounds = [row["round"] for row in report["methods"]["gp-compute"]["rounds"][3:]]
        if any(row["sent"] != quota for method in report["methods"].values() for row in method["rounds"][3:]):
            raise ValueError("paired runs must use the same per-round assay quota")
        edges = np.arange(len(rounds) + 1) * quota
        axis.set(yscale="log", ylim=(low / 1.4, high * 2.4), xlim=(0, edges[-1]), xticks=edges)
        axis.set_xticklabels(edges if index == len(axes) - 1 else [])
        if index == len(axes) - 1:
            axis.set_xlabel("累计定量评估数（每种方法）", labelpad=9)
        axis.set_ylabel(r"$K_D$（nM）", labelpad=7)
        axis.yaxis.set_major_locator(LogLocator(base=10))
        axis.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        axis.yaxis.set_minor_locator(NullLocator())
        axis.grid(axis="y", color="#E2E7EB")
        axis.set_title(f"种子 {report['seed']}", loc="left", fontsize=11, fontweight="bold", pad=9)
        for start, end, number in zip(edges, edges[1:], rounds):
            if number % 2 == 0:
                axis.axvspan(start, end, facecolor="#F2F6F8", zorder=0)
            axis.text((start + end) / 2, .97, f"第 {number} 轮", ha="center", va="top",
                      transform=axis.get_xaxis_transform(), color="#465665", fontsize=9)
        for edge in edges[1:-1]:
            axis.axvline(edge, color="#90A6B3", linewidth=1, zorder=1)
        bounds = set()
        for offset, (key, (_, color, marker)) in zip(np.linspace(-.31, .31, len(METHODS)), METHODS.items()):
            batches = report["affinity_batches"][key]
            for start, batch in zip(edges, batches):
                plot_samples(axis, batch["samples"], start + offset - .5, color, marker)
            best = [batch["best"] if np.isfinite(batch["best"]) else np.nan for batch in batches]
            axis.stairs(best, edges, baseline=None, color=color, linewidth=2.55 if key == "gp-compute" else 1.6,
                        linestyle="--" if key in STATIC_METHODS else "-", zorder=4)
            bounds.update(((start + end) / 2, batch["best"])
                          for start, end, batch in zip(edges, edges[1:], batches)
                          if batch["best_is_bound"] and np.isfinite(batch["best"]))
        if bounds:
            axis.scatter(*zip(*sorted(bounds)), marker="v", facecolor="white", edgecolor="#233545", s=44, zorder=5)


def plot_samples(axis, samples, offset, color, marker):
    exact, below, above, intervals = [], [], [], []
    for index, lower, upper in samples:
        x = index + offset
        if lower == upper:
            exact.append((x, lower))
        elif lower == 0:
            below.append((x, upper))
        elif not np.isfinite(upper):
            above.append((x, lower))
        else:
            intervals.append((x, lower, upper))
    if exact:
        axis.scatter(*zip(*exact), marker=marker, color=color, s=24, linewidths=.45, alpha=.64, zorder=2)
    for points, arrow in ((below, "v"), (above, "^")):
        if points:
            axis.scatter(*zip(*points), marker=arrow, facecolors="none", edgecolors=color,
                         s=22, linewidths=.8, alpha=.67, zorder=3)
    if intervals:
        x, low, high = zip(*intervals)
        axis.vlines(x, low, high, color=color, linewidths=1.2, alpha=.64, zorder=2)


def plot(reports, output):
    fonts = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC", "SimHei"):
        if name in fonts:
            plt.rcParams["font.family"] = name
            break
    else:
        raise RuntimeError("install a Simplified Chinese font such as Noto Sans CJK SC")
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.edgecolor": "#C1C9D0", "text.color": "#152432",
                         "axes.labelcolor": "#152432", "xtick.color": "#3C4B57", "ytick.color": "#3C4B57"})
    figure = plt.figure(figsize=(14, 4.2 + 2.7 * len(reports)))
    grid = figure.add_gridspec(2, 2, height_ratios=[1, len(reports) * 1.05], hspace=.20, wspace=.30)
    curve, dots = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    affinity_grid = grid[1, :].subgridspec(len(reports), 1, hspace=.27)
    affinity_axes = [figure.add_subplot(cell) for cell in affinity_grid]
    for axis in (curve, dots, *affinity_axes):
        axis.tick_params(length=0, pad=6)
        axis.set_axisbelow(True)
    figure.subplots_adjust(left=.10, right=.96, bottom=.10, top=.835)
    figure.text(.10, .95, "Minibinder 六轮模拟 · 多保真选点对照", fontsize=22, fontweight="bold")
    seeds = ", ".join(str(r["seed"]) for r in reports)
    first = reports[0]
    quota = first["methods"]["gp-compute"]["rounds"][0]["sent"]
    figure.text(.10, .921, f"配对种子 {seeds}   |   每轮从同一池 {first['pool_size']} 条中各选 {quota} 条   |   合成反馈",
                fontsize=11, color="#465665")
    method_handles = [Line2D([], [], color=color, marker=marker, linewidth=2, label=label,
                             linestyle="--" if key in STATIC_METHODS else "-")
                      for key, (label, color, marker) in METHODS.items()]
    figure.legend(handles=method_handles, loc="upper left", bbox_to_anchor=(.094, .904),
                  ncol=len(METHODS), frameon=False, columnspacing=1.6, handlelength=2)

    plot_supernatant(reports, curve, dots, quota)
    plot_affinity(reports, affinity_axes, quota)
    affinity_top = affinity_axes[0].get_position().y1
    figure.text(.10, affinity_top + .032, r"C   定量逐样本 $K_D$ 与批末累计最低值", fontsize=13, fontweight="bold")
    figure.text(.10, .037, "A 浅绿色为 10–20% 参考区间。B 每点为一个种子，短竖线为均值。"
                " C 空心倒三角表示上界，空心正三角表示下界。", color="#465665", fontsize=10)
    figure.text(.10, .018, "定量散点按各组批内提交顺序排列，阶梯为当批结算后的累计最优。同一检测界限上的轨迹可重合。",
                color="#465665", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def plot_distribution(reports, output):
    rows = {}
    for key in METHODS:
        rows[key] = np.array([(lower, upper) for report in reports for batch in report["affinity_batches"][key]
                              for _, lower, upper in batch["samples"]])
    values = np.concatenate(list(rows.values())).ravel()
    finite = values[np.isfinite(values) & (values > 0)]
    threshold = reports[0]["kd_threshold_molar"] * 1e9
    low, high = min(finite.min(), threshold) / 1.35, max(finite.max(), threshold) * 1.4
    figure, axis = plt.subplots(figsize=(13.2, 5.4))
    figure.subplots_adjust(left=.19, right=.82, bottom=.19, top=.78)
    figure.text(.19, .92, r"Minibinder 定量 $K_D$ 分布", fontsize=22, fontweight="bold")
    seeds = ", ".join(str(r["seed"]) for r in reports)
    figure.text(.19, .855, f"第 4–6 轮   |   配对种子 {seeds}   |   合并各轮有效定量回执", color="#465665")
    axis.set(xscale="log", xlim=(low, high), ylim=(len(METHODS) - .5, -.5), yticks=range(len(METHODS)))
    axis.set_yticklabels([label for label, _, _ in METHODS.values()])
    axis.set_xlabel(r"定量 $K_D$（nM，越低结合越强）", labelpad=8)
    axis.xaxis.set_major_locator(LogLocator(base=10))
    axis.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.grid(axis="x", color="#DCE5E9")
    axis.set_axisbelow(True)
    axis.tick_params(length=0, pad=6)
    axis.axvspan(low, threshold, color="#E4F2EB", zorder=0)
    axis.axvline(threshold, color="#007B68", linewidth=1.5, zorder=2)
    axis.text(threshold, 1.015, f"{threshold:g} nM", ha="center", va="bottom",
              transform=axis.get_xaxis_transform(), color="#006755")
    axis.text(1.018, 1.015, "达标 / 有效", ha="left", va="bottom", transform=axis.transAxes, color="#465665")
    rng = np.random.default_rng(0)
    for i, (key, (_, color, _)) in enumerate(METHODS.items()):
        lower, upper = rows[key].T
        y = i + rng.uniform(-.27, .27, len(lower))
        exact, below, above = lower == upper, lower == 0, np.isinf(upper)
        intervals = ~(exact | below | above)
        axis.scatter(lower[exact], y[exact], s=17, color=color, alpha=.43, linewidths=0, zorder=3)
        for x, mask, arrow in ((upper, below, "<"), (lower, above, ">")):
            axis.scatter(x[mask], y[mask], s=22, marker=arrow, facecolors="none", edgecolors=color,
                         linewidths=.7, alpha=.54, zorder=3)
        axis.hlines(y[intervals], lower[intervals], upper[intervals], color=color, linewidths=1.1, alpha=.6)
        median_low, median_high = np.median(lower), np.median(upper)
        if median_low == median_high:
            axis.vlines(median_low, i - .31, i + .31, color="#152432", linewidths=2.6, zorder=4)
        elif 0 < median_low < median_high < float("inf"):
            axis.hlines(i, median_low, median_high, color="#152432", linewidths=2.6, zorder=4)
        hits = sum(r["hits"] for report in reports for r in report["methods"][key]["rounds"][3:])
        axis.text(1.018, i, f"{hits} / {len(lower)}", va="center", transform=axis.get_yaxis_transform(),
                  color="#334552")
        axis.axhline(i + .5, color="#E1E8EC", linewidth=.8, zorder=1)
    figure.text(.19, .035, "每点为一条定量回执。黑线为中位数，空心三角表示检测界限，浅绿区域为达标范围。",
                color="#465665", fontsize=10)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=180, facecolor="white")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True,
                        help="report.json files with the original Hub database in each report directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--distribution-out", type=Path)
    args = parser.parse_args()
    reports = load_reports(args.reports)
    plot(reports, args.out)
    if args.distribution_out:
        plot_distribution(reports, args.distribution_out)


if __name__ == "__main__":
    main()
