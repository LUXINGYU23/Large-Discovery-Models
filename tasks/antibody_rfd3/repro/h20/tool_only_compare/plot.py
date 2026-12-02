"""Plot the first seven HER2 batches as a scored-candidate distribution."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
from pathlib import Path
import random
from statistics import median
from zipfile import ZipFile

from .generators import METHODS
from .run import ANTIGEN


SEEDS = (42, 43)
THRESHOLD = -140
NAMES = {
    "rfd3": "RFD3 原生",
    "rfd3_mpnn": "RFD3 + ProteinMPNN",
    "mpnn": "ProteinMPNN · 固定骨架",
    "soluble_mpnn": "SolubleMPNN · 固定骨架",
    "mutate_h3": "mutate_h3 · 序列变异",
    "boltzgen": "BoltzGen · HER2 + Fab",
    "deepseek": "LDM · DeepSeek Flash",
    "gpt6": "LDM · GPT-6 Astra max",
    "pi": "Pure Pi · GPT-6 Astra max",
}
BASELINE_NOTES = {
    "rfd3": "RFD3 原生  固定 1N8Z VH 框架，生成 H3 骨架与序列，提取 RFD3 原生的 11 aa H3 送评。",
    "rfd3_mpnn": "RFD3 + ProteinMPNN  先用 RFD3 生成 H3 骨架，再让 ProteinMPNN 在该骨架上采样 H3 序列送评。",
    "mpnn": "ProteinMPNN · 固定骨架  在固定的 VH 骨架上，用原版 ProteinMPNN 采样 H3 序列。",
    "soluble_mpnn": "SolubleMPNN · 固定骨架  沿用同一 VH 骨架，改用 soluble 权重采样 H3 序列。",
    "mutate_h3": "mutate_h3  从亲本 H3 出发，在非保留位点随机替换 1 或 2 个残基，直接送评序列。",
    "boltzgen": "BoltzGen · HER2 + Fab  以 HER2 和 Fab 结构为输入，生成 H3 骨架，再用原生逆折叠设计 H3 序列。",
}


def history(archive, cloud):
    cloud = json.loads(cloud.read_text(encoding="utf-8"))
    entries = {(r["group"], r["seed"]): r for r in cloud["runs"]}
    result = []
    bank = None
    with ZipFile(archive) as z:
        for seed in SEEDS:
            name = f"评分数据/ldm_tools/seed-{seed}/trajectory.csv"
            old = list(csv.DictReader(io.StringIO(z.read(name).decode("utf-8-sig"))))[:464]
            series = [("deepseek", [(r["sequence"], float(r["energy"])) for r in old], f"{archive.name}/{name}")]
            for label, group in (("gpt6", "ldm_streaming_mixed"), ("pi", "pi_harness")):
                entry = entries[group, seed]
                score_source = entry.get("score_file", entry["source_directory"])
                series.append((label, [(r["h3"], float(r["energy"])) for r in entry["rows"][:464]], score_source))
            for method, rows, source in series:
                if bank is None:
                    bank = dict(rows[:16])
                if len(rows) != 464 or len({seq for seq, _ in rows}) != 464 or dict(rows[:16]) != bank:
                    raise ValueError(f"Invalid common 464-score prefix: {method}/{seed}")
                result.extend({"method": method, "seed": seed, "batch": i // 64 + 1,
                               "sequence": seq, "energy": energy, "source": source}
                              for i, (seq, energy) in enumerate(rows[16:]))
    return result


def formal(summaries):
    rows = []
    seen = set()
    standard = {"rounds": 7, "scores": 64, "cap": 256}
    allow_short = dict(standard, cap=512, allow_short=True)
    for item in summaries:
        p = item["protocol"]
        identity = p["method"], p["seed"]
        if (identity[0] not in METHODS or identity[1] not in SEEDS or identity in seen or
            p["stage"] != "formal" or p["antigen"] != ANTIGEN or
            p["budget"] not in (standard, allow_short)):
            raise ValueError("Unexpected formal experiment in plot inputs")
        seen.add(identity)
        if not item["evaluations"]:
            continue
        seqs = {r["sequence"] for r in item["evaluations"]}
        counts = Counter(r["batch"] for r in item["evaluations"])
        if len(seqs) != len(item["evaluations"]) or any(
            count > 64 or not 1 <= batch <= 7 for batch, count in counts.items()
        ):
            raise ValueError("Bad evaluation count or sequence duplication")
        if item["status"] == "complete":
            batches = item["batches"]
            if p["budget"] == standard and counts != dict.fromkeys(range(1, 8), 64):
                raise ValueError("A standard complete run must have 64 scores in every round")
            if p["budget"] == allow_short and [b["batch"] for b in batches] != list(range(1, 8)):
                raise ValueError("A complete run must have reports for all seven rounds")
        for r in item["evaluations"]:
            if r["status"] != "succeeded" or not r.get("oracle_receipt"):
                raise ValueError("Every plotted evaluation needs a successful scoring receipt")
            rows.append(dict(method=identity[0], seed=identity[1], batch=r["batch"],
                             sequence=r["sequence"], energy=r["energy"], source=r["oracle_receipt"]))
    return rows


def load_historical_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row.update(seed=int(row["seed"]), batch=int(row["batch"]), energy=float(row["energy"]))
    expected = {(method, seed, batch): 64 for method in ("deepseek", "gpt6", "pi")
                for seed in SEEDS for batch in range(1, 8)}
    if Counter((r["method"], r["seed"], r["batch"]) for r in rows) != expected or not all(
        math.isfinite(row["energy"]) for row in rows
    ):
        raise ValueError("Expected the matched historical B1–B7 score CSV")
    return rows


def plot(rows, output, font=None, failed_smoke=(), *, seeds=SEEDS, stopped=(), short_rounds=(),
         extended=False, complete_only=False, workflow_notes=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.font_manager as fm
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    font = font or Path("C:/Windows/Fonts/Deng.ttf")
    if font.exists():
        fm.fontManager.addfont(font)
        family = fm.FontProperties(fname=font).get_name()
        plt.rcParams.update({"font.family": [family, "DejaVu Sans"]})
    else:
        plt.rcParams.update({"font.family": ["Noto Sans CJK SC", "DejaVu Sans"]})
    plt.rcParams.update({"pdf.fonttype": 42, "axes.unicode_minus": False})
    fig = plt.figure(figsize=(12.4, 8.8 if workflow_notes else 7.5), dpi=150)
    labels = [method for method in NAMES
              if not complete_only or any(row["method"] == method for row in rows)]
    notes = [BASELINE_NOTES[method] for method in labels if method in BASELINE_NOTES]
    axis_box = [.234, .293, .548, .565] if workflow_notes else (
        [.234, .243, .615, .615] if complete_only else [.234, .183, .548, .675]
    )
    ax = fig.add_axes(axis_box)
    colors = {42: "#326ea0", 43: "#a9522a"}
    rng = random.Random(20261128)
    left = min(THRESHOLD - 6, min(r["energy"] for r in rows) - 1)
    right = max(r["energy"] for r in rows) + 1
    ax.axvspan(left, THRESHOLD, color="#e9f3eb", linewidth=0)
    ax.axvline(THRESHOLD, color="#197255", linewidth=1.65, zorder=3)
    ax.set(xlim=(left, right), ylim=(len(labels) - .45, -.55),
           yticks=range(len(labels)), yticklabels=[NAMES[k] for k in labels])
    ax.set_xlabel("Absolut! 能量（越低越好）", fontsize=11, labelpad=8)
    ax.tick_params(axis="y", length=0, labelsize=10, pad=8)
    ax.tick_params(axis="x", labelsize=9, color="#afbdc3")
    for spine in ("right", "top", "left"):
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#afbdc3")
    ax.grid(axis="x", color="#dce8eb", linewidth=.6)
    ax.set_axisbelow(True)
    agg = []
    for y, method in enumerate(labels):
        group = [r for r in rows if r["method"] == method]
        ax.axhline(y + .5, color="#e9eef0", linewidth=.55)
        values = []
        for seed in seeds:
            energy = [r["energy"] for r in group if r["seed"] == seed]
            values.append(energy)
            if energy:
                ax.scatter(energy, [y + rng.uniform(-.25, .25) for _ in energy], s=9, color=colors[seed],
                           alpha=.43, linewidths=0, zorder=4)
        middle = median(r["energy"] for r in group) if group else None
        if middle is not None:
            ax.vlines(middle, y - .30, y + .30, color="#15272e", lw=2.05, zorder=5)
        per_seed = [(sum(v <= THRESHOLD for v in es), len(es)) for es in values]
        hits = sum(a for a, _ in per_seed)
        text = (f"{hits} / {len(group)}" if group else
                "验收未通过" if method in failed_smoke else "待正式评分")
        ax.text(1.032, y, text, transform=ax.get_yaxis_transform(), va="center", color="#172c34",
                fontsize=10.1, fontweight="bold")
        if group and not complete_only:
            if len(seeds) == 1:
                detail = ("B1 提案预算耗尽" if method in stopped else
                          "7 批 · 有批次不足 64" if method in short_rounds else
                          "未完成" if len(group) != 448 else "完成 7 批")
            else:
                items = ["—" if not b else f"{a}/{b}" for a, b in per_seed]
                suffix = " · 未完成" if len(group) != 448 * len(seeds) else ""
                detail = "  /  ".join(items) + suffix
            ax.text(1.172, y, detail, transform=ax.get_yaxis_transform(),
                    va="center", color="#506773", fontsize=8.5)
        agg.append(dict(method=method, n=len(group), hits=hits, median=middle, per_seed=per_seed))
    study = "HER2  /  1N8Z_C  /  CDRH3 11 aa"
    fig.text(.071, .950, study, color="#197255", fontsize=10, fontweight="bold")
    fig.text(.071, .912, "各设计方法的 Absolut! 能量分布", fontsize=21, fontweight="bold", color="#172c34")
    if extended:
        fig.text(.071, .866, "ProteinMPNN、SolubleMPNN、BoltzGen 每批最多提案 512 条。",
                 color="#506773", fontsize=9.15)
    ax.text(1.032, 1.013, "达标 / 评分", transform=ax.transAxes, fontsize=9.2, color="#506773", va="bottom")
    if not complete_only:
        ax.text(1.172, 1.013, "进度" if len(seeds) == 1 else "Seed 42 / 43",
                transform=ax.transAxes, fontsize=9.2, color="#506773", va="bottom")
    handles = [Line2D([], [], marker="o", ls="none", color=colors[s],
                      label="候选评分" if len(seeds) == 1 else f"Seed {s}", markersize=5)
               for s in seeds]
    handles += [Line2D([], [], color="#15272e", label="中位数", linewidth=2),
                Line2D([], [], color="#197255", label="达标阈值 −140", linewidth=1.65)]
    legend_bottom = .197 if workflow_notes else .133 if complete_only else .070
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.068, legend_bottom),
               ncol=4, frameon=False, fontsize=9.5)
    if complete_only or workflow_notes:
        scope = ("各组均为 7 批 × 64 条在线评分" if complete_only else
                 "各组均展示 B1–B7 的实际在线评分")
        footer = [f"每点为一个成功评分的候选。{scope}，共享初始化不计入。"]
        if notes:
            footer += ["固定流程每轮选历史最低能量的 H3 作亲本，交替保留第 1–2 位或第 10–11 位，"
                       "按生成顺序选去重候选送评。", *notes]
        for i, line in enumerate(footer):
            y = .178 - .021 * i if workflow_notes else .117 - .024 * i
            fig.text(.071, y, line, color="#506773", fontsize=9.15)
    else:
        fig.text(.071, .049, "每个点是一条成功评分的候选。只计 B1–B7 的在线评分，共享初始化用于选择冷启动亲本。",
                 color="#506773", fontsize=9.15)
        fig.text(.071, .026, "RFD3 与 MPNN 的输入为 VH；BoltzGen 输入为 HER2 + Fab，使用原生逆折叠。分数来自 Absolut! 模拟。",
                 color="#506773", fontsize=9.15)
    fig.savefig(output, metadata={"Title": "HER2 CDRH3 · Absolut energy by design method"})
    plt.close(fig)
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--cloud-export", type=Path)
    parser.add_argument("--historical-csv", type=Path, help="Audited historical score CSV from a previous render")
    parser.add_argument("--formal-results", type=Path, help="JSON list of formal summary files")
    parser.add_argument("--campaign-status", type=Path, help="Optional campaign.json for failed smoke labels")
    parser.add_argument("--seed", type=int, choices=SEEDS, help="Plot one seed instead of both")
    parser.add_argument("--complete-only", action="store_true",
                        help="Include only methods with 64 scores in all seven batches of each selected seed")
    parser.add_argument("--workflow-notes", action="store_true", help="Include baseline workflows under the plot")
    parser.add_argument("--font", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.historical_csv:
        if args.archive or args.cloud_export:
            parser.error("Use a historical CSV or the two source archives")
        rows = load_historical_csv(args.historical_csv)
    elif args.archive and args.cloud_export:
        rows = history(args.archive, args.cloud_export)
    else:
        parser.error("Supply --historical-csv or both --archive and --cloud-export")
    seeds = SEEDS if args.seed is None else (args.seed,)
    stopped = set()
    short_rounds = set()
    extended = False
    if args.formal_results:
        summaries = json.loads(args.formal_results.read_text(encoding="utf-8"))
        summaries = [record for record in summaries if record["protocol"]["seed"] in seeds]
        rows.extend(formal(summaries))
        stopped = {record["protocol"]["method"] for record in summaries
                   if record["status"] == "incomplete" and len(record["batches"]) == 1 and
                   record["batches"][0].get("reason") == "proposal budget exhausted"}
        extended = any(record["protocol"]["budget"].get("allow_short") for record in summaries)
        short_rounds = {record["protocol"]["method"] for record in summaries
                        if record["status"] == "complete" and
                        any(b["status"] == "short" for b in record["batches"])}
    rows = [row for row in rows if row["seed"] in seeds]
    if args.complete_only:
        expected = {(seed, batch): 64 for seed in seeds for batch in range(1, 8)}
        complete = {method for method in NAMES if
                    Counter((row["seed"], row["batch"]) for row in rows
                            if row["method"] == method) == expected}
        rows = [row for row in rows if row["method"] in complete]
        if not rows:
            parser.error("No method has seven full batches for the selected seeds")
        extended = False
    failed_smoke = set()
    if args.campaign_status:
        campaign = json.loads(args.campaign_status.read_text(encoding="utf-8"))
        for method in METHODS:
            status = campaign.get(f"smoke/{method}/seed-42", {})
            if status.get("status") == "failed":
                failed_smoke.add(method)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = plot(rows, args.output, args.font, failed_smoke, seeds=seeds, stopped=stopped,
                  short_rounds=short_rounds, extended=extended, complete_only=args.complete_only,
                  workflow_notes=args.workflow_notes)
    with args.output.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
