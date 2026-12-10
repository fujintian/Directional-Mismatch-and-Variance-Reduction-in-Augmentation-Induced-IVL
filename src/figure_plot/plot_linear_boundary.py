"""Plot historical linear results and saved boundary-search results. Never fits models."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = ["#007C83", "#CB6015", "#7751A8", "#0072B2", "#C44E52", "#5D7B36", "#555555"]


def short_name(name):
    if name == "DA+ERM":
        return "DA-ERM"
    return name.replace("DA+", "").replace("-Fixed", "")


def resolve(value, root):
    p = Path(value)
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def save_figure(fig, output, stem):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(output / f"{stem}.{ext}", dpi=350)
    plt.close(fig)


def plot_comparison(history, current, intervals, evaluations, candidates, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.titlesize": 9, "axes.labelsize": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, axes = plt.subplots(2, len(candidates), figsize=(4.05*len(candidates), 6.0),
                                 squeeze=False, sharey="row", layout="constrained")
        added = set(evaluations.loc[evaluations.phase != "coarse", "theta_deg"])
        for i, candidate in enumerate(candidates):
            old = history[history.candidate == candidate].sort_values("theta_deg")
            new = current[current.candidate == candidate].sort_values("theta_deg")
            roots = intervals[intervals.candidate == candidate]
            color = COLORS[i % len(COLORS)]
            ax = axes[0, i]
            ax.plot(old.theta_deg, old.candidate_mean, "o--", color=color, mfc="white", ms=4, lw=.9,
                    label="Candidate: historical")
            ax.plot(old.theta_deg, old.baseline_mean, "s--", color="#666666", mfc="white", ms=4, lw=.9,
                    label="Baseline: historical")
            ax.plot(new.theta_deg, new.candidate_mean, color=color, lw=1.4,
                    label="Candidate: fixed observations")
            ax.plot(new.theta_deg, new.baseline_mean, color="#333333", lw=1.2,
                    label="Baseline: fixed observations")
            ax.set_title(f"{chr(97+i)}  {short_name(candidate)} vs {short_name(new.baseline.iloc[0])}", loc="left")
            ax.set_ylabel("Mean nCER (lower is better)")
            ax.legend(fontsize=6.4, frameon=False)
            ax = axes[1, i]
            ax.axhline(0, color="#666666", lw=.8)
            ax.plot(old.theta_deg, old.delta_mean, "o--", color="#777777", mfc="white", ms=4, lw=.9,
                    label="Historical: observations redrawn")
            ax.plot(new.theta_deg, new.delta_mean, color=color, lw=1.4,
                    label="Search: observations fixed")
            ax.fill_between(new.theta_deg.to_numpy(),
                            (new.delta_mean-1.96*new.delta_sem).to_numpy(),
                            (new.delta_mean+1.96*new.delta_sem).to_numpy(),
                            color=color, alpha=.13, label="Pointwise +/-1.96 SEM")
            extra = new[new.theta_deg.isin(added)]
            ax.scatter(extra.theta_deg, extra.delta_mean, marker="x", color=color, s=12,
                       linewidths=.7, label="Added evaluation")
            for r in roots.itertuples():
                ax.axvspan(r.lower_deg, r.upper_deg, color=color, alpha=.3)
                ax.plot(r.estimate_deg, 0, "D", color=color, ms=3.5)
            ax.set_title(f"{chr(97+len(candidates)+i)}  Risk difference and search intervals", loc="left")
            ax.set_ylabel("Mean nCER difference\ncandidate - baseline")
            ax.legend(fontsize=6.4, frameon=False, loc="best")
            for ax in axes[:, i]:
                ax.set_xlabel("Rotation angle (degrees)")
                ax.set_xlim(-1, 91)
                ax.grid(alpha=.16)
        save_figure(fig, output, "linear_boundary_comparison")


def plot_intervals(history_intervals, intervals, candidates, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(9.2, max(3.2, len(candidates)*1.1)), layout="constrained")
        ticks, labels = [], []
        for i, candidate in enumerate(candidates):
            center = 2*(len(candidates)-i-1)
            for y, data, color, label in (
                (center+.30, history_intervals, "#777777", "Historical coarse brackets"),
                (center-.30, intervals, COLORS[i % len(COLORS)], "Fixed-data numerical brackets"),
            ):
                subset = data[data.candidate == candidate]
                ticks.append(y)
                labels.append(f"{short_name(candidate)} / {'historical' if y > center else 'fixed data'}")
                if subset.empty:
                    ax.text(2, y, "No sign change observed", va="center", fontsize=8, color=color)
                for j, r in enumerate(subset.itertuples()):
                    ax.plot([r.lower_deg, r.upper_deg], [y, y], color=color, lw=4)
                    ax.plot([r.lower_deg, r.upper_deg], [y, y], "|", color=color, ms=9)
                    digits = 2 if y > center else 4
                    ax.annotate(f"[{r.lower_deg:.{digits}f}, {r.upper_deg:.{digits}f}]",
                                ((r.lower_deg+r.upper_deg)/2, y), xytext=(0, 8 if j % 2 == 0 else -15),
                                textcoords="offset points", ha="center", fontsize=7, color=color)
        ax.set_yticks(ticks, labels, fontsize=8)
        ax.set_xlim(-1, 91)
        ax.set_ylim(-.8, 2*len(candidates)-1)
        ax.set_xlabel("Rotation angle (degrees)")
        ax.set_title("Historical candidate ranges and fixed-data numerical localization", loc="left", fontsize=10)
        ax.grid(axis="x", alpha=.2)
        fig.suptitle("Different sampling protocols; intervals are not statistical confidence intervals", fontsize=9)
        save_figure(fig, output, "linear_boundary_intervals")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", default="artifact/linear-simulation/final")
    p.add_argument("--manifest", type=Path, help="Boundary run metadata, if stored outside the input directory.")
    p.add_argument("--output-dir", default=None,
                   help="Default: INPUT_DIR/figures, or artifacts/replots/linear_boundary for curated CSVs.")
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[2], help=argparse.SUPPRESS)
    args = p.parse_args(argv)
    root = args.repo_root.resolve()
    data_dir = resolve(args.input_dir, root)
    default_output = data_dir / "figures"
    if data_dir.is_relative_to(root / "results"):
        default_output = root / "artifacts/replots/linear_boundary"
    output = resolve(args.output_dir, root) if args.output_dir else default_output
    names = ["boundary_manifest.json", "history_summary.csv", "history_brackets.csv",
             "curve_summary.csv", "boundary_intervals.csv", "evaluations.csv"]
    manifest_path = resolve(args.manifest, root) if args.manifest else data_dir / names[0]
    inputs = [manifest_path, *(data_dir / name for name in names[1:])]
    missing = [str(path) for path in inputs if not path.is_file()]
    if missing:
        p.error(f"Missing saved search data: {missing}. First run run_linear_boundary.py.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["status"] not in ("complete", "budget_limited"):
        p.error("Search is incomplete; finish or resume the search before plotting.")
    history, history_intervals, current, intervals, evaluations = [pd.read_csv(path) for path in inputs[1:]]
    candidates = manifest["protocol"]["candidates"]
    if set(current.candidate) != set(candidates):
        raise ValueError("Candidate methods differ from the saved run manifest.")
    if not np.isfinite(current[["theta_deg", "candidate_mean", "baseline_mean", "delta_mean"]]).all().all():
        raise ValueError("Nonfinite values in saved curve data.")
    output.mkdir(parents=True, exist_ok=True)
    plot_comparison(history, current, intervals, evaluations, candidates, output)
    plot_intervals(history_intervals, intervals, candidates, output)
    history.to_csv(output / "figure_source_historical.csv", index=False)
    current.to_csv(output / "figure_source_fixed_data.csv", index=False)
    intervals.to_csv(output / "figure_source_intervals.csv", index=False)
    provenance = dict(plot_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sources={name:hashlib.sha256(path.read_bytes()).hexdigest() for name, path in zip(names, inputs)},
        matplotlib=matplotlib.__version__, transformations="No smoothing. Lines connect evaluated positions.",
        uncertainty="Pointwise +/-1.96 SEM of paired differences across the original SEM replicates; not simultaneous.",
        note="Historical curves redraw observations at each angle; search curves reuse the original angle-zero blocks. "
             "Do not interpret interval-width differences as refinement of the identical historical empirical curve.",
        interval_type="numerical sign-change bracket, not a statistical confidence interval",
        global_root_count_certified=False)
    (output/"figure_manifest.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    caption = (
        "图1：原有32维线性实验与固定数据边界搜索。上排为候选方法和基线的平均nCER；"
        "下排为同一实验编号内配对后求均值的nCER差。历史虚线点直接来自原有direction/raw.csv，"
        "每个角度重新抽取观测样本；新增实线使用原零角度的固定观测样本和增强随机数，"
        "因此二者不代表同一条经验曲线。叉号为新增评估位置；连线仅连接已评估位置，没有平滑。"
        "阴影为点态±1.96 SEM，不是同时置信带。窄竖带为数值变号区间。\n\n"
        "图2：历史相邻变号候选区间与固定数据数值定位区间。二者抽样协议不同；"
        "数值区间不是统计置信区间。有限网格之间仍可能存在未发现的交点，不宣称完整根数。\n"
    )
    (output/"figure_captions_zh.txt").write_text(caption, encoding="utf-8")
    print(f"Saved two figures (PNG/PDF/SVG), source tables and captions to {output}")


if __name__ == "__main__":
    main()
