"""Plot the fixed-data linear IVL boundary search from its recorded evaluations."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import transforms


BASELINE = "DA+ERM"
METHODS = {
    "DA+IVL-Fixed": ("IVL-Fixed", "#006B72", "o"),
    "DA+IVL-AMC10-Fixed": ("AMC10", "#6C4D94", "D"),
    "DA+IVL-MC10-Fixed": ("MC10", "#AD501C", "^"),
}
PHASES = {"coarse": "Initial grid", "coverage_guard": "Coverage", "refinement": "Bisection"}
INK, MUTED, HAIR = "#182A37", "#4D5E66", "#BECACE"


def read_results(folder, manifest=None):
    raw = pd.read_csv(folder / "evaluations.csv", float_precision="round_trip")
    brackets = pd.read_csv(folder / "boundary_intervals.csv", float_precision="round_trip")
    settings = json.loads((manifest or folder / "boundary_manifest.json").read_text(encoding="utf-8"))
    protocol = settings["protocol"]
    angles = raw[["theta_deg", "phase"]].drop_duplicates().sort_values("theta_deg")
    if angles.theta_deg.duplicated().any() or set(angles.phase) != set(PHASES):
        raise ValueError("Expected a single recorded search stage for each evaluated angle.")
    wide = raw.pivot(index=["theta_deg", "experiment"], columns="method", values="ncer")
    scores = wide[[BASELINE, *METHODS]]
    if not np.isfinite(scores).all().all():
        raise ValueError("Missing or invalid paired method scores.")
    replicate_ids = set(scores.index.get_level_values("experiment"))
    counts = scores.groupby(level="theta_deg").size()
    if len(replicate_ids) != protocol["n_experiments"] or not counts.eq(len(replicate_ids)).all():
        raise ValueError("The same full set of replicates is required at every angle.")
    gaps = scores[list(METHODS)].sub(scores[BASELINE], axis="index").groupby(level="theta_deg").mean()
    brackets = brackets.loc[brackets.baseline.eq(BASELINE)].set_index("candidate")
    if set(brackets.index) != set(METHODS) or not brackets.index.is_unique:
        raise ValueError("Expected exactly one numerical sign-change bracket per method.")
    for method, row in brackets.iterrows():
        observed = gaps.loc[[row.lower_deg, row.upper_deg], method].to_numpy()
        np.testing.assert_allclose(observed, [row.delta_lower, row.delta_upper], atol=1e-12, rtol=0)
        if not (observed[0] < 0 < observed[1] and 0 < row.upper_deg - row.lower_deg <= protocol["tolerance_deg"]):
            raise ValueError(f"Invalid sign change or stopping precision for {method}.")
    return angles, gaps, brackets, protocol


def panel_heading(fig, x, y, letter, title):
    fig.text(x, y, letter, fontsize=12, fontweight="bold", va="baseline")
    fig.text(x + 0.033, y, title, fontsize=11.2, fontweight="bold", va="baseline")


def draw_sampling(ax, angles, window):
    ax.axvspan(*window, color="#E4ECEC", lw=0, zorder=0)
    names = []
    for y, (phase, label) in zip([2, 1, 0], PHASES.items()):
        sampled = angles.loc[angles.phase.eq(phase), "theta_deg"]
        names.append(f"{label}  ({len(sampled)})")
        ax.hlines(y, 0, 90, color="#D8DFE0", lw=0.55)
        ax.vlines(sampled, y-0.25, y+0.25, color=["#183B4A", "#516D75", "#183B4A"][2-y],
                  lw=0.95, zorder=3)
    ax.set(xlim=(-0.5, 90.5), ylim=(-0.54, 2.55), yticks=[2, 1, 0], yticklabels=names)
    ticks = np.arange(0, 91, 15)
    ax.set_xticks(ticks, [f"{t}°" for t in ticks])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", length=2.5, pad=3)
    ax.spines["left"].set_visible(False)
    ax.annotate(f"{window[0]}–{window[1]}°", xy=(np.mean(window), 2.27),
                xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                color=MUTED, fontsize=7)


def draw_local_gaps(ax, gaps, window):
    measured = gaps.loc[window[0]:window[1]] * 1000
    ax.axhline(0, color=INK, lw=0.85, zorder=2)
    for y in [-8, -4, 4, 8]:
        ax.axhline(y, color="#E1E7E7", lw=0.55, zorder=0)
    for method, (label, color, marker) in METHODS.items():
        ax.plot(measured.index, measured[method], color=color, marker=marker, lw=1.05,
                markersize=2.65, markeredgewidth=0, clip_on=True)
        # The close MC10 and AMC10 endpoints use offset direct labels.
        last_x, last_y = measured.index[-1], measured[method].iloc[-1]
        offset = {"IVL-Fixed": 0.0, "AMC10": 0.75, "MC10": -0.95}[label]
        ax.annotate(label, (last_x, last_y), (window[1] + 0.14, last_y + offset),
                    ha="left", va="center", color=color, fontsize=7.4, fontweight="bold",
                    annotation_clip=False, clip_on=False,
                    arrowprops=dict(arrowstyle="-", color=color, lw=0.6, shrinkA=1, shrinkB=1))
    ax.set(xlim=window, ylim=(-10, 12), xticks=range(window[0], window[1]+1),
           yticks=[-8, -4, 0, 4, 8], xlabel="Rotation angle (°)",
           ylabel=r"Mean paired ΔnCER  ($\times 10^{-3}$)")
    ax.tick_params(length=3, pad=3)


def draw_endpoints(ax, brackets):
    ax.axvline(0, color=INK, lw=0.8, zorder=1)
    for y, (method, (label, color, marker)) in zip([2, 1, 0], METHODS.items()):
        row = brackets.loc[method]
        end_x = 1e5 * np.array([row.delta_lower, row.delta_upper])
        ax.hlines(y, -7, 7, color="#E2E7E8", lw=0.6)
        ax.hlines(y, *end_x, color=color, lw=2.1)
        ax.plot(end_x, [y, y], color=color, ls="none", marker=marker,
                ms=4.5, markeredgewidth=0.65, markeredgecolor="white", zorder=3)
        for x, theta in zip(end_x, [row.lower_deg, row.upper_deg]):
            ax.annotate(f"{theta:.4f}°", (x, y), (0, 6), textcoords="offset points",
                        ha="center", va="bottom", fontsize=7.35, color=color,
                        bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
        ax.text(-0.02, y, label, transform=transforms.blended_transform_factory(ax.transAxes, ax.transData),
                ha="right", va="center", fontsize=7.5, color=color, fontweight="bold")
    ax.set(xlim=(-7.5, 7.5), ylim=(-0.56, 2.65), xticks=[-6, -3, 0, 3, 6], yticks=[],
           xlabel=r"Mean paired ΔnCER  ($\times 10^{-5}$)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", length=3, pad=3)


def plot(folder, output, manifest=None):
    angles, gaps, brackets, protocol = read_results(folder, manifest)
    refined = angles.loc[angles.phase.eq("refinement"), "theta_deg"]
    window = (int(np.floor(refined.min())), int(np.ceil(refined.max())))
    output.mkdir(parents=True, exist_ok=True)
    settings = {"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
                "font.size": 8, "text.color": INK, "axes.labelcolor": INK, "axes.labelsize": 8.3,
                "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": HAIR,
                "axes.linewidth": 0.65, "xtick.color": MUTED, "ytick.color": MUTED,
                "xtick.labelsize": 7.6, "ytick.labelsize": 7.6, "axes.labelpad": 5,
                "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"}
    with plt.rc_context(settings):
        fig = plt.figure(figsize=(7.65, 4.52))
        panel_heading(fig, 0.026, 0.939, "a", "Angular search")
        fig.text(0.974, 0.941, f"{protocol['n_experiments']} fixed SEM replicates   ·   {len(angles)} evaluated angles",
                 color=MUTED, fontsize=8.0, ha="right")
        draw_sampling(fig.add_axes([0.160, 0.719, 0.804, 0.156]), angles, window)
        panel_heading(fig, 0.026, 0.574, "b", "Risk near the switch")
        panel_heading(fig, 0.577, 0.574, "c", "Final bracket endpoints")
        draw_local_gaps(fig.add_axes([0.100, 0.167, 0.352, 0.343]), gaps, window)
        draw_endpoints(fig.add_axes([0.662, 0.167, 0.300, 0.343]), brackets)
        width = (brackets.upper_deg - brackets.lower_deg)
        width_text = (f"{width.iloc[0]:.4f}°" if len(set(width.round(4))) == 1
                      else f"{width.min():.4f}–{width.max():.4f}°")
        fig.text(0.026, 0.025, "ΔnCER = IVL configuration − DA-ERM. Negative values favor IVL.",
                 fontsize=7.15, color=MUTED)
        fig.text(0.974, 0.025, f"Numerical bracket width  {width_text}", fontsize=7.15, color=MUTED, ha="right")
        stem = output / "linear_switch_intervals"
        fig.savefig(stem.with_suffix(".pdf"), metadata={"Title": "Linear IVL switch intervals under a fixed-data angular search"})
        fig.savefig(stem.with_suffix(".png"), dpi=420)
        plt.close(fig)


if __name__ == "__main__":
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=repo / "artifact/linear-simulation/final")
    parser.add_argument("--manifest", type=Path, help="Boundary run metadata, if stored outside the CSV directory.")
    parser.add_argument("--output", type=Path, default=repo / "artifacts/replots/linear_switch")
    args = parser.parse_args()
    plot(args.data, args.output, args.manifest)
