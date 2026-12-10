"""Reproduce panels b and c of the Colored-MNIST prediction figure.

Run without options to export source_data/*.csv from the archived projected
controls and render both panels. Pass --from-csv to redraw from those three
tables alone. Use --results and --out to override the default directories.

Panel b follows the matched-control experiment: within each of five pairs,
MC uses (plus, independent) and AMC uses (plus, minus), in training order.
Panel c uses seed-paired nCER from raw.csv and the percentile bootstrap limits
saved in paired_tests.csv. test_position is the zero-based row in the fixed
test prediction arrays, not the original MNIST file index.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


REPO_ROOT = Path(__file__).resolve().parents[2]
ARCHIVED_RESULTS = REPO_ROOT / "results/real/colored_mnist/matched_controls/projected"
ARCHIVED_PREDICTIONS = REPO_ROOT / "data/figure_inputs/colored_mnist/predictions_42_beta.npz"
DEFAULT_RESULTS = REPO_ROOT / "artifacts/paper_revision_v2/controls/projected"
DEFAULT_OUT = REPO_ROOT / "artifacts/replots/cmnist_predictions_bc"
SCORES = "b_image_scores.csv"
EFFECTS = "c_seed_effects.csv"
INTERVALS = "c_bootstrap_intervals.csv"
LAWS = ("beta", "lognormal")
SEEDS = range(42, 52)
N_IMAGES = 10_000
BUDGET = 10


def paired_scores(results, predictions=None):
    with np.load(predictions or results / "predictions_42_beta.npz", allow_pickle=False) as cache:
        scores = {}
        for name, partner in (("mc10_score", "independent"), ("amc10_score", "minus")):
            members = [cache[f"{k}_{role}"] for k in range(BUDGET // 2)
                       for role in ("plus", partner)]
            if any(m.shape != (N_IMAGES, 1) for m in members):
                raise ValueError("Unexpected member prediction shape for the fixed test set.")
            # Preserve training-time float32 summation order, then export full precision.
            scores[name] = np.mean(members, axis=0).ravel().astype(np.float64)
    return pd.DataFrame({"test_position": np.arange(N_IMAGES), "seed": 42,
                         "law": "beta", "M": BUDGET, **scores})


def paired_effects(results):
    runs = pd.read_csv(results / "raw.csv", float_precision="round_trip")
    chosen = runs.loc[(runs["objective"] == "projected") & (runs["M"] == BUDGET)
                      & runs["law"].isin(LAWS) & runs["coupling"].isin(["MC", "AMC"])]
    paired = chosen.pivot(index=["law", "seed"], columns="coupling", values="ncer")
    paired = paired.rename(columns={"MC": "mc10_ncer", "AMC": "amc10_ncer"}).reset_index()
    paired["delta_amc_minus_mc"] = paired["amc10_ncer"] - paired["mc10_ncer"]
    tests = pd.read_csv(results / "paired_tests.csv", float_precision="round_trip")
    intervals = tests.loc[(tests["M"] == BUDGET) & tests["law"].isin(LAWS),
                          ["law", "M", "n", "delta", "lo", "hi"]]
    return paired, intervals


def validate(scores, paired, intervals):
    if (len(scores) != N_IMAGES or not np.array_equal(scores["test_position"], np.arange(N_IMAGES))
            or not (scores["seed"].eq(42) & scores["law"].eq("beta") & scores["M"].eq(BUDGET)).all()):
        raise ValueError("Expected each fixed test position once, in order, for seed 42 / Beta / M=10.")
    q = scores[["mc10_score", "amc10_score"]].to_numpy()
    if not np.isfinite(q).all() or not ((0 <= q) & (q <= 1)).all():
        raise ValueError("Invalid image score in source data.")
    keys = pd.MultiIndex.from_product([LAWS, SEEDS], names=["law", "seed"])
    if not paired.set_index(["law", "seed"]).sort_index().index.equals(keys):
        raise ValueError("Expected ten matched training seeds per augmentation law.")
    if sorted(intervals["law"]) != sorted(LAWS) or not intervals["M"].eq(BUDGET).all():
        raise ValueError("Expected one M=10 bootstrap interval per law.")
    metrics = paired[["mc10_ncer", "amc10_ncer", "delta_amc_minus_mc"]]
    if not np.isfinite(metrics.to_numpy()).all():
        raise ValueError("Incomplete seed pair or non-finite nCER.")
    np.testing.assert_allclose(paired["delta_amc_minus_mc"],
                               paired["amc10_ncer"] - paired["mc10_ncer"], rtol=0, atol=1e-14)
    for law in LAWS:
        diffs = paired.loc[paired["law"] == law].sort_values("seed")["delta_amc_minus_mc"].to_numpy()
        row = intervals.set_index("law").loc[law]
        if row["n"] != len(diffs):
            raise ValueError(f"{law}: different seed counts in the results and interval tables.")
        # Reproduce the run_controls_v2 bootstrap as an independent check of the saved limits.
        indices = np.random.default_rng(123).integers(0, len(diffs), (10_000, len(diffs)))
        lo, hi = np.quantile(diffs[indices].mean(axis=1), [.025, .975])
        np.testing.assert_allclose([diffs.mean(), lo, hi], row[["delta", "lo", "hi"]].to_numpy(float),
                                   rtol=0, atol=1e-12)


def export_tables(results, folder, predictions=None):
    scores = paired_scores(results, predictions)
    paired, intervals = paired_effects(results)
    validate(scores, paired, intervals)
    folder.mkdir(parents=True, exist_ok=True)
    for frame, name in ((scores, SCORES), (paired, EFFECTS), (intervals, INTERVALS)):
        frame.to_csv(folder / name, index=False, float_format="%.17g")


def plot_from_csv(folder, out):
    scores, paired, intervals = [pd.read_csv(folder / name, float_precision="round_trip")
                                 for name in (SCORES, EFFECTS, INTERVALS)]
    validate(scores, paired, intervals)
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#667078", "axes.linewidth": .8,
                         "xtick.color": "#38474f", "ytick.color": "#38474f"})
    fig, ax = plt.subplots(figsize=(5.2, 3.85))
    fig.subplots_adjust(left=.16, right=.91, bottom=.245, top=.84)
    bins = ax.hexbin(scores["mc10_score"], scores["amc10_score"], gridsize=37,
                     extent=(0, 1, 0, 1), mincnt=1, bins="log", cmap="viridis", linewidths=0)
    if int(bins.get_array().sum()) != len(scores):
        raise ValueError("Panel b did not include all test images.")
    ax.plot([0, 1], [0, 1], color="#b24d35", linestyle="--", linewidth=1.1)
    ticks = np.linspace(0, 1, 5)
    ax.set(xlim=(0, 1), ylim=(0, 1), xticks=ticks, yticks=ticks,
           xlabel="MC10 score", ylabel="AMC10 score")
    bar = fig.colorbar(bins, ax=ax, pad=.045, fraction=.055)
    bar.set_label("Images per bin", fontsize=9)
    bar.outline.set_visible(False)
    fig.text(.06, .925, "b    Paired scores on all test images", fontsize=12, weight="bold")
    fig.text(.08, .05, "Beta, seed 42. Fitted score for digit < 5.  10,000 test images.", fontsize=8.8)
    fig.savefig(out / "b_paired_scores.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.85))
    fig.subplots_adjust(left=.19, right=.95, bottom=.245, top=.84)
    intervals = intervals.set_index("law")
    for j, (law, color) in enumerate(zip(LAWS, ["#176783", "#a5483a"])):
        effects = paired.loc[paired["law"] == law].sort_values("seed")["delta_amc_minus_mc"]
        # Deterministic horizontal offsets identify individual points without changing their y-values.
        offsets = (np.arange(len(effects)) - (len(effects) - 1) / 2) * .029
        ax.scatter(j + offsets, effects, s=21, color=color, alpha=.75,
                   edgecolors="white", linewidths=.3, zorder=3)
        ci = intervals.loc[law]
        ax.errorbar(j + .26, ci.delta, yerr=[[ci.delta - ci.lo], [ci.hi - ci.delta]],
                    fmt="D", color="#242f35", markersize=5, elinewidth=1.35, capsize=3)
    ax.axhline(0, color="#62696b", linestyle="--", linewidth=1)
    ax.set_axisbelow(True)
    ax.grid(axis="y", linewidth=.5, color="#e3e7e8")
    ax.set(xlim=(-.36, 1.56), xticks=[0, 1], xticklabels=["Beta", "Lognormal"],
           ylabel="AMC10 − MC10 (nCER)")
    ymin = min(-.04, paired["delta_amc_minus_mc"].min() - .004, intervals["lo"].min() - .004)
    ymax = max(.05, paired["delta_amc_minus_mc"].max() + .004, intervals["hi"].max() + .004)
    ax.set_ylim(ymin, ymax)
    fig.text(.06, .925, "c    Pairing effect across training seeds", fontsize=12, weight="bold")
    fig.text(.08, .05, "Ten matched seeds per law. Diamond: mean. Bar: bootstrap 95% CI.", fontsize=8.8)
    fig.savefig(out / "c_pairing_effect.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, help="Directory with projected raw and paired-test CSVs.")
    parser.add_argument("--predictions", type=Path, help="Optional path to the projected seed-42 Beta NPZ.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Destination for figures and source_data/.")
    parser.add_argument("--from-csv", action="store_true", help="Only read the existing source_data/*.csv.")
    parser.add_argument("--source-data", type=Path, help="Directory with the three plotting CSVs.")
    args = parser.parse_args()
    if args.source_data and not args.from_csv:
        parser.error("--source-data requires --from-csv.")
    folder = args.source_data or args.out / "source_data"
    if not args.from_csv:
        results = args.results
        predictions = args.predictions
        if results is None:
            if ARCHIVED_RESULTS.is_dir() and ARCHIVED_PREDICTIONS.is_file():
                results = ARCHIVED_RESULTS
                predictions = predictions or ARCHIVED_PREDICTIONS
            else:
                results = DEFAULT_RESULTS
        export_tables(results, folder, predictions)
    plot_from_csv(folder, args.out)
    print(f"Saved panels b and c to {args.out}")


if __name__ == "__main__":
    main()

