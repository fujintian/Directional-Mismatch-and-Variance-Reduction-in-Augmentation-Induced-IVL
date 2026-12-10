"""Refine directional crossings using the repository's original linear experiment.

Run from the repository: .venv/Scripts/python.exe run_linear_boundary.py
No figures are produced here. See plot_linear_boundary.py and LINEAR_BOUNDARY.md.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import time
from datetime import datetime, timezone

# These estimators use NumPy linear algebra. Avoid BLAS oversubscription.
for _name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
sys.dont_write_bytecode = True

import numpy as np
import pandas as pd

DEFAULT_CANDIDATES = ["DA+IVL-Fixed", "DA+IVL-MC10-Fixed", "DA+IVL-AMC10-Fixed"]
SUPPORTED = ["DA+IVL-Fixed"] + [
    f"DA+IVL-{kind}{m}-Fixed" for kind in ("MC", "AMC") for m in (2, 5, 10)
]
ALPHA = 0.1  # Same fixed value as src/experiments/simulation/linear.py.
SOURCE_FILES = [
    "src/sem/simulation/linear.py", "src/sem/abstract.py",
    "src/data_augmentors/simulation/linear.py", "src/data_augmentors/abstract.py",
    "src/regressors/ivl.py", "src/regressors/erm.py", "src/regressors/abstract.py",
    "src/experiments/simulation/linear.py", "src/experiments/utils.py",
    "src/evaluation_extended.py",
]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def write_csv(path, frame):
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig", float_format="%.17g")
    tmp.replace(path)


def angle_key(theta_deg):
    return round(float(theta_deg), 10)


def repo_path(value, root):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (root / path).resolve()


def load_history(history_dir, config_path=None):
    config_path = config_path or history_dir / "manifest.json"
    raw_path = history_dir / "direction/raw.csv"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    frame = pd.read_csv(raw_path)
    required = {"experiment", "run_seed", "theta", "method", "ncer"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Historical CSV missing columns: {required - set(frame.columns)}")
    if frame.duplicated(["experiment", "theta", "method"]).any():
        raise ValueError("Duplicate historical experiment-angle-method rows.")
    if set(frame.run_seed) != {config["seed"]} or config["seed"] < 0:
        raise ValueError("Need one recorded nonnegative seed matching the manifest.")
    ids = sorted(frame.experiment.unique())
    if ids != list(range(config["n_experiments"])):
        raise ValueError("Historical experiment IDs do not match the original manifest.")
    angles = np.linspace(0, np.pi / 2, int(config["sweep_samples"]))
    if not np.allclose(sorted(frame.theta.unique()), angles, rtol=0, atol=1e-12):
        raise ValueError("Historical angles differ from DirectionSweep.param_sweep().")
    frame["theta_deg"] = np.degrees(frame.theta)
    return config, frame


def load_models(root):
    sys.path.insert(0, str(root))
    from loguru import logger
    logger.remove()
    logger.add(sys.stderr, level="WARNING")
    from src.sem.simulation.linear import LinearSimulationSEM
    from src.data_augmentors.simulation.linear import NullSpaceTranslation
    from src.regressors.erm import LeastSquaresClosedForm
    from src.regressors.ivl import (
        LeastSquaresClosedFormIVlike,
        MonteCarloLeastSquaresIVlike,
        AntitheticMonteCarloIVlike,
    )
    return (LinearSimulationSEM, NullSpaceTranslation, LeastSquaresClosedForm,
            LeastSquaresClosedFormIVlike, MonteCarloLeastSquaresIVlike,
            AntitheticMonteCarloIVlike)


def make_anchor_blocks(config, models, count=None):
    """Replay the original construction order, including all SEMs before any data.

    Even --check constructs all 32 SEM/DA objects: creating only the first SEM
    would shift the RNG stream and would NOT reproduce the historical dataset.
    """
    SEM, DA = models[:2]
    np.random.seed(int(config["seed"]))
    objects = []
    for _ in range(int(config["n_experiments"])):
        sem = SEM()
        da = DA(sem.W_XY, kernel_dim=int(config["kernel_dim"]), theta=config["theta"])
        objects.append((sem, da))
    blocks = []
    count = len(objects) if count is None else count
    for i, (sem, da) in enumerate(objects[:count]):
        X, y = sem(N=int(config["n_samples"]))
        GX, G = da.augment(X, theta=0.0)
        blocks.append(dict(experiment=i, sem=sem, da=da, X=X, y=y, G=G, GX=GX))
    return blocks


def fit_at_angle(block, theta_deg, method, models, seed):
    _, _, ERM, IVL, MC, AMC = models
    X, y, G, da = (block[k] for k in ("X", "y", "G", "da"))
    da.theta = np.deg2rad(theta_deg)
    # Reuse the actual repository rotation, with the original first G fixed.
    GX = X + G @ da._mixed_basis(da.theta)
    if method in ("ERM", "DA+ERM"):
        model = ERM().fit(X if method == "ERM" else GX, y)
    else:
        if method == "DA+IVL-Fixed":
            model = IVL(alpha=ALPHA)
        else:
            token = method.split("-")[1]
            antithetic = token.startswith("AMC")
            members = int(token[3:] if antithetic else token[2:])
            cls = AMC if antithetic else MC
            model = cls(alpha=ALPHA, n_estimators=members, seed=seed)
        model.fit(X=X, y=y, G=G, GX=GX, da=da, raw_X=X)
    beta = block["sem"].solution
    squared_error = float(np.sum((model.solution - beta) ** 2))
    # Exactly the nCER formula in continuous_metrics / estimation_error.
    ncer = squared_error / (squared_error + float(np.sum(beta ** 2)))
    if not np.isfinite(ncer):
        raise FloatingPointError(f"Nonfinite nCER: {method}, {theta_deg}, {block['experiment']}")
    return ncer, squared_error


def evaluate_blocks(blocks, angle, methods, models, seed, phase):
    rows = []
    for block in blocks:
        for method in methods:
            ncer, mse = fit_at_angle(block, angle, method, models, seed)
            rows.append(dict(theta_deg=angle_key(angle), theta_rad=float(np.deg2rad(angle)),
                             experiment=block["experiment"], method=method, ncer=ncer,
                             coefficient_squared_error=mse, phase=phase))
    return pd.DataFrame(rows)


def verify_anchor(anchor_frame, history, tolerance):
    expected = history[np.isclose(history.theta, 0.0)][["experiment", "method", "ncer"]]
    merged = anchor_frame.merge(expected, on=["experiment", "method"],
                                suffixes=("_reproduced", "_historical"), validate="one_to_one")
    if len(merged) != len(anchor_frame):
        raise ValueError("Some anchor estimates have no historical reference.")
    merged["absolute_error"] = abs(merged.ncer_reproduced - merged.ncer_historical)
    if merged.absolute_error.max() > tolerance:
        raise ValueError(
            f"Historical reproduction failed: max error {merged.absolute_error.max():.3g} "
            f"> {tolerance}. Check source versions/manifest; no boundary search was run."
        )
    return merged


def paired_summary(raw, candidates, baseline):
    rows = []
    for angle, group in raw.groupby("theta_deg", sort=True):
        pivot = group.pivot(index="experiment", columns="method", values="ncer")
        if pivot.isna().any().any():
            raise ValueError(f"Unpaired or missing values at {angle} degrees.")
        for candidate in candidates:
            delta = pivot[candidate] - pivot[baseline]
            rows.append(dict(theta_deg=float(angle), candidate=candidate, baseline=baseline,
                             n=len(delta), candidate_mean=float(pivot[candidate].mean()),
                             baseline_mean=float(pivot[baseline].mean()),
                             delta_mean=float(delta.mean()),
                             delta_sem=float(delta.sem()) if len(delta) > 1 else np.nan))
    return pd.DataFrame(rows)


def crossing_rows(summary, tolerance):
    """Observed sign changes only. Same signs do not certify absence of roots."""
    rows = []
    for candidate, frame in summary.groupby("candidate", sort=False):
        frame = frame.sort_values("theta_deg")
        values = list(frame.itertuples())
        for left, right in zip(values, values[1:]):
            if left.delta_mean * right.delta_mean >= 0:
                continue
            width = right.theta_deg - left.theta_deg
            rows.append(dict(candidate=candidate, baseline=left.baseline,
                             lower_deg=left.theta_deg, upper_deg=right.theta_deg,
                             width_deg=width, delta_lower=left.delta_mean,
                             delta_upper=right.delta_mean,
                             estimate_deg=(left.theta_deg + right.theta_deg) / 2,
                             estimate_definition="bracket_midpoint",
                             transition="IVL_to_baseline" if left.delta_mean < 0 else "baseline_to_IVL",
                             status="localized_sign_change" if width <= tolerance else "needs_refinement",
                             global_root_count_certified=False, statistical_confidence_interval=False))
    return pd.DataFrame(rows, columns=["candidate", "baseline", "lower_deg", "upper_deg",
        "width_deg", "delta_lower", "delta_upper", "estimate_deg", "estimate_definition",
        "transition", "status", "global_root_count_certified", "statistical_confidence_interval"])


def search(evaluate, summary, coarse_angles, candidates, tolerance, max_gap, max_evaluations):
    """Coverage guard followed by sign-bracket refinement; caches shared by methods."""
    for angle in coarse_angles:
        if not evaluate(angle, "coarse"):
            break
    # A finite guard mesh catches additional sign reversals, but cannot certify
    # completeness without a structural bound. Record that limit in every result.
    while True:
        table = summary()
        angles = np.sort(table.theta_deg.unique())
        gaps = np.diff(angles)
        if not len(gaps) or max(gaps) <= max_gap + 1e-9:
            break
        i = int(np.argmax(gaps))
        if not evaluate((angles[i] + angles[i + 1]) / 2, "coverage_guard"):
            break
    while True:
        brackets = crossing_rows(summary(), tolerance)
        pending = brackets[brackets.width_deg > tolerance + 1e-9]
        if pending.empty:
            break
        row = pending.sort_values("width_deg", ascending=False).iloc[0]
        mid = (row.lower_deg + row.upper_deg) / 2
        if not evaluate(mid, "refinement"):
            break
    return crossing_rows(summary(), tolerance)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[4],
                   help=argparse.SUPPRESS)
    p.add_argument("--history-dir", help="Directory containing direction/raw.csv.")
    p.add_argument("--history-manifest", help="Configuration JSON stored outside --history-dir.")
    p.add_argument("--output-dir", default="artifact/linear-simulation/final")
    p.add_argument("--candidates", nargs="+", choices=SUPPORTED, default=DEFAULT_CANDIDATES)
    p.add_argument("--baseline", choices=["DA+ERM", "ERM"], default="DA+ERM")
    p.add_argument("--tol-deg", type=float, default=0.05, help="Numerical bracket width, not a confidence interval.")
    p.add_argument("--max-gap-deg", type=float, default=5.0, help="Maximum spacing in the coverage guard.")
    p.add_argument("--max-evaluations", type=int, default=256)
    p.add_argument("--history-atol", type=float, default=1e-8)
    p.add_argument("--resume", action="store_true", help="Reuse a checkpoint with identical sources/settings.")
    p.add_argument("--dry-run", action="store_true", help="Inspect paths/configuration without fitting or writing.")
    p.add_argument("--check", action="store_true", help="Reproduce only the first historical block; no output or search.")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    root = args.repo_root.resolve()
    archived_history = root / "results/simulation/linear"
    archived_manifest = root / "metadata/simulation/linear/manifest.json"
    if args.history_dir:
        history_dir = repo_path(args.history_dir, root)
    elif (archived_history / "direction/raw.csv").is_file() and archived_manifest.is_file():
        history_dir = archived_history
    else:
        history_dir = root / "artifacts/linear_simulation/final"
    config_path = history_dir / "manifest.json"
    if args.history_manifest:
        config_path = repo_path(args.history_manifest, root)
    elif history_dir == archived_history:
        config_path = archived_manifest
    output = repo_path(args.output_dir, root)
    config, historical = load_history(history_dir, config_path)
    candidates = list(dict.fromkeys(args.candidates))
    methods = [args.baseline] + candidates
    missing = set(methods) - set(historical.method)
    if missing:
        raise ValueError(f"Methods absent from historical results: {missing}")
    if not 0 < args.tol_deg <= args.max_gap_deg <= 90:
        raise ValueError("Require 0 < tol-deg <= max-gap-deg <= 90.")
    if args.max_evaluations < config["sweep_samples"]:
        raise ValueError("max-evaluations must cover the original coarse angles.")
    if output == history_dir or output in history_dir.parents:
        raise ValueError("Use a separate new output directory; historical data are inputs.")
    coarse = np.degrees(np.linspace(0, np.pi / 2, config["sweep_samples"])).tolist()
    source_paths = [root / s for s in SOURCE_FILES] + [config_path, history_dir / "direction/raw.csv"]
    hashes = {str(p): sha256(p) for p in source_paths}
    protocol = dict(seed=config["seed"], n_samples=config["n_samples"],
                    n_experiments=config["n_experiments"], kernel_dim=config["kernel_dim"],
                    alpha=ALPHA, candidates=candidates, baseline=args.baseline, coarse_angles_deg=coarse,
                    tolerance_deg=args.tol_deg, max_gap_deg=args.max_gap_deg,
                    max_evaluations=args.max_evaluations, history_atol=args.history_atol,
                    anchor="original DirectionSweep angle-zero observations and initial augmentation",
                    sampling="freeze observations, initial G, and existing MC/AMC member seeds across angles",
                    metric="mean of per-experiment nCER; nCER = squared_error / (squared_error + squared_true_norm)")
    signature = hashlib.sha256(json.dumps([protocol, hashes, sha256(__file__)], sort_keys=True).encode()).hexdigest()
    print(json.dumps(dict(history=str(history_dir), output=str(output), **protocol), indent=2), flush=True)
    if args.dry_run:
        return
    print("Importing original SEM, augmenter and estimators...", flush=True)
    models = load_models(root)
    blocks = make_anchor_blocks(config, models, count=1 if args.check else None)
    print(f"Reproducing {len(blocks)} historical angle-zero blocks...", flush=True)
    anchor = evaluate_blocks(blocks, 0, methods, models, config["seed"], "coarse")
    verified = verify_anchor(anchor, historical, args.history_atol)
    print(f"PASS: {len(verified)} historical nCER values; max error={verified.absolute_error.max():.3g}", flush=True)
    if args.check:
        return
    marker = output / "boundary_manifest.json"
    if marker.exists():
        previous = json.loads(marker.read_text(encoding="utf-8"))
        if not args.resume:
            raise ValueError("Output already exists. Use --resume or a different --output-dir.")
        if previous["signature"] != signature:
            raise ValueError("Resume rejected: source hashes or configuration changed; use a new output directory.")
    elif args.resume:
        raise ValueError("No boundary_manifest.json to resume.")
    elif output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is nonempty without this experiment's manifest; choose a new directory.")
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), protocol=protocol,
                    source_hashes=hashes, script_sha256=sha256(__file__), signature=signature,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    historical_data_dir=str(history_dir), status="running",
                    historical_anchor_values_verified=len(verified),
                    historical_anchor_max_error=float(verified.absolute_error.max()),
                    causal_dimension=int(blocks[0]["X"].shape[1]),
                    global_root_count_certified=False, statistical_confidence_interval=False)
    if args.resume:
        for name, expected_hash in previous.get("dataset_hashes", {}).items():
            saved = output / "datasets" / name
            if not saved.is_file() or sha256(saved) != expected_hash:
                raise ValueError(f"Saved dataset is missing or changed: {name}")
    else:
        write_json(marker, manifest)
    write_csv(output / "anchor_reproduction.csv", verified)
    write_csv(output / "history_raw.csv", historical)
    historical_summary = paired_summary(historical[historical.method.isin(methods)], candidates, args.baseline)
    write_csv(output / "history_summary.csv", historical_summary)
    write_csv(output / "history_brackets.csv", crossing_rows(historical_summary, args.tol_deg))
    data_dir = output / "datasets"
    data_dir.mkdir(exist_ok=True)
    for block in blocks:
        file = data_dir / f"experiment_{block['experiment']:03d}.npz"
        if not file.exists():
            np.savez_compressed(file, X=block["X"], y=block["y"], G=block["G"],
                beta=block["sem"].solution, W_CXY=block["sem"].W_CXY,
                W_YX=block["sem"].W_YX, safe_basis=block["da"].W_ZXtilde)
    manifest["dataset_hashes"] = {p.name: sha256(p) for p in sorted(data_dir.glob("*.npz"))}
    cache = {0.0: anchor}
    if args.resume and (output / "evaluations.csv").exists():
        existing = pd.read_csv(output / "evaluations.csv")
        for angle, group in existing.groupby("theta_deg"):
            expected = {(i, m) for i in range(len(blocks)) for m in methods}
            observed = set(zip(group.experiment, group.method))
            if observed != expected or len(group) != len(expected):
                raise ValueError(f"Incomplete checkpoint at {angle} degrees.")
            if not np.isfinite(group[["ncer", "coefficient_squared_error"]]).all().all():
                raise ValueError(f"Nonfinite checkpoint at {angle} degrees.")
            cache[angle_key(angle)] = group
        verify_anchor(cache[0.0], historical, args.history_atol)
    write_json(marker, manifest)
    start = time.perf_counter()

    def raw_frame():
        return pd.concat([cache[k] for k in sorted(cache)], ignore_index=True)

    def summary():
        return paired_summary(raw_frame(), candidates, args.baseline)

    def evaluate(angle, phase):
        angle = angle_key(angle)
        if angle in cache:
            return True
        if len(cache) >= args.max_evaluations:
            return False
        tick = time.perf_counter()
        cache[angle] = evaluate_blocks(blocks, angle, methods, models, config["seed"], phase)
        write_csv(output / "evaluations.csv", raw_frame())
        print(f"[{len(cache):3d}/{args.max_evaluations}] theta={angle:.6f} deg, "
              f"{phase}, {time.perf_counter()-tick:.2f}s", flush=True)
        return True

    write_csv(output / "evaluations.csv", raw_frame())
    intervals = search(evaluate, summary, coarse, candidates, args.tol_deg,
                       args.max_gap_deg, args.max_evaluations)
    table = summary()
    angles = np.sort(table.theta_deg.unique())
    write_csv(output / "curve_summary.csv", table)
    write_csv(output / "boundary_intervals.csv", intervals)
    near_zero = table[abs(table.delta_mean) < 1e-12].copy()
    near_zero["status"] = "near_zero_sample_requires_separate_check"
    write_csv(output / "near_zero_samples.csv", near_zero)
    segments = []
    for candidate, frame in table.groupby("candidate", sort=False):
        records = list(frame.sort_values("theta_deg").itertuples())
        for a, b in zip(records, records[1:]):
            status = ("observed_sign_change" if a.delta_mean*b.delta_mean < 0 else
                      "both_sampled_endpoints_negative" if a.delta_mean < 0 and b.delta_mean < 0 else
                      "both_sampled_endpoints_positive" if a.delta_mean > 0 and b.delta_mean > 0 else
                      "near_zero_endpoint")
            segments.append(dict(candidate=candidate, lower_deg=a.theta_deg, upper_deg=b.theta_deg,
                                 endpoint_status=status, interior_certified=False))
    write_csv(output / "sampled_segments.csv", pd.DataFrame(segments))
    manifest.update(status="complete" if (intervals.empty or (intervals.width_deg <= args.tol_deg).all())
                    and max(np.diff(angles)) <= args.max_gap_deg+1e-9 else "budget_limited",
                    unique_angles=len(angles), extra_angles_vs_original_grid=len(angles)-len(coarse),
                    largest_sampled_gap_deg=float(max(np.diff(angles))),
                    observed_sign_change_brackets={m:int((intervals.candidate == m).sum()) for m in candidates},
                    near_zero_sample_count=len(near_zero), search_elapsed_seconds=time.perf_counter()-start,
                    interpretation="Numerical sign-change brackets on a fixed finite-sample mean nCER curve. "
                    "Same-sign gaps may contain hidden roots; no complete root count or confidence coverage is claimed.")
    write_json(marker, manifest)
    print(intervals.to_string(index=False) if len(intervals) else "No sign-changing brackets observed.")
    print(f"Saved data to {output}\nNext: python plot_linear_boundary.py", flush=True)


if __name__ == "__main__":
    main()
