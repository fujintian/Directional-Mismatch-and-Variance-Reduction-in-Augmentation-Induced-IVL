from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.linear_model import LinearRegression

from src.data_augmentors.abstract import DataAugmenter
from src.regressors.ivl import (
    AntitheticMonteCarloIVlike,
    LeastSquaresClosedFormIVlike,
    MonteCarloLeastSquaresIVlike,
)


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "ihdp"
TRAIN_PATH = DATA_DIR / "ihdp_npci_1-100.train.npz"
TEST_PATH = DATA_DIR / "ihdp_npci_1-100.test.npz"


class IHDPDirectionAugmenter(DataAugmenter):
    """Outcome-null translation in real IHDP covariate space."""

    def __init__(
        self,
        causal_direction: np.ndarray,
        theta: float = 0.0,
        gamma: float = 1.0,
    ):
        direction = np.asarray(causal_direction, dtype=float).reshape(-1)
        if direction.shape[0] != 25:
            raise ValueError("IHDP causal direction must have 25 entries.")
        if not -1e-9 <= theta <= np.pi / 2.0 + 1e-9:
            raise ValueError("theta must lie in [0, pi/2].")

        norm = np.linalg.norm(direction)
        if norm <= 1e-12:
            raise ValueError("causal direction must be non-zero")
        self.causal_direction = direction / norm
        self.theta = float(np.clip(theta, 0.0, np.pi / 2.0))
        self.gamma = float(gamma)
        self.null_basis = self._null_space(
            self.causal_direction.reshape(1, -1)
        ).T
        self.param_dimension = self.null_basis.shape[0]

    @property
    def augmentation(self) -> str:
        return "ihdp-outcome-null-translation"

    @property
    def supports_antithetic(self) -> bool:
        return True

    @property
    def causal_leakage(self) -> float:
        return float(np.sin(self.theta) ** 2)

    @property
    def alignment_gap(self) -> float:
        return float(
            np.cos(self.theta) ** 2 - np.sin(self.theta) ** 2
        )

    @staticmethod
    def _null_space(matrix: np.ndarray) -> np.ndarray:
        _, singular_values, vt = np.linalg.svd(matrix)
        tolerance = 1e-12 * max(1.0, float(singular_values[0]))
        rank = int(np.sum(singular_values >= tolerance))
        return vt[rank:].T

    def _basis(self, theta: float) -> np.ndarray:
        mixed = (
            np.cos(theta) * self.null_basis[0]
            + np.sin(theta) * self.causal_direction
        )
        mixed = mixed / np.linalg.norm(mixed)
        covariate_basis = np.vstack(
            [mixed, self.null_basis[1:]]
        )
        return covariate_basis

    def _sample_G(self, n: int) -> np.ndarray:
        return np.random.randn(n, self.param_dimension) * self.gamma

    def augment(
        self,
        X: np.ndarray,
        gamma: float | None = None,
        theta: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        if gamma is not None and gamma != 1.0:
            scale = float(gamma) * self.gamma
        else:
            scale = self.gamma
        theta = self.theta if theta is None else float(theta)
        G = np.random.randn(
            len(X), self.param_dimension
        ) * scale
        GX = X + G @ self._basis(theta)
        return GX, G

    def antithetic_pair(
        self,
        X: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        G = np.random.randn(
            len(X), self.param_dimension
        ) * self.gamma
        basis = self._basis(self.theta)
        plus = X + G @ basis
        minus = X - G @ basis
        return plus, G, minus, -G


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_to_csv(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def standardize(train: np.ndarray, test: np.ndarray):
    mean = train.mean(axis=0, keepdims=True)
    std = train.std(axis=0, keepdims=True)
    std = np.where(std < 1e-8, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def fit_linear(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0].reshape(-1)


def fit_mc_erm(
    X: np.ndarray,
    y: np.ndarray,
    da: IHDPDirectionAugmenter,
    n_estimators: int,
    seed: int,
) -> np.ndarray:
    estimates = []
    state = np.random.get_state()
    try:
        for member in range(n_estimators):
            np.random.seed(seed + member)
            GX, _ = da.augment(X)
            estimates.append(fit_linear(GX, y))
    finally:
        np.random.set_state(state)
    return np.mean(estimates, axis=0)


def fit_method(
    method: str,
    X: np.ndarray,
    y: np.ndarray,
    da: IHDPDirectionAugmenter,
    seed: int,
    alpha: float,
) -> tuple[np.ndarray, float]:
    started = time.perf_counter()
    if method == "ERM":
        W = fit_linear(X, y)
    elif method == "DA+ERM":
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            GX, _ = da.augment(X)
        finally:
            np.random.set_state(state)
        W = fit_linear(GX, y)
    elif method == "DA+MC-ERM":
        W = fit_mc_erm(X, y, da, n_estimators=5, seed=seed)
    elif method == "DA+IVL-Fixed":
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            GX, G = da.augment(X)
        finally:
            np.random.set_state(state)
        estimator = LeastSquaresClosedFormIVlike(alpha=alpha)
        estimator.fit(X=GX, y=y, G=G, GX=GX)
        W = np.asarray(estimator.solution).reshape(-1)
    elif method.startswith("DA+IVL-MC"):
        n_estimators = int(method.split("MC", 1)[1])
        state = np.random.get_state()
        try:
            np.random.seed(seed)
            GX, G = da.augment(X)
        finally:
            np.random.set_state(state)
        estimator = MonteCarloLeastSquaresIVlike(
            alpha=alpha,
            n_estimators=n_estimators,
            seed=seed,
        )
        estimator.fit(
            X=GX,
            y=y,
            G=G,
            GX=GX,
            da=da,
            raw_X=X,
        )
        W = np.asarray(estimator.solution).reshape(-1)
    elif method.startswith("DA+IVL-AMC"):
        n_estimators = int(method.split("AMC", 1)[1])
        estimator = AntitheticMonteCarloIVlike(
            alpha=alpha,
            n_estimators=n_estimators,
            seed=seed,
        )
        GX, G = da.augment(X)
        estimator.fit(
            X=GX,
            y=y,
            G=G,
            GX=GX,
            da=da,
            raw_X=X,
        )
        W = np.asarray(estimator.solution).reshape(-1)
    else:
        raise ValueError(f"Unknown method: {method}")
    return W, time.perf_counter() - started


def ncer(prediction: np.ndarray, truth: np.ndarray) -> float:
    squared_error = float(np.sum((prediction - truth) ** 2))
    truth_norm = float(np.sum(truth**2))
    return squared_error / (squared_error + truth_norm + 1e-12)


def prepare_replication(
    train: np.lib.npyio.NpzFile,
    test: np.lib.npyio.NpzFile,
    rep: int,
    kappa: float,
    confounder_shift: float,
    noise_std: float,
    seed: int,
):
    x_train_raw = train["x"][:, :, rep]
    x_test_raw = test["x"][:, :, rep]
    x_train, x_test = standardize(x_train_raw, x_test_raw)

    # IHDP response-surface B has an exactly linear mu1 per replication.
    response = LinearRegression().fit(
        x_train, train["mu1"][:, rep]
    )
    beta = response.coef_.astype(float)
    beta = beta / max(np.linalg.norm(beta), 1e-12)

    rng = np.random.default_rng(seed)
    hidden_train = rng.normal(size=len(x_train))
    hidden_test = rng.normal(size=len(x_test))
    confounder_direction = rng.normal(size=25)
    confounder_direction /= np.linalg.norm(confounder_direction)
    X_train = (
        x_train
        + confounder_shift
        * hidden_train[:, None]
        * confounder_direction[None, :]
    )
    X_test = (
        x_test
        + confounder_shift
        * hidden_test[:, None]
        * confounder_direction[None, :]
    )
    W_true = beta
    f_train = X_train @ W_true
    y_train = (
        f_train
        + kappa * hidden_train
        + noise_std * rng.normal(size=len(X_train))
    )

    X_intervene = X_test
    f_intervene = X_intervene @ W_true
    X_observed = X_test
    f_observed = X_observed @ W_true

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_intervene": X_intervene,
        "f_intervene": f_intervene,
        "X_observed": X_observed,
        "f_observed": f_observed,
        "beta": beta,
        "W_true": W_true,
        "mu1_r2": float(response.score(x_train, train["mu1"][:, rep])),
    }


def paired_frame(
    raw: pd.DataFrame,
    candidates: list[tuple[str, str]],
    unit: str = "replication",
) -> pd.DataFrame:
    rows = []
    pivot = raw.pivot(index=unit, columns="method", values="ncer")
    for candidate, reference in candidates:
        delta = pivot[candidate] - pivot[reference]
        rows.append(
            {
                "candidate": candidate,
                "reference": reference,
                "n_pairs": int(delta.notna().sum()),
                "candidate_mean": float(pivot[candidate].mean()),
                "reference_mean": float(pivot[reference].mean()),
                "mean_delta": float(delta.mean()),
                "relative_improvement": float(
                    (pivot[reference].mean() - pivot[candidate].mean())
                    / pivot[reference].mean()
                ),
                "win_rate": float((delta < 0).mean()),
                "wilcoxon_p": float(
                    wilcoxon(
                        pivot[candidate], pivot[reference]
                    ).pvalue
                ),
            }
        )
    return pd.DataFrame(rows)


def critical_theta(
    direction_raw: pd.DataFrame,
    method: str,
    reference: str = "DA+MC-ERM",
) -> pd.DataFrame:
    rows = []
    for rep, frame in direction_raw.groupby("replication"):
        pivot = frame.pivot(
            index="theta", columns="method", values="ncer"
        ).sort_index()
        theta = pivot.index.to_numpy()
        advantage = pivot[reference].to_numpy() - pivot[method].to_numpy()
        crossing = np.nan
        for index in range(1, len(theta)):
            if advantage[index - 1] >= 0 and advantage[index] < 0:
                x0, x1 = theta[index - 1], theta[index]
                y0, y1 = advantage[index - 1], advantage[index]
                crossing = x0 - y0 * (x1 - x0) / (y1 - y0)
                break
        rows.append({"replication": rep, "theta_c": crossing})
    frame = pd.DataFrame(rows)
    valid = frame["theta_c"].dropna()
    return pd.DataFrame(
        [
            {
                "method": method,
                "reference": reference,
                "n_crossings": int(valid.size),
                "mean_theta_c": float(valid.mean()),
                "median_theta_c": float(valid.median()),
                "q025_theta_c": float(valid.quantile(0.025)),
                "q975_theta_c": float(valid.quantile(0.975)),
            }
        ]
    )


def run(args) -> None:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train = np.load(TRAIN_PATH)
    test = np.load(TEST_PATH)

    main_methods = [
        "ERM",
        "DA+ERM",
        "DA+MC-ERM",
        "DA+IVL-Fixed",
        "DA+IVL-MC2",
        "DA+IVL-MC5",
        "DA+IVL-MC10",
        "DA+IVL-AMC2",
        "DA+IVL-AMC5",
        "DA+IVL-AMC10",
    ]
    direction_methods = [
        "DA+ERM",
        "DA+MC-ERM",
        "DA+IVL-Fixed",
        "DA+IVL-MC5",
        "DA+IVL-AMC5",
    ]
    thetas = [0.0, np.pi / 8, np.pi / 4, 3 * np.pi / 8, np.pi / 2]

    main_rows = []
    for rep in range(args.main_replications):
        seed = args.seed + rep
        prepared = prepare_replication(
            train,
            test,
            rep,
            kappa=args.kappa,
            confounder_shift=args.confounder_shift,
            noise_std=args.noise_std,
            seed=seed,
        )
        for method in main_methods:
            da = IHDPDirectionAugmenter(
                prepared["beta"], theta=0.0, gamma=args.gamma
            )
            W, fit_time = fit_method(
                method,
                prepared["X_train"],
                prepared["y_train"],
                da,
                seed=seed,
                alpha=args.alpha,
            )
            pred = prepared["X_intervene"] @ W
            obs_pred = prepared["X_observed"] @ W
            main_rows.append(
                {
                    "replication": rep,
                    "seed": seed,
                    "theta": 0.0,
                    "method": method,
                    "ncer": ncer(pred, prepared["f_intervene"]),
                    "obs_mse": float(
                        np.mean(
                            (obs_pred - prepared["f_observed"]) ** 2
                        )
                    ),
                    "fit_time": fit_time,
                    "mu1_r2": prepared["mu1_r2"],
                }
            )
        print(f"main replication {rep + 1}/{args.main_replications}")

    atomic_to_csv(
        pd.DataFrame(main_rows),
        output / "main_raw.csv",
    )

    direction_rows = []
    for rep in range(args.direction_replications):
        seed = args.seed + rep
        prepared = prepare_replication(
            train,
            test,
            rep,
            kappa=args.kappa,
            confounder_shift=args.confounder_shift,
            noise_std=args.noise_std,
            seed=seed,
        )
        for theta in thetas:
            for method in direction_methods:
                da = IHDPDirectionAugmenter(
                    prepared["beta"],
                    theta=float(theta),
                    gamma=args.gamma,
                )
                W, fit_time = fit_method(
                    method,
                    prepared["X_train"],
                    prepared["y_train"],
                    da,
                    seed=seed + int(round(theta * 1000)),
                    alpha=args.alpha,
                )
                pred = prepared["X_intervene"] @ W
                direction_rows.append(
                    {
                        "replication": rep,
                        "seed": seed,
                        "theta": float(theta),
                        "mix": float(np.sin(theta) ** 2),
                        "method": method,
                        "ncer": ncer(
                            pred, prepared["f_intervene"]
                        ),
                        "fit_time": fit_time,
                    }
                )
        print(
            f"direction replication {rep + 1}/"
            f"{args.direction_replications}"
        )

    main_raw = pd.DataFrame(main_rows)
    atomic_to_csv(main_raw, output / "main_raw.csv")
    direction_raw = pd.DataFrame(direction_rows)
    atomic_to_csv(direction_raw, output / "direction_raw.csv")

    summary_main = (
        main_raw.groupby("method")
        .agg(
            ncer_mean=("ncer", "mean"),
            ncer_std=("ncer", "std"),
            ncer_sem=("ncer", "sem"),
            fit_time_mean=("fit_time", "mean"),
        )
        .sort_values("ncer_mean")
        .reset_index()
    )
    atomic_to_csv(summary_main, output / "main_summary.csv")

    paired_main = paired_frame(
        main_raw,
        [
            ("DA+IVL-Fixed", "DA+ERM"),
            ("DA+MC-ERM", "DA+ERM"),
            ("DA+IVL-MC2", "DA+IVL-Fixed"),
            ("DA+IVL-MC5", "DA+IVL-Fixed"),
            ("DA+IVL-MC10", "DA+IVL-Fixed"),
            ("DA+IVL-AMC2", "DA+IVL-MC2"),
            ("DA+IVL-AMC5", "DA+IVL-MC5"),
            ("DA+IVL-AMC10", "DA+IVL-MC10"),
            ("DA+IVL-MC5", "DA+MC-ERM"),
        ],
    )
    atomic_to_csv(paired_main, output / "main_paired.csv")

    summary_direction = (
        direction_raw.groupby(["theta", "mix", "method"])
        .agg(
            ncer_mean=("ncer", "mean"),
            ncer_sem=("ncer", "sem"),
        )
        .reset_index()
    )
    atomic_to_csv(
        summary_direction, output / "direction_summary.csv"
    )

    direction_pairs = []
    for theta, frame in direction_raw.groupby("theta"):
        paired = paired_frame(
            frame,
            [
                ("DA+IVL-MC5", "DA+MC-ERM"),
                ("DA+IVL-MC5", "DA+ERM"),
                ("DA+IVL-AMC5", "DA+MC-ERM"),
                ("DA+IVL-AMC5", "DA+IVL-MC5"),
                ("DA+IVL-Fixed", "DA+MC-ERM"),
            ],
        )
        paired.insert(0, "theta", float(theta))
        direction_pairs.append(paired)
    direction_paired = pd.concat(direction_pairs, ignore_index=True)
    atomic_to_csv(
        direction_paired, output / "direction_paired.csv"
    )

    critical = pd.concat(
        [
            critical_theta(
                direction_raw,
                method,
                reference="DA+MC-ERM",
            )
            for method in [
                "DA+IVL-Fixed",
                "DA+IVL-MC5",
                "DA+IVL-AMC5",
            ]
        ],
        ignore_index=True,
    )
    atomic_to_csv(critical, output / "critical_theta.csv")

    manifest = {
        "dataset": "IHDP NPCI 100 replications",
        "train_sha256": sha256(TRAIN_PATH),
        "test_sha256": sha256(TEST_PATH),
        "main_replications": args.main_replications,
        "direction_replications": args.direction_replications,
        "alpha": args.alpha,
        "gamma": args.gamma,
        "kappa": args.kappa,
        "confounder_shift": args.confounder_shift,
        "noise_std": args.noise_std,
        "theta_grid": thetas,
        "causal_target": (
            "beta'x, with beta taken from each replication's exactly "
            "linear IHDP mu1 surface"
        ),
        "hidden_confounder": (
            "latent factor that shifts the real 25-dimensional IHDP "
            "covariates and the outcome"
        ),
        "safe_augmentation": "translation in the null space of beta",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(summary_main.to_string(index=False))
    print(paired_main.to_string(index=False))
    print(critical.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main_replications", type=int, default=100)
    parser.add_argument(
        "--direction_replications", type=int, default=100
    )
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--kappa", type=float, default=2.0)
    parser.add_argument("--confounder_shift", type=float, default=0.8)
    parser.add_argument("--noise_std", type=float, default=0.3)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(ROOT / "artifacts" / "ihdp" / "formal"),
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
