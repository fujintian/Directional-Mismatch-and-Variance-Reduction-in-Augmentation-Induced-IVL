import time
from pathlib import Path

import numpy as np
import pandas as pd


def ols(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, *_ = np.linalg.lstsq(A, y, rcond=None)
    return h


def feature_linear(X: np.ndarray) -> np.ndarray:
    return X


def feature_poly2(X: np.ndarray) -> np.ndarray:
    n, m = X.shape
    cols = [X]
    cols.append(X**2)
    for i in range(m):
        for j in range(i + 1, m):
            cols.append((X[:, i] * X[:, j])[:, None])
    return np.hstack(cols)


def feature_nonlinear(X: np.ndarray) -> np.ndarray:
    return np.hstack([X, X**2, np.tanh(X)])


def projection_matrix(G: np.ndarray, ridge: float = 1e-6) -> np.ndarray:
    GtG = G.T @ G + ridge * np.eye(G.shape[1])
    return G @ np.linalg.inv(GtG) @ G.T


def fit_method(method: str, PhiX, PhiGX, y, G, alpha=0.1):
    if method == "ERM":
        return ols(PhiX, y)
    if method == "DA+ERM":
        return ols(PhiGX, y)
    if method == "DA+IV":
        S1 = ols(G, PhiGX)
        return ols(G @ S1, y)
    if method == "DA+IVL":
        P = projection_matrix(G)
        a = np.sqrt(alpha)
        b = np.sqrt(1.0 + alpha) - a
        Xp = a * PhiGX + b * (P @ PhiGX)
        yp = a * y + b * (P @ y)
        return ols(Xp, yp)
    raise ValueError(f"Unknown method {method}")


def continuous_metrics(
    phi,
    theta,
    h,
    X,
    y,
    C,
    seed: int = 0,
    delta: np.ndarray | None = None,
    n_int: int = 600,
    n_groups: int = 5,
):
    if delta is None:
        delta = np.zeros(X.shape[1])
        delta[0] = 1.0

    sq_error = float(np.sum((h - theta) ** 2))
    sq_true = float(np.sum(theta**2))
    ncer = sq_error / (sq_error + sq_true)

    Phi = phi(X)
    Phi_plus = phi(X + delta)
    ite_true = Phi_plus @ theta - Phi @ theta
    ite_hat = Phi_plus @ h - Phi @ h

    ate_true = float(np.mean(ite_true))
    ate_hat = float(np.mean(ite_hat))
    ate_bias = float(abs(ate_hat - ate_true) / (abs(ate_true) + 1e-8))
    pehe = float(np.sqrt(np.mean((ite_hat - ite_true) ** 2)))

    if len(X) >= n_groups * 2:
        groups = pd.qcut(X[:, 0], q=n_groups, labels=False, duplicates="drop")
        cate_true, cate_hat = [], []
        for g in np.unique(groups):
            mask = groups == g
            cate_true.append(float(np.mean(ite_true[mask])))
            cate_hat.append(float(np.mean(ite_hat[mask])))
        cate_rmse = float(np.sqrt(np.mean((np.array(cate_hat) - np.array(cate_true)) ** 2)))
    else:
        cate_rmse = float("nan")

    obs_mse = float(np.mean((y - Phi @ h) ** 2))

    rng = np.random.default_rng(seed)
    X_int = rng.normal(size=(n_int, X.shape[1]))
    y_int = phi(X_int) @ theta
    int_mse = float(np.mean((y_int - phi(X_int) @ h) ** 2))

    return {
        "ncer": ncer,
        "ate_bias": ate_bias,
        "pehe": pehe,
        "cate_rmse": cate_rmse,
        "obs_mse": obs_mse,
        "int_mse": int_mse,
    }


def classification_metrics(
    h,
    Phi_test,
    y_test,
    env_test,
    Phi_int=None,
    y_int=None,
):
    pred = (Phi_test @ h) > 0.5
    acc = float(np.mean((pred == y_test.astype(bool))))

    env_accs = []
    for env in np.unique(env_test):
        mask = env_test == env
        env_accs.append(float(np.mean(pred[mask] == y_test[mask].astype(bool))))
    env_gap = float(max(env_accs) - min(env_accs)) if len(env_accs) >= 2 else 0.0

    int_acc = float("nan")
    if Phi_int is not None and y_int is not None:
        int_pred = (Phi_int @ h) > 0.5
        int_acc = float(np.mean(int_pred == y_int.astype(bool)))

    return {
        "accuracy": acc,
        "env_gap": env_gap,
        "int_accuracy": int_acc,
    }


def classification_metrics_from_predictions(
    y_true,
    y_pred,
    env=None,
    y_true_causal=None,
):
    """Classification metrics for arbitrary models that return predictions."""
    y_true = np.ravel(y_true)
    y_pred = np.ravel(y_pred)

    accuracy = float(np.mean(y_pred == y_true))

    env_gap = float("nan")
    if env is not None:
        env = np.ravel(env)
        env_accs = []
        for value in np.unique(env):
            mask = env == value
            env_accs.append(float(np.mean(y_pred[mask] == y_true[mask])))
        if len(env_accs) >= 2:
            env_gap = float(max(env_accs) - min(env_accs))
        elif len(env_accs) == 1:
            env_gap = 0.0

    interventional_accuracy = float("nan")
    if y_true_causal is not None:
        y_true_causal = np.ravel(y_true_causal)
        interventional_accuracy = float(np.mean(y_pred == y_true_causal))

    return {
        "accuracy": accuracy,
        "env_gap": env_gap,
        "int_accuracy": interventional_accuracy,
    }


def simulate_linear_experiment(n=600, m=8, kappa=1.0, seed=0, sigma=0.1):
    rng = np.random.default_rng(seed)
    f = rng.normal(size=(m, 1))
    eps = rng.normal(size=(m, 1))
    T = rng.normal(size=(m, m))
    C = rng.normal(size=(n, m))
    N_X = rng.normal(size=(n, m))
    N_y = rng.normal(size=n)

    X = C @ T.T + sigma * N_X
    y = (X @ f + kappa * (C @ eps) + sigma * N_y[:, None]).ravel()

    _, _, vh = np.linalg.svd(f.reshape(1, -1), full_matrices=True)
    Gamma = vh[1:, :]
    G = rng.normal(size=(n, Gamma.shape[0]))
    GX = X + G @ Gamma

    return X, y, GX, G, f.ravel()


def load_optical_datasets(repo_root: Path):
    directory = Path(repo_root) / "data" / "optical_device"
    files = [p for p in directory.glob("*") if "confounder" in p.name and "random" not in p.name]
    datasets = []
    for p in sorted(files):
        data = np.genfromtxt(p, delimiter=" ")
        data = data - data.mean(axis=0)
        y = data[:, -1:]
        XC = data[:, :-1]
        X = XC[:, :-1]
        C = XC[:, -1:]
        datasets.append((p.name, X, y.ravel(), C.ravel()))
    return datasets


def optical_ground_truth(X, y, C):
    Phi = feature_poly2(X)
    PhiC = np.hstack([Phi, C[:, None]])
    theta_all = ols(PhiC, y)
    theta = theta_all[:-1]
    return Phi, theta


def simulate_colored_experiment(n=800, seed=0, noise=0.25):
    rng = np.random.default_rng(seed)
    # signal is causal; color is spurious; nuisance dimensions are inert.
    signal = rng.binomial(1, 0.5, size=n)
    label_noise = rng.binomial(1, noise, size=n)
    y = (signal + label_noise) % 2

    env = rng.choice([0, 1], size=n, p=[0.5, 0.5])
    color_noise = rng.binomial(1, 0.1 + 0.4 * env, size=n)
    color = (y + color_noise) % 2

    X = np.hstack(
        [
            signal[:, None].astype(float),
            color[:, None].astype(float),
            rng.normal(size=(n, 3)),
        ]
    )
    return X, y.astype(float), env.astype(int), signal.astype(float)


def run_linear_evaluation(seeds=(0, 1, 2), kappas=(0.0, 0.5, 1.0)):
    methods = ["ERM", "DA+ERM", "DA+IV", "DA+IVL"]
    rows = []
    for seed in seeds:
        for kappa in kappas:
            X, y, GX, G, f = simulate_linear_experiment(kappa=kappa, seed=seed)
            PhiX = feature_linear(X)
            PhiGX = feature_linear(GX)
            for method in methods:
                start = time.perf_counter()
                h = fit_method(method, PhiX, PhiGX, y, G, alpha=0.1)
                fit_time = time.perf_counter() - start
                metrics = continuous_metrics(
                    feature_linear, f, h, X, y, None, seed=seed
                )
                rows.append(
                    {
                        "experiment": "linear_simulation",
                        "metric_family": "continuous_causal",
                        "method": method,
                        "kappa": kappa,
                        "seed": seed,
                        "fit_time": fit_time,
                        **metrics,
                    }
                )
    return pd.DataFrame(rows)


def run_optical_evaluation(repo_root: Path, seeds=(0, 1)):
    methods = ["ERM", "DA+ERM", "DA+IV", "DA+IVL"]
    rows = []
    datasets = load_optical_datasets(repo_root)
    for ds_idx, (name, X, y, C) in enumerate(datasets):
        PhiX, theta = optical_ground_truth(X, y, C)
        rng = np.random.default_rng(100 + ds_idx)
        G = rng.normal(size=(len(X), X.shape[1]))
        GX = X + np.sqrt(0.1) * np.std(X) * G
        PhiGX = feature_poly2(GX)
        for method in methods:
            start = time.perf_counter()
            h = fit_method(method, PhiX, PhiGX, y, G, alpha=0.1)
            fit_time = time.perf_counter() - start
            metrics = continuous_metrics(
                feature_poly2, theta, h, X, y, C, seed=ds_idx
            )
            rows.append(
                {
                    "experiment": "optical_device",
                    "metric_family": "continuous_causal",
                    "dataset": name,
                    "method": method,
                    "fit_time": fit_time,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def run_colored_evaluation(seeds=(0, 1, 2)):
    methods = ["ERM", "DA+ERM", "DA+IV", "DA+IVL"]
    rows = []
    for seed in seeds:
        X, y, env, signal = simulate_colored_experiment(seed=seed)
        PhiX = feature_nonlinear(X)
        rng = np.random.default_rng(seed + 300)
        G = rng.normal(size=(len(X), X.shape[1]))
        GX = X + 0.15 * G
        PhiGX = feature_nonlinear(GX)
        X_test, y_test, env_test, signal_test = simulate_colored_experiment(n=400, seed=seed + 50)
        Phi_test = feature_nonlinear(X_test)
        for method in methods:
            start = time.perf_counter()
            h = fit_method(method, PhiX, PhiGX, y, G, alpha=0.1)
            fit_time = time.perf_counter() - start
            metrics = classification_metrics(
                h,
                Phi_test,
                y_test,
                env_test,
                Phi_int=Phi_test,
                y_int=signal_test,
            )
            rows.append(
                {
                    "experiment": "colored_mnist_style",
                    "metric_family": "classification_causal",
                    "method": method,
                    "seed": seed,
                    "fit_time": fit_time,
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def run_all(repo_root: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    linear_df = run_linear_evaluation()
    optical_df = run_optical_evaluation(repo_root)
    colored_df = run_colored_evaluation()

    all_df = pd.concat([linear_df, optical_df, colored_df], ignore_index=True)
    all_df.to_csv(out_dir / "all_experiment_metrics.csv", index=False)

    summary = all_df.groupby(["experiment", "method"])[
        ["ncer", "ate_bias", "pehe", "cate_rmse", "obs_mse", "int_mse"]
    ].mean().round(5)
    summary.to_csv(out_dir / "all_experiment_metrics_summary.csv")

    classification_cols = ["accuracy", "env_gap", "int_accuracy"]
    classification_summary = (
        all_df.dropna(subset=["accuracy"])
        .groupby(["experiment", "method"])[classification_cols]
        .mean()
        .round(5)
    )
    classification_summary.to_csv(out_dir / "classification_metrics_summary.csv")
    return all_df, summary, classification_summary
