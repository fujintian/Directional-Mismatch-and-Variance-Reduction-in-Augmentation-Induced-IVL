import numpy as np
import torch
from scipy.optimize import minimize
from sklearn.linear_model import Lasso

from src.regressors.abstract import (
    BaselineRegressor,
    EmpiricalRiskMinimizer,
)
from src.regressors.baselines import NonlinearBaselineRegressor


class AnchorRegression(BaselineRegressor):
    """Anchor-regularized least squares using augmentation parameters as anchors."""

    def __init__(self, alpha: float=1.0):
        super(AnchorRegression, self).__init__(alpha)

    @staticmethod
    def _project(Z, values):
        gram_inverse = np.linalg.pinv(Z.T @ Z)
        return Z @ (gram_inverse @ (Z.T @ values))

    def _fit(self, X, y, Z, **kwargs):
        anchor_weight = np.sqrt(self._alpha)
        projected_X = self._project(Z, X)
        projected_y = self._project(Z, y)
        X_anchor = X + (anchor_weight - 1.0) * projected_X
        y_anchor = y + (anchor_weight - 1.0) * projected_y
        self._W = np.linalg.pinv(X_anchor) @ y_anchor
        return self

    def _predict(self, X):
        return X @ self._W


class DRIGRegression(BaselineRegressor):
    """Distributional robustness via invariant gradients in a linear model."""

    def __init__(
            self,
            alpha: float=1.0,
            n_environments: int=4,
            seed: int=0,
        ):
        self.n_environments = n_environments
        self.seed = seed
        super(DRIGRegression, self).__init__(alpha)

    def _make_environments(self, Z):
        centered = Z - Z.mean(axis=0, keepdims=True)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        score = centered @ vt[0]
        quantiles = np.quantile(
            score,
            np.linspace(0.0, 1.0, self.n_environments + 1)[1:-1],
        )
        environments = np.digitize(score, quantiles)

        rng = np.random.default_rng(self.seed)
        counts = np.bincount(
            environments, minlength=self.n_environments
        )
        if np.any(counts == 0):
            permutation = rng.permutation(len(Z))
            environments = np.empty(len(Z), dtype=int)
            for env, indices in enumerate(
                np.array_split(permutation, self.n_environments)
            ):
                environments[indices] = env
        return environments

    def _fit(self, X, y, Z, **kwargs):
        y = np.asarray(y).reshape(-1)
        environments = self._make_environments(Z)
        n_env = self.n_environments

        X_env = []
        y_env = []
        for env in range(n_env):
            mask = environments == env
            X_env.append(X[mask])
            y_env.append(y[mask])

        weights = np.array(
            [len(y_e) for y_e in y_env], dtype=float
        )
        weights = weights / weights.sum()

        def env_losses(beta):
            values = np.empty(n_env)
            for env in range(n_env):
                residual = y_env[env] - X_env[env] @ beta
                values[env] = np.mean(residual**2)
            return values

        def objective(beta):
            losses = env_losses(beta)
            minimum = losses.min()
            return (
                minimum
                + self._alpha
                * np.sum(weights * (losses - minimum))
            )

        def gradient(beta):
            losses = env_losses(beta)
            selected = int(np.argmin(losses))
            gradients = []
            for env in range(n_env):
                residual = y_env[env] - X_env[env] @ beta
                gradients.append(
                    -2.0 * X_env[env].T @ residual / len(y_env[env])
                )
            gradients = np.asarray(gradients)
            return (
                gradients[selected]
                + self._alpha
                * np.sum(
                    weights[:, None]
                    * (gradients - gradients[selected]),
                    axis=0,
                )
            )

        beta_initial = (np.linalg.pinv(X) @ y).reshape(-1)
        result = minimize(
            objective,
            beta_initial,
            jac=gradient,
            method='L-BFGS-B',
            options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8},
        )
        self._W = result.x.reshape(-1, 1)
        self.optimization_success = bool(result.success)
        return self

    def _predict(self, X):
        return X @ self._W


class SpectralDeconfounding(EmpiricalRiskMinimizer):
    """Trim spectral transformation for hidden dense confounding."""

    def __init__(self, alpha: float=1e-3, rho: float=0.5):
        self.alpha = alpha
        self.rho = rho

    def _fit(self, X, y, **kwargs):
        U, singular_values, _ = np.linalg.svd(
            X, full_matrices=False
        )
        n_components = len(singular_values)
        trim_index = max(
            1, int(np.floor(self.rho * n_components))
        )
        reference = singular_values[trim_index - 1]
        scale = np.minimum(reference / singular_values, 1.0)

        transformed_X = (U * scale) @ (U.T @ X)
        transformed_y = (U * scale) @ (U.T @ y)
        estimator = Lasso(
            alpha=self.alpha,
            fit_intercept=False,
            max_iter=20_000,
        ).fit(transformed_X, transformed_y)
        self._W = estimator.coef_.reshape(-1, 1)
        return self

    def _predict(self, X):
        return X @ self._W


class MonteCarloERM(EmpiricalRiskMinimizer):
    """Average ERM estimates over independent augmentation draws."""

    def __init__(self, n_estimators: int=5, seed: int=0):
        self.n_estimators = n_estimators
        self.seed = seed

    @staticmethod
    def _draw_augmentation(da, raw_X):
        if hasattr(da, 'theta'):
            return da(
                raw_X,
                gamma=1.0,
                theta=getattr(da, 'theta', 0.0),
            )
        return da(raw_X)

    def _fit(
            self,
            X,
            y,
            da=None,
            raw_X=None,
            feature_transform=None,
            **kwargs,
        ):
        if da is None:
            raise ValueError('`da` is required for Monte Carlo ERM.')
        if raw_X is None:
            raw_X = X

        estimates = []
        for estimator_index in range(self.n_estimators):
            state = np.random.get_state()
            np.random.seed(self.seed + estimator_index)
            try:
                GX_draw, _ = self._draw_augmentation(
                    da, raw_X
                )
            finally:
                np.random.set_state(state)
            if feature_transform is not None:
                GX_draw = feature_transform.transform(GX_draw)
            estimates.append(np.linalg.pinv(GX_draw) @ y)

        self._W = np.mean(estimates, axis=0)
        return self

    def _predict(self, X):
        return X @ self._W


class NonlinearAnchorRegression(NonlinearBaselineRegressor):
    """Anchor regularization for neural outcome models."""

    def __init__(
            self,
            model='cmnist',
            alpha: float=1.0,
        ):
        self.model = model
        super(NonlinearAnchorRegression, self).__init__(
            model=model,
            alpha=alpha,
        )

    @classmethod
    def _loss(cls, X, y, Z, f, alpha):
        residual = y - f(X)
        gram = Z.t() @ Z
        gram_inverse = torch.linalg.pinv(gram)
        projected = Z @ (gram_inverse @ (Z.t() @ residual))
        weighted_residual = (
            residual
            + (np.sqrt(alpha) - 1.0) * projected
        )
        return torch.mean(weighted_residual**2)
