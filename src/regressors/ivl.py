import torch
import numpy as np
import cvxpy as cp
from contextlib import contextmanager
from math import comb
from loguru import logger
import torch.nn.functional as F

from src.regressors.utils import Model, device

from src.regressors.abstract import RegressorIVlike as IVL

from src.regressors.erm import (
    GradientDescentERM as ERM,
    LeastSquaresClosedForm as OLS,
)
from src.regressors.iv import GeneralizedMomentMethodIV as IV


DEVICE: str=device()
MAX_BATCH: int=256
LOG_FREQUENCY: int=100


class LeastSquaresClosedFormIVlike(IVL):
    def __init__(self, alpha = 1.0):
        super(LeastSquaresClosedFormIVlike, self).__init__(alpha)
        
    def _fit(self, X, y, G=None, GX=None, **kwargs):
        Cgg = G.T @ G
        alpha = self._alpha
        gram_inverse = np.linalg.pinv(Cgg)

        a = np.sqrt(alpha)
        b = np.sqrt(1.0 + alpha) - a
        projected_GX = G @ (gram_inverse @ (G.T @ GX))
        projected_y = G @ (gram_inverse @ (G.T @ y))
        X_ = a * GX + b * projected_GX
        y_ = a * y + b * projected_y
        
        self._W = OLS().fit(X_, y_).solution

        return self
    
    def _predict(self, X):
        return X @ self._W


class MonteCarloLeastSquaresIVlike(IVL):
    """Average IVL estimates across independent augmentation draws.

    A single augmentation matrix G is only one Monte Carlo realization.
    Repeating the augmentation and averaging the fitted causal functions
    reduces projection variance without enlarging the effective sample size.
    """

    def __init__(
            self,
            alpha=1.0,
            n_estimators: int=5,
            seed: int=0,
        ):
        super(MonteCarloLeastSquaresIVlike, self).__init__(alpha)
        self.n_estimators = n_estimators
        self.seed = seed

    @staticmethod
    @contextmanager
    def _temporary_numpy_seed(seed):
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(state)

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
            G=None,
            GX=None,
            da=None,
            raw_X=None,
            feature_transform=None,
            **kwargs,
        ):
        if da is None:
            raise ValueError('`da` is required for Monte Carlo IVL.')

        if raw_X is None:
            raw_X = X

        estimates = []
        for estimator_index in range(self.n_estimators):
            if estimator_index == 0:
                GX_draw, G_draw = GX, G
            else:
                with self._temporary_numpy_seed(
                        self.seed + estimator_index
                    ):
                    GX_draw, G_draw = self._draw_augmentation(
                        da, raw_X
                    )
                if feature_transform is not None:
                    GX_draw = feature_transform.transform(GX_draw)
                    G_draw = feature_transform.transform(G_draw)

            estimator = LeastSquaresClosedFormIVlike(
                alpha=self.alpha,
            )
            estimator.fit(X=X, y=y, G=G_draw, GX=GX_draw)
            estimates.append(estimator.solution)

        self._W = np.mean(estimates, axis=0)
        return self

    def _predict(self, X):
        return X @ self._W


class AntitheticMonteCarloIVlike(IVL):
    """Monte Carlo IVL with antithetic augmentation pairs.

    For a symmetric translation draw ``GX_plus = X + delta``, the paired
    draw is ``GX_minus = X - delta`` with ``G_minus = -G``. Both draws are
    valid whenever the augmenter exposes ``supports_antithetic=True``.
    Averaging the fitted IVL functions preserves the first augmentation
    moment while cancelling the odd component of the augmentation noise.

    ``n_estimators`` counts fitted IVL members, not pairs. When it is odd,
    the final member has no antithetic partner and is kept as one draw.
    """

    def __init__(
            self,
            alpha=1.0,
            n_estimators: int=5,
            seed: int=0,
        ):
        super(AntitheticMonteCarloIVlike, self).__init__(alpha)
        if n_estimators < 1:
            raise ValueError('`n_estimators` must be positive.')
        self.n_estimators = n_estimators
        self.seed = seed

    @staticmethod
    @contextmanager
    def _temporary_numpy_seed(seed):
        state = np.random.get_state()
        np.random.seed(seed)
        try:
            yield
        finally:
            np.random.set_state(state)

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
            G=None,
            GX=None,
            da=None,
            raw_X=None,
            feature_transform=None,
            **kwargs,
        ):
        if da is None:
            raise ValueError(
                '`da` is required for antithetic MC-IVL.'
            )
        if not getattr(da, 'supports_antithetic', False):
            raise ValueError(
                'The augmenter does not define a valid antithetic '
                'counterpart.'
            )
        if raw_X is None:
            raw_X = X

        estimates = []
        n_pairs = int(np.ceil(self.n_estimators / 2))
        for pair_index in range(n_pairs):
            with self._temporary_numpy_seed(
                    self.seed + pair_index
                ):
                if hasattr(da, 'antithetic_pair'):
                    (
                        GX_plus,
                        G_plus,
                        GX_minus,
                        G_minus,
                    ) = da.antithetic_pair(raw_X)
                else:
                    GX_plus, G_plus = self._draw_augmentation(
                        da, raw_X
                    )
                    GX_minus = 2.0 * raw_X - GX_plus
                    G_minus = -G_plus

            if feature_transform is not None:
                GX_plus = feature_transform.transform(GX_plus)
                G_plus = feature_transform.transform(G_plus)
                GX_minus = feature_transform.transform(GX_minus)
                G_minus = feature_transform.transform(G_minus)

            for _, (gx, g) in enumerate((
                (GX_plus, G_plus),
                (GX_minus, G_minus),
            )):
                if len(estimates) >= self.n_estimators:
                    break
                estimator = LeastSquaresClosedFormIVlike(
                    alpha=self.alpha,
                )
                estimator.fit(X=X, y=y, G=g, GX=gx)
                estimates.append(estimator.solution)

        self._W = np.mean(estimates, axis=0)
        return self

    def _predict(self, X):
        return X @ self._W


class ProjectedLeastSquaresIVlike(IVL):
    def __init__(self, alpha = None):
        super(ProjectedLeastSquaresIVlike, self).__init__(alpha)

    def _fit(self, X, y, G=None, GX=None, **kwargs):
        h_erm = OLS().fit(GX, y).solution

        s1 = OLS().fit(G, GX).solution
        GXhat = G @ s1
        
        A = GXhat.T @ GXhat
        b = GXhat.T @ y

        h = cp.Variable(h_erm.shape)
        cost = cp.norm(h - h_erm)
        constraints = [A@h == b]
        prob = cp.Problem(
            cp.Minimize(cost),
            constraints
        )
        try:
            result = prob.solve(solver=cp.CLARABEL)
        except:
            logger.warning(f'CLARABLE solver failed, falling back to ECOS.')
            result = prob.solve(solver=cp.ECOS)
        self._W = h.value

        return self
    
    def _predict(self, X):
        return X @ self._W


class ConstrainedLeastSquaresIVlike(IVL):
    def __init__(self, alpha = None):
        super(ConstrainedLeastSquaresIVlike, self).__init__(alpha)

    def _fit(self, X, y, G=None, GX=None, **kwargs):
        h_erm = OLS().fit(GX, y).solution

        s1 = OLS().fit(G, GX).solution
        GXhat = G @ s1
        
        A = GXhat.T @ GXhat
        b = GXhat.T @ y

        h = cp.Variable(h_erm.shape)
        cost = cp.norm(GX@h - y)
        constraints = [A @ h == b]
        prob = cp.Problem(
            cp.Minimize(cost),
            constraints
        )
        try:
            result = prob.solve(solver=cp.CLARABEL)
        except:
            logger.warning(f'CLARABLE solver failed, falling back to ECOS.')
            result = prob.solve(solver=cp.ECOS)
        self._W = h.value
        return self
    
    def _predict(self, X):
        return X @ self._W


class GeneralizedMomentMethodIVlike(IV, ERM):
    def __init__(self,
                 model: Model='linear',
                 alpha=0.1, loss_mode='projected'):
        if loss_mode not in ('projected', 'legacy'):
            raise ValueError('loss_mode must be projected or legacy')
        if alpha < 0:
            raise ValueError('alpha must be non-negative')
        self.loss_mode = loss_mode
        self.alpha = alpha
        self.model = model  # TODO: refactor code
        super(GeneralizedMomentMethodIVlike,
                     self).__init__(model=model)
    
    def fit(self, X, y, G, GX, **kwargs):
        return super(GeneralizedMomentMethodIVlike,
                        self).fit(X=GX, y=y, Z=G, **kwargs)
    
    def loss(self,
             X, y, G):
        residual = self.f(X) - y
        if self.loss_mode == 'legacy':
            # Explicit ablation only: the historical loss can be negative.
            squared = residual.square()
            projected_squared = G @ (torch.linalg.pinv(G.t() @ G) @ (G.t() @ squared))
            ivl_a_loss = projected_squared.mean() + self.alpha * squared.mean()
        else:
            projected = G @ (torch.linalg.pinv(G.t() @ G) @ (G.t() @ residual))
            ivl_a_loss = projected.square().mean() + self.alpha * residual.square().mean()
        self._optimizer.zero_grad()
        ivl_a_loss.backward()
        return ivl_a_loss



class MonteCarloGeneralizedMomentMethodIVlike(
        GeneralizedMomentMethodIVlike
    ):
    """Average predictions from independently augmented GMM-IVL networks."""

    def __init__(
            self,
            model: Model='cmnist',
            alpha: float=0.1,
            n_estimators: int=3,
            seed: int=0,
        ):
        self.n_estimators = n_estimators
        self.seed = seed
        super(MonteCarloGeneralizedMomentMethodIVlike, self).__init__(
            model=model,
            alpha=alpha,
        )
        self.models = []

    @staticmethod
    def _draw_augmentation(da, raw_X):
        if hasattr(da, 'theta'):
            return da(
                raw_X,
                gamma=1.0,
                theta=getattr(da, 'theta', 0.0),
            )
        return da(raw_X)

    def fit(
            self,
            X,
            y,
            G,
            GX,
            da=None,
            raw_X=None,
            feature_transform=None,
            **kwargs,
        ):
        if da is None:
            raise ValueError(
                '`da` is required for Monte Carlo GMM-IVL.'
            )
        if raw_X is None:
            raw_X = X

        draws = [(GX, G)]
        rng_devices = list(range(torch.cuda.device_count()))
        for estimator_index in range(1, self.n_estimators):
            with torch.random.fork_rng(
                    devices=rng_devices,
                    enabled=True,
                ):
                torch.manual_seed(
                    self.seed + 10_000 + estimator_index
                )
                GX_draw, G_draw = self._draw_augmentation(
                    da, raw_X
                )
            if feature_transform is not None:
                GX_draw = feature_transform.transform(GX_draw)
                G_draw = feature_transform.transform(G_draw)
            draws.append((GX_draw, G_draw))

        self.models = []
        for GX_draw, G_draw in draws:
            with torch.random.fork_rng(
                    devices=rng_devices,
                    enabled=True,
                ):
                torch.manual_seed(self.seed)
                torch.cuda.manual_seed_all(self.seed)
                model = GeneralizedMomentMethodIVlike(
                    model=self.model,
                    alpha=self.alpha,
                )
                model.fit(
                    X=X,
                    y=y,
                    G=G_draw,
                    GX=GX_draw,
                    **kwargs,
                )
            self.models.append(model)
        return self

    def predict(self, X):
        X = X.reshape(*X.shape[:1], -1)
        X_tensor = torch.tensor(
            X, dtype=torch.float
        ).to(DEVICE)

        outputs = []
        with torch.no_grad():
            for model in self.models:
                model.f.eval()
                output = model.f(X_tensor)
                outputs.append(
                    output.detach().cpu().numpy()
                )
        averaged = np.mean(outputs, axis=0)

        final_layer = self.models[0].f[-1]
        if isinstance(final_layer, torch.nn.LogSoftmax):
            return averaged.argmax(axis=1)[:, None].astype(int)
        if isinstance(final_layer, torch.nn.Sigmoid):
            return (averaged > 0.5).astype(int)
        return averaged

    @property
    def solution(self):
        return self.models[0].solution


class AntitheticMonteCarloGeneralizedMomentMethodIVlike(
        GeneralizedMomentMethodIVlike
    ):
    """GMM-IVL averaged over antithetic augmentation pairs."""

    def __init__(
            self,
            model: Model='cmnist',
            alpha: float=0.1,
            n_estimators: int=3,
            seed: int=0,
        ):
        if n_estimators < 1:
            raise ValueError('`n_estimators` must be positive.')
        self.n_estimators = n_estimators
        self.seed = seed
        super(
            AntitheticMonteCarloGeneralizedMomentMethodIVlike,
            self,
        ).__init__(
            model=model,
            alpha=alpha,
        )
        self.models = []

    def fit(
            self,
            X,
            y,
            G,
            GX,
            da=None,
            raw_X=None,
            feature_transform=None,
            **kwargs,
        ):
        if da is None:
            raise ValueError(
                '`da` is required for antithetic MC GMM-IVL.'
            )
        if not getattr(da, 'supports_antithetic', False):
            raise ValueError(
                'The augmenter does not define a valid antithetic '
                'counterpart.'
            )
        if raw_X is None:
            raw_X = X

        rng_devices = list(range(torch.cuda.device_count()))
        draws = []
        n_pairs = int(np.ceil(self.n_estimators / 2))
        for pair_index in range(n_pairs):
            with torch.random.fork_rng(
                    devices=rng_devices,
                    enabled=True,
                ):
                torch.manual_seed(
                    self.seed + 10_000 + pair_index
                )
                if hasattr(da, 'antithetic_pair'):
                    (
                        GX_plus,
                        G_plus,
                        GX_minus,
                        G_minus,
                    ) = da.antithetic_pair(raw_X)
                else:
                    GX_plus, G_plus = da(raw_X)
                    GX_minus = 2.0 * raw_X - GX_plus
                    G_minus = -G_plus

            for GX_draw, G_draw in (
                (GX_plus, G_plus),
                (GX_minus, G_minus),
            ):
                if len(draws) >= self.n_estimators:
                    break
                if feature_transform is not None:
                    GX_draw = feature_transform.transform(GX_draw)
                    G_draw = feature_transform.transform(G_draw)
                draws.append((GX_draw, G_draw))

        self.models = []
        for GX_draw, G_draw in draws:
            with torch.random.fork_rng(
                    devices=rng_devices,
                    enabled=True,
                ):
                torch.manual_seed(self.seed)
                torch.cuda.manual_seed_all(self.seed)
                model = GeneralizedMomentMethodIVlike(
                    model=self.model,
                    alpha=self.alpha,
                )
                model.fit(
                    X=X,
                    y=y,
                    G=G_draw,
                    GX=GX_draw,
                    **kwargs,
                )
            self.models.append(model)
        return self

    def predict(self, X):
        X = X.reshape(*X.shape[:1], -1)
        X_tensor = torch.tensor(
            X, dtype=torch.float
        ).to(DEVICE)

        outputs = []
        with torch.no_grad():
            for model in self.models:
                model.f.eval()
                output = model.f(X_tensor)
                outputs.append(
                    output.detach().cpu().numpy()
                )
        averaged = np.mean(outputs, axis=0)

        final_layer = self.models[0].f[-1]
        if isinstance(final_layer, torch.nn.LogSoftmax):
            return averaged.argmax(axis=1)[:, None].astype(int)
        if isinstance(final_layer, torch.nn.Sigmoid):
            return (averaged > 0.5).astype(int)
        return averaged

    @property
    def solution(self):
        return self.models[0].solution
