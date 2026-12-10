import numpy as np
from typing import Tuple
from loguru import logger
from numpy.typing import NDArray
from typing import Dict, Literal, List, Optional

from src.data_augmentors.abstract import DataAugmenter as DA


DA_STD: float=1.0
BASIS_SELECTOIN_PROBABILITY: float=2.0/3.0


class NullSpaceTranslation(DA):
    def __init__(
            self,
            W_XY: NDArray,
            kernel_dim: int,
            std: float=DA_STD,
            theta: float=0.0,
        ):
        null_basis = self.null_space(W_XY.T).T

        k_max, _ = null_basis.shape

        assert k_max >= kernel_dim, \
            f'`kernel_dim`={kernel_dim} cannot be greater than `k_max`={k_max}.'

        if kernel_dim < 0:
            logger.info(
                '`kernel_dim`<0 means DA is constructed from full bases of ker(f).'
            )
            sample = np.ones(k_max, dtype='bool')
        elif kernel_dim == 0:
            logger.info(
                '`kernel_dim`=0 means DA is constructed from randomly picked bases of ker(f).'
            )
            sample = (
                np.random.random(k_max) < BASIS_SELECTOIN_PROBABILITY
            )
        else:
            logger.info(
                f'Selecting `kernel_dim`={kernel_dim} bases of ker(f) to construct DA.'
            )
            sample = np.zeros(k_max, dtype='bool')
            sample[:kernel_dim] = True
        
        # randomize bases ordering
        np.random.shuffle(sample)
        
        self.std = std
        self.W_ZXtilde = null_basis[sample]
        self.param_dimension, _ = self.W_ZXtilde.shape
        self.causal_direction = W_XY.reshape(-1)
        self.causal_direction = (
            self.causal_direction / np.linalg.norm(self.causal_direction)
        )
        self.theta = float(theta)

        if not 0.0 <= self.theta <= np.pi / 2.0:
            raise ValueError('`theta` must be in [0, pi / 2].')

    @property
    def causal_leakage(self) -> float:
        return float(np.sin(self.theta) ** 2)

    @property
    def alignment_gap(self) -> float:
        return float(np.cos(self.theta) ** 2 - np.sin(self.theta) ** 2)

    def _mixed_basis(self, theta: float) -> NDArray:
        if self.param_dimension == 0 or theta == 0.0:
            return self.W_ZXtilde

        mixed = (
            np.cos(theta) * self.W_ZXtilde[0]
            + np.sin(theta) * self.causal_direction
        )
        mixed = mixed / np.linalg.norm(mixed)
        return np.vstack([mixed, self.W_ZXtilde[1:]])

    def _sample_G(
            self,
            N: int,
        ) -> NDArray:
        if self.param_dimension == 0:
            return np.zeros((N, 0))

        return np.random.randn(
            N, self.param_dimension
        ) * self.std
    
    @property
    def augmentation(self):
        return 'translate'

    @property
    def supports_antithetic(self) -> bool:
        return True
    
    def augment(
            self,
            X: NDArray,
            gamma: float=1.0,
            theta: Optional[float]=None,
        ) -> Tuple[NDArray, NDArray]:
        N = len(X)
        theta = self.theta if theta is None else float(theta)
        if not 0.0 <= theta <= np.pi / 2.0:
            raise ValueError('`theta` must be in [0, pi / 2].')

        G = self._sample_G(N)
        basis = self._mixed_basis(theta)

        GX = X + gamma * G @ basis
        
        return GX, G
    
    @staticmethod
    def null_space(
            W: NDArray,
            absolute_tolerance: float=1e-13,
            relative_tolerance: float=0.0
        ) -> NDArray:
        U, s, VT = np.linalg.svd(W)
        
        max_singular = s[0]
        tolerance = max(absolute_tolerance,
                        relative_tolerance * max_singular)
        
        num_singular = (s >= tolerance).sum()
        null_space_basis = VT[num_singular:].T
        
        return null_space_basis


class Identity(DA):
    @property
    def augmentation(self):
        return 'identity'

    @property
    def supports_antithetic(self) -> bool:
        return True
    
    def augment(self, X):
        GX, G = X, X
        return GX, G


Augmentation = Literal['translate']


class LinearSimulationDA(DA):
    def __init__(
            self,
            W_XY: NDArray,
            augmentations: Optional[str]='all'
        ):
        all_augmentations: Dict[Augmentation, DA] = {
            augmenter.augmentation: augmenter for augmenter in ([
                NullSpaceTranslation(W_XY=W_XY, kernel_dim=-1),
            ])
        }
        
        if augmentations == 'all':
            augmentations: List[Augmentation] = list(all_augmentations.keys())
        elif augmentations:
            augmentations: List[Augmentation] = augmentations.replace(' ','').split('>')

        if augmentations:        
            self._augmentations: List[DA] = ([
                all_augmentations[augmentation] for augmentation in augmentations
            ])
        else:
            self._augmentations: List[DA] = [Identity()]
        
    @property
    def augmentation(self):
        return 'linear_simulation'

    @property
    def supports_antithetic(self) -> bool:
        return all(
            getattr(augmentation, 'supports_antithetic', False)
            for augmentation in self._augmentations
        )
    
    def augment(
            self,
            X: NDArray
        ) -> Tuple[NDArray, NDArray]:

        GX: NDArray = X.copy()
        G_list: List[NDArray] = []
        for i, augmentation in enumerate(self._augmentations):
            GX, G = augmentation(GX)
            G_list.append(G)
        G: NDArray = np.hstack(G_list)
        
        return GX, G
