import numpy as np
from abc import abstractmethod
from numpy.typing import NDArray
from typing import Dict, Literal, List, Optional, Tuple

from src.data_augmentors.abstract import DataAugmenter as DA


class StandardScaler():
    @abstractmethod
    def __init__(self, **kwargs):
        pass
    
    def __call__(self, sample):
        return (sample - self.mean)/self.std


P = 0.5
class BernoulliStandardScaler(StandardScaler):
    def __init__(self, p=P):
        self.mean = p
        self.std = np.sqrt(p*(1.0-p))


class Permutation(DA):
    def __init__(self, p=P):
        self.p = p
        self.param_scaler = BernoulliStandardScaler(p=p)
        return super(Permutation, self).__init__()

    def __call__(self, X):
        PERMUTE = ([1.0, 0.0])
        
        N = len(X)
        G = np.random.choice(
            PERMUTE, size=N, p=[self.p, (1.0-self.p)]
        )
        GX = np.zeros_like(X)
        for i in range(len(X)):
            x = X[i, :]
            g = G[i]
            GX[i, :] = self.augment(x, g)
        
        return GX, self.param_scaler(G).reshape(-1,1)
    
    @property
    def augmentation(self):
        return 'permutation'
    
    @abstractmethod
    def augment(self, x, g):
        pass

    @staticmethod
    def permute(x, g, permutation):
        if g == 1.0:
            gx = x[permutation]
        elif g == 0.0:
            gx = x
        return gx


class RandomPermutation(Permutation):
    def __call__(self, X):
        N, M = X.shape
        permutation_vector = np.arange(M, dtype=int)

        GX = np.zeros_like(X)
        G = np.zeros_like(X, dtype=int)
        for i in range(N):
            np.random.shuffle(permutation_vector)
            G[i, :] = permutation_vector

            x, g = X[i, :], G[i, :]
            GX[i, :] = self.augment(x, g)
        
        G = (G - G.mean(axis=1)[:, np.newaxis]) / G.std(axis=1)[:, np.newaxis]
        return GX, G
    
    @property
    def augmentation(self):
        return 'random-permutation'
    
    def augment(self, x, g):
        return self.permute(x, 1.0, g)


class RandomRotation(Permutation):
    @property
    def augmentation(self):
        return 'rotation'
    
    def augment(self, x, g):
        ROTATION90 = np.array([6, 3, 0,
                               7, 4, 1,
                               8, 5, 2])
        return self.permute(x, g, ROTATION90)


class RandomHorizontalFlip(Permutation):
    @property
    def augmentation(self):
        return 'hflip'
    
    def augment(self, x, g):
        HORIZONTAL_FLIP = np.array([2, 1, 0,
                                    5, 4, 3,
                                    8, 7, 6])
        return self.permute(x, g, HORIZONTAL_FLIP)


class RandomVerticalFlip(Permutation):
    @property
    def augmentation(self):
        return 'vflip'
    
    def augment(self, x, g):
        VERTICAL_FLIP = np.array([6, 7, 8,
                                  3, 4, 5,
                                  0, 1, 2])
        return self.permute(x, g, VERTICAL_FLIP)


class GaussianNoise(DA):
    def __call__(self, X):
        N, M = X.shape
        G = np.random.randn(N, M)
        GX = self.augment(X, G)
        return GX, G
    
    @property
    def augmentation(self):
        return 'gaussian-noise'

    @property
    def supports_antithetic(self) -> bool:
        return True
    
    def augment(self, X, G):
        return X + np.sqrt(0.1) * np.std(X) * G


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


class AugmentationMix(DA):
    """Interpolate a safe augmentation with a potentially harmful one."""

    def __init__(
            self,
            safe: str='gaussian-noise',
            unsafe: str='random-permutation',
            mix: float=0.0,
            theta: Optional[float]=None,
        ):
        if theta is not None:
            mix = float(np.sin(theta) ** 2)
        if not 0.0 <= mix <= 1.0:
            raise ValueError('`mix` must be in [0, 1].')

        self.safe = safe
        self.unsafe = unsafe
        self.mix = float(mix)
        self.theta = (
            float(theta)
            if theta is not None
            else float(np.arcsin(np.sqrt(self.mix)))
        )
        self.safe_augmentation = ALL_AUGMENTATIONS[safe]
        self.unsafe_augmentation = ALL_AUGMENTATIONS[unsafe]

    @property
    def augmentation(self):
        return 'augmentation-mix'

    @property
    def causal_leakage(self) -> float:
        return float(self.mix)

    @property
    def alignment_gap(self) -> float:
        return float(1.0 - 2.0 * self.mix)

    @property
    def supports_antithetic(self) -> bool:
        return bool(
            self.safe_augmentation.supports_antithetic
            and self.unsafe_augmentation.supports_antithetic
        )

    def augment(self, X):
        GX_safe, G_safe = self.safe_augmentation(X)
        GX_unsafe, G_unsafe = self.unsafe_augmentation(X)

        if G_safe.shape != G_unsafe.shape:
            raise ValueError(
                'Mixed augmentations must expose the same parameter shape.'
            )

        GX = (1.0 - self.mix) * GX_safe + self.mix * GX_unsafe
        G = (1.0 - self.mix) * G_safe + self.mix * G_unsafe
        return GX, G


Augmentation = (Literal[
    'rotation', 'hflip', 'vflip', 'gaussian-noise',
    'random-permutation', 'augmentation-mix'
])
ALL_AUGMENTATIONS: Dict[Augmentation, DA] = {
    augmenter.augmentation: augmenter for augmenter in ([
        RandomRotation(),
        RandomHorizontalFlip(),
        RandomVerticalFlip(),
        GaussianNoise(),
        RandomPermutation()
    ])
}


class OpticalDeviceDA(DA):
    def __init__(
            self,
            augmentations: Optional[str]='all',
            theta: Optional[float]=None,
            safe_augmentation: str='gaussian-noise',
            unsafe_augmentation: str='random-permutation',
        ):
        if augmentations == 'all':
            augmentations: List[Augmentation] = list(ALL_AUGMENTATIONS.keys())
        elif augmentations:
            augmentations: List[Augmentation] = augmentations.replace(' ','').split('>')

        if augmentations:
            self._augmentations: List[DA] = []
            for augmentation in augmentations:
                if augmentation == 'augmentation-mix':
                    self._augmentations.append(
                        AugmentationMix(
                            safe=safe_augmentation,
                            unsafe=unsafe_augmentation,
                            theta=theta,
                        )
                    )
                else:
                    self._augmentations.append(
                        ALL_AUGMENTATIONS[augmentation]
                    )
        else:
            self._augmentations: List[DA] = [Identity()]
    
    @property
    def augmentation(self):
        return 'optical_device'

    @property
    def supports_antithetic(self) -> bool:
        return all(
            getattr(augmentation, 'supports_antithetic', False)
            for augmentation in self._augmentations
        )

    @property
    def causal_leakage(self) -> float:
        return float(
            getattr(
                self._augmentations[0],
                'causal_leakage',
                0.0,
            )
        )

    @property
    def alignment_gap(self) -> float:
        return float(
            getattr(
                self._augmentations[0],
                'alignment_gap',
                1.0 - 2.0 * self.causal_leakage,
            )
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
