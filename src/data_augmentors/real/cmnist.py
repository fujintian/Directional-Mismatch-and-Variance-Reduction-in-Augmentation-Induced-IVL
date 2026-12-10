import torch
import numpy as np
from numpy.typing import NDArray
from torchvision import transforms
from abc import ABC, abstractmethod
from torchvision.transforms import functional as F
from typing import Dict, Literal, List, Optional, Tuple

from src.data_augmentors.abstract import DataAugmenter as DA


class StandardScaler():
    @abstractmethod
    def __init__(self, **kwargs):
        pass
    
    def __call__(self, sample):
        return (sample - self.mean)/self.std


class UniformStandardScaler(StandardScaler):
    def __init__(self, low, high):
        self.mean = (low + high)/2.0
        self.std = (high - low)/(12.0**0.5)


ALPHA, BETA = 2, 2
class BetaStandardScaler(StandardScaler):
    def __init__(self, min, max, a=ALPHA, b=BETA):
        self.mean = a/(a + b)
        self.std = np.sqrt(a*b)/((a+b) * np.sqrt(a+b+1))
        self.min = min
        self.max = max
    
    def rescale(self, sample):
        return sample*(self.max-self.min) + self.min
    
    def __call__(self, sample):
        sample = (sample-self.min)/(self.max-self.min)
        return super(BetaStandardScaler, self).__call__(sample=sample)


class Compose(transforms.Compose):
    def __init__(self, transforms):
        super(Compose, self).__init__(transforms)

    def __call__(self, img):
        params = tuple()
        for t in self.transforms:
            img, transform_params = t(img)
            params += transform_params
        return img, params


class Jitter(transforms.ColorJitter):
    def __init__(
        self,
        brightness = 0,
        contrast = 0,
        saturation = 0,
        hue = 0
    ):
        self.brightness_scaler = BetaStandardScaler(
            max(0, 1 - brightness), 1 + brightness
        )
        self.contrast_scaler = BetaStandardScaler(
            max(0, 1 - contrast), 1 + contrast
        )
        self.saturation_scaler = BetaStandardScaler(
            max(0, 1 - saturation), 1 + saturation
        )
        self.hue_scaler = BetaStandardScaler(-1*hue, hue)
        return super(Jitter, self).__init__(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=hue
        )
    
    @property
    def augmentation(self):
        return 'jitter'
    
    def get_params(
        self
    ):
        b = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        c = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        s = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        h = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        b = self.brightness_scaler.rescale(b)
        c = self.contrast_scaler.rescale(c)
        s = self.saturation_scaler.rescale(s)
        h = self.hue_scaler.rescale(h)
        return b, c, s, h

    def sample_params(self):
        b, c, s, h = self.get_params()
        return b, c, s, h

    def _forward_with_params(self, img, b, c, s, h):
        img = F.adjust_brightness(img, b)
        img = F.adjust_contrast(img, c)
        img = F.adjust_saturation(img, s)
        img = F.adjust_hue(img, h)
        scaled_b = self.brightness_scaler(b)
        scaled_c = self.contrast_scaler(c)
        scaled_s = self.saturation_scaler(s)
        scaled_h = self.hue_scaler(h)
        return img, (
            scaled_b,scaled_c,scaled_s,scaled_h
        )

    def forward(self, img):
        return self._forward_with_params(
            img, *self.sample_params()
        )

    @staticmethod
    def antithetic_params(params):
        # For the configured symmetric Beta(2,2) marginal: reflection,
        # not reciprocation. This preserves the ordinary jitter law.
        b, c, s, h = params
        return 2.0-b, 2.0-c, 2.0-s, -h

    def forward_pair(self, img):
        scalers = (self.brightness_scaler, self.contrast_scaler,
                   self.saturation_scaler)
        if any(abs(s.min+s.max-2.0) > 1e-10 for s in scalers):
            raise ValueError('Antithetic jitter requires factors symmetric around one')
        params_plus = self.sample_params()
        params_minus = self.antithetic_params(params_plus)
        return (self._forward_with_params(img, *params_plus),
                self._forward_with_params(img, *params_minus))


class Translate(transforms.RandomAffine):
    def __init__(self, translate = (0.0, 0.0)):
        dx, dy = translate
        self.param_scaler = (BetaStandardScaler(-1*dx, dx),
                             BetaStandardScaler(-1*dy, dy))
        return super(Translate, self).__init__(0,
                                               translate=translate,
                                               scale=None,
                                               shear=None,
                                               interpolation=transforms.InterpolationMode.BILINEAR,
                                               fill=0)
    
    @property
    def augmentation(self):
        return 'translate'
    
    def get_params(
        self,
        degrees,
        img_size,
    ):
        angle = float(torch.empty(1).uniform_(float(degrees[0]), float(degrees[1])).item())
        
        tx = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        ty = float( torch.distributions.beta.Beta(ALPHA, BETA).sample() )
        tx = self.param_scaler[0].rescale(tx)
        ty = self.param_scaler[1].rescale(ty)
        tx = int(round(tx * img_size[0]))
        ty = int(round(ty * img_size[1]))
        translations = (tx, ty)

        scale = 1.0
        shear_x = shear_y = 0.0
        shear = (shear_x, shear_y)

        return angle, translations, scale, shear
    
    def forward(self, img):    
        fill = self.fill
        if isinstance(img, torch.Tensor):
            if isinstance(fill, (int, float)):
                fill = [float(fill)] * F.get_image_num_channels(img)
            else:
                fill = [float(f) for f in fill]

        img_size = F.get_image_size(img)

        ret = self.get_params(self.degrees, img_size)
        params = ret[1]
        
        img = F.affine(img, *ret, interpolation=self.interpolation, fill=fill, center=self.center)
        scaled_params = tuple(param_scaler(param) for (param_scaler, param) in zip(self.param_scaler, params))
        return img, scaled_params

    @staticmethod
    def antithetic_params(params):
        angle, translations, scale, shear = params
        tx, ty = translations
        return angle, (-tx, -ty), scale, shear

    def _forward_with_params(self, img, params):
        fill = self.fill
        if isinstance(img, torch.Tensor):
            if isinstance(fill, (int, float)):
                fill = [float(fill)] * F.get_image_num_channels(img)
            else:
                fill = [float(f) for f in fill]

        translated = F.affine(
            img,
            *params,
            interpolation=self.interpolation,
            fill=fill,
            center=self.center,
        )
        _, translations, _, _ = params
        scaled_params = tuple(
            param_scaler(param)
            for param_scaler, param in zip(self.param_scaler, translations)
        )
        return translated, scaled_params

    def forward_pair(self, img):
        img_size = F.get_image_size(img)
        params_plus = self.get_params(self.degrees, img_size)
        params_minus = self.antithetic_params(params_plus)
        plus = self._forward_with_params(img, params_plus)
        minus = self._forward_with_params(img, params_minus)
        return plus, minus


JITTER_PARAM = 0.5
TRANSLATE_PARAM = 0.2
Augmentation = Literal['jitter', 'translate']
ALL_AUGMENTATIONS: Dict[Augmentation, DA] = {
    augmenter.augmentation: augmenter for augmenter in ([
        Jitter(
            JITTER_PARAM, JITTER_PARAM, JITTER_PARAM, JITTER_PARAM
        ),
        Translate(
            (TRANSLATE_PARAM, TRANSLATE_PARAM)
        ),
    ])
}


class ColoredDigitsDA(DA):
    def __init__(
            self,
            augmentations: Optional[str]=None
        ):
        # self.to_pil = transforms.ToPILImage(mode='RGB')
        # self.to_tensor = transforms.ToTensor()

        if augmentations:
            augmentations: List[Augmentation] = augmentations.replace(' ','').split('>')
        else:
            augmentations: List[Augmentation] = list(ALL_AUGMENTATIONS.keys())
        
        self._augmentations: List[DA] = Compose([
            ALL_AUGMENTATIONS[augmentation] for augmentation in augmentations
        ])
    
    @property
    def augmentation(self):
        return 'colored_mnist'

    @property
    def supports_antithetic(self) -> bool:
        # Composition pairing needs a joint coupling protocol. The
        # current implementation applies exactly one transform.
        return (len(self._augmentations.transforms) == 1 and
                hasattr(self._augmentations.transforms[0], 'forward_pair'))

    def antithetic_pair(self, X: NDArray):
        if not self.supports_antithetic:
            raise ValueError(
                'This Colored-MNIST augmentation has no valid '
                'antithetic counterpart.'
            )

        GX_plus, G_plus = [], []
        GX_minus, G_minus = [], []
        for image in X:
            plus, minus = self._augmentations.transforms[0].forward_pair(
                torch.tensor(image)
            )
            gx_plus, g_plus = plus
            gx_minus, g_minus = minus
            GX_plus.append(gx_plus.numpy())
            G_plus.append(np.array(g_plus))
            GX_minus.append(gx_minus.numpy())
            G_minus.append(np.array(g_minus))
        return (
            np.stack(GX_plus),
            np.stack(G_plus),
            np.stack(GX_minus),
            np.stack(G_minus),
        )
    
    def augment(
            self,
            X: NDArray
        ) -> Tuple[NDArray, NDArray]:
        GX, G = [], []
        for image in X:
            gx, g = self._augmentations(torch.tensor(image))
            GX.append(gx.numpy())
            G.append(np.array(g))
        GX = np.stack(GX)
        G = np.stack(G)
        return GX, G


class CmnistDirectionMix(DA):
    """Interpolate a safe appearance augmentation with a causal-direction
    perturbation.  The latter is built from the true binary causal label
    and therefore violates the exclusion restriction as theta grows."""

    def __init__(
            self,
            causal_direction: NDArray,
            theta: float,
            safe_augmentation: str='jitter',
            unsafe_scale: float=0.5,
        ):
        theta = float(theta)
        if not -1e-9 <= theta <= np.pi / 2.0 + 1e-9:
            raise ValueError('`theta` must be in [0, pi / 2].')
        theta = min(max(theta, 0.0), np.pi / 2.0)

        direction = np.asarray(
            causal_direction, dtype=np.float32
        ).reshape(-1)
        direction = direction / (
            np.linalg.norm(direction) + 1e-12
        )

        self.causal_direction = direction
        self.theta = theta
        self.unsafe_scale = float(unsafe_scale)
        self.safe_da = ColoredDigitsDA(safe_augmentation)

    @property
    def augmentation(self):
        return 'cmnist-direction-mix'

    @property
    def causal_leakage(self) -> float:
        return float(np.sin(self.theta) ** 2)

    @property
    def alignment_gap(self) -> float:
        return float(
            np.cos(self.theta) ** 2
            - np.sin(self.theta) ** 2
        )

    @property
    def supports_antithetic(self) -> bool:
        return bool(self.safe_da.supports_antithetic)

    def _unsafe(
            self,
            X: NDArray,
            values: NDArray,
        ) -> Tuple[NDArray, NDArray]:
        flat = X.reshape(len(X), -1)
        delta = (
            values.reshape(-1, 1)
            * self.unsafe_scale
            * self.causal_direction.reshape(1, -1)
        )
        GX = np.clip(
            (flat + delta).reshape(X.shape),
            0.0,
            1.0,
        )
        return (
            GX.astype(np.float32),
            values.reshape(-1, 1).astype(np.float32),
        )

    def augment(
            self,
            X: NDArray,
            **kwargs,
        ) -> Tuple[NDArray, NDArray]:
        mix = self.causal_leakage
        GX_safe, G_safe = self.safe_da(X)
        values = np.random.randn(len(X))
        GX_unsafe, G_unsafe = self._unsafe(X, values)

        GX = (
            (1.0 - mix) * GX_safe
            + mix * GX_unsafe
        )
        G = np.hstack([
            (1.0 - mix) * G_safe,
            mix * G_unsafe,
        ])
        return (
            GX.astype(np.float32),
            G.astype(np.float32),
        )

    def antithetic_pair(
            self,
            X: NDArray,
        ):
        if not self.supports_antithetic:
            raise ValueError(
                'The safe augmentation has no antithetic pair.'
            )

        mix = self.causal_leakage
        (
            GX_safe_plus,
            G_safe_plus,
            GX_safe_minus,
            G_safe_minus,
        ) = self.safe_da.antithetic_pair(X)
        values = np.random.randn(len(X))
        GX_unsafe_plus, G_unsafe_plus = self._unsafe(
            X, values
        )
        GX_unsafe_minus, G_unsafe_minus = self._unsafe(
            X, -values
        )

        GX_plus = (
            (1.0 - mix) * GX_safe_plus
            + mix * GX_unsafe_plus
        )
        GX_minus = (
            (1.0 - mix) * GX_safe_minus
            + mix * GX_unsafe_minus
        )
        G_plus = np.hstack([
            (1.0 - mix) * G_safe_plus,
            mix * G_unsafe_plus,
        ])
        G_minus = np.hstack([
            (1.0 - mix) * G_safe_minus,
            mix * G_unsafe_minus,
        ])
        return (
            GX_plus.astype(np.float32),
            G_plus.astype(np.float32),
            GX_minus.astype(np.float32),
            G_minus.astype(np.float32),
        )
