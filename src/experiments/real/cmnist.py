import enlighten
import numpy as np
import scipy as sp
import os
import json
import time
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from src.evaluation_extended import classification_metrics_from_predictions
from loguru import logger
from argparse import ArgumentParser
from typing import Dict, Callable, Optional, List

from src.data_augmentors.real.cmnist import (
    CmnistDirectionMix,
    ColoredDigitsDA as DA,
)

from src.sem.real.cmnist import ColoredDigitsSEM as SEM

from src.regressors.abstract import Regressor, ModelSelector

from src.regressors.erm import GradientDescentERM as ERM

from src.regressors.iv import GeneralizedMomentMethodIV as IV

from src.regressors.ivl import (
    AntitheticMonteCarloGeneralizedMomentMethodIVlike as AMC_IVL_a,
    GeneralizedMomentMethodIVlike as IVL_a,
    MonteCarloGeneralizedMomentMethodIVlike as MC_IVL_a,
)

from src.regressors.recent_baselines import (
    NonlinearAnchorRegression,
)

from src.regressors.baselines import (
    RICE,
    MiniMaxREx as MMREx,
    VarianceREx as VREx,
    InvariantRiskMinimization as IRM,
    DistributionallyRobustOptimization as DRO,
)

from src.regressors.model_selectors import (
    LevelCV,
    VanillaCV as CV,
)


from src.experiments.utils import (
    save,
    set_seed,
    box_plot,
    tex_table,
    fit_model,
    estimation_error,
    cmnist_estimation_error,
    ANNOTATE_BOX_PLOT,
)


ModelBuilder = Callable[[Optional[float]], Regressor | ModelSelector]

MANAGER = enlighten.get_manager()
EXPERIMENT: str='colored_mnist'
DEFAULT_CV_SAMPLES: int=10
DEFAULT_CV_FRAC: float=0.2
DEFAULT_CV_JOBS: int=1
METRIC_ROWS = []  #new

def save_extended_metrics():
    os.makedirs("artifacts/colored_mnist", exist_ok=True)
    pd.DataFrame(METRIC_ROWS).to_csv(
        "artifacts/colored_mnist/extended_metrics_innovation.csv",
        index=False,
    )
    logger.info(f"Saved {len(METRIC_ROWS)} extended metric rows.")


def _run_legacy(
        seed: int,
        num_seeds: int,
        n_samples: int,
        methods: List[str],
        augmentations: Optional[List[str]]=[None],
        hyperparameters: Optional[Dict[str, Dict[str, float]]]=None
    ):



    status = MANAGER.status_bar(
        status_format=u'Colored MNIST experiment{fill}{elapsed}',
        color='bold_underline_bright_white_on_lightslategray',
        justify=enlighten.Justify.CENTER,
        autorefresh=True, min_delta=0.5
    )

    METRIC_ROWS.clear()


    if seed >= 0: set_seed(seed)

    cv = getattr(hyperparameters, 'cv', None)
    all_methods: Dict[str, ModelBuilder] = {
        'ERM': lambda: ERM(model='cmnist'),
        'DA+ERM': lambda: ERM(model='cmnist'),
        'DA+IVL-CV': lambda: CV(
            metric='accuracy',
            estimator=IVL_a(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DA+IVL-Fixed': lambda: IVL_a(
            model='cmnist', alpha=0.1
        ),
        'DA+IVL-MC3-Fixed': lambda: MC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=3,
            seed=seed,
        ),
        'DA+IVL-LCV': lambda: LevelCV(
            metric='accuracy',
            estimator=IVL_a(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DA+IV': lambda: IV(model='cmnist'),
        'DA+Anchor-CV': lambda: CV(
            metric='accuracy',
            estimator=NonlinearAnchorRegression(model='cmnist'),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-2, 1e2,
                    size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES),
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1,
        ),
        'IRM': lambda: LevelCV(
            metric='accuracy',
            estimator=IRM(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'V-REx': lambda: LevelCV(
            metric='accuracy',
            estimator=VREx(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'MM-REx': lambda: LevelCV(
            metric='accuracy',
            estimator=MMREx(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'RICE': lambda: CV(
            metric='accuracy',
            estimator=RICE(model='cmnist'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DRO': lambda: DRO(model='cmnist'),
    }
    methods: Dict[str, ModelBuilder] = {m: all_methods[m] for m in methods}

    all_errors = {
        augmentation: {
            name: np.zeros(num_seeds) for name in methods
        } for augmentation in augmentations
    }

    sem_test = SEM(train=False)
    X_test, ate_test, f_test, color_test = sem_test(N = -1) #new ate_test：有噪声标签
# f_test：真实因果标签
# color_test：颜色分组

    pbar_augmentation = MANAGER.counter(
        total=len(augmentations), desc='Augmentations', unit='augmentations'
    )
    for augmentation in augmentations:
        
        pbar_experiment = MANAGER.counter(
            total=num_seeds, desc=augmentation, unit='experiments',
        )
        for i in range(num_seeds):
            if seed >= 0: set_seed(seed+i)

            sem = SEM(train=True)
            da = DA(augmentation)

            X, y, _, _ = sem(N = n_samples)
            GX, G = da(X)
            
            pbar_methods = MANAGER.counter(
                total=len(methods), desc=f'Seed {seed+i}', unit='methods', leave=False
            )
            for method_name, method in methods.items():
                if seed >= 0: set_seed(seed+i)

                model = method()
                fit_model(
                    model=model,
                    name=method_name,
                    X=X, y=y, G=G, GX=GX,
                    hyperparameters=hyperparameters,
                    # pbar_manager=MANAGER,
                    da=da
                )
                
                ate_test_hat = model.predict(X_test)
                error = cmnist_estimation_error(
                    ate_test, ate_test_hat
                )
                metrics = classification_metrics_from_predictions(
                    y_true=ate_test,
                    y_pred=ate_test_hat,
                    env=color_test,
                    y_true_causal=f_test,
                )

                METRIC_ROWS.append(
                    {
                        "augmentation": augmentation,
                        "seed": seed + i,
                        "method": method_name,
                        "ncer": error,
                        **metrics,
                    }
                )

                all_errors[augmentation][method_name][i] = error

                logger.info(f'Test error for {method_name}: \t {error}.')
                
                pbar_methods.update(), status.update()
            pbar_methods.close()
            pbar_experiment.update(), status.update()
        pbar_experiment.close()
        pbar_augmentation.update(), status.update()
    pbar_augmentation.close()
    save_extended_metrics() #new
    save(
        obj=all_errors, fname=EXPERIMENT, experiment=EXPERIMENT, format='pkl'
    )
    
    box_plot(
        all_errors, fname=EXPERIMENT, experiment=EXPERIMENT,
        savefig=True, **ANNOTATE_BOX_PLOT[EXPERIMENT]
    )
    
    caption = (
        fr'nCER $\pm$ standard error for the CMNIST experiment across {num_seeds} seeds.'
    )
    table = tex_table(
        all_errors, label=EXPERIMENT, caption=caption
    )
    save(
        obj=table, fname=EXPERIMENT, experiment=EXPERIMENT, format='tex'
    )

    MANAGER.stop()


def _build_cmnist_methods(
        seed: int,
        cv,
    ) -> Dict[str, ModelBuilder]:
    cv_samples = getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
    cv_frac = getattr(cv, 'frac', DEFAULT_CV_FRAC)
    cv_jobs = getattr(cv, 'n_jobs', DEFAULT_CV_JOBS)

    return {
        'ERM': lambda: ERM(model='cmnist'),
        'DA+ERM': lambda: ERM(model='cmnist'),
        'DA+IVL-CV': lambda: CV(
            metric='accuracy',
            estimator=IVL_a(model='cmnist'),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-3, 1.0, size=cv_samples
                )
            },
            n_iter=cv_samples,
            frac=cv_frac,
            n_jobs=cv_jobs,
        ),
        'DA+IVL-Fixed': lambda: IVL_a(
            model='cmnist',
            alpha=0.1,
        ),
        'DA+IVL-MC2-Fixed': lambda: MC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=2,
            seed=seed,
        ),
        'DA+IVL-AMC2-Fixed': lambda: AMC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=2,
            seed=seed,
        ),
        'DA+IVL-MC5-Fixed': lambda: MC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=5,
            seed=seed,
        ),
        'DA+IVL-AMC5-Fixed': lambda: AMC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=5,
            seed=seed,
        ),
        'DA+IVL-MC10-Fixed': lambda: MC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=10,
            seed=seed,
        ),
        'DA+IVL-AMC10-Fixed': lambda: AMC_IVL_a(
            model='cmnist',
            alpha=0.1,
            n_estimators=10,
            seed=seed,
        ),
        'DA+IV': lambda: IV(model='cmnist'),
        'DA+Anchor-CV': lambda: CV(
            metric='accuracy',
            estimator=NonlinearAnchorRegression(model='cmnist'),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-2, 1e2, size=cv_samples
                )
            },
            n_iter=cv_samples,
            frac=cv_frac,
            n_jobs=cv_jobs,
        ),
        'IRM': lambda: IRM(
            model='cmnist',
            alpha=1.0,
        ),
        'V-REx': lambda: VREx(
            model='cmnist',
            alpha=1.0,
        ),
        'MM-REx': lambda: MMREx(
            model='cmnist',
            alpha=0.5,
        ),
        'RICE': lambda: RICE(
            model='cmnist',
            alpha=1.0,
        ),
        'DRO': lambda: DRO(model='cmnist'),
    }


def _causal_direction(
        X,
        f,
    ):
    flat = X.reshape(len(X), -1).astype(np.float32)
    labels = np.ravel(f)
    positive = flat[labels > 0.5].mean(axis=0)
    negative = flat[labels <= 0.5].mean(axis=0)
    direction = positive - negative
    direction = direction / (
        np.linalg.norm(direction) + 1e-12
    )
    return direction.reshape(X.shape[1:]).astype(np.float32)


def _run_cmnist_direction_sweep(
        seed,
        repeats,
        n_samples,
        methods,
        hyperparameters,
        X_test,
        y_test,
        f_test,
        color_test,
        thetas,
        safe_augmentation,
        unsafe_scale,
    ):
    rows = []
    pbar_repeats = MANAGER.counter(
        total=repeats,
        desc='direction',
        unit='repeats',
    )
    for repeat in range(repeats):
        current_seed = seed + repeat
        if seed >= 0:
            set_seed(current_seed)

        sem = SEM(train=True)
        X, y, f, _ = sem(N=n_samples)
        causal_direction = _causal_direction(X, f)

        for theta in thetas:
            if seed >= 0:
                set_seed(current_seed)
            da = CmnistDirectionMix(
                causal_direction=causal_direction,
                theta=theta,
                safe_augmentation=safe_augmentation,
                unsafe_scale=unsafe_scale,
            )
            GX, G = da(X)
            mix = da.causal_leakage
            alignment_gap = da.alignment_gap

            pbar_methods = MANAGER.counter(
                total=len(methods),
                desc=f'Direction {current_seed}',
                unit='methods',
                leave=False,
            )
            for method_name, build_method in methods.items():
                if seed >= 0:
                    set_seed(current_seed)

                model = build_method()
                if hasattr(model, 'seed'):
                    model.seed = current_seed

                start = time.perf_counter()
                fit_model(
                    model=model,
                    name=method_name,
                    X=X,
                    y=y,
                    G=G,
                    GX=GX,
                    hyperparameters=hyperparameters,
                    da=da,
                )
                fit_time = time.perf_counter() - start

                prediction = model.predict(X_test)
                ncer = cmnist_estimation_error(
                    y_test,
                    prediction,
                )
                metrics = classification_metrics_from_predictions(
                    y_true=y_test,
                    y_pred=prediction,
                    env=color_test,
                    y_true_causal=f_test,
                )
                rows.append(
                    {
                        'setting': 'direction_sweep',
                        'seed': current_seed,
                        'repeat': repeat,
                        'theta': float(theta),
                        'mix': mix,
                        'alignment_gap': alignment_gap,
                        'method': method_name,
                        'fit_time': fit_time,
                        'ncer': ncer,
                        **metrics,
                    }
                )
                pbar_methods.update()
            pbar_methods.close()
        pbar_repeats.update()
    pbar_repeats.close()
    return rows


def _write_cmnist_outputs(
        rows,
        direction_rows,
        output_dir,
        manifest,
    ):
    output = Path(output_dir)
    raw_dir = output / 'main'
    direction_dir = output / 'direction'
    paper_dir = output / 'paper_tables'
    for directory in (raw_dir, direction_dir, paper_dir):
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.glob('*.csv'):
            path.unlink()

    raw = pd.DataFrame(rows)
    raw.to_csv(raw_dir / 'raw.csv', index=False)

    frames = [
        raw.assign(
            setting='safe_main',
            theta=0.0,
            mix=0.0,
            alignment_gap=1.0,
        )
    ]
    if direction_rows:
        direction_raw = pd.DataFrame(direction_rows)
        direction_raw.to_csv(
            direction_dir / 'raw.csv',
            index=False,
        )
        frames.append(direction_raw)

    combined = pd.concat(frames, ignore_index=True)
    table = (
        combined.groupby(['setting', 'theta', 'method'])
        .agg(
            ncer_mean=('ncer', 'mean'),
            ncer_std=('ncer', 'std'),
            int_accuracy_mean=('int_accuracy', 'mean'),
            int_accuracy_std=('int_accuracy', 'std'),
            env_gap_mean=('env_gap', 'mean'),
            mix=('mix', 'mean'),
            alignment_gap=('alignment_gap', 'mean'),
        )
        .reset_index()
    )
    method_order = manifest.get(
        'methods', table['method'].tolist()
    )
    table['method'] = pd.Categorical(
        table['method'],
        categories=method_order,
        ordered=True,
    )
    table = (
        table.sort_values(
            ['setting', 'theta', 'method']
        )
        .reset_index(drop=True)
    )
    table.to_csv(
        paper_dir / 'cmnist_results.csv',
        index=False,
    )

    with (output / 'manifest.json').open(
            'w', encoding='utf-8'
        ) as file:
        json.dump(manifest, file, indent=2)


def run(
        seed: int,
        num_seeds: int,
        n_samples: int,
        methods: List[str],
        augmentations: Optional[List[str]] = None,
        output_dir: str = 'artifacts/colored_mnist/final',
        hyperparameters=None,
        run_direction_sweep: bool = True,
        direction_thetas: Optional[List[float]] = None,
        direction_repeats: int = 5,
        direction_safe_augmentation: str = 'jitter',
        direction_unsafe_scale: float = 0.5,
        direction_methods: Optional[List[str]] = None,
    ):
    status = MANAGER.status_bar(
        status_format=u'Colored MNIST experiment{fill}{elapsed}',
        color='bold_underline_bright_white_on_lightslategray',
        justify=enlighten.Justify.CENTER,
        autorefresh=True,
        min_delta=0.5,
    )

    if seed >= 0:
        set_seed(seed)
    if augmentations is None:
        augmentations = ['translate']
    if direction_thetas is None:
        direction_thetas = [
            0.0,
            np.pi / 8.0,
            np.pi / 4.0,
            3.0 * np.pi / 8.0,
            np.pi / 2.0,
        ]

    cv = getattr(hyperparameters, 'cv', None)
    all_methods = _build_cmnist_methods(seed=seed, cv=cv)
    methods = {
        name: all_methods[name]
        for name in methods
    }

    sem_test = SEM(train=False)
    X_test, y_test, f_test, color_test = sem_test(N=-1)
    rows = []

    pbar_augmentation = MANAGER.counter(
        total=len(augmentations),
        desc='Augmentations',
        unit='augmentations',
    )
    for augmentation in augmentations:
        da_template = DA(augmentation)
        if (
            any('AMC' in name for name in methods)
            and not da_template.supports_antithetic
        ):
            raise ValueError(
                f'Augmentation {augmentation!r} has no valid '
                'antithetic counterpart for AMC methods.'
            )

        pbar_seed = MANAGER.counter(
            total=num_seeds,
            desc=augmentation,
            unit='seeds',
        )
        for seed_index in range(num_seeds):
            current_seed = seed + seed_index
            if seed >= 0:
                set_seed(current_seed)

            sem = SEM(train=True)
            da = DA(augmentation)
            X, y, _, _ = sem(N=n_samples)
            GX, G = da(X)

            pbar_methods = MANAGER.counter(
                total=len(methods),
                desc=f'Seed {current_seed}',
                unit='methods',
                leave=False,
            )
            for method_name, build_method in methods.items():
                if seed >= 0:
                    set_seed(current_seed)

                model = build_method()
                if hasattr(model, 'seed'):
                    model.seed = current_seed

                start = time.perf_counter()
                fit_model(
                    model=model,
                    name=method_name,
                    X=X,
                    y=y,
                    G=G,
                    GX=GX,
                    hyperparameters=hyperparameters,
                    da=da,
                )
                fit_time = time.perf_counter() - start

                prediction = model.predict(X_test)
                ncer = cmnist_estimation_error(
                    y_test,
                    prediction,
                )
                metrics = classification_metrics_from_predictions(
                    y_true=y_test,
                    y_pred=prediction,
                    env=color_test,
                    y_true_causal=f_test,
                )
                rows.append(
                    {
                        'augmentation': augmentation,
                        'seed': current_seed,
                        'method': method_name,
                        'fit_time': fit_time,
                        'ncer': ncer,
                        **metrics,
                    }
                )
                logger.info(
                    f'Test nCER for {method_name}: {ncer:.4f}'
                )
                pbar_methods.update()
                status.update()
            pbar_methods.close()
            pbar_seed.update()
            status.update()
        pbar_seed.close()
        pbar_augmentation.update()
        status.update()
    pbar_augmentation.close()

    direction_rows = []
    selected_direction_methods = {}
    if run_direction_sweep:
        selected_direction_methods = (
            direction_methods
            if direction_methods is not None
            else list(methods)
        )
        selected_direction_methods = {
            name: methods[name]
            for name in selected_direction_methods
            if name in methods
        }
        direction_rows = _run_cmnist_direction_sweep(
            seed=seed,
            repeats=direction_repeats,
            n_samples=n_samples,
            methods=selected_direction_methods,
            hyperparameters=hyperparameters,
            X_test=X_test,
            y_test=y_test,
            f_test=f_test,
            color_test=color_test,
            thetas=direction_thetas,
            safe_augmentation=direction_safe_augmentation,
            unsafe_scale=direction_unsafe_scale,
        )

    _write_cmnist_outputs(
        rows=rows,
        direction_rows=direction_rows,
        output_dir=output_dir,
        manifest={
            'created_at': datetime.now(
                timezone.utc
            ).isoformat(),
            'seed': seed,
            'num_seeds': num_seeds,
            'n_samples': n_samples,
            'test_samples': len(X_test),
            'methods': list(methods),
            'augmentations': list(augmentations),
            'run_direction_sweep': run_direction_sweep,
            'direction_thetas': list(direction_thetas),
            'direction_repeats': direction_repeats,
            'direction_safe_augmentation': direction_safe_augmentation,
            'direction_unsafe_scale': direction_unsafe_scale,
            'direction_methods': list(selected_direction_methods),
            'direction_definition': (
                'mix = sin(theta)^2 between jitter augmentation and '
                'a perturbation along the true causal direction.'
            ),
            'metric': (
                'nCER against noisy labels; int_accuracy against '
                'the causal MNIST label'
            ),
        },
    )
    print(
        f'Saved {len(rows)} rows to {output_dir}.'
    )
    MANAGER.stop()


if __name__ == '__main__':
    CLI = ArgumentParser(
        description='Colored-MNIST experiment.'
    )
    CLI.add_argument(
        '--seed', type=int, default=42, help='Random seed for the experiment. Negative is random.'
    )
    CLI.add_argument(
        '--n_samples',
        type=int,
        default=5_000,
        help='Number of samples per experiment.',
    )
    CLI.add_argument(
        '--num_seeds',
        type=int,
        default=5,
        help='Number of repeated training seeds.',
    )
    CLI.add_argument(
        '--augmentations',
        nargs='*',
        type=str,
        default=['jitter'],
    )
    CLI.add_argument(
        '--output_dir',
        type=str,
        default='artifacts/colored_mnist/final',
    )
    CLI.add_argument(
        '--methods',
        nargs="*",
        type=str,
        default=[
            'ERM',
            'DA+ERM',
            'DA+IVL-CV',
            'DA+IVL-Fixed',
            'DA+IVL-MC2-Fixed',
            'DA+IVL-AMC2-Fixed',
            'DA+IVL-MC5-Fixed',
            'DA+IVL-AMC5-Fixed',
            'DA+IVL-MC10-Fixed',
            'DA+IVL-AMC10-Fixed',
            'DA+IV',
            'DA+Anchor-CV',
            'IRM',
            'V-REx',
            'MM-REx',
            'RICE',
            'DRO',
        ],
        help='Methods to use. Specify in space-separated format -- `ERM DA+ERM DA+IVL-CV DA+IV`.'
    )
    args = CLI.parse_args()
    run(**vars(args))
