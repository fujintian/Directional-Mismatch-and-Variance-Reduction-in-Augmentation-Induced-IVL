import enlighten
import numpy as np
import scipy as sp
import os
import json
import time
import pandas as pd
from pathlib import Path
from datetime import datetime, timezone
from sklearn.preprocessing import PolynomialFeatures

from src.evaluation_extended import continuous_metrics
from argparse import ArgumentParser
from typing import Dict, Callable, Optional, List

from src.data_augmentors.real.optical_device import (
    AugmentationMix,
    OpticalDeviceDA as DA,
)

from src.sem.real.optical_device import OpticalDeviceSEM as SEM

from src.regressors.abstract import Regressor, ModelSelector

from src.regressors.erm import (
    LeastSquaresClosedForm as ERM,
    RidgeRegression,
    LassoRegression,
)

from src.regressors.iv import TwoStageLeastSquaresIV as IV

from src.regressors.ivl import (
    LeastSquaresClosedFormIVlike as IVL_a,
    MonteCarloLeastSquaresIVlike as MC_IVL_a,
    AntitheticMonteCarloIVlike as AMC_IVL_a,
)

from src.regressors.recent_baselines import (
    AnchorRegression,
    DRIGRegression,
    MonteCarloERM,
    SpectralDeconfounding,
)

from src.regressors.baselines import (
    MAX_ICP_SUBSETS,
    RICE,
    KaniaWit,
    MiniMaxREx as MMREx,
    VarianceREx as VREx,
    InvariantRiskMinimization as IRM,
    InvariantCausalPrediction as ICP,
    DistributionallyRobustOptimization as DRO,
)

from src.regressors.model_selectors import (
    LevelCV,
    VanillaCV as CV,
    RiskDifference as RD,
    ConfounderCorrection as CC,
)

from src.experiments.utils import (
    set_seed,
    fit_model,
    estimation_error,
)


ModelBuilder = Callable[[Optional[float]], Regressor | ModelSelector]

MANAGER = enlighten.get_manager()
EXPERIMENT: str='optical_device'
DEFAULT_CV_SAMPLES: int=10
DEFAULT_CV_FRAC: float=0.2
DEFAULT_CV_FOLDS: int=5
DEFAULT_CV_JOBS: int=1
GROUND_TRUTH: str='polynomial'
METRIC_ROWS = []


def _fit_and_evaluate(
        sem,
        method_name,
        method,
        X,
        y,
        G,
        GX,
        da,
        hyperparameters,
        phi,
        model_seed=None,
    ):
    model = method()
    if model_seed is not None and hasattr(model, 'seed'):
        model.seed = int(model_seed)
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
        poly_degree=sem.poly_degree,
    )
    fit_time = time.perf_counter() - start

    solution = model.solution
    error = estimation_error(sem.solution, solution)
    metrics = continuous_metrics(
        phi=phi,
        theta=sem.solution,
        h=solution,
        X=X,
        y=y,
        C=None,
    )
    return error, fit_time, metrics


def _write_optical_outputs(
        augmentation_rows,
        direction_rows,
        output_dir,
        manifest,
    ):
    output = Path(output_dir)
    augmentation_dir = output / 'augmentation'
    direction_dir = output / 'direction'
    paper_dir = output / 'paper_tables'
    for directory in (
        augmentation_dir,
        direction_dir,
        paper_dir,
    ):
        directory.mkdir(parents=True, exist_ok=True)
        for path in directory.glob('*.csv'):
            path.unlink()

    if augmentation_rows:
        raw = pd.DataFrame(augmentation_rows)
        raw.to_csv(augmentation_dir / 'raw.csv', index=False)
        table = (
            raw.groupby('method')['ncer']
            .agg(ncer_mean='mean', ncer_std='std')
            .reset_index()
        )
        method_order = manifest.get(
            'methods', table['method'].tolist()
        )
        table = (
            table.set_index('method')
            .reindex(method_order)
            .reset_index()
        )
        table.to_csv(
            paper_dir / 'optical_device_results.csv',
            index=False,
        )

    if direction_rows:
        raw = pd.DataFrame(direction_rows)
        raw.to_csv(direction_dir / 'raw.csv', index=False)

    with (output / 'manifest.json').open(
            'w', encoding='utf-8'
    ) as file:
        json.dump(manifest, file, indent=2)


def _run_direction_sweep(
        seed,
        n_samples,
        methods,
        hyperparameters,
        thetas,
        repeats,
        safe_augmentation,
        unsafe_augmentation,
    ):
    rows = []
    for dataset in range(SEM.num_experiments()):
        sem = SEM(
            experiment=dataset,
            ground_truth=GROUND_TRUTH,
        )
        X, y = sem(N=n_samples)
        confounder = sem.C[sem.last_indices].reshape(-1)
        phi = PolynomialFeatures(
            sem.poly_degree,
            include_bias=False,
        ).fit(X)
        causal_values = (
            phi.transform(X) @ sem.solution
        ).reshape(-1)
        causal_scale = float(np.std(causal_values)) + 1e-12
        baseline_corr = np.corrcoef(
            X, confounder, rowvar=False
        )[:-1, -1]

        for theta in thetas:
            for repeat in range(repeats):
                if seed >= 0:
                    set_seed(
                        seed + dataset * 10_000 + repeat
                    )
                da = DA(
                    'augmentation-mix',
                    theta=theta,
                    safe_augmentation=safe_augmentation,
                    unsafe_augmentation=unsafe_augmentation,
                )
                GX, G = da(X)

                augmented_causal_values = (
                    phi.transform(GX) @ sem.solution
                ).reshape(-1)
                causal_change = float(
                    np.mean(
                        np.abs(
                            augmented_causal_values
                            - causal_values
                        )
                    )
                    / causal_scale
                )
                augmented_corr = np.corrcoef(
                    GX, confounder, rowvar=False
                )[:-1, -1]
                confounding_change = float(
                    np.linalg.norm(
                        augmented_corr - baseline_corr
                    )
                )

                for method_name, method in methods.items():
                    if (
                        'AMC' in method_name
                        and not da.supports_antithetic
                    ):
                        continue
                    error, fit_time, metrics = _fit_and_evaluate(
                        sem=sem,
                        method_name=method_name,
                        method=method,
                        X=X,
                        y=y,
                        G=G,
                        GX=GX,
                        da=da,
                        hyperparameters=hyperparameters,
                        phi=phi.transform,
                        model_seed=(
                            seed + dataset * 10_000 + repeat
                        ),
                    )
                    rows.append(
                        {
                            'augmentation': 'augmentation-mix',
                            'dataset': dataset,
                            'repeat': repeat,
                            'theta': theta,
                            'mix': da.causal_leakage,
                            'alignment_gap': da.alignment_gap,
                            'causal_change': causal_change,
                            'confounding_change': confounding_change,
                            'method': method_name,
                            'ncer': metrics['ncer'],
                            'ate_bias': metrics['ate_bias'],
                            'pehe': metrics['pehe'],
                            'int_mse': metrics['int_mse'],
                            'fit_time': fit_time,
                            'estimation_error': error,
                        }
                    )
    return rows

def run(
        seed: int,
        n_samples: int,
        methods: List[str],
        augmentations: Optional[List[str]]=[None],
        hyperparameters: Optional[Dict[str, Dict[str, float]]]=None,
        output_dir: str='artifacts/optical_device/final',
        run_direction_sweep: bool=True,
        direction_thetas: Optional[List[float]]=None,
        direction_repeats: int=10,
        direction_safe_augmentation: str='gaussian-noise',
        direction_unsafe_augmentation: str='random-permutation',
    ):
    METRIC_ROWS.clear()
    status = MANAGER.status_bar(
        status_format=u'Optical device experiment{fill}{elapsed}',
        color='bold_underline_bright_white_on_lightslategray',
        justify=enlighten.Justify.CENTER,
        autorefresh=True, min_delta=0.5
    )

    if seed >= 0: set_seed(seed)
    if direction_thetas is None:
        direction_thetas = [
            0.0,
            np.pi / 8.0,
            np.pi / 4.0,
            3.0 * np.pi / 8.0,
            np.pi / 2.0,
        ]
    
    cv = getattr(hyperparameters, 'cv', None)
    all_methods: Dict[str, ModelBuilder] = {
        'ERM': lambda: ERM(),
        'DA+ERM': lambda: ERM(),
        'DA+MC-ERM': lambda: MonteCarloERM(
            n_estimators=5, seed=seed
        ),
        'DA+IVL-Fixed': lambda: IVL_a(
            alpha=0.1
        ),
        'DA+IVL-MC2-Fixed': lambda: MC_IVL_a(
            alpha=0.1,
            n_estimators=2,
            seed=seed,
        ),
        'DA+IVL-AMC2-Fixed': lambda: AMC_IVL_a(
            alpha=0.1,
            n_estimators=2,
            seed=seed,
        ),
        'DA+IVL-MC5-Fixed': lambda: MC_IVL_a(
            alpha=0.1,
            n_estimators=5,
            seed=seed,
        ),
        'DA+IVL-AMC5-Fixed': lambda: AMC_IVL_a(
            alpha=0.1,
            n_estimators=5,
            seed=seed,
        ),
        'DA+IVL-AMC10-Fixed': lambda: AMC_IVL_a(
            alpha=0.1,
            n_estimators=10,
            seed=seed,
        ),
        'DA+IVL-MC10-Fixed': lambda: MC_IVL_a(
            alpha=0.1,
            n_estimators=10,
            seed=seed,
        ),
        'DA+IVL-CV': lambda: CV(
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-3, 1, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'DA+IVL-LCV': lambda: LevelCV(
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-3, 1, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'DA+IVL-CC': lambda: CC(
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-3, 1, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'DA+IV': lambda: IV(),
        'DA+AR-CV': lambda: CV(
            estimator=AnchorRegression(),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-2, 1e2,
                    size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES),
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            random_state=seed,
        ),
        'DA+DRIG-CV': lambda: CV(
            estimator=DRIGRegression(seed=seed),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1.0, 1e2,
                    size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES),
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            random_state=seed,
        ),
        'DA+SpecDec-CV': lambda: CV(
            estimator=SpectralDeconfounding(),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-5, 1.0,
                    size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES),
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            random_state=seed,
        ),
        'IRM': lambda: IRM(
            model='linear',
            alpha=1.0,
        ),
        'V-REx': lambda: VREx(
            model='linear',
            alpha=1.0,
        ),
        'MM-REx': lambda: MMREx(
            model='linear',
            alpha=0.5,
        ),
        'RICE': lambda: RICE(
            model='linear',
            alpha=1.0,
        ),
        'ICP': lambda: ICP(
            max_subsets=getattr(
                getattr(hyperparameters, 'icp', None),
                'max_subsets',
                MAX_ICP_SUBSETS,
            )
        ),
        'DRO': lambda: DRO(model='linear'),
        'L1Janzing': lambda: CC(
            estimator=LassoRegression(),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'L2Janzing': lambda: CC(
            estimator=RidgeRegression(),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'Kania&Wit': lambda: RD(
            estimator=KaniaWit(),
            param_distributions={
                'alpha': np.random.exponential(
                    1, getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        )
    }
    methods: Dict[str, ModelBuilder] = {m: all_methods[m] for m in methods}
    direction_method_names = (
        'ERM',
        'DA+ERM',
        'DA+MC-ERM',
        'DA+IVL-Fixed',
        'DA+IVL-MC2-Fixed',
        'DA+IVL-AMC2-Fixed',
        'DA+IVL-MC5-Fixed',
        'DA+IVL-AMC5-Fixed',
        'DA+IVL-MC10-Fixed',
        'DA+IVL-AMC10-Fixed',
        'DA+IV',
    )
    direction_methods = {
        name: methods[name]
        for name in direction_method_names
        if name in methods
    }
    
    all_errors = {
        augmentation: {
            name: np.full(
                SEM.num_experiments(), np.nan
            ) for name in methods
        } for augmentation in augmentations
    }
    all_sems = {
        augmentation: ([
            SEM(
                experiment=exp, ground_truth=GROUND_TRUTH
            ) for exp in range(SEM.num_experiments())
        ]) for augmentation in augmentations
    }
    all_augmenters = {
        augmentation: ([
            DA(augmentation) for exp in range(SEM.num_experiments())
        ]) for augmentation in augmentations
    }

    pbar_augmentation = MANAGER.counter(
        total=len(augmentations), desc='Augmentations', unit='augmentations'
    )
    for augmentation in augmentations:
        pbar_experiment = MANAGER.counter(
            total=SEM.num_experiments(), desc=augmentation, unit='experiments',
        )
        for i, (sem, da) in enumerate(zip(
                all_sems[augmentation], all_augmenters[augmentation]
            )):
            if seed >= 0: set_seed(seed + i)

            sem_solution = sem.solution
            
            X, y = sem(N = n_samples)
            GX, G = da(X)
            phi = PolynomialFeatures(
                sem.poly_degree,
                include_bias=False,
            ).fit(X)
            
            pbar_methods = MANAGER.counter(
                total=len(methods), desc=f'SEM {i}', unit='methods', leave=False
            )
            for method_name, method in methods.items():
                if seed >= 0: set_seed(seed + i)

                if (
                    'AMC' in method_name
                    and not da.supports_antithetic
                ):
                    continue

                error, fit_time, metrics = _fit_and_evaluate(
                    sem=sem,
                    method_name=method_name,
                    method=method,
                    X=X,
                    y=y,
                    G=G,
                    GX=GX,
                    da=da,
                    hyperparameters=hyperparameters,
                    phi=phi.transform,
                    model_seed=seed + i,
                )

                METRIC_ROWS.append(
                    {
                        "augmentation": augmentation,
                        "dataset": i,
                        "method": method_name,
                        "fit_time": fit_time,
                        "estimation_error": error,
                        **metrics,
                    }
                )
                all_errors[augmentation][method_name][i] = error
                
                pbar_methods.update(), status.update()
            pbar_methods.close()
            pbar_experiment.update(), status.update()
        pbar_experiment.close()
        pbar_augmentation.update(), status.update()
    pbar_augmentation.close()
    direction_rows = []
    if run_direction_sweep:
        status.update(sweep='direction')
        direction_rows = _run_direction_sweep(
            seed=seed,
            n_samples=n_samples,
            methods=direction_methods,
            hyperparameters=hyperparameters,
            thetas=direction_thetas,
            repeats=direction_repeats,
            safe_augmentation=direction_safe_augmentation,
            unsafe_augmentation=direction_unsafe_augmentation,
        )

    _write_optical_outputs(
        augmentation_rows=METRIC_ROWS,
        direction_rows=direction_rows,
        output_dir=output_dir,
        manifest={
            'created_at': datetime.now(timezone.utc).isoformat(),
            'seed': seed,
            'n_samples': n_samples,
            'methods': list(methods),
            'augmentations': list(augmentations),
            'run_direction_sweep': run_direction_sweep,
            'direction_thetas': list(direction_thetas),
            'direction_repeats': direction_repeats,
            'direction_safe_augmentation': direction_safe_augmentation,
            'direction_unsafe_augmentation': direction_unsafe_augmentation,
            'direction_definition': (
                'mix = sin(theta)^2 between safe augmentation '
                'and unsafe augmentation'
            ),
        },
    )

    print(
        f"Saved {len(METRIC_ROWS)} augmentation rows and "
        f"{len(direction_rows)} direction rows to {output_dir}."
    )

    MANAGER.stop()


if __name__ == '__main__':
    CLI = ArgumentParser(
        description='Optical device dataset experiment.'
    )
    CLI.add_argument(
        '--seed', type=int, default=42, help='Random seed for the experiment. Negative is random.'
    )
    CLI.add_argument(
        '--n_samples', type=int, default=1_000, help='Number of samples per experiment.'
    )
    CLI.add_argument(
        '--augmentations',
        nargs='*',
        type=str,
        default=['gaussian-noise'],
    )
    CLI.add_argument(
        '--output_dir',
        type=str,
        default='artifacts/optical_device/final',
    )
    CLI.add_argument(
        '--skip_direction_sweep',
        action='store_true',
    )
    CLI.add_argument(
        '--direction_thetas',
        nargs='*',
        type=float,
        default=None,
    )
    CLI.add_argument(
        '--direction_repeats',
        type=int,
        default=10,
    )
    CLI.add_argument(
        '--direction_safe_augmentation',
        type=str,
        default='gaussian-noise',
    )
    CLI.add_argument(
        '--direction_unsafe_augmentation',
        type=str,
        default='random-permutation',
    )
    CLI.add_argument(
        '--methods',
        nargs="*",
        type=str,
        default=[
            'ERM', 'DA+ERM', 'DA+MC-ERM',
            'DA+IVL-CV', 'DA+IVL-Fixed',
            'DA+IVL-MC2-Fixed', 'DA+IVL-AMC2-Fixed',
            'DA+IVL-MC5-Fixed', 'DA+IVL-MC10-Fixed',
            'DA+IVL-AMC5-Fixed', 'DA+IVL-AMC10-Fixed',
            'DA+AR-CV', 'DA+DRIG-CV',
            'DA+IV', 'IRM', 'V-REx', 'MM-REx',
            'RICE', 'DRO',
        ],
        help='Methods to use. Specify in space-separated format.'
    )
    args = CLI.parse_args()
    kwargs = vars(args)
    skip_direction_sweep = kwargs.pop('skip_direction_sweep')
    kwargs['run_direction_sweep'] = not skip_direction_sweep
    run(**kwargs)
