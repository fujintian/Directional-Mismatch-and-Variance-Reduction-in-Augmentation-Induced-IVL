import copy
import enlighten
import numpy as np
import scipy as sp
import pandas as pd
import os
import json
import time
import shutil
from datetime import datetime, timezone
from pathlib import Path
from loguru import logger
from abc import ABC, abstractmethod
from argparse import ArgumentParser
from typing import Dict, Callable, Optional, List, Sequence
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_augmentors.simulation.linear import NullSpaceTranslation as DA

from src.sem.simulation.linear import LinearSimulationSEM as SEM

from src.regressors.abstract import Regressor, ModelSelector

from src.regressors.erm import (
    LeastSquaresClosedForm as ERM,
    RidgeRegression,
    LassoRegression,
)

from src.regressors.iv import TwoStageLeastSquaresIV as IV

from src.regressors.ivl import (
    ConstrainedLeastSquaresIVlike as IVL,
    LeastSquaresClosedFormIVlike as IVL_a,
    MonteCarloLeastSquaresIVlike as MC_IVL_a,
    ProjectedLeastSquaresIVlike as IVL_Pi,
    AntitheticMonteCarloIVlike as AMC_IVL_a,
)

from src.regressors.recent_baselines import (
    AnchorRegression,
    DRIGRegression,
    MonteCarloERM,
    SpectralDeconfounding,
)

from src.regressors.baselines import (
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
    save,
    set_seed,
    box_plot,
    tex_table,
    fit_model,
    sweep_plot,
    estimation_error,
    ANNOTATE_BOX_PLOT,
    ANNOTATE_SWEEP_PLOT,
)
from src.evaluation_extended import continuous_metrics, feature_linear

ModelBuilder = Callable[[Optional[float]], Regressor | ModelSelector]

MANAGER = enlighten.get_manager()
EXPERIMENT: str='linear_simulation'
DEFAULT_CV_SAMPLES: int=10
DEFAULT_CV_FRAC: float=0.2
DEFAULT_CV_FOLDS: int=5
DEFAULT_CV_JOBS: int=1
METRIC_ROWS = []
METHOD_STATUS_ROWS = []
METRIC_COLUMNS = [
    'ncer',
    'ate_bias',
    'pehe',
    'cate_rmse',
    'obs_mse',
    'int_mse',
    'fit_time',
]
SELECTION_COLUMNS = [
    'selected_alpha',
]


def _slugify(value: str) -> str:
    return (
        value.replace('Sweep', '')
        .replace('Experiment', '')
        .strip()
        .lower()
    )


def _count_csv_rows(path: Path) -> int:
    with path.open('r', encoding='utf-8') as file:
        return max(sum(1 for _ in file) - 1, 0)


def _flatten_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    dataframe = dataframe.copy()
    flattened = []
    for column in dataframe.columns:
        if isinstance(column, tuple):
            parts = [
                str(part)
                for part in column
                if str(part) and not str(part).startswith('Unnamed')
            ]
            flattened.append('_'.join(parts))
        else:
            flattened.append(str(column))
    dataframe.columns = flattened
    return dataframe


def _summarize_metrics(
        dataframe: pd.DataFrame,
        group_columns: Sequence[str],
    ) -> pd.DataFrame:
    available_metrics = [
        column for column in METRIC_COLUMNS
        if column in dataframe.columns
    ]
    available_groups = [
        column for column in group_columns
        if column in dataframe.columns
    ]
    available_selection = [
        column for column in SELECTION_COLUMNS
        if column in dataframe.columns
    ]
    summary = (
        dataframe
        .groupby(available_groups)[
            available_metrics + available_selection
        ]
        .agg(['mean', 'std'])
        .reset_index()
    )
    return _flatten_columns(summary)


def _write_method_status(output_dir: Path):
    status = pd.DataFrame(METHOD_STATUS_ROWS)
    if status.empty:
        return
    status = status.drop_duplicates(
        subset=[
            'sweep', 'method', 'param',
            'experiment', 'status', 'error',
        ],
        keep='last',
    )
    status.to_csv(output_dir / 'method_status.csv', index=False)


def _record_method_status(
        sweep: str,
        method: str,
        param,
        experiment: int,
        status: str,
        error: Optional[str]=None,
    ):
    METHOD_STATUS_ROWS.append(
        {
            'sweep': sweep,
            'method': method,
            'param': param,
            'experiment': experiment,
            'status': status,
            'error': error or '',
        }
    )


def _write_run_status(output_dir: Path, **fields):
    payload = {
        'updated_at': datetime.now(timezone.utc).isoformat(),
        **fields,
    }
    with (output_dir / 'run_status.json').open(
            'w', encoding='utf-8'
    ) as file:
        json.dump(payload, file, indent=2)


def _write_sweep_outputs(
        dataframe: pd.DataFrame,
        output_dir: Path,
        make_plots: bool=True,
    ):
    output_dir.mkdir(parents=True, exist_ok=True)

    all_path = output_dir / 'all_metrics.csv'
    dataframe.to_csv(all_path, index=False)

    for sweep, sweep_data in dataframe.groupby('sweep', sort=False):
        sweep_name = _slugify(sweep)
        sweep_dir = output_dir / sweep_name
        sweep_dir.mkdir(parents=True, exist_ok=True)

        sweep_data.to_csv(sweep_dir / 'raw.csv', index=False)

        summary = _summarize_metrics(
            sweep_data,
            group_columns=['param', 'method'],
        )
        summary.to_csv(sweep_dir / 'summary.csv', index=False)

        selection_columns = [
            column
            for column in SELECTION_COLUMNS
            if column in sweep_data.columns
        ]
        if selection_columns:
            (
                sweep_data
                .groupby(['param', 'method'])[selection_columns]
                .mean()
                .reset_index()
                .to_csv(sweep_dir / 'selection.csv', index=False)
            )

        paired = _paired_vs_reference(sweep_data)
        if not paired.empty:
            paired.to_csv(
                sweep_dir / 'paired_vs_da_ivl_fixed.csv',
                index=False,
            )

        paired_amc = _paired_between_methods(
            sweep_data,
            candidate='DA+IVL-AMC-M',
            reference='DA+IVL-MC-M',
        )
        if not paired_amc.empty:
            paired_amc.to_csv(
                sweep_dir / 'paired_amc_vs_mc.csv',
                index=False,
            )

        for suffix, candidate, reference in (
            (
                'amc2_vs_mc2',
                'DA+IVL-AMC2-Fixed',
                'DA+IVL-MC2-Fixed',
            ),
            (
                'amc5_vs_mc5',
                'DA+IVL-AMC5-Fixed',
                'DA+IVL-MC5-Fixed',
            ),
            (
                'amc10_vs_mc10',
                'DA+IVL-AMC10-Fixed',
                'DA+IVL-MC10-Fixed',
            ),
        ):
            paired_fixed = _paired_between_methods(
                sweep_data,
                candidate=candidate,
                reference=reference,
            )
            if not paired_fixed.empty:
                paired_fixed.to_csv(
                    sweep_dir / f'paired_{suffix}.csv',
                    index=False,
                )

        if make_plots:
            _plot_sweep(
                sweep_data,
                sweep,
                sweep_dir / 'ncer_sweep.pdf',
            )

    logger.info(
        f'Saved {len(dataframe)} final metric rows to {output_dir}.'
    )
    _write_method_status(output_dir)
    _write_paper_tables(dataframe, output_dir)


def _paired_vs_reference(
        dataframe: pd.DataFrame,
        reference: str='DA+IVL-Fixed',
    ) -> pd.DataFrame:
    if reference not in dataframe['method'].unique():
        return pd.DataFrame()

    pivot = dataframe.pivot_table(
        index=['param', 'experiment'],
        columns='method',
        values='ncer',
        aggfunc='mean',
    )
    rows = []

    def add_rows(
            diff: pd.Series,
            reference_values: pd.Series,
            param,
        ):
        if len(diff) < 2:
            return
        try:
            p_value = float(sp.stats.wilcoxon(
                diff, alternative='two-sided'
            ).pvalue)
        except ValueError:
            p_value = np.nan
        rows.append(
            {
                'param': param,
                'method': method,
                'n_pairs': int(len(diff)),
                'mean_delta_ncer': float(diff.mean()),
                'std_delta_ncer': float(diff.std(ddof=1))
                if len(diff) > 1 else 0.0,
                'relative_improvement': float(
                    -diff.mean()
                    / (reference_values.mean() + 1e-12)
                ),
                'win_rate': float((diff < 0).mean()),
                'wilcoxon_p': p_value,
            }
        )

    for method in pivot.columns:
        if method == reference:
            continue
        for param, param_data in pivot.groupby(level='param'):
            add_rows(
                param_data[method] - param_data[reference],
                param_data[reference],
                param,
            )
        if pivot.index.get_level_values('param').nunique() > 1:
            add_rows(
                pivot[method] - pivot[reference],
                pivot[reference],
                'all',
            )

    return pd.DataFrame(rows)


def _paired_between_methods(
        dataframe: pd.DataFrame,
        candidate: str,
        reference: str,
    ) -> pd.DataFrame:
    methods = set(dataframe['method'].unique())
    if candidate not in methods or reference not in methods:
        return pd.DataFrame()

    pivot = dataframe.pivot_table(
        index=['param', 'experiment'],
        columns='method',
        values='ncer',
        aggfunc='mean',
    )
    rows = []

    def add_row(
            diff: pd.Series,
            reference_values: pd.Series,
            param,
        ):
        if len(diff) < 2:
            return
        try:
            p_value = float(sp.stats.wilcoxon(
                diff, alternative='two-sided'
            ).pvalue)
        except ValueError:
            p_value = np.nan
        rows.append(
            {
                'param': param,
                'candidate': candidate,
                'reference': reference,
                'n_pairs': int(len(diff)),
                'mean_candidate_ncer': float(
                    reference_values.mean() + diff.mean()
                ),
                'mean_reference_ncer': float(reference_values.mean()),
                'mean_delta_ncer': float(diff.mean()),
                'std_delta_ncer': float(diff.std(ddof=1))
                if len(diff) > 1 else 0.0,
                'relative_improvement': float(
                    -diff.mean()
                    / (reference_values.mean() + 1e-12)
                ),
                'win_rate': float((diff < 0).mean()),
                'wilcoxon_p': p_value,
            }
        )

    for param, param_data in pivot.groupby(level='param'):
        add_row(
            param_data[candidate] - param_data[reference],
            param_data[reference],
            param,
        )

    if pivot.index.get_level_values('param').nunique() > 1:
        candidate_values = pivot[candidate]
        reference_values = pivot[reference]
        add_row(
            candidate_values - reference_values,
            reference_values,
            'all',
        )
    return pd.DataFrame(rows)


def _write_paper_tables(
        dataframe: pd.DataFrame,
        output_dir: Path,
    ):
    if dataframe.empty:
        return

    paper_dir = output_dir / 'paper_tables'
    paper_dir.mkdir(parents=True, exist_ok=True)
    index_rows = []

    for sweep, sweep_data in dataframe.groupby('sweep', sort=False):
        sweep_name = _slugify(sweep)
        group_columns = (
            ['method']
            if sweep == 'BaselineExperiment'
            else ['param', 'method']
        )
        summary = _summarize_metrics(
            sweep_data,
            group_columns=group_columns,
        )
        if 'ncer_mean' in summary.columns:
            summary = summary.sort_values('ncer_mean')

        filename = f'table_{sweep_name}.csv'
        summary.to_csv(paper_dir / filename, index=False)
        index_rows.append(
            {
                'table': filename,
                'sweep': sweep,
                'rows': len(summary),
            }
        )

        if sweep == 'BaselineExperiment':
            ncer_columns = [
                column for column in (
                    'method',
                    'ncer_mean',
                    'ncer_std',
                    'ate_bias_mean',
                    'pehe_mean',
                    'int_mse_mean',
                    'fit_time_mean',
                )
                if column in summary.columns
            ]
            summary[ncer_columns].to_csv(
                paper_dir / 'table_baseline_ncer.csv',
                index=False,
            )
            index_rows.append(
                {
                    'table': 'table_baseline_ncer.csv',
                    'sweep': sweep,
                    'rows': len(summary),
                }
            )

    for paired_path in output_dir.glob('*/paired_*.csv'):
        target = paper_dir / (
            f'{paired_path.parent.name}_{paired_path.name}'
        )
        shutil.copyfile(paired_path, target)
        index_rows.append(
            {
                'table': target.name,
                'sweep': paired_path.parent.name,
                'rows': _count_csv_rows(target),
            }
        )

    status_path = output_dir / 'method_status.csv'
    if status_path.exists():
        shutil.copyfile(status_path, paper_dir / status_path.name)

    pd.DataFrame(index_rows).to_csv(
        paper_dir / 'tables_index.csv',
        index=False,
    )


def _plot_sweep(dataframe: pd.DataFrame, sweep: str, path: Path):
    if sweep == 'BaselineExperiment':
        means = (
            dataframe.groupby('method')['ncer']
            .agg(['mean', 'std'])
            .sort_values('mean')
            .reset_index()
        )
        plt.figure(figsize=(10, 6))
        sns.barplot(
            data=means,
            y='method',
            x='mean',
            xerr=means['std'],
            color='#4C78A8',
        )
        plt.xlabel('nCER (lower is better)')
        plt.ylabel('')
        plt.tight_layout()
        plt.savefig(path, dpi=300)
        plt.close()
        return

    summary = (
        dataframe.groupby(['param', 'method'])['ncer']
        .mean()
        .reset_index()
    )
    plt.figure(figsize=(8, 5))
    sns.lineplot(
        data=summary,
        x='param',
        y='ncer',
        hue='method',
        marker='o',
    )
    if sweep in ('GammaSweep', 'AlphaSweep'):
        plt.xscale('log')
    plt.xlabel('Parameter')
    plt.ylabel('nCER')
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()


def save_extended_metrics(
        output_dir: Optional[str]=None,
        make_plots: bool=True,
    ):
    output = Path(
        output_dir or 'artifacts/linear_simulation/final'
    )
    _write_sweep_outputs(
        pd.DataFrame(METRIC_ROWS),
        output,
        make_plots=make_plots,
    )


class SweepExperiment(ABC):
    def __init__(
            self,
            seed: int,
            n_samples: int,
            kernel_dim: int,
            n_experiments: int,
            sweep_samples: int,
            methods: Dict[str, Callable[[Optional[float]], Regressor | ModelSelector]],
            hyperparameters: Optional[Dict[str, Dict[str, float]]]=None,
            theta: float=0.0,
        ):
        self.seed = seed
        self.n_samples = n_samples
        self.kernel_dim = kernel_dim
        self.n_experiments = n_experiments
        self.sweep_samples = sweep_samples
        self.methods = methods
        self.hyperparameters = hyperparameters
        self.theta = theta
        self.last_experiment = -1
        self.last_theta = theta
    
    @staticmethod
    def fit(
            method_name: str,
            method: Callable[[Optional[str]], Regressor | ModelSelector],
            X, y, G, GX,
            param: float,
            da: Optional[DA]=None,
            hyperparameters: Optional[Dict[str, Dict[str, float]]]=None
        ) -> Regressor | ModelSelector:
        if method_name == 'DA+IVL-a':
            model = method(alpha = param)
        elif method_name in ('DA+IVL-MC-M', 'DA+IVL-AMC-M'):
            model = method(n_estimators=int(param))
        else:
            model = method()
        
        fit_model(
            model=model,
            name=method_name,
            X=X, y=y, G=G, GX=GX,
            hyperparameters=hyperparameters,
            da=da
        )
        
        return model
    
    @abstractmethod
    def generate_dataset(self, sem: SEM, da: DA, param: float):
        pass

    @abstractmethod
    def param_sweep(self):
        pass

    def diagnostic_theta(self, da: DA, param: float) -> float:
        return float(getattr(da, 'theta', self.theta))

    @staticmethod
    def selection_metadata(model) -> Dict[str, float]:
        params = getattr(model, 'best_params_', {}) or {}
        return {
            'selected_alpha': params.get('alpha', np.nan),
        }

    def compute_result(self,
               sem_solution,
               method_name: str,
               method: Callable[[Optional[str]], Regressor | ModelSelector],
               X, y, G, GX,
               param: float,
               da: Optional[DA]=None) -> float:
        start = time.perf_counter()
        model = self.fit(
            method_name, method, X, y, G, GX, param, da=da,
            hyperparameters=self.hyperparameters
        )
        fit_time = time.perf_counter() - start
        error = estimation_error(sem_solution, model.solution)
        metrics = continuous_metrics(
            phi=feature_linear,
            theta=sem_solution,
            h=model.solution,
            X=X,
            y=y,
            C=None,
        )

        METRIC_ROWS.append(
            {
                "sweep": self.__class__.__name__,
                "run_seed": self.seed,
                "experiment": self.last_experiment,
                "param": param,
                "method": method_name,
                "theta": self.last_theta,
                "causal_leakage": np.sin(self.last_theta) ** 2,
                "alignment_gap": (
                    np.cos(self.last_theta) ** 2
                    - np.sin(self.last_theta) ** 2
                ),
                **self.selection_metadata(model),
                "fit_time": fit_time,
                **metrics,
            }
        )

        return error


    def run_experiment(self, persist_callback=None):
        if self.seed >= 0:
            set_seed(self.seed)
        param_values = self.param_sweep()

        all_sems = []
        all_augmenters = []
        for _ in range(self.n_experiments):
            sem = SEM()
            da = DA(
                sem.W_XY,
                kernel_dim=self.kernel_dim,
                theta=self.theta,
            )
            all_sems.append(sem)
            all_augmenters.append(da)
        
        error_dim = (self.sweep_samples, self.n_experiments)
        results = {name: np.zeros(error_dim) for name in self.methods}
        
        experiment_name = self.__class__.__name__
        pbar_experiment = MANAGER.counter(
            total=self.sweep_samples, desc=f'{experiment_name}', unit='params'
        )
        for i, param in enumerate(param_values):

            pbar_sem = MANAGER.counter(
                total=self.n_experiments, desc=f'Param. {param:.2f}', unit='experiments', leave=False
            )
            for j, (sem, da) in enumerate(zip(all_sems, all_augmenters)):
                sem_solution = sem.solution

                X, y, G, GX = self.generate_dataset(sem, da, param)
                self.last_experiment = j
                self.last_theta = self.diagnostic_theta(da, param)
                da.theta = self.last_theta
                
                pbar_methods = MANAGER.counter(
                    total=len(self.methods), desc=f'SEM {j}', unit='methods', leave=False
                )
                for method_name, method in self.methods.items():
                    try:
                        results[method_name][i][j] = self.compute_result(
                            sem_solution, method_name, method,
                            X, y, G, GX, param, da=da,
                        )
                    except Exception as error:
                        results[method_name][i][j] = np.nan
                        _record_method_status(
                            sweep=experiment_name,
                            method=method_name,
                            param=param,
                            experiment=j,
                            status='failed',
                            error=f'{type(error).__name__}: {error}',
                        )
                        logger.exception(
                            f'{experiment_name} failed for '
                            f'{method_name}, param={param}, '
                            f'experiment={j}.'
                        )
                    if persist_callback is not None:
                        persist_callback()

                    pbar_methods.update()
                pbar_methods.close()
                pbar_sem.update()
            pbar_sem.close()
            pbar_experiment.update()
        pbar_experiment.close()
        return param_values, results


class KappaSweep(SweepExperiment):
    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N = self.n_samples, kappa = param)
        GX, G = da(X)
        return X, y, G, GX

    def param_sweep(self):
        kappa_values = np.linspace(
            0, 1, num=self.sweep_samples
        )
        return kappa_values


class GammaSweep(SweepExperiment):
    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N = self.n_samples)
        GX, G = da(X, gamma = param)
        return X, y, G, GX

    def param_sweep(self):
        gamma_values = np.logspace(
            -2.5, 1, base=10, num=self.sweep_samples
        )
        return gamma_values


class AlphaSweep(SweepExperiment):
    def __init__(self, **kwargs):
        super(AlphaSweep, self).__init__(**kwargs)
        self.methods = {
            **copy.deepcopy(self.methods),
            'DA+IVL-a': lambda alpha: IVL_a(alpha = alpha)
        }

    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N = self.n_samples)
        GX, G = da(X)
        return X, y, G, GX

    def param_sweep(self):
        alpha_values = np.logspace(
            -5, 5, base=10, num=self.sweep_samples
        )
        return alpha_values

    def compute_result(
            self,
            sem_solution,
            method_name,
            method,
            X, y, G, GX,
            param,
            da=None
    ) -> float:
        start = time.perf_counter()
        model = self.fit(
            method_name, method, X, y, G, GX, param, da=da,
            hyperparameters=self.hyperparameters
        )
        fit_time = time.perf_counter() - start

        error = estimation_error(sem_solution, model.solution)
        metrics = continuous_metrics(
            phi=feature_linear,
            theta=sem_solution,
            h=model.solution,
            X=X,
            y=y,
            C=None,
        )

        METRIC_ROWS.append(
            {
                "sweep": self.__class__.__name__,
                "run_seed": self.seed,
                "experiment": self.last_experiment,
                "param": param,
                "method": method_name,
                "theta": self.last_theta,
                "causal_leakage": np.sin(self.last_theta) ** 2,
                "alignment_gap": (
                    np.cos(self.last_theta) ** 2
                    - np.sin(self.last_theta) ** 2
                ),
                **self.selection_metadata(model),
                "fit_time": fit_time,
                **metrics,
            }
        )

        if method_name in (
            'DA+IVL-CV', 'DA+IVL-LCV', 'DA+IVL-CC'
        ):
            return model.alpha
        else:
            return error


class DirectionSweep(SweepExperiment):
    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N=self.n_samples)
        GX, G = da.augment(X, theta=param)
        return X, y, G, GX

    def param_sweep(self):
        return np.linspace(
            0.0, np.pi / 2.0, num=self.sweep_samples
        )

    def diagnostic_theta(self, da: DA, param: float) -> float:
        return float(param)


class MonteCarloSweep(SweepExperiment):
    def __init__(
            self,
            mc_values: Sequence[int],
            **kwargs,
        ):
        self.mc_values = list(mc_values)
        super(MonteCarloSweep, self).__init__(
            sweep_samples=len(self.mc_values),
            **kwargs,
        )

    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N=self.n_samples)
        GX, G = da(X)
        return X, y, G, GX

    def param_sweep(self):
        return np.asarray(self.mc_values, dtype=int)


class SampleSizeSweep(SweepExperiment):
    def __init__(
            self,
            sample_sizes: Sequence[int],
            **kwargs,
        ):
        self.sample_sizes = list(sample_sizes)
        super(SampleSizeSweep, self).__init__(
            sweep_samples=len(self.sample_sizes),
            **kwargs,
        )

    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N=int(param))
        GX, G = da(X)
        return X, y, G, GX

    def param_sweep(self):
        return np.asarray(self.sample_sizes, dtype=int)


class BaselineExperiment(SweepExperiment):
    def __init__(self, **kwargs):
        super(BaselineExperiment, self).__init__(
            sweep_samples=1, **kwargs
        )

    def generate_dataset(self, sem: SEM, da: DA, param: float):
        X, y = sem(N = self.n_samples)
        GX, G = da(X, gamma = param)
        return X, y, G, GX

    def param_sweep(self):
        gamma = [1.0]
        return gamma


def run(
        seed: int,
        n_samples: int,
        kernel_dim: int,
        n_experiments: int,
        sweep_samples: int,
        methods: List[str],
        baseline_methods: Optional[List[str]]=None,
        optional_baseline_methods: Optional[List[str]]=None,
        augmentations: Optional[List[str]]=None,
        hyperparameters: Optional[Dict[str, Dict[str, float]]]=None,
        theta: float=0.0,
        run_kappa_sweep: bool=True,
        run_gamma_sweep: bool=True,
        run_alpha_sweep: bool=True,
        run_direction_sweep: bool=True,
        run_baseline_experiment: bool=True,
        baseline_n_experiments: Optional[int]=None,
        run_mc_ablation: bool=True,
        mc_values: Optional[Sequence[int]]=None,
        mc_n_experiments: Optional[int]=None,
        run_sample_size_sweep: bool=True,
        sample_sizes: Optional[Sequence[int]]=None,
        sample_size_n_experiments: Optional[int]=None,
        output_dir: str='artifacts/linear_simulation/final',
        save_legacy_artifacts: bool=False,
        clean_output: bool=True,
        resume_output: bool=False,
    ):
    METRIC_ROWS.clear()
    METHOD_STATUS_ROWS.clear()
    method_names = list(methods)
    baseline_method_names = list(
        baseline_methods if baseline_methods is not None else methods
    )
    optional_baseline_method_names = list(
        optional_baseline_methods or []
    )
    output_path = Path(output_dir)
    if clean_output and output_path.exists() and not resume_output:
        shutil.rmtree(output_path)
    output_path.mkdir(parents=True, exist_ok=True)
    if resume_output:
        metrics_path = output_path / 'all_metrics.csv'
        if metrics_path.exists():
            METRIC_ROWS.extend(
                pd.read_csv(metrics_path).to_dict('records')
            )
        status_path = output_path / 'method_status.csv'
        if status_path.exists():
            METHOD_STATUS_ROWS.extend(
                pd.read_csv(status_path).to_dict('records')
            )
    for method_name in optional_baseline_method_names:
        _record_method_status(
            sweep='optional_baseline',
            method=method_name,
            param=np.nan,
            experiment=-1,
            status='not_run',
            error='Not included in the default paper main table.',
        )
    _write_run_status(
        output_path,
        status='running',
        baseline_methods=baseline_method_names,
        optional_baseline_methods=optional_baseline_method_names,
    )

    if mc_values is None:
        mc_values = (1, 2, 3, 5, 10, 20)
    if sample_sizes is None:
        sample_sizes = (256, 512, 1024, 2048)
    if mc_n_experiments is None:
        mc_n_experiments = n_experiments
    if sample_size_n_experiments is None:
        sample_size_n_experiments = n_experiments
    if baseline_n_experiments is None:
        baseline_n_experiments = n_experiments

    status = MANAGER.status_bar(
        status_format=u'Linear simulation{fill}Sweeping {sweep}{fill}{elapsed}',
        color='bold_underline_bright_white_on_lightslategray',
        justify=enlighten.Justify.CENTER, sweep='<parameter>',
        autorefresh=True, min_delta=0.5
    )

    cv = getattr(hyperparameters, 'cv', None)
    cv_samples = max(
        1, int(getattr(cv, 'samples', DEFAULT_CV_SAMPLES))
    )
    all_methods: Dict[str, ModelBuilder] = {
        'ERM': lambda: ERM(),
        'DA+ERM': lambda: ERM(),
        'DA+MC-ERM': lambda: MonteCarloERM(
            n_estimators=5, seed=seed
        ),
        'DA+IVL-Fixed': lambda: IVL_a(alpha=0.1),
        'DA+IVL-CV': lambda: CV(
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-4, 1, size=cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DA+IVL-LCV': lambda: LevelCV(
            metric='mse',
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-4, 1, size=cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DA+IVL-CC': lambda: CC(
            estimator=IVL_a(),
            param_distributions = {
                'alpha': sp.stats.loguniform.rvs(
                    1e-4, 1, size=cv_samples
                )
            },
            n_iter=cv_samples,
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'DA+IVL-MC-M': lambda n_estimators: MC_IVL_a(
            alpha=0.1,
            n_estimators=int(n_estimators),
            seed=seed,
        ),
        'DA+IVL-AMC-M': lambda n_estimators: AMC_IVL_a(
            alpha=0.1,
            n_estimators=int(n_estimators),
            seed=seed,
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
        'DA+AR-CV': lambda: CV(
            estimator=AnchorRegression(),
            param_distributions={
                'alpha': sp.stats.loguniform.rvs(
                    1e-2, 1e2, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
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
                    1.0, 1e2, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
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
                    1e-5, 1.0, size=getattr(cv, 'samples', DEFAULT_CV_SAMPLES)
                )
            },
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            random_state=seed,
        ),
        'DA+IVL-Pi': lambda: IVL_Pi(),
        'DA+IVL': lambda: IVL(),
        'DA+IV': lambda: IV(),
        'IRM': lambda: LevelCV(
            estimator=IRM(model='linear'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'V-REx': lambda: LevelCV(
            estimator=VREx(model='linear'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'MM-REx': lambda: LevelCV(
            estimator=MMREx(model='linear'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'RICE': lambda: CV(
            estimator=RICE(model='linear'),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            frac=getattr(cv, 'frac', DEFAULT_CV_FRAC),
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
            verbose=1
        ),
        'ICP': lambda: ICP(),
        'DRO': lambda: DRO(model='linear'),
        'L1Janzing': lambda: CC(
            estimator=LassoRegression(),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'L2Janzing': lambda: CC(
            estimator=RidgeRegression(),
            param_distributions = {
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_iter=cv_samples,
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        ),
        'Kania&Wit': lambda: RD(
            estimator=KaniaWit(),
            param_distributions={
                'alpha': np.random.exponential(
                    1, cv_samples
                )
            },
            n_jobs=getattr(cv, 'n_jobs', DEFAULT_CV_JOBS),
        )
    }
    unknown_methods = (
        set(baseline_method_names)
        | set(optional_baseline_method_names)
    ) - set(all_methods)
    if unknown_methods:
        raise ValueError(
            f'Unknown baseline methods: {sorted(unknown_methods)}'
        )
    baseline_method_builders: Dict[str, ModelBuilder] = {
        m: all_methods[m] for m in baseline_method_names
    }
    sweep_methods: Dict[str, ModelBuilder] = {
        m: all_methods[m] for m in method_names if m in (
            'ERM', 'DA+ERM', 'DA+MC-ERM',
            'DA+IVL-CV', 'DA+IVL-Fixed',
            'DA+IVL-MC2-Fixed', 'DA+IVL-AMC2-Fixed',
            'DA+IVL-MC5-Fixed', 'DA+IVL-AMC5-Fixed',
            'DA+IVL-MC10-Fixed', 'DA+IVL-AMC10-Fixed',
            'DA+IVL-CC', 'DA+IV'
        )
    }
    auxiliary_methods: Dict[str, ModelBuilder] = {
        name: all_methods[name]
        for name in (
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
        )
    }
    mc_methods: Dict[str, ModelBuilder] = {
        'DA+ERM': all_methods['DA+ERM'],
        'DA+IVL-Fixed': all_methods['DA+IVL-Fixed'],
        'DA+IVL-MC-M': all_methods['DA+IVL-MC-M'],
        'DA+IVL-AMC-M': all_methods['DA+IVL-AMC-M'],
    }
    
    def run_and_record(
            label: str,
            experiment,
            plot_key: Optional[str]=None,
        ):
        status.update(sweep=label)
        logger.info(f'Running {label}.')
        param_values, results = experiment.run_experiment()

        if save_legacy_artifacts:
            save(
                obj=param_values,
                fname=f'{label}_values',
                experiment=EXPERIMENT,
                format='pkl',
            )
            save(
                obj=results,
                fname=f'{label}_results',
                experiment=EXPERIMENT,
                format='pkl',
            )
            if plot_key and plot_key in ANNOTATE_SWEEP_PLOT:
                sweep_plot(
                    param_values,
                    results,
                    **ANNOTATE_SWEEP_PLOT[plot_key],
                )

        save_extended_metrics(output_dir=str(output_path))
        return param_values, results

    if run_baseline_experiment:
        status.update(sweep='baseline')
        logger.info('Running final baseline comparison first.')
        _, baseline_results = BaselineExperiment(
            seed=seed,
            n_samples=n_samples,
            kernel_dim=kernel_dim,
            n_experiments=baseline_n_experiments,
            methods=baseline_method_builders,
            hyperparameters=hyperparameters,
            theta=theta,
        ).run_experiment(
            persist_callback=lambda: save_extended_metrics(
                output_dir=str(output_path),
                make_plots=False,
            )
        )

        if save_legacy_artifacts:
            save(
                obj=baseline_results,
                fname=EXPERIMENT,
                experiment=EXPERIMENT,
                format='pkl',
            )
            box_plot(
                baseline_results,
                fname=EXPERIMENT,
                experiment=EXPERIMENT,
                savefig=True,
                **ANNOTATE_BOX_PLOT[EXPERIMENT],
            )
            caption = (
                fr'nCER $\pm$ one std across {baseline_n_experiments} '
                fr'experiments of {n_samples} samples each.',
            )
            table = tex_table(
                baseline_results,
                label=EXPERIMENT,
                caption=caption,
            )
            save(
                obj=table,
                fname=EXPERIMENT,
                experiment=EXPERIMENT,
                format='tex',
            )

        save_extended_metrics(output_dir=str(output_path))

    common_sweep_kwargs = dict(
        seed=seed,
        n_samples=n_samples,
        kernel_dim=kernel_dim,
        n_experiments=n_experiments,
        methods=sweep_methods,
        sweep_samples=sweep_samples,
        hyperparameters=hyperparameters,
        theta=theta,
    )

    if run_kappa_sweep:
        run_and_record(
            'kappa',
            KappaSweep(**common_sweep_kwargs),
            plot_key='kappa',
        )

    if run_gamma_sweep:
        run_and_record(
            'gamma',
            GammaSweep(**common_sweep_kwargs),
            plot_key='gamma',
        )

    if run_alpha_sweep:
        run_and_record(
            'alpha',
            AlphaSweep(**common_sweep_kwargs),
            plot_key='alpha',
        )

    if run_direction_sweep:
        run_and_record(
            'theta',
            DirectionSweep(**common_sweep_kwargs),
            plot_key='theta',
        )

    if run_mc_ablation:
        run_and_record(
            'mc',
            MonteCarloSweep(
                mc_values=mc_values,
                seed=seed,
                n_samples=n_samples,
                kernel_dim=kernel_dim,
                n_experiments=mc_n_experiments,
                methods=mc_methods,
                hyperparameters=hyperparameters,
                theta=theta,
            ),
            plot_key=None,
        )

    if run_sample_size_sweep:
        run_and_record(
            'sample_size',
            SampleSizeSweep(
                sample_sizes=sample_sizes,
                seed=seed,
                n_samples=n_samples,
                kernel_dim=kernel_dim,
                n_experiments=sample_size_n_experiments,
                methods=auxiliary_methods,
                hyperparameters=hyperparameters,
                theta=theta,
            ),
            plot_key=None,
        )

    manifest = {
        'seed': seed,
        'n_samples': n_samples,
        'kernel_dim': kernel_dim,
        'n_experiments': n_experiments,
        'baseline_n_experiments': baseline_n_experiments,
        'sweep_samples': sweep_samples,
        'theta': theta,
        'methods': method_names,
        'baseline_methods': baseline_method_names,
        'optional_baseline_methods': optional_baseline_method_names,
        'mc_values': list(mc_values),
        'mc_n_experiments': mc_n_experiments,
        'sample_sizes': list(sample_sizes),
        'sample_size_n_experiments': sample_size_n_experiments,
        'clean_output': clean_output,
    }
    with (output_path / 'manifest.json').open(
            'w', encoding='utf-8'
    ) as file:
        json.dump(manifest, file, indent=2)

    completed_sweeps = sorted(
        pd.DataFrame(METRIC_ROWS)['sweep'].unique().tolist()
    ) if METRIC_ROWS else []
    _write_run_status(
        output_path,
        status='complete',
        completed_sweeps=completed_sweeps,
        metric_rows=len(METRIC_ROWS),
        failed_method_runs=sum(
            1 for row in METHOD_STATUS_ROWS
            if row['status'] == 'failed'
        ),
        not_run_methods=optional_baseline_method_names,
    )
    MANAGER.stop()


if __name__ == '__main__':
    CLI = ArgumentParser(description='Linear simulation experiment.')
    CLI.add_argument(
        '--seed', type=int, default=42, help='Random seed for the experiment. Negative is random.'
    )
    CLI.add_argument(
        '--n_samples', type=int, default=2_500, help='Number of samples per experiment.'
    )
    CLI.add_argument(
        '--kernel_dim',
        type=int,
        default=-1,
        help='Dimension of the outcome-invariant augmentation basis.',
    )
    CLI.add_argument('--n_experiments', type=int, default=10, help='Number of experiments.')
    CLI.add_argument(
        '--sweep_samples', type=int, default=10, help='Sweep resolution across kappa, alpha and gamma.'
    )
    CLI.add_argument(
        '--theta',
        type=float,
        default=0.0,
        help='Augmentation mismatch angle in [0, pi/2] for kappa/gamma/alpha sweeps.',
    )
    CLI.add_argument(
        '--skip_kappa_sweep',
        action='store_true',
        help='Skip the kappa sweep.',
    )
    CLI.add_argument(
        '--skip_gamma_sweep',
        action='store_true',
        help='Skip the gamma sweep.',
    )
    CLI.add_argument(
        '--skip_alpha_sweep',
        action='store_true',
        help='Skip the alpha sweep.',
    )
    CLI.add_argument(
        '--skip_direction_sweep',
        action='store_true',
        help='Skip the additional theta sweep.',
    )
    CLI.add_argument(
        '--skip_mc_ablation',
        action='store_true',
        help='Skip the Monte Carlo ensemble-size sweep.',
    )
    CLI.add_argument(
        '--skip_sample_size_sweep',
        action='store_true',
        help='Skip the sample-size sensitivity sweep.',
    )
    CLI.add_argument(
        '--skip_baseline_experiment',
        action='store_true',
        help='Skip the final baseline comparison.',
    )
    CLI.add_argument(
        '--baseline_n_experiments',
        type=int,
        default=None,
        help='Number of experiments for the final baseline table.',
    )
    CLI.add_argument(
        '--mc_values',
        nargs='+',
        type=int,
        default=None,
    )
    CLI.add_argument(
        '--sample_sizes',
        nargs='+',
        type=int,
        default=None,
    )
    CLI.add_argument(
        '--output_dir',
        type=str,
        default='artifacts/linear_simulation/final',
    )
    CLI.add_argument(
        '--save_legacy_artifacts',
        action='store_true',
        help='Also write the old pkl/pdf/tex artifact layout.',
    )
    CLI.add_argument(
        '--clean_output',
        action='store_true',
        default=True,
        help='Clean the linear output directory before running.',
    )
    CLI.add_argument(
        '--resume_output',
        action='store_true',
        help='Keep existing rows and append missing sweeps.',
    )
    CLI.add_argument(
        '--methods',
        nargs="*",
        type=str,
        default=[
            'ERM', 'DA+ERM', 'DA+MC-ERM',
            'DA+IVL-CV', 'DA+IVL-Fixed',
            'DA+IVL-MC2-Fixed', 'DA+IVL-AMC2-Fixed',
            'DA+IVL-MC5-Fixed', 'DA+IVL-AMC5-Fixed',
            'DA+IVL-MC10-Fixed', 'DA+IVL-AMC10-Fixed',
            'DA+IVL-CC', 'DA+IV',
        ],
        help='Methods to use. Specify in space-separated format.'
    )
    CLI.add_argument(
        '--baseline_methods',
        nargs="*",
        type=str,
        default=None,
        help='Methods for the final baseline table.',
    )
    CLI.add_argument(
        '--optional_baseline_methods',
        nargs="*",
        type=str,
        default=None,
        help='Registered methods that are not run in the default table.',
    )
    args = CLI.parse_args()
    kwargs = vars(args)
    skip_kappa_sweep = kwargs.pop('skip_kappa_sweep')
    skip_gamma_sweep = kwargs.pop('skip_gamma_sweep')
    skip_alpha_sweep = kwargs.pop('skip_alpha_sweep')
    skip_direction_sweep = kwargs.pop('skip_direction_sweep')
    skip_mc_ablation = kwargs.pop('skip_mc_ablation')
    skip_sample_size_sweep = kwargs.pop('skip_sample_size_sweep')
    skip_baseline_experiment = kwargs.pop('skip_baseline_experiment')
    kwargs['run_kappa_sweep'] = not skip_kappa_sweep
    kwargs['run_gamma_sweep'] = not skip_gamma_sweep
    kwargs['run_alpha_sweep'] = not skip_alpha_sweep
    kwargs['run_direction_sweep'] = not skip_direction_sweep
    kwargs['run_mc_ablation'] = not skip_mc_ablation
    kwargs['run_sample_size_sweep'] = not skip_sample_size_sweep
    kwargs['run_baseline_experiment'] = not skip_baseline_experiment
    run(**kwargs)
