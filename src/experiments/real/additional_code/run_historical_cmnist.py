"""Run the historical Colored MNIST protocol with its original model code."""
import argparse
import csv
from math import isclose
from pathlib import Path
import runpy
import shutil
import sys
from tempfile import TemporaryDirectory

import yaml


ROOT = Path(__file__).resolve().parents[4]
HISTORICAL = Path(__file__).with_name("historical_cmnist")
OVERLAY = {
    "iv.py": "src/regressors/iv.py",
    "ivl.py": "src/regressors/ivl.py",
    "augmentor.py": "src/data_augmentors/real/cmnist.py",
}


def metrics(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle)
                if row["method"] == "DA+IVL-Fixed" and row["seed"] == "42"]
    if len(rows) != 1:
        raise ValueError(f"Expected one DA+IVL-Fixed row at seed 42 in {path}")
    return tuple(float(rows[0][key]) for key in ("ncer", "int_accuracy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--check", action="store_true",
                        help="Run the original seed-42 DA+IVL-Fixed fit and compare against the archived row.")
    args = parser.parse_args()
    output = (args.output_dir or Path("repro_outputs") /
              ("check_historical_cmnist" if args.check else "historical_cmnist")).resolve()
    if output.is_relative_to(ROOT / "results"):
        parser.error("Choose a run output outside the paper CSV archive.")
    config = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    run = config["colored_mnist"]
    config = {"colored_mnist": run, "hyperparameters": config["hyperparameters"]}
    run["output_dir"] = str(output)
    if args.check:
        run.update(seed=42, num_seeds=1, methods=["DA+IVL-Fixed"], run_direction_sweep=False)

    with TemporaryDirectory(prefix="historical_cmnist_") as directory:
        staged = Path(directory)
        shutil.copytree(ROOT / "src", staged / "src", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for name, path in OVERLAY.items():
            shutil.copyfile(HISTORICAL / name, staged / path)
        staged_config = staged / "config.yaml"
        staged_config.write_text(yaml.safe_dump(config), encoding="utf-8")
        sys.path.insert(0, str(staged))
        sys.argv = ["src.main", "--config", str(staged_config)]
        runpy.run_module("src.main", run_name="__main__")

    if args.check:
        archived = metrics(ROOT / "results/real/colored_mnist/main/raw.csv")
        rerun = metrics(output / "main/raw.csv")
        if not all(isclose(a, b, rel_tol=0, abs_tol=1e-4) for a, b in zip(archived, rerun)):
            raise ValueError(f"Historical check differs: archived={archived}, rerun={rerun}")
        print(f"Historical check passed: nCER={rerun[0]:.16f}, accuracy={rerun[1]:.4f}")


if __name__ == "__main__":
    main()
