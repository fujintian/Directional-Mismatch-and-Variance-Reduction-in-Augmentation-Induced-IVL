# Directional Mismatch and Variance Reduction in Augmentation-Induced IVL

This repository contains the Linear SEM, Optical Device, Colored MNIST, and IHDP-derived experiments. The archived paper CSVs are in `results/`. The original run settings and provenance are in `metadata/`. Experiment commands below write new outputs to `repro_outputs/`.

## Environment and inputs

Run from the repository root. The dependency file pins the Windows reproduction environment (Python 3.12, PyTorch 2.7.1 and torchvision 0.22.1 with CUDA 12.8 wheels).

```powershell
py -3.12 -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements.txt
```

| Experiment | Input files |
| --- | --- |
| Linear SEM | Simulated from the seeds in [configs/linear.yaml](configs/linear.yaml). The fixed-data boundary search also reads the archived direction scan and its run manifest. |
| Optical Device | Dominik Janzing's optical-device recordings in [data/optical_device](data/optical_device). The loader assigns dataset IDs by sorted filename, matching the archived Windows ordering. |
| Colored MNIST | Standard MNIST files in `data/mnist/MNIST/raw/`. Torchvision can download MNIST when needed. |
| IHDP-derived | `data/ihdp/ihdp_npci_1-100.train.npz` and `data/ihdp/ihdp_npci_1-100.test.npz`. File hashes are recorded in the [IHDP manifest](metadata/real/ihdp/manifest.json). |

## Quick checks

```powershell
& $py -m src.experiments.simulation.additional_code.run_linear_boundary --check
& $py -m src.experiments.real.additional_code.run_historical_cmnist --check
& $py .\run_paper_revision.py --stage controls --smoke --objectives projected --out repro_outputs/check_controls
```

The boundary check compares four zero-angle nCER values against the archived scan. The historical Colored MNIST check reruns the seed-42 DA+IVL-Fixed fit under the original code and compares it with the stored nCER and accuracy. In the verified environment these were 0.2965672481710748 and 0.7813. The matched-control smoke run uses a small training subset and writes its own CSVs.

## Rerun the experiments

```powershell
& $py -m src.main --config configs/linear.yaml
& $py -m src.main --config configs/optical_device.yaml
& $py -m src.experiments.real.ihdp --main_replications 100 --direction_replications 100 --output_dir repro_outputs/ihdp
& $py -m src.experiments.real.additional_code.run_historical_cmnist --output-dir repro_outputs/historical_cmnist
& $py .\run_paper_revision.py --stage controls --out repro_outputs/matched_controls
& $py -m src.experiments.simulation.additional_code.run_linear_boundary --output-dir repro_outputs/linear_boundary
```

- The historical Colored MNIST launcher uses the archived augmentor and IV/IVL implementations in a temporary source tree. Its ten-seed settings and direction scan come from [config.yaml](config.yaml).
- The matched controls use the current training code and run three objectives, projected, legacy, and ERM, under the matched augmentation protocol. Each objective uses seeds 42–51, 5,000 training samples, 40 epochs, and budgets 1, 2, 5, and 10.
- The boundary-search output `boundary_intervals.csv` supplies the numerical crossing intervals for Table III. `evaluations.csv` contains the measured grid points and refinements.
- To rerun the eight-dimensional nested variance diagnostic, use `& $py .\run_paper_revision.py --stage nested --out repro_outputs/nested`.

## Rebuild paper plots

The [plotting guide](src/figure_plot/README.md) lists commands for Figure 6(b,c), Figures 7–9, and the linear boundary plots. The archived prediction file `data/figure_inputs/colored_mnist/predictions_42_beta.npz` also lets the Figure 6(b,c) script regenerate its three plotting CSVs. Figures 1–5 and Figure 6(a) are supplied by the manuscript workflow. Their original drawing scripts are outside this repository.

Verification in the existing Windows environment covered the four experiment entry points on small or representative runs, the historical seed-42 row, the boundary anchor check, and regeneration of plots from packaged inputs. Full-budget runs and installation in a fresh environment remain separate verification steps.

The code license and original copyright notice are in [LICENSE](LICENSE).
