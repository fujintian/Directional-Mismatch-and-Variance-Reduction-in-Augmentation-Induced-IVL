# 论文制图入口

这些脚本读取数据和已完成的结果，在给定的输出目录生成图。实验 PDF 的编译由 LaTeX 处理。

| 脚本 | 用途 |
|---|---|
| `plot_paper_revision.py` | 终稿图 9 与 V7 全套图，读取四任务的主比较和方向扫描，以及三种匹配控制。支持 `--paper-data` 指定冻结包的 `evidence/four_experiments`。 |
| `plot_cmnist_predictions_bc.py` | 终稿图 6(b,c)。从 projected 预测 NPZ、raw、配对统计导出三个画图 CSV，再生成 b、c。也可以用 `--from-csv` 从已导出的 CSV 重画。 |
| `plot_data.py` | 终稿图 7、8。分别传入 `controls/erm` 与 `controls/legacy`，输出 `matched_controls.pdf` 和配对种子图。 |
| `audit_panel_alignment.py` | `plot_paper_revision.py` 调用的面板对齐检查，也可单独运行。 |
| `plot_nested.py` | 旧稿的 8 维嵌套方差图，使用 `nested/raw.csv`。 |
| `plot_linear_boundary.py` | 旧稿的粗扫与固定数据细搜对比及区间图。 |
| `plot_linear_switch_intervals.py` | 冻结包里后来采用的线性切换三联图，使用 `evaluations.csv`、`boundary_intervals.csv` 和 `boundary_manifest.json`。 |

图 1–4、图 5 和图 6(a) 的定稿图片随论文保存。图 5 的输入是光学 TXT 和方向扫描端点数据。图 6(a) 是固定测试集的图像拼版。目前收录的绘图程序对图 6 的覆盖范围为 b、c。

在仓库根目录用现有 Python 运行。每个 `--out` 指向所需的独立输出目录。

```powershell
python -m src.figure_plot.plot_paper_revision --results-root results --out repro_outputs/fig9
python -m src.figure_plot.plot_cmnist_predictions_bc --from-csv --source-data results/real/colored_mnist/figure6_bc --out repro_outputs/fig6_bc
python -m src.figure_plot.plot_data --results results/real/colored_mnist/matched_controls/erm --out repro_outputs/fig7
python -m src.figure_plot.plot_data --results results/real/colored_mnist/matched_controls/legacy --out repro_outputs/fig8
python -m src.figure_plot.plot_nested --input results/simulation/linear/nested/raw.csv --out repro_outputs/nested
python -m src.figure_plot.plot_linear_boundary --input-dir results/simulation/linear/boundary --manifest metadata/simulation/linear/boundary_manifest.json --output-dir repro_outputs/boundary_plots
python -m src.figure_plot.plot_linear_switch_intervals --data results/simulation/linear/boundary --manifest metadata/simulation/linear/boundary_manifest.json --output repro_outputs/switch_intervals
```

`plot_paper_revision.py --mode legacy` 指旧的绘图组合，读取 `--results` 下的三组控制与 `nested/raw.csv`。它通过此目录的 `plot_data.py` 与 `plot_nested.py` 绘制，支持独立打包。
