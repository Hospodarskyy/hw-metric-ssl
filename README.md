# Open-set bird retrieval: SSL pretraining and metric learning

Homework on CUB-200-2011. A ResNet-18 is adapted to bird photos without labels (SimCLR, VICReg), then trained with labels (Multi-Similarity, ArcFace), and tested on 100 species it never saw.

## Files

| Path | Content |
| --- | --- |
| `report_Hospodarskyy.pdf` | Technical report |
| `ucu-cv-selfsup-batchnorm-fix.ipynb` | Main notebook with all final experiments (E0-E5 and the bonus) |
| `retrieval_eval.py` | Evaluation code and splits from the assignment, not changed |
| `run/results.json` | Scores and settings of every run |
| `run/logs/` | Training logs, one CSV per run |
| `run/checkpoints/` | Model weights in the starter format |
| `run/compute_log.csv` | GPU type, minutes and purpose of every run |
| `run/hyperparameters.csv` | Hyperparameters of every run |
| `run/figures/` | Figures from the main notebook |
| `diagnostics/first_run.ipynb` | First version of the experiments, before the SSL fix |
| `diagnostics/ssl_diagnostics_1.ipynb`, `_2`, `_3` | Three tests that explain why the first SSL version failed (report, Section 4.3) |

A run has the same name everywhere: `run/checkpoints/<name>.pt`, `run/logs/<name>.csv` and the rows with this name in `results.json`. Names with `fixed` belong to the final SSL version. Names without it are the first version or do not use SSL.

## Reproduce the main table

No training is needed.

1. Open `ucu-cv-selfsup-batchnorm-fix.ipynb` from the root of this repository, so that the `run/` folder is next to it.
2. Run sections 0, 1 and 2. They install `faiss-cpu` and `kornia` and download CUB-200-2011 (about 1.1 GB) if it is missing.
3. Skip to the cell under **Reproduce from checkpoints** and run it.

The cell loads every checkpoint behind the main table, scores it on the test species and prints the difference from `results.json`. The difference should be close to 0. Values averaged over seeds are in `run/main_table.csv`.

On Kaggle, attach the `run/` folder as a dataset. The path must end with `run/results.json`, then the notebook finds it by itself.

A GPU is recommended. The original runs used Tesla T4.

## Notes

- Checkpoints of the short hyperparameter search runs (`search_*`) are not included because of their size. Their scores and logs are in `run/`.
- All choices were made on validation species 80-99. Test species 100-199 were used only for final scores.
