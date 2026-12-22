# Notebooks

| Notebook | What it shows |
|---|---|
| `01_eda` | Exploration from scratch: corrupted rates, what moves prices over time, the `quote_signal` trap |
| `02_data_quality_experiments` | Missing weights, negative weights, missing market_index, corrupted rates: each option tested |
| `03_split_strategy_experiments` | Random vs time-based validation, what each one hides, unseen cities |
| `04_model_experiments` | Baselines, tree models, the two-stage model, ablation, test of the quarter-end ramp, tuning |
| `05_final_model_and_predictions` | Train, save, load, predict, December chart, why the December line moves |
| `06_business_analysis` | Pricing, regions, timing, quote accuracy, price bands, Nov-Dec outlook |

They are saved with their outputs. To run them again, put the data files in `../data/` (see `../data/README.md`)
and start `jupyter lab` in this folder. They import `train_model.py` from the repo root, read `../data/`
and write to `../outputs/`. Set `DATA_DIR` or `OUTPUT_DIR` to use other folders.
`04_model_experiments` is the slow one (several minutes).

If LightGBM crashes with an "access violation" in Jupyter on Windows, run `python -m pip install --upgrade pyzmq` and restart Jupyter.

The notebooks are generated from `notebook_sources/*.py` by `python build_notebooks.py --execute`.
