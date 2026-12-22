# Freight Rate Prediction

Predict the posted rate of 12,000 loads in Nov-Dec 2025 from 48,000 labeled loads in Jan-Oct 2025.

**Result:** on future months the model has not seen, the typical (median) error is **1.4%** and the MAE is **$91**,
compared with $249 for a flat price per mile.

## Submission files

| File | What it is |
|---|---|
| [`outputs/validation_predictions.csv`](outputs/validation_predictions.csv) | `load_id,predicted_rate` for the 12,000 validation loads |
| [`outputs/december_chart_inputs.csv`](outputs/december_chart_inputs.csv) | the 31 December rows with `predicted_rate` filled in |
| [`outputs/candidate_december.png`](outputs/candidate_december.png) | the December chart made by `score.py` |
| [`outputs/cv_results.csv`](outputs/cv_results.csv) | results of the time-based validation |
| [`report/Freight_Rate_Report.pdf`](report/Freight_Rate_Report.pdf) | the report: split and validation approach, findings, December chart (also as `.docx`) |

## Run

Python 3.10 or newer.

1. Replace the four empty placeholder files in `data/` with the assessment's CSV files (see [`data/README.md`](data/README.md)).
2. Run:

```bash
python -m pip install -r requirements.txt
python train_model.py
python score.py --predictions outputs/validation_predictions.csv --december-predictions outputs/december_chart_inputs.csv --output-dir outputs
python make_report.py --results-dir outputs --chart outputs/candidate_december.png --output report/Freight_Rate_Report.docx
```

`train_model.py` takes about one minute. It reads `data/` and writes to `outputs/`:

- `validation_predictions.csv`: `load_id,predicted_rate`, 12,000 rows
- `december_chart_inputs.csv`: the 31 December rows with `predicted_rate` filled in
- `cv_results.csv`: the validation results, used by the report

`score.py` is the assessment's scorer, unchanged. It checks both files and draws `candidate_december.png`.
The results are the same on every run (fixed seeds, one LightGBM thread).

## What the data shows

- **Validation is the future.** So I always train on the past and test on the next two months.
- **Three things move prices over time:** a yearly trend (about +7%), the market index, and a **quarter-end ramp**. Prices climb
  through March, June and September (Flatbed +8%, Reefer +5%, Dry Van +2.4% on the last day), then drop back. December is a quarter-end month too.
- **`quote_signal` is a trap.** It follows price per mile almost perfectly, but the direction flips between months, and in
  Nov-Dec it is unrelated to the load. I leave it out.
- **1.4% of the rates are corrupted** (below about 0.5x or above 2x the normal price, nothing in between). I leave them out of training and keep them
  in the scoring.
- Smaller issues: negative weights (`abs`), missing weights, missing `market_index` (average of the day), and 8 cities that are not in training
  (coordinates instead of names).

## Model

Two stages, both on `log(posted_rate)`:

1. **Linear regression** for distance, equipment, weight and all time effects. Trees cannot continue a trend past the last date they saw; a linear model can.
2. **LightGBM** (average of 3 seeds) on what stage 1 leaves over, with route features only. It learns regional price differences.

## Results (average of three time-based folds)

| Model | MAE | Median error | MAE on Sep-Oct |
|---|---|---|---|
| Flat $/mile | $249 | 8.0% | $257 |
| LightGBM with all features (first attempt) | $120 | 2.5% | $141 |
| **Two-stage model (final)** | **$91** | **1.4%** | **$90** |

More than half of the remaining MAE comes from the corrupted rates. Without them it is about $37.

## Notebooks

The notebooks in [`notebooks/`](notebooks) are saved with their outputs, so they can be read on GitHub without running anything.

| Notebook | What it shows |
|---|---|
| `01_eda` | Exploration from scratch and the pitfalls in the data |
| `02_data_quality_experiments` | Every option for missing, negative and corrupted values, tested |
| `03_split_strategy_experiments` | Random vs time-based validation, the `quote_signal` trap, unseen cities |
| `04_model_experiments` | From baselines to the final model, and a test of the quarter-end ramp |
| `05_final_model_and_predictions` | Train, save, load, predict, December chart |
| `06_business_analysis` | Pricing, regions, timing, price bands, Nov-Dec outlook |

They are generated from `notebook_sources/*.py` with `python build_notebooks.py --execute`.

## Files

| File | What it does |
|---|---|
| `train_model.py` | features, the two-stage model, time-based cross-validation, predictions |
| `score.py` | the assessment's scorer (unchanged) |
| `make_report.py` | builds the Word report from the results |
| `build_notebooks.py` | turns `notebook_sources/*.py` into the notebooks and runs them |

## Limits

The data contains no December, so the December ramp is based on three earlier quarter ends, and holiday effects are unknown.
