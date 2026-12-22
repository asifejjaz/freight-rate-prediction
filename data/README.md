# Data

The four files here are **empty placeholders**: the assessment data is not published in this repo.
Replace each one with the file of the same name from the assessment before running anything.

| File | Rows | Columns |
|---|---|---|
| `train_test.csv` | 48,000 loads, Jan-Oct 2025 | `load_id, pickup, delivery, pickup_lat, pickup_lon, delivery_lat, delivery_lon, distance, equipment, weight, date, market_index, quote_signal, posted_rate` |
| `validation.csv` | 12,000 loads, Nov-Dec 2025 | the same, without `posted_rate` |
| `validation_predictions_template.csv` | 12,000 | `load_id, predicted_rate` |
| `december_chart_inputs.csv` | 31, one per December day | `pickup, delivery, distance, equipment, weight, date, predicted_rate` (empty) |

Names with hyphens (`train-test.csv`) work too, and so does putting the files in the repo root instead.
If a placeholder is still empty, the scripts stop and say which file to replace.

To keep git from picking up the real files after you copy them in:

```bash
git update-index --skip-worktree data/*.csv
```
