# %% [markdown]
# # 05 - Final model: train, save, load, predict
#
# 1. Train the final model on all of Jan-Oct and **save** it.
# 2. **Load** it, as a deployed service would, and predict the 12,000 validation loads.
# 3. Fill the December chart file and run the official scorer.

# %%
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import joblib
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import train_model as tm
import score                                           # the official scorer; it switches matplotlib to file-only mode...
get_ipython().run_line_magic("matplotlib", "inline")   # ...so switch back to showing charts in the notebook

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))
OUT = Path(os.environ.get("OUTPUT_DIR", ROOT / "outputs")); OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False})

# %% [markdown]
# ## 1. Train and save

# %%
train = pd.read_csv(tm.find_file(DATA_DIR, "train_test.csv"), parse_dates=["date"])
model = tm.FreightRateModel().fit(tm.make_features(train), train.posted_rate)
joblib.dump(model, OUT / "freight_model.joblib")
print("trained on", model.kept_rows.sum(), "loads; left out", (~model.kept_rows).sum(), "corrupted rates")

effects = (np.exp(model.coef["years":]) - 1) * 100
print("\nTime effects the model learned, in %:")
print(f"  yearly trend                  {effects['years']:+.1f}")
print(f"  market_index up by 0.1        {(np.exp(model.coef['market_index'] * 0.1) - 1) * 100:+.1f}")
for name, extra in (("Dry Van", 0), ("Flatbed", model.coef["quarter_end x flatbed"]), ("Reefer", model.coef["quarter_end x reefer"])):
    print(f"  last day of a quarter, {name:8s}{(np.exp(model.coef['quarter_end'] + extra) - 1) * 100:+.1f}")

# %% [markdown]
# ## 2. Load and predict (all a service would need)

# %%
model = joblib.load(OUT / "freight_model.joblib")
valid = pd.read_csv(tm.find_file(DATA_DIR, "validation.csv"), parse_dates=["date"])
valid["predicted_rate"] = model.predict(tm.make_features(valid)).round(2)
valid[["load_id", "pickup", "delivery", "distance", "equipment", "date", "predicted_rate"]].head()

# %% [markdown]
# ## 3. Sanity checks
#
# There are no labels for Nov-Dec, so I check that the predictions continue the story of the training data.

# %%
print("missing:", valid.predicted_rate.isna().sum(), "| not positive:", (valid.predicted_rate <= 0).sum())
clean = train[model.kept_rows]
monthly = pd.concat([
    (clean.posted_rate / clean.distance).groupby([clean.date.dt.to_period("M"), clean.equipment]).median().unstack(),
    (valid.predicted_rate / valid.distance).groupby([valid.date.dt.to_period("M"), valid.equipment]).median().unstack()])
monthly.plot(marker="o", title="median $/mile by month: actual until October, then predicted")
plt.axvspan(pd.Period("2025-10", "M").ordinal + 0.5, pd.Period("2025-12", "M").ordinal + 0.3, color="orange", alpha=0.15)
monthly.round(3)

# %% [markdown]
# The lines continue naturally: November sits near October, and December rises like the earlier quarter-end months (March, June, September),
# with Flatbed rising the most.

# %% [markdown]
# ## 4. Fill the template

# %%
template = pd.read_csv(tm.find_file(DATA_DIR, "validation_predictions_template.csv"))
submission = template[["load_id"]].merge(valid[["load_id", "predicted_rate"]], on="load_id", how="left")
assert len(submission) == len(template) and submission.predicted_rate.notna().all()
submission.to_csv(OUT / "validation_predictions.csv", index=False)
submission.head()

# %% [markdown]
# ## 5. December chart: same model, fixed route, only the date changes
#
# The file has no coordinates and no `market_index`. Coordinates come from the city names, `market_index` from the average of the validation
# loads on the same day.

# %%
dec = pd.read_csv(tm.find_file(DATA_DIR, "december_chart_inputs.csv"))
dec_full = tm.december_inputs(dec, train, valid)
X_dec = tm.make_features(dec_full)
dec["predicted_rate"] = model.predict(X_dec).round(2)
dec.to_csv(OUT / "december_chart_inputs.csv", index=False)

score.validate_predictions(pd.read_csv(OUT / "validation_predictions.csv"))
december = score.validate_december(pd.read_csv(OUT / "december_chart_inputs.csv"))
score.save_december_chart(december, OUT / "candidate_december.png")
print("official scorer checks passed")
from IPython.display import Image
Image(filename=str(OUT / "candidate_december.png"))

# %% [markdown]
# ## 6. Why does the December line look like this?
#
# I switch the time effects on one after another.

# %%
frozen = X_dec.assign(years=X_dec.years.iloc[0], market_index=X_dec.market_index.mean(), quarter_end=0.0)
steps = {
    "nothing changes": frozen,
    "+ yearly trend": frozen.assign(years=X_dec.years),
    "+ quarter-end ramp": frozen.assign(years=X_dec.years, quarter_end=X_dec.quarter_end),
    "+ market index (final)": X_dec,
}
lines = pd.DataFrame({name: model.predict(X_) for name, X_ in steps.items()}, index=dec_full.date)
lines.plot(style=["k:", "--", "--", "-"], title="December prediction, one effect at a time"); plt.ylabel("$")
pd.DataFrame({"Dec 1": lines.iloc[0], "Dec 31": lines.iloc[-1], "min": lines.min(), "max": lines.max()}).round(0)

# %% [markdown]
# - **Quarter-end ramp:** the largest part of the climb, about $20 over the month. It is based on March, June and September.
# - **Yearly trend:** about $5 over the month.
# - **Market index:** the weekly wave, about $10 up and down.
#
# The same load costs $826 on Dec 1 and $873 on Dec 31. What this chart cannot show is a holiday effect: the data contains no December, so if Christmas
# week behaves differently, the model does not know.
#
# `python train_model.py` produces exactly the same two files in one command.
