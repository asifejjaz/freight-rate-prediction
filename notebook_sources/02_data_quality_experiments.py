# %% [markdown]
# # 02 - Data-quality experiments: what actually matters?
#
# The EDA found missing weights, negative weights, missing `market_index` and corrupted rates.
# Instead of trusting my intuition I **test every option** with the final model and the same time-based folds.
#
# Protocol: train on the past, validate on the next 2 months, 3 folds, average the metrics. **All** validation rows are
# scored, including the corrupted ones.

# %%
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import train_model as tm

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
train = pd.read_csv(tm.find_file(DATA_DIR, "train_test.csv"), parse_dates=["date"])
X = tm.make_features(train)
rate = train.posted_rate
tm.SEEDS = [1]                       # one seed is enough to compare options, and three times faster

# %% [markdown]
# ## The experiment harness
#
# `rows` limits which rows are scored, so I can look at the affected loads only. That matters: a problem in 0.6% of rows
# can never move the overall average much, even if those rows are badly predicted.

# %%
def evaluate(name, X=X, drop=None, rows=None, model=tm.FreightRateModel):
    """drop: training rows to remove.  rows: validation rows to score (default all)."""
    out = []
    for start, end in tm.CV_FOLDS:
        fit = train.date < start
        val = (train.date >= start) & (train.date < end)
        if drop is not None: fit &= ~drop
        if rows is not None: val &= rows
        pred = model().fit(X[fit], rate[fit]).predict(X[val])
        out.append(tm.metrics(rate[val], pred))
    result = pd.DataFrame(out).mean(); result.name = name
    return result

def compare(options, affected):
    """Score each option on all rows and on the affected rows only."""
    all_rows = pd.DataFrame([evaluate(n, **kw) for n, kw in options.items()])[["MAE", "MedianAPE_%"]]
    only = pd.DataFrame([evaluate(n, rows=affected, **kw) for n, kw in options.items()])[["MedianAPE_%"]]
    return pd.concat({"all rows": all_rows, f"affected rows only": only}, axis=1).round(2)

# %% [markdown]
# ## Experiment A - missing `weight`

# %%
missing_w = train.weight.isna()
compare({
    "A1 drop the rows from training": dict(drop=missing_w),
    "A2 fill with 0 (naive)": dict(X=X.assign(weight=X.weight.fillna(0))),
    "A3 typical weight in stage 1, NaN in the trees (final)": dict(),
}, affected=missing_w)

# %% [markdown]
# **Reading:** on all rows nothing changes, as expected for 0.6% of the data. On the affected loads, throwing the rows away is
# clearly worse (3.1% median error vs 2.2%), because the trees then never learn what to do with a missing weight. Even a naive 0
# is fine here, because the trees learn to correct it. I use the typical weight in the linear stage and leave NaN for LightGBM.
# These loads stay harder to price (2.2% vs 1.4%): the information is gone and no method brings it back.
# This matters a bit more in validation, where 1.4% of weights are missing.

# %% [markdown]
# ## Experiment B - negative `weight`

# %%
negative = train.weight < 0
compare({
    "B1 keep the negative values": dict(X=X.assign(weight=train.weight)),
    "B2 treat as missing": dict(X=X.assign(weight=train.weight.where(train.weight >= 0))),
    "B3 drop the rows from training": dict(drop=negative),
    "B4 abs() (final)": dict(),
}, affected=negative)

# %% [markdown]
# **Reading:** treating negative weights as missing makes those loads clearly worse (2.3% median error vs 1.5%), so the number behind the
# minus sign **is real information**. That supports the sign-error explanation. `abs()` is the best option, though keeping
# the minus sign is almost as good, because the trees can learn it. Dropping the rows costs nothing: once `abs()` is applied
# they look like all the other rows.

# %% [markdown]
# ## Experiment C - missing `market_index`

# %%
missing_mi = train.market_index.isna()
compare({
    "C1 fill with the overall median": dict(X=X.assign(market_index=train.market_index.fillna(train.market_index.median()))),
    "C2 fill with the average of that day (final)": dict(),
}, affected=missing_mi)

# %% [markdown]
# **Reading:** filling with the average **of the same day** makes these loads as accurate as any other load (1.4%). The overall
# median gives 2.5%, because it ignores that the market moves over time. The fill must respect the time structure. It is also free of
# leakage: it uses only `market_index` values of the same day, never a rate.

# %% [markdown]
# ## Experiment D - corrupted rates (1.4%)
#
# These are bad **labels**, so the question is how to train with them. I compare: ignore the problem, or remove them
# during training. `OUTLIER_LIMIT` is the cut-off, in log units, between the two.

# %%
def with_limit(limit):
    def f(X_, rate_):
        tm.OUTLIER_LIMIT = limit
        try: return tm.FreightRateModel().fit(X_, rate_)
        finally: tm.OUTLIER_LIMIT = 0.3
    return type("M", (), {"fit": staticmethod(f)})

results_d = pd.DataFrame([
    evaluate("D1 keep them (limit = infinity)", model=with_limit(np.inf)),
    evaluate("D2 remove beyond 0.2", model=with_limit(0.2)),
    evaluate("D3 remove beyond 0.3 (final)", model=with_limit(0.3)),
    evaluate("D4 remove beyond 0.5", model=with_limit(0.5)),
])
results_d[["MAE", "RMSE", "MAPE_%", "MedianAPE_%"]].round(2)

# %% [markdown]
# ### The mistake to avoid: cleaning the scoring data too

# %%
corrupted = ~tm.FreightRateModel().fit(X, rate).kept_rows
print("corrupted loads:", corrupted.sum())
pd.DataFrame([evaluate("scored on ALL rows (what I report)"),
              evaluate("scored on clean rows only", rows=~corrupted)])[["MAE", "RMSE", "MAPE_%", "MedianAPE_%"]].round(2)

# %% [markdown]
# **Reading:**
# - Training on the corrupted rates costs 14% in MAE (103.8 vs 91.4). This is the data problem that matters most.
# - The cut-off makes **no difference at all** between 0.2 and 0.5, because no load lies in between (the gap seen in the EDA).
#   That is good evidence that these are corrupted values and not just expensive or cheap loads.
# - Scored on clean rows only, MAE would be $37 instead of $91, with the same model. So **more than half of the reported MAE comes from
#   1.4% of the loads, which nobody can predict**. I report the number on all rows, and add the median error (1.4%), which is not
#   affected.
#
# ## Summary
#
# | Problem | Best treatment | Effect on the affected loads (median error) |
# |---|---|---|
# | Missing weight | Typical weight in stage 1, NaN in the trees | 2.2% (dropping rows: 3.1%) |
# | Negative weight | `abs()` | 1.5% (as missing: 2.3%) |
# | Missing market_index | Average of the same day | 1.4% (overall median: 2.5%) |
# | Corrupted rates | Out of training, kept in scoring | overall MAE 91 (kept in training: 104) |
#
# **Lesson:** an overall average hides small data problems. Scoring the affected rows separately shows which treatment works.
