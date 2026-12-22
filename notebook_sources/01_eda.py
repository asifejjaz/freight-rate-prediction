# %% [markdown]
# # 01 - Exploratory data analysis (from scratch)
#
# **Goal:** understand the data before modelling. For every finding I note what it means for the model.
#
# The task: predict `posted_rate` for 12,000 loads in `validation.csv` (Nov-Dec 2025),
# using 48,000 labeled loads in `train_test.csv` (Jan-Oct 2025).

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
plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False})

train = pd.read_csv(tm.find_file(DATA_DIR, "train_test.csv"), parse_dates=["date"])
valid = pd.read_csv(tm.find_file(DATA_DIR, "validation.csv"), parse_dates=["date"])
train.head()

# %% [markdown]
# ## 1. Shape, types, missing values

# %%
print("train", train.shape, "| validation", valid.shape)
print("Columns only in train:", set(train.columns) - set(valid.columns))
print("Duplicate load_id:", train.load_id.duplicated().sum(), valid.load_id.duplicated().sum(),
      "| duplicate rows ignoring id:", train.duplicated(subset=[c for c in train.columns if c != "load_id"]).sum())
pd.DataFrame({
    "dtype": train.dtypes.astype(str),
    "missing_train_%": (train.isna().mean() * 100).round(2),
    "missing_valid_%": (valid.isna().mean() * 100).reindex(train.columns).round(2),
    "unique_train": train.nunique(),
})

# %%
train.describe().T.round(2)

# %% [markdown]
# **Finding 1:** only `weight` and `market_index` have missing values. The share is small, but it **doubles or more in
# validation** (weight 0.6% to 1.4%, market_index 0.8% to 2.1%), so the model must handle gaps at prediction time.
# No duplicates.
#
# **Finding 2:** `weight` has a **negative minimum** (-47,500). A truck cannot carry a negative weight.

# %%
for name, df in (("train", train), ("validation", valid)):
    print(f"{name}: {(df.weight < 0).sum()} negative weights ({(df.weight < 0).mean():.1%}), max {df.weight.max()}, min {df.weight.min()}")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.5))
train.weight.hist(bins=80, ax=ax[0]); ax[0].set_title("weight as given (note the negative tail)")
train.weight.abs().hist(bins=80, ax=ax[1]); ax[1].set_title("abs(weight)")
plt.tight_layout()

# %% [markdown]
# The negative values mirror the positive ones and share the same 47,500 cap, so they look like **sign errors**.
# Working assumption: `abs(weight)`. Notebook 02 tests it.

# %% [markdown]
# ## 2. Time structure: train is the past, validation is the future

# %%
print("train :", train.date.min().date(), "->", train.date.max().date())
print("valid :", valid.date.min().date(), "->", valid.date.max().date())
both = pd.concat([train.assign(set="train"), valid.assign(set="valid")])
both.groupby([both.date.dt.to_period("M"), "set"]).size().unstack().plot.bar(stacked=True, title="Loads per month")
plt.xticks(rotation=0);

# %% [markdown]
# **Finding 3:** validation starts exactly where training stops. This is **forecasting**, so I validate on time-based
# splits (notebook 03), and I need to know what moves prices over time, because that is what must carry into Nov-Dec.

# %% [markdown]
# ## 3. Distance, equipment and weight

# %%
train["rate_per_mile"] = train.posted_rate / train.distance
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
train.posted_rate.hist(bins=100, ax=ax[0]); ax[0].set_title("posted_rate (right-skewed)")
ax[1].scatter(train.distance, train.rate_per_mile.clip(upper=8), s=2, alpha=0.15)
ax[1].set(xlabel="distance", title="rate per mile vs distance")
ax[2].scatter(np.log(train.distance), np.log(train.posted_rate), s=2, alpha=0.15)
ax[2].set(xlabel="log distance", title="log rate vs log distance: almost a straight line")
plt.tight_layout()
print("correlation(distance, rate):", round(train.distance.corr(train.posted_rate), 3))
bands = pd.cut(train.distance, [0, 200, 400, 700, 1000, 1500, 2000, 4000])
train.pivot_table(index=bands, columns="equipment", values="rate_per_mile", aggfunc="median", observed=True).round(2)

# %% [markdown]
# **Finding 4:** distance explains most of the rate (correlation 0.91). Rate per mile falls as distance grows, and Reefer
# and Flatbed cost more than Dry Van. On log scales the relation is almost a straight line, so I model `log(rate)`:
# errors become percentages, and predictions can never be negative.

# %% [markdown]
# ## 4. Corrupted rates
#
# I fit a simple price model (distance, equipment, weight) and look at how far each load sits from it.

# %%
def simple_fit(df):
    """Leftover log rate after distance, equipment and weight. 0.05 means about 5% above the normal price."""
    L = np.log(df.distance)
    w = df.weight.abs().fillna(df.weight.abs().median()) / 10_000
    Z = np.c_[np.ones(len(df)), L, L**2, L**3, df.equipment == "Flatbed", df.equipment == "Reefer", w, w**2].astype(float)
    y = np.log(df.posted_rate)
    keep = np.ones(len(df), bool)
    for _ in range(3):                                   # refit without the extreme rows
        beta = np.linalg.lstsq(Z[keep], y[keep], rcond=None)[0]
        keep = ((y - Z @ beta).abs() < 0.4).values
    return y - Z @ beta

train["leftover"] = simple_fit(train)
ratio = np.exp(train.leftover)                           # actual rate / normal rate
print(pd.cut(ratio, [0, 0.3, 0.5, 0.75, 0.9, 1.1, 1.33, 1.9, 3, 30]).value_counts(sort=False))
plt.hist(np.log2(ratio), bins=200, log=True)
plt.title("actual rate / normal rate (log2 scale): two separate islands, not a long tail");

# %%
bad = train.leftover.abs() > 0.4
print(f"corrupted rates: {bad.sum()} ({bad.mean():.1%}); too high {(train.leftover > 0.4).sum()}, too low {(train.leftover < -0.4).sum()}")
print("share by equipment:", train.groupby("equipment").apply(lambda d: bad[d.index].mean()).round(3).to_dict())
print("share by month    :", bad.groupby(train.date.dt.month).mean().round(3).to_dict())
train[bad].sort_values("leftover")[["pickup", "delivery", "distance", "equipment", "posted_rate", "rate_per_mile"]].iloc[[0, 1, 2, -3, -2, -1]]

# %% [markdown]
# **Finding 5:** 677 loads (1.4%) have a rate that is either **less than about half or about double and more** of the normal price, with
# **nothing in between**. A real market would give a smooth tail. Two separate islands mean corrupted labels.
# They are spread evenly over months and equipment, so nothing predicts them. I leave them out of *training* but
# always keep them in the *scoring*, because I cannot know whether the hidden test labels contain them.

# %% [markdown]
# ## 5. What moves prices over time?
#
# With route, equipment and weight removed, the median leftover per day is the **daily price level**.

# %%
clean = train[~bad].copy()
daily = clean.groupby("date").agg(price_level=("leftover", "median"), market_index=("market_index", "mean"),
                                  quote_signal=("quote_signal", "mean"))
daily["years"] = (daily.index - pd.Timestamp("2025-01-01")).days / 365

def regress(columns):
    Z = np.column_stack([np.ones(len(daily))] + [daily[c] for c in columns])
    beta = np.linalg.lstsq(Z, daily.price_level, rcond=None)[0]
    left = daily.price_level - Z @ beta
    return dict(zip(columns, beta[1:].round(3))), 1 - left.var() / daily.price_level.var(), left

for cols in (["market_index"], ["years"], ["market_index", "years"]):
    beta, r2, left = regress(cols)
    print(f"{str(cols):28s} explains {r2:.0%} of the daily price level   coefficients {beta}")
daily["unexplained"] = left

fig, ax = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
daily.price_level.plot(ax=ax[0], title="daily price level (0.05 = 5% above average)")
daily.market_index.plot(ax=ax[1], title="daily average market_index")
daily.unexplained.plot(ax=ax[2], title="what market_index and a yearly trend do not explain", color="#C0392B")
for a in ax:
    for m in (3, 6, 9): a.axvspan(pd.Timestamp(2025, m, 1), pd.Timestamp(2025, m, 1) + pd.offsets.MonthEnd(), color="orange", alpha=0.15)
plt.tight_layout()

# %% [markdown]
# **Finding 6 (the most useful one):** three separate things move prices.
# 1. **Market index:** prices rise and fall with it, including its weekly rhythm.
# 2. **A steady upward trend.** This is why September-October prices are higher than the low market index suggests.
#    The market index alone explains only about half of the movement; adding the trend takes it to about 85%.
# 3. **A quarter-end ramp** (bottom chart, orange months): prices climb through **March, June and September**, then drop
#    back on the first day of the next month. **December is also a quarter-end month**, so the forecast needs this.

# %%
# per load: its leftover, minus what market_index and the trend explain on that day
clean["unexplained"] = clean.leftover - clean.date.map(daily.price_level - daily.unexplained)
base = clean[~clean.date.dt.month.isin([3, 6, 9])].groupby("equipment").unexplained.median()
ramp = clean[clean.date.dt.month.isin([3, 6, 9])].copy()
ramp["day_of_month"] = pd.cut(ramp.date.dt.day, [0, 5, 10, 15, 20, 25, 31], labels=["1-5", "6-10", "11-15", "16-20", "21-25", "26-31"])
table = (ramp.pivot_table(index="day_of_month", columns="equipment", values="unexplained", aggfunc="median", observed=True) - base) * 100
table.plot(marker="o", title="quarter-end ramp by equipment (% above a normal month)"); plt.ylabel("%")
table.round(1)

# %% [markdown]
# **Finding 7:** the ramp differs by equipment. In the last days of the quarter Flatbed is about 7% above normal, Reefer about 5% and
# Dry Van about 2.5%. So the model needs **ramp x equipment**, not one shared ramp.

# %% [markdown]
# ## 6. `quote_signal`: a feature that looks great and is a trap

# %%
def rank_corr(df, a, b):
    return df[a].corr(df[b], method="spearman")

valid["rate_per_mile"] = np.nan
rows = []
for name, df in (("train", clean), ("validation", valid)):
    for month, d in df.groupby(df.date.dt.to_period("M")):
        rows.append({"month": str(month), "set": name, "with rate per mile": rank_corr(d, "quote_signal", "rate_per_mile"),
                     "with distance": rank_corr(d, "quote_signal", "distance")})
signal = pd.DataFrame(rows).set_index("month")
signal[["with rate per mile", "with distance"]].plot.bar(figsize=(11, 4), title="rank correlation of quote_signal, month by month")
plt.axhline(0, color="k", lw=0.6); plt.xticks(rotation=0)
signal.round(2)

# %% [markdown]
# **Finding 8 (the trap):** inside a month `quote_signal` tracks rate per mile almost perfectly (+/-0.99, close to a copy of the answer), so any model will love it. But
# the **direction flips**: positive in Jan-Mar, June and September, negative in April, May, July and October, and gone in August.
# There is no label in Nov-Dec, but I can still check: `quote_signal` always tracks distance too when it is "on", and in
# **November and December that link is zero**, exactly like August. So in the period I must predict it is pure noise.
# A model that learned to trust it will be pushed around by random numbers. **I leave it out.** Notebooks 03 and 04 test this decision.

# %% [markdown]
# ## 7. Regional prices

# %%
simple_time = clean.leftover - clean.date.map(daily.price_level)
region = simple_time.groupby(clean.pickup).mean().to_frame("outbound_%").mul(100)
region["inbound_%"] = simple_time.groupby(clean.delivery).mean() * 100
region[["lat", "lon"]] = clean.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
print("cheapest and most expensive cities, % vs an average city"); print(region.sort_values("outbound_%").iloc[[0, 1, 2, 3, -4, -3, -2, -1]].round(1))
print("correlation outbound vs inbound:", round(region["outbound_%"].corr(region["inbound_%"]), 2))
sc = plt.scatter(region.lon, region.lat, c=region["outbound_%"], cmap="RdBu_r", s=90); plt.colorbar(sc, label="% vs average")
plt.title("price level by city: high around Texas and Oklahoma, low in the north-east");

# %% [markdown]
# **Finding 9:** there is a smooth regional pattern of about +/-3%. It is a pattern on the map, not a list of special cities, so
# **coordinates** can capture it, and that also works for cities the model has never seen.

# %% [markdown]
# ## 8. Does validation look like training?

# %%
new = sorted((set(valid.pickup) | set(valid.delivery)) - set(train.pickup) - set(train.delivery))
touch = valid.pickup.isin(new) | valid.delivery.isin(new)
print(f"cities only in validation: {new}\nloads touching them: {touch.sum()} ({touch.mean():.0%})")
detour = train.distance / tm.haversine_miles(train.pickup_lat, train.pickup_lon, train.delivery_lat, train.delivery_lon)
print("road distance / straight line:", detour.describe()[["min", "50%", "max"]].round(2).to_dict())
pd.DataFrame({"train": train[["distance", "weight", "market_index", "quote_signal"]].mean(),
              "validation": valid[["distance", "weight", "market_index", "quote_signal"]].mean()}).round(3)

# %% [markdown]
# **Finding 10:** 8 cities (12% of validation loads) never appear in training, so city names cannot be used as features. The market index is
# lower in validation (0.93 vs 1.08) but inside the training range. Road distance is never below the straight line, so it is trusted.
#
# ## Summary
#
# | # | Pitfall | Decision | Tested in |
# |---|---|---|---|
# | 1 | Validation is in the future | Time-based validation | 03 |
# | 2 | `quote_signal` flips direction and is noise in Nov-Dec | Leave it out | 03, 04 |
# | 3 | Prices have a trend, and tree models cannot extend a trend | Linear stage for time effects | 04 |
# | 4 | Quarter-end ramp, different per equipment, and December is a quarter end | `quarter_end` x equipment features | 04 |
# | 5 | 1.4% corrupted rates | Out of training, kept in scoring | 02 |
# | 6 | Missing and negative weights, missing market_index | Median / `abs` / daily average | 02 |
# | 7 | 8 unseen cities | Coordinates, not names | 03 |
# | 8 | The December file has no coordinates or market_index | Look up the city; use the validation daily average | 05 |
