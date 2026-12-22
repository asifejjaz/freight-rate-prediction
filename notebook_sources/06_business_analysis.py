# %% [markdown]
# # 06 - Business analysis
#
# What a freight broker or carrier can do with this model:
#
# 1. What drives the price per mile?
# 2. Which regions are expensive?
# 3. When do prices rise? (market, trend, quarter end)
# 4. How far can we trust a quote? (error by segment, price bands)
# 5. What to expect in Nov-Dec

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
X, Xv = tm.make_features(train), tm.make_features(valid)
model = tm.FreightRateModel().fit(X, train.posted_rate)
train["rate_per_mile"] = train.posted_rate / train.distance
valid["predicted_rate"] = model.predict(Xv)
valid["rate_per_mile"] = valid.predicted_rate / valid.distance
BANDS = [0, 200, 400, 700, 1000, 1500, 2000, 4000]
train["band"] = pd.cut(train.distance, BANDS)

# %% [markdown]
# ## 1. What drives the price per mile?

# %%
table = train.pivot_table(index="band", columns="equipment", values="rate_per_mile", aggfunc="median", observed=True)
table.plot.bar(title="median $/mile by distance and equipment"); plt.xticks(rotation=0)
print("premium over Dry Van, %"); print(((table.div(table["Dry Van"], axis=0) - 1) * 100).round(0).drop(columns="Dry Van"))
light, heavy = (model.predict(X.assign(weight=w).iloc[:5000]).mean() for w in (20_000, 45_000))
print(f"\n45,000 lb vs 20,000 lb, same load: {heavy / light - 1:+.1%}")
table.round(2)

# %% [markdown]
# **For the business:** a Dry Van load under 200 miles earns $2.70 a mile, one over 2,000 miles $1.84. The equipment premium is the same at every
# distance: **Flatbed +8%, Reefer +12-13%**. A heavy load (45,000 lb) costs about 7% more than a light one (20,000 lb). One flat $/mile
# number under-prices short loads and over-prices long ones.

# %% [markdown]
# ## 2. Which regions are expensive?
#
# I price the **same 300 loads** (as Dry Van, 32,000 lb) as if they started in each city, so differences are due to the region only.

# %%
cities = train.drop_duplicates("pickup").set_index("pickup")[["pickup_lat", "pickup_lon"]]
standard = X.sample(300, random_state=0).assign(equipment=pd.Categorical(["Dry Van"] * 300, categories=["Dry Van", "Flatbed", "Reefer"]), weight=32_000.0)
price = pd.Series({c: model.predict(standard.assign(pickup_lat=r.pickup_lat, pickup_lon=r.pickup_lon)).mean() for c, r in cities.iterrows()})
index = ((price / price.mean() - 1) * 100).sort_values()
print("cheapest origins, %:", index.head(5).round(1).to_dict()); print("most expensive origins, %:", index.tail(5).round(1).to_dict())
rpm_out = train[model.kept_rows].groupby("pickup").rate_per_mile.median(); rpm_in = train[model.kept_rows].groupby("delivery").rate_per_mile.median()
print("largest gap between outbound and inbound $/mile for a city:", (rpm_out / rpm_in - 1).abs().max().round(3))
print("busiest lane:", train.groupby(["pickup", "delivery"]).size().max(), "loads in ten months")

# %% [markdown]
# **For the business:** the same load costs about 6% more from Texas or Oklahoma than from upstate New York or Michigan. There is **no backhaul
# effect**: outbound and inbound prices of a city differ by less than 3%, so a city-specific backhaul surcharge is not supported by the data.
# Lanes are thin (at most 39 loads in ten months), so prices should be set by region and distance, not lane by lane.

# %% [markdown]
# ## 3. When do prices rise?

# %%
lane = X[train.pickup.eq("Lexington")].iloc[[0]]
rows = []
for eq in ["Dry Van", "Reefer", "Flatbed"]:
    load = lane.assign(equipment=pd.Categorical([eq], categories=["Dry Van", "Flatbed", "Reefer"]), market_index=1.0, years=0.9, quarter_end=0.0)
    base = model.predict(load)[0]
    rows.append({"equipment": eq,
                 "weak market (0.8)": model.predict(load.assign(market_index=0.8))[0] / base - 1,
                 "strong market (1.4)": model.predict(load.assign(market_index=1.4))[0] / base - 1,
                 "one year later": model.predict(load.assign(years=1.9))[0] / base - 1,
                 "last day of the quarter": model.predict(load.assign(quarter_end=1.0))[0] / base - 1})
print("price change vs a normal day, %")
(pd.DataFrame(rows).set_index("equipment") * 100).round(1)

# %% [markdown]
# **For the business:**
# - **Market:** about 1.4% for each 0.1 of `market_index`, the same for all equipment.
# - **Trend:** about 7% per year. This comes from ten months of data, so it should not be used far into the future.
# - **Quarter end:** Flatbed is the one to watch. On the last day of a quarter it costs almost 8% more than on a normal day, then drops back overnight.
#   A shipper who can move a Flatbed load a few days into the next quarter saves that; a carrier wants free Flatbed capacity in that week.
#
# These are patterns in the data, not proof of cause.

# %% [markdown]
# ## 4. How far can we trust a quote?
#
# Train on Jan-Aug, score on Sep-Oct.

# %%
fit = train.date < "2025-09-01"
holdout = train[~fit].copy()
holdout["pred"] = tm.FreightRateModel().fit(X[fit], train.posted_rate[fit]).predict(X[~fit])
holdout["ape"] = (holdout.pred / holdout.posted_rate - 1).abs() * 100

def summary(g):
    return pd.Series({"loads": len(g), "median error %": g.ape.median(), "within 5% of actual": (g.ape <= 5).mean() * 100, "within 10%": (g.ape <= 10).mean() * 100})

pd.concat([summary(holdout).to_frame("all loads").T, holdout.groupby("band", observed=True).apply(summary), holdout.groupby("equipment").apply(summary)]).round(1)

# %% [markdown]
# **For the business:** 98% of quotes land within 5% of the actual rate, and the typical miss is 1.3%. Quality is even across distance and equipment,
# so there is no segment that needs special care. Most of the remaining 2% are the corrupted rates.

# %% [markdown]
# ### A price band instead of one number
#
# A good 80% band contains 80% of the actual rates. I take the width from errors on **later data the model has not seen**: train on Jan-Jun, measure the
# error on Jul-Aug, then check the band on Sep-Oct.

# %%
early = train.date < "2025-07-01"; calibration = (train.date >= "2025-07-01") & fit
errors = train.posted_rate[calibration] / tm.FreightRateModel().fit(X[early], train.posted_rate[early]).predict(X[calibration])
half_width = (np.log(errors)).abs().quantile(0.80)
low, high = np.exp(-half_width), np.exp(half_width)
inside = (holdout.posted_rate >= holdout.pred * low) & (holdout.posted_rate <= holdout.pred * high)
print(f"band: prediction x {low:.3f} to x {high:.3f}")
print(f"Sep-Oct rates inside the band: {inside.mean():.1%} (target 80%)")
sample = holdout.sample(300, random_state=2)
plt.axhspan((low - 1) * 100, (high - 1) * 100, alpha=0.25, label="80% band"); plt.axhline(0, color="k", lw=0.6)
plt.scatter(sample.distance, (sample.posted_rate / sample.pred - 1) * 100, s=12, color="k", label="actual rate")
plt.ylim(-12, 12); plt.legend(loc="lower right"); plt.xlabel("distance"); plt.ylabel("% from the prediction")
plt.title("actual rate vs prediction for 300 Sep-Oct loads (corrupted rates fall outside the chart)");

# %% [markdown]
# **For the business:** about +/-3% around the prediction covers 88% of actual rates, a little more than the 80% target, so the band is on the safe side. A
# requested rate outside the band deserves a second look. A rate at half or double the prediction is almost certainly a data error.

# %% [markdown]
# ## 5. What to expect in Nov-Dec

# %%
kept = train[model.kept_rows]
outlook = pd.concat([
    kept.groupby(kept.date.dt.to_period("M")).agg(loads=("posted_rate", "size"), median_rpm=("rate_per_mile", "median"), market_index=("market_index", "mean")),
    valid.groupby(valid.date.dt.to_period("M")).agg(loads=("predicted_rate", "size"), median_rpm=("rate_per_mile", "median"), market_index=("market_index", "mean"))])
print(outlook.round(3).tail(5))
late = valid[valid.date > "2025-12-20"].groupby("equipment").rate_per_mile.median(); nov = valid[valid.date < "2025-12-01"].groupby("equipment").rate_per_mile.median()
print("\nlate December vs November, median $/mile, %"); print(((late / nov - 1) * 100).round(1))
weekly = valid.groupby([valid.date.dt.to_period("W").dt.start_time, "equipment"]).rate_per_mile.median().unstack().iloc[1:-1]   # full weeks only
(weekly / nov * 100 - 100).plot(marker="o", title="predicted $/mile by week, % vs the November median"); plt.ylabel("%"); plt.xlabel("week starting");

# %% [markdown]
# **For the business:** the market index stays low in Nov-Dec, but prices hold near the October level because of the trend, and rise through December.
# After December 20 the median $/mile is about **3% (Dry Van), 5% (Reefer) and 8% (Flatbed) above November**.
#
# ## Recommendations
#
# 1. Quote by distance, equipment, weight and region. Do not use one flat $/mile.
# 2. Add a quarter-end surcharge **by equipment**, and let it end on the first day of the new quarter.
# 3. Adjust daily with the market index, about 1.4% per 0.1.
# 4. Show a +/-3% band next to each quote, and send anything far outside to a person.
# 5. Stop the corrupted rates where they are entered: a rate at half or double the prediction should ask for confirmation.
# 6. Re-train every month and watch the **bias**. If quotes become systematically too low or too high, the trend has changed.
