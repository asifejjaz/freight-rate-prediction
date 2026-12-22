# %% [markdown]
# # 03 - Validation strategy: random shuffle vs time-based split
#
# The real test is Nov-Dec, after all the training data. Here I show what a random split would have told me, what it hides,
# and where even a time-based split is not enough.
#
# To keep the comparison clean I use one plain LightGBM in this notebook. The final model comes in notebook 04.

# %%
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import train_model as tm

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False})

train = pd.read_csv(tm.find_file(DATA_DIR, "train_test.csv"), parse_dates=["date"])
valid = pd.read_csv(tm.find_file(DATA_DIR, "validation.csv"), parse_dates=["date"])
rate = train.posted_rate

X = tm.make_features(train)[tm.ROUTE_FEATURES + ["market_index"]]
X_signal = X.assign(quote_signal=train.quote_signal)          # the same features plus quote_signal

PARAMS = dict(objective="huber", alpha=0.3, n_estimators=300, learning_rate=0.06, num_leaves=31, min_child_samples=40,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1, verbose=-1, random_state=1)

def score_split(X, fit, val):
    model = lgb.LGBMRegressor(**PARAMS).fit(X[fit], np.log(rate[fit]))
    return tm.metrics(rate[val], np.exp(model.predict(X[val])))

def random_cv(X):
    rows = []
    for _, val_idx in KFold(5, shuffle=True, random_state=0).split(X):
        val = np.zeros(len(X), bool); val[val_idx] = True
        rows.append(score_split(X, ~val, val))
    return pd.DataFrame(rows).mean()

def time_cv(X, folds=tm.CV_FOLDS):
    return pd.DataFrame([score_split(X, train.date < a, (train.date >= a) & (train.date < b)) for a, b in folds],
                        index=[f"{a[:7]} to {b[:7]}" for a, b in folds])

# %% [markdown]
# ## 1. The same model, two ways of splitting

# %%
by_fold = time_cv(X_signal)
print(by_fold.round(2))
pd.DataFrame({"random 5-fold": random_cv(X_signal), "time-based folds": by_fold.mean()}).T.round(2)

# %% [markdown]
# **Reading:** same model, same data. The random split reports an MAE of $95, the time-based folds $120. So the random split looks
# 21% better than reality, because for every load it scores, loads from the same day are in training.
#
# The more important column is **bias**. The random split says 0.0%: no problem. The time-based folds say -2.0%, and -3.4% on Sep-Oct:
# the model prices everything **too low**, and it gets worse later in the year. That is the upward trend from the EDA, which this
# model cannot follow. **A random split hides that completely.** This finding led to the final model design in notebook 04.

# %% [markdown]
# ## 2. A decision that no average score gets right
#
# Question: **should I use `quote_signal`?** I ask each validation scheme. I also look at August alone, because the EDA
# showed August is the only training month where `quote_signal` is switched off, just like Nov-Dec.

# %%
august = [("2025-08-01", "2025-09-01")]
pd.DataFrame({
    "without quote_signal": {"random 5-fold": random_cv(X)["MedianAPE_%"], "time-based folds": time_cv(X)["MedianAPE_%"].mean(),
                             "August only (looks like Nov-Dec)": time_cv(X, august)["MedianAPE_%"].mean()},
    "with quote_signal": {"random 5-fold": random_cv(X_signal)["MedianAPE_%"], "time-based folds": time_cv(X_signal)["MedianAPE_%"].mean(),
                          "August only (looks like Nov-Dec)": time_cv(X_signal, august)["MedianAPE_%"].mean()},
}).round(2)

# %% [markdown]
# **Reading:** I expected the random split to be fooled and the time-based folds to catch the trap. **Both are fooled**: each says
# `quote_signal` helps. The reason is that most validation months do contain a working signal, and the model sees both directions in training.
# Only August, the one month where it is switched off, says it hurts (2.5% becomes 2.8%). And the EDA showed that Nov-Dec look like August.
#
# **Lesson:** cross-validation answers "does this help in months like the past ones?". It cannot tell me that the forecast period is
# different. For that I had to compare the *relationships* in the validation file with training. I follow the August result.

# %% [markdown]
# ## 3. How much would `quote_signal` disturb the Nov-Dec predictions?
#
# There are no labels, but I can shuffle `quote_signal` between the validation loads. If it is noise, a good model should not care.
# How much the predictions move is error added for no reason.

# %%
Xv = tm.make_features(valid)[tm.ROUTE_FEATURES + ["market_index"]].assign(quote_signal=valid.quote_signal)
model = lgb.LGBMRegressor(**PARAMS).fit(X_signal, np.log(rate))
original = model.predict(Xv)
shuffled = model.predict(Xv.assign(quote_signal=valid.quote_signal.sample(frac=1, random_state=0).values))
move = np.abs(np.exp(shuffled - original) - 1) * 100
print(f"typical change {np.median(move):.1f}%, 1 load in 20 changes by more than {np.quantile(move, .95):.1f}%")

# %% [markdown]
# **Reading:** replacing `quote_signal` by random values from other loads moves a typical prediction by about 1%, and one load in 20 by
# more than 5%. The final model has a typical error of 1.4%, so this would be a large and pointless extra error.

# %% [markdown]
# ## 4. Unseen cities
#
# 12% of validation loads touch a city that is not in training. I copy that situation: hide 8 random cities, train on the rest,
# and score only the loads that touch a hidden city. Repeated 5 times with the final model.

# %%
tm.SEEDS = [1]
X_final = tm.make_features(train)
rng = np.random.default_rng(0)
cities = np.array(sorted(train.pickup.unique()))
rows = []
for _ in range(5):
    hidden = rng.choice(cities, 8, replace=False)
    val = train.pickup.isin(hidden) | train.delivery.isin(hidden)
    unseen = tm.FreightRateModel().fit(X_final[~val], rate[~val]).predict(X_final[val])
    # the same loads, but with other loads from those cities available for training
    half = val & (rng.random(len(train)) < 0.5)
    seen = tm.FreightRateModel().fit(X_final[~half], rate[~half]).predict(X_final[half])
    rows.append({"city never seen": tm.metrics(rate[val], unseen)["MedianAPE_%"], "city seen": tm.metrics(rate[half], seen)["MedianAPE_%"]})
pd.DataFrame(rows).mean().round(2).to_frame("median APE %")

# %% [markdown]
# **Reading:** loads from a city the model has never seen are priced almost as well (1.25% median error) as loads from known cities (1.21%).
# Using coordinates instead of city names works, so the 8 new cities are not a risk. (This test hides cities, not time, which is why the
# errors are a bit lower than in the time-based folds.)

# %% [markdown]
# ## 5. Adversarial validation: are the validation loads a different kind of load?
#
# A classifier tries to tell training loads from validation loads. AUC 0.5 means it cannot.

# %%
def auc(columns):
    A = pd.concat([train.assign(weight=train.weight.abs()), valid.assign(weight=valid.weight.abs())])[columns]
    target = np.r_[np.zeros(len(train)), np.ones(len(valid))]
    oof = np.zeros(len(A))
    for fit_idx, val_idx in KFold(5, shuffle=True, random_state=0).split(A):
        clf = lgb.LGBMClassifier(n_estimators=100, n_jobs=1, verbose=-1).fit(A.iloc[fit_idx], target[fit_idx])
        oof[val_idx] = clf.predict_proba(A.iloc[val_idx])[:, 1]
    return roc_auc_score(target, oof)

print("route and weight          :", round(auc(["distance", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]), 3))
print("distance and weight only  :", round(auc(["distance", "weight"]), 3))
print("market_index              :", round(auc(["market_index"]), 3))

# %% [markdown]
# **Reading:** distance and weight look the same in both files (0.50, a coin flip). Coordinates separate them a little (0.56) because of the 8 new
# cities. `market_index` separates them well (0.79), simply because Nov-Dec is a different market period, still inside the training range.
#
# ## Conclusion
#
# - Time-based folds are the right scheme here. The random split looks 21% better than reality and hides the bias completely.
# - Even time-based folds would keep `quote_signal`. Checking how features *behave* in the validation file caught it.
# - New cities are not a risk. **Following prices over time is the real challenge**, and notebook 04 deals with it.
