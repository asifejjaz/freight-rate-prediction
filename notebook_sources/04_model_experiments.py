# %% [markdown]
# # 04 - Model experiments
#
# Validation: the 3 time-based folds. I start simple and add complexity only when it earns its place.
# Beside MAE I watch **bias**: a model that is systematically too low has not understood how prices move over time.

# %%
import os, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import lightgbm as lgb
from sklearn.ensemble import RandomForestRegressor
warnings.filterwarnings("ignore")

ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
import train_model as tm

DATA_DIR = Path(os.environ.get("DATA_DIR", ROOT))
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
plt.rcParams.update({"figure.figsize": (10, 4), "axes.spines.top": False, "axes.spines.right": False})

train = pd.read_csv(tm.find_file(DATA_DIR, "train_test.csv"), parse_dates=["date"])
rate = train.posted_rate
X = tm.make_features(train)
X["quote_signal"] = train.quote_signal            # only for my first attempt below
AUGUST = ("2025-08-01", "2025-09-01")             # the one training month where quote_signal is noise, like Nov-Dec

def run(name, fit_predict):
    """fit_predict(X_fit, rate_fit, X_val) -> dollars"""
    rows = []
    for start, end in tm.CV_FOLDS + [AUGUST]:
        fit = train.date < start; val = (train.date >= start) & (train.date < end)
        rows.append(tm.metrics(rate[val], fit_predict(X[fit], rate[fit], X[val])))
    folds = pd.DataFrame(rows[:3])
    return pd.Series({"MAE": folds.MAE.mean(), "MedianAPE_%": folds["MedianAPE_%"].mean(), "Sep-Oct MAE": rows[2]["MAE"],
                      "Sep-Oct bias_%": rows[2]["Bias_%"], "August MAE": rows[3]["MAE"]}, name=name)

board = []

# %% [markdown]
# ## 1. Baselines

# %%
def flat_rate(Xf, r, Xv):
    return (r / np.exp(Xf.log_distance)).median() * np.exp(Xv.log_distance)

def rate_table(Xf, r, Xv):
    bands = [0, 200, 400, 700, 1000, 1500, 2000, 5000]
    key = lambda X: [pd.cut(np.exp(X.log_distance), bands).astype(str), X.equipment.astype(str)]
    table = (r / np.exp(Xf.log_distance)).groupby(key(Xf)).median()
    return table.reindex(pd.MultiIndex.from_arrays(key(Xv))).to_numpy() * np.exp(Xv.log_distance)

board += [run("flat $/mile", flat_rate), run("$/mile table: distance band x equipment", rate_table)]
pd.DataFrame(board).round(2)

# %% [markdown]
# ## 2. My first attempt: give everything to tree models

# %%
ALL = tm.ROUTE_FEATURES + ["market_index", "quote_signal"]

def lgbm(columns, **changes):
    params = dict(objective="huber", alpha=0.3, n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=40,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=1, verbose=-1, random_state=1) | changes
    return lambda Xf, r, Xv: np.exp(lgb.LGBMRegressor(**params).fit(Xf[columns], np.log(r)).predict(Xv[columns]))

def forest(Xf, r, Xv):
    prep = lambda X: X[ALL].assign(equipment=X.equipment.cat.codes).fillna(-1)
    return np.exp(RandomForestRegressor(100, min_samples_leaf=5, max_features=0.6, n_jobs=4, random_state=1).fit(prep(Xf), np.log(r)).predict(prep(Xv)))

board += [run("Random forest, all features", forest),
          run("LightGBM squared loss, all features", lgbm(ALL, objective="regression")),
          run("LightGBM robust loss, all features", lgbm(ALL))]
pd.DataFrame(board).round(2)

# %% [markdown]
# **Reading:** the tree models beat the baselines on average, and the robust loss helps LightGBM (120 vs 135). But look at Sep-Oct, the fold closest
# to the real task: **LightGBM (141) is worse than a simple $/mile table (137)**, and its predictions are 3.4% too low. A complex model
# losing to a lookup table is a warning that something is wrong with the design, not with the tuning.

# %% [markdown]
# ## 3. Fixing the features, still with trees only

# %%
NO_SIGNAL = tm.ROUTE_FEATURES + ["market_index"]
board += [run("LightGBM, no quote_signal", lgbm(NO_SIGNAL)),
          run("LightGBM, no quote_signal, + quarter_end", lgbm(NO_SIGNAL + ["quarter_end"])),
          run("LightGBM, no quote_signal, + quarter_end + years", lgbm(NO_SIGNAL + ["quarter_end", "years"]))]
pd.DataFrame(board[-3:]).round(2)

# %% [markdown]
# **Reading:**
# - Removing `quote_signal` improves August but makes the average worse. The model used it partly to guess the time period, so taking
#   it out exposes the real gap: nothing tells the model that prices keep rising.
# - Adding `years` (time since January) fixes most of that (MAE 129 to 105). But predictions are still 1.2% too low in Sep-Oct,
#   because a tree can only repeat the last price level it saw. The next chart shows why.

# %%
# Why: a tree's prediction is flat outside the dates it was trained on.
fit = train.date < "2025-07-01"
trend_model = lgb.LGBMRegressor(n_estimators=100, n_jobs=1, verbose=-1).fit(X.loc[fit, ["years"]], np.log(rate / train.distance)[fit])
line = np.polyfit(X.years[fit], np.log(rate / train.distance)[fit], 1)
grid = pd.DataFrame({"years": np.linspace(0, 1, 366)})
plt.plot(grid.years * 12, np.exp(trend_model.predict(grid)), label="tree model")
plt.plot(grid.years * 12, np.exp(np.polyval(line, grid.years)), label="straight line")
plt.axvline(6, color="k", ls="--", lw=0.8); plt.text(6.1, 2.02, "training ends")
plt.xlabel("month of 2025"); plt.ylabel("$/mile"); plt.legend(); plt.title("Trees cannot extend a trend (trained on Jan-Jun only)");

# %% [markdown]
# ## 4. Two stages: a linear model for time, trees for the route

# %%
def two_stage(drop=(), trees=True):
    """The final model, optionally with some stage 1 inputs or the trees removed."""
    class Variant(tm.FreightRateModel):
        def _linear_inputs(self, X):
            Z = super()._linear_inputs(X)
            return Z.drop(columns=[c for c in Z if any(c.startswith(d) for d in drop)])
        def predict(self, X):
            return super().predict(X) if trees else np.exp((self._linear_inputs(X) @ self.coef).to_numpy())
    return lambda Xf, r, Xv: Variant().fit(Xf, r).predict(Xv)

final = run("Two-stage model (final)", two_stage())
board += [run("Stage 1 only (linear)", two_stage(trees=False)), final]
pd.DataFrame(board).round(2)

# %% [markdown]
# **Reading:** the two stages need each other. The linear stage alone (MAE 111) follows time well (bias -0.4%) but knows nothing about
# regions. Trees on top of it learn the regional pattern. Together: **MAE 91, median error 1.4%**, and Sep-Oct is no longer a weak spot (90).
# The best tree-only model has 105.

# %% [markdown]
# ## 5. Does every time feature earn its place?

# %%
pd.DataFrame([final,
              run("without trend", two_stage(drop=["years"])),
              run("without market_index", two_stage(drop=["market_index"])),
              run("without the quarter-end ramp", two_stage(drop=["quarter_end"])),
              run("one shared ramp for all equipment", two_stage(drop=["quarter_end x"]))]).round(2)

# %% [markdown]
# **Reading:** each one is needed. Without `market_index` MAE goes from 91 to 153, without the trend or the ramp to about 117. Leaving out the ramp hurts
# even in months without a ramp: the model then mistakes the March climb for a steep yearly trend. A separate ramp per equipment type is a
# smaller but consistent gain (93.2 to 91.4).
#
# Last check: what if I give `quote_signal` back to the final model?

# %%
def with_quote_signal(Xf, r, Xv):
    original = tm.ROUTE_FEATURES
    tm.ROUTE_FEATURES = original + ["quote_signal"]
    try: return tm.FreightRateModel().fit(Xf, r).predict(Xv)
    finally: tm.ROUTE_FEATURES = original

pd.DataFrame([final, run("final model + quote_signal", with_quote_signal)]).round(2)

# %% [markdown]
# **Reading:** the average score gets slightly *better* (91.4 to 90.3) and August gets *worse* (84.2 to 86.4). If I only followed the
# cross-validation average I would add it. I do not, because in Nov-Dec `quote_signal` behaves as in August. **I give up about 1% in CV on purpose.**

# %% [markdown]
# ## 6. Is the quarter-end ramp real, or did I just fit the past?
#
# The December forecast depends on it, so I test it properly: learn the ramp **only from March**, predict **June**. Then
# learn it from March and June, and predict **September**.

# %%
rows = []
for name, start, end in [("June, learned from March", "2025-06-01", "2025-07-01"), ("September, learned from March + June", "2025-09-01", "2025-10-01")]:
    fit = train.date < start; val = (train.date >= start) & (train.date < end)
    late = val & (train.date.dt.day > 20)
    for label, drop in (("with ramp", []), ("without ramp", ["quarter_end"])):
        pred = pd.Series(two_stage(drop)(X[fit], rate[fit], X[val]), index=X.index[val])
        for eq in ["Dry Van", "Flatbed", "Reefer"]:
            m = late[val] & (train.equipment[val] == eq)
            rows.append({"month": name, "model": label, "equipment": eq, "bias": tm.metrics(rate[val][m], pred[m])["Bias_%"]})
print("Bias on the last days of the month (after the 20th), %")
pd.DataFrame(rows).pivot(index=["month", "model"], columns="equipment", values="bias").round(1)

# %% [markdown]
# **Reading:** the ramp repeats. Learned from March only, it predicts late June to within 0.6% for every equipment type. Without it, late-June Flatbed
# would be 5% too low. The same holds for September. Three quarter ends out of three behave the same way, so I expect the same in
# December. It is still an assumption: the data contains no December, and holidays could change the last week.

# %% [markdown]
# ## 7. Tuning the trees

# %%
grid = []
for leaves in (8, 15, 31):
    for trees, lr in ((300, 0.03), (600, 0.03), (1200, 0.03)):
        tm.LGB_PARAMS.update(num_leaves=leaves, n_estimators=trees, learning_rate=lr); tm.SEEDS = [1]
        grid.append(run(f"leaves={leaves}, trees={trees}", two_stage()))
tm.LGB_PARAMS.update(num_leaves=15, n_estimators=600, learning_rate=0.03); tm.SEEDS = [1, 2, 3]
pd.DataFrame(grid)[["MAE", "MedianAPE_%", "Sep-Oct MAE"]].round(2)

# %% [markdown]
# **Reading:** the whole grid lies between 90.9 and 92.3, so tuning is worth less than 2%. Understanding the time structure was worth 24%
# (120 to 91). I keep the middle setting (15 leaves, 600 trees). Bigger trees are about half a dollar better, which I do not consider worth it.

# %% [markdown]
# ## 8. Leaderboard

# %%
leaderboard = pd.DataFrame(board).sort_values("MAE")
leaderboard["Sep-Oct MAE"].iloc[::-1].plot.barh(figsize=(9, 4.5), title="MAE on Sep-Oct, the fold closest to Nov-Dec ($)")
leaderboard.round(2)

# %% [markdown]
# ## Decision
#
# **Two-stage model:** a linear model on log(rate) with trend, market index and quarter-end ramp per equipment, plus LightGBM on the
# leftover with route features only.
#
# - Best average MAE, median error, Sep-Oct MAE and August MAE on the leaderboard.
# - Explainable: the time effects are five numbers I can read and check (about +7% per year; +1.4% for each 0.1 of market index; quarter-end
#   ramp of +2.4% Dry Van, +7.9% Flatbed, +5.0% Reefer).
# - About 1.2-1.3% median error looks like the floor in this data: the leftover noise is plain and bell-shaped with a spread of about 1.9%.
#
# **An honest caveat:** I found the trend and the ramp while exploring all of Jan-Oct, so the fold scores are slightly optimistic. Section 6 is my
# answer to that: the ramp is learned only from earlier quarters there, and it still predicts the next one.
