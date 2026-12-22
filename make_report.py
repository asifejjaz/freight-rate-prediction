"""Build the assessment report (DOCX) from the results of train_model.py and score.py.

Run:  python make_report.py --data-dir . --results-dir . --chart scorer_results/candidate_december.png
"""
from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

import train_model as tm

DARK, ORANGE, RED = "#064A56", "#E08A00", "#C0392B"


def bullets(doc: Document, items: list[str]) -> None:
    for text in items:
        doc.add_paragraph(text, style="List Bullet")


def table(doc: Document, header: list[str], rows: list[tuple], widths: list[float]) -> None:
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Light Grid Accent 1"
    t.autofit = False
    for cell, text in zip(t.rows[0].cells, header):
        cell.text = text
    for row in rows:
        for cell, text in zip(t.add_row().cells, row):
            cell.text = str(text)
    for column, width in zip(t.columns, widths):
        column.width = Inches(width)
    for number, row in enumerate(t.rows):
        for cell in row.cells:
            for run in cell.paragraphs[0].runs:
                run.font.size, run.font.bold = Pt(9.5), number == 0
    doc.add_paragraph()


def picture(doc: Document, path: Path, caption: str, width: float = 6.3) -> None:
    doc.add_picture(str(path), width=Inches(width))
    doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.paragraphs[-1].paragraph_format.keep_with_next = True
    text = doc.add_paragraph().add_run(caption)
    text.italic, text.font.size = True, Pt(9)


def style(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", color="#E3E9EA", linewidth=0.8)
    axis.set_axisbelow(True)


def plot_split(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 2.1), dpi=180)
    rows = [("Fold 1", 4, 2), ("Fold 2", 6, 2), ("Fold 3", 8, 2), ("Final model", 10, 2)]
    for y, (name, train, test) in enumerate(rows):
        ax.barh(y, train, color=DARK, label="train" if y == 0 else None)
        ax.barh(y, test, left=train, color=ORANGE if y < 3 else "#B8C4C6", label="validate" if y == 0 else ("predict (no labels)" if y == 3 else None))
    ax.set_yticks(range(4), [r[0] for r in rows]); ax.invert_yaxis()
    ax.set_xticks(np.arange(12) + 0.5, "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False); ax.tick_params(length=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.25), frameon=False, fontsize=9)
    fig.savefig(path, bbox_inches="tight"); plt.close(fig)


def plot_time_effects(train: pd.DataFrame, model: tm.FreightRateModel, X: pd.DataFrame, path: Path) -> None:
    """Daily price level with route effects removed, and the part explained only by the quarter-end ramp."""
    kept = model.kept_rows
    time_columns = list(model.coef.index[model.coef.index.get_loc("years"):])
    Z = model._linear_inputs(X)
    not_time = np.log(train.posted_rate) - Z.drop(columns=time_columns) @ model.coef.drop(time_columns)
    level = not_time[kept].groupby(train.date[kept]).median()
    ramp = (not_time - X.years * model.coef["years"] - X.market_index * model.coef["market_index"])[kept].groupby(train.date[kept]).median()
    fig, axes = plt.subplots(2, 1, figsize=(8, 4.2), dpi=180, sharex=True)
    for axis, series, color, title in ((axes[0], level, DARK, "Daily price level, same load (% vs average)"),
                                       (axes[1], ramp, RED, "After removing yearly trend and market index: the quarter-end ramp")):
        axis.plot(series.index, (series - series.median()) * 100, color=color, lw=1.4)
        axis.set_title(title, loc="left", fontsize=10); axis.set_ylabel("%"); style(axis)
        for month in (3, 6, 9):
            start = pd.Timestamp(2025, month, 1)
            axis.axvspan(start, start + pd.offsets.MonthEnd(), color=ORANGE, alpha=0.13)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def plot_quote_signal(train: pd.DataFrame, valid: pd.DataFrame, path: Path) -> None:
    both = pd.concat([train, valid])
    corr = [d.quote_signal.corr(d.distance, method="spearman") for _, d in both.groupby(both.date.dt.month)]
    fig, ax = plt.subplots(figsize=(8, 2.3), dpi=180)
    ax.bar(range(12), corr, color=[DARK] * 10 + [ORANGE] * 2)
    ax.set_xticks(range(12), "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()); ax.axhline(0, color="k", lw=0.6)
    ax.set_title("Rank correlation of quote_signal with distance (orange = months to predict)", loc="left", fontsize=10); style(ax)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=".")
    parser.add_argument("--results-dir", default=".", help="folder with cv_results.csv and december_chart_inputs.csv")
    parser.add_argument("--chart", required=True, help="candidate_december.png made by score.py")
    parser.add_argument("--output", default="Freight_Rate_Report.docx")
    args = parser.parse_args()
    data_dir, results = Path(args.data_dir), Path(args.results_dir)

    train = pd.read_csv(tm.find_file(data_dir, "train_test.csv"), parse_dates=["date"])
    valid = pd.read_csv(tm.find_file(data_dir, "validation.csv"), parse_dates=["date"])
    cv = pd.read_csv(results / "cv_results.csv")
    dec = pd.read_csv(results / "december_chart_inputs.csv")
    X = tm.make_features(train)
    model = tm.FreightRateModel().fit(X, train.posted_rate)
    average = cv.groupby("model")[["MAE", "MAPE_%", "MedianAPE_%", "Bias_%"]].mean()
    base, final = average.loc["baseline $/mile"], average.loc["two-stage model"]
    ramp = {"Dry Van": 0.0, "Reefer": model.coef["quarter_end x reefer"], "Flatbed": model.coef["quarter_end x flatbed"]}
    ramp = {k: (np.exp(model.coef["quarter_end"] + v) - 1) * 100 for k, v in ramp.items()}
    trend = (np.exp(model.coef["years"]) - 1) * 100

    doc = Document()
    for section in doc.sections:
        section.left_margin = section.right_margin = Inches(1)
        section.top_margin = section.bottom_margin = Inches(0.8)
    doc.styles["Normal"].font.name, doc.styles["Normal"].font.size = "Calibri", Pt(11)

    doc.add_heading("Freight Rate Prediction", 0)
    doc.add_paragraph(
        f"Task: predict the posted rate of 12,000 loads in November and December 2025 from 48,000 labeled loads in January to October. "
        f"Result: a typical error of {final['MedianAPE_%']:.1f}% on future months the model had not seen, and a mean absolute error of ${final.MAE:.0f}, "
        f"compared with ${base.MAE:.0f} for a flat price per mile."
    )

    doc.add_heading("1. Train/test split and validation", 1)
    doc.add_paragraph("The loads to predict all come after the labeled loads, so this is a forecasting task. I validate the same way: "
                      "always train on the past and test on the next two months.")
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        plot_split(tmp / "split.png"); plot_time_effects(train, model, X, tmp / "time.png"); plot_quote_signal(train, valid, tmp / "signal.png")
        picture(doc, tmp / "split.png", "Figure 1. Three expanding folds copy the real task. The final model trains on all ten months.")
        bullets(doc, [
            "Why not a random split: with the same model it reports an error 21% lower than the time-based folds, because loads from the same day end up in "
            "both parts. It also reports no bias, while the time-based folds show predictions 2% too low. That bias led me to the trend described below.",
            "Every validation row is scored, including loads with corrupted rates.",
            "New cities: 12% of the loads to predict touch one of 8 cities that are not in the training data. When I hide 8 known cities from training, "
            "the median error on their loads is 1.25%, against 1.21% when the cities are known.",
        ])
        table(doc, ["Validated on", "Model", "MAE", "MAPE", "Median error", "Bias"],
              [(f"{pd.Timestamp(r.fold[:10]):%b} - {pd.Timestamp(r.fold[14:]) - pd.Timedelta(days=1):%b}", "Final model" if r.model == "two-stage model" else "Flat $/mile",
                f"${r.MAE:.0f}", f"{r['MAPE_%']:.1f}%", f"{r['MedianAPE_%']:.1f}%", f"{r['Bias_%']:+.1f}%") for _, r in cv.iterrows()]
              + [("Average", name, f"${r.MAE:.0f}", f"{r['MAPE_%']:.1f}%", f"{r['MedianAPE_%']:.1f}%", f"{r['Bias_%']:+.1f}%") for name, r in (("Flat $/mile", base), ("Final model", final))],
              [1.2, 1.4, 0.8, 0.8, 1.1, 0.9])
        doc.add_paragraph("MAE is much larger than the median error suggests because 1.4% of the loads have corrupted rates that nothing can predict. "
                          "Without them the MAE is about $37. Bias is the median signed error: negative means predictions are too low.")

        doc.add_heading("2. What the data shows", 1)
        doc.add_paragraph("Distance, equipment, weight and region explain most of the price. Three effects move it over time:")
        bullets(doc, [
            f"A yearly trend of about {trend:+.0f}%.",
            "The market index: about +1.4% for each 0.1, including a weekly wave.",
            f"A quarter-end ramp: prices climb during March, June and September and drop back on the first day of the next month. On the last day the "
            f"increase is {ramp['Dry Van']:.1f}% for Dry Van, {ramp['Reefer']:.1f}% for Reefer and {ramp['Flatbed']:.1f}% for Flatbed. December is also a quarter-end month.",
        ])
        picture(doc, tmp / "time.png", "Figure 2. Daily price level with route effects removed. Quarter-end months are shaded.")

        doc.add_heading("3. Data-quality issues", 1)
        table(doc, ["Issue", "What I did", "Why"], [
            ("quote_signal changes meaning", "Left out", "It follows price per mile almost perfectly, but the direction flips between months. It switches off in August and in Nov-Dec (Figure 3)."),
            ("677 corrupted rates (1.4%)", "Left out of training, kept in scoring", "They are below about 0.5x or above 2x the normal price, with nothing in between. Keeping them in training raises MAE from $91 to $104."),
            ("Negative weights (292; 145 to predict)", "Absolute value", "Sign errors: with abs() these loads are priced as well as others (1.5% error), as missing values they are not (2.3%)."),
            ("Missing weights (300; 165 to predict)", "Typical weight in the linear stage, left missing in the trees", "Best of three options on the affected loads."),
            ("Missing market_index (374; 249 to predict)", "Average of the same day", "1.4% error on the affected loads, against 2.5% with the overall median."),
            ("8 unseen cities", "Coordinates instead of city names", "Prices change smoothly across the map."),
        ], [1.7, 1.7, 2.9])
        picture(doc, tmp / "signal.png", "Figure 3. quote_signal is linked to the load in most training months, but not in the months to predict.")
        doc.add_paragraph("This was the least obvious problem. Adding quote_signal to the final model makes the average validation score slightly better "
                          "(MAE $90 instead of $91), but August, the only training month that looks like Nov-Dec, gets worse ($86 instead of $84). I left it out on purpose.")

        doc.add_heading("4. Model", 1)
        doc.add_paragraph("My first model was a single LightGBM with all features. It priced September and October 3.4% too low, because decision trees cannot "
                          "continue a trend beyond the dates they were trained on. The final model has two stages, both on the logarithm of the rate:")
        bullets(doc, [
            "Stage 1, linear regression: distance, equipment, weight, yearly trend, market index and the quarter-end ramp per equipment type. This part can look ahead in time.",
            "Stage 2, LightGBM (average of 3 seeds) on what stage 1 leaves over, using route features only. This part learns regional prices.",
        ])
        table(doc, ["Model (average of 3 folds)", "MAE", "Median error", "MAE Sep-Oct"], [
            ("Flat $/mile", "$249", "8.0%", "$257"), ("$/mile table by distance and equipment", "$159", "4.2%", "$137"),
            ("LightGBM, all features (first attempt)", "$120", "2.5%", "$141"), ("LightGBM, no quote_signal, with time features", "$105", "1.9%", "$103"),
            ("Stage 1 only", "$111", "2.3%", "$111"), ("Two-stage model (final)", f"${final.MAE:.0f}", f"{final['MedianAPE_%']:.1f}%", f"${cv[cv.model == 'two-stage model'].MAE.iloc[-1]:.0f}"),
        ], [3.2, 0.9, 1.1, 1.1])

        doc.add_heading("5. Fixed December prediction chart", 1)
        picture(doc, Path(args.chart), "Figure 4. Produced by the provided score.py. Lexington to Fort Wayne, 360 miles, Dry Van, 32,000 lb.")
        first, last = dec.predicted_rate.iloc[0], dec.predicted_rate.iloc[-1]
        doc.add_paragraph(f"The same load goes from ${first:.0f} on December 1 to ${last:.0f} on December 31. The weekly wave comes from the market index, and the climb "
                          "from the quarter-end ramp (about $20) and the yearly trend (about $5). The chart file has no market_index, so I use the average of the "
                          "loads in validation.csv on the same day.")

    doc.add_heading("6. Limits", 1)
    bullets(doc, [
        "The training data has no December. The ramp is based on three quarter ends. Learned from March only, it predicted late June to within 0.6%, so I trust it, "
        "but holiday effects are unknown.",
        "I found the trend and the ramp by exploring all ten months, so the validation scores are slightly optimistic.",
        "The trend is estimated from ten months. It is reasonable for the next two, not for the next two years. I would re-train monthly and watch the bias.",
    ])
    doc.save(args.output)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
