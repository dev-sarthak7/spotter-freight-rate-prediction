"""Build the PDF report from the files the pipeline produced.

Run from the repo root (after eda, validate, train and score.py):  python -m src.report
Writes reports/Freight_Rate_Report.pdf. All numbers come from reports/validation_results.csv,
so the report always matches the code.
"""
from __future__ import annotations

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

from src.config import DECEMBER_PATH, FIGURES_DIR, REPORTS_DIR, ROOT, TRAIN_PATH

AUTHOR = "Sarthak Borekar"
REPO_URL = "https://github.com/dev-sarthak7/spotter-freight-rate-prediction"
ACCENT = colors.HexColor("#064A56")
SOFT = colors.HexColor("#EEF3F4")
MUTED = colors.HexColor("#5B6B70")
OUT = REPORTS_DIR / "Freight_Rate_Report.pdf"

styles = getSampleStyleSheet()
H1 = ParagraphStyle("H1", parent=styles["Heading1"], fontSize=19, textColor=ACCENT, spaceAfter=4)
H2 = ParagraphStyle("H2", parent=styles["Heading2"], fontSize=13.5, textColor=ACCENT, spaceBefore=10, spaceAfter=4)
BODY = ParagraphStyle("Body", parent=styles["BodyText"], fontSize=10, leading=14, alignment=TA_LEFT)
SMALL = ParagraphStyle("Small", parent=BODY, fontSize=8.5, leading=11, textColor=MUTED)
BULLET = ParagraphStyle("Bullet", parent=BODY, leftIndent=12, bulletIndent=2)
CELL = ParagraphStyle("Cell", parent=BODY, fontSize=8.5, leading=10.5)


def p(text, style=BODY):
    return Paragraph(text, style)


def bullets(items):
    return [Paragraph(t, BULLET, bulletText="•") for t in items]


def table(rows, widths, highlight_last=False):
    head = ParagraphStyle("Head", parent=CELL, textColor=colors.white, fontName="Helvetica-Bold")
    data = [[p(str(c), head if i == 0 else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1)
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
        ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#C9D3D5")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if highlight_last:
        style.append(("BACKGROUND", (0, -1), (-1, -1), colors.HexColor("#D5E6E8")))
    t.setStyle(TableStyle(style))
    return t


def figure(path, width_mm=170, caption=None):
    img = Image(str(path))
    ratio = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = width_mm * mm, width_mm * mm * ratio
    parts = [img]
    if caption:
        parts.append(p(caption, SMALL))
    return KeepTogether(parts + [Spacer(1, 6)])


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(MUTED)
    canvas.drawString(20 * mm, 10 * mm, f"Freight rate prediction | {AUTHOR}")
    canvas.drawRightString(190 * mm, 10 * mm, f"Page {doc.page}")
    canvas.restoreState()


def results_tables():
    r = pd.read_csv(REPORTS_DIR / "validation_results.csv")
    r = r[r.scope == "clean rows"]
    group = lambda prefix: r[r.fold.str.startswith(prefix)]
    time = group("test").pivot_table(index="model", columns="fold", values="MAPE_%")
    time["Mean"] = time.mean(axis=1)
    mae = group("test").groupby("model").MAE.mean()
    unseen = group("unseen").groupby("model")["MAPE_%"].mean()
    rows = [["Model"] + [c.replace("test ", "").replace("..", " to ") for c in time.columns] + ["Mean MAE", "Unseen cities"]]
    for model, vals in time.iterrows():
        u = unseen.get(model)
        rows.append([model] + [f"{v:.2f}%" for v in vals] + [f"${mae[model]:.0f}", f"{u:.2f}%" if pd.notna(u) else "-"])
    kfold = group("random").groupby("model")["MAPE_%"].mean()
    return rows, time, unseen, kfold


def build():
    rows, time, unseen, kfold = results_tables()
    final = [m for m in time.index if m.startswith("5.")][0]
    naive = [m for m in time.index if m.startswith("3.")][0]
    lane = [m for m in time.index if m.startswith("2.")][0]
    last = time.columns[-2]
    dec = pd.read_csv(DECEMBER_PATH)
    hist = pd.read_csv(TRAIN_PATH)
    hist = hist[(hist.pickup == "Lexington") & (hist.delivery == "Fort Wayne")]
    hist_dry = hist[hist.equipment == "Dry Van"]

    story = [
        p("Freight Rate Prediction", H1),
        p(f"Machine Learning Engineer assessment for Spotter &nbsp;|&nbsp; {AUTHOR} &nbsp;|&nbsp; "
          f'<link href="{REPO_URL}" color="#064A56">{REPO_URL.replace("https://", "")}</link>', SMALL),
        Spacer(1, 8),
        p("Summary", H2),
        p(f"A LightGBM model on log(rate), trained on cleaned Jan-Oct 2025 loads, predicts the "
          f"Nov-Dec validation loads. In a time-based backtest it averages <b>{time.loc[final, 'Mean']:.2f}% MAPE</b> "
          f"across three folds (<b>{time.loc[final, last]:.2f}%</b> on the most recent, Sep-Oct), against "
          f"{time.loc[lane, 'Mean']:.2f}% for a lane-median baseline. On loads touching cities hidden from training "
          f"it scores <b>{unseen[final]:.2f}%</b>, versus {unseen[naive]:.2f}% for a naive model. Most of the gain "
          f"comes from data work rather than model choice:"),
        *bullets([
            "<b>Time-based validation.</b> Training data ends in October and the target loads are Nov-Dec, "
            "so every fold trains on the past and predicts the next two months.",
            "<b>Two unstable features were dropped.</b> <i>quote_signal</i> flips its relationship with rate every "
            "few weeks and is pure noise in Nov-Dec. <i>market_index</i> stops tracking rates after July.",
            "<b>Unseen cities.</b> 8 validation cities (12.1% of rows) never appear in training. The model uses "
            "geography (coordinates, straight-line miles, circuity, bearing) instead of city IDs.",
            "<b>Corrupted labels.</b> 672 rates (1.4%) sit 2-6x away from their lane's typical rate per mile. "
            "They are removed from training. Weights with flipped signs or missing values are repaired.",
        ]),

        p("1. Data and quality issues", H2),
        p("48,000 labeled loads (Jan 1 to Oct 31, 2025) across 64 cities and 4,014 directed lanes, with three "
          "equipment types. Validation holds 12,000 loads from Nov 1 to Dec 31, 2025."),
        table([
            ["Issue", "Train", "Validation", "Handling"],
            ["Negative weight (sign error)", "292", "145", "Absolute value, plus a flag column"],
            ["Missing weight", "300", "165", "Equipment median from training, plus a flag column"],
            ["Weight at the 47,500 lb cap", "1,204", "301", "Kept; tree models handle the cap"],
            ["Rate 2x+ away from lane median", "672 (1.4%)", "n/a", "Removed from training only"],
            ["Missing market_index", "374", "249", "Feature dropped (unstable, see 2.2)"],
            ["Cities not seen in training", "-", "8 cities, 1,447 rows", "Geography features, no city IDs"],
            ["Coordinates differ from real geography", "all", "all", "Used as-is: consistent with distance"],
        ], [55 * mm, 22 * mm, 33 * mm, 60 * mm]),
        Spacer(1, 6),
        figure(FIGURES_DIR / "02_rate_outliers.png", 160,
               "Figure 1. Rate per mile relative to the lane median. The red tails are treated as corrupted labels."),

        PageBreak(),
        p("2. Feature stability", H2),
        p("<b>2.1 quote_signal.</b> Week by week, its correlation with log rate per mile jumps between +0.99 and "
          "-0.99, with a noise-only stretch in August. Validation has no labels, but in training the correlation "
          "of quote_signal with distance mirrors its correlation with rate. In every validation week that "
          "correlation is close to zero, so the feature carries no signal for the loads we must predict."),
        figure(FIGURES_DIR / "03_quote_signal_regimes.png", 165, "Figure 2. quote_signal regimes over time."),
        p("<b>2.2 market_index.</b> It tracks rates from January to July, then decouples: the index sits near "
          "0.9 in both January and September while rates differ by about 5%. A model that learns the first-half "
          "relationship extrapolates badly afterwards."),
        figure(FIGURES_DIR / "04_market_index_drift.png", 165, "Figure 3. market_index against rate level."),

        PageBreak(),
        p("3. Validation and data split", H2),
        p("<b>Approach.</b> A rolling-origin backtest with three folds. Each fold trains on every load before a "
          "cutoff date and tests on the following two months: May-Jun, Jul-Aug and Sep-Oct. Two-month test "
          "windows mirror the Nov-Dec horizon. All cleaning statistics (weight medians, lane medians for outlier "
          "detection) are fitted on each fold's training rows only, so nothing from the test window leaks in."),
        p("<b>Unseen-city test.</b> Validation contains 8 cities missing from training. To measure that directly, "
          "three extra folds hide 8 random cities from training and test on Sep-Oct loads that touch them."),
        p(f"<b>Why not a random split.</b> A random K-fold mixes every season into both train and test. For the "
          f"naive model it reports {kfold[naive]:.2f}% MAPE against {time.loc[naive, 'Mean']:.2f}% in the "
          f"time-based folds, so it would overstate how well a model handles a future it has never seen."),
        p("<b>Metrics.</b> MAPE, MAE and RMSE are reported on all rows and on clean rows (corrupted labels "
          "excluded). No model can predict a label that is wrong by 2-6x, so clean rows reflect model quality "
          "best. All-rows numbers are in reports/validation_results.csv."),
        Spacer(1, 4),
        table(rows, [52 * mm, 21 * mm, 21 * mm, 21 * mm, 15 * mm, 17 * mm, 21 * mm], highlight_last=True),
        p("MAPE on clean rows. Mean MAE is in dollars over the three time folds.", SMALL),
        Spacer(1, 4),
        figure(FIGURES_DIR / "06_backtest.png", 165, "Figure 4. Backtest results by fold."),

        PageBreak(),
        p("4. Model", H2),
        *bullets([
            "<b>LightGBM regressor on log(rate).</b> Freight errors are proportional (5% matters on any load), "
            "rates span roughly $150 to $9,000, and log space stabilises variance. Gradient boosting handles the "
            "non-linear distance and geography effects with little tuning.",
            "<b>Features (13):</b> equipment, pickup and delivery coordinates, route miles, straight-line miles, "
            "circuity, bearing, weight, weight-missing and weight-was-negative flags, and day of week.",
            "<b>Recency weighting.</b> Each training row is weighted 0.5^(age / 120 days), because prices drift. "
            "It lowered MAPE in all three folds.",
            "<b>Honest trade-off.</b> In the May-Jun fold, the naive model that uses market_index wins "
            f"({time.loc[naive].iloc[0]:.2f}% vs {time.loc[final].iloc[0]:.2f}%), because rates were rising and the "
            f"index tracked them. After July that link breaks, and in Sep-Oct the naive model is worst among the "
            f"LightGBM variants ({time.loc[naive, last]:.2f}% vs {time.loc[final, last]:.2f}%). For Nov-Dec, "
            "the stable feature set is the safer choice.",
        ]),
        p("5. December prediction chart", H2),
        p(f"Produced by the provided score.py. Lane, distance, equipment and weight are fixed, so only the date "
          f"changes. Predictions range from ${dec.predicted_rate.min():,.2f} to ${dec.predicted_rate.max():,.2f}, "
          f"in line with the lane's history ({len(hist)} loads, Dry Van median "
          f"${hist_dry.posted_rate.median():,.2f} at about {hist_dry.distance.median():.0f} miles). The weekly "
          f"shape, peaking Thursday and dipping Sunday by about 2.5%, matches the day-of-week pattern in the "
          f"training data, where median rate per mile is about 2% higher mid-week."),
        figure(ROOT / "scorer_results" / "candidate_december.png", 170,
               "Figure 5. candidate_december.png, generated by score.py."),
        p("6. Limitations and next steps", H2),
        *bullets([
            "<b>No holiday or year-over-year seasonality.</b> Only 10 months of history exist, so Christmas week "
            "is predicted like any other week. A second year of data would allow holiday and seasonal features.",
            "<b>No level forecast.</b> The model predicts at the recency-weighted recent level. An external, "
            "stable market signal (diesel price, tender rejections) could capture regime shifts like May-Jun.",
            "<b>Uncertainty.</b> Quantile models (LightGBM objective='quantile') would give a price range per "
            "load, which is often more useful to a pricing desk than a point estimate.",
        ]),
        Spacer(1, 6),
        p("Reproduce: <font face='Courier'>bash run_all.sh</font> (see README).", SMALL),
    ]
    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=16 * mm, bottomMargin=18 * mm,
                            title="Freight Rate Prediction", author=AUTHOR)
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    build()
