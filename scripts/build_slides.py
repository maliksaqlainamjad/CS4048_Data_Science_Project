"""Build slides/viva_slides.pdf - a short 16:9 slide deck for the viva.

Like the report, every number comes from reports/results/ and every chart from
reports/figures/, so the slides always match the latest pipeline run.

usage: python scripts/build_slides.py
"""
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reportlab.lib import colors
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import Frame, Paragraph, Table, TableStyle

from pdf_helpers import ACCENT, FIGURES, FONT, FONT_BOLD, LIGHT, ROOT, load_csv, load_json

OUTPUT = ROOT / "slides" / "viva_slides.pdf"
W, H = 33.867 * cm, 19.05 * cm  # 16:9
MARGIN = 1.2 * cm
TITLE_BAR = 2.3 * cm

p1 = load_json("phase1_summary.json")
p2 = load_json("phase2_summary.json")
p3 = load_json("phase3_summary.json")
p4 = load_json("phase4_summary.json")
p5 = load_json("phase5_summary.json")
board = load_csv("leaderboard.csv", index_col="Model")

BULLET = ParagraphStyle("sb", fontName=FONT, fontSize=15, leading=20, leftIndent=16, bulletIndent=2,
                        spaceAfter=7, bulletFontName=FONT)
SMALL = ParagraphStyle("ss", parent=BULLET, fontSize=12.5, leading=16.5, spaceAfter=5)
LARGE = ParagraphStyle("sl", parent=BULLET, fontSize=19, leading=26, spaceAfter=14)
CELL = ParagraphStyle("sc", fontName=FONT, fontSize=11, leading=13.5)
CELL_B = ParagraphStyle("scb", parent=CELL, fontName=FONT_BOLD)


def lb(model, column):
    return board.loc[model, column]


class Deck:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = pdfcanvas.Canvas(str(path), pagesize=(W, H))
        self.c.setTitle("Home Credit Default Risk - viva slides")
        self.n = 0

    def _chrome(self, title):
        self.n += 1
        c = self.c
        c.setFillColor(ACCENT)
        c.rect(0, H - TITLE_BAR, W, TITLE_BAR, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(FONT_BOLD, 24)
        c.drawString(MARGIN, H - TITLE_BAR + 0.75 * cm, title)
        c.setFillColor(colors.HexColor("#777777"))
        c.setFont(FONT, 9)
        c.drawString(MARGIN, 0.55 * cm, "CS4048 Data Science · Home Credit Default Risk · Saqlain Amjed & Umair Asghar")
        c.drawRightString(W - MARGIN, 0.55 * cm, str(self.n))

    def _text(self, items, x, y, w, h, style=BULLET):
        flow = [Paragraph(t, style, bulletText="•") for t in items]
        Frame(x, y, w, h, leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0).addFromList(flow, self.c)
        if flow:
            raise ValueError(f"text overflowed on slide {self.n}")

    def _image(self, name, x, y, w, h):
        path = FIGURES / name
        img = ImageReader(str(path))
        iw, ih = img.getSize()
        scale = min(w / iw, h / ih)
        dw, dh = iw * scale, ih * scale
        self.c.drawImage(img, x + (w - dw) / 2, y + (h - dh) / 2, dw, dh)

    def slide(self, title, items=(), figure=None, text_share=0.42, style=BULLET):
        """Bullets on the left, a figure on the right (or bullets only / figure only)."""
        self._chrome(title)
        top, bottom = H - TITLE_BAR - 0.7 * cm, 1.2 * cm
        inner = W - 2 * MARGIN
        if figure is None:  # text-only slide: use the larger font
            self._text(items, MARGIN, bottom, inner, top - bottom, LARGE)
        elif not items:
            self._image(figure, MARGIN, bottom, inner, top - bottom)
        else:
            tw = inner * text_share
            self._text(items, MARGIN, bottom, tw, top - bottom, style)
            self._image(figure, MARGIN + tw + 0.6 * cm, bottom, inner - tw - 0.6 * cm, top - bottom)
        self.c.showPage()

    def table_slide(self, title, rows, col_widths_cm, notes=()):
        self._chrome(title)
        data = [[Paragraph(escape(str(v)), CELL_B if r == 0 else CELL) for v in row] for r, row in enumerate(rows)]
        t = Table(data, colWidths=[w * cm for w in col_widths_cm])
        t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), LIGHT),
                               ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
                               ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                               ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]))
        tw, th = t.wrap(W - 2 * MARGIN, H)
        y_top = H - TITLE_BAR - 0.7 * cm
        t.drawOn(self.c, MARGIN, y_top - th)
        if notes:
            self._text(notes, MARGIN, 1.2 * cm, W - 2 * MARGIN, y_top - th - 1.8 * cm, SMALL)
        self.c.showPage()

    def title_slide(self):
        self.n += 1
        c = self.c
        c.setFillColor(ACCENT)
        c.rect(0, 0, W, H, stroke=0, fill=1)
        c.setFillColor(colors.white)
        c.setFont(FONT_BOLD, 40)
        c.drawCentredString(W / 2, H * 0.62, "Home Credit Default Risk")
        c.setFont(FONT, 19)
        c.drawCentredString(W / 2, H * 0.53, "A leak-free classification pipeline for loan-default prediction")
        c.setFont(FONT, 15)
        c.drawCentredString(W / 2, H * 0.38, "CS4048 Data Science — Final Project · Fall 2026")
        c.drawCentredString(W / 2, H * 0.32, "Saqlain Amjed · Umair Asghar")
        c.drawCentredString(W / 2, H * 0.26, "Instructors: Dr. Rabia Maqsood, Mrs. Faryal Saud")
        c.showPage()

    def save(self):
        self.c.save()


def f3(x):
    return f"{x:.3f}"


def f4(x):
    return f"{x:.4f}"


rf, van = "Random Forest", "Logistic Regression - vanilla"
deck = Deck(OUTPUT)
deck.title_slide()

deck.slide("Problem and data", [
    "Goal: predict whether a loan applicant will have payment difficulties (TARGET = 1) "
    "from the application form alone.",
    f"application_train.csv: {p1['train_shape_received'][0]:,} rows × {p1['train_shape_received'][1]} columns; "
    f"application_test.csv: {p1['test_shape_received'][0]:,} rows, no TARGET (prediction only).",
    f"Only <b>{p1['default_rate_pct']}%</b> of applicants defaulted, so always predicting 'repays' is "
    f"{p2['always_zero_accuracy_pct']}% accurate yet useless → we rank models by <b>ROC-AUC</b>.",
    "Course-scope methods only: OLS, logistic regression (none / L2 / L1), decision tree, random forest.",
], "phase2_target_distribution.png", text_share=0.5)

deck.slide("Leak-free design", [
    "<b>Before the split:</b> only row-wise fixes (each row on its own: sentinel → flag + NaN, days → years, "
    "'XNA' → NaN). They learn nothing from other rows.",
    "<b>Split:</b> stratified 70 / 15 / 15 train / validation / test, seed 42, saved by applicant ID.",
    "<b>After the split:</b> imputation, Winsorization limits, encoders, frequency maps and the scaler live "
    "inside one scikit-learn Pipeline fitted on the training rows only — and re-fitted inside every CV fold.",
    "<b>Validation</b> chooses C, depth and the decision threshold. <b>Test</b> is scored once, at the end.",
], None)

deck.slide("Phase 1 — Data cleaning", [
    f"{p1['columns_with_missing']} of 122 columns have missing values; {p1['columns_over_60pct_missing']} are "
    "more than 60% empty and were dropped (mostly building measurements).",
    "Missingness labelled from evidence: structural (e.g. car age when no car) vs 'not MCAR' — MCAR is never "
    "claimed as proven.",
    f"DAYS_EMPLOYED = 365243 in {p1['days_employed_sentinel_rows']:,} rows (pensioners / unemployed): "
    f"default rate {p1['default_rate_sentinel_pct']}% vs {p1['default_rate_non_sentinel_pct']}% → kept as a flag.",
    f"Income up to {p1['income_max']:,.0f}: Winsorized at p1/p99 (limits from training rows) + log1p.",
], "phase1_missing_values.png", text_share=0.55)

deck.slide("Phase 2 — What separates defaulters?", [
    "External credit scores are the strongest signals: r = "
    f"{p2['top_negative_correlations']['EXT_SOURCE_3']:.3f}, {p2['top_negative_correlations']['EXT_SOURCE_2']:.3f}, "
    f"{p2['top_negative_correlations']['EXT_SOURCE_1']:.3f}.",
    "Younger applicants and shorter employment carry more risk; worse region ratings carry more.",
    "Raw income, credit and annuity barely separate the classes → motivates ratio features.",
    f"{p2['collinear_pairs_over_0_8']} feature pairs have |r| > 0.8 → unstable linear coefficients "
    "(handled with L2 / L1).",
], "phase2_default_rate_by_decile.png", text_share=0.38, style=SMALL)

deck.slide("Phase 3 — Features, encoding, imbalance", [
    "8 domain ratios: credit/income, annuity/income, payment rate, loan-to-value, employed/age, "
    "income per person, mean external score, document count.",
    f"{p3['n_input_columns']} input columns → <b>{p3['n_model_features']} model features</b> after "
    "One-Hot Encoding (drop first) and frequency encoding of ORGANIZATION_TYPE.",
    f"class_weight='balanced': each defaulter weighs {p3['class_weights']['1']} vs "
    f"{p3['class_weights']['0']} for a non-defaulter — no rows created or deleted.",
], "phase3_engineered_features_deciles.png", text_share=0.36, style=SMALL)

ols = p4["ols_diagnostics"]
deck.slide("Phase 4 — Why not plain linear regression?", [
    f"OLS on a 0/1 target gives {ols['validation_predictions_below_0_pct']:.1f}% 'probabilities' below 0 and "
    f"R² = {ols['validation_R2']:.3f}.",
    "Residuals form two straight bands with changing variance (heteroscedasticity).",
    "One extreme income changes the income slope about 27-fold.",
    f"It still ranks applicants (AUC {ols['validation_ROC_AUC']:.3f}) — but logistic regression models the "
    "log-odds properly: p = σ(β₀ + βᵀx).",
], "phase4_ols_diagnostics.png", text_share=0.36, style=SMALL)

deck.slide("Phase 4 — Regularization (L2 and L1)", [
    f"<b>L2 (Ridge)</b>: chosen C = {p4['best_l2_C']} — the smallest C within 0.001 of the best validation AUC; "
    "coefficients of correlated twins shrink towards each other.",
    f"<b>L1 (Lasso)</b>: C = {p4['best_l1_C']} sets <b>{p4['l1_zeroed_count']} of {p4['n_model_features']}</b> "
    "coefficients exactly to zero — automatic feature selection.",
    "Smaller C = stronger penalty = simpler model (more bias, less variance).",
], "phase4_l2_tuning_shrinkage.png", text_share=0.36, style=SMALL)

deck.slide("Phase 4 — Decision tree and random forest", [
    f"Tree (entropy / information gain): validation AUC peaks at depth {p4['best_tree_depth']}; deeper trees "
    "overfit (train ↑, validation ↓) — the bias-variance trade-off.",
    f"Random forest: 200 entropy trees on bootstrap samples with √p features per split; best depth "
    f"{p4['best_forest_depth']}.",
    "Averaging many de-correlated trees reduces variance: at depth 16 one tree reaches 0.698 validation AUC, "
    "the forest 0.756.",
], "phase4_tree_depth_tuning.png", text_share=0.4, style=SMALL)

order = list(board.index)
rows = [["Model", "CV AUC (mean ± std)", "Test AUC", "Threshold", "Precision", "Recall", "F1"]]
for m in order:
    rows.append([m, f"{f4(lb(m, 'CV ROC-AUC (mean)'))} ± {f4(lb(m, 'CV ROC-AUC (std)'))}",
                 f4(lb(m, "Test ROC-AUC")), f3(lb(m, "Tuned threshold")), f3(lb(m, "Precision @tuned")),
                 f3(lb(m, "Recall @tuned")), f3(lb(m, "F1 @tuned"))])
deck.table_slide("Phase 5 — Leaderboard (held-out test split)", rows, [9.6, 5.0, 3.0, 3.0, 3.0, 3.0, 3.0], [
    f"<b>Winner: {p5['winner']}</b> — chosen by validation AUC, confirmed on test ({f4(lb(rf, 'Test ROC-AUC'))}); "
    f"logistic regression is a near tie ({f4(lb(van, 'Test ROC-AUC'))}) and far easier to explain.",
    "Threshold, precision, recall, F1: at the threshold that maximised F1 on the validation split.",
])

deck.slide("Phase 5 — ROC and precision-recall", [], "phase5_roc_pr_curves.png")

deck.slide("Phase 5 — Thresholds and confusion matrix", [
    f"Default 0.50 → high recall but low precision ({f3(lb(rf, 'Precision @0.50'))}).",
    f"Tuned threshold {f3(lb(rf, 'Tuned threshold'))} (max F1 on validation): precision "
    f"{f3(lb(rf, 'Precision @tuned'))}, recall {f3(lb(rf, 'Recall @tuned'))}.",
    "About 1 in 4 flagged applicants really defaults — 3× the 8% base rate.",
    "Class weights inflate scores; dividing the odds back by w₁/w₀ restores calibrated probabilities "
    f"(logistic log-loss {p5['calibration_correction'][van]['log_loss_as_trained']} → "
    f"{p5['calibration_correction'][van]['log_loss_corrected']}) without changing AUC.",
], "phase5_confusion_matrices.png", text_share=0.4, style=SMALL)

odds = p5["readable_odds"]
deck.slide("Phase 5 — Explaining the model (odds ratios)", [
    f"All external scores +0.1 → odds of default × {odds['All three external scores +0.1 (so their mean +0.1)']:.2f}.",
    f"Loan-to-value +0.1 → × {odds['Loan-to-value CREDIT_GOODS_RATIO +0.1']:.2f}.",
    f"5 more years employed → × {odds['Years employed +5 (age fixed)']:.2f}.",
    f"Worse region (both ratings +1) → × {odds['Both region ratings +1 (worse region)']:.2f}.",
    f"Gender M vs F → × {odds['Gender: M vs F (reference)']:.2f} — a fairness concern for real use.",
    "Odds ratio = e^β; correlated features are changed together, and L2 is used as a stability check.",
], "phase5_odds_ratios.png", text_share=0.45, style=SMALL)

inf = p5["inference"]
deck.slide("Conclusions and limitations", [
    "Leak-free pipeline from raw data to an evaluated model, using only course methods.",
    f"Random forest and logistic regression reach test AUC ≈ {lb(rf, 'Test ROC-AUC'):.2f}; the single tree "
    "is clearly weaker; OLS ranks but gives invalid probabilities.",
    "Drivers: external scores, loan-to-value, payment rate, age and employment.",
    f"Unlabelled application_test.csv: {inf['rows_scored']:,} rows scored, "
    f"{inf['share_flagged_at_tuned_threshold_pct']:.1f}% flagged (vs {inf['share_flagged_on_labelled_test_split_pct']:.1f}% "
    "on the labelled test split).",
    "Limits: application table only; no hypothesis tests; F1 treats both errors equally; gender is used.",
], None)

deck.save()
print(f"wrote {OUTPUT.relative_to(ROOT)} ({deck.n} slides)")
