"""Draw the figures and typeset the two-column paper from results/results.json.

Usage:  python -P src/build_paper.py
To put your name on the paper, edit the AUTHOR block below and run again.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame, FrameBreak, Image,
                                KeepTogether, NextPageTemplate, PageTemplate, Paragraph,
                                Spacer, Table, TableStyle)

# ------------------------------------------------------------------ AUTHOR
AUTHOR = [("Umar Sani", "24FA-038-CS"), ("Umair Jan", "24FA-009-CS"),
          ("Muhammad Ahsan", "24FA-059-CS"), ("Muhammad Ahmad", "24FA-050-CS"),
          ("Muhammad Anas Shaikh", "24FA-004-CS"), ("Muhammad Bilal", "24FA-036-CS"),
          ("Muhammad Saad Mehmood", "23FA-009-CS")]
DEPARTMENT = "Department of Computer Science"
CODE_LINK = "https://github.com/Ahsan090/naive-bayes-ids-statistics"

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "results" / "results.json").read_text())
FIG = ROOT / "paper" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "paper" / "Group1_Naive_Bayes_Intrusion_Detection.pdf"

SHORT = ["Benign", "slowloris", "Slowhttp", "Hulk", "GoldenEye", "Heartbleed"]
CLASSES = ["BENIGN", "DoS slowloris", "DoS Slowhttptest", "DoS Hulk",
           "DoS GoldenEye", "Heartbleed"]
LABEL = {"Majority": "Majority class", "GNB": "GNB", "GNB-log": "GNB-log",
         "BNB-zero": "BNB-zero", "BNB-median": "BNB-median", "MNB-raw": "MNB-raw",
         "MNB-scaled": "MNB-scaled", "CatNB-decile": "CatNB-decile"}
NB = [m for m in LABEL if m != "Majority"]
H = R["holdout"]
BLUE, ORANGE, GREEN, GREY = "#2a5db0", "#d9730d", "#2e8b57", "#8a8a8a"

plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300})


def save(fig, name):
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / name)
    plt.close(fig)
    return FIG / name


# ------------------------------------------------------------------ figures
def fig_pipeline():
    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)

    def box(x, y, w, text, fc="#eef2fa"):
        ax.add_patch(plt.matplotlib.patches.FancyBboxPatch(
            (x, y), w, 1.25, boxstyle="round,pad=0.08", fc=fc, ec="#33507f", lw=0.7))
        ax.text(x + w / 2, y + 0.62, text, ha="center", va="center", fontsize=7)

    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops={"arrowstyle": "->", "lw": 0.7})

    box(2, 8.5, 6, f"CIC-IDS2017 Wednesday file\n{R['n_raw']:,} flows, 6 classes")
    box(0.1, 6.2, 4.4, "Study A: reproduction\nduplicates kept, 16 features", "#fdf0e3")
    box(5.5, 6.2, 4.4, f"Study B: cleaned data\n{R['n_clean']:,} flows, {R['n_features']} features")
    box(5.5, 3.9, 4.4, "7 Naive Bayes variants\n+ majority baseline")
    box(5.5, 1.6, 4.4, "70/30 hold-out and\n10-fold cross-validation")
    box(0.1, 1.6, 4.4, "McNemar, Friedman,\ncorrected t, bootstrap, Wilson", "#e9f5ee")
    arrow((3.5, 8.4), (2.5, 7.55))
    arrow((6.5, 8.4), (7.5, 7.55))
    arrow((7.7, 6.1), (7.7, 5.25))
    arrow((7.7, 3.8), (7.7, 2.95))
    arrow((5.4, 2.22), (4.6, 2.22))
    return save(fig, "fig1_pipeline.png")


def fig_scores():
    fig, ax = plt.subplots(figsize=(3.4, 2.35))
    names = list(LABEL)
    x = np.arange(len(names))
    for off, key, col, lab in ((-0.27, "accuracy", BLUE, "Accuracy"),
                               (0.0, "balanced_accuracy", ORANGE, "Balanced accuracy"),
                               (0.27, "mcc", GREEN, "MCC")):
        v = np.array([H[n][key] for n in names])
        ax.bar(x + off, v, 0.27, color=col, label=lab)
    ax.axhline(H["Majority"]["accuracy"], color=GREY, ls="--", lw=0.8)
    ax.set_xticks(x, [LABEL[n].replace(" class", "") for n in names], rotation=35, ha="right")
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.legend(frameon=False, ncol=3, loc="upper center", fontsize=7)
    return save(fig, "fig2_scores.png")


def fig_confusion():
    fig, axes = plt.subplots(2, 2, figsize=(3.4, 3.55))
    for ax, name in zip(axes.ravel(), ["GNB", "GNB-log", "MNB-scaled", "CatNB-decile"]):
        cm = np.array(H[name]["cm"], float)
        p = cm / cm.sum(1, keepdims=True)
        ax.imshow(p, cmap="Blues", vmin=0, vmax=1)
        for i in range(6):
            for j in range(6):
                if p[i, j] >= 0.005:
                    ax.text(j, i, f"{100 * p[i, j]:.0f}", ha="center", va="center",
                            fontsize=5.5, color="white" if p[i, j] > 0.5 else "black")
        ax.set_title(name, fontsize=8)
        ax.set_xticks(range(6), SHORT, rotation=90, fontsize=5.5)
        ax.set_yticks(range(6), SHORT, fontsize=5.5)
    return save(fig, "fig3_confusion.png")


def fig_features():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ks = R["feature_study"]["k"]
    for (name, v), col, mk in zip(R["feature_study"]["macro_f1"].items(),
                                  [BLUE, ORANGE, GREY, "#8e44ad", GREEN], "osv^D"):
        ax.plot(ks, v, marker=mk, ms=3, lw=1, color=col, label=name)
    ax.set_xlabel("Number of features kept (ranked by Cramér's V)")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 0.95)
    ax.legend(frameon=False, ncol=3, fontsize=6.5, loc="upper center")
    return save(fig, "fig4_features.png")


def fig_calibration():
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    x = np.arange(len(NB))
    ax.bar(x - 0.2, [H[n]["mean_confidence"] for n in NB], 0.4, color=ORANGE,
           label="Mean predicted probability")
    ax.bar(x + 0.2, [H[n]["accuracy"] for n in NB], 0.4, color=BLUE, label="Actual accuracy")
    ax.set_xticks(x, NB, rotation=35, ha="right")
    ax.set_ylim(0, 1.25)
    ax.set_yticks(np.arange(0, 1.01, 0.25))
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=7)
    return save(fig, "fig5_calibration.png")


def ppv(model, prior):
    t, f = H[model]["detection_rate"], H[model]["false_alarm_rate"]
    return t * prior / (t * prior + f * (1 - prior))


def fig_baserate():
    fig, ax = plt.subplots(figsize=(3.4, 2.0))
    prior = np.logspace(-4, np.log10(0.5), 200)
    for name, col in (("CatNB-decile", GREEN), ("MNB-scaled", "#8e44ad"),
                      ("GNB-log", ORANGE), ("GNB", BLUE)):
        ax.plot(prior, ppv(name, prior), color=col, lw=1.1, label=name)
    ax.axvline(1 - R["class_counts_clean"][0] / R["n_clean"], color=GREY, ls=":", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("Prior probability that a flow is an attack, π (log scale)")
    ax.set_ylabel("P(attack | alarm)")
    ax.legend(frameon=False, fontsize=7)
    return save(fig, "fig6_baserate.png")


def fig_folds():
    fig, ax = plt.subplots(figsize=(3.4, 2.1))
    ax.boxplot([R["cv"][n]["mcc"] for n in NB], widths=0.55,
               medianprops={"color": ORANGE}, flierprops={"markersize": 3})
    ax.set_xticks(range(1, len(NB) + 1), NB, rotation=35, ha="right")
    ax.set_ylabel("MCC per fold")
    return save(fig, "fig7_folds.png")


# ------------------------------------------------------------------ typesetting
for tag, file in (("T", "times.ttf"), ("TB", "timesbd.ttf"), ("TI", "timesi.ttf"),
                  ("TBI", "timesbi.ttf")):
    pdfmetrics.registerFont(TTFont(tag, "C:/Windows/Fonts/" + file))
pdfmetrics.registerFontFamily("T", normal="T", bold="TB", italic="TI", boldItalic="TBI")

PW, PH = A4
ML = 0.62 * inch
MB = 0.75 * inch
MT = 0.65 * inch
GAP = 0.22 * inch
CW = (PW - 2 * ML - GAP) / 2
TITLE_H = 2.15 * inch

body = ParagraphStyle("body", fontName="T", fontSize=10, leading=11.6, alignment=TA_JUSTIFY,
                      firstLineIndent=10)
first = ParagraphStyle("first", parent=body, firstLineIndent=0)
absst = ParagraphStyle("abs", parent=first, fontName="TB", fontSize=9, leading=10.4, spaceAfter=4)
h1 = ParagraphStyle("h1", fontName="T", fontSize=10, leading=12, alignment=TA_CENTER,
                    spaceBefore=8, spaceAfter=4)
h2 = ParagraphStyle("h2", fontName="TI", fontSize=10, leading=12, alignment=TA_LEFT,
                    spaceBefore=5, spaceAfter=2)
cap = ParagraphStyle("cap", fontName="T", fontSize=8, leading=9.4, alignment=TA_JUSTIFY,
                     spaceBefore=2, spaceAfter=7)
tcap = ParagraphStyle("tcap", parent=cap, alignment=TA_CENTER, spaceAfter=3, spaceBefore=4)
cell = ParagraphStyle("cell", fontName="T", fontSize=8, leading=9.2)
ref = ParagraphStyle("ref", fontName="T", fontSize=8, leading=9.3, leftIndent=16,
                     firstLineIndent=-16, alignment=TA_LEFT, spaceAfter=1.2)
eq = ParagraphStyle("eq", fontName="TI", fontSize=10, leading=14, alignment=TA_CENTER,
                    spaceBefore=3, spaceAfter=3)

S = []


def P(text, style=body):
    S.append(Paragraph(text, style))


def section(text):
    S.append(CondPageBreak(0.9 * inch))
    S.append(Paragraph(text.upper(), h1))


def sub(text):
    S.append(CondPageBreak(0.7 * inch))
    S.append(Paragraph(text, h2))


def equation(text, num):
    S.append(Table([[Paragraph(text, eq), Paragraph(f"({num})", cell)]],
                   colWidths=[CW - 24, 24],
                   style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                          ("LEFTPADDING", (0, 0), (-1, -1), 0),
                          ("RIGHTPADDING", (0, 0), (-1, -1), 0)]))


def table(caption, rows, widths, num, align="RIGHT"):
    data = [[Paragraph(f"<b>{c}</b>" if i == 0 else str(c), cell) if j == 0 or i == 0
             else str(c) for j, c in enumerate(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * CW for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("FONT", (0, 1), (-1, -1), "T", 8), ("ALIGN", (1, 1), (-1, -1), align),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 0.8, colors.black),
        ("LINEBELOW", (0, 0), (-1, 0), 0.5, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), 0.8, colors.black),
        ("LEFTPADDING", (0, 0), (-1, -1), 2), ("RIGHTPADDING", (0, 0), (-1, -1), 2),
        ("TOPPADDING", (0, 0), (-1, -1), 1), ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5)]))
    S.append(KeepTogether([Paragraph(f"TABLE {num}. {caption}", tcap), t, Spacer(1, 7)]))


def figure(path, caption, num):
    w, h = plt.imread(path).shape[1], plt.imread(path).shape[0]
    S.append(KeepTogether([Image(str(path), width=CW, height=CW * h / w),
                           Paragraph(f"Fig. {num}. {caption}", cap)]))


def pct(x, d=1):
    return f"{100 * x:.{d}f}"


def build():
    f1, f2, f3 = fig_pipeline(), fig_scores(), fig_confusion()
    f4, f5, f6 = fig_features(), fig_calibration(), fig_baserate()
    f7 = fig_folds()
    rep = R["reproduction"]["models"]
    A = R["assumptions"]
    cv = R["cv"]
    mc = R["mcnemar"]
    fr = R["friedman"]

    # ---- title block
    S.append(Paragraph("Do the Assumptions Explain the Accuracy? A Statistical Re-evaluation "
                       "of Naive Bayes Variants for Network Intrusion Detection",
                       ParagraphStyle("t", fontName="TB", fontSize=17, leading=20,
                                      alignment=TA_CENTER, spaceAfter=10)))
    au = ParagraphStyle("a", fontName="T", fontSize=10, leading=11.5, alignment=TA_CENTER)
    cells = [Paragraph(f"{n}<br/><font size=8.5>{r}</font>", au) for n, r in AUTHOR]
    grid = [cells[i:i + 4] for i in range(0, len(cells), 4)]
    grid[-1] += [""] * (4 - len(grid[-1]))
    S.append(Table(grid, colWidths=[(PW - 2 * ML) / 4] * 4,
                   style=[("VALIGN", (0, 0), (-1, -1), "TOP")]))
    S.append(Paragraph(DEPARTMENT, au))
    S.append(FrameBreak())
    S.append(NextPageTemplate("later"))

    P("<i>Abstract</i>—A recent preprint compared Gaussian, Bernoulli and Multinomial Naive "
      "Bayes for intrusion detection and concluded that each variant’s distributional "
      "assumption is the main factor behind its accuracy. It reported accuracies without "
      "uncertainty estimates, significance tests or a baseline. We revisit that claim on the "
      f"CIC-IDS2017 Wednesday capture ({R['n_raw']:,} flows). We first reproduce the original "
      "setup, then repeat the comparison after removing duplicate records, using seven Naive "
      "Bayes variants, a majority-class baseline, a 70/30 hold-out and 10-fold "
      "cross-validation. Differences are examined with McNemar’s test, the Friedman test, a "
      "corrected resampled t-test with Holm adjustment, bootstrap and Wilson intervals, and "
      "Bayes’ theorem. The reported Gaussian accuracy is reproducible "
      f"({pct(rep['GNB']['accuracy'], 2)}%), but the published Gaussian confusion matrix "
      "implies a different value. On cleaned data, changing only how features are represented "
      f"moved Gaussian accuracy from {pct(H['GNB']['accuracy'])}% to "
      f"{pct(H['GNB-log']['accuracy'])}%. A categorical model on decile-binned features "
      f"performed best (accuracy {pct(H['CatNB-decile']['accuracy'])}%, Matthews correlation "
      f"{H['CatNB-decile']['mcc']:.3f}). The choice of variant matters, but so do "
      "preprocessing, data hygiene and the metric used; posterior probabilities were strongly "
      "overconfident.", absst)
    P("<i>Keywords</i>—Naive Bayes, intrusion detection, hypothesis testing, McNemar test, "
      "Friedman test, bootstrap, base-rate fallacy, CIC-IDS2017", absst)

    # ---- I
    section("I. Introduction and Background")
    P("An intrusion detection system (IDS) watches network traffic and raises an alarm when "
      "activity looks malicious. Deciding whether a flow is an attack is a problem of "
      "reasoning under uncertainty, which makes it a natural application of probability. Naive "
      "Bayes classifiers are attractive here because they train in a single pass over the data "
      "and their decisions follow directly from Bayes’ theorem.", first)
    P("For a flow with features <i>x</i> = (<i>x</i><sub>1</sub>, …, <i>x</i><sub>d</sub>) and "
      "class <i>c</i>, the classifier assumes the features are independent once the class is "
      "known, and selects")
    equation("ĉ = arg max<sub>c</sub> [ log P(c) + Σ<sub>j</sub> log P(x<sub>j</sub> | c) ]", 1)
    P("The variants differ only in the model used for P(<i>x</i><sub>j</sub> | <i>c</i>). That "
      "model concerns the distribution of each <i>feature within a class</i>. It says nothing "
      "about the distribution of the class labels, which are categories in every variant.", first)
    P("Ige and Kiekintveld [1] compared three variants and reported test accuracies of 81.69% "
      "(Gaussian), 69.9% (Bernoulli) and 31.2% (Multinomial), concluding that the assumption "
      "built into each variant is the single most important influence on performance. Their "
      "work is a useful starting point, but several questions remain open. No measure of "
      "sampling uncertainty or significance test accompanies the differences. No trivial "
      "baseline is given, although the classes are very unequal. The assumptions themselves "
      "are not tested against the data. The text also calls the data “KDD” while giving a "
      "shape of (692703, 79), which matches the Wednesday file of CIC-IDS2017 [2] rather than "
      "the older KDD Cup collection [3].")
    P("We therefore ask four questions. <b>RQ1:</b> Can the published results be reproduced? "
      "<b>RQ2:</b> Are the differences between variants statistically and practically "
      "significant? <b>RQ3:</b> Do the data satisfy the variants’ assumptions, and does "
      "changing the feature representation change the ranking? <b>RQ4:</b> What do the "
      "predicted probabilities and alarm rates mean in use?")
    P("The new work relative to [1] is the duplicate-free evaluation, four additional "
      "representations, direct tests of the assumptions, the inferential analysis and the "
      "probabilistic interpretation of alarms.")

    # ---- II
    section("II. Literature Review")
    sub("A. Why Naive Bayes can work when its assumption fails")
    P("Conditional independence rarely holds, yet Domingos and Pazzani [4] showed that the "
      "classifier can still be optimal under zero-one loss, because a correct decision only "
      "requires the right class to receive the largest score, not an accurate probability. "
      "Hand and Yu [5] reviewed theoretical and empirical reasons for the same robustness, "
      "including the low variance that comes from estimating few parameters. This implies "
      "that accuracy and probability quality should be measured separately. Niculescu-Mizil "
      "and Caruana [6] showed that Naive Bayes tends to push predicted probabilities toward 0 "
      "and 1.", first)
    sub("B. Event models and feature representation")
    P("McCallum and Nigam [7] distinguished the multinomial event model, which uses word "
      "counts, from the multivariate Bernoulli model, which records presence or absence. "
      "Rennie et al. [8] showed that transforming counts, for example with logarithms and "
      "normalisation, can largely repair weaknesses of the multinomial model on text. For "
      "continuous attributes, Dougherty et al. [9] found that discretisation often improves "
      "Naive Bayes over a single Gaussian per feature. Network flow features are durations, "
      "byte totals, rates and flags, which are not word counts; representation is therefore "
      "likely to matter.", first)
    sub("C. Intrusion detection data")
    P("The KDD Cup 99 data contain very many redundant records, which favours methods that "
      "learn the frequent ones [3]. CIC-IDS2017 was built to provide more modern traffic [2], "
      "but Engelen et al. [10] later found errors in traffic generation, flow construction and "
      "labelling. We use the originally released version because it is what the study under "
      "review appears to use, and we treat that choice as a limitation.", first)
    sub("D. Comparing classifiers and reading alarms")
    P("Dietterich [11] studied tests for comparing classifiers and found McNemar’s test [12] "
      "suitable when each model can be trained only once. Demšar [13] recommended rank-based "
      "tests such as Friedman’s across several data sets. Nadeau and Bengio [14] showed that "
      "the ordinary t-test on resampled scores understates variance because training sets "
      "overlap. For imbalanced problems, Chicco and Jurman [15] argued that the Matthews "
      "correlation coefficient (MCC) is more informative than accuracy or F1. Axelsson [16] "
      "showed that when attacks are rare, even a small false-alarm rate makes most alarms "
      "false. Our study brings these tools to the comparison in [1].", first)

    # ---- III
    section("III. Methodology")
    sub("A. Data")
    P("The file contains 79 columns: 78 numeric flow features and a label. Table I shows the "
      "six classes. We found "
      f"{R['n_duplicates']:,} rows that exactly repeat an earlier row. The classes are "
      "severely imbalanced; Heartbleed has only 11 records.", first)
    raw, clean = R["class_counts_raw"], R["class_counts_clean"]
    table("CLASS DISTRIBUTION BEFORE AND AFTER REMOVING DUPLICATES",
          [["Class", "Raw", "%", "Cleaned", "%"]] +
          [[c, f"{a:,}", f"{100 * a / R['n_raw']:.3f}", f"{b:,}", f"{100 * b / R['n_clean']:.3f}"]
           for c, a, b in zip(CLASSES, raw, clean)] +
          [["Total", f"{R['n_raw']:,}", "100", f"{R['n_clean']:,}", "100"]],
          [0.36, 0.18, 0.14, 0.18, 0.14], "I")
    figure(f1, "Design of the study.", 1)
    sub("B. Two studies")
    P("<b>Study A (reproduction)</b> keeps duplicates and uses a random 70/30 split. The "
      "figure in [1] labelled as a chi-square result shows code that keeps features whose "
      "absolute Pearson correlation with the integer class code exceeds 0.5. Applying that "
      f"rule returned {len(R['reproduction']['selected'])} features with the same coefficients "
      "as the published listing, so we used it.", first)
    P("<b>Study B (re-evaluation)</b> removes exact duplicates so identical flows cannot "
      "appear in both training and test data. We drop constant columns, one repeated column, "
      "and the destination port, which in this capture can identify the targeted service "
      f"instead of the behaviour of an attack. This leaves {R['n_features']} features. "
      "Infinite and missing values are replaced by medians computed from training data only. "
      "All transformation parameters are likewise learned from the training part.")
    sub("C. Models")
    P("Table II lists the models, implemented with scikit-learn [17] and default Laplace or "
      "variance smoothing. No hyperparameter was tuned.", first)
    table("MODELS AND FEATURE REPRESENTATIONS",
          [["Model", "Representation and likelihood"],
           ["Majority", "Always predicts the most frequent class"],
           ["GNB", "Raw values; Gaussian"],
           ["GNB-log", "sign(x)·ln(1+|x|); Gaussian"],
           ["BNB-zero", "Indicator x > 0; Bernoulli"],
           ["BNB-median", "Indicator x > training median; Bernoulli"],
           ["MNB-raw", "Negatives set to 0; multinomial"],
           ["MNB-scaled", "Log, then scaled to [0, 1]; multinomial"],
           ["CatNB-decile", "Training-decile bin index; categorical"]],
          [0.25, 0.75], "II", align="LEFT")
    P("The Gaussian likelihood, with class mean μ<sub>jc</sub> and variance σ<sup>2</sup><sub>jc</sub>, is")
    equation("P(x<sub>j</sub> | c) = (2πσ<sup>2</sup><sub>jc</sub>)<sup>−1/2</sup> "
             "exp[ −(x<sub>j</sub> − μ<sub>jc</sub>)<sup>2</sup> / 2σ<sup>2</sup><sub>jc</sub> ]", 2)
    P("and the Bernoulli likelihood, for a binary <i>b</i><sub>j</sub>, is", first)
    equation("P(b<sub>j</sub> | c) = p<sub>jc</sub><sup>b<sub>j</sub></sup> "
             "(1 − p<sub>jc</sub>)<sup>1 − b<sub>j</sub></sup>", 3)
    P("The categorical model estimates one probability for each bin of each feature. With "
      "<i>N</i><sub>jvc</sub> training flows of class <i>c</i> falling in bin <i>v</i> of "
      "feature <i>j</i>, <i>N</i><sub>c</sub> flows in the class, <i>K</i><sub>j</sub> bins "
      "and Laplace constant α = 1,", first)
    equation("P(x<sub>j</sub> = v | c) = (N<sub>jvc</sub> + α) / (N<sub>c</sub> + α K<sub>j</sub>)", 4)
    P("Bin edges are the training deciles, with repeated edges merged, so a feature that is "
      "mostly zero receives fewer bins. This replaces a chosen curve with a histogram, at the "
      "cost of more parameters and of ignoring the order of the bins. Smoothing prevents a "
      "single unseen value from forcing a class probability to zero, which matters for "
      "Heartbleed, where each training fold holds only about ten examples.", first)
    sub("D. Testing the assumptions")
    P("For benign and Hulk flows (random samples of 5,000 each) we measured absolute "
      "skewness and the Kolmogorov–Smirnov (KS) distance between each standardised feature "
      "and a normal distribution. We report distances rather than p-values: with thousands of "
      "observations, trivial departures are already significant, and estimating the mean and "
      "variance from the same sample invalidates the standard KS p-value. Dependence was "
      "measured by the within-class Spearman correlation of every feature pair.", first)
    P("To rank features we applied the chi-square test of independence to each decile-binned "
      "feature against the class,")
    equation("χ<sup>2</sup> = Σ (O − E)<sup>2</sup> / E,&nbsp;&nbsp; "
             "V = √[ χ<sup>2</sup> / (n (min(r, k) − 1)) ]", 5)
    P("and ordered features by Cramér’s V, an effect size between 0 and 1. The test needs "
      "categorical inputs, which is why binning comes first. Ranking used training data only.", first)
    sub("E. Performance measures and inference")
    P("Accuracy alone rewards ignoring rare classes. We also report balanced accuracy (mean "
      "per-class recall), macro-F1, MCC, the attack detection rate and the false-alarm rate. "
      "The last two treat all five attacks as one positive class.", first)
    P("<b>McNemar’s test</b> [12] compares two models on the same test flows. It uses only the "
      "discordant counts: <i>n</i><sub>01</sub>, where only the first is correct, and "
      "<i>n</i><sub>10</sub>, where only the second is correct:")
    equation("χ<sup>2</sup> = (|n<sub>01</sub> − n<sub>10</sub>| − 1)<sup>2</sup> / "
             "(n<sub>01</sub> + n<sub>10</sub>)", 6)
    P("It suits this design because predictions are paired, and it answers whether two error "
      "rates differ. It does not measure variation due to the training sample. For that we "
      "used stratified 10-fold cross-validation. The <b>Friedman test</b> [13] ranks the seven "
      "Naive Bayes models within each fold; being rank based, it does not assume normal "
      "scores. Because folds of one data set are not independent, we treat it as descriptive "
      "of consistency and rely for pairwise claims on the <b>corrected resampled t-test</b> [14],", first)
    equation("t = d̄ / √[ (1/J + n<sub>test</sub>/n<sub>train</sub>) s<sup>2</sup><sub>d</sub> ]", 7)
    P("where d̄ and s<sup>2</sup><sub>d</sub> are the mean and variance of the <i>J</i> = 10 "
      "fold differences. P-values from all pairwise comparisons are adjusted by Holm’s method "
      "[18], with significance level 0.05. Percentile <b>bootstrap</b> 95% intervals [19] use "
      "10,000 resamples of the test predictions, and <b>Wilson</b> intervals [20] are used for "
      "per-class recall because they behave well for small counts.", first)
    P("Probability quality is measured by the expected calibration error (ECE) [21], the "
      "average gap between confidence and accuracy over 15 confidence bins, and by the Brier "
      "score. Finally, with detection rate <i>D</i>, false-alarm rate <i>F</i> and attack prior "
      "π, Bayes’ theorem gives the probability that an alarm is real:")
    equation("P(attack | alarm) = Dπ / [ Dπ + F(1 − π) ]", 8)

    # ---- IV
    section("IV. Results and Discussion")
    sub("A. Reproduction (RQ1)")
    paper_vals = {"GNB": "81.69", "BNB-zero": "69.9", "MNB-raw": "31.2", "Majority": "—"}
    paper_matrix = {"GNB": "69.97", "BNB-zero": "69.97", "MNB-raw": "31.21", "Majority": "—"}
    table("PUBLISHED AND REPRODUCED TEST ACCURACY (%)",
          [["Model", "Reported [1]", "From matrix in [1]", "This study"]] +
          [[{"GNB": "Gaussian", "BNB-zero": "Bernoulli", "MNB-raw": "Multinomial",
             "Majority": "Majority class"}[m], paper_vals[m], paper_matrix[m],
            pct(rep[m]["accuracy"], 2)] for m in ("GNB", "BNB-zero", "MNB-raw", "Majority")],
          [0.34, 0.2, 0.26, 0.2], "III")
    P("Table III shows close agreement for Gaussian accuracy and gaps of about 2 and 4 points "
      "for Bernoulli and Multinomial, which may come from a different split or imputation. "
      "Recomputing accuracy from the confusion matrices printed in [1] reveals a "
      "problem: the Gaussian and Bernoulli matrices are identical cell for cell, and both give "
      "69.97%. Our Gaussian matrix differs from the printed one and agrees with the reported "
      "81.69%, so the printed Gaussian panel is most likely a copy of the Bernoulli panel.", first)
    P(f"Predicting “benign” for every flow already scores {pct(rep['Majority']['accuracy'])}%. "
      f"The Gaussian model beats this baseline, the Bernoulli model by only "
      f"{100 * (rep['BNB-zero']['accuracy'] - rep['Majority']['accuracy']):.1f} points, and the "
      "Multinomial model falls far below it.")

    sub("B. Are the assumptions satisfied? (RQ3)")
    rows = [["Diagnostic", "Benign", "Hulk"]]
    for lab, tag, key in (("Median |skewness|, raw", "raw", "median_abs_skew"),
                          ("Median |skewness|, log", "log", "median_abs_skew"),
                          ("Median KS distance, raw", "raw", "median_ks"),
                          ("Median KS distance, log", "log", "median_ks"),
                          ("Smallest KS distance, raw", "raw", "min_ks")):
        rows.append([lab] + [f"{A[c][tag][key]:.2f}" for c in ("BENIGN", "DoS Hulk")])
    for lab, key in (("Feature pairs with |ρ| > 0.5 (%)", "frac_over_0.5"),
                     ("Feature pairs with |ρ| > 0.8 (%)", "frac_over_0.8")):
        rows.append([lab] + [pct(A[c]["dependence"][key]) for c in ("BENIGN", "DoS Hulk")])
    table("DIAGNOSTICS OF NORMALITY AND INDEPENDENCE", rows, [0.58, 0.21, 0.21], "IV")
    P("Neither assumption holds (Table IV). No raw feature is exactly Gaussian: the smallest "
      f"KS distances are {A['BENIGN']['raw']['min_ks']:.2f} for benign and "
      f"{A['DoS Hulk']['raw']['min_ks']:.2f} for Hulk flows, and the medians are far larger. A log "
      "transform reduces skewness sharply for benign traffic but not for Hulk traffic, so it "
      "is a partial remedy and does not make the data normal. "
      f"Among benign flows, {pct(A['BENIGN']['dependence']['frac_over_0.5'], 0)}% of feature "
      "pairs have |ρ| above 0.5, so much evidence is counted more than once in (1).", first)

    sub("C. Hold-out performance (RQ2, RQ3)")
    rows = [["Model", "Acc.", "95% CI", "Bal.", "F1", "MCC"]]
    for m in LABEL:
        h = H[m]
        lo, hi = h["ci"]["accuracy"]
        rows.append([LABEL[m].replace(" class", ""), pct(h["accuracy"]),
                     f"{pct(lo)}–{pct(hi)}", pct(h["balanced_accuracy"]),
                     f"{h['macro_f1']:.3f}", f"{h['mcc']:.3f}"])
    P("Table V and Fig. 2 change the picture given by [1]. With all features and duplicates "
      f"removed, raw Gaussian NB reaches only {pct(H['GNB']['accuracy'])}%, far below the "
      f"{pct(H['Majority']['accuracy'])}% baseline: it flags {pct(H['GNB']['false_alarm_rate'])}% "
      "of benign flows. Its high accuracy in Study A therefore depended on the 16-feature "
      "subset. The same Gaussian likelihood applied to log values reaches "
      f"{pct(H['GNB-log']['accuracy'])}%. Changing the Bernoulli threshold from zero to the "
      f"median adds {100 * (H['BNB-median']['accuracy'] - H['BNB-zero']['accuracy']):.1f} "
      "points, and scaling moves the multinomial model from below the baseline to "
      f"{pct(H['MNB-scaled']['accuracy'])}%.", first)
    table(f"HOLD-OUT RESULTS ON CLEANED DATA (n = {R['n_test']:,})", rows,
          [0.28, 0.11, 0.23, 0.11, 0.13, 0.14], "V")
    figure(f2, "Hold-out performance. The dashed line marks majority-class accuracy.", 2)
    P("The multinomial result also shows why accuracy can mislead. MNB-scaled has the second "
      f"highest accuracy, yet its balanced accuracy is only "
      f"{pct(H['MNB-scaled']['balanced_accuracy'])}% because it detects none of the GoldenEye "
      "flows (Fig. 3). CatNB-decile, which assumes no particular shape for a feature’s "
      "distribution, leads on accuracy, balanced accuracy and MCC.")
    figure(f3, "Row-normalised confusion matrices (%). Rows are true classes and columns are "
               "predictions; blank cells are below 0.5%.", 3)
    rows = [["Class (test n)", "GNB-log", "CatNB-decile"]]
    for c in CLASSES:
        rows.append([f"{c} ({H['GNB-log']['recall'][c][1]:,})"] + [
            "{} ({}–{})".format(pct(k / n), pct(max(lo, 0)), pct(hi))
            for k, n, lo, hi in (H[m]["recall"][c] for m in ("GNB-log", "CatNB-decile"))])
    table("PER-CLASS RECALL (%) WITH 95% WILSON INTERVALS", rows, [0.44, 0.28, 0.28], "VI")
    P("Table VI shows where the errors are. Intervals are narrow for large classes. For "
      "Heartbleed, three correct out of three looks perfect, but the interval reaches down to "
      "43.8%, so the data cannot establish that either model detects it reliably. The same "
      "three records make macro-F1 unstable, which explains its wide and lopsided bootstrap "
      f"intervals; for CatNB-decile it is {H['CatNB-decile']['ci']['macro_f1'][0]:.3f}–"
      f"{H['CatNB-decile']['ci']['macro_f1'][1]:.3f}.", first)

    sub("D. Statistical significance (RQ2)")
    rows = [["Pair (A vs B)", "Only A", "Only B", "χ²"]]
    for a, b in (("GNB", "GNB-log"), ("BNB-zero", "BNB-median"), ("MNB-raw", "MNB-scaled"),
                 ("Majority", "MNB-raw"), ("GNB-log", "MNB-scaled"),
                 ("GNB-log", "CatNB-decile"), ("MNB-scaled", "CatNB-decile")):
        m = mc[f"{a} vs {b}"]
        rows.append([f"{a} vs {b}", f"{m['only_a']:,}", f"{m['only_b']:,}", f"{m['chi2']:,.0f}"])
    table("SELECTED McNEMAR TESTS (ALL HOLM-ADJUSTED p < 0.001)", rows,
          [0.49, 0.17, 0.17, 0.17], "VII")
    P("Every one of the 28 pairwise McNemar tests was significant after adjustment (Table VII). "
      "With more than 180,000 test flows this is unsurprising, so the size and direction of "
      "the discordant counts matter more than the p-values. For example, GNB-log is correct "
      f"where raw GNB is wrong on {mc['GNB vs GNB-log']['only_b']:,} flows, and the reverse "
      f"happens on {mc['GNB vs GNB-log']['only_a']:,}.", first)
    rows = [["Model", "Accuracy (%)", "Macro-F1", "MCC"]]
    for m in LABEL:
        v = cv[m]
        rows.append([LABEL[m].replace(" class", ""),
                     f"{pct(np.mean(v['accuracy']), 2)} ± {pct(np.std(v['accuracy'], ddof=1), 2)}",
                     f"{np.mean(v['macro_f1']):.3f} ± {np.std(v['macro_f1'], ddof=1):.3f}",
                     f"{np.mean(v['mcc']):.3f} ± {np.std(v['mcc'], ddof=1):.3f}"])
    table("10-FOLD CROSS-VALIDATION (MEAN ± STANDARD DEVIATION)", rows,
          [0.28, 0.26, 0.23, 0.23], "VIII")
    P("Cross-validation agrees with the hold-out split (Table VIII). The Friedman test "
      f"rejects equal performance for accuracy (χ²(6) = {fr['accuracy']['chi2']:.1f}, Kendall’s "
      f"W = {fr['accuracy']['kendall_w']:.2f}), macro-F1 (χ²(6) = {fr['macro_f1']['chi2']:.1f}, "
      f"W = {fr['macro_f1']['kendall_w']:.2f}) and MCC (χ²(6) = {fr['mcc']['chi2']:.1f}, "
      f"W = {fr['mcc']['kendall_w']:.2f}), all p < 0.001. CatNB-decile ranked first on "
      "accuracy and MCC in all ten folds (Fig. 4).", first)
    figure(f7, "Spread of MCC over the ten folds for the seven Naive Bayes models.", 4)
    t1 = fr["macro_f1"]["pairwise"]["GNB-log vs CatNB-decile"]
    t2 = fr["mcc"]["pairwise"]["GNB-log vs MNB-scaled"]
    P("The corrected t-test is more cautious, and its conclusions depend on the metric. "
      "CatNB-decile significantly exceeds every other model in accuracy and MCC. In macro-F1, "
      f"however, it does not differ significantly from GNB-log (mean difference "
      f"{abs(t1['mean_diff']):.3f}, adjusted p = {min(t1['p_holm'], 1):.2f}). GNB-log and "
      f"MNB-scaled differ in accuracy but are indistinguishable in MCC "
      f"(adjusted p = {t2['p_holm']:.2f}). A claim that one variant is “best” is incomplete "
      "unless the metric is named.")

    sub("E. Feature selection and data handling")
    top = ", ".join(f"{r['feature']} ({r['cramers_v']:.2f})" for r in R["chi_square"][:3])
    P(f"The strongest associations with the class were {top}. All chi-square p-values for "
      "these are effectively zero, so V is the useful quantity. Fig. 5 shows that more "
      "features do not help all models equally: CatNB-decile does well with 10, while raw GNB "
      "loses macro-F1 when all features are added. These curves were computed on the hold-out "
      "set and are exploratory; they were not used to choose a model.", first)
    table("TEN FEATURES MOST STRONGLY ASSOCIATED WITH THE CLASS (TRAINING DATA)",
          [["Feature", "χ²", "df", "V"]] +
          [[r["feature"], f"{r['chi2']:,.0f}", r["dof"], f"{r['cramers_v']:.3f}"]
           for r in R["chi_square"][:10]], [0.54, 0.22, 0.1, 0.14], "IX")
    P("Table IX lists the leading features. A large χ² partly reflects more degrees of "
      "freedom and the very large sample, which is why the ordering uses V. Several entries "
      "are identical or nearly identical measurements, such as the two backward byte totals. "
      "Keeping both adds no information but counts the same evidence twice in (1).")
    figure(f4, "Macro-F1 against the number of features.", 5)
    sen = R["sensitivity"]
    rows = [["Model", "Cleaned", "+ duplicates", "+ port"]]
    for m in NB:
        rows.append([m] + [pct(sen[k][m]["accuracy"]) for k in
                           ("cleaned", "with duplicates", "with destination port")])
    table("SENSITIVITY OF HOLD-OUT ACCURACY (%) TO DATA HANDLING", rows,
          [0.34, 0.22, 0.24, 0.2], "X")
    P("Table X shows that data handling alone can move results by large amounts. Keeping "
      f"duplicates changes MNB-raw from {pct(sen['cleaned']['MNB-raw']['accuracy'])}% to "
      f"{pct(sen['with duplicates']['MNB-raw']['accuracy'])}%, and adding the destination port "
      f"raises GNB-log from {pct(sen['cleaned']['GNB-log']['accuracy'])}% to "
      f"{pct(sen['with destination port']['GNB-log']['accuracy'])}%. The port gain probably "
      "reflects how the testbed was set up and may not carry over to other networks.", first)

    sub("F. Probabilities and alarms (RQ4)")
    rows = [["Model", "Detect.", "False al.", "Conf.", "ECE", "Brier"]]
    for m in NB:
        h = H[m]
        rows.append([m, pct(h["detection_rate"]), pct(h["false_alarm_rate"]),
                     f"{h['mean_confidence']:.3f}", f"{h['ece']:.3f}", f"{h['brier']:.3f}"])
    table("ALARM RATES (%) AND PROBABILITY QUALITY ON THE HOLD-OUT SET", rows,
          [0.3, 0.14, 0.16, 0.14, 0.12, 0.14], "XI")
    P("Table XI shows that a high detection rate can be bought with false alarms. Raw GNB "
      f"detects {pct(H['GNB']['detection_rate'])}% of attacks, the best of any model, while "
      f"wrongly flagging {pct(H['GNB']['false_alarm_rate'])}% of benign flows. The detection "
      "rate therefore cannot be judged on its own.", first)
    figure(f5, "Confidence compared with accuracy. Equal bars would indicate agreement on average.", 6)
    P("All variants are overconfident (Fig. 6). Raw GNB reports an average probability of "
      f"{H['GNB']['mean_confidence']:.2f} while being right {pct(H['GNB']['accuracy'])}% of "
      f"the time (ECE {H['GNB']['ece']:.2f}); MNB-raw reports essentially 1.00 with "
      f"{pct(H['MNB-raw']['accuracy'])}% accuracy. This matches what is expected when "
      "correlated features are multiplied as if independent [4], [6]. MNB-scaled had the "
      f"lowest ECE ({H['MNB-scaled']['ece']:.3f}) and CatNB-decile the lowest Brier score "
      f"({H['CatNB-decile']['brier']:.3f}). Posterior values from these models should not be "
      "read as real probabilities without recalibration.", first)
    figure(f6, "Probability that an alarm is a real attack, from (8). The dotted line is the "
               "attack share of the cleaned data.", 7)
    share = 1 - R["class_counts_clean"][0] / R["n_clean"]
    P(f"In the cleaned data, {pct(share)}% of flows are attacks, far more than would be usual "
      "in normal operation. Fig. 7 applies (8) to other priors. For CatNB-decile, with "
      f"D = {pct(H['CatNB-decile']['detection_rate'])}% and "
      f"F = {pct(H['CatNB-decile']['false_alarm_rate'])}%, an alarm is correct with "
      f"probability {pct(ppv('CatNB-decile', share))}% at the data’s attack share, "
      f"{pct(ppv('CatNB-decile', 0.01))}% when π = 1%, and "
      f"{pct(ppv('CatNB-decile', 0.001))}% when π = 0.1%. Even the best model here would "
      "overwhelm an operator with false alarms in a mostly benign network [16]. These figures "
      "assume D and F stay the same when the prior changes.", first)

    sub("G. Revisiting the original explanation")
    P("Reference [1] explains Gaussian NB’s lead by saying that the class labels are "
      "continuous and normally distributed, and Bernoulli NB’s result by saying that it "
      "considers only two of the labels. Neither explanation follows from the models. The "
      "labels are six unordered categories; numbering them does not make them continuous, "
      "and every variant treats them as categories through the prior P(<i>c</i>). The binary "
      "assumption of Bernoulli NB applies to each feature, not to the number of classes: in "
      "our experiments it predicted all six.", first)
    P("A better-supported account has three parts. First, the likelihood must be able to "
      "describe the features: heavy-tailed values fit a single Gaussian poorly, and "
      "thresholding at zero discards magnitude. Second, the features are strongly dependent, "
      "which affects all variants and explains the extreme probabilities. Third, the result "
      "depends on which rows and columns reach the model. The distributional assumption is "
      "one influence among several. Our experiments do not isolate how much each contributes, "
      "so we make no claim about which is the largest.")
    sub("H. Limitations")
    P("The study uses one day of one testbed capture with denial-of-service attacks and "
      "Heartbleed only. The released data contain known construction and labelling errors "
      "[10], which we did not correct. Random splitting puts flows from the same attack "
      "session into both training and test sets, so performance on unseen attacks or later "
      "days is probably lower. Cross-validation folds are not independent, and McNemar’s test "
      "treats flows as independent although flows from one session are related; reported "
      "p-values are therefore likely too small. No hyperparameters were tuned.", first)

    # ---- V
    section("V. Conclusion")
    P("We re-examined the claim that each Naive Bayes variant’s assumption chiefly explains "
      "its accuracy in intrusion detection. The reported Gaussian accuracy could be "
      "reproduced, although one published confusion matrix is inconsistent with it. The "
      "assumption is not the whole explanation. The same likelihood gave very different "
      "results after a change of representation, and duplicates, the destination port and "
      "feature selection also shifted accuracy substantially. A categorical model on binned "
      "features was the most accurate, although its lead in macro-F1 over log-Gaussian NB was "
      "not significant.", first)
    P("For practice, we recommend reporting a majority baseline, imbalance-aware measures, "
      "intervals and paired tests; removing duplicates before splitting; and translating "
      "detection and false-alarm rates into the probability that an alarm is real. Future "
      "work should repeat the analysis on the corrected data of [10], test on a different day "
      "from training, and recalibrate the predicted probabilities.")
    P(f"<i>Code availability:</i> the scripts that produce every table and figure are at "
      f"{CODE_LINK}.")

    section("References")
    for i, r in enumerate(REFS, 1):
        S.append(Paragraph(f"[{i}] {r}", ref))


REFS = [
    "T. Ige and C. Kiekintveld, “Performance comparison and implementation of Bayesian "
    "variants for network intrusion detection,” arXiv:2308.11834, 2023.",
    "I. Sharafaldin, A. H. Lashkari, and A. A. Ghorbani, “Toward generating a new intrusion "
    "detection dataset and intrusion traffic characterization,” in <i>Proc. 4th Int. Conf. "
    "Information Systems Security and Privacy (ICISSP)</i>, 2018, pp. 108–116.",
    "M. Tavallaee, E. Bagheri, W. Lu, and A. A. Ghorbani, “A detailed analysis of the KDD CUP "
    "99 data set,” in <i>Proc. IEEE Symp. Computational Intelligence for Security and Defense "
    "Applications</i>, 2009, pp. 1–6.",
    "P. Domingos and M. Pazzani, “On the optimality of the simple Bayesian classifier under "
    "zero-one loss,” <i>Machine Learning</i>, vol. 29, pp. 103–130, 1997.",
    "D. J. Hand and K. Yu, “Idiot’s Bayes—not so stupid after all?” <i>International "
    "Statistical Review</i>, vol. 69, no. 3, pp. 385–398, 2001.",
    "A. Niculescu-Mizil and R. Caruana, “Predicting good probabilities with supervised "
    "learning,” in <i>Proc. 22nd Int. Conf. Machine Learning (ICML)</i>, 2005, pp. 625–632.",
    "A. McCallum and K. Nigam, “A comparison of event models for naive Bayes text "
    "classification,” in <i>AAAI-98 Workshop on Learning for Text Categorization</i>, 1998, "
    "pp. 41–48.",
    "J. D. M. Rennie, L. Shih, J. Teevan, and D. R. Karger, “Tackling the poor assumptions of "
    "naive Bayes text classifiers,” in <i>Proc. 20th Int. Conf. Machine Learning (ICML)</i>, "
    "2003, pp. 616–623.",
    "J. Dougherty, R. Kohavi, and M. Sahami, “Supervised and unsupervised discretization of "
    "continuous features,” in <i>Proc. 12th Int. Conf. Machine Learning (ICML)</i>, 1995, "
    "pp. 194–202.",
    "G. Engelen, V. Rimmer, and W. Joosen, “Troubleshooting an intrusion detection dataset: "
    "the CICIDS2017 case study,” in <i>Proc. IEEE Security and Privacy Workshops (SPW)</i>, "
    "2021, pp. 7–12.",
    "T. G. Dietterich, “Approximate statistical tests for comparing supervised classification "
    "learning algorithms,” <i>Neural Computation</i>, vol. 10, no. 7, pp. 1895–1923, 1998.",
    "Q. McNemar, “Note on the sampling error of the difference between correlated proportions "
    "or percentages,” <i>Psychometrika</i>, vol. 12, no. 2, pp. 153–157, 1947.",
    "J. Demšar, “Statistical comparisons of classifiers over multiple data sets,” <i>Journal "
    "of Machine Learning Research</i>, vol. 7, pp. 1–30, 2006.",
    "C. Nadeau and Y. Bengio, “Inference for the generalization error,” <i>Machine "
    "Learning</i>, vol. 52, pp. 239–281, 2003.",
    "D. Chicco and G. Jurman, “The advantages of the Matthews correlation coefficient (MCC) "
    "over F1 score and accuracy in binary classification evaluation,” <i>BMC Genomics</i>, "
    "vol. 21, art. 6, 2020.",
    "S. Axelsson, “The base-rate fallacy and the difficulty of intrusion detection,” <i>ACM "
    "Trans. Information and System Security</i>, vol. 3, no. 3, pp. 186–205, 2000.",
    "F. Pedregosa <i>et al.</i>, “Scikit-learn: Machine learning in Python,” <i>Journal of "
    "Machine Learning Research</i>, vol. 12, pp. 2825–2830, 2011.",
    "S. Holm, “A simple sequentially rejective multiple test procedure,” <i>Scandinavian "
    "Journal of Statistics</i>, vol. 6, no. 2, pp. 65–70, 1979.",
    "B. Efron and R. J. Tibshirani, <i>An Introduction to the Bootstrap</i>. New York: "
    "Chapman &amp; Hall, 1993.",
    "E. B. Wilson, “Probable inference, the law of succession, and statistical inference,” "
    "<i>Journal of the American Statistical Association</i>, vol. 22, no. 158, pp. 209–212, "
    "1927.",
    "C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On calibration of modern neural "
    "networks,” in <i>Proc. 34th Int. Conf. Machine Learning (ICML)</i>, 2017, pp. 1321–1330.",
]


def page_number(canvas, doc):
    canvas.setFont("T", 8)
    canvas.drawCentredString(PW / 2, 0.4 * inch, str(doc.page))


def frame(x, y, w, h, name):
    return Frame(x, y, w, h, id=name, leftPadding=0, rightPadding=0, topPadding=0,
                 bottomPadding=0)


if __name__ == "__main__":
    build()
    doc = BaseDocTemplate(str(OUT), pagesize=A4, title="Naive Bayes for Intrusion Detection",
                          author=", ".join(n for n, _ in AUTHOR))
    full, col = PH - MT - MB, [ML, ML + CW + GAP]
    doc.addPageTemplates([
        PageTemplate("first", [frame(ML, PH - MT - TITLE_H, PW - 2 * ML, TITLE_H, "title")] +
                     [frame(x, MB, CW, full - TITLE_H, f"c{i}") for i, x in enumerate(col)],
                     onPage=page_number),
        PageTemplate("later", [frame(x, MB, CW, full, f"l{i}") for i, x in enumerate(col)],
                     onPage=page_number)])
    doc.build(S)
    print("pages:", doc.page)
