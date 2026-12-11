"""Build the December 2026 progress deck.

Separate from make_slides.py, which produced the November deck and predates
windowed SHAP, the federated training runs and the seed repeats. Same theme
and helpers so the two decks look like one series.

Usage:
    python make_progress_slides.py
"""

import pathlib

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

DARK_BG = RGBColor(0x1E, 0x1E, 0x2E)
CARD = RGBColor(0x2A, 0x2A, 0x3E)
CARD_ALT = RGBColor(0x24, 0x24, 0x38)
ACCENT = RGBColor(0x89, 0xB4, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREY = RGBColor(0xCC, 0xCC, 0xDD)
GREEN = RGBColor(0xA6, 0xE3, 0xA1)
YELLOW = RGBColor(0xF9, 0xE2, 0xAF)
ORANGE = RGBColor(0xFA, 0xB3, 0x87)
RED = RGBColor(0xF3, 0x8B, 0xA8)
MAUVE = RGBColor(0xCB, 0xA6, 0xF7)

ROOT = pathlib.Path(__file__).parent
FIG = "thesis/figures/robo_fleet/"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(s):
    sh = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    sh.fill.solid()
    sh.fill.fore_color.rgb = DARK_BG
    sh.line.fill.background()


def txt(s, t, l, tp, w, h, size=18, bold=False, colour=WHITE,
        align=PP_ALIGN.LEFT, space=0):
    tb = s.shapes.add_textbox(Inches(l), Inches(tp), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(t.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        r = p.add_run()
        r.text = line
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = colour
    return tb


def card(s, l, t, w, h, fill=CARD):
    sh = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.fill.background()
    return sh


def head(s, title, sub=None):
    txt(s, title, 0.7, 0.4, 12, 0.8, size=29, bold=True, colour=ACCENT)
    b = s.shapes.add_shape(1, Inches(0.7), Inches(1.22), Inches(11.9),
                           Inches(0.05))
    b.fill.solid()
    b.fill.fore_color.rgb = ACCENT
    b.line.fill.background()
    if sub:
        txt(s, sub, 0.7, 1.33, 11.9, 0.4, size=14, colour=GREY)


def table(s, headers, rows, lx, ty, widths, row_h=0.46, size=13,
          row_cols=None):
    x = lx
    for h, w in zip(headers, widths):
        txt(s, h, x, ty, w, 0.35, size=size, bold=True, colour=YELLOW)
        x += w
    ln = s.shapes.add_shape(1, Inches(lx), Inches(ty + 0.36),
                            Inches(sum(widths)), Inches(0.02))
    ln.fill.solid()
    ln.fill.fore_color.rgb = ACCENT
    ln.line.fill.background()
    for r, row in enumerate(rows):
        ry = ty + 0.46 + r * row_h
        card(s, lx - 0.1, ry - 0.05, sum(widths) + 0.2, row_h - 0.04,
             fill=CARD if r % 2 == 0 else CARD_ALT)
        x = lx
        for c, (cell, w) in enumerate(zip(row, widths)):
            col = WHITE
            if row_cols and row_cols[r] is not None and c > 0:
                col = row_cols[r]
            txt(s, str(cell), x, ry, w, row_h - 0.06, size=size,
                bold=(c == 0), colour=col)
            x += w


def picture(s, rel, bx, by, bw, bh):
    p = ROOT / rel
    if not p.exists():
        txt(s, "[missing %s]" % p.name, bx, by + bh / 2, bw, 0.4, size=13,
            colour=ORANGE, align=PP_ALIGN.CENTER)
        return
    with Image.open(p) as im:
        iw, ih = im.size
    ar = iw / ih
    w, h = bw, bw / ar
    if h > bh:
        h, w = bh, bh * ar
    s.shapes.add_picture(str(p), Inches(bx + (bw - w) / 2),
                         Inches(by + (bh - h) / 2), Inches(w), Inches(h))


def bullets(s, items, lx, ty, w, size=17, gap=0.62, colour=WHITE):
    for i, it in enumerate(items):
        y = ty + i * gap
        d = s.shapes.add_shape(9, Inches(lx), Inches(y + 0.1), Inches(0.12),
                               Inches(0.12))
        d.fill.solid()
        d.fill.fore_color.rgb = ACCENT
        d.line.fill.background()
        txt(s, it, lx + 0.32, y, w, gap, size=size, colour=colour)


# ---- 1 Title ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
txt(s, "Explainable Failure Analysis\nin Time-Series Data Using SHAP",
    0.7, 1.25, 11.9, 1.8, size=36, bold=True, align=PP_ALIGN.CENTER)
txt(s, "Progress Update  ·  December 2026", 0.7, 3.2, 11.9, 0.6, size=20,
    colour=ACCENT, align=PP_ALIGN.CENTER)
txt(s, "Four attribution methods  ·  Centralised and federated training  ·  "
       "MoboFleet",
    0.7, 3.85, 11.9, 0.5, size=15, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "Abdul Karim Nasir Siddiqui", 0.7, 5.25, 11.9, 0.5, size=17,
    colour=WHITE, align=PP_ALIGN.CENTER)
txt(s, "Chair of Autonomous Systems and Mechatronics, FAU Erlangen-Nurnberg",
    0.7, 5.72, 11.9, 0.5, size=14, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "Supervisor: Yongxu Ren, M.Sc.   ·   Examiner: Prof. Dr.-Ing. habil. "
       "Philipp Beckerle",
    0.7, 6.15, 11.9, 0.5, size=14, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "Submission: 15 January 2027", 0.7, 6.58, 11.9, 0.4, size=13,
    colour=ACCENT, align=PP_ALIGN.CENTER)

# ---- 2 The three claims ----------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "What This Thesis Claims",
     "Three findings. Everything else in the document supports one of them.")

claims = [
    ("1", "The standard practice fails, and the metric hides it.",
     "Flattening a window before KernelSHAP returns the SAME leading channel\n"
     "for all five classes, including fault-free. It still scores a perfect\n"
     "1.00 on top-1 localization, the metric most papers report.", RED),
    ("2", "The fix is a representation change, not a new method.",
     "Grouping the 60 timesteps into 6 blocks cuts cross-class correlation\n"
     "by 61 percent and runs 25x faster. Same algorithm, same library,\n"
     "same model, same data.", GREEN),
    ("3", "Neither finding depends on how the model was trained.",
     "Both reproduce on a model trained by federated averaging over the\n"
     "4 robots that never pooled their data. 8 estimation runs, no exception.",
     ACCENT),
]
for i, (n, title, body, col) in enumerate(claims):
    y = 1.78 + i * 1.72
    card(s, 0.8, y, 11.7, 1.55)
    txt(s, n, 1.0, y + 0.42, 0.6, 0.7, size=34, bold=True, colour=col)
    txt(s, title, 1.75, y + 0.14, 10.5, 0.45, size=19, bold=True, colour=col)
    txt(s, body, 1.75, y + 0.6, 10.5, 0.9, size=14, colour=GREY, space=1)

# ---- 3 What is new since November ------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "New Since the November Update")
bullets(s, [
    "A fourth method: windowed SHAP (Partition), which turns the 60 timesteps "
    "into 6 blocks of 10. This is what produced finding 2.",
    "Federated training: FedAvg over the 4 robots, 50 rounds, 2 local epochs. "
    "95.3 percent accuracy against 97.4 centralised.",
    "Attribution repeated over estimator seeds for both KernelSHAP variants, "
    "so the main contrast now carries dispersion instead of being one draw.",
    "Communication and runtime accounting for the federated setting: what "
    "leaves a robot, and what it costs.",
    "Full thesis draft written: 5 chapters, 17,463 words, 24 figures.",
], 1.0, 1.85, 11.2, size=16, gap=1.0)

# ---- 4 Setup ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Setup", "MoboFleet, from Ren et al. (FedRLMem)")
for i, (v, l) in enumerate([("9,828", "windows"), ("4", "robots"),
                            ("5", "classes"), ("26", "channels"),
                            ("10 Hz", "sample rate")]):
    lx = 0.8 + i * 2.38
    card(s, lx, 1.8, 2.1, 1.3)
    txt(s, v, lx, 1.98, 2.1, 0.65, size=24, bold=True, colour=ACCENT,
        align=PP_ALIGN.CENTER)
    txt(s, l, lx, 2.62, 2.1, 0.4, size=13, colour=GREY, align=PP_ALIGN.CENTER)

txt(s, "Classifier: 2-layer LSTM, (60, 26) input, 128 hidden, dropout 0.3",
    0.9, 3.35, 11.5, 0.4, size=17)
txt(s, "Detection is solved: 97.4 percent accuracy, macro AUROC 0.999 on "
       "1,966 held-out windows.",
    0.9, 3.85, 11.5, 0.4, size=17, colour=GREEN)
txt(s, "So the thesis is not about detection. It is about whether the "
       "explanation is trustworthy.",
    0.9, 4.4, 11.5, 0.4, size=17, bold=True, colour=YELLOW)

card(s, 0.8, 5.15, 11.7, 1.55, fill=CARD_ALT)
txt(s, "Ground truth is physical, not model-derived", 1.05, 5.3, 11.2, 0.4,
    size=16, bold=True, colour=ACCENT)
txt(s, "Each of the 4 faults was induced by hand, so the mechanical subsystem "
       "it loads is known in advance.\nA method is scored on whether its "
       "leading channels fall inside that declared domain. No circularity: the "
       "model's own sensitivity never defines the answer.",
    1.05, 5.72, 11.2, 0.9, size=14, colour=GREY, space=2)

# ---- 5 The four methods ----------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Four Methods, One Variable",
     "Whether the temporal structure survives the representation")
table(s,
      ["Method", "Coalition unit", "Units", "Sequence kept?"],
      [["Flat KernelSHAP", "(timestep, channel) cell", "1560", "No"],
       ["Windowed SHAP", "(block of 10, channel)", "156", "Yes, 6 blocks"],
       ["TimeSHAP", "timestep, after pruning", "variable", "Yes"],
       ["Following WinIT", "suffix mask from t onward", "60", "Yes"]],
      1.0, 1.95, [3.2, 3.9, 1.5, 2.6], row_h=0.62, size=15,
      row_cols=[ORANGE, GREEN, GREEN, GREEN])

txt(s, "Flat and windowed KernelSHAP are the same algorithm from the same "
       "library on the same trained model.",
    1.0, 4.85, 11.3, 0.4, size=16, colour=WHITE)
txt(s, "That is what makes finding 2 a measurement rather than an opinion.",
    1.0, 5.3, 11.3, 0.4, size=18, bold=True, colour=YELLOW)
txt(s, "Caveat I state in the thesis: WinIT here reproduces the suffix-masking "
       "structure but not the per-feature temporal\ndependency that is the "
       "paper's real contribution. Results are labelled as perturbation, not "
       "as WinIT.",
    1.0, 5.95, 11.3, 0.8, size=13, colour=ORANGE, space=2)

# ---- 6 Finding 1 -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Finding 1: One Answer for Every Class",
     "Flat KernelSHAP, 5 estimator seeds")
txt(s, "pwm_right is the top-ranked channel for all 5 classes,\n"
       "including fault-free operation.",
    0.9, 1.85, 6.1, 1.3, size=22, bold=True, colour=RED, space=4)
txt(s, "Distinct leading channels: 1.0 plus or minus 0.0 across 5 seeds.\n"
       "Zero variance. It was 1 in every one of 8 runs.",
    0.9, 3.25, 6.1, 1.0, size=15, colour=GREY, space=3)
txt(s, "Why: at 10 Hz a channel's value at one timestep all but determines "
       "its neighbours. Mask one cell and the model barely notices, because "
       "the information still sits next door. Attribution then slides to "
       "whichever channel carries the most overall signal, which on this "
       "fleet is the right-wheel PWM, since every fault loads the drivetrain.",
    0.9, 4.4, 6.1, 2.2, size=14, colour=WHITE, space=3)
picture(s, FIG + "kernelshap_feature_importance.png", 7.3, 1.8, 5.3, 4.9)

# ---- 7 The metric trap -----------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Finding 1b: The Metric Does Not Notice",
     "This is the most portable result in the thesis")
table(s,
      ["Method", "Top-1", "Top-3", "P@5"],
      [["Flat KernelSHAP", "1.00", "1.00", "0.40"],
       ["Windowed SHAP", "1.00", "1.00", "0.60"],
       ["TimeSHAP", "1.00", "1.00", "0.65"],
       ["Following WinIT", "0.50", "0.75", "0.60"],
       ["Random baseline", "0.31", "0.68", "0.31"]],
      1.0, 1.95, [3.4, 1.7, 1.7, 1.7], row_h=0.5, size=15,
      row_cols=[RED, None, None, None, GREY])

txt(s, "A method that ignores the class entirely scores the same 1.00 as one "
       "that localizes correctly.",
    1.0, 5.0, 11.3, 0.4, size=18, bold=True, colour=YELLOW)
txt(s, "The mechanism is simple: the channel it always names sits inside every "
       "declared domain, because all four faults load the drivetrain. Top-k "
       "asks whether the leading channels land in a domain. It never asks "
       "whether the method reacted to the fault.",
    1.0, 5.5, 11.3, 1.0, size=15, colour=WHITE, space=2)
txt(s, "Recommendation: report top-k with its random baseline AND a measure of "
       "class sensitivity, such as the count of distinct leading channels.",
    1.0, 6.4, 11.3, 0.5, size=15, colour=ACCENT)

# ---- 8 Finding 2 -----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Finding 2: Grouping Repairs It",
     "Centralised model, 5 estimator seeds each, same 30 explained windows")
table(s,
      ["", "Flat KernelSHAP", "Windowed SHAP"],
      [["Distinct top-1 channels", "1.0 +/- 0.0", "2.4 +/- 0.8"],
       ["Cross-class correlation", "0.524 +/- 0.091", "0.202 +/- 0.077"],
       ["Precision@5", "0.48 +/- 0.04", "0.56 +/- 0.02"],
       ["Temporal attribution", "not possible", "yes, 6 blocks"],
       ["Runtime, 30 windows", "at least 263 s", "10.4 s"]],
      1.0, 1.95, [4.4, 3.6, 3.3], row_h=0.56, size=15,
      row_cols=[GREEN, GREEN, GREEN, GREEN, GREEN])

txt(s, "Correlation drops 61 percent. The separation is larger than the "
       "spread of either estimate.",
    1.0, 5.3, 11.3, 0.4, size=17, bold=True, colour=GREEN)
card(s, 0.9, 5.8, 11.5, 1.2, fill=CARD_ALT)
txt(s, "What I cannot yet claim", 1.15, 5.9, 11.0, 0.35, size=15, bold=True,
    colour=ORANGE)
txt(s, "The windowed configuration also changes the coalition budget (512 "
       "against 60) and the baseline (one mean window against 40 sampled "
       "ones). So grouping, conditioning and background are confounded. "
       "Stated as a limitation; separating them is the single most valuable "
       "extra experiment.",
    1.15, 6.26, 11.0, 0.7, size=13.5, colour=GREY, space=2)

# ---- 9 Finding 3: heatmaps -------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Finding 3: When, Not Just Where",
     "Your question: can it flag specific timestamps and give heatmaps? Yes.")
picture(s, FIG + "winit_heatmap.png", 0.8, 1.75, 7.6, 4.9)
txt(s, "Rows: 26 channels\nColumns: 60 timesteps\nAsterisks: channels inside "
       "the\ndeclared fault domain",
    8.7, 1.85, 3.9, 1.5, size=15, colour=GREY, space=4)
txt(s, "Flat KernelSHAP can never\nproduce this figure.",
    8.7, 3.6, 3.9, 0.9, size=19, bold=True, colour=RED, space=4)
txt(s, "Once the window is flattened the method retains no representation of "
       "ordering. You can reshape the 1560 values back to (60, 26) and plot "
       "them, but the pattern reflects the index each cell was assigned, not "
       "a temporal relationship the method modelled.",
    8.7, 4.65, 3.9, 2.0, size=13.5, colour=WHITE, space=3)

# ---- 10 Why federated ------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Why Federated SHAP Is Needed",
     "Your question 2")
txt(s, "A fleet is where these methods get used, and also where the data "
       "cannot be pooled.",
    0.9, 1.8, 11.4, 0.4, size=19, bold=True, colour=ACCENT)
bullets(s, [
    "Centralising telemetry means shipping every window to a server. That is "
    "bandwidth, and in a customer deployment it is often not permitted: "
    "telemetry carries the operating pattern of whoever owns the robot.",
    "So you train with FedAvg. Fine. But then the explanation question "
    "arrives, and ordinary KernelSHAP wants a background set of real samples "
    "to impute from. That puts you straight back to pooling the data you just "
    "avoided pooling.",
    "A result that only held for a pooled model would not be much use to a "
    "deployed fleet.",
], 1.0, 2.45, 11.2, size=16, gap=1.35)

card(s, 0.9, 6.0, 11.5, 0.95, fill=CARD_ALT)
txt(s, "What it costs: 2.1 points of accuracy (95.3 against 97.4 percent), "
       "and 26 numbers per robot for the explanation.\nWhat it buys: no raw "
       "sensor window ever leaves a robot.",
    1.15, 6.13, 11.0, 0.7, size=15, colour=GREEN, space=2)

# ---- 11 What crosses the network -------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "How It Works on Weights, Not Raw Data",
     "Your question 3. Three things cross the network; raw windows are not "
     "among them.")
table(s,
      ["What", "When", "Volume"],
      [["Model parameters", "every round, both directions", "212,613 params"],
       ["   ... per round, 4 clients", "", "6.49 MB"],
       ["   ... over 50 rounds", "", "324.42 MB"],
       ["Client sample counts", "once, to weight the average", "20 integers"],
       ["Per-channel means (baseline)", "once, for the explanation",
        "26 scalars"],
       ["Raw sensor windows", "never", "zero"]],
      1.0, 1.95, [4.6, 4.3, 2.6], row_h=0.52, size=14.5,
      row_cols=[WHITE, GREY, GREY, WHITE, GREEN, GREEN])

card(s, 0.9, 5.6, 11.5, 1.45, fill=CARD_ALT)
txt(s, "The honest caveat, and it is in the thesis", 1.15, 5.7, 11.0, 0.35,
    size=15, bold=True, colour=ORANGE)
txt(s, "This is cheap because of the baseline I chose, not because SHAP is "
       "private. SHAP needs a reference for an absent feature; I use the "
       "per-channel training mean, which reduces to 26 numbers. My flat "
       "configuration imputes from 40 real training windows instead, and a "
       "federated version of THAT would have to ship real sensor readings. "
       "Exactly the gap the Fed-SHAP literature closes differently.",
    1.15, 6.06, 11.0, 1.0, size=13.5, colour=GREY, space=2)

# ---- 12 Federated results --------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Both Findings Survive Federated Training",
     "FedAvg, 4 clients, 50 rounds, 2 local epochs, data never pooled")
table(s,
      ["", "Centralised", "FedAvg"],
      [["Accuracy", "97.4 %", "95.3 %"],
       ["Macro AUROC", "0.999", "0.998"],
       ["Flat: distinct top-1 channels", "1.0 +/- 0.0", "1.0 +/- 0.0"],
       ["Flat: cross-class correlation", "0.524 +/- 0.091", "0.472 +/- 0.109"],
       ["Windowed: distinct top-1", "2.4 +/- 0.8", "2.3 +/- 0.5"],
       ["Windowed: cross-class corr.", "0.202 +/- 0.077", "0.143 +/- 0.034"]],
      1.0, 1.95, [4.6, 3.5, 3.4], row_h=0.5, size=14.5,
      row_cols=[WHITE, WHITE, RED, RED, GREEN, GREEN])

txt(s, "The failure and the remedy both transfer. Across 8 estimation runs "
       "spanning two training regimes, no exception.",
    1.0, 5.5, 11.3, 0.4, size=17, bold=True, colour=YELLOW)
txt(s, "Disclosed in the thesis: the 4 clients are simulated in one process, "
       "as is usual for evaluating federated optimisation. The communication "
       "volumes are computed from the parameter count and the round schedule, "
       "not measured on a link. Also, only the 2 KernelSHAP variants were run "
       "federated, because they carry the claim being tested.",
    1.0, 6.0, 11.3, 1.1, size=13.5, colour=ORANGE, space=2)

# ---- 13 Recent Fed-SHAP work -----------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Recent Work on Federated SHAP",
     "Your question 1. It became an active topic in the last year.")
table(s,
      ["Work", "Venue", "Approach"],
      [["Ducange et al., Federated SHAP", "Machine Learning, Jan 2026",
        "builds the background set federatedly"],
       ["Fed-SHAP for brain tumours", "Procedia CS, 2026",
        "same idea, non-IID medical imaging"],
       ["iFLASH", "IEEE, May 2026",
        "aggregates per-client SHAP explanations"],
       ["FastSHAP++", "2025",
        "differentially private, no shared background"],
       ["Federated XAI survey", "arXiv, 2026",
        "classifies Fed-SHAP as post-hoc"]],
      1.0, 1.95, [4.4, 3.2, 4.0], row_h=0.56, size=14,
      row_cols=[ACCENT, None, None, None, None])

card(s, 0.9, 5.05, 11.5, 1.75, fill=CARD_ALT)
txt(s, "Where I sit relative to them", 1.15, 5.17, 11.0, 0.35, size=16,
    bold=True, colour=YELLOW)
txt(s, "They solve the background-set problem: Ducange et al. use federated "
       "fuzzy C-means for tabular data and a federated GAN for images, and "
       "report SHAP values up to 3x closer to the centralised ones. I avoid "
       "the problem instead, by choosing a baseline that reduces to a mean "
       "vector. Cheaper, weaker in general, free in my case.\n"
       "None of the five addresses time series. That is the gap this thesis "
       "sits in, and the related-work paragraph still has to be written.",
    1.15, 5.53, 11.0, 1.2, size=13.5, colour=GREY, space=2)

# ---- 14 SHAP vs other XAI --------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "SHAP Against the Alternatives",
     "Your question 5. An LSTM is not interpretable by design, so post-hoc is "
     "the only option.")
table(s,
      ["Approach", "Problem for this setting"],
      [["LIME", "explanation depends on how the local neighbourhood was "
               "sampled; no uniqueness guarantee"],
       ["Integrated Gradients, DeepLIFT",
        "cheaper and axiomatic, but need model internals and a baseline, and "
        "no baseline is neutral for sensor data"],
       ["Attention weights", "Jain and Wallace: can be changed a great deal "
                             "without changing the output. My LSTM has no "
                             "attention anyway"],
       ["Counterfactuals", "good question for a technician, but answering it "
                           "means generating temporally plausible sequences"]],
      1.0, 1.95, [4.0, 7.6], row_h=0.88, size=13.5)

txt(s, "Why SHAP: it is what practitioners actually use, and its axiomatic "
       "footing states its assumptions openly.",
    1.0, 6.1, 11.3, 0.4, size=16, colour=WHITE)
txt(s, "That is what makes them testable. The thesis tests one of them, "
       "feature independence, and shows it fails at 10 Hz.",
    1.0, 6.55, 11.3, 0.4, size=17, bold=True, colour=YELLOW)

# ---- 15 Limitations --------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "What I Am Not Claiming",
     "All six are written into the conclusion")
bullets(s, [
    "Grouping, coalition budget and baseline change together, so finding 2 "
    "cannot be attributed to grouping alone.",
    "Each model is one training run with one seed. Only the 2 KernelSHAP "
    "variants were repeated over estimator seeds, so TimeSHAP at 0.65 and the "
    "perturbation method at 0.60 must not be ranked against windowed SHAP at "
    "0.56 +/- 0.02.",
    "The federated check covers 2 of the 4 methods.",
    "The fourth method is suffix-masking perturbation, not published WinIT.",
    "Declared domains name a subsystem, not individual channels, so no "
    "per-sensor claims.",
    "Stride 32 against window 60 means adjacent windows overlap, so the "
    "stratified split is not strictly independent.",
], 1.0, 1.85, 11.2, size=15, gap=0.82)

# ---- 16 Storyline ----------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Proposed Storyline",
     "Responding to your note that the contributions are not yet clearly "
     "articulated")
card(s, 0.8, 1.8, 5.6, 2.1, fill=CARD_ALT)
txt(s, "How it currently reads", 1.05, 1.92, 5.1, 0.35, size=16, bold=True,
    colour=ORANGE)
txt(s, "\"I compared four attribution methods on a robot fleet, and here are "
       "the scores.\"\n\nA method comparison. The reader gets a table and no "
       "claim to carry away.",
    1.05, 2.32, 5.1, 1.5, size=14, colour=GREY, space=4)

card(s, 6.9, 1.8, 5.6, 2.1, fill=CARD_ALT)
txt(s, "What I propose instead", 7.15, 1.92, 5.1, 0.35, size=16, bold=True,
    colour=GREEN)
txt(s, "\"The standard way of applying SHAP to time series silently destroys "
       "class sensitivity, and the metric everyone reports cannot see it. "
       "Here is the cheap fix and the evidence it is real.\"",
    7.15, 2.32, 5.1, 1.5, size=14, colour=GREY, space=4)

txt(s, "What changes in the document:", 0.9, 4.1, 11.4, 0.4, size=17,
    bold=True, colour=ACCENT)
bullets(s, [
    "Chapter 1 and the abstract get reframed around finding 1, with findings "
    "2 and 3 as the response to it.",
    "Federated becomes the deployment argument, not a second contribution. "
    "It answers \"does this matter in the field\", not \"here is another "
    "method\".",
    "Related work gains a Fed-SHAP paragraph citing the five papers above.",
    "The XAI comparison in Chapter 2 grows from 14 lines to about half a page.",
], 1.0, 4.6, 11.2, size=15, gap=0.62)
txt(s, "No new experiments. This is a framing rewrite, which is what one month "
       "allows.",
    1.0, 7.0, 11.2, 0.4, size=15, colour=YELLOW)

# ---- 17 Plan ---------------------------------------------------------------
s = prs.slides.add_slide(BLANK)
bg(s)
head(s, "Plan to 15 January")
table(s,
      ["When", "What"],
      [["This week", "Fed-SHAP related-work paragraph and bibliography entries"],
       ["This week", "Expand the XAI comparison in Chapter 2"],
       ["Week of 15 Dec", "Reframe Chapter 1 and the abstract per the "
                          "storyline above"],
       ["Week of 22 Dec", "Verify 4 flagged citations; full read-through"],
       ["Week of 5 Jan", "Formatting, declaration page, final compile"],
       ["15 Jan", "Submit"]],
      1.0, 1.95, [3.0, 8.6], row_h=0.58, size=15,
      row_cols=[None, None, None, None, None, GREEN])

txt(s, "Open question for you", 1.0, 5.6, 11.3, 0.4, size=17, bold=True,
    colour=ACCENT)
txt(s, "Is the storyline on the previous slide the one you want? If so I start "
       "the Chapter 1 rewrite this week.\nFour citations also need your eye, "
       "including the FedRLMem entry I cite 8 times.",
    1.0, 6.05, 11.3, 0.8, size=16, colour=WHITE, space=2)

out = ROOT / "MA_Siddiqui_Progress_Dec2026.pptx"
prs.save(out)
print("wrote %s (%d slides)" % (out.name, len(prs.slides._sldIdLst)))
