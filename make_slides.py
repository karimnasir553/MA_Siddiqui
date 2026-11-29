import pathlib
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image

DARK_BG  = RGBColor(0x1E, 0x1E, 0x2E)
CARD     = RGBColor(0x2A, 0x2A, 0x3E)
ACCENT   = RGBColor(0x89, 0xB4, 0xFA)
WHITE    = RGBColor(0xFF, 0xFF, 0xFF)
GREY     = RGBColor(0xCC, 0xCC, 0xDD)
GREEN    = RGBColor(0xA6, 0xE3, 0xA1)
YELLOW   = RGBColor(0xF9, 0xE2, 0xAF)
ORANGE   = RGBColor(0xFA, 0xB3, 0x87)
RED      = RGBColor(0xF3, 0x8B, 0xA8)

ROOT = pathlib.Path(__file__).parent
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.33), Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(s):
    sh = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    sh.fill.solid(); sh.fill.fore_color.rgb = DARK_BG; sh.line.fill.background()


def txt(s, t, l, tp, w, h, size=18, bold=False, colour=WHITE, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(l), Inches(tp), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = t
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = colour


def card(s, l, t, w, h, fill=CARD):
    sh = s.shapes.add_shape(1, Inches(l), Inches(t), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
    return sh


def head(s, title, sub=None):
    txt(s, title, 0.7, 0.4, 12, 0.8, size=29, bold=True, colour=ACCENT)
    b = s.shapes.add_shape(1, Inches(0.7), Inches(1.22), Inches(11.9), Inches(0.05))
    b.fill.solid(); b.fill.fore_color.rgb = ACCENT; b.line.fill.background()
    if sub:
        txt(s, sub, 0.7, 1.35, 11.9, 0.4, size=14, colour=GREY)


def table(s, headers, rows, lx, ty, widths, row_h=0.46, size=13, row_cols=None):
    x = lx
    for h, w in zip(headers, widths):
        txt(s, h, x, ty, w, 0.35, size=size, bold=True, colour=YELLOW); x += w
    ln = s.shapes.add_shape(1, Inches(lx), Inches(ty+0.36), Inches(sum(widths)), Inches(0.02))
    ln.fill.solid(); ln.fill.fore_color.rgb = ACCENT; ln.line.fill.background()
    for r, row in enumerate(rows):
        ry = ty + 0.46 + r*row_h
        card(s, lx-0.1, ry-0.05, sum(widths)+0.2, row_h-0.04,
             fill=CARD if r % 2 == 0 else RGBColor(0x24, 0x24, 0x38))
        col = row_cols[r] if row_cols else WHITE
        x = lx
        for v, w in zip(row, widths):
            txt(s, str(v), x, ry, w, 0.35, size=size, colour=col); x += w


def picture(s, rel, bx, by, bw, bh):
    p = ROOT / rel
    if not p.exists():
        txt(s, f'[missing {p.name}]', bx, by+bh/2, bw, 0.4, size=13,
            colour=ORANGE, align=PP_ALIGN.CENTER); return
    with Image.open(p) as im: iw, ih = im.size
    ar = iw/ih; w, h = bw, bw/ar
    if h > bh: h, w = bh, bh*ar
    s.shapes.add_picture(str(p), Inches(bx+(bw-w)/2), Inches(by+(bh-h)/2), Inches(w), Inches(h))


# ── 1 Title ──────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
txt(s, "Explainable Failure Analysis\nin Time-Series Data Using SHAP", 0.7, 1.3, 11.9, 1.8,
    size=36, bold=True, align=PP_ALIGN.CENTER)
txt(s, "Progress Update  —  KernelSHAP  ·  TimeSHAP  ·  WinIT", 0.7, 3.25, 11.9, 0.6,
    size=20, colour=ACCENT, align=PP_ALIGN.CENTER)
txt(s, "Abdul Karim Nasir Siddiqui   ·   Friedrich-Alexander-Universität Erlangen-Nürnberg",
    0.7, 5.35, 11.9, 0.5, size=16, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "Supervisor: Prof. Dr.-Ing. habil. Philipp Beckerle   ·   November 2026",
    0.7, 5.82, 11.9, 0.5, size=15, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "Evaluated on MoboFleet (Ren et al., FedRLMem)", 0.7, 6.35, 11.9, 0.4,
    size=13, colour=GREY, align=PP_ALIGN.CENTER)

# ── 2 Question ───────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Question")
txt(s, "Can general-purpose explanation methods\nlocalize faults on MoboFleet?",
    0.9, 2.0, 11.5, 1.5, size=30, bold=True)
txt(s, "Your FedRLMem is purpose-built for this. I test whether off-the-shelf\n"
       "post-hoc attribution reaches the same place.",
    0.9, 3.9, 11.5, 1.2, size=18, colour=GREY)

# ── 3 Setup ──────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Setup")
for i, (v, l) in enumerate([("9,828", "windows"), ("4", "robots"),
                            ("5", "classes"), ("26", "sensors")]):
    lx = 0.8 + i*3.0
    card(s, lx, 1.85, 2.7, 1.4)
    txt(s, v, lx, 2.05, 2.7, 0.7, size=27, bold=True, colour=ACCENT, align=PP_ALIGN.CENTER)
    txt(s, l, lx, 2.78, 2.7, 0.4, size=14, colour=GREY, align=PP_ALIGN.CENTER)

txt(s, "Supervised LSTM  —  (60, 26) input, 128 hidden, 2 layers, stratified 80/20 split",
    0.9, 3.6, 11.5, 0.5, size=17, colour=WHITE)
txt(s, "All three methods explain the SAME trained model, so differences are the method's,\nnot the model's.",
    0.9, 4.3, 11.5, 0.9, size=17, colour=YELLOW)
txt(s, "Note: your FedRLMem is unsupervised and trains on fault-free data only.\n"
       "Mine is supervised. Different setting — the comparison is indicative, not like-for-like.",
    0.9, 5.6, 11.5, 1.0, size=14, colour=ORANGE)

# ── 4 Three methods ──────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Three Methods, One Difference")
for i, (n, l, c) in enumerate([("KernelSHAP", "flattens (60,26)\ninto 1560 features", ORANGE),
                               ("TimeSHAP", "keeps the sequence\ncoalition sampling", GREEN),
                               ("WinIT", "keeps the sequence\nsuffix masking", GREEN)]):
    lx = 0.8 + i*4.0
    card(s, lx, 2.2, 3.6, 2.2)
    txt(s, n, lx, 2.45, 3.6, 0.5, size=21, bold=True, colour=c, align=PP_ALIGN.CENTER)
    txt(s, l, lx+0.2, 3.1, 3.2, 1.0, size=15, colour=WHITE, align=PP_ALIGN.CENTER)
txt(s, "WinIT had no package — implemented from the ICLR 2023 paper.",
    0.9, 5.0, 11.5, 0.5, size=17, colour=GREY)
txt(s, "Whether the sequence survives is the only variable that matters here.",
    0.9, 5.7, 11.5, 0.6, size=19, bold=True, colour=YELLOW)

# ── 4b How WinIT was implemented ─────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "How I Implemented WinIT", "No package exists — built from Leung et al., ICLR 2023")

txt(s, "Step 1  —  mask the suffix", 0.9, 1.75, 11.5, 0.4, size=18, bold=True, colour=ACCENT)
txt(s, "For each timestep t, replace everything from t onward with a baseline\n"
       "(per-feature mean of the training set), then re-run the model.",
    1.2, 2.15, 11.0, 0.8, size=15, colour=WHITE)

txt(s, "Step 2  —  finite difference", 0.9, 3.0, 11.5, 0.4, size=18, bold=True, colour=ACCENT)
card(s, 1.2, 3.42, 10.8, 1.25, fill=RGBColor(0x24, 0x24, 0x38))
txt(s, "raw(t)  =  f(x)  −  f(x with [t…T) masked)          raw(T) = 0",
    1.5, 3.56, 10.2, 0.4, size=16, colour=WHITE)
txt(s, "importance(t)  =  raw(t)  −  raw(t+1)",
    1.5, 4.02, 10.2, 0.45, size=18, bold=True, colour=GREEN)
txt(s, "→ the marginal contribution of timestep t alone", 1.5, 4.42, 10.2, 0.3,
    size=13, colour=GREY)

txt(s, "Step 3  —  feature level", 0.9, 4.85, 11.5, 0.4, size=18, bold=True, colour=ACCENT)
txt(s, "At the most important timesteps, restore ONE sensor at a time from the masked\n"
       "window and measure how far the prediction moves back. That sensor's contribution.",
    1.2, 5.25, 11.0, 0.8, size=15, colour=WHITE)

card(s, 0.9, 6.25, 11.5, 0.85, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "All 60 masked variants go through the model in ONE batched forward pass — "
       "60 timesteps × 26 sensors × 10 windows × 5 classes stays tractable on CPU.",
    1.2, 6.45, 11.0, 0.5, size=14, bold=True, colour=GREEN)

# ── 4c Adapting the other two ────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Adapting the Other Two")

card(s, 0.9, 1.8, 5.4, 2.6)
txt(s, "KernelSHAP", 1.15, 2.0, 5.0, 0.45, size=20, bold=True, colour=ORANGE)
txt(s, "•  Flatten (60, 26) → 1560 features\n\n"
       "•  Lasso solver fails: 1560 features\n    against ~50 coalition samples\n\n"
       "•  Set l1_reg = 0 to fall back to OLS\n\n"
       "•  Reshape output back to (60, 26)",
    1.15, 2.5, 5.0, 1.8, size=14, colour=WHITE)

card(s, 7.0, 1.8, 5.4, 2.6)
txt(s, "TimeSHAP", 7.25, 2.0, 5.0, 0.45, size=20, bold=True, colour=GREEN)
txt(s, "•  Library expects a scalar output\n\n"
       "•  Our model is 5-class softmax\n\n"
       "•  Wrap it once per class to return\n    P(class = c), run 5 times\n\n"
       "•  Use pruning → local_feat per window",
    7.25, 2.5, 5.0, 1.8, size=14, colour=WHITE)

txt(s, "Keeping the comparison fair", 0.9, 4.7, 11.5, 0.45, size=19, bold=True, colour=YELLOW)
for i, line in enumerate([
        "One LSTM trained once; all three methods load the SAME saved weights",
        "Same test split, same windows explained, same baseline definition",
        "Seeded (torch.manual_seed(42)) so the model is reproducible"]):
    txt(s, "✓", 1.2, 5.2 + i*0.46, 0.4, 0.4, size=16, colour=GREEN)
    txt(s, line, 1.7, 5.2 + i*0.46, 10.6, 0.4, size=15, colour=WHITE)

txt(s, "Notebooks 11–14 in the repo: one per method, plus the comparison.",
    0.9, 6.75, 11.5, 0.4, size=13, colour=GREY)

# ── 5 Detection ──────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Detection Works", "Supervised LSTM, 1,966 held-out windows")
table(s, ["Class", "Prec.", "Recall", "F1", "AUROC"],
      [["normal", "0.993", "0.978", "0.985", "1.000"],
       ["caster_wheel_jam", "0.979", "0.964", "0.971", "0.999"],
       ["added_load_2.5kg", "0.983", "0.971", "0.977", "0.999"],
       ["drive_wheel_cable", "0.951", "0.965", "0.958", "0.999"],
       ["thumbtack_fault", "0.948", "0.990", "0.969", "1.000"],
       ["MACRO", "0.971", "0.974", "0.972", "0.999"]],
      1.5, 1.95, [3.6, 1.7, 1.7, 1.7, 1.7], row_h=0.55, size=15,
      row_cols=[WHITE]*5 + [GREEN])
txt(s, "97.4% accuracy.  So any failure to localize is the method's, not the model's.",
    0.9, 6.0, 11.5, 0.6, size=18, bold=True, colour=GREEN)

# ── 6 How scored ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "How Localization Is Scored")
txt(s, "Using YOUR declared fault domains from metadata.json —\n"
       "not statistics derived from the data.",
    0.9, 1.9, 11.5, 1.1, size=21, bold=True, colour=GREEN)
table(s, ["Fault", "Declared domain", "Size"],
      [["caster_wheel_jam", "motor currents, PWMs, IMU acc", "7 / 26"],
       ["added_load_2.5kg", "IMU angvel+orient, currents, PWMs", "7 / 26"],
       ["drive_wheel_cable", "angvel_z, odom_angtw_z, currents, PWMs", "8 / 26"],
       ["thumbtack_fault", "all IMU axes, currents, PWMs", "10 / 26"]],
      0.9, 3.3, [3.3, 6.3, 1.6], row_h=0.5, size=14)
card(s, 0.9, 5.7, 11.5, 1.1, fill=RGBColor(0x3A, 0x2A, 0x1A))
txt(s, "Domains cover 7–10 of 26 sensors, so random Top-1 is already 27–38%.\n"
       "Random baseline is shown on every result.",
    1.2, 5.9, 11.0, 0.8, size=16, bold=True, colour=ORANGE)

# ── 7 Localization results ───────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Localization Results", "Mean over the 4 faults")
table(s, ["Method", "Top-1", "Top-3", "Precision@5"],
      [["TimeSHAP", "1.00", "1.00", "0.65"],
       ["WinIT", "0.50", "0.75", "0.60"],
       ["KernelSHAP", "1.00", "1.00", "0.40"],
       ["Random baseline", "0.31", "0.68", "0.31"]],
      2.2, 2.0, [3.4, 1.9, 1.9, 2.4], row_h=0.62, size=17,
      row_cols=[GREEN, GREEN, ORANGE, GREY])
txt(s, "Top-1 and Top-3 barely separate the methods — random already scores 0.31 / 0.68.",
    0.9, 4.9, 11.5, 0.5, size=16, colour=GREY)
txt(s, "Precision@5 is the metric that discriminates here.",
    0.9, 5.5, 11.5, 0.5, size=19, bold=True, colour=YELLOW)
txt(s, "Sequence-aware: 0.60–0.65   ·   KernelSHAP: 0.40   ·   Random: 0.31",
    0.9, 6.1, 11.5, 0.5, size=17, colour=WHITE)

# ── 8 The real finding ───────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Robust Finding")
txt(s, "KernelSHAP names the same sensor for every class.",
    0.9, 1.8, 11.5, 0.6, size=25, bold=True, colour=RED)
card(s, 0.9, 2.6, 11.5, 0.95, fill=RGBColor(0x3A, 0x1A, 0x1A))
txt(s, "wheel_status_pwm_right  ×  normal, caster, load, cable, thumbtack",
    1.2, 2.85, 11.0, 0.5, size=18, bold=True, colour=RED)
txt(s, "It scores perfect Top-1 only because pwm_right sits in every declared domain.\n"
       "It is right by coincidence, while discriminating nothing.",
    0.9, 3.75, 11.5, 0.9, size=17, colour=WHITE)
table(s, ["Method", "Distinct top-1 across 5 classes", "Cross-class ρ"],
      [["WinIT", "4 / 5", "0.322"],
       ["TimeSHAP", "3 / 5", "0.285"],
       ["KernelSHAP", "1 / 5", "0.588"]],
      2.4, 4.8, [2.8, 5.0, 2.2], row_h=0.5, size=15,
      row_cols=[GREEN, GREEN, RED])

# ── 9 Figure: KernelSHAP ─────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "KernelSHAP — Same Answer Every Class",
     "Green bars = sensors inside the declared fault domain")
picture(s, 'reports/figures/robo_fleet/kernelshap_feature_importance.png', 0.9, 1.85, 11.5, 4.5)
card(s, 0.9, 6.5, 11.5, 0.7)
txt(s, "Top bar is pwm_right in all five panels.", 1.2, 6.67, 11.0, 0.4,
    size=16, bold=True, colour=RED)

# ── 10 Figure: WinIT ─────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "WinIT — Different Answer Per Fault",
     "Same model, same data, same scale")
picture(s, 'reports/figures/robo_fleet/winit_feature_importance.png', 0.9, 1.85, 11.5, 4.5)
card(s, 0.9, 6.5, 11.5, 0.7)
txt(s, "Four of five classes get a distinct top sensor.", 1.2, 6.67, 11.0, 0.4,
    size=16, bold=True, colour=GREEN)

# ── 11 Figure: TimeSHAP ──────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "TimeSHAP — Independent Confirmation",
     "Coalition sampling, not masking — different mathematics")
picture(s, 'reports/figures/robo_fleet/timeshap_feature_importance.png', 0.9, 1.85, 11.5, 4.5)
card(s, 0.9, 6.5, 11.5, 0.7)
txt(s, "Agrees with WinIT at J = 0.52, versus 0.28–0.32 against KernelSHAP.",
    1.2, 6.67, 11.0, 0.4, size=16, bold=True, colour=GREEN)

# ── 12 Figure: temporal ──────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "WinIT Also Says When",
     "Importance across the 60 timesteps of a window")
picture(s, 'reports/figures/robo_fleet/winit_temporal_importance.png', 0.9, 1.85, 11.5, 4.4)
card(s, 0.9, 6.45, 11.5, 0.75)
txt(s, "KernelSHAP cannot produce this — flattening removes any notion of ordering.",
    1.2, 6.63, 11.0, 0.4, size=16, bold=True, colour=YELLOW)

# ── 13 Metric caveat ─────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Important: My Metric ≠ Your Metric")
table(s, ["", "Your diagnose script", "Mine (so far)"],
      [["Unit", "per window", "per fault class"],
       ["Output", "% of windows hit", "binary 0 / 1"],
       ["Example", "Top-1 = 46.0 … 97.0", "Top-1 = 0 or 1"]],
      1.4, 1.9, [2.2, 4.6, 3.8], row_h=0.55, size=16)
txt(s, "So my numbers are NOT yet comparable to Table III of your paper.",
    0.9, 4.1, 11.5, 0.6, size=20, bold=True, colour=ORANGE)
card(s, 0.9, 4.9, 11.5, 1.6, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "Next step", 1.2, 5.05, 11.0, 0.4, size=16, bold=True, colour=GREEN)
txt(s, "Re-score all three methods per-window using your masked_topk and\n"
       "topk_baseline_pct functions, so the SHAP methods drop directly into\n"
       "your published localization table alongside FedRLMem.",
    1.2, 5.45, 11.0, 1.0, size=16, colour=WHITE)

# ── 14 Methodology finding ───────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Side Finding, From the Earlier Pilot Data")
txt(s, "A model can look fine and explain nothing.",
    0.9, 1.9, 11.5, 0.6, size=25, bold=True, colour=YELLOW)
card(s, 0.9, 2.7, 5.4, 1.7, fill=RGBColor(0x3A, 0x1A, 0x1A))
txt(s, "91%", 1.2, 2.95, 2.2, 0.8, size=34, bold=True, colour=RED)
txt(s, "train", 1.2, 3.75, 2.2, 0.4, size=13, colour=GREY)
txt(s, "23%", 3.8, 2.95, 2.2, 0.8, size=34, bold=True, colour=RED)
txt(s, "test", 3.8, 3.75, 2.2, 0.4, size=13, colour=GREY)
card(s, 7.0, 2.7, 5.4, 1.7, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "96%", 7.3, 2.95, 3.0, 0.8, size=34, bold=True, colour=GREEN)
txt(s, "test, after the fix", 7.3, 3.75, 3.4, 0.4, size=13, colour=GREY)
txt(s, "Cumulative counters (encoder ticks, odometry, position) act as a proxy for time\n"
       "and dominated every attribution. Dropping them changed nothing about the model.",
    0.9, 4.7, 11.5, 1.0, size=16, colour=WHITE)
txt(s, "Relevant to MoboFleet: the 26 features are kinematic and actuation only —\nno cumulative counters. That choice matters more than it looks.",
    0.9, 5.9, 11.5, 0.9, size=16, colour=YELLOW)

# ── 15 Next ──────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Next Steps")
for i, (t, d, c) in enumerate([
        ("Per-window re-scoring", "match your metric so results enter your Table III", GREEN),
        ("Repeat with 3–5 seeds", "report mean ± std instead of single runs", GREEN),
        ("Write up", "thesis submission is December", YELLOW)]):
    ty = 1.9 + i*1.15
    card(s, 0.9, ty, 11.5, 0.95)
    txt(s, t, 1.2, ty+0.1, 4.2, 0.45, size=18, bold=True, colour=c)
    txt(s, d, 5.6, ty+0.14, 6.6, 0.45, size=15, colour=GREY)

txt(s, "Questions for you", 0.9, 5.55, 11.5, 0.5, size=19, bold=True, colour=YELLOW)
txt(s, "1.  Is the supervised setting a fair contrast to report against FedRLMem?\n"
       "2.  Could we record a short session with faults I define myself?",
    0.9, 6.05, 11.5, 1.0, size=17, colour=WHITE)

# ── Notes ────────────────────────────────────────────────────────────────────
notes = [
 "Progress update. I have been applying three post-hoc explanation methods to MoboFleet, the "
 "dataset from your FedRLMem paper. Headline: detection is solved, and the interesting result is "
 "about how the explanation methods differ from each other.",

 "The question. Your FedRLMem does detection and localization with a purpose-built federated "
 "prototype method. I am asking whether general-purpose post-hoc attribution, the kind people "
 "reach for by default, gets to the same place on the same data.",

 "Setup. Nine thousand eight hundred windows, four robots, five classes, twenty six sensors. I "
 "train one supervised LSTM and all three explanation methods run on those identical weights, so "
 "any difference is the method's. Important caveat to state aloud: yours is unsupervised and "
 "trains on fault-free data only, mine is supervised, so this is indicative rather than like for like.",

 "The three methods. The only structural difference that matters is whether the sequence survives. "
 "KernelSHAP flattens sixty by twenty six into fifteen hundred and sixty independent features. "
 "TimeSHAP and WinIT keep it. WinIT had no package so I implemented it from the ICLR paper.",

 "How WinIT works, since I had to build it. For each timestep t, I replace everything from t "
 "onward with the training-set mean and re-run the model. That gives raw of t, the drop in "
 "predicted probability caused by losing the whole suffix. The marginal contribution of timestep t "
 "alone is then the difference between raw of t and raw of t plus one. For the feature level I "
 "take the most important timesteps, restore one sensor at a time from the masked window, and "
 "measure how far the prediction comes back. Practically, all sixty masked variants go through the "
 "model in one batched pass, which is what makes it tractable on CPU.",

 "The other two needed adapting too. KernelSHAP flattens to fifteen hundred and sixty features, "
 "and at that dimensionality its Lasso solver fails because there are far more features than "
 "coalition samples, so I set l1_reg to zero to fall back on ordinary least squares. TimeSHAP "
 "expects a scalar output but our model is five-class softmax, so I wrap it once per class and run "
 "it five times. The important part for fairness: one LSTM trained once, and all three methods "
 "load the same saved weights and explain the same windows.",

 "Detection first, so we can rule the model out as the problem. Ninety seven point four percent "
 "accuracy, macro AUROC nought point nine nine nine, every class above nought point nine five F1.",

 "Scoring. I use your declared fault domains from metadata.json rather than deriving ground truth "
 "from the data. Important caveat: those domains cover seven to ten of twenty six sensors, so "
 "random Top-1 is already twenty seven to thirty eight percent. I show the random baseline everywhere.",

 "Results. Top-1 and Top-3 barely separate anything because random already scores so high. "
 "Precision at five is the metric that discriminates: sequence-aware methods reach nought point six "
 "to nought point six five, KernelSHAP nought point four, random nought point three one.",

 "This is the robust finding. KernelSHAP returns pwm_right as the top sensor for all five classes, "
 "including normal. It achieves perfect Top-1 purely because pwm_right happens to belong to every "
 "declared domain. One distinct top-1 out of five classes, against four out of five for WinIT.",

 "Here it is visually. Five panels, one per class, green bars are sensors inside the declared "
 "domain. Point at the top bar in each panel, it is pwm_right every time.",

 "The same panels from WinIT on the same model. Four of the five classes now have a different top "
 "sensor, and more of the green domain sensors are ranked highly.",

 "TimeSHAP independently. Different mathematics, coalition sampling rather than masking, and I "
 "tuned nothing to make them agree. It lands close to WinIT, Jaccard nought point five two, versus "
 "under nought point three two against KernelSHAP.",

 "Something only sequence-aware methods can give: importance across the sixty timesteps. "
 "KernelSHAP cannot produce this chart at all once the window is flattened.",

 "This slide is the one I most want your input on. My scoring is per fault class and binary. Your "
 "diagnose script scores per window and reports a percentage, which is why your Table III has "
 "numbers like forty six and ninety seven. So my numbers are not yet comparable to yours. The fix "
 "is to re-score per window using your own masked_topk and baseline functions, which would put "
 "these three methods directly into your table.",

 "A side finding from the earlier single-robot pilot data. Cumulative counters, encoder ticks and "
 "odometry, acted as a proxy for time and dominated every attribution. The model looked fine at "
 "ninety one percent on training data while scoring twenty three on test. Worth noting that "
 "MoboFleet's twenty six features are kinematic and actuation only, with no cumulative counters, "
 "which avoids this entirely.",

 "Next steps and two questions. First, whether contrasting a supervised setup against FedRLMem is "
 "fair to report, or whether I should frame it purely as a comparison among the three XAI methods. "
 "Second, whether we could record a short session with faults I define myself, which would give me "
 "ground truth I declared in advance.",
]
for sl, nt in zip(prs.slides, notes):
    sl.notes_slide.notes_text_frame.text = nt

out = ROOT / "MA_Siddiqui_Progress.pptx"
prs.save(out)
print(f"Saved: {out.name}  ({len(prs.slides)} slides)")
