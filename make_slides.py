import pathlib
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from PIL import Image

DARK_BG   = RGBColor(0x1E, 0x1E, 0x2E)
CARD_BG   = RGBColor(0x2A, 0x2A, 0x3E)
ACCENT    = RGBColor(0x89, 0xB4, 0xFA)
WHITE     = RGBColor(0xFF, 0xFF, 0xFF)
GREY      = RGBColor(0xCC, 0xCC, 0xDD)
GREEN     = RGBColor(0xA6, 0xE3, 0xA1)
YELLOW    = RGBColor(0xF9, 0xE2, 0xAF)
ORANGE    = RGBColor(0xFA, 0xB3, 0x87)
RED       = RGBColor(0xF3, 0x8B, 0xA8)

prs = Presentation()
prs.slide_width  = Inches(13.33)
prs.slide_height = Inches(7.5)
BLANK = prs.slide_layouts[6]


def bg(s):
    sh = s.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
    sh.fill.solid(); sh.fill.fore_color.rgb = DARK_BG; sh.line.fill.background()


def txt(s, text, l, t, w, h, size=18, bold=False, colour=WHITE, align=PP_ALIGN.LEFT):
    tb = s.shapes.add_textbox(Inches(l), Inches(t), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text
    r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = colour


def card(s, lx, ty, w, h, fill=CARD_BG):
    sh = s.shapes.add_shape(1, Inches(lx), Inches(ty), Inches(w), Inches(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = fill; sh.line.fill.background()
    return sh


def head(s, title):
    """Standard slide header."""
    txt(s, title, 0.7, 0.45, 12, 0.8, size=30, bold=True, colour=ACCENT)
    b = s.shapes.add_shape(1, Inches(0.7), Inches(1.3), Inches(11.9), Inches(0.05))
    b.fill.solid(); b.fill.fore_color.rgb = ACCENT; b.line.fill.background()


def points(s, items, top=1.9, size=18, gap=0.75, colour=WHITE, lx=0.9):
    for i, it in enumerate(items):
        txt(s, "•", lx, top + i*gap, 0.4, 0.5, size=size, colour=ACCENT)
        txt(s, it, lx + 0.45, top + i*gap, 11.3, 0.7, size=size, colour=colour)


def picture(s, path, bx, by, bw, bh):
    """Insert an image centred inside the box, preserving aspect ratio."""
    p = pathlib.Path(path)
    if not p.exists():
        txt(s, f"[missing figure: {p.name}]", bx, by + bh/2, bw, 0.5,
            size=14, colour=ORANGE, align=PP_ALIGN.CENTER)
        return
    with Image.open(p) as im:
        iw, ih = im.size
    ar = iw / ih
    w, h = bw, bw / ar
    if h > bh:
        h, w = bh, bh * ar
    s.shapes.add_picture(str(p), Inches(bx + (bw - w)/2), Inches(by + (bh - h)/2),
                         Inches(w), Inches(h))


def figure_slide(s, title, path, takeaway, takeaway_colour=GREEN, sub=None):
    """Header + one large figure + a single takeaway line."""
    head(s, title)
    if sub:
        txt(s, sub, 0.9, 1.5, 11.5, 0.4, size=15, colour=GREY)
    picture(s, path, 0.9, 1.95, 11.5, 4.35)
    card(s, 0.9, 6.45, 11.5, 0.75)
    txt(s, takeaway, 1.2, 6.62, 11.0, 0.5, size=17, bold=True, colour=takeaway_colour)


# ── 1 Title ──────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
txt(s, "Explainable Failure Analysis\nin Time-Series Data",
    0.7, 1.5, 11.9, 1.8, size=40, bold=True, align=PP_ALIGN.CENTER)
txt(s, "KernelSHAP  ·  TimeSHAP  ·  WinIT   on real robot fault data",
    0.7, 3.4, 11.9, 0.6, size=20, colour=ACCENT, align=PP_ALIGN.CENTER)
txt(s, "Abdul Karim Nasir Siddiqui   ·   FAU   ·   October 2026",
    0.7, 5.6, 11.9, 0.5, size=16, colour=GREY, align=PP_ALIGN.CENTER)

# ── 2 The question ───────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Question")
txt(s, "When a model flags a failure,\nwhich sensor caused it?",
    0.9, 2.1, 11.5, 1.4, size=32, bold=True)
txt(s, "And does the explanation method change the answer?",
    0.9, 3.9, 11.5, 0.7, size=22, colour=YELLOW)

# ── 3 Three methods ──────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Three Methods, One Difference")
for i, (name, line, col) in enumerate([
        ("KernelSHAP", "Flattens the sequence", ORANGE),
        ("TimeSHAP",   "Keeps the sequence",    GREEN),
        ("WinIT",      "Keeps the sequence",    GREEN)]):
    lx = 0.8 + i * 4.0
    card(s, lx, 2.3, 3.6, 2.0)
    txt(s, name, lx, 2.6, 3.6, 0.5, size=22, bold=True, colour=col, align=PP_ALIGN.CENTER)
    txt(s, line, lx+0.2, 3.3, 3.2, 0.7, size=16, colour=WHITE, align=PP_ALIGN.CENTER)

txt(s, "That is the only variable that matters in this thesis.",
    0.9, 5.3, 11.5, 0.6, size=20, bold=True, colour=YELLOW)

# ── 4 Two stages ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Two Stages")

card(s, 0.9, 2.1, 5.4, 2.8, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "Stage 1", 1.2, 2.35, 5.0, 0.5, size=20, bold=True, colour=GREEN)
txt(s, "Jet engines  (NASA)", 1.2, 2.9, 5.0, 0.5, size=22, bold=True, colour=WHITE)
txt(s, "Does the pipeline work\non data we understand?", 1.2, 3.5, 5.0, 0.9, size=16, colour=GREY)
txt(s, "✓  Done", 1.2, 4.4, 5.0, 0.4, size=18, bold=True, colour=GREEN)

card(s, 7.0, 2.1, 5.4, 2.8, fill=RGBColor(0x2A, 0x2A, 0x3E))
txt(s, "Stage 2", 7.3, 2.35, 5.0, 0.5, size=20, bold=True, colour=ACCENT)
txt(s, "The robot", 7.3, 2.9, 5.0, 0.5, size=22, bold=True, colour=WHITE)
txt(s, "Which sensor causes\neach real failure?", 7.3, 3.5, 5.0, 0.9, size=16, colour=GREY)
txt(s, "▶  Now", 7.3, 4.4, 5.0, 0.4, size=18, bold=True, colour=ACCENT)

txt(s, "Stage 1 proved the methods work. Stage 2 is the actual research question.",
    0.9, 5.5, 11.5, 0.7, size=19, colour=WHITE)

# ── 5 What I built ───────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "What I Built This Period")
for i, (item, detail) in enumerate([
        ("Three explainers",   "KernelSHAP, TimeSHAP, WinIT — all on one identical model"),
        ("WinIT from scratch", "no package exists for it"),
        ("Two bugs found",     "preprocessing faults that had silently broken earlier results"),
        ("A scoring method",   "checks explanations against what the fault physically does"),
        ("Automatic tables",   "detection and localization results regenerate on new data")]):
    ty = 2.0 + i * 0.88
    txt(s, "✓", 1.0, ty, 0.5, 0.5, size=19, colour=GREEN)
    txt(s, item, 1.6, ty, 3.6, 0.5, size=18, bold=True, colour=WHITE)
    txt(s, detail, 5.3, ty+0.05, 7.2, 0.5, size=15, colour=GREY)

card(s, 0.9, 6.3, 11.5, 0.8, fill=RGBColor(0x3A, 0x2A, 0x1A))
txt(s, "All of it runs on the pilot recording. The main data collection is still ahead.",
    1.2, 6.5, 11.0, 0.5, size=16, bold=True, colour=ORANGE)

# ── 5 The preprocessing problem ──────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "A Model Can Look Fine and Be Meaningless")

card(s, 0.9, 2.0, 5.4, 2.3, fill=RGBColor(0x3A, 0x1A, 0x1A))
txt(s, "Before", 1.1, 2.2, 5.0, 0.5, size=20, bold=True, colour=RED)
txt(s, "91%", 1.1, 2.75, 2.3, 0.8, size=38, bold=True, colour=RED)
txt(s, "on training data", 1.1, 3.5, 2.3, 0.4, size=13, colour=GREY)
txt(s, "23%", 3.7, 2.75, 2.3, 0.8, size=38, bold=True, colour=RED)
txt(s, "on test data", 3.7, 3.5, 2.3, 0.4, size=13, colour=GREY)

card(s, 7.0, 2.0, 5.4, 2.3, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "After", 7.2, 2.2, 5.0, 0.5, size=20, bold=True, colour=GREEN)
txt(s, "96%", 7.2, 2.75, 3.0, 0.8, size=38, bold=True, colour=GREEN)
txt(s, "on test data", 7.2, 3.5, 3.0, 0.4, size=13, colour=GREY)

txt(s, "Two causes:  odometry counters leaking time,  and a split that hid one fault entirely.",
    0.9, 4.7, 11.5, 0.6, size=17, colour=WHITE)
txt(s, "Neither was visible from any training metric.",
    0.9, 5.5, 11.5, 0.6, size=20, bold=True, colour=YELLOW)

# ── 6 The data ───────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Robot Data")
for i, (v, l) in enumerate([("81,450", "rows"), ("50", "sensors"),
                            ("2,715", "windows"), ("4", "classes")]):
    lx = 0.8 + i * 3.0
    card(s, lx, 1.9, 2.7, 1.5)
    txt(s, v, lx, 2.1, 2.7, 0.7, size=28, bold=True, colour=ACCENT, align=PP_ALIGN.CENTER)
    txt(s, l, lx, 2.85, 2.7, 0.4, size=14, colour=GREY, align=PP_ALIGN.CENTER)

txt(s, "What each fault turned out to be", 0.9, 3.8, 11.5, 0.5, size=20, bold=True, colour=YELLOW)
for i, (name, desc, col) in enumerate([
        ("Failure-1", "floor / cliff sensing   (weak signal)", YELLOW),
        ("Failure-2", "motor fault   (strong signal)",         ORANGE),
        ("Failure-3", "battery failure   (strong signal)",     RED)]):
    ty = 4.45 + i * 0.72
    txt(s, name, 1.1, ty, 2.5, 0.5, size=18, bold=True, colour=col)
    txt(s, desc, 3.8, ty, 8.5, 0.5, size=18, colour=WHITE)

# ── 7 Detection ──────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Model Works")
txt(s, "96%", 1.6, 2.2, 3.2, 1.3, size=54, bold=True, colour=GREEN, align=PP_ALIGN.CENTER)
txt(s, "accuracy", 1.6, 3.5, 3.2, 0.5, size=17, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "0.92", 5.1, 2.2, 3.2, 1.3, size=54, bold=True, colour=GREEN, align=PP_ALIGN.CENTER)
txt(s, "macro F1", 5.1, 3.5, 3.2, 0.5, size=17, colour=GREY, align=PP_ALIGN.CENTER)
txt(s, "0.999", 8.6, 2.2, 3.2, 1.3, size=54, bold=True, colour=GREEN, align=PP_ALIGN.CENTER)
txt(s, "macro AUROC", 8.6, 3.5, 3.2, 0.5, size=17, colour=GREY, align=PP_ALIGN.CENTER)

txt(s, "All four classes detected.  So any failure to explain is the method's fault, not the model's.",
    0.9, 5.1, 11.5, 0.8, size=19, colour=WHITE)

# ── 8 How we score explanations ──────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "How Do You Score an Explanation?")

card(s, 0.9, 2.0, 5.4, 2.4, fill=RGBColor(0x3A, 0x2A, 0x1A))
txt(s, "The usual way", 1.15, 2.2, 5.0, 0.5, size=19, bold=True, colour=ORANGE)
txt(s, "Hide the features it called\nimportant, see if the model\ngets worse.",
    1.15, 2.75, 5.0, 1.1, size=16, colour=WHITE)
txt(s, "Circular — the model judges itself.", 1.15, 3.85, 5.0, 0.4, size=14, colour=GREY)

card(s, 7.0, 2.0, 5.4, 2.4, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "Our way", 7.25, 2.2, 5.0, 0.5, size=19, bold=True, colour=GREEN)
txt(s, "A motor fault perturbs motor\ncurrent. Check whether the\nmethod names that sensor.",
    7.25, 2.75, 5.0, 1.1, size=16, colour=WHITE)
txt(s, "Ground truth from physics, not the model.", 7.25, 3.85, 5.0, 0.4, size=14, colour=GREY)

txt(s, "We know what each fault physically does — so we can simply check if the method is right.",
    0.9, 5.2, 11.5, 0.8, size=19, bold=True, colour=YELLOW)

# ── 9 THE RESULT ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "The Result")
txt(s, "Did the method name the right sensor?", 0.9, 1.75, 11.5, 0.5, size=18, colour=GREY)

for i, (name, val, col) in enumerate([
        ("WinIT",      "100%", GREEN),
        ("TimeSHAP",   "100%", GREEN),
        ("KernelSHAP", "0%",   RED),
        ("Random",     "7%",   GREY)]):
    ty = 2.45 + i * 1.02
    card(s, 0.9, ty, 11.5, 0.88)
    txt(s, name, 1.3, ty+0.17, 3.4, 0.6, size=21, bold=True, colour=col)
    txt(s, val,  5.2, ty+0.08, 2.2, 0.75, size=30, bold=True, colour=col)
    if i < 2:
        txt(s, "keeps the sequence", 8.0, ty+0.22, 4.0, 0.5, size=15, colour=GREY)
    elif i == 2:
        txt(s, "flattens the sequence", 8.0, ty+0.22, 4.0, 0.5, size=15, colour=GREY)

txt(s, "KernelSHAP scores below random.", 0.9, 6.65, 11.5, 0.5, size=20, bold=True, colour=RED)

# ── Figures: KernelSHAP failure ──────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
figure_slide(s, "KernelSHAP — The Same Answer Every Time",
             "reports/figures/robot_sensor_importance_per_class.png",
             "Look at the top bar in all four charts: velocity_right. It cannot tell the faults apart.",
             takeaway_colour=RED,
             sub="One chart per class. The top bar is what the method says matters most.")

# ── Figures: WinIT feature ───────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
figure_slide(s, "WinIT — A Different Answer Per Fault",
             "results/winit_feature_importance.png",
             "Motor fault → motor current.  Battery fault → voltage and charge.  Correct every time.",
             sub="Same four classes, same model. Now each chart has a different top bar.")

# ── Figures: TimeSHAP feature ────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
figure_slide(s, "TimeSHAP — Independently Agrees",
             "results/timeshap_feature_importance.png",
             "Completely different mathematics, same conclusion. That is why I believe the result.",
             sub="TimeSHAP uses coalition sampling; WinIT uses masking. They were not tuned to match.")

# ── Figures: WinIT temporal ──────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
figure_slide(s, "WinIT Also Says When",
             "results/winit_temporal_importance.png",
             "KernelSHAP cannot produce this chart at all — it has no concept of time.",
             takeaway_colour=YELLOW,
             sub="Importance across the 30 timesteps in a window, per class.")

# ── Figures: WinIT heatmap ───────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
figure_slide(s, "Which Sensor, And When",
             "results/winit_heatmap.png",
             "This is the thesis question answered in one picture, for each failure mode.",
             sub="Rows are sensors, columns are timesteps. Brighter means more important.")

# ── 10 Why believe it ────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Why This Is Credible")
points(s, [
    "Two methods, completely different mathematics, same answer",
    "They agree with each other far more than with KernelSHAP",
    "KernelSHAP names the same sensor for every class — it is not discriminating",
], top=2.1, size=19, gap=1.0, colour=WHITE)

card(s, 0.9, 5.4, 11.5, 1.3, fill=RGBColor(0x3A, 0x2A, 0x1A))
txt(s, "Honest limits", 1.2, 5.6, 11.0, 0.45, size=17, bold=True, colour=ORANGE)
txt(s, "Only 3 faults.  One robot.  Pilot data.  We can show flattening fails, but not yet explain why.",
    1.2, 6.05, 11.0, 0.5, size=16, colour=WHITE)

# ── 11 Failure-1 ─────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "A Finding for You")
txt(s, "Failure-1 had no documented meaning.", 0.9, 1.9, 11.5, 0.6, size=20, colour=GREY)
txt(s, "Three separate analyses all point to the cliff sensors.",
    0.9, 2.7, 11.5, 0.8, size=26, bold=True, colour=GREEN)

for i, line in enumerate(["Effect-size analysis of the raw data",
                          "WinIT attribution",
                          "TimeSHAP attribution"]):
    txt(s, "✓", 1.3, 3.9 + i*0.6, 0.5, 0.5, size=19, colour=GREEN)
    txt(s, line, 1.9, 3.9 + i*0.6, 10.0, 0.5, size=18, colour=WHITE)

txt(s, "Is that what was physically implemented?",
    0.9, 6.1, 11.5, 0.6, size=22, bold=True, colour=YELLOW)

# ── Timeline ─────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "Where I Am")
for i, (when, what, status, col) in enumerate([
        ("July",      "Literature, setup, jet-engine pipeline", "done", GREEN),
        ("September", "All three methods working",              "done", GREEN),
        ("October",   "Results and evaluation on robot data",   "now",  ACCENT),
        ("November",  "Main recording, repeat on real data",    "next", GREY),
        ("December",  "Write up and submit",                    "next", GREY)]):
    ty = 2.0 + i * 0.92
    dot = s.shapes.add_shape(1, Inches(1.0), Inches(ty+0.08), Inches(0.28), Inches(0.42))
    dot.fill.solid(); dot.fill.fore_color.rgb = col; dot.line.fill.background()
    txt(s, when,   1.6, ty, 2.6, 0.5, size=19, bold=True, colour=col)
    txt(s, what,   4.3, ty, 7.0, 0.5, size=18, colour=WHITE)
    txt(s, status, 11.4, ty+0.03, 1.2, 0.4, size=14, colour=col)

txt(s, "On track for December.", 0.9, 6.6, 11.5, 0.5, size=19, bold=True, colour=GREEN)

# ── 12 Recording asks ────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "For the Main Recording")
txt(s, "Three of these cost nothing during collection.", 0.9, 1.8, 11.5, 0.5, size=17, colour=GREY)
points(s, [
    "Log an episode ID",
    "Spread each fault across the session",
    "Run faults at high, medium and low battery",
    "Add one fault that comes on gradually",
], top=2.5, size=20, gap=0.9)

card(s, 0.9, 6.1, 11.5, 0.85, fill=RGBColor(0x1A, 0x3A, 0x1A))
txt(s, "The gradual fault is the valuable one — it would prove why flattening fails.",
    1.2, 6.33, 11.0, 0.5, size=17, bold=True, colour=GREEN)

# ── 13 Next ──────────────────────────────────────────────────────────────────
s = prs.slides.add_slide(BLANK); bg(s)
head(s, "What I Need From You")
points(s, [
    "Is Failure-1 a cliff / floor-sensing fault?",
    "When is the main recording, and how many robots?",
    "Can we add the gradual-onset fault?",
], top=2.3, size=22, gap=1.1, colour=YELLOW)

card(s, 0.9, 5.7, 11.5, 1.1)
txt(s, "Everything else is built and waiting. New data means a re-run, not a rebuild.",
    1.2, 6.05, 11.0, 0.5, size=18, bold=True, colour=GREEN)

# ── Speaker notes ────────────────────────────────────────────────────────────
notes = [
 "October progress update. The short version: all three explanation methods now run on an identical model, "
 "and the result is clear cut. Methods that keep the sequence intact find the right sensor every time. "
 "The method that flattens the sequence never does.",

 "The thesis question. When a model says the robot has failed, we want to know which sensor caused that "
 "decision. The twist is that different explanation methods give different answers on the same model, so "
 "the choice of method is itself a research question.",

 "Three methods. KernelSHAP is the 2017 baseline and it flattens the thirty-by-fifty window into fifteen "
 "hundred independent numbers, which throws away the sequence. TimeSHAP and WinIT both keep the sequence. "
 "Everything in this talk comes down to that one difference.",

 "The thesis has two stages. Stage one used the NASA jet engine dataset, which is a standard benchmark "
 "where we already know what failure looks like. That was about proving the pipeline works. It is finished. "
 "Stage two is the real robot data, and that is where the actual research question lives.",

 "What I built this period. Five things. All three explainers now run on one identical model, so the "
 "comparison is fair. WinIT had to be written from scratch because no package exists for it. I found two "
 "preprocessing bugs that had silently broken all the earlier results. I built a way to score explanations "
 "against physical ground truth. And the tables regenerate automatically on new data. Say the caveat out "
 "loud: this is all pilot data, the main recording is still ahead.",

 "This slide is a finding in its own right. Earlier results were broken by two preprocessing problems. "
 "Odometry counters like wheel encoder ticks were acting as a proxy for time, and the train-test split "
 "hid one fault completely. The model scored ninety-one percent on training data and twenty-three on test. "
 "No training metric showed the problem. Only looking at what the explanations pointed at revealed it.",

 "The pilot dataset. Eighty-one thousand rows, fifty sensors after cleaning, four classes. Failure-2 and "
 "Failure-3 have very strong signatures in the data. Failure-1 is much weaker, which is why it was hard to "
 "classify and why its physical meaning was unclear.",

 "Detection is solved. Ninety-six percent accuracy, macro AUROC of nought point nine nine nine. This matters "
 "because it removes an excuse: if an explanation method fails from here, that is the method's fault, not "
 "the model's.",

 "This is the methodological core of the thesis. The usual way to evaluate an explanation is to hide the "
 "features it called important and see if the model degrades, but that is circular because the model is "
 "judging its own explanation. We can do better, because we physically know what each fault does to the "
 "robot. A motor fault perturbs motor current. That is true regardless of any model.",

 "The main result. WinIT and TimeSHAP name the correct sensor for all three faults. KernelSHAP never does. "
 "Random guessing would score seven percent, so KernelSHAP is actually below random. The reason is that it "
 "returns the same sensor, velocity_right, for every single class. It is not discriminating between faults "
 "at all.",

 "Here is that failure visually. Four charts, one per class. Point at the top bar in each one. It is "
 "velocity_right every single time. The method is producing a confident ranking that is identical no "
 "matter which fault it is explaining, and that sensor is not the cause of any of them.",

 "Now the same four charts from WinIT, on the same model. Each one has a different top bar. The motor "
 "fault points at motor current. The battery fault points at voltage and charge percentage. The cliff "
 "fault points at the cliff sensors. These are the physically correct answers in every case.",

 "TimeSHAP, run independently. It uses coalition sampling, which is completely different mathematics from "
 "WinIT's masking approach, and I did not tune anything to make them agree. They reach the same conclusion "
 "on all three faults. Two independent methods converging is much stronger evidence than either alone.",

 "This is something only the sequence-aware methods can give you: importance across time within the window. "
 "KernelSHAP cannot produce this chart at all, because once it flattens the window it no longer has any "
 "concept of ordering.",

 "And this combines both. Rows are sensors, columns are timesteps, brighter means more important. So for "
 "each failure mode you can read off which sensor mattered and at which moment. That is literally the "
 "thesis question, answered in one picture.",

 "Why I believe this. The strongest evidence is convergence. TimeSHAP and WinIT use completely different "
 "mathematics, coalition sampling versus suffix masking, and they independently agree. Be upfront about the "
 "limits though: three faults, one robot, pilot data. And we can show that flattening fails without yet "
 "being able to explain exactly why.",

 "A concrete finding for the supervisor. Failure-1 had no documented physical meaning. Three separate "
 "analyses, the raw effect sizes plus both attribution methods, all independently point at the cliff "
 "sensors. I need him to confirm whether that matches what was actually injected.",

 "Where I am overall. July and September are done, October is the current block and that is what these "
 "slides cover. November is the main recording plus repeating everything on the real data, and December "
 "is writing up. Still on track for a December submission.",

 "What I need in the recording. The first three items cost nothing during collection but prevent exactly "
 "the problems that broke the pilot analysis. The fourth is the valuable one: a fault that comes on "
 "gradually would be invisible at any single timestep by construction, which would turn our central claim "
 "from an observation into a proper controlled experiment.",

 "Three questions, and the reassurance that the pipeline is done. When real data arrives, regenerating "
 "every result is a re-run rather than a rebuild.",
]
for slide, note in zip(prs.slides, notes):
    slide.notes_slide.notes_text_frame.text = note

out = r"MA_Siddiqui_Progress.pptx"
prs.save(out)
print(f"Saved: {out}  ({len(prs.slides)} slides)")
