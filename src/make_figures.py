"""Regenerate the thesis figures at readable font sizes.

Every attribution array is already saved under results/robo_fleet/, so this
re-draws the figures without re-running any SHAP estimation. The one exception
is winit_heatmap.png, which needs the joint (channel, timestep) array that
notebook 12 never saved; see NOTE at the bottom.

Usage:
    python src/make_figures.py            # all figures
    python src/make_figures.py kernelshap # one, by name prefix
"""

import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
_VENV = r"C:\venv\Lib\site-packages"
if _VENV not in sys.path:
    sys.path.insert(0, _VENV)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.figstyle import (CLASS_COLOURS, FIGW, FIGW_WIDE, IN_DOMAIN,  # noqa: E402
                          OUT_DOMAIN, apply, save, short)

RES = ROOT / "results" / "robo_fleet"
FIGS = ROOT / "thesis" / "figures" / "robo_fleet"
META = ROOT / "data" / "FLMemGraph-main" / "data" / "robo_fleet" / "metadata.json"

# Declared domains are keyed by their own names in the metadata, not by class
# index. This maps class index to the right domain, and class 0 (normal) has
# no domain at all.
DOMAIN_FOR_CLASS = {
    1: "caster_wheel_jam",
    2: "right_side_added_load_2.5kg",
    3: "right_drive_wheel_cable",
    4: "thumbtack_fault",
}

TOP_K = 12          # channels shown per panel
BLOCK_LEN = 10      # windowed SHAP block length
N_BLOCKS = 6


def load_meta():
    m = json.loads(META.read_text())
    names = [m["class_names"][str(i)] for i in range(m["num_classes"])]
    cols = m["feature_columns"]
    doms = m["fault_localization_domains"]["domains"]
    gt = {c: set(doms[k]) for c, k in DOMAIN_FOR_CLASS.items()}
    gt[0] = set()
    return names, cols, gt


def pretty(name):
    return name.replace("_", " ")


# ---- per-class channel importance (4 figures, one per method) --------------

def feature_panel(prefix, out, title, names, cols, gt):
    """2x3 grid of horizontal bars, one panel per class."""
    fig, axes = plt.subplots(2, 3, figsize=(FIGW_WIDE, 6.2))
    for c, ax in enumerate(axes.flat):
        if c >= len(names):
            ax.axis("off")
            continue
        f = RES / ("%s_feat_cls%d.npy" % (prefix, c))
        if not f.exists():
            ax.axis("off")
            continue
        v = np.load(f)
        idx = np.argsort(v)[-TOP_K:]
        cols_bar = [IN_DOMAIN if cols[i] in gt[c] else OUT_DOMAIN
                    for i in idx]
        ax.barh([short(cols[i]) for i in idx], v[idx], color=cols_bar)
        ax.set_title(pretty(names[c]))
        ax.set_xlabel("mean |Shapley value|")
        ax.grid(axis="y", visible=False)
        ax.tick_params(axis="x", labelrotation=0)
        ax.xaxis.get_offset_text().set_size(8)
    # Legend goes in the empty sixth panel, so it never covers a bar.
    spare = axes.flat[len(names)] if len(names) < 6 else None
    if spare is not None:
        spare.axis("off")
        spare.barh([0], [0], color=IN_DOMAIN, label="inside declared domain")
        spare.barh([0], [0], color=OUT_DOMAIN, label="outside it")
        spare.legend(loc="center", fontsize=10)
        spare.set_xlim(1, 2)   # keep the dummy bars off-screen
    fig.suptitle(title)
    save(fig, FIGS / out)


# ---- temporal profiles -----------------------------------------------------

def windowed_temporal(names):
    fig, ax = plt.subplots(figsize=(FIGW, 3.3))
    centres = (np.arange(N_BLOCKS) + 0.5) * BLOCK_LEN
    for c in range(len(names)):
        f = RES / ("partitionshap_temporal_cls%d.npy" % c)
        if not f.exists():
            continue
        ax.plot(centres, np.load(f), marker="o", label=pretty(names[c]),
                color=CLASS_COLOURS[c])
    ax.set_xlabel("timestep (block centres, %d steps per block)" % BLOCK_LEN)
    ax.set_ylabel("summed |Shapley value|")
    ax.set_title("Windowed SHAP: temporal attribution")
    ax.legend(ncol=2)
    save(fig, FIGS / "partitionshap_temporal.png")


def winit_temporal(names):
    fig, ax = plt.subplots(figsize=(FIGW, 3.3))
    for c in range(len(names)):
        f = RES / ("winit_temporal_cls%d.npy" % c)
        if not f.exists():
            continue
        ax.plot(np.arange(60), np.load(f), label=pretty(names[c]),
                color=CLASS_COLOURS[c])
    ax.set_xlabel("timestep within the 60-step window")
    ax.set_ylabel("attribution")
    ax.set_title("Perturbation method: attribution over time")
    ax.legend(ncol=2)
    save(fig, FIGS / "winit_temporal_importance.png")


def kernelshap_temporal(names):
    """Kept deliberately: it shows that the flat profile means nothing."""
    fig, ax = plt.subplots(figsize=(FIGW, 3.3))
    for c in range(len(names)):
        f = RES / ("kernelshap_temporal_cls%d.npy" % c)
        if not f.exists():
            continue
        ax.plot(np.arange(60), np.load(f), label=pretty(names[c]),
                color=CLASS_COLOURS[c])
    ax.set_xlabel("timestep index after flattening (NOT a temporal ordering)")
    ax.set_ylabel("mean |SHAP|")
    ax.set_title("Flat KernelSHAP reshaped to (60, 26): an artefact, not a "
                 "profile")
    ax.legend(ncol=2)
    save(fig, FIGS / "kernelshap_temporal.png")


# ---- localization precision ------------------------------------------------

def localization(names, cols, gt):
    methods = [("Flat KernelSHAP", "kernelshap"),
               ("Windowed SHAP", "partitionshap"),
               ("TimeSHAP", "timeshap"),
               ("Following WinIT", "winit")]
    faults = [c for c in range(1, len(names))]
    ks = (1, 3, 5, 10)
    n_feat = len(cols)

    fig, axes = plt.subplots(1, len(faults), figsize=(FIGW_WIDE, 3.1),
                             sharey=True, squeeze=False)
    width = 0.8 / len(methods)
    for ax, c in zip(axes[0], faults):
        g = gt[c]
        for mi, (label, pre) in enumerate(methods):
            f = RES / ("%s_feat_cls%d.npy" % (pre, c))
            if not f.exists():
                continue
            v = np.load(f)
            prec = [len(set(np.argsort(v)[-k:]) &
                        {cols.index(x) for x in g}) / k for k in ks]
            ax.bar(np.arange(len(ks)) + mi * width - 0.4 + width / 2, prec,
                   width, label=label)
        ax.axhline(len(g) / n_feat, ls="--", c="black", lw=1.2,
                   label="random baseline")
        ax.set_xticks(range(len(ks)))
        ax.set_xticklabels(["@%d" % k for k in ks])
        ax.set_ylim(0, 1.05)
        ax.set_title(pretty(names[c]), fontsize=10)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Precision@k")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5,
               bbox_to_anchor=(0.5, -0.09))
    fig.suptitle("Localization precision against the declared fault domains")
    save(fig, FIGS / "localization_precision.png")


# ---- confusion matrix ------------------------------------------------------

def confusion(names):
    import torch

    from src.models.lstm_classifier import LSTMClassifier

    X = np.load(RES / "X_test.npy")
    y = np.load(RES / "y_test.npy")
    model = LSTMClassifier(X.shape[2], 128, 2, len(names), 0.3)
    model.load_state_dict(torch.load(RES / "lstm_weights.pth"))
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            b = torch.tensor(X[i:i + 256], dtype=torch.float32)
            preds.append(model(b).argmax(1).numpy())
    pred = np.concatenate(preds)

    n = len(names)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y, pred):
        cm[int(t), int(p)] += 1

    fig, ax = plt.subplots(figsize=(FIGW * 0.82, FIGW * 0.76))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_xticklabels([pretty(x) for x in names], rotation=35, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels([pretty(x) for x in names])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion matrix, %d held-out windows (%.1f %% accuracy)"
                 % (len(y), 100.0 * (pred == y).mean()))
    ax.grid(visible=False)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=9,
                    fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    save(fig, FIGS / "confusion_matrix.png")



# ---- ablation: the grouping / budget trade-off ----------------------------

def ablation(names):
    """Block sweep at fixed budget and baseline, plus the budget contrast.

    Two y-axes because the point of the figure is that they move apart:
    discrimination improves with finer partitions while precision@5 against
    the declared domains gets worse.
    """
    import json
    f = RES / "ablation.json"
    if not f.exists():
        print("  ablation.json missing, skipping")
        return
    d = json.loads(f.read_text())
    A = sorted(d["A_blocks"], key=lambda r: r["blocks"])
    B = [r["blocks"] for r in A]
    rho = [r["rho"] for r in A]
    p5 = [r["p5"] for r in A]
    dist = [r["distinct"] for r in A]

    fig, axes = plt.subplots(1, 2, figsize=(FIGW_WIDE, 3.3))

    ax = axes[0]
    ax.plot(B, rho, marker="o", color="#c44e52", label=r"cross-class $\rho$")
    ax.plot(B, p5, marker="s", color="#4c72b0", label="precision@5")
    ax.axhline(0.31, ls="--", c="black", lw=1.1)
    ax.text(11, 0.325, "random baseline for P@5", fontsize=8)
    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in B])
    ax.set_xlabel("blocks $B$  (60 = one unit per timestep)")
    ax.set_ylabel("score")
    ax.set_title("The two criteria disagree")
    ax.legend(loc="upper right")

    ax = axes[1]
    ax.plot(B, dist, marker="o", color="#55a868")
    ax.axhline(1, ls=":", c="#c44e52", lw=1.2)
    ax.text(1.1, 1.08, "degenerate: one channel for every class", fontsize=8,
            color="#c44e52")
    ax.set_xscale("log")
    ax.set_xticks(B)
    ax.set_xticklabels([str(b) for b in B])
    ax.set_ylim(0.5, 5.5)
    ax.set_yticks(range(1, 6))
    ax.set_xlabel("blocks $B$")
    ax.set_ylabel("distinct leading channels")
    ax.set_title("Discrimination, $n_s$ = 512 throughout")

    fig.suptitle("Grouping at fixed coalition budget and fixed baseline")
    save(fig, FIGS / "ablation_blocks.png")


# ---- the side split, drawn per fault ---------------------------------------

def side_split(names, cols, gt):
    """Top channels for left-damaged vs right-damaged windows, per fault.

    The per-class panels answer "does the method tell the faults apart". This
    answers "does it tell the sides apart", which no per-class figure can show
    because both sides carry the same class label.
    """
    import json
    f = RES / "side_analysis_v2.json"
    if not f.exists():
        print("  side_analysis_v2.json missing, skipping")
        return
    d = json.loads(f.read_text())
    faults = [(2, "added load"), (3, "drive wheel cable"), (4, "thumbtack")]
    methods = [("flat", "Flat KernelSHAP"),
               ("windowed", "Windowed (Partition) SHAP"),
               ("timeshap", "TimeSHAP"),
               ("perturbation", "Perturbation following WinIT")]
    PAIRED = {"wheel_vels_velocity_left", "wheel_vels_velocity_right",
              "wheel_status_current_ma_left", "wheel_status_current_ma_right",
              "wheel_status_pwm_left", "wheel_status_pwm_right"}
    LEFTC, RIGHTC = "#b8651a", "#1f5d7a"

    for mkey, mlabel in methods:
        fig, axes = plt.subplots(len(faults), 2, figsize=(FIGW_WIDE, 7.4),
                                 sharex="row")
        any_data = False
        for r, (lab, fname) in enumerate(faults):
            for c, side in enumerate(("L", "R")):
                ax = axes[r][c]
                g = d["groups"].get("%d_%s" % (lab, side), {})
                v = g.get(mkey, {}).get("mean_feat")
                if v is None:
                    ax.axis("off")
                    continue
                any_data = True
                v = np.array(v)
                idx = np.argsort(v)[-8:]
                bar_c = []
                for i in idx:
                    if cols[i] not in PAIRED:
                        bar_c.append("#b0b4bd")
                    elif cols[i].endswith("_left"):
                        bar_c.append(LEFTC)
                    else:
                        bar_c.append(RIGHTC)
                ax.barh([short(cols[i]) for i in idx], v[idx], color=bar_c)
                ax.set_title("%s, damage on %s"
                             % (fname, "LEFT" if side == "L" else "RIGHT"),
                             fontsize=10)
                ax.grid(axis="y", visible=False)
                ax.tick_params(labelsize=8)
                li = g.get(mkey, {}).get("LI_mean")
                if li is not None:
                    ax.set_xlabel("LI = %+.2f" % li, fontsize=9)
        if not any_data:
            plt.close(fig)
            print("  no mean_feat saved yet for %s" % mkey)
            continue
        import matplotlib.patches as mpatches
        fig.legend(handles=[mpatches.Patch(color=LEFTC, label="left-side sensor"),
                            mpatches.Patch(color=RIGHTC, label="right-side sensor"),
                            mpatches.Patch(color="#b0b4bd", label="no side")],
                   loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.03))
        fig.suptitle("%s: does the attribution follow the damaged side?"
                     % mlabel)
        save(fig, FIGS / ("side_split_%s.png" % mkey))


# ---- joint channel-by-timestep grids, one figure per method ---------------

def heatmaps(names, cols, gt):
    """One heatmap per method, five class panels each.

    Flat KernelSHAP is included on purpose: its time axis is only an index,
    so the panel shows what no temporal structure looks like.
    """
    methods = [("flat", "Flat KernelSHAP (time axis is an index, not time)"),
               ("windowed", "Windowed SHAP (block resolution)"),
               ("timeshap", "TimeSHAP (cell level, sparse by construction)"),
               ("perturbation", "Perturbation following WinIT")]
    for key, label in methods:
        grids, have = [], True
        for c in range(len(names)):
            f = RES / ("%s_joint_cls%d.npy" % (key, c))
            if not f.exists():
                have = False
                break
            grids.append(np.load(f))
        if not have:
            print("  %s: joint grids missing, skipped" % key)
            continue

        fig, axes = plt.subplots(2, 3, figsize=(FIGW_WIDE, 6.4))
        for c, ax in enumerate(axes.flat):
            if c >= len(names):
                ax.axis("off")
                continue
            g = grids[c].T                       # (channels, timesteps)
            keep = np.argsort(g.sum(axis=1))[-10:]
            im = ax.imshow(g[keep], aspect="auto", cmap="YlOrRd",
                           interpolation="nearest")
            labs = []
            for i in keep:
                mark = "* " if cols[i] in gt.get(c, set()) else "  "
                labs.append(mark + short(cols[i]))
            ax.set_yticks(range(len(keep)))
            ax.set_yticklabels(labs, fontsize=7.5)
            ax.set_xlabel("timestep", fontsize=9)
            ax.set_title(pretty(names[c]), fontsize=10)
            ax.grid(visible=False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        fig.suptitle(label + "   (* = in the declared fault domain)")
        save(fig, FIGS / ("heatmap_%s.png" % key))

FIGURES = {
    "kernelshap": lambda n, c, g: feature_panel(
        "kernelshap", "kernelshap_feature_importance.png",
        "Flat KernelSHAP: channel importance per class", n, c, g),
    "partitionshap": lambda n, c, g: feature_panel(
        "partitionshap", "partitionshap_feature_importance.png",
        "Windowed (Partition) SHAP: channel importance per class", n, c, g),
    "timeshap": lambda n, c, g: feature_panel(
        "timeshap", "timeshap_feature_importance.png",
        "TimeSHAP: channel importance per class", n, c, g),
    "winit": lambda n, c, g: feature_panel(
        "winit", "winit_feature_importance.png",
        "Perturbation method: channel importance per class", n, c, g),
    "partitionshap_temporal": lambda n, c, g: windowed_temporal(n),
    "winit_temporal": lambda n, c, g: winit_temporal(n),
    "kernelshap_temporal": lambda n, c, g: kernelshap_temporal(n),
    "localization": lambda n, c, g: localization(n, c, g),
    "confusion": lambda n, c, g: confusion(n),
    "ablation": lambda n, c, g: ablation(n),
    "side": lambda n, c, g: side_split(n, c, g),
    "heatmaps": lambda n, c, g: heatmaps(n, c, g),
}


def main():
    apply()
    names, cols, gt = load_meta()
    want = sys.argv[1:] or list(FIGURES)
    for key in want:
        if key not in FIGURES:
            print("no figure named %r; options: %s"
                  % (key, ", ".join(FIGURES)))
            continue
        print("%s:" % key)
        FIGURES[key](names, cols, gt)
    print()
    print("NOTE: winit_heatmap.png is not regenerated here. It needs the joint")
    print("(26, 60) array, which notebook 12 never saved; only the two")
    print("marginals were. Re-run notebook 12 with a np.save of the joint grid")
    print("to rebuild it at the new font sizes.")


if __name__ == "__main__":
    main()
