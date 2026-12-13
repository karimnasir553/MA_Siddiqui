"""One matplotlib style for every thesis figure.

The old figures were drawn at figsize=(18, 9) with labelsize=8 and then scaled
to \\textwidth (about 6.3 in) in LaTeX. That is a 2.9x reduction, so an 8 pt
tick label printed at roughly 2.8 pt. This module fixes the cause: draw close
to the printed size and set honest font sizes.

Use:
    from src.figstyle import apply, FIGW, save
    apply()
    fig, ax = plt.subplots(figsize=(FIGW, 3.4))
    ...
    save(fig, 'name.png')
"""

import matplotlib
import matplotlib.pyplot as plt

# \textwidth of the KOMA scrreprt layout, in inches. Draw at this width and
# LaTeX includes the figure at scale 1.0, so points on screen are points on
# paper.
FIGW = 6.3
FIGW_WIDE = 9.0       # for a figure set sideways or spanning a wide float

# Per-class colours, used for line plots where each class is one series.
CLASS_COLOURS = ['#4c72b0', '#dd8452', '#55a868', '#c44e52', '#8172b3']

# Domain membership uses ONE pair of colours in every panel. Colouring the
# out-of-domain bars per class made class 2's light green almost identical to
# the in-domain green, so the distinction the figure exists to show was lost.
IN_DOMAIN = '#1b6b3a'     # a channel inside the declared fault domain
OUT_DOMAIN = '#b0b4bd'    # outside it

_BASE = 10.0


def apply(base=_BASE):
    """Set rcParams so text is readable after LaTeX includes the figure."""
    matplotlib.rcParams.update({
        'figure.dpi': 110,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.02,

        'font.size': base,
        'axes.titlesize': base + 1,
        'axes.labelsize': base,
        'xtick.labelsize': base - 1,
        'ytick.labelsize': base - 1,
        'legend.fontsize': base - 1,
        'figure.titlesize': base + 2,

        'axes.titleweight': 'bold',
        'axes.spines.top': False,
        'axes.spines.right': False,
        'axes.grid': True,
        'grid.alpha': 0.25,
        'grid.linewidth': 0.6,

        'lines.linewidth': 1.8,
        'lines.markersize': 5,
        'patch.linewidth': 0,

        'legend.frameon': False,
        'figure.constrained_layout.use': True,
    })


def short(name):
    """Shorten a MoboFleet channel name so it fits a tick label.

    wheel_status_current_ma_left -> current_ma_L
    imu_imu_acc_z                -> acc_z
    odom_odo_angtw_z             -> angtw_z
    """
    n = name
    for pre in ('wheel_status_', 'imu_imu_', 'odom_odo_', 'wheel_vels_'):
        if n.startswith(pre):
            n = n[len(pre):]
            break
    if n.endswith('_left'):
        n = n[:-5] + '_L'
    elif n.endswith('_right'):
        n = n[:-6] + '_R'
    return n


def save(fig, path):
    fig.savefig(str(path))
    plt.close(fig)
    print('  wrote %s' % path)
