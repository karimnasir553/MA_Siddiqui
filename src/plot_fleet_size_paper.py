"""Fleet-size figure for the paper: mean dLI against federation size."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open("results/robo_fleet/fleet_size.json"))
names = {"added_load_2.5kg": "Added load", "drive_wheel_cable": "Drive wheel cable",
         "thumbtack_fault": "Thumbtack (control)"}
colors = {"added_load_2.5kg": "#1f77b4", "drive_wheel_cable": "#ff7f0e",
          "thumbtack_fault": "#7f7f7f"}
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharex=True)
for ax, method, title in zip(axes, ["windowed", "timeshap"], ["Windowed SHAP", "TimeSHAP"]):
    for c in d["cells"]:
        if c.get("summary") and c["method"] == method:
            xs = sorted(int(k) for k in c["curve"])
            ys = [c["curve"][str(x)] for x in xs]
            print(method, c["fault"], [round(y, 3) for y in ys])
            ax.plot(xs, ys, marker="o", color=colors[c["fault"]], label=names[c["fault"]],
                    ls="--" if "thumbtack" in c["fault"] else "-")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_title(title, fontsize=9)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("Robots in federation", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.3)
axes[0].set_ylabel(r"$\Delta$LI", fontsize=8)
axes[1].legend(fontsize=7, loc="center right")
fig.tight_layout()
fig.savefig("paper/figures/fleet_size.pdf")
fig.savefig("paper/figures/fleet_size.png", dpi=200)
