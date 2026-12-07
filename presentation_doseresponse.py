"""Slide version of the Part 3 dose-response result (Figure 3 panels g-h), for a non-expert audience.

Numbers are copied from the notebook's Part 3 tables (sub_tab / shock_tab, 100 runs per size,
BA network, X0 = I0 = 0.25). If Part 3 is rerun with other settings, update SUBSIDY and SHOCK below.
Output: presentation_doseresponse.png (16:9).
"""
import matplotlib.pyplot as plt

# size -> share of the 100 towns that fully switch (X_T >= 0.95)
SUBSIDY = {0.1: 0.00, 0.2: 0.01, 0.3: 0.02, 0.4: 0.43, 0.5: 0.55, 0.6: 0.61,
           0.75: 0.78, 1.0: 0.95, 1.25: 0.97, 1.5: 1.00}
SHOCK = {0.05: 0.00, 0.1: 0.01, 0.15: 0.02, 0.2: 0.41, 0.25: 0.53, 0.3: 0.72,
         0.35: 0.77, 0.4: 0.89, 0.45: 0.93, 0.5: 0.94, 0.6: 1.00}
TARGET = 0.90
BLUE, ORANGE, GREY = "#2b6cb0", "#dd6b20", "#8a8a8a"

PANELS = [
    (SUBSIDY, BLUE, "Temporary subsidy", "Subsidy size\n(extra EV benefit, as % of the basic benefit)",
     lambda v: f"{v:.0%}", 0.3, 0.4, [0.1, 0.3, 0.5, 0.75, 1.0, 1.5]),
    (SHOCK, ORANGE, "Charging-network boost", "Size of one-off charging boost\n(percentage points of charging coverage)",
     lambda v: f"+{v * 100:.0f}", 0.15, 0.2, [0.05, 0.15, 0.25, 0.35, 0.45, 0.6]),
]


def main(path="presentation_doseresponse.png"):
    plt.rcParams.update({"font.size": 15, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(13.33, 7.0), sharey=True)
    for ax, (data, c, name, xlabel, fmt, last_small, first_jump, ticks) in zip(axes, PANELS):
        x, y = list(data), [100 * v for v in data.values()]
        star = min(k for k, v in data.items() if v >= TARGET)

        ax.axvspan(min(x) - 0.05, (last_small + first_jump) / 2, color="#eeeeee", lw=0, zorder=0)
        ax.text(min(x) - 0.02, 55, "Too small:\nmoney\nwasted", fontsize=14, color="#555555", va="center")
        ax.axhline(100 * TARGET, color=GREY, ls="--", lw=1.5, zorder=1)
        ax.plot(x, y, color=c, lw=4, marker="o", ms=9, zorder=3)
        ax.plot([star], [100 * data[star]], marker="o", ms=17, mfc="none", mec="black", mew=2, zorder=4)
        ax.annotate(f"Enough: {data[star]:.0%} of towns switch",
                    xy=(star, 100 * data[star]), xytext=(star, 38), ha="center", fontsize=14, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", lw=1.5, color="black"))

        ax.set_title(name, fontsize=19, fontweight="bold", color=c, pad=12)
        ax.set_xlabel(xlabel, fontsize=14, labelpad=8)
        ax.set_xticks(ticks, [fmt(v) for v in ticks], fontsize=13)
        ax.set_xlim(min(x) - 0.05, max(x) + 0.05)
        ax.set_ylim(-3, 106)
        ax.set_yticks([0, 25, 50, 75, 100], ["0%", "25%", "50%", "75%", "100%"], fontsize=13)

    axes[0].set_ylabel("Towns that fully switch to EVs\n(out of 100 simulated towns)", fontsize=15)
    axes[0].text(axes[0].get_xlim()[0] + 0.03, 100 * TARGET + 2, "goal: 9 in 10 towns", ha="left", va="bottom",
                 fontsize=13, color=GREY)
    fig.suptitle("Both policies work, but only above a threshold", fontsize=24, fontweight="bold", x=0.06, ha="left")
    fig.text(0.06, 0.885, "Without any policy, 0 of 100 towns switch", fontsize=15, color="#555555", ha="left")
    fig.subplots_adjust(left=0.10, right=0.98, top=0.80, bottom=0.17, wspace=0.08)
    fig.savefig(path, dpi=200)
    print("saved", path)


if __name__ == "__main__":
    main()
