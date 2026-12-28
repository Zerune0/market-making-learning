"""Small multiples of the P3-B2 seed means. Each panel has its own recorded x values."""

from statistics import fmean

from matplotlib import rc_context
from matplotlib.figure import Figure

ROWS = {
    "neutral": ("Flat", "0 / 0"),
    "both_at_upper_limit": ("Both long", "+2 / +2"),
    "both_at_lower_limit": ("Both short", "−2 / −2"),
    "opposite_limits": ("Opposite", "+2 / −2"),
    "last_step": ("Last step", "+1 / −1"),
}
COLUMNS = {
    "fixed_narrow": "Narrow · ID 0",
    "fixed_wide": "Wide · ID 8",
    "random_legal": "Uniform legal",
}


def draw(rows, path):
    ink, muted = "#162f44", "#526879"
    with rc_context(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "qfc-p3b2",
            "font.family": "DejaVu Sans",
        }
    ):
        fig = Figure(figsize=(13, 11.8), facecolor="white")
        axes = fig.subplots(5, 3, sharey="row")
        fig.subplots_adjust(
            left=0.185, right=0.968, bottom=0.094, top=0.797, wspace=0.11, hspace=0.48
        )
        fig.text(
            0.039,
            0.954,
            "P3-B2    /    FIXED OPPONENTS",
            color="#00766f",
            weight="bold",
            fontsize=10,
        )
        fig.text(
            0.039,
            0.91,
            "Q-learning across five starting states",
            fontsize=24,
            weight="bold",
            color=ink,
        )
        fig.text(
            0.039,
            0.879,
            "Discounted return after inventory penalties   ·   Four seeds per panel   ·   32 fresh evaluation episodes per checkpoint",
            color=muted,
            fontsize=11,
        )
        for i, (case, (heading, pair)) in enumerate(ROWS.items()):
            for j, (opponent, label) in enumerate(COLUMNS.items()):
                ax = axes[i, j]
                data = [
                    r
                    for r in rows
                    if r["scenario"] == case and r["opponent"] == opponent
                ]
                steps = sorted({int(r["training_steps"]) for r in data})

                def means(key):
                    return [
                        fmean(
                            float(r[key]) for r in data if int(r["training_steps"]) == t
                        )
                        for t in steps
                    ]

                ax.axhline(
                    float(data[0]["oracle_value"]),
                    color=ink,
                    ls=(0, (4, 3)),
                    lw=1.4,
                    label="Oracle optimum",
                )
                ax.plot(
                    steps,
                    means("policy_value"),
                    color="#007f77",
                    lw=2.4,
                    label="Exact frozen value",
                )
                ax.plot(
                    steps,
                    means("eval_return"),
                    color="#3869c7",
                    lw=1.25,
                    marker="o",
                    ms=4,
                    label="Sampled evaluation",
                )
                block = [
                    fmean(
                        float(r["train_return"])
                        for r in data
                        if int(r["training_steps"]) == t
                    )
                    for t in steps[1:]
                ]
                ax.plot(
                    steps[1:],
                    block,
                    color="#bd531e",
                    lw=1.25,
                    marker="s",
                    ms=3.6,
                    label="Training block",
                )
                if i == 0:
                    ax.set_title(label, pad=9, color=ink, fontsize=12, weight="bold")
                if j == 0:
                    mid = (ax.get_position().y0 + ax.get_position().y1) / 2
                    fig.text(
                        0.039,
                        mid + 0.004,
                        heading,
                        fontsize=11,
                        weight="bold",
                        color=ink,
                    )
                    fig.text(0.039, mid - 0.017, pair, fontsize=10, color=muted)
                ax.tick_params(length=0, pad=5, labelsize=9, colors=muted)
                ax.spines[:].set_visible(False)
                ax.grid(axis="y", color="#dce5ec", lw=0.7)
                ax.set_axisbelow(True)
                ax.set_facecolor("#f6f9fc")
                ax.set_xlim(-0.022 * steps[-1], 1.023 * steps[-1])
                ticks = [0, steps[-1] // 4, steps[-1] // 2, steps[-1]]
                ax.set_xticks(ticks, [f"{x:,}" for x in ticks])
                ax.margins(y=0.14)
                ax.locator_params(axis="y", nbins=4)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.legend(
            handles,
            labels,
            loc="center left",
            bbox_to_anchor=(0.03, 0.845),
            ncol=4,
            columnspacing=2.3,
            fontsize=10,
            frameon=False,
            labelcolor=ink,
        )
        fig.text(
            0.575,
            0.044,
            "Completed training interactions",
            ha="center",
            color=ink,
            weight="bold",
            fontsize=11,
        )
        fig.text(
            0.039,
            0.012,
            "Inventories are learner / rival. The first four rows use 50 steps per episode. The last row uses one step and separate axes.",
            color=muted,
            fontsize=9.5,
        )
        fig.savefig(path, metadata={"Date": None})
        return fig
