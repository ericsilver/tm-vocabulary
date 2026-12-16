"""Factor-by-factor tables for the supplement of "When Does It Pay to Be Early?" (paper/results/paperB_inter_matrix.json).

  fig_early_matrix_both   survival of marks with both factors against marks with neither (diagonal: the factor alone)
  fig_early_matrix_inter  what the pair adds beyond the two factors separately (the interaction)
Points of survival at the five-year proof, class and registration year held constant. Every cell is printed; cells whose
95 percent interval includes zero are printed in gray on a pale fill, and interactions that meet the paper's rule (Holm
over all pairs, same sign with p < 0.05 in 2002-10, 2011-18 and both applicant halves) are boxed and bold.
Output: paper/figures/fig_early_matrix_*.pdf and .png
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RES, FIG = REPO / "paper/results", REPO / "paper/figures"
INK, MUTED = "#222222", "#8a8a8a"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42})
CMAP = LinearSegmentedColormap.from_list("div", ["#b2182b", "#ef8a62", "#efefef", "#67a9cf", "#2166ac"])
GROUPS = [("Position", ["lead", "atyp"]),
          ("Theme", ["crowd", "surge500", "copier", "copied2", "new_demand", "volatility", "colocation"]),
          ("Applicant", ["debut", "established", "patents", "itu", "foreign", "china"]),
          ("Offering", ["retail", "site", "contract", "platform", "gpt", "invention", "consumer", "imported", "class9"]),
          ("Place", ["center50"]),
          ("Industry and time", ["tech_pace", "mkt_pace", "trend", "boom", "bust"])]
CLIP = 8.0


def draw(M, which, path, title):
    order = [f for _, fs in GROUPS for f in fs]
    lab = {**M["labels"], "volatility": "Volatile theme share (top vs bottom fifth)", "crowd": "Theme growth (top vs bottom fifth)"}
    n = len(order)
    holds = set(M.get("holds", []))
    fig, ax = plt.subplots(figsize=(10.4, 8.6))
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if j > i or (which == "inter" and i == j):
                continue
            key = f"{a}|{b}" if f"{a}|{b}" in M["cells"] else f"{b}|{a}"
            c = M["cells"][key]
            if i == j:
                v = c.get("own")
            else:
                v = c.get("both" if which == "both" else "inter")
            if v is None:
                ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor="white", edgecolor="#dddddd", lw=0.4))
                ax.text(j + 0.5, i + 0.5, "–", ha="center", va="center", fontsize=6, color=MUTED)
                continue
            b_, se = v
            sig = abs(b_) > 1.96 * se
            rule = which == "inter" and key in holds
            col = CMAP(0.5 + 0.5 * max(-1, min(1, b_ / CLIP)))
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=col if sig else "#f4f4f4", edgecolor="white", lw=0.6))
            if rule:
                ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, fill=False, edgecolor=INK, lw=1.3))
            dark = sig and abs(b_) > 0.6 * CLIP
            ax.text(j + 0.5, i + 0.5, f"{b_:+.1f}".replace("-", "−"), ha="center", va="center", fontsize=5.6,
                    color="white" if dark else (INK if sig else MUTED), fontweight="bold" if rule or (i == j and sig) else "normal")
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks(np.arange(n) + 0.5, [lab[f] for f in order], rotation=90, fontsize=6.6)
    ax.set_yticks(np.arange(n) + 0.5, [lab[f] for f in order], fontsize=6.6)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    k = 0
    for g, fs in GROUPS[:-1]:
        k += len(fs)
        ax.plot([0, k], [k, k], color="#bbbbbb", lw=0.6)
        ax.plot([k, k], [k, n], color="#bbbbbb", lw=0.6)
    # the caption carries the title
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-CLIP, CLIP))
    cb = fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01)
    cb.set_label("percentage points of survival (clipped at ±8)", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"), dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    M = json.loads((RES / "paperB_inter_matrix.json").read_text())
    draw(M, "both", FIG / "fig_early_matrix_both", "Marks with both factors against marks with neither (diagonal: the factor alone)")
    draw(M, "inter", FIG / "fig_early_matrix_inter", "What a pair adds beyond the two factors separately")
