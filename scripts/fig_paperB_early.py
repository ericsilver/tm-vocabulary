"""Figures for "When Does It Pay to Be Early?" from the stored estimates (data/processed/paperB_early_parts, paper/results).

  fig_early_bins        survival by twentieth of lead and of atypicality
  fig_early_spec        leading against lagging marks, and atypical against typical marks, under different comparisons
  fig_early_years       the same by registration year
  fig_early_leadcond    leading against lagging marks with and without each of 21 conditions
  fig_early_atypcond    atypical against typical marks with and without each of 21 conditions
  fig_early_classes     both comparisons by Nice class, marks registered 2002-10 against 2011-18
Intervals are 95%, from standard errors two-way clustered by applicant and by class-year (or the group in which the
condition varies). Output: paper/figures/fig_early_*.pdf and .png
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t as tdist  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from class_profiles import NAMES  # noqa: E402

PARTS, RES, FIG = REPO / "data/processed/paperB_early_parts", REPO / "paper/results", REPO / "paper/figures"
INK, MUTED, GRID = "#222222", "#666666", "#e6e6e6"
BLUE, ORANGE, GREY = "#0072B2", "#D55E00", "#9A9A9A"
Z = 1.96
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "pdf.fonttype": 42})


def part(s, b):
    return json.loads((PARTS / f"{s}_{b}.json").read_text())


def clean(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(labelsize=8, colors=MUTED, length=3)


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def bins():
    B = part("all", "bins")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, k, c, t, x0, x1 in ((axes[0], "lead", ORANGE, "How far the description led its class", "most\nlagging", "most\nleading"),
                                (axes[1], "atyp", BLUE, "How atypical the description was for its class", "most\ntypical", "most\natypical")):
        r = sorted(B[k], key=lambda v: v["g"])
        n = len(r)
        x = (np.arange(n) + 0.5) * 100 / n
        y = np.array([v["surv"] for v in r])
        e = Z * np.array([v["se"] for v in r])
        ax.errorbar(x, y, yerr=e, color=c, marker="o", ms=4, lw=1.6, elinewidth=1.1)
        ax.set_title(t, fontsize=10, loc="left", color=INK)
        ax.set_xticks([2.5, 25, 50, 75, 97.5])
        ax.set_xticklabels([x0, "25", "50", "75", x1])
        ax.set_xlabel("Percentile within class and registration year", fontsize=8.5, color=MUTED)
        clean(ax)
    axes[0].set_ylabel("Trademark still in use\nafter five years (%)", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_early_bins")


def spec():
    m, x = part("all", "main"), part("all", "extra")

    def g(d, a="atyp", z="lead"):
        c = d["coef"]
        return [(c[k]["b"], c[k]["se_2way_cell"]) for k in (z, a)]
    fe = lambda d: [(d["lead"]["b"], d["lead"]["se"]), (d["atyp"]["b"], d["atyp"]["se"])]  # noqa: E731
    F = part("all", "main")["applicant_fe_2plus"]
    rows = [("All marks", g(m["base"])),
            ("Claiming one class only", g(m["single_class"])),
            ("Applicant's first application", g(m["first_filings"])),
            ("Applicant's only application ever", g(m["one_application"])),
            ("Without China-domiciled applicants", g(m["without_china"])),
            ("Without electronics/software and business services", g(x["without_9_35"])),
            ("Within the same main theme", g(x["within_theme"])),
            ("Holding all 21 conditions", g(m["factors"])),
            ("Per-class themes", g(m["pc_class_themes"], "atyp_pc" if "atyp_pc" in m["pc_class_themes"]["coef"] else "atyp",
                                                   "lead_pc" if "lead_pc" in m["pc_class_themes"]["coef"] else "lead")),
            ("Within the same applicant", fe(F)),
            ("Survived ten years (2002–13)", g(m["kept_ten_years"]))]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7), sharey=True)
    y = np.arange(len(rows))[::-1]
    for ax, i, c, t in ((axes[0], 0, ORANGE, "Most leading minus most lagging"), (axes[1], 1, BLUE, "Most atypical minus most typical")):
        for yy, (lab, v) in zip(y, rows):
            b, se = v[i]
            ax.plot([b - Z * se, b + Z * se], [yy, yy], color=c, lw=1.6)
            ax.plot(b, yy, "o", color=c, ms=5)
            ax.text(b, yy + 0.26, f"{b:+.1f}".replace("-", "−"), fontsize=7, color=INK, ha="center")
        ax.axvline(0, color="#888888", lw=0.9)
        ax.set_title(t, fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("Difference in survival (points)", fontsize=8.5, color=MUTED)
        ax.set_ylim(-0.6, len(rows) - 0.3)
        clean(ax, "x")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([r[0] for r in rows], fontsize=8, color=INK)
    fig.tight_layout()
    save(fig, "fig_early_spec")


def years():
    Y = part("all", "years")["year"]
    yr = sorted(Y, key=int)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, k, c, t in ((axes[0], "lead", ORANGE, "Most leading minus most lagging"), (axes[1], "atyp", BLUE, "Most atypical minus most typical")):
        b = np.array([Y[v]["coef"][k]["b"] for v in yr])
        e = Z * np.array([Y[v]["coef"][k]["se_2way_cell"] for v in yr])
        ax.errorbar([int(v) for v in yr], b, yerr=e, color=c, marker="o", ms=4, lw=1.6, elinewidth=1.1)
        ax.axhline(0, color="#888888", lw=0.9)
        ax.set_title(t, fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("Registration year", fontsize=8.5, color=MUTED)
        ax.set_xticks([2002, 2006, 2010, 2014, 2018])
        clean(ax)
    axes[0].set_ylabel("Difference in five-year\nsurvival (points)", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_early_years")


LABEL = {
    "debut": "Applicant's first application", "established": "25 or more earlier applications", "patents": "Applicant holds patents",
    "itu": "Filed before use", "foreign": "Foreign applicant (not China)", "china": "Applicant in China",
    "site": "Offering tied to a site", "contract": "Contract or subscription", "platform": "Platform or network",
    "gpt": "General-purpose technology", "invention": "New-invention vocabulary", "consumer": "New consumer category",
    "imported": "Main theme new to the class", "volatility": "Theme share volatile", "new_demand": "Theme drawing new filers",
    "colocation": "Theme's filers clustered", "tech_pace": "Fast change in class language", "mkt_pace": "Fast growth in class filings",
    "trend": "Later filing year", "boom": "Filed in a boom", "bust": "Filed in a bust"}
GROUPS = [("Applicant", ["debut", "established", "patents", "itu", "foreign", "china"]),
          ("Offering", ["site", "contract", "platform", "gpt", "invention", "consumer"]),
          ("Theme", ["imported", "volatility", "new_demand", "colocation"]),
          ("Industry and time", ["tech_pace", "mkt_pace", "trend", "boom", "bust"])]


CONT = {"volatility", "new_demand", "colocation", "tech_pace", "mkt_pace", "trend"}


def conditions(e):
    """One row per condition: the survival gap where the condition holds and where it does not, drawn and printed."""
    S = json.loads((RES / "paperB_early_splits.json").read_text())["all"]
    col, hi, lo = (ORANGE, "leading", "lagging") if e == "lead" else (BLUE, "atypical", "typical")
    num = lambda v: "0.0" if abs(v) < 0.05 else f"{v:+.1f}".replace("-", "\u2212")  # noqa: E731
    # Filled marker and heavier line where the condition holds, open marker and lighter line where it does not,
    # so the pair stays distinct without color.
    HOLDS = {"c": col, "lw": 1.6, "mfc": col}
    NOT = {"c": GREY, "lw": 1.0, "mfc": "white"}
    step = 1.25  # vertical distance between conditions; the pair inside a condition sits 0.32 apart, so rows stay distinct
    fig, ax = plt.subplots(figsize=(7.2, 8.2))
    xl = (-16.5, 8) if e == "lead" else (-9, 14)
    w = xl[1] - xl[0]
    xs = [xl[1] + w * k for k in (0.07, 0.19, 0.32)]
    y = 0.0
    for g, ks in GROUPS:
        y -= 0.35
        ax.text(xl[0] - 0.02 * w, y, g, fontsize=8, color=MUTED, style="italic", ha="right", va="center", clip_on=False)
        y -= 0.95 + (step - 1.0) / 2
        for k in ks:
            a = S[k][e]
            for (b, se), st, dy in ((a["with"], HOLDS, 0.16), (a["without"], NOT, -0.16)):
                ax.plot([b - Z * se, b + Z * se], [y + dy] * 2, color=st["c"], lw=st["lw"], solid_capstyle="round", zorder=2)
                ax.plot(b, y + dy, "o", ms=4.8, color=st["c"], mfc=st["mfc"], mew=1.2, zorder=3)
            bold = "bold" if a["holds"] else "normal"
            ax.text(xl[0] - 0.02 * w, y, LABEL[k] + (" (\u00b1)" if k in CONT else ""), fontsize=8, color=INK, ha="right", va="center", weight=bold, clip_on=False)
            for x, v in zip(xs, (a["with"][0], a["without"][0], a["diff"][0])):
                ax.text(x, y, num(v), fontsize=7.8, color=INK, ha="center", va="center", weight=bold, clip_on=False)
            y -= step
    ax.axvline(0, color="#888888", lw=0.9, zorder=1)
    ax.set_xlim(*xl)
    ax.set_ylim(y + step - 0.7, 0.35)
    ax.set_yticks([])
    ax.set_xticks([v for v in range(-15, 15, 5) if xl[0] <= v <= xl[1]])
    clean(ax, "x")
    ax.spines["left"].set_visible(False)
    for x, t in zip(xs, ("condition\nholds", "does\nnot", "differ-\nence")):
        ax.text(x, 0.55, t, fontsize=7.8, color=MUTED, ha="center", va="bottom", clip_on=False)
    for x, st in zip(xs, (HOLDS, NOT)):
        ax.plot(x, 2.35, "o", ms=4.8, color=st["c"], mfc=st["mfc"], mew=1.2, clip_on=False)
    ax.text(0 - 0.015 * w, 0.55, f"{hi} marks survive\nless often", fontsize=7.8, color=MUTED, ha="right", va="bottom")
    ax.text(0 + 0.015 * w, 0.55, "more often", fontsize=7.8, color=MUTED, ha="left", va="bottom")
    ax.set_xlabel(f"Five-year survival of {hi} minus {lo} marks (points)", fontsize=8.5, color=MUTED)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=st["c"], marker="o", ms=5, mfc=st["mfc"], mew=1.2, lw=st["lw"], label=t)
         for st, t in ((HOLDS, "Marks for which the condition holds"), (NOT, "Marks for which it does not"))]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.2, -0.075), ncol=2, fontsize=8, frameon=False)
    save(fig, f"fig_early_{e}cond")


SHORT = {"003": "Cosmetics", "005": "Pharmaceuticals", "007": "Machinery", "015": "Musical instruments", "009": "Electronics, software", "010": "Medical devices",
         "011": "Lighting, heating", "029": "Meat, dairy", "030": "Bakery, coffee", "032": "Beer, soft drinks", "034": "Tobacco, vaping",
         "035": "Business services", "038": "Telecom", "042": "Technology\nservices", "044": "Health services", "045": "Legal,\npersonal",
         "037": "Construction", "039": "Transport"}


def class_rule():
    """Classes whose effect is significant at 5% with one sign in the full sample, both periods and both applicant halves.

    One class has at most 17 class-years, so the critical value is Student's t with (registration years - 1) degrees of
    freedom: 16 in the full sample and the applicant halves, 8 for 2002-10, 7 for 2011-18."""
    DF = {"all": 16, "p1": 8, "p2": 7, "hA": 16, "hB": 16}
    P = {s: part(s, "classes") for s in ("all", "p1", "p2", "hA", "hB")}
    out = {}
    for c in sorted(k for k in P["all"] if k.isdigit()):
        row = {"n": P["all"][c]["proof"]["info"]["n"]}
        for e in ("lead", "atyp"):
            v = {s: P[s][c]["proof"]["coef"][e] for s in P if c in P[s] and P[s][c].get("proof")}
            row[e] = {s: (x["b"], x["se_2way_cell"]) for s, x in v.items()}
            sg = np.sign(v["all"]["b"])
            row[e + "_holds"] = len(v) == 5 and all(x["b"] * sg > 0 and abs(x["b"] / x["se_2way_cell"]) > tdist.ppf(0.975, DF[q]) for q, x in v.items())
        rn = P["all"][c].get("renewal")
        row["renew"] = None if not rn else {e: (rn["coef"][e]["b"], rn["coef"][e]["se_2way_cell"]) for e in ("lead", "atyp")}
        out[c] = row
    return out


def classes():
    C = class_rule()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.9))
    for ax, e, c, t in ((axes[0], "lead", ORANGE, "Leading minus lagging marks"), (axes[1], "atyp", BLUE, "Atypical minus typical marks")):
        for k, r in C.items():
            x, y = r[e]["p1"][0], r[e]["p2"][0]
            s = 8 + 110 * r["n"] / 430000
            h = r[e + "_holds"]
            ax.scatter(x, y, s=s, color=c if h else GREY, alpha=0.85 if h else 0.45, linewidth=0.5, edgecolor="white", zorder=3 if h else 2)
        lim = 25 if e == "lead" else 24
        ax.axhline(0, color="#888888", lw=0.9); ax.axvline(0, color="#888888", lw=0.9)
        ax.plot([-lim, lim], [-lim, lim], color="#cccccc", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_title(t, fontsize=9.5, loc="left", color=INK)
        ax.set_xlabel("Registered 2002–10: difference in survival (points)", fontsize=8.5, color=MUTED)
        clean(ax, "both")
        off = OFF[e]
        for k, (dx, dy, ha) in off.items():
            r = C[k]
            x, y = r[e]["p1"][0], r[e]["p2"][0]
            ax.annotate(SHORT[k], (x, y), (dx, dy), fontsize=7, color=INK, ha=ha, va="center",
                        arrowprops=dict(arrowstyle="-", color="#aaaaaa", lw=0.5, shrinkA=0, shrinkB=2))
    axes[0].set_ylabel("Registered 2011–18:\ndifference in survival (points)", fontsize=8.5, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_early_classes")


# text positions: x, y, horizontal alignment
OFF = {"lead": {"003": (-14, 3.5, "right"), "010": (-12, -17, "right"), "011": (4, -15, "left"), "029": (-15, -12, "right"),
                "042": (-15.5, -3.5, "right"), "034": (8, -22, "left"), "032": (11, 4.5, "left"), "039": (-2, 13.5, "right"),
                "009": (6, -8, "left")},
       "atyp": {"003": (15, 3.2, "left"), "005": (15.5, 8.5, "left"), "007": (-8, -15, "center"), "009": (15, 20.5, "center"),
                "035": (8, 17.5, "right"), "038": (5, 10.5, "right"), "042": (12, -1.5, "left"), "032": (-2.5, -11.5, "left"),
                "044": (-12.5, 1, "right"), "045": (-12.5, -11.5, "right"), "015": (-14.5, -4.5, "right")}}

if __name__ == "__main__":
    C = class_rule()
    for k, r in C.items():
        print(k, NAMES.get(k, ""), r["n"], {s: (round(v[0], 1), round(v[1], 1)) for s, v in r["lead"].items()}, r["lead_holds"], "|",
              {s: (round(v[0], 1), round(v[1], 1)) for s, v in r["atyp"].items()}, r["atyp_holds"])
    bins(); spec(); years(); conditions("lead"); conditions("atyp"); classes()
