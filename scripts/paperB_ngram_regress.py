"""Survival on print, atypicality and lead, mark by mark.

Print: the change in frequency, in the Google Books corpus of American English, of the ten most relevant words of the mark's
main theme from ten to six years before its filing year to five to one years before (log points, against the average of the 50
themes over the same years; paperB_ngrams.py). Known at filing. A check uses the change from ten to six years before to one to
five years after (windows cut at 2022 for filings of 2018-2019).

Like lead and atypicality, print enters as a centered percentile within class x registration year, so a coefficient is the
difference in survival, in points, between the top and the bottom of the class-year distribution. Class x registration-year
fixed effects and the design controls throughout. Standard errors: the largest of the two-way clusterings of applicant with
class-year, class x theme x two filing years, main theme (50 clusters), and main theme x filing year.

Stages (argv[1]; default both):
  build   data/processed/paperB_ngram_cols.parquet: serial_number, print_before, print_total
  fit     paper/results/paperB_ngram_regress.json
            linear: lead and atypicality; with print; with print and theme growth
            fifths: the lead gap (top minus bottom fifth of lead) and the atypicality gap in each fifth of print, the other measure
                    held constant within each print fifth (lead by its fifths, atypicality as a straight line)
            growing themes (top fifth of theme growth): the two gaps where print rose more (top half of print) and less
"""
from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperB_interactions import MISS, load, se_max  # noqa: E402
from paperB_early_models import design, fit, lincomb, log  # noqa: E402
from paperB_ngrams import CACHE, Y1, print_change, theme_words  # noqa: E402
from review_robust import col, const_arr, prod  # noqa: E402
from review_robust_common import MultiwayOLS  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
RES = REPO / "paper" / "results"
COLS = PROC / "paperB_ngram_cols.parquet"
OUT = RES / "paperB_ngram_regress.json"


def build():
    W = theme_words()
    F = {w: np.asarray(v) for w, v in json.loads(CACHE.read_text()).items() if v is not None}
    fr = pl.read_parquet(PROC / "paperB_frame_app.parquet", columns=["serial_number", "fy", "top_theme"])
    years = range(int(fr["fy"].min()), int(fr["fy"].max()) + 1)
    rows = []
    for y in years:
        A, B, C = (y - 10, y - 6), (y - 5, y - 1), (y + 1, min(y + 5, Y1))
        pb = np.array([print_change(W, F, k, A, B)[0] for k in range(50)])
        pt = np.array([print_change(W, F, k, A, C)[0] for k in range(50)])
        pb, pt = pb - pb.mean(), pt - pt.mean()
        rows += [(y, k, float(pb[k]), float(pt[k])) for k in range(50)]
    T = pl.DataFrame(rows, schema={"fy": pl.Int64, "top_theme": pl.Int64, "print_before": pl.Float64, "print_total": pl.Float64}, orient="row")
    out = (fr.with_columns(pl.col("fy").cast(pl.Int64), pl.col("top_theme").cast(pl.Int64))
           .join(T, on=["fy", "top_theme"], how="left").select("serial_number", "print_before", "print_total"))
    if out["print_before"].null_count():
        raise SystemExit("print measure missing for some marks")
    out.write_parquet(COLS)
    log(f"build: {out.height:,} marks; print_before mean {out['print_before'].mean():+.3f} sd {out['print_before'].std():.3f}; "
        f"print_total sd {out['print_total'].std():.3f}")


def pct(g, v):
    d = pl.DataFrame({"c": g, "v": v})
    return d.select(((pl.col("v").rank("average").over("c") - 0.5) / pl.col("v").count().over("c") - 0.5)).to_series().to_numpy()


def coef(r, k):
    c = r["coef"][k]
    return [c["b"], se_max(c)]


def gap(r, w):
    w = {k: v for k, v in w.items() if k in r["_names"]}
    g = lincomb(r, w)
    return [g["b"], se_max(g)]


def fifths(v):
    return np.searchsorted(np.quantile(v, [0.2, 0.4, 0.6, 0.8]), v, side="right") + 1


def cells(prefix, qa, qb, ref=(3, 3)):
    T = []
    for a in np.unique(qa):
        for b in np.unique(qb):
            if (a, b) != ref:
                T.append((f"{prefix}{a}{b}", const_arr(((qa == a) & (qb == b)).astype(np.float64))))
    return T


def fit_all():
    S = load("all")
    E = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(COLS), on="serial_number", how="left", maintain_order="left")
    g = S.D["g_cell"]
    S.D["print_pc"] = pct(g, E["print_before"].to_numpy())
    S.D["print_total_pc"] = pct(g, E["print_total"].to_numpy())
    S.D["crowd_pc"] = pct(g, S.D["crowd"])
    th, fy = S.D["top_theme"], S.D["fy"].astype(np.int64)
    dims = ["cell", "ct2", "th", "thy"]
    M = MultiwayOLS(S.D["g_cell"], S.D["g_owner"], {"cell": S.D["g_cell"], "ct2": S.D["g_ct2"], "th": th, "thy": th * 10000 + fy}, chunk=100_000)

    def run(T, report):
        return fit(S, M, None, "surv", T + design(S, extra=MISS), dims, report=report)

    R = {"n": int(S.n), "mean_surv": float(S.D["surv"].mean()),
         "corr": {f"print~{b}": float(np.corrcoef(S.D["print_pc"], S.D[b].astype(np.float64))[0, 1]) for b in ("lead", "atyp", "crowd_pc")},
         "raw_sd_print_before": float(E["print_before"].std()), "linear": {}}
    L_, A_, P_, Pt_, G_ = (col(S.D, c) for c in ("lead", "atyp", "print_pc", "print_total_pc", "crowd_pc"))
    specs = {"lead_atyp": [("lead", L_), ("atyp", A_)],
             "plus_print": [("lead", L_), ("atyp", A_), ("print", P_)],
             "plus_print_growth": [("lead", L_), ("atyp", A_), ("print", P_), ("growth", G_)],
             "plus_print_total": [("lead", L_), ("atyp", A_), ("print", Pt_)]}
    for tag, T in specs.items():
        r = run(T, [t[0] for t in T])
        R["linear"][tag] = {t[0]: coef(r, t[0]) for t in T}
        log(f"  {tag:18s} " + "  ".join(f"{k} {v[0]:+.2f} ({v[1]:.2f})" for k, v in R["linear"][tag].items()))
        del r
        gc.collect()
    R["raw_by_print_fifth"] = []
    qp = fifths(S.D["print_pc"])
    for p in range(1, 6):
        R["raw_by_print_fifth"].append({"n": int((qp == p).sum()), "surv": float(S.D["surv"][qp == p].mean())})
    ql, qa = fifths(S.D["lead"]), fifths(S.D["atyp"])

    # lead gap by print fifth: print fifth x lead fifth cells, atypicality a straight line within each print fifth
    T = cells("c", qp, ql) + [(f"atyp@{p}", prod(const_arr((qp == p).astype(np.float64)), A_)) for p in range(1, 6)]
    r = run(T, [t[0] for t in T])
    o = {f"lead_gap@{p}": gap(r, {f"c{p}5": 1, f"c{p}1": -1}) for p in range(1, 6)}
    o["lead_gap_5_minus_1"] = gap(r, {"c55": 1, "c51": -1, "c15": -1, "c11": 1})
    o["print_fifth_vs_middle_at_middle_lead"] = {str(p): coef(r, f"c{p}3") for p in (1, 2, 4, 5)}
    R["lead_by_print"] = o
    log("  lead gap by print fifth: " + " ".join(f"{o[f'lead_gap@{p}'][0]:+.1f}({o[f'lead_gap@{p}'][1]:.1f})" for p in range(1, 6))
        + f" | 5-1 {o['lead_gap_5_minus_1'][0]:+.1f} ({o['lead_gap_5_minus_1'][1]:.1f})")
    del r
    gc.collect()

    # atypicality gap by print fifth: print fifth x atypicality fifth cells, lead by its fifths within each print fifth
    T = cells("a", qp, qa)
    for p in range(1, 6):
        for l in (1, 2, 4, 5):
            T.append((f"l{p}{l}", const_arr(((qp == p) & (ql == l)).astype(np.float64))))
    r = run(T, [t[0] for t in T if t[0].startswith("a")])
    o = {f"atyp_gap@{p}": gap(r, {f"a{p}5": 1, f"a{p}1": -1}) for p in range(1, 6)}
    o["atyp_gap_5_minus_1"] = gap(r, {"a55": 1, "a51": -1, "a15": -1, "a11": 1})
    R["atyp_by_print"] = o
    log("  atyp gap by print fifth: " + " ".join(f"{o[f'atyp_gap@{p}'][0]:+.1f}({o[f'atyp_gap@{p}'][1]:.1f})" for p in range(1, 6))
        + f" | 5-1 {o['atyp_gap_5_minus_1'][0]:+.1f} ({o['atyp_gap_5_minus_1'][1]:.1f})")
    del r
    gc.collect()

    # growing themes: top fifth of theme growth, print above or below its median there
    qg = fifths(S.D["crowd"])
    grow = qg == 5
    med = float(np.median(S.D["print_pc"][grow]))
    h = np.where(grow, np.where(S.D["print_pc"] > med, 2, 1), 0)   # 0 = other themes, 1 = growing / print rose less, 2 = rose more
    T = cells("h", h, ql, ref=(0, 3)) + [(f"atyp@h{k}", prod(const_arr((h == k).astype(np.float64)), A_)) for k in range(3)]
    r = run(T, [t[0] for t in T])
    o = {"n": {str(k): int((h == k).sum()) for k in range(3)}, "median_print_pc": med,
         "raw_print_before": {str(k): float(E["print_before"].to_numpy()[h == k].mean()) for k in range(3)}}
    for k in range(3):
        o[f"lead_gap@h{k}"] = gap(r, {f"h{k}5": 1, f"h{k}1": -1})
        o[f"atyp@h{k}"] = coef(r, f"atyp@h{k}")
    o["lead_gap_rose_more_minus_less"] = gap(r, {"h25": 1, "h21": -1, "h15": -1, "h11": 1})
    o["atyp_rose_more_minus_less"] = gap(r, {"atyp@h2": 1, "atyp@h1": -1})
    o["level_rose_more_minus_less_at_middle_lead"] = gap(r, {"h23": 1, "h13": -1})
    R["growing_themes"] = o
    log(f"  growing themes: lead gap less {o['lead_gap@h1'][0]:+.1f} ({o['lead_gap@h1'][1]:.1f}) more {o['lead_gap@h2'][0]:+.1f} "
        f"({o['lead_gap@h2'][1]:.1f}) diff {o['lead_gap_rose_more_minus_less'][0]:+.1f} ({o['lead_gap_rose_more_minus_less'][1]:.1f}); "
        f"atyp less {o['atyp@h1'][0]:+.1f} more {o['atyp@h2'][0]:+.1f} diff {o['atyp_rose_more_minus_less'][0]:+.1f} "
        f"({o['atyp_rose_more_minus_less'][1]:.1f}); level diff {o['level_rose_more_minus_less_at_middle_lead'][0]:+.1f} "
        f"({o['level_rose_more_minus_less_at_middle_lead'][1]:.1f})")
    OUT.write_text(json.dumps(R, indent=1, default=float))
    log(f"wrote {OUT}")


def model_for(S, rows=None):
    D = S.D
    th, fy = D["top_theme"], D["fy"].astype(np.int64)
    dd = {"cell": D["g_cell"], "ct2": D["g_ct2"], "th": th, "thy": th * 10000 + fy}
    if rows is None:
        return MultiwayOLS(D["g_cell"], D["g_owner"], dd, chunk=100_000)
    return MultiwayOLS(D["g_cell"][rows], D["g_owner"][rows], {k: v[rows] for k, v in dd.items()}, chunk=100_000)


def check():
    """The print coefficient and the atypicality gap by print fifth in 2002-10, 2011-18 and the two applicant halves (the paper's
    rule); the print coefficient without each of the 50 themes in turn. Print percentiles and fifth cutpoints from all marks."""
    from paperB_interactions import SUBS
    from themes_t50_page import LABELS
    S = load("all")
    E = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(COLS), on="serial_number", how="left", maintain_order="left")
    P = pl.DataFrame({"serial_number": S.serial, "print_pc": pct(S.D["g_cell"], E["print_before"].to_numpy())})
    cut = {v: np.quantile(x, [0.2, 0.4, 0.6, 0.8]) for v, x in (("print_pc", P["print_pc"].to_numpy()), ("lead", S.D["lead"]), ("atyp", S.D["atyp"]))}
    dims = ["cell", "ct2", "th", "thy"]
    R = {"subsamples": {}, "drop_theme": {}}

    def one(S, rows=None):
        M = model_for(S, rows)
        L_, A_, P_ = (col(S.D, c) for c in ("lead", "atyp", "print_pc"))
        T = [("lead", L_), ("atyp", A_), ("print", P_)]
        r = fit(S, M, rows, "surv", T + design(S, extra=MISS), dims, report=["lead", "atyp", "print"])
        return {k: coef(r, k) for k in ("lead", "atyp", "print")}, M

    S.D["print_pc"] = P["print_pc"].to_numpy()
    R["drop_theme"]["all"], _ = one(S)
    for k in range(50):
        rows = np.flatnonzero(S.D["top_theme"] != k)
        o, _ = one(S, rows)
        R["drop_theme"][str(k)] = {"label": LABELS[k], "n_dropped": int(S.n - len(rows)), **o}
        gc.collect()
    del S
    gc.collect()
    for s in SUBS:
        S = load(s)
        S.D["print_pc"] = pl.DataFrame({"serial_number": S.serial}).join(P, on="serial_number", how="left", maintain_order="left")["print_pc"].to_numpy()
        o, M = one(S)
        qp, ql, qa = (np.searchsorted(cut[v], S.D[v], side="right") + 1 for v in ("print_pc", "lead", "atyp"))
        T = cells("a", qp, qa)
        for p in range(1, 6):
            for l in (1, 2, 4, 5):
                T.append((f"l{p}{l}", const_arr(((qp == p) & (ql == l)).astype(np.float64))))
        r = fit(S, M, None, "surv", T + design(S, extra=MISS), dims, report=[t[0] for t in T if t[0].startswith("a")])
        o["atyp_gap_5_minus_1"] = gap(r, {"a55": 1, "a51": -1, "a15": -1, "a11": 1})
        o["n"] = int(S.n)
        R["subsamples"][s] = o
        log(f"  {s}: n={S.n:,} print {o['print'][0]:+.2f} ({o['print'][1]:.2f})  lead {o['lead'][0]:+.2f}  atyp {o['atyp'][0]:+.2f}  "
            f"atyp gap 5-1 {o['atyp_gap_5_minus_1'][0]:+.1f} ({o['atyp_gap_5_minus_1'][1]:.1f})")
        del S, M, r
        gc.collect()
    b = {k: v["print"][0] for k, v in R["drop_theme"].items() if k != "all"}
    lo, hi = min(b, key=b.get), max(b, key=b.get)
    R["drop_theme_range"] = {"min": [lo, b[lo]], "max": [hi, b[hi]]}
    log(f"  drop one theme: print from {b[lo]:+.2f} (without {lo}. {LABELS[int(lo)]}) to {b[hi]:+.2f} (without {hi}. {LABELS[int(hi)]})")
    (RES / "paperB_ngram_regress_checks.json").write_text(json.dumps(R, indent=1, default=float))


def fifths_all():
    """The lead and atypicality gaps (top minus bottom fifth) in each fifth of print, all marks and the four subsamples; print
    percentiles and all cutpoints from all marks."""
    from paperB_interactions import SUBS
    S = load("all")
    E = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(COLS), on="serial_number", how="left", maintain_order="left")
    P = pl.DataFrame({"serial_number": S.serial, "print_pc": pct(S.D["g_cell"], E["print_before"].to_numpy())})
    cut = {v: np.quantile(x, [0.2, 0.4, 0.6, 0.8]) for v, x in (("print_pc", P["print_pc"].to_numpy()), ("lead", S.D["lead"]), ("atyp", S.D["atyp"]))}
    dims = ["cell", "ct2", "th", "thy"]
    R = {}
    for s in ("all",) + SUBS:
        if s != "all":
            del S
            gc.collect()
            S = load(s)
        S.D["print_pc"] = pl.DataFrame({"serial_number": S.serial}).join(P, on="serial_number", how="left", maintain_order="left")["print_pc"].to_numpy()
        M = model_for(S)
        qp, ql, qa = (np.searchsorted(cut[v], S.D[v], side="right") + 1 for v in ("print_pc", "lead", "atyp"))
        A_ = col(S.D, "atyp")
        o = {"n": [int((qp == p).sum()) for p in range(1, 6)], "surv": [float(S.D["surv"][qp == p].mean()) for p in range(1, 6)]}
        T = cells("c", qp, ql) + [(f"atyp@{p}", prod(const_arr((qp == p).astype(np.float64)), A_)) for p in range(1, 6)]
        r = fit(S, M, None, "surv", T + design(S, extra=MISS), dims, report=[t[0] for t in T])
        o["lead_gap"] = [gap(r, {f"c{p}5": 1, f"c{p}1": -1}) for p in range(1, 6)]
        o["lead_5_minus_1"] = gap(r, {"c55": 1, "c51": -1, "c15": -1, "c11": 1})
        o["vs_middle"] = [coef(r, f"c{p}3") if p != 3 else [0.0, 0.0] for p in range(1, 6)]
        del r
        T = cells("a", qp, qa)
        for p in range(1, 6):
            for l in (1, 2, 4, 5):
                T.append((f"l{p}{l}", const_arr(((qp == p) & (ql == l)).astype(np.float64))))
        r = fit(S, M, None, "surv", T + design(S, extra=MISS), dims, report=[t[0] for t in T if t[0].startswith("a")])
        o["atyp_gap"] = [gap(r, {f"a{p}5": 1, f"a{p}1": -1}) for p in range(1, 6)]
        o["atyp_5_minus_1"] = gap(r, {"a55": 1, "a51": -1, "a15": -1, "a11": 1})
        R[s] = o
        log(f"  {s}: lead 5-1 {o['lead_5_minus_1'][0]:+.1f} ({o['lead_5_minus_1'][1]:.1f})  atyp 5-1 {o['atyp_5_minus_1'][0]:+.1f} "
            f"({o['atyp_5_minus_1'][1]:.1f})")
        del r, M
        gc.collect()
    (RES / "paperB_ngram_regress_fifths.json").write_text(json.dumps(R, indent=1, default=float))


B_EARLY = REPO / "paper" / "split" / "B_early"


def supp():
    """Tables S14-S17 and Figure S3 of the supplement (paper/split/B_early/tab_print*.tex, paper/figures/fig_early_ngrams.*)."""
    from paperB_ngrams import NOTE, figure
    from paperB_v5_tables import f, n, se
    R = json.loads(OUT.read_text())
    C = json.loads((RES / "paperB_ngram_regress_checks.json").read_text())
    Q = json.loads((RES / "paperB_ngram_regress_fifths.json").read_text())
    bs = lambda v: f"{f(v[0], 2)} & {se(v[1], 2)}"  # noqa: E731
    lin = R["linear"]
    cols = ["lead_atyp", "plus_print", "plus_print_growth", "plus_print_total"]

    def row(lab, key):
        cells_ = []
        for c in cols:
            k = key
            if key == "print":   # column (4) measures print through five years after filing: its own row
                k = None if c == "plus_print_total" else "print"
            elif key == "print_total":
                k = "print" if c == "plus_print_total" else None
            v = lin[c].get(k) if k else None
            cells_.append(bs(v) if v else "&")
        return f"{lab} & " + " & ".join(cells_) + r" \\"
    rows = [row("Lead", "lead"), row("Atypicality", "atyp"), row("Print, ten years before filing", "print"),
            row("Print, through five years after filing", "print_total"), row("Theme growth", "growth")]
    sub = [("All marks", lin["plus_print"], R["n"])] + [(lab, C["subsamples"][s], C["subsamples"][s]["n"]) for s, lab in
                                                        (("p1", "2002--10"), ("p2", "2011--18"), ("hA", "Half A"), ("hB", "Half B"))]
    rows2 = [f"{lab} & {n(m)} & {bs(v['print'])} & {bs(v['lead'])} & {bs(v['atyp'])} \\\\" for lab, v, m in sub]
    lo, hi = C["drop_theme_range"]["min"][1], C["drop_theme_range"]["max"][1]
    t = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{Survival, lead, atypicality and the rise of the main theme's words in print}\label{tab:printreg}
\begin{tabular}{@{}lr@{\ }lr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
& \multicolumn{2}{c}{(1)} & \multicolumn{2}{c}{(2)} & \multicolumn{2}{c}{(3)} & \multicolumn{2}{c}{(4)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}

\bigskip
\begin{tabular}{@{}lrr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
Column (2) by sample & Marks & \multicolumn{2}{c}{Print} & \multicolumn{2}{c}{Lead} & \multicolumn{2}{c}{Atypicality} \\
\midrule
""" + "\n".join(rows2) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Column (1): the paper's model; (2) adds print; (3) adds print and theme growth; (4) measures print through five years after filing.
Differences in survival (percentage points) between the top and the bottom of the class $\times$ registration-year
distribution of each measure, which enters as a centered percentile, as lead and atypicality do in the paper. Print: the change in frequency of the ten
most relevant words of the mark's main theme in the Google Books corpus of American English, from ten to six years before the filing year to five to one
years before (column 4: to one to five years after, through 2022), against the average of the 50 themes. Theme growth as in Table~\mainref{tab:growth} of the
paper; entered in standard deviations rather than as a percentile, it reduces the lead penalty to 1.6 points. Class $\times$ registration-year fixed effects and
the controls of the paper. Standard errors (in parentheses) clustered by applicant and by class-year, by class, theme and two filing years, by main theme, or
by main theme and filing year, whichever is largest. Leaving out the marks of each theme in turn, the print coefficient of column (2) lies between
""" + f"{f(lo, 1)} and {f(hi, 1)}" + r""".\end{minipage}
\end{table}
"""
    (B_EARLY / "tab_printreg.tex").write_text(t, encoding="utf-8")

    A = Q["all"]
    names = ["1 Rose least", "2 Second", "3 Middle", "4 Fourth", "5 Rose most"]
    rows = []
    for p in range(5):
        vm = A["vs_middle"][p]
        mid = r"\multicolumn{2}{c}{0}" if p == 2 else bs(vm)
        rows.append(f"{names[p]} & {n(A['n'][p])} & {A['surv'][p]:.1f} & {bs(A['lead_gap'][p])} & {bs(A['atyp_gap'][p])} & {mid} \\\\")
    rows.append(r"\addlinespace 5 minus 1 & & & " + f"{bs(A['lead_5_minus_1'])} & {bs(A['atyp_5_minus_1'])} & & \\\\")
    for s, lab in (("p1", "2002--10"), ("p2", "2011--18"), ("hA", "Half A"), ("hB", "Half B")):
        rows.append(f"\\quad {lab} & & & {bs(Q[s]['lead_5_minus_1'])} & {bs(Q[s]['atyp_5_minus_1'])} & & \\\\")
    t = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{The lead penalty and the atypicality premium by how much the main theme's words had risen in print}\label{tab:printfifths}
\begin{tabular}{@{}lrrr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
Fifth of print & Marks & Survived & \multicolumn{2}{c}{Lead: top minus} & \multicolumn{2}{c}{Atypicality: top} & \multicolumn{2}{c}{Survival vs.} \\
& & (\%) & \multicolumn{2}{c}{bottom fifth} & \multicolumn{2}{c}{minus bottom fifth} & \multicolumn{2}{c}{middle fifth} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Print as in Table~\ref{tab:printreg}, ten years before filing, in fifths of its percentile within class and registration
year. Lead: one model with an indicator for each fifth of print crossed with each fifth of lead, atypicality within each fifth of print, class $\times$
registration-year fixed effects and the controls of the paper. Atypicality: the same with fifths of atypicality, and lead held constant by its fifths within each
fifth of print. The last column compares marks in the middle fifth of lead with those of the middle fifth of print. The rows below 5 minus 1 repeat it in each period
and half of applicants, with the cutpoints of all marks. Standard errors as in Table~\ref{tab:printreg}.\end{minipage}
\end{table}
"""
    (B_EARLY / "tab_printfifths.tex").write_text(t, encoding="utf-8")

    s = (NOTE / "tab_ngnat.tex").read_text(encoding="utf-8")
    assert s.count(r"\label{tab:ngnat}") == 1
    (B_EARLY / "tab_printthemes.tex").write_text(s.replace(r"\label{tab:ngnat}", r"\label{tab:printthemes}"), encoding="utf-8")
    s = (NOTE / "tab_ngep.tex").read_text(encoding="utf-8")
    for a, b in ((r"\label{tab:ngep}", r"\label{tab:printep}"), ("Episodes as in Table S10,", r"Episodes as in Table~\ref{tab:episodes},"),
                 ("last column as in Table S10.", r"last column as in Table~\ref{tab:episodes}."), ("p{3.4cm}", "p{2.9cm}")):
        assert s.count(a) == 1, a
        s = s.replace(a, b)
    (B_EARLY / "tab_printep.tex").write_text(s, encoding="utf-8")
    figure("fig_early_ngrams", (6.5, 8.9), wrap=26)
    log("supp: tab_printreg, tab_printfifths, tab_printthemes, tab_printep, fig_early_ngrams")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["build", "fit"]:
        log(f"== {s}")
        {"build": build, "fit": fit_all, "check": check, "fifths": fifths_all, "supp": supp}[s]()
