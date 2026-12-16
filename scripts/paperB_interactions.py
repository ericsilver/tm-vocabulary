"""Interaction tables, crowded themes and exclusions for "When Does It Pay to Be Early?".

Stages (argv[1], comma-separated; default all):
  prep     data/processed/paperB_inter_cols.parquet: retail (the description names retail sale: "retail", "retailing"),
           class 9, within 50 miles of the class's industry center (paperB_extra_build.py; no location = undefined),
           theme growth, copier, copied2, surge500, internet and blockchain vocabularies, main theme, class.
  tables   survival by leading / trailing fifth x atypical / typical fifth x within 50 miles of the industry center or not;
           the same without location; theme-growth fifth x lead fifth; atypicality fifth x lead fifth.
           Each cell is the difference in survival from a reference cell, class x registration year held constant, with the
           design controls; standard errors clustered by applicant and class-year. -> paperB_inter_tables.json
  matrix   every pair of 30 factors: survival of marks with both against marks with neither, and the interaction (what the
           pair adds beyond the two separately). Continuous factors are the top fifth against the bottom fifth (middle three
           fifths left out of that factor's cells). Holm over all interactions; those that pass are re-estimated in 2002-10,
           2011-18 and the two applicant halves (the paper's rule). Standard errors: the largest of the two-way clusterings
           (applicant with class-year, filing class-year, or class-theme-period). -> paperB_inter_matrix.json
  themes   the 30 class-theme episodes with the largest rise in theme share (five years after against five years before
           the filing year), their marks' survival against their class and year, and early (filed up to the peak-growth year)
           against late (the five years after). -> paperB_crowded_themes.json
  excl     the lead and atypicality gaps, the theme-growth condition and the three conditions that meet the paper's rule,
           re-estimated without the 25 most crowded episodes, blockchain vocabulary, 1998-2001 filings, class 9, internet
           vocabulary, the general-purpose-technology vocabularies, and class 9 with those vocabularies. -> paperB_exclusions.json
"""
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperB_early_models import AL, design, fit, lincomb, log, rc, rr, slim, two  # noqa: E402
from review_robust import col, const_arr, prod  # noqa: E402

PROC, RES = rc.PROC, rc.RES
COLS = PROC / "paperB_inter_cols.parquet"
MISS = ["m_geo", "m_env"]
SUBS = ("p1", "p2", "hA", "hB")
BIN = ["patents", "debut", "established", "itu", "foreign", "china", "site", "contract", "platform", "gpt", "invention", "consumer",
       "imported", "boom", "bust"]
CONT = ["volatility", "new_demand", "colocation", "tech_pace", "mkt_pace", "trend"]
LABEL = {
    "lead": "Leading (top vs bottom fifth)", "atyp": "Atypical (top vs bottom fifth)", "crowd": "Theme growth (top vs bottom fifth)",
    "center50": "Within 50 mi of industry center", "retail": "Retail", "class9": "Class 9", "copier": "Copies another's text",
    "copied2": "Text later copied", "surge500": "Filed into a surging theme",
    "patents": "Applicant seeks patents", "debut": "Applicant's first mark", "established": "Established applicant",
    "itu": "Filed before use", "foreign": "Foreign applicant", "china": "Applicant in China", "site": "Physical premises",
    "contract": "Contract or licensed", "platform": "Platform", "gpt": "General-purpose technology", "invention": "Named invention",
    "consumer": "New consumer category", "imported": "Imported goods", "boom": "Class boom", "bust": "Class bust",
    "volatility": "Volatile theme share (top vs bottom fifth)", "new_demand": "New demand (top vs bottom fifth)",
    "colocation": "Co-location (top vs bottom fifth)", "tech_pace": "Technical pace (top vs bottom fifth)",
    "mkt_pace": "Market pace (top vs bottom fifth)", "trend": "Class trend (top vs bottom fifth)"}
FACS = ["lead", "atyp", "crowd", "center50", "retail", "class9", "copier", "copied2", "surge500"] + BIN + CONT
RECLASS = {"042", "043", "044", "045"}


def p_of(b, se):
    return math.erfc(abs(b / se) / math.sqrt(2)) if se > 0 else 1.0


def se_max(d):
    v = [x for k, x in d.items() if k.startswith("se_2way")]
    return max(v) if v else d.get("se_owner", float("nan"))


def prep():
    fr = pl.read_parquet(PROC / "paperB_frame_app.parquet", columns=["serial_number", "cls", "top_theme"])
    parts = []
    for c in sorted(fr["cls"].unique().to_list()):
        s = fr.filter(pl.col("cls") == c).select("serial_number")
        t = pl.read_parquet(PROC / f"tm_class{c}.parquet", columns=["serial_number", "goods_services"]).unique("serial_number")
        t = t.with_columns(pl.col("serial_number").cast(s["serial_number"].dtype)).join(s, on="serial_number", how="inner")
        parts.append(t.select("serial_number", pl.col("goods_services").fill_null("").str.to_lowercase().str.contains(r"\bretail").alias("retail")))
        log(f"  retail {c}: {parts[-1]['retail'].mean():.3f}")
        del t
        gc.collect()
    R = pl.concat(parts)
    X = pl.read_parquet(PROC / "paperB_extra_conditions.parquet", columns=["serial_number", "crowd", "copier", "copied2", "surge500", "d_center", "m_center"])
    V = pl.read_parquet(PROC / "paperB_vocab_app.parquet", columns=["serial_number", "v_internet", "v_blockchain"])
    out = (fr.join(R, on="serial_number", how="left").join(X, on="serial_number", how="left").join(V, on="serial_number", how="left")
           .with_columns(pl.col("retail").fill_null(False), (pl.col("cls") == "009").alias("class9"),
                         pl.when(pl.col("m_center") > 0).then(None).otherwise((pl.col("d_center") <= 50).cast(pl.Float32)).alias("center50")))
    out.write_parquet(COLS)
    log(f"prep: {out.height:,} rows; retail {out['retail'].mean():.3f}; class 9 {out['class9'].mean():.3f}; "
        f"center50 {out['center50'].mean():.3f} of located; located {out['center50'].is_not_null().mean():.3f}")


def load(sample):
    S = rr.Sample(sample, "pub")
    E = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(COLS), on="serial_number", how="left", maintain_order="left")
    for c in ("crowd", "copier", "copied2", "surge500", "retail", "class9", "v_internet", "v_blockchain"):
        S.D[c] = E[c].cast(pl.Float64).fill_null(0.0).to_numpy()
    S.D["center50"] = E["center50"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    S.D["top_theme"] = E["top_theme"].cast(pl.Int64).fill_null(-1).to_numpy()
    S.D["cls_s"] = E["cls"].to_numpy()
    S.D["surv"] = S.D["surv"].astype(np.float64)
    return S


def factor(S, f, cuts):
    """1 = has the factor, 0 = does not, nan = not defined (middle fifths of a continuous factor; no location)."""
    if f in cuts:
        v, (lo, hi) = S.D[f].astype(np.float64), cuts[f]
        return np.where(v >= hi, 1.0, np.where(v <= lo, 0.0, np.nan))
    return S.D[f].astype(np.float64)


def cutpoints(S):
    return {f: tuple(np.quantile(S.D[f].astype(np.float64), [0.2, 0.8])) for f in ["lead", "atyp", "crowd"] + CONT}


def cells_fit(S, rows, labels, ref, dims=("cell",)):
    """Survival in each cell of a cross-classification against the reference cell."""
    dims = list(dims)
    names = sorted(set(labels[rows]) - {ref})
    T = [(f"c:{k}", const_arr((labels == k).astype(np.float64))) for k in names] + design(S, extra=MISS)
    r = fit(S, S.sub(rows, dims), rows, "surv", T, dims, report=[f"c:{k}" for k in names])
    y = S.D["surv"][rows]
    out = {"ref": ref, "ref_raw": float(y[labels[rows] == ref].mean()), "cells": {}}
    for k in names + [ref]:
        m = labels[rows] == k
        out["cells"][k] = {"n": int(m.sum()), "raw": float(y[m].mean())}
        if k != ref:
            c = r["coef"][f"c:{k}"]
            out["cells"][k].update(b=c["b"], se=se_max(c))
    out["_r"] = r
    return out


def tables():
    S = load("all")
    cut = cutpoints(S)
    L, A, G = (factor(S, f, cut) for f in ("lead", "atyp", "crowd"))
    C = S.D["center50"]
    R = {"cuts": {k: list(v) for k, v in cut.items() if k in ("lead", "atyp", "crowd")}}
    # leading x atypical x industry center
    ok = ~np.isnan(L) & ~np.isnan(A) & ~np.isnan(C)
    lab = np.array([f"{'lead' if l == 1 else 'trail'}|{'atyp' if a == 1 else 'typ'}|{'near' if c == 1 else 'away'}" if k else ""
                    for l, a, c, k in zip(L, A, C, ok)], dtype=object)
    rows = np.flatnonzero(ok)
    o = cells_fit(S, rows, lab, "trail|typ|away")
    r = o.pop("_r")
    gaps = {}
    for a in ("typ", "atyp"):
        for c in ("away", "near"):
            w = {f"c:lead|{a}|{c}": 1}
            if f"c:trail|{a}|{c}" in r["_names"]:
                w[f"c:trail|{a}|{c}"] = -1
            g = lincomb(r, w)
            gaps[f"{a}|{c}"] = {"b": g["b"], "se": se_max(g)}
    o["lead_gap"] = gaps
    for a in ("typ", "atyp"):   # does the center change the lead gap?
        w = {f"c:lead|{a}|near": 1, f"c:trail|{a}|near": -1, f"c:lead|{a}|away": 1}
        if f"c:trail|{a}|away" in r["_names"]:
            w[f"c:trail|{a}|away"] = -1
        w = {k: (v if not k.endswith("|away") else -v) for k, v in w.items()}
        g = lincomb(r, w)
        o["lead_gap"][f"{a}|near_minus_away"] = {"b": g["b"], "se": se_max(g)}
    R["lead_atyp_center"] = o
    log("  lead x atyp x center: " + "  ".join(f"{k} {v.get('b', 0):+.1f} ({v['n']:,})" for k, v in o["cells"].items()))
    # leading x atypical, all marks
    ok2 = ~np.isnan(L) & ~np.isnan(A)
    lab2 = np.array([f"{'lead' if l == 1 else 'trail'}|{'atyp' if a == 1 else 'typ'}" if k else "" for l, a, k in zip(L, A, ok2)], dtype=object)
    o2 = cells_fit(S, np.flatnonzero(ok2), lab2, "trail|typ")
    r2 = o2.pop("_r")
    g = lincomb(r2, {"c:lead|atyp": 1, "c:trail|atyp": -1, "c:lead|typ": -1})
    o2["interaction"] = {"b": g["b"], "se": se_max(g)}
    R["lead_atyp"] = o2
    # fifths: theme growth x lead, atypicality x lead (reference: middle fifth of both)
    for name, v in (("growth_lead", "crowd"), ("atyp_lead", "atyp")):
        qv = np.searchsorted(np.quantile(S.D[v], [0.2, 0.4, 0.6, 0.8]), S.D[v], side="right") + 1
        ql = np.searchsorted(np.quantile(S.D["lead"], [0.2, 0.4, 0.6, 0.8]), S.D["lead"], side="right") + 1
        lab5 = np.array([f"{a}|{b}" for a, b in zip(qv, ql)], dtype=object)
        o5 = cells_fit(S, np.arange(S.n), lab5, "3|3")
        r5 = o5.pop("_r")
        gaps = {}
        for a in range(1, 6):
            w = {}
            if f"c:{a}|5" in r5["_names"]:
                w[f"c:{a}|5"] = 1
            if f"c:{a}|1" in r5["_names"]:
                w[f"c:{a}|1"] = -1
            g = lincomb(r5, w)
            gaps[str(a)] = {"b": g["b"], "se": se_max(g)}
        o5["lead_gap_by_row"] = gaps
        R[name] = o5
        log(f"  {name}: lead gap (top minus bottom fifth of lead) by fifth of {v}: " + "  ".join(f"{k} {g['b']:+.1f} ({g['se']:.1f})" for k, g in gaps.items()))
    (RES / "paperB_inter_tables.json").write_text(json.dumps(R, indent=1, default=float))


def growth5():
    """Lead and atypicality gaps (the paper's measures, most leading minus most lagging) within each fifth of theme growth,
    and survival in each fifth against the middle one at the median lead and atypicality; all marks and the four subsamples."""
    R = {}
    cuts = None
    for s in ("all",) + SUBS:
        S = load(s)
        if cuts is None:
            cuts = np.quantile(S.D["crowd"], [0.2, 0.4, 0.6, 0.8])
            R["cuts_sd"] = list(cuts)
        q = np.searchsorted(cuts, S.D["crowd"], side="right") + 1
        A_, L_ = col(S.D, "atyp"), col(S.D, "lead")
        T = []
        for k in range(1, 6):
            g = const_arr((q == k).astype(np.float64))
            T += ([(f"g{k}", g)] if k != 3 else []) + [(f"lead@{k}", prod(g, L_)), (f"atyp@{k}", prod(g, A_))]
        T += design(S, extra=MISS)
        dims = ["cell", "ct2"]
        r = fit(S, S.model(), None, "surv", T, dims)
        o = {"n": [int((q == k).sum()) for k in range(1, 6)], "raw": [float(S.D["surv"][q == k].mean()) for k in range(1, 6)]}
        for nm in [t[0] for t in T if t[0].startswith(("g", "lead@", "atyp@"))]:
            c = r["coef"][nm]
            o[nm] = [c["b"], se_max(c)]
        for e in ("lead", "atyp"):
            g = lincomb(r, {f"{e}@5": 1, f"{e}@1": -1})
            o[f"{e}_5minus1"] = [g["b"], se_max(g)]
            g = lincomb(r, {f"{e}@1": 0.5, f"{e}@5": 0.5, f"{e}@3": -1})
            o[f"{e}_ends_minus_middle"] = [g["b"], se_max(g)]
        R[s] = o
        log(f"  growth5 {s}: lead " + " ".join(f"{o[f'lead@{k}'][0]:+.1f}({o[f'lead@{k}'][1]:.1f})" for k in range(1, 6))
            + " | survival vs middle " + " ".join(f"{o[f'g{k}'][0]:+.1f}" for k in (1, 2, 4, 5)))
        del S, r
        gc.collect()
    (RES / "paperB_growth_fifths.json").write_text(json.dumps(R, indent=1, default=float))


def growth_cells():
    """Survival by fifth of theme growth x fifth of lead, atypicality held constant (a slope within each growth fifth), against the
    middle cell; and the same with lead entered as a straight line plus its square within each growth fifth. Checks whether the
    concentration of the lead penalty in growing themes reflects the curvature of survival in lead, given that leading marks sit
    mostly in growing themes."""
    R = {}
    cuts = None
    for s in ("all",) + SUBS:
        S = load(s)
        if cuts is None:
            cuts = (np.quantile(S.D["crowd"], [0.2, 0.4, 0.6, 0.8]), np.quantile(S.D["lead"], [0.2, 0.4, 0.6, 0.8]))
        qg = np.searchsorted(cuts[0], S.D["crowd"], side="right") + 1
        ql = np.searchsorted(cuts[1], S.D["lead"], side="right") + 1
        A_ = col(S.D, "atyp")
        T = []
        for g in range(1, 6):
            G = const_arr((qg == g).astype(np.float64))
            T.append((f"atyp@{g}", prod(G, A_)))
            for l in range(1, 6):
                if (g, l) != (3, 3):
                    T.append((f"c{g}{l}", const_arr(((qg == g) & (ql == l)).astype(np.float64))))
        T += design(S, extra=MISS)
        r = fit(S, S.model(), None, "surv", T, ["cell", "ct2"])
        o = {"n": {f"{g}{l}": int(((qg == g) & (ql == l)).sum()) for g in range(1, 6) for l in range(1, 6)}}
        for g in range(1, 6):
            w = {f"c{g}5": 1}
            if (g, 1) != (3, 3):
                w[f"c{g}1"] = -1
            x = lincomb(r, w)
            o[f"gap@{g}"] = [x["b"], se_max(x)]
        x = lincomb(r, {"c55": 1, "c51": -1, "c15": -1, "c11": 1})
        o["gap5_minus_gap1"] = [x["b"], se_max(x)]
        o["cells"] = {k[1:]: [v["b"], se_max(v)] for k, v in r["coef"].items() if k.startswith("c") and len(k) == 3}
        o["raw"] = [float(S.D["surv"][qg == g].mean()) for g in range(1, 6)]
        o["n_fifth"] = [int((qg == g).sum()) for g in range(1, 6)]
        # straight line plus square in lead within each growth fifth
        L_ = col(S.D, "lead")
        T2 = []
        for g in range(1, 6):
            G = const_arr((qg == g).astype(np.float64))
            T2 += ([(f"g{g}", G)] if g != 3 else []) + [(f"lead@{g}", prod(G, L_)), (f"lead2@{g}", prod(G, L_, L_)), (f"atyp@{g}", prod(G, A_))]
        r2 = fit(S, S.model(), None, "surv", T2 + design(S, extra=MISS), ["cell", "ct2"])
        for g in range(1, 6):   # most leading minus most lagging (lead +0.5 against -0.5): the square cancels
            c = r2["coef"][f"lead@{g}"]
            o[f"quad_lead@{g}"] = [c["b"], se_max(c)]
            c = r2["coef"][f"lead2@{g}"]
            o[f"quad_lead2@{g}"] = [c["b"], se_max(c)]
        R[s] = o
        log(f"  growth_cells {s}: top minus bottom fifth of lead, by fifth of theme growth: "
            + " ".join(f"{o[f'gap@{g}'][0]:+.1f}({o[f'gap@{g}'][1]:.1f})" for g in range(1, 6))
            + f" | 5 minus 1 {o['gap5_minus_gap1'][0]:+.1f} ({o['gap5_minus_gap1'][1]:.1f}) | quadratic: linear term "
            + " ".join(f"{o[f'quad_lead@{g}'][0]:+.1f}" for g in range(1, 6)))
        del S, r, r2
        gc.collect()
    (RES / "paperB_growth_cells.json").write_text(json.dumps(R, indent=1, default=float))


def placebo():
    """Early-minus-late survival (filed up to year y against the five years after, each against its class and filing year) for every
    class theme at its year of largest rise in share, and at its year of most stable share (rise closest to zero); inverse-variance
    averages by size of the rise. A check on the early-minus-late comparison of the 30 themes whose share rose most."""
    S = load("all")
    cls, fy, th, y = S.D["cls_s"], S.D["fy"].astype(int), S.D["top_theme"], S.D["surv"]
    cy = pl.DataFrame({"cls": cls, "fy": fy, "y": y}).group_by("cls", "fy").agg(pl.col("y").mean().alias("m"))
    rel = y - pl.DataFrame({"cls": cls, "fy": fy}).join(cy, on=["cls", "fy"], how="left", maintain_order="left")["m"].to_numpy()
    key = pl.DataFrame({"cls": cls, "th": th, "fy": fy, "rel": rel})
    agg = key.group_by("cls", "th", "fy").agg(pl.len().alias("n"), pl.col("rel").sum().alias("s"), (pl.col("rel") ** 2).sum().alias("s2"))
    A = {(c, t, f): (n, s, s2) for c, t, f, n, s, s2 in agg.iter_rows()}
    E = episodes_all()

    def one(c, t, y0):
        def pool(lo, hi):
            n = s = s2 = 0.0
            for f in range(lo, hi + 1):
                a = A.get((c, t, f))
                if a:
                    n, s, s2 = n + a[0], s + a[1], s2 + a[2]
            return n, s, s2
        ne, se_, s2e = pool(y0 - 2, y0)
        nl, sl, s2l = pool(y0 + 1, y0 + 5)
        if ne < 50 or nl < 50:
            return None
        me, ml = se_ / ne, sl / nl
        ve, vl = s2e / ne - me ** 2, s2l / nl - ml ** 2
        return me - ml, math.sqrt(ve / ne + vl / nl)
    R = {}
    for tag, pick in (("largest_rise", "max"), ("most_stable", "stable")):
        rows = []
        for (c, t), g in E.group_by(["cls", "theme"]):
            g = g.sort("y")
            if pick == "max":
                r = g.sort("gain", descending=True).row(0, named=True)
            else:
                r = g.with_columns((pl.col("ratio").log().abs()).alias("a")).sort("a").row(0, named=True)
            o = one(c, t, r["y"])
            if o:
                rows.append((r["gain"], r["ratio"], *o))
        a = np.array(rows)
        out = {}
        for lab, m in (("all", np.ones(len(a), bool)), ("ratio>=1.5", a[:, 1] >= 1.5), ("ratio 0.9-1.1", (a[:, 1] > 0.9) & (a[:, 1] < 1.1)),
                       ("ratio<0.67", a[:, 1] < 0.67)):
            if m.sum() == 0:
                continue
            w = 1 / a[m, 3] ** 2
            out[lab] = {"k": int(m.sum()), "early_minus_late": float((w * a[m, 2]).sum() / w.sum()), "se": float(math.sqrt(1 / w.sum()))}
        R[tag] = out
        log(f"  placebo {tag}: " + "  ".join(f"{k} k={v['k']} {v['early_minus_late']:+.2f} ({v['se']:.2f})" for k, v in out.items()))
    (RES / "paperB_early_late_placebo.json").write_text(json.dumps(R, indent=1, default=float))


def episodes_all():
    """Every class theme and peak year 2002-2013 (2007-2013 in classes 42-45), with its rise in share."""
    rows = []
    for c in [f"{i:03d}" for i in range(1, 46)]:
        m = pl.read_parquet(PROC / "theme_full" / f"mix_class{c}.parquet").filter(pl.col("fy").is_between(1990, 2026)).sort("fy")
        yrs, n = m["fy"].to_numpy(), m["n"].to_numpy().astype(float)
        for k in range(50):
            s = m[f"theta_{k}"].to_numpy()

            def wm(lo, hi):
                ok = (yrs >= lo) & (yrs <= hi) & (n > 0)
                return float((s[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else np.nan
            for y in range(2007 if c in RECLASS else 2002, 2014):
                pre, post = wm(y - 5, y - 1), wm(y + 1, y + 5)
                rows.append((c, k, y, pre, post))
    E = pl.DataFrame(rows, schema={"cls": pl.Utf8, "theme": pl.Int64, "y": pl.Int64, "pre": pl.Float64, "post": pl.Float64}, orient="row")
    return E.with_columns((pl.col("post") - pl.col("pre")).alias("gain"), (pl.col("post") / pl.col("pre")).alias("ratio")).filter(
        pl.col("ratio").is_finite() & (pl.col("ratio") > 0))


def pair_fit(S, F, a, b, dims):
    if a == b:
        rows = np.flatnonzero(~np.isnan(F[a]))
        T = [("A", const_arr(np.nan_to_num(F[a])))] + [(m, col(S.D, m)) for m in ("lead", "atyp") if m != a] + design(S, extra=MISS)
        r = fit(S, S.sub(rows, dims), rows, "surv", T, dims, report=["A"])
        if "A" not in r["_names"]:   # constant within class and year (class 9): own effect not identified
            return {"n": int(len(rows)), "n_has": int(np.nansum(F[a][rows])), "absorbed": True}
        c = r["coef"]["A"]
        return {"own": [c["b"], se_max(c)], "n": int(len(rows)), "n_has": int(np.nansum(F[a][rows]))}
    ok = ~np.isnan(F[a]) & ~np.isnan(F[b])
    rows = np.flatnonzero(ok)
    x, z = np.nan_to_num(F[a]), np.nan_to_num(F[b])
    nb = int(((x * z)[rows]).sum())
    n0 = int((((1 - x) * (1 - z))[rows]).sum())
    if nb < 100 or n0 < 100 or len(rows) < 1000:
        return {"n": int(len(rows)), "n_both": nb, "skip": True}
    # as in every estimate of the paper, lead and atypicality are held constant unless they are one of the pair
    T = ([("A", const_arr(x)), ("B", const_arr(z)), ("AB", const_arr(x * z))] + [(m, col(S.D, m)) for m in ("lead", "atyp") if m not in (a, b)]
         + design(S, extra=MISS))
    r = fit(S, S.sub(rows, dims), rows, "surv", T, dims, report=["A", "B", "AB"])
    kept = set(r["_names"])
    if "AB" not in kept:
        return {"n": int(len(rows)), "n_both": nb, "skip": True}
    c = r["coef"]["AB"]
    o = {"n": int(len(rows)), "n_both": nb, "n_neither": n0, "inter": [c["b"], se_max(c)], "p": p_of(c["b"], se_max(c))}
    if {"A", "B"} <= kept:   # both against neither is identified only when neither factor is constant within class and year
        j = lincomb(r, {"A": 1, "B": 1, "AB": 1})
        o.update(both=[j["b"], se_max(j)], A=[r["coef"]["A"]["b"], se_max(r["coef"]["A"])], B=[r["coef"]["B"]["b"], se_max(r["coef"]["B"])])
    return o


def matrix():
    dims = ["cell", "cfy", "ct2"]
    S = load("all")
    cut = cutpoints(S)
    F = {f: factor(S, f, cut) for f in FACS}
    M = {"labels": LABEL, "order": FACS, "cells": {}}
    pairs = [(a, b) for i, a in enumerate(FACS) for b in FACS[i:]]
    for k, (a, b) in enumerate(pairs):
        M["cells"][f"{a}|{b}"] = pair_fit(S, F, a, b, dims)
        if k % 25 == 0:
            log(f"  matrix {k}/{len(pairs)}")
            (RES / "paperB_inter_matrix.json").write_text(json.dumps(M, indent=1, default=float))
    P = {k: v["p"] for k, v in M["cells"].items() if "p" in v}
    h = rc.holm(P)
    for k, v in M["cells"].items():
        if k in h:
            v["holm"] = h[k]
    M["n_tests"] = len(P)
    keep = [k for k in P if h[k] < 0.05]
    log(f"  matrix: {len(P)} interactions, {len(keep)} pass Holm")
    del S, F
    gc.collect()
    for s in SUBS:
        S = load(s)
        F = {f: factor(S, f, cut) for f in FACS}
        for k in keep:
            a, b = k.split("|")
            M["cells"][k][s] = pair_fit(S, F, a, b, dims)
        del S, F
        gc.collect()
    for k in keep:
        v = M["cells"][k]
        v["holds"] = bool(all(not v[s].get("skip") and v[s]["p"] < 0.05 and v[s]["inter"][0] * v["inter"][0] > 0 for s in SUBS))
    M["holds"] = [k for k in keep if M["cells"][k]["holds"]]
    log(f"  matrix: {len(M['holds'])} meet the rule: {M['holds']}")
    (RES / "paperB_inter_matrix.json").write_text(json.dumps(M, indent=1, default=float))


def episodes():
    rows = []
    for c in [f"{i:03d}" for i in range(1, 46)]:
        m = pl.read_parquet(PROC / "theme_full" / f"mix_class{c}.parquet").filter(pl.col("fy").is_between(1990, 2026)).sort("fy")
        yrs, n = m["fy"].to_numpy(), m["n"].to_numpy().astype(float)
        for k in range(50):
            s = m[f"theta_{k}"].to_numpy()

            def wm(lo, hi):
                ok = (yrs >= lo) & (yrs <= hi) & (n > 0)
                return float((s[ok] * n[ok]).sum() / n[ok].sum()) if ok.any() else np.nan
            # peak years 2002-2013 (frame filings cover the early window); classes 42-45 from 2007, so that the five years
            # before lie after the January 2002 division of class 42 into 42-45
            for y in range(2007 if c in RECLASS else 2002, 2014):
                pre, post = wm(y - 5, y - 1), wm(y + 1, y + 5)
                rows.append((c, k, y, pre, post))
    E = pl.DataFrame(rows, schema={"cls": pl.Utf8, "theme": pl.Int64, "y": pl.Int64, "pre": pl.Float64, "post": pl.Float64}, orient="row")
    E = E.with_columns((pl.col("post") - pl.col("pre")).alias("gain"), (pl.col("post") / pl.col("pre")).alias("ratio"))
    best = E.filter(pl.col("ratio") >= 1.5).sort("gain", descending=True).unique(["cls", "theme"], keep="first", maintain_order=True)
    return best.sort("gain", descending=True)


def theme_words(lam=0.6):
    """Five most relevant words of each theme (relevance of Sievert and Shirley: lam log p(w|k) + (1-lam) log p(w|k)/p(w))."""
    import joblib
    m = joblib.load(PROC / "topic_model.joblib")
    inv = {i: w for w, i in m["vocabulary"].items()}
    comp = m["lda"].components_
    pwk = comp / comp.sum(1, keepdims=True)
    pw = comp.sum(0) / comp.sum()
    rel = lam * np.log(pwk) + (1 - lam) * np.log(pwk / pw)
    return {k: [inv[i] for i in np.argsort(rel[k])[::-1][:5]] for k in range(comp.shape[0])}


def themes():
    S = load("all")
    words = theme_words()
    best = episodes()
    cls, fy, th, y = S.D["cls_s"], S.D["fy"].astype(int), S.D["top_theme"], S.D["surv"]
    cy = pl.DataFrame({"cls": cls, "fy": fy, "y": y}).group_by("cls", "fy").agg(pl.col("y").mean().alias("m"))
    rel = y - pl.DataFrame({"cls": cls, "fy": fy}).join(cy, on=["cls", "fy"], how="left", maintain_order="left")["m"].to_numpy()
    out = []
    for e in best.iter_rows(named=True):
        if len(out) == 30:
            break
        m = (cls == e["cls"]) & (th == e["theme"]) & (fy >= e["y"] - 2) & (fy <= e["y"] + 5)
        early, late = m & (fy <= e["y"]), m & (fy > e["y"])
        if early.sum() < 50 or late.sum() < 50:
            continue
        d = rel[early].mean() - rel[late].mean()
        se = math.sqrt(rel[early].var() / max(early.sum(), 1) + rel[late].var() / max(late.sum(), 1))
        out.append({**e, "words": words[e["theme"]], "n": int(m.sum()), "n_early": int(early.sum()), "n_late": int(late.sum()),
                    "rel_all": float(rel[m].mean()), "rel_early": float(rel[early].mean()), "rel_late": float(rel[late].mean()),
                    "early_minus_late": [float(d), float(se)], "lead_mean": float(S.D["lead"][m].mean()),
                    "share_class9_or_gpt": float(((cls[m] == "009") | (S.D["gpt"][m] > 0)).mean())})
        log(f"  {e['cls']} {e['y']} {'/'.join(words[e['theme']][:3]):34s} {100 * e['pre']:.1f}%->{100 * e['post']:.1f}% n {m.sum():,} "
            f"rel {out[-1]['rel_all']:+.1f} early-late {d:+.1f} ({se:.1f})")
    R = {"episodes": out, "n_candidates": best.height,
         "all_top30": {"n": int(sum(o["n"] for o in out)), "rel": float(np.average([o["rel_all"] for o in out], weights=[o["n"] for o in out]))}}
    (RES / "paperB_crowded_themes.json").write_text(json.dumps(R, indent=1, default=float))
    return best


def excl():
    S = load("all")
    best = episodes().head(25)
    cls, fy, th = S.D["cls_s"], S.D["fy"].astype(int), S.D["top_theme"]
    top = np.zeros(S.n, dtype=bool)
    for e in best.iter_rows(named=True):
        top |= (cls == e["cls"]) & (th == e["theme"]) & (fy >= e["y"] - 2) & (fy <= e["y"] + 5)
    drops = {"none": np.zeros(S.n, dtype=bool), "25 most crowded theme episodes": top, "blockchain vocabulary": S.D["v_blockchain"] > 0,
             "filed 1998-2001": (fy >= 1998) & (fy <= 2001),
             "classes 42-45 filed before 2007": np.isin(cls, list(RECLASS)) & (fy < 2007), "class 9": S.D["class9"] > 0, "internet vocabulary": S.D["v_internet"] > 0,
             "general-purpose-technology vocabularies": S.D["gpt"] > 0, "class 9 and those vocabularies": (S.D["class9"] > 0) | (S.D["gpt"] > 0)}
    R = {}
    for tag, d in drops.items():
        rows = np.flatnonzero(~d)
        o, _ = two(S, rows, terms=AL(S) + design(S))
        e = {"n": int(len(rows)), "lead": [o["coef"]["lead"]["b"], o["coef"]["lead"]["se_2way_cell"]],
             "atyp": [o["coef"]["atyp"]["b"], o["coef"]["atyp"]["se_2way_cell"]]}
        for f, eff in (("crowd", "lead"), ("patents", "atyp"), ("debut", "atyp"), ("volatility", "atyp")):
            mu = float(S.D[f][rows].astype(np.float64).mean())
            hi, lo = (1.0, -1.0) if f in ("crowd", "volatility") else (1 - mu, -mu)
            dm = "2way_ct2" if f == "crowd" else "2way_cfy" if f == "volatility" else "2way_cell"
            r = fit(S, S.sub(rows, rr.MAIN_DIMS), rows, "surv", rr.terms_paperB(S, rows, [f]), rr.MAIN_DIMS)
            c = r["coef"][f"{f}:{eff}"]
            w, o_ = lincomb(r, {eff: 1, f"{f}:{eff}": hi}), lincomb(r, {eff: 1, f"{f}:{eff}": lo})
            e[f"{f}:{eff}"] = {"with": w["b"], "without": o_["b"], "diff": [(hi - lo) * c["b"], (hi - lo) * c["se_" + dm]]}
            del r
            gc.collect()
        R[tag] = e
        log(f"  drop {tag:40s} n {len(rows):>9,} lead {e['lead'][0]:+.2f} atyp {e['atyp'][0]:+.2f} | growth x lead {e['crowd:lead']['diff'][0]:+.2f} "
            f"patents x atyp {e['patents:atyp']['diff'][0]:+.2f} debut x atyp {e['debut:atyp']['diff'][0]:+.2f} volatility x atyp {e['volatility:atyp']['diff'][0]:+.2f}")
    (RES / "paperB_exclusions.json").write_text(json.dumps(R, indent=1, default=float))


if __name__ == "__main__":
    for st in (sys.argv[1] if len(sys.argv) > 1 else "prep,tables,themes,excl,matrix").split(","):
        log(f"== {st}")
        {"prep": prep, "tables": tables, "matrix": matrix, "themes": themes, "excl": excl, "growth5": growth5, "growth_cells": growth_cells, "placebo": placebo}[st]()
        gc.collect()
