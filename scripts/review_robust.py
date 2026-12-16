"""Paper B review (October 31, 2026): do the published estimates hold up to
multi-class applications, to clustering at the level of group regressors, and to
a holdout of the heterogeneity claims?

Inputs
  data/processed/review_robust_frame.parquet (built by `frame` from
    combined_model.frame(), review_frame.parquet, battery_frame.parquet and the
    status codes in tm_class*.parquet), paper/results/combined_model.json (class
    groups), data/processed/segment_scores.parquet (segment scores),
    tm_class032/034.parquet (goods text for the beer and tobacco splits).
Outputs
  data/processed/review_robust_parts/<sample>_<version>_<block>.json, read by
  review_robust_report.py.

Steps (python scripts/review_robust.py <step> [--sample S] [--version V] [--blocks ...])
  frame   build the cached frame
  models  run the model blocks on one sample and version
    samples : all, single (single-class registrations), p1 (registered
              2002-2010), p2 (2011-2018), hA / hB (owner-hash halves: hA is the
              half combined_model.py used to form the class groups, hB the other)
    versions: pub (the published specification), ncls (plus log number of
              classes and dummies for 2, 3 and 4+ classes)
    blocks  :
      paperB   paperB_models.py: (1) atypicality, lead, interaction; (2) the 17
               significant factors; (3) all 24 factors with x atypicality and
               x lead; each factor alone; renewal for column (1)
      accrue   where_it_accrues.py: counsel / platform / GPT moderators at the
               proof and at renewal; by registration period (and a pooled,
               fully interacted model for period contrasts); by composite class
               group (and a pooled model of group contrasts clustered by class,
               wild cluster bootstrap over the 45 classes); by class, at the
               proof and at renewal (wild cluster bootstrap over the class's
               registration-year cells)
      pace     pace_quadrants_trend.py: lead effect by quadrant of theme-mix
               turnover and filing-volume growth, filing-year trend held;
               contrasts against calm class-years, also clustered by class with
               a wild cluster bootstrap
      h15      hypothesis_battery.py H15: excess survival of filings using a
               curated vocabulary in its arrival year or the next, 2-5 years
               in, 6+ years in; contrasts
      seg      teece_segment_scores.py: per-segment lead effects and adjusted
               survival, then the WLS of segment outcomes on standardized scores
               (HC1, plus a wild bootstrap over the 60 segments); and the same
               relations at the registration level (score and lead x score),
               clustered by owner, by segment and two-way, with a wild cluster
               bootstrap over segments
      bt       beer_tobacco.py: class 34 by period and by product, class 32 by
               product
      acq      collect.tex's acquisition contrast (leading against lagging fifth of
               first registrations) on an approximate frame: acquisition_rung.py
               cannot be rerun within the memory limit (see block_acq)
Specification common to all blocks: linear probability models of passing the
five-year proof (points), class x registration-year fixed effects, the
controls of the script reproduced, owner-clustered SEs as published, plus
SEs clustered by class x registration year (cell), class x filing year (cfy),
class x primary theme x two-year bin of filing year (ct2), class x primary
theme (ct), class (cls) or segment (seg), and two-way by owner and each.
"""
from __future__ import annotations

import argparse
import functools
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_robust_common as rc  # noqa: E402
from review_robust_common import (CTRL_B, CTRL_W, DESIGN, FACTORS, MISSING, NCLS, PROC, RES,  # noqa: E402
                                  MultiwayOLS, lincomb, log, slim)

DIMS_ALL = {"cell": "g_cell", "cfy": "g_cfy", "ct2": "g_ct2", "ct": "g_ct", "cls": "g_cls", "seg": "g_seg"}
MAIN_DIMS = ["cell", "cfy", "ct2", "ct"]
SIG17 = json.loads((RES / "paperB_models.json").read_text())["significant_factors"]
GROUPS = json.loads(rc.CLASS_GROUPS_FILE.read_text())["class_groups"]
GKEY = {"classes where leading costs most": "most", "middle classes": "middle",
        "classes where leading costs least": "least"}
PERIODS = [(2002, 2007), (2008, 2012), (2013, 2018)]
QUADS = ["calm", "technology leads", "market leads", "rough"]
H15_LEVELS = ["pioneer (arrival year or next)", "early follower (2-5 years in)", "later (6+ years in)"]
# factors whose "with / without" effects the text quotes (main.tex, sections 5 and 6)
LC_ATYP = ["patents", "site", "gpt", "has_hub", "china", "platform", "debut", "counsel"]
LC_LEAD = ["counsel", "platform", "gpt", "patents"]
LC_SD = ["mkt_pace", "colocation"]


# ------------------------------------------------------------------ design terms
def col(D, c, mu=0.0):
    a = D[c]
    return lambda r: a[r].astype(np.float64) - mu


def prod(*fs):
    return lambda r: functools.reduce(np.multiply, [f(r) for f in fs])


def const_arr(v):
    v = np.asarray(v, dtype=np.float64)
    return lambda r: v[r]


class Sample:
    """Numpy columns of the frame for one sample, plus a full-sample model with all dims."""

    COLS = (["surv", "renew", "atyp", "lead", "fy", "g_owner", "tp_raw", "mp_raw", "yrs_since_arrival",
             "anyvocab", "dom_us", "dom_cn", "serial_number"]
            + FACTORS + DESIGN + MISSING + NCLS + list(DIMS_ALL.values()))

    def __init__(self, sample: str, version: str):
        self.sample, self.version = sample, version
        t0 = time.time()
        df = rc.load(self.COLS, "single" if sample == "single" else sample)
        self.serial = df["serial_number"]
        df = df.drop("serial_number")
        self.D = {}
        for c in df.columns:
            s = df[c]
            if s.dtype == pl.Boolean:
                s = s.cast(pl.Float32)
            self.D[c] = s.to_numpy()
        del df
        gc.collect()
        self.n = len(self.D["surv"])
        self.extra = NCLS if version == "ncls" else []
        log(f"[sample] {sample}/{version}: {self.n:,} rows in {time.time() - t0:.0f} s; peak {rc.peak_gb():.2f} GB")
        self._model = None

    def model(self):
        if self._model is None:
            self._model = MultiwayOLS(self.D["g_cell"], self.D["g_owner"],
                                      {k: self.D[v] for k, v in DIMS_ALL.items()}, chunk=100_000)
        return self._model

    def sub(self, rows: np.ndarray, dims: list[str], fe: str = "g_cell", chunk: int = 100_000) -> MultiwayOLS:
        return MultiwayOLS(self.D[fe][rows], self.D["g_owner"][rows],
                           {k: self.D[DIMS_ALL[k]][rows] for k in dims}, chunk=chunk)


def fit(S: Sample, model: MultiwayOLS, rows, y: str, terms, use, wcr=None, report=None):
    rr = np.arange(S.n) if rows is None else rows
    fns = [t[1] for t in terms]
    names = [t[0] for t in terms]
    yv = S.D[y][rr].astype(np.float64)

    def build(ix):
        r = rr[ix]
        return np.column_stack([f(r) for f in fns])

    if report is None:
        skip = set(DESIGN + MISSING + NCLS + CTRL_W + CTRL_B)
        report = [nm for nm in names if nm not in skip or nm in ("counsel", "itu", "foreign", "china")]
    t0 = time.time()
    res = model.fit(yv, build, names, wcr=wcr, report=report, use=use)
    res["_secs"] = time.time() - t0
    return res


def mean_of(S, c, rows):
    v = S.D[c] if rows is None else S.D[c][rows]
    return float(v.astype(np.float64).mean())


# ------------------------------------------------------------------ paperB_models.py
def terms_paperB(S, rows, facs):
    D = S.D
    A_, L_ = col(D, "atyp"), col(D, "lead")
    T = [("atyp", A_), ("lead", L_), ("atyp:lead", prod(A_, L_))]
    for f in facs:
        F = col(D, f, mean_of(S, f, rows))
        T += [(f, F), (f"{f}:atyp", prod(F, A_)), (f"{f}:lead", prod(F, L_))]
    T += [(c, col(D, c)) for c in DESIGN + MISSING + S.extra]
    return T


def block_paperB(S: Sample, light: bool) -> dict:
    out = {}
    m = S.model()
    specs = [("restricted", []), ("full", FACTORS)] + ([] if light else [("significant", SIG17)])
    for tag, facs in specs:
        if tag == "full" and not light:
            # class-year regressors are built from overlapping five-year windows: also cluster by class
            r = fit(S, m, None, "surv", terms_paperB(S, None, facs), MAIN_DIMS + ["cls"],
                    wcr={"cls": ["mkt_pace:atyp", "mkt_pace:lead", "tech_pace:atyp", "tech_pace:lead"]})
        else:
            r = fit(S, m, None, "surv", terms_paperB(S, None, facs), MAIN_DIMS)
        means = {f: mean_of(S, f, None) for f in facs}
        out[tag] = slim(r)
        out[tag]["means"] = means
        lc = {}
        for f in [x for x in LC_ATYP if x in facs]:
            lc[f"atyp | {f}"] = lincomb(r, {"atyp": 1, f"{f}:atyp": 1 - means[f]})
            lc[f"atyp | no {f}"] = lincomb(r, {"atyp": 1, f"{f}:atyp": -means[f]})
        for f in [x for x in LC_LEAD if x in facs]:
            lc[f"lead | {f}"] = lincomb(r, {"lead": 1, f"{f}:lead": 1 - means[f]})
            lc[f"lead | no {f}"] = lincomb(r, {"lead": 1, f"{f}:lead": -means[f]})
        for f in [x for x in LC_SD if x in facs]:
            lc[f"atyp | {f} -1 SD"] = lincomb(r, {"atyp": 1, f"{f}:atyp": -1.0})
            lc[f"atyp | {f} +1 SD"] = lincomb(r, {"atyp": 1, f"{f}:atyp": 1.0})
        out[tag]["lincombs"] = lc
        log(f"  paperB {tag}: atyp {r['coef']['atyp']['b']:+.3f} ({r['coef']['atyp']['se_owner']:.3f}) "
            f"lead {r['coef']['lead']['b']:+.3f} ({r['coef']['lead']['se_owner']:.3f}) [{r['_secs']:.0f} s]")
        del r
        gc.collect()
    if not light:
        alone = {}
        for f in FACTORS:
            r = fit(S, m, None, "surv", terms_paperB(S, None, [f]), MAIN_DIMS)
            alone[f] = slim(r)
            alone[f]["mean"] = mean_of(S, f, None)
        out["alone"] = alone
        log("  paperB alone done")
    rows = np.flatnonzero((S.D["surv"] == 100) & (S.D["reg_year"] >= 2002) & (S.D["reg_year"] <= 2013)
                          & np.isfinite(S.D["renew"]))
    mr = S.sub(rows, MAIN_DIMS)
    r = fit(S, mr, rows, "renew", terms_paperB(S, rows, []), MAIN_DIMS)
    out["renewal_restricted"] = slim(r)
    log(f"  paperB renewal: atyp {r['coef']['atyp']['b']:+.3f} lead {r['coef']['lead']['b']:+.3f} "
        f"atyp:lead {r['coef']['atyp:lead']['b']:+.3f} n={r['_info']['n']:,}")
    return out


# ------------------------------------------------------------------ where_it_accrues.py
def terms_w(S, rows, extra: list[tuple[str, callable]] | None = None, ctrl=None):
    D = S.D
    T = [("lead", col(D, "lead")), ("atyp", col(D, "atyp"))] + list(extra or [])
    have = {t[0] for t in T}
    T += [(c, col(D, c)) for c in (ctrl or CTRL_W) + S.extra if c not in have]
    return T


def renewal_rows(S, base=None):
    ok = (S.D["surv"] == 100) & (S.D["reg_year"] >= 2002) & (S.D["reg_year"] <= 2013) & np.isfinite(S.D["renew"])
    if base is not None:
        ok &= base
    return np.flatnonzero(ok)


def block_accrue(S: Sample, light: bool) -> dict:
    D = S.D
    out = {}
    m = S.model()
    rrows = renewal_rows(S)
    mr = S.sub(rrows, ["cell", "cls"])
    # moderators at both stages
    mods = {}
    for mname in ("counsel", "platform", "gpt"):
        res = {}
        for tag, model, rows, y in (("proof", m, None, "surv"), ("renewal", mr, rrows, "renew")):
            V = col(D, mname, mean_of(S, mname, rows))
            extra = [(mname, V), (f"{mname}:lead", prod(V, col(D, "lead"))), (f"{mname}:atyp", prod(V, col(D, "atyp")))]
            r = fit(S, model, rows, y, terms_w(S, rows, extra), ["cell"])
            res[tag] = slim(r)
            res[tag]["mean"] = mean_of(S, mname, rows)
        mods[mname] = res
        log(f"  accrue moderator {mname}: proof x lead {res['proof']['coef'][mname + ':lead']['b']:+.2f}, "
            f"renewal x lead {res['renewal']['coef'][mname + ':lead']['b']:+.2f}")
    out["moderators"] = mods
    # periods: separate fits (published) and a fully interacted pooled model for contrasts
    if S.sample not in ("p1", "p2"):
        per = {}
        P = [((D["reg_year"] >= lo) & (D["reg_year"] <= hi)).astype(np.float64) for lo, hi in PERIODS]
        for (lo, hi), p in zip(PERIODS, P):
            rows = np.flatnonzero(p > 0)
            r = fit(S, S.sub(rows, ["cell"]), rows, "surv", terms_w(S, rows), ["cell"])
            per[f"{lo}-{hi}"] = slim(r)
        T = []
        base = terms_w(S, None)
        for i, p in enumerate(P):
            pf = const_arr(p)
            T += [(f"{nm}@P{i}", prod(f, pf)) for nm, f in base]
        rep = [f"{v}@P{i}" for i in range(3) for v in ("lead", "atyp")]
        r = fit(S, m, None, "surv", T, ["cell", "cls"], report=rep)
        pooled = slim(r)
        pooled["contrasts"] = {
            "lead 2008-12 minus 2002-07": lincomb(r, {"lead@P1": 1, "lead@P0": -1}),
            "lead 2013-18 minus 2002-07": lincomb(r, {"lead@P2": 1, "lead@P0": -1}),
            "lead 2008-18 minus 2002-07": lincomb(r, {"lead@P1": 0.5, "lead@P2": 0.5, "lead@P0": -1})}
        per["pooled"] = pooled
        out["by_period"] = per
        log("  accrue periods: " + ", ".join(f"{k} {v['coef']['lead']['b']:+.2f}" for k, v in per.items()
                                             if k != "pooled"))
        del P
    # class groups: separate fits (published) and pooled contrasts
    cls = D["g_cls"]
    gid = {GKEY[g]: np.isin(cls, [int(c) for c in members]) for g, members in GROUPS.items()}
    bg = {}
    for g, mask in gid.items():
        rows = np.flatnonzero(mask)
        r1 = fit(S, S.sub(rows, ["cell"]), rows, "surv", terms_w(S, rows), ["cell"])
        rr2 = renewal_rows(S, mask)
        r2 = fit(S, S.sub(rr2, ["cell"]), rr2, "renew", terms_w(S, rr2), ["cell"])
        bg[g] = {"proof": slim(r1), "renewal": slim(r2)}
    for tag, model, rows, y in (("proof", m, None, "surv"), ("renewal", mr, rrows, "renew")):
        rr = np.arange(S.n) if rows is None else rows
        base = terms_w(S, rows)
        T = list(base)
        for g in ("most", "least"):
            gf = const_arr(gid[g].astype(np.float64))
            T += [(f"{nm}@{g}", prod(f, gf)) for nm, f in base]
        rep = ["lead", "atyp", "lead@most", "lead@least", "atyp@most", "atyp@least"]
        r = fit(S, model, rows, y, T, ["cell", "cls"], report=rep,
                wcr={"cls": ["lead@most", "lead@least", "atyp@most", "atyp@least"]})
        bg[f"pooled_{tag}"] = slim(r)
        log(f"  accrue class groups {tag}: atyp least-middle {r['coef']['atyp@least']['b']:+.2f} "
            f"(owner {r['coef']['atyp@least']['se_owner']:.2f}, class {r['coef']['atyp@least']['se_cls']:.2f}, "
            f"wcr p {r['coef']['atyp@least'].get('p_wcr_cls')})")
        del rr
    out["by_group"] = bg
    # by class
    byc = {}
    for c in range(1, 46):
        mask = cls == c
        rows = np.flatnonzero(mask)
        res = {}
        for tag, rws, y in (("proof", rows, "surv"), ("renewal", renewal_rows(S, mask), "renew")):
            if len(rws) < 2000:
                res[tag] = {"n": int(len(rws))}
                continue
            r = fit(S, S.sub(rws, ["cell"], chunk=50_000), rws, y, terms_w(S, rws), ["cell"],
                    wcr={"cell": ["lead", "atyp"]})
            res[tag] = slim(r)
        byc[f"{c:03d}"] = res
    out["by_class"] = byc
    log("  accrue by class done")
    return out


# ------------------------------------------------------------------ pace_quadrants_trend.py
def block_pace(S: Sample, light: bool, med: dict) -> dict:
    D = S.D
    ok = np.isfinite(D["tp_raw"]) & np.isfinite(D["mp_raw"])
    rows = np.flatnonzero(ok)
    tp, mp = D["tp_raw"][rows], D["mp_raw"][rows]
    q = np.where((tp < med["tp"]) & (mp < med["mp"]), 0,
                 np.where((tp >= med["tp"]) & (mp < med["mp"]), 1,
                          np.where((tp < med["tp"]) & (mp >= med["mp"]), 2, 3)))
    qd = np.zeros((S.n, 4), dtype=np.float32)
    qd[rows, q] = 1.0
    model = S.sub(rows, ["cell", "cfy", "cls"])
    out = {"medians": med, "shares": {QUADS[i]: float((q == i).mean()) for i in range(4)}}
    L_ = col(D, "lead")
    for tag, trend in (("no trend", False), ("with trend", True)):
        T = []
        for i in (1, 2, 3):
            mu = float(qd[rows, i].mean())
            T.append((f"qd{i}", const_arr(qd[:, i] - mu)))
        if trend:
            Tr = col(D, "trend", mean_of(S, "trend", rows))
            T += [("trend", Tr), ("trend:lead", prod(Tr, L_))]
        T += [(c, col(D, c)) for c in DESIGN + MISSING + S.extra]
        # reparametrized: lead (calm slope) and lead x quadrant (contrast against calm)
        T += [("lead", L_)] + [(f"lead:{QUADS[i]}", prod(L_, const_arr(qd[:, i]))) for i in (1, 2, 3)]
        rep = ["lead"] + [f"lead:{QUADS[i]}" for i in (1, 2, 3)]
        r = fit(S, model, rows, "surv", T, ["cell", "cfy", "cls"], report=rep,
                wcr={"cls": [f"lead:{QUADS[i]}" for i in (1, 2, 3)]})
        o = slim(r)
        o["slopes"] = {"calm": lincomb(r, {"lead": 1})}
        for i in (1, 2, 3):
            o["slopes"][QUADS[i]] = lincomb(r, {"lead": 1, f"lead:{QUADS[i]}": 1})
        o["contrasts"] = {"market leads minus technology leads":
                          lincomb(r, {"lead:market leads": 1, "lead:technology leads": -1})}
        out[tag] = o
        log(f"  pace {tag}: " + ", ".join(f"{k} {v['b']:+.2f}" for k, v in o["slopes"].items()))
    del qd
    return out


# ------------------------------------------------------------------ hypothesis_battery.py H15
def block_h15(S: Sample, light: bool) -> dict:
    D = S.D
    ysa = D["yrs_since_arrival"].astype(np.float64)
    av = D["anyvocab"] > 0
    lv = [av & (ysa <= 1), av & (ysa > 1) & (ysa <= 5), av & (ysa > 5)]
    T = [(f"c_{i}", const_arr(x.astype(np.float64))) for i, x in enumerate(lv)]
    T += [(c, col(D, c)) for c in CTRL_B + S.extra]
    r = fit(S, S.model(), None, "surv", T, ["cell", "cfy", "ct"], report=["c_0", "c_1", "c_2"])
    o = slim(r)
    o["n_levels"] = {H15_LEVELS[i]: int(x.sum()) for i, x in enumerate(lv)}
    o["contrasts"] = {"pioneer minus early follower": lincomb(r, {"c_0": 1, "c_1": -1}),
                      "early follower minus later": lincomb(r, {"c_1": 1, "c_2": -1})}
    log(f"  h15: " + ", ".join(f"{H15_LEVELS[i][:8]} {-r['coef'][f'c_{i}']['b']:+.2f}" for i in range(3))
        + f"; pioneer-follower t={o['contrasts']['pioneer minus early follower']['b'] / o['contrasts']['pioneer minus early follower']['se_owner']:.2f}")
    return o


# ------------------------------------------------------------------ teece_segment_scores.py
SEG_SURV = ["entry_debut", "entry_owner_growth", "rivalry_owners", "rivalry_hhi", "substitutes",
            "substitutes_nn3_dist", "buyer_power", "platform_power"]
SEG_LEAD = ["no_counsel_share", "no_patent_share", "entry_debut", "incumbent_share", "regulated_share",
            "hhi_in_use", "hhi_in_use_trend", "est_gap"]


def wls_hc1_wild(y, z, w, B=999, seed=7):
    """WLS of y on [1, z] with HC1 SEs and a wild restricted bootstrap (Webb, each
    observation its own cluster) for the slope."""
    ok = np.isfinite(y) & np.isfinite(z) & np.isfinite(w)
    y, z, w = y[ok], z[ok], w[ok]
    sw = np.sqrt(w)
    X = np.column_stack([sw, sw * z])
    yw = sw * y
    n, k = X.shape
    A = np.linalg.inv(X.T @ X)
    b = A @ (X.T @ yw)
    e = yw - X @ b
    V = (n / (n - k)) * A @ (X.T * e ** 2) @ X @ A
    t = b[1] / math.sqrt(V[1, 1])
    b0 = (sw @ yw) / (sw @ sw)
    et = yw - sw * b0
    rng = np.random.default_rng(seed)
    W = rc.webb(n, B, rng)
    ys = (sw * b0)[:, None] + et[:, None] * W
    bs = A @ (X.T @ ys)
    es = ys - X @ bs
    ts = np.empty(B)
    for j in range(B):
        Vj = (n / (n - k)) * A @ (X.T * es[:, j] ** 2) @ X @ A
        ts[j] = bs[1, j] / math.sqrt(Vj[1, 1])
    return {"b": float(b[1]), "se_hc1": float(math.sqrt(V[1, 1])), "p_hc1": rc.pnorm2(t),
            "p_wild": float((np.abs(ts) >= abs(t) * (1 - 1e-9)).mean()), "n": int(n)}


def block_seg(S: Sample, light: bool) -> dict:
    D = S.D
    T = pl.read_parquet(PROC / "segment_scores.parquet").sort("seg")
    segs = T["seg"].to_numpy()
    zsc = {}
    for c in set(SEG_SURV + SEG_LEAD):
        v = T[c].to_numpy().astype(float)
        zsc[c] = (v - np.nanmean(v)) / np.nanstd(v)
    seg = D["g_seg"]
    # cell-adjusted survival (published: surv - cell mean + frame mean); for ncls, survival net of
    # the class-count controls within cells
    cellc = D["g_cell"]
    y = D["surv"].astype(np.float64)
    C = int(cellc.max()) + 1
    cnt = np.maximum(np.bincount(cellc, minlength=C), 1)
    if S.extra:
        Xn = np.column_stack([D[c].astype(np.float64) for c in S.extra])
        Xd = Xn - (np.stack([np.bincount(cellc, weights=Xn[:, j], minlength=C) for j in range(Xn.shape[1])], 1)
                   / cnt[:, None])[cellc]
        yd0 = y - (np.bincount(cellc, weights=y, minlength=C) / cnt)[cellc]
        bn = np.linalg.lstsq(Xd, yd0, rcond=None)[0]
        y = y - Xn @ bn
        del Xn, Xd, yd0
    adj = y - (np.bincount(cellc, weights=y, minlength=C) / cnt)[cellc] + float(D["surv"].mean())
    rows_out = []
    for s in segs:
        rows = np.flatnonzero(seg == s)
        if len(rows) < 500:
            rows_out.append({"seg": int(s), "n": int(len(rows)), "surv_adj": float("nan"), "surv_adj_se": float("nan"),
                             "lead_b": float("nan"), "lead_se": float("nan")})
            continue
        a = adj[rows]
        e = a - a.mean()
        og = D["g_owner"][rows]
        _, inv = np.unique(og, return_inverse=True)
        se_m = float(math.sqrt((np.bincount(inv, weights=e) ** 2).sum()) / len(rows))
        r = fit(S, S.sub(rows, [], chunk=50_000), rows, "surv",
                [("lead", col(D, "lead"))] + [(c, col(D, c)) for c in CTRL_B + S.extra], [], report=["lead"])
        rows_out.append({"seg": int(s), "n": int(len(rows)), "surv_adj": float(a.mean()), "surv_adj_se": se_m,
                         "lead_b": r["coef"]["lead"]["b"], "lead_se": r["coef"]["lead"]["se_owner"]})
    O = {r["seg"]: r for r in rows_out}
    y_s = np.array([O[s]["surv_adj"] for s in segs])
    w_s = 1 / np.array([O[s]["surv_adj_se"] for s in segs]) ** 2
    y_l = np.array([O[s]["lead_b"] for s in segs])
    w_l = 1 / np.array([O[s]["lead_se"] for s in segs]) ** 2
    val = {"surv_on_force": {c: wls_hc1_wild(y_s, zsc[c], w_s) for c in SEG_SURV},
           "lead_on_teece": {c: wls_hc1_wild(y_l, zsc[c], w_l) for c in SEG_LEAD}}
    out = {"segments": rows_out, "wls": val}
    log("  seg wls: " + ", ".join(f"lead~{c} {v['b']:+.2f} ({v['se_hc1']:.2f}) wild p {v['p_wild']:.3f}"
                                  for c, v in val["lead_on_teece"].items() if c in ("entry_debut", "incumbent_share")))
    if light:
        return out
    # registration level: segment score and lead x score, with lead, controls and cell FE
    m = S.model()
    reg = {}
    pos = {int(s): i for i, s in enumerate(segs)}
    sidx = np.array([pos[int(s)] for s in np.unique(seg)])
    lookup = np.full(int(seg.max()) + 1, -1, dtype=np.int64)
    lookup[np.unique(seg)] = sidx
    for c in ("entry_debut", "incumbent_share", "platform_power", "entry_owner_growth", "no_counsel_share"):
        zz = zsc[c][lookup[seg]]
        if not np.isfinite(zz).all():
            continue
        Zf = const_arr(zz)
        L_ = col(D, "lead")
        Tm = [("lead", L_), ("score", Zf), ("lead:score", prod(L_, Zf))] + [(k, col(D, k)) for k in CTRL_B + S.extra]
        r = fit(S, m, None, "surv", Tm, ["cell", "seg"], report=["lead", "score", "lead:score"],
                wcr={"seg": ["score", "lead:score"]})
        reg[c] = slim(r)
        log(f"  seg reg {c}: score {r['coef']['score']['b']:+.2f} (owner {r['coef']['score']['se_owner']:.2f}, "
            f"seg {r['coef']['score']['se_seg']:.2f}, wcr {r['coef']['score'].get('p_wcr_seg')}); lead:score "
            f"{r['coef']['lead:score']['b']:+.2f} (owner {r['coef']['lead:score']['se_owner']:.2f}, seg "
            f"{r['coef']['lead:score']['se_seg']:.2f}, wcr {r['coef']['lead:score'].get('p_wcr_seg')})")
    out["registration_level"] = reg
    return out


# ------------------------------------------------------------------ beer_tobacco.py
BT_SPLITS = {
    "032": {"beer": r"\bbeers?\b|\bales?\b|\blagers?\b|stouts?\b|\bipa\b",
            "energy / sports drinks": r"energy drink|sports drink|isotonic",
            "water / seltzer": r"\bwaters?\b|seltzer|sparkling",
            "juice / soft drinks": r"juice|soft drink|soda|carbonated"},
    "034": {"e-cigarettes / vaping": r"electronic cigarette|e-cigarette|vapor|vaping|\bvape|e-liquid|liquid nicotine",
            "cigars": r"\bcigars?\b", "cigarettes": r"\bcigarettes?\b", "hookah / shisha": r"hookah|shisha|molasses tobacco"},
}


def block_bt(S: Sample, light: bool) -> dict:
    D = S.D
    out = {}
    for c, splits in BT_SPLITS.items():
        rows = np.flatnonzero(D["g_cls"] == int(c))
        ser = S.serial.gather(rows)
        gs = (pl.read_parquet(PROC / f"tm_class{c}.parquet", columns=["serial_number", "goods_services"])
              .unique("serial_number"))
        f = pl.DataFrame({"serial_number": ser}).join(gs, on="serial_number", how="left",
                                                      maintain_order="left").with_columns(
            pl.col("goods_services").fill_null("").str.to_lowercase().alias("gs"))
        if f.height != len(rows) or not (f["serial_number"] == ser).all():
            raise SystemExit("[bt] goods text not aligned")
        flags = {k: f["gs"].str.contains(p).cast(pl.Float64).to_numpy() for k, p in splits.items()}
        del gs, f
        res = {}
        L_ = col(D, "lead")
        # products, with each product's lead effect (lead + (1 - share) x product:lead)
        T = [("lead", L_)]
        shares = {}
        for k, v in flags.items():
            full = np.zeros(S.n)
            full[rows] = v
            mu = float(v.mean())
            shares[k] = mu
            V = const_arr(full - mu)
            T += [(k, V), (f"{k}:lead", prod(V, L_))]
        T += [(cc, col(D, cc)) for cc in CTRL_B + S.extra]
        mod = S.sub(rows, ["cell"], chunk=50_000)
        rep = ["lead"] + [x for k in flags for x in (k, f"{k}:lead")]
        r = fit(S, mod, rows, "surv", T, ["cell"], report=rep, wcr={"cell": rep})
        o = slim(r)
        o["shares"] = shares
        o["lead_with"] = {k: lincomb(r, {"lead": 1, f"{k}:lead": 1 - shares[k]}) for k in flags}
        res["by_product"] = o
        # by period, and the latest period against the two earlier ones (cells nest in periods)
        per = {}
        P = [((D["reg_year"][rows] >= lo) & (D["reg_year"][rows] <= hi)) for lo, hi in PERIODS]
        for (lo, hi), p in zip(PERIODS, P):
            rr = rows[p]
            if len(rr) < 500:
                continue
            rp = fit(S, S.sub(rr, ["cell"], chunk=50_000), rr, "surv",
                     [("lead", L_)] + [(cc, col(D, cc)) for cc in CTRL_B + S.extra], ["cell"], report=["lead"],
                     wcr={"cell": ["lead"]})
            per[f"{lo}-{hi}"] = slim(rp)
        late = np.zeros(S.n)
        late[rows[P[2]]] = 1.0
        Lf = const_arr(late)
        base = [("lead", L_)] + [(cc, col(D, cc)) for cc in CTRL_B + S.extra]
        Tp = list(base) + [(f"{nm}@late", prod(fn, Lf)) for nm, fn in base]
        rp = fit(S, mod, rows, "surv", Tp, ["cell"], report=["lead", "lead@late"], wcr={"cell": ["lead@late"]})
        per["late_minus_earlier"] = slim(rp)
        res["by_period"] = per
        out[c] = res
        log(f"  bt {c}: lead {r['coef']['lead']['b']:+.2f}; " + ", ".join(
            f"{k} surv {r['coef'][k]['b']:+.1f} lead_with {o['lead_with'][k]['b']:+.1f}" for k in flags))
    return out


# ------------------------------------------------------------------ acquisitions (approximation)
def block_acq(S: Sample, light: bool) -> dict:
    """collect.tex's acquisition contrast on an approximate frame. acquisition_rung.py builds its own
    debut frame (raw owner names, first registered scored filing 2009-2018, any registration year) and
    cannot be rerun inside the memory limit; here: each owner's earliest registration in the paper's
    frame filed 2009-2018, the frame's acquisition flags (teece_acquired.parquet, the same transfer
    rules applied to every frame registration), fifths of the lead percentile within class x
    registration year. Versions computed together: all debut rows, single-class debut rows, class-count
    controls."""
    if S.sample != "all" or S.version != "pub":
        return {"skipped": "computed in the all/pub run only"}
    D = S.D
    acq = pl.read_parquet(PROC / "teece_acquired.parquet", columns=["serial_number", "acquired", "acq_established"])
    f = pl.DataFrame({"serial_number": S.serial}).join(acq, on="serial_number", how="left", maintain_order="left")
    if not (f["serial_number"] == S.serial).all():
        raise SystemExit("[acq] flags not aligned")
    ys = {"acquired": 100.0 * f["acquired"].fill_null(False).cast(pl.Float64).to_numpy(),
          "acq_established": 100.0 * f["acq_established"].fill_null(False).cast(pl.Float64).to_numpy()}
    ser = S.serial.cast(pl.Int64, strict=False).fill_null(0).to_numpy()
    del f, acq
    o = np.lexsort((ser, D["fy"], D["g_owner"]))
    go = D["g_owner"][o]
    first = o[np.r_[True, go[1:] != go[:-1]]]
    first = first[(D["fy"][first] >= 2009) & (D["fy"][first] <= 2018)]
    q5 = np.clip(np.floor((D["lead"].astype(np.float64) + 0.5) * 5), 0, 4)
    out = {"n_debut": int(len(first))}
    for tag, rows, extra in (("pub", first, []), ("single", first[D["n_cls"][first] == 1], []),
                             ("ncls", first, NCLS)):
        res = {"n": int(len(rows))}
        q = q5[rows]
        for yk, y in ys.items():
            r1, r5 = y[rows][q == 0], y[rows][q == 4]
            p1_, p5_ = r1.mean() / 100, r5.mean() / 100
            se = math.sqrt(p1_ * (1 - p1_) / len(r1) + p5_ * (1 - p5_) / len(r5))
            res[yk] = {"rate_lagging_fifth": float(p1_), "rate_leading_fifth": float(p5_),
                       "diff_pp": float(100 * (p5_ - p1_)), "t_two_proportion": float((p5_ - p1_) / se)}
            T = [(f"q{k + 1}", const_arr((q5 == k).astype(np.float64))) for k in (1, 2, 3, 4)]
            T += [(c, col(D, c)) for c in extra]
            S.D[f"_y_{yk}"] = y
            r = fit(S, S.sub(rows, ["cell"], chunk=200_000), rows, f"_y_{yk}", T, ["cell"], report=["q5"])
            res[yk]["regression_q5_vs_q1"] = r["coef"]["q5"]
            del S.D[f"_y_{yk}"]
        out[tag] = res
        log(f"  acq {tag}: n={len(rows):,} acquired Q5-Q1 {res['acquired']['diff_pp']:+.3f} "
            f"(t {res['acquired']['t_two_proportion']:.1f}); established {res['acq_established']['diff_pp']:+.3f} "
            f"(t {res['acq_established']['t_two_proportion']:.1f})")
    return out


# ------------------------------------------------------------------ main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["frame", "models"])
    ap.add_argument("--sample", default="all")
    ap.add_argument("--version", default="pub", choices=["pub", "ncls"])
    ap.add_argument("--blocks", nargs="*", default=["paperB", "accrue", "pace", "h15", "seg", "bt", "acq"])
    ap.add_argument("--light", action="store_true", help="holdout mode: skip fits no claim uses")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.step == "frame":
        rc.build_frame()
        return 0
    todo = [b for b in a.blocks if a.force or rc.read_part(f"{a.sample}_{a.version}_{b}") is None]
    if not todo:
        log("[models] nothing to do")
        return 0
    S = Sample(a.sample, a.version)
    med = None
    if "pace" in todo:
        f = pl.scan_parquet(rc.FRAME).select(pl.col("tp_raw").median().alias("tp"),
                                             pl.col("mp_raw").median().alias("mp")).collect()
        med = {"tp": float(f["tp"][0]), "mp": float(f["mp"][0])}
    for b in todo:
        t0 = time.time()
        if b == "paperB":
            res = block_paperB(S, a.light)
        elif b == "accrue":
            res = block_accrue(S, a.light)
        elif b == "pace":
            res = block_pace(S, a.light, med)
        elif b == "h15":
            res = block_h15(S, a.light)
        elif b == "seg":
            res = block_seg(S, a.light)
        elif b == "bt":
            res = block_bt(S, a.light)
        elif b == "acq":
            res = block_acq(S, a.light)
        else:
            raise SystemExit(f"unknown block {b}")
        res["_meta"] = {"sample": a.sample, "version": a.version, "n": S.n, "secs": time.time() - t0,
                        "light": a.light, "peak_gb": rc.peak_gb()}
        rc.save_part(f"{a.sample}_{a.version}_{b}", res)
        log(f"[block] {b} done in {time.time() - t0:.0f} s; peak {rc.peak_gb():.2f} GB")
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
