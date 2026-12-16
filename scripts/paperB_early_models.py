"""Paper B, "When Does It Pay to Be Early?": every estimate in the paper, on applicants as filed.

Frame: data/processed/paperB_frame_app.parquet (paperB_app_frame.py). One row per US registration of 2002-2018.
surv = 100 if the mark passed the five-year declaration; renew = 100 if renewed at year ten (registrations of 2002-2013
that passed). atyp and lead are centered percentiles within class x registration year, so a coefficient is the difference,
in points, between the top and the bottom of the class-year distribution.

One set of controls throughout (DESIGN): log description length, log(1 + applications the applicant filed on earlier
days), foreign-registration and Madrid bases. Class x registration-year fixed effects. Standard errors are two-way
clustered by applicant and class-year unless a block says otherwise; regressors that vary by class x theme x period or by
class x filing year are also clustered at that level.

Blocks (python scripts/paperB_early_models.py --sample S --blocks ...); samples all | single | p1 | p2 | hA | hB
  main      the two effects: no controls, controls, all factors, single-class, applicant fixed effects, one-application
            applicants, first filings, without China, alternative counts, themes fitted class by class, year ten
  bins      survival by twentieth of atypicality and of lead, and by fifth x fifth
  years     the two effects by registration year and by period
  factors   all 21 factors with their interactions with atypicality and lead (review_robust.block_paperB)
  pace      the lead effect by market pace and technology pace
  order     entry order: years since a tracked vocabulary first appeared in the class
  classes   the two effects by Nice class, at the declaration and at year ten
  extra     what the two effects rest on (sample all only)
Output: data/processed/paperB_early_parts/<sample>_<block>.json
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_robust_common as rc  # noqa: E402

rc.FRAME = rc.PROC / "paperB_frame_app.parquet"
rc.PARTS = rc.PROC / "paperB_early_parts"
import review_robust as rr  # noqa: E402
from review_robust import col, const_arr, fit, mean_of, prod  # noqa: E402
from review_robust_common import DESIGN, NCLS, MultiwayOLS, lincomb, log, slim  # noqa: E402

OUT_ = ("has_hub", "in_hub", "counsel")      # geographic centers: a separate paper; counsel: recorded at the data date, not at filing
FACTORS = [f for f in rc.FACTORS if f not in OUT_]
rr.FACTORS = FACTORS
rr.SIG17 = [f for f in rr.SIG17 if f in FACTORS]
rr.LC_ATYP = ["patents", "site", "gpt", "china", "platform", "debut", "established"]
rr.LC_LEAD = ["platform", "gpt", "patents", "established", "debut"]
rr.CTRL_W = rr.CTRL_B = list(DESIGN)
rr.terms_w.__defaults__ = (None, list(DESIGN))
EXTRA = ["log_owner_n_frame", "patents_ever", "atyp_pc", "lead_pc", "n_all"]
rr.Sample.COLS = [c for c in rr.Sample.COLS if c not in OUT_] + EXTRA
DM = ["cell"]
LAST = {"atyp", "lead"}


def design(S, ctrl=None, extra=()):
    return [(c, col(S.D, c)) for c in (list(DESIGN) if ctrl is None else ctrl) + list(extra) + S.extra]


def AL(S, a="atyp", z="lead"):
    return [("atyp", col(S.D, a)), ("lead", col(S.D, z))]


def two(S, rows=None, y="surv", terms=None, dims=DM):
    rows_ = None if rows is None else np.flatnonzero(rows) if rows.dtype == bool else rows
    m = S.model() if rows_ is None else S.sub(rows_, dims)
    r = fit(S, m, rows_, y, terms, dims)
    o = slim(r)
    yv = S.D[y] if rows_ is None else S.D[y][rows_]
    o["mean_y"] = float(yv.astype(np.float64).mean())
    return o, r


def say(tag, o):
    c = o["coef"]
    log(f"  {tag:34s} n={o['info']['n']:>9,} mean {o['mean_y']:.1f} " + "  ".join(
        f"{k} {v['b']:+.2f} ({v['se_owner']:.2f}; {v.get('se_2way_cell', float('nan')):.2f})" for k, v in list(c.items())[:4]))


def block_main(S):
    D = S.D
    out = {}

    def go(tag, rows=None, y="surv", terms=None, dims=DM):
        out[tag], _ = two(S, rows, y, terms if terms is not None else AL(S) + design(S), dims)
        say(tag, out[tag])
    go("no_controls", terms=AL(S))
    go("base")
    go("interaction", terms=AL(S) + [("atyp:lead", prod(col(D, "atyp"), col(D, "lead")))] + design(S))
    go("factors", terms=AL(S) + [(f, col(D, f)) for f in FACTORS] + design(S, extra=rc.MISSING))
    go("itu_domicile", terms=AL(S) + design(S, extra=["itu", "foreign", "china"]))
    go("length_squared", terms=AL(S) + design(S) + [("len2", prod(col(D, "log_len"), col(D, "log_len")))])
    go("count_like_for_like", terms=AL(S) + design(S, ctrl=["log_len", "log_owner_n_frame", "basis_44e", "basis_66a"]))
    if S.sample == "all":
        single = D["n_cls"] == 1
        go("single_class", rows=single)
        go("multi_class", rows=~single)
        go("class_count", terms=AL(S) + design(S, extra=NCLS))
        go("one_application", rows=D["n_all"] == 1)
        go("first_filings", rows=D["debut"] == 1)
        go("later_filings", rows=D["debut"] == 0)
        go("us_domiciled", rows=D["dom_us"] == 1)
        go("without_china", rows=D["china"] == 0)
        goods = D["g_cls"] <= 34
        go("goods_classes", rows=goods)
        go("service_classes", rows=~goods)
        # themes fitted class by class, against the same registrations under the common themes
        pc = single & np.isfinite(D["atyp_pc"]) & np.isfinite(D["lead_pc"])
        out["per_class_correlations"] = {k: float(np.corrcoef(D[k][pc], D[k + "_pc"][pc])[0, 1]) for k in ("atyp", "lead")}
        go("pc_common_themes", rows=pc)
        go("pc_class_themes", rows=pc, terms=AL(S, "atyp_pc", "lead_pc") + design(S))
        go("pc_both", rows=pc, terms=AL(S) + [("atyp_pc", col(D, "atyp_pc")), ("lead_pc", col(D, "lead_pc"))] + design(S))
        go("pc_class_themes_factors", rows=pc, terms=AL(S, "atyp_pc", "lead_pc") + [(f, col(D, f)) for f in FACTORS] + design(S, extra=rc.MISSING))
    r10 = rr.renewal_rows(S)
    go("renewal", rows=r10, y="renew")
    go("renewal_factors", rows=r10, y="renew", terms=AL(S) + [(f, col(D, f)) for f in FACTORS] + design(S, extra=rc.MISSING))
    # kept to year ten, of all registrations of 2002-2013 (a lapse at year six counts as a failure)
    base = (D["reg_year"] <= 2013) & ((D["surv"] == 0) | np.isfinite(D["renew"]))
    D["ten"] = np.where(D["surv"] == 100, D["renew"], 0.0).astype(np.float32)
    go("kept_ten_years", rows=base, y="ten")
    if S.sample == "all":
        from teece_common import twoway_ols
        cnt = np.bincount(D["g_owner"])
        for k in (2,):
            rows = np.flatnonzero(cnt[D["g_owner"]] >= k)
            go(f"applicants_{k}plus", rows=rows)
            nm = ["atyp", "lead"] + [c for c in DESIGN]
            X = np.column_stack([D[c][rows].astype(np.float64) for c in nm])
            own = rc.recode(D["g_owner"][rows])[0]
            r = twoway_ols(D["surv"][rows].astype(np.float64), X, nm, rc.recode(D["g_cell"][rows])[0], own, own)
            out[f"applicant_fe_{k}plus"] = r
            log(f"  applicant fixed effects ({k}+): atyp {r['atyp']} lead {r['lead']} n={r['_n']:,} applicants {r['_owners']:,}")
            del X, own
            gc.collect()
    return out


def adj_bins(S, q, G, rows=None):
    """Adjusted survival in each of G groups: group dummies within cells and controls, centered on the sample mean."""
    D = S.D
    rows = np.arange(S.n) if rows is None else rows
    T = [(f"g{j}", const_arr((q == j).astype(np.float64))) for j in range(1, G)] + design(S)
    m = S.model() if len(rows) == S.n else S.sub(rows, DM)
    r = fit(S, m, None if len(rows) == S.n else rows, "surv", T, DM, report=[f"g{j}" for j in range(1, G)])
    sh = np.array([(q[rows] == j).mean() for j in range(G)])
    ybar = float(D["surv"][rows].astype(np.float64).mean())
    res = []
    for j in range(G):
        w = {f"g{i}": (1.0 if i == j else 0.0) - sh[i] for i in range(1, G)}
        e = lincomb(r, w)
        res.append({"g": j, "n": int(round(sh[j] * len(rows))), "surv": ybar + e["b"], "se": e["se_2way_cell"],
                    "raw": float(D["surv"][rows][q[rows] == j].astype(np.float64).mean())})
    return res


def block_bins(S):
    D = S.D
    out = {}
    for v in ("atyp", "lead"):
        q = np.clip(np.floor((D[v].astype(np.float64) + 0.5) * 20), 0, 19).astype(int)
        out[v] = adj_bins(S, q, 20)
        log(f"  bins {v}: first {out[v][0]['surv']:.1f} last {out[v][-1]['surv']:.1f}")
    a5 = np.clip(np.floor((D["atyp"].astype(np.float64) + 0.5) * 5), 0, 4).astype(int)
    l5 = np.clip(np.floor((D["lead"].astype(np.float64) + 0.5) * 5), 0, 4).astype(int)
    out["grid"] = adj_bins(S, a5 * 5 + l5, 25)
    out["corr_atyp_lead"] = float(np.corrcoef(D["atyp"], D["lead"])[0, 1])
    return out


def block_years(S):
    D = S.D
    out = {"year": {}, "period": {}}
    for y in range(2002, 2019):
        o, _ = two(S, D["reg_year"] == y, terms=AL(S) + design(S))
        out["year"][y] = o
    say("2002", out["year"][2002]); say("2018", out["year"][2018])
    for lo, hi in [(2002, 2007), (2008, 2012), (2013, 2018), (2002, 2010), (2011, 2018)]:
        o, _ = two(S, (D["reg_year"] >= lo) & (D["reg_year"] <= hi), terms=AL(S) + design(S))
        out["period"][f"{lo}-{hi}"] = o
        say(f"{lo}-{hi}", o)
    # registrations of 2002-2013 only, year ten by year
    out["renew_year"] = {}
    for y in range(2002, 2014):
        rows = rr.renewal_rows(S, D["reg_year"] == y)
        o, _ = two(S, rows, "renew", AL(S) + design(S))
        out["renew_year"][y] = o
    return out


def block_order(S):
    """Entry order. ysa = filing year minus the first year a tracked vocabulary appeared in five or more filings of the class.
    Within a vocabulary: dummies for each vocabulary are held, so the comparison is between earlier and later entrants to the
    same kind of offering. Reference: later (6+ years)."""
    import hypothesis_battery as hb
    D = S.D
    ysa = D["yrs_since_arrival"].astype(np.float64)
    av = D["anyvocab"] > 0
    lv = [av & (ysa <= 1), av & (ysa > 1) & (ysa <= 5), av & (ysa > 5)]
    out = {"n_levels": [int(x.sum()) for x in lv], "surv_levels": [float(D["surv"][x].astype(np.float64).mean()) for x in lv],
           "surv_none": float(D["surv"][~av].astype(np.float64).mean()), "n_none": int((~av).sum())}
    dims = ["cell", "cfy", "ct"]
    a = rr.block_h15(S, False)
    out["against_no_vocabulary"] = a
    V = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(rc.PROC / "paperB_vocab_app.parquet"), on="serial_number",
                                                       how="left", maintain_order="left")
    rows = np.flatnonzero(av)
    vt = [(f"v_{n}", const_arr(V[f"v_{n}"].fill_null(False).cast(pl.Float64).to_numpy())) for n in hb.VOCAB]
    grp = {"gpt": hb.GPT, "invention": hb.INVENTION, "consumer": hb.CONSUMER}

    def go(tag, rows, terms, rep):
        r = fit(S, S.sub(rows, dims), rows, "surv", terms, dims, report=rep)
        o = slim(r)
        o["mean_y"] = float(D["surv"][rows].astype(np.float64).mean())
        if "pioneer" in r["_names"] and "follower" in r["_names"]:
            o["pioneer_minus_follower"] = lincomb(r, {"pioneer": 1, "follower": -1})
        out[tag] = o
        say(tag, o)
    P = [("pioneer", const_arr(lv[0].astype(np.float64))), ("follower", const_arr(lv[1].astype(np.float64)))]
    go("entry_order", rows, P + vt + design(S), ["pioneer", "follower"])
    go("entry_order_positions", rows, P + AL(S) + vt + design(S), ["pioneer", "follower", "atyp", "lead"])
    go("positions_among_vocabulary", rows, AL(S) + vt + design(S), ["atyp", "lead"])
    ten = np.where(D["surv"] == 100, D["renew"], 0.0)
    for g, names in grp.items():
        gv = np.zeros(S.n, dtype=bool)
        for n in names:
            gv |= V[f"v_{n}"].fill_null(False).to_numpy()
        gr = np.flatnonzero(av & gv)
        go(f"entry_order_{g}", gr, P + vt + design(S), ["pioneer", "follower"])
    # year by year since arrival, 15+ the reference
    T = [(f"t{k}", const_arr((av & (np.clip(ysa, 0, 15) == k)).astype(np.float64))) for k in range(15)]
    go("by_year_since_arrival", rows, T + vt + design(S), [f"t{k}" for k in range(15)])
    out["lead_by_level"] = [float(D["lead"][x].astype(np.float64).mean()) for x in lv]
    return out


def block_classes(S):
    D = S.D
    out = {}
    for c in range(1, 46):
        m = D["g_cls"] == c
        o, _ = two(S, m, terms=AL(S) + design(S))
        row = {"proof": o}
        if S.sample == "all":
            rows = rr.renewal_rows(S, m)
            if len(rows) >= 2000:
                row["renewal"], _ = two(S, rows, "renew", AL(S) + design(S))
        out[f"{c:03d}"] = row
    b = {k: np.array([out[c]["proof"]["coef"][k]["b"] for c in out]) for k in ("atyp", "lead")}
    log(f"  classes: lead {np.median(b['lead']):+.2f} median, {int((b['lead'] < 0).sum())} negative; atyp {np.median(b['atyp']):+.2f}, "
        f"{int((b['atyp'] > 0).sum())} positive")
    return out


def block_extra(S):
    """What the two effects rest on: representation by period, applicant fixed effects by period and group, theme fixed
    effects, registrations outside the tracked vocabularies, single classes dropped, class-fitted themes by class, and the
    co-location interaction with and without the geographic-center measure."""
    from teece_common import twoway_ols
    D = S.D
    out = {}

    def go(tag, rows, y="surv", terms=None):
        out[tag], _ = two(S, rows, y, terms if terms is not None else AL(S) + design(S), DM)
        say(tag, out[tag])
    early, late = D["reg_year"] <= 2010, D["reg_year"] >= 2011
    for nm, m in (("first", D["debut"] == 1), ("later", D["debut"] == 0), ("us", D["dom_us"] == 1)):
        go(f"{nm}_2002_10", m & early)
        go(f"{nm}_2011_18", m & late)
    go("no_tracked_vocabulary", ~(D["anyvocab"] > 0))
    for c in (9, 35, 41, 42):
        go(f"without_class_{c:03d}", D["g_cls"] != c)
    go("without_9_35", ~np.isin(D["g_cls"], [9, 35]))
    # within class x registration year x primary theme
    fe = rc.recode(D["g_ct"].astype(np.int64) * 100 + (D["reg_year"].astype(np.int64) - 2000))[0]
    m = MultiwayOLS(fe, D["g_owner"], {"cell": D["g_cell"]}, chunk=100_000)
    r = fit(S, m, None, "surv", AL(S) + design(S), DM)
    out["within_theme"] = slim(r); out["within_theme"]["mean_y"] = float(D["surv"].astype(np.float64).mean())
    say("within_theme", out["within_theme"])

    def afe(tag, mask):
        cnt = np.bincount(D["g_owner"][mask], minlength=int(D["g_owner"].max()) + 1)
        rows = np.flatnonzero(mask & (cnt[D["g_owner"]] >= 2))
        nm = ["atyp", "lead"] + list(DESIGN)
        X = np.column_stack([D[c][rows].astype(np.float64) for c in nm])
        own = rc.recode(D["g_owner"][rows])[0]
        r = twoway_ols(D["surv"][rows].astype(np.float64), X, nm, rc.recode(D["g_cell"][rows])[0], own, own)
        w = {}
        for j, c in enumerate(("atyp", "lead")):          # share of the position's variance within applicants
            v = X[:, j]
            mu = np.bincount(own, weights=v) / np.bincount(own)
            w[c] = float(((v - mu[own]) ** 2).mean() / v.var())
        o, _ = two(S, rows, "surv", AL(S) + design(S))
        out[tag] = {"fe": r, "same_sample": o, "within_share": w}
        log(f"  applicant FE {tag}: atyp {r['atyp']['b']:+.2f} ({r['atyp']['se']:.2f}) lead {r['lead']['b']:+.2f} ({r['lead']['se']:.2f}) | "
            f"same sample {o['coef']['atyp']['b']:+.2f} {o['coef']['lead']['b']:+.2f} | within share {w} n={r['_n']:,} applicants {r['_owners']:,}")
        gc.collect()
    al = np.ones(S.n, dtype=bool)
    afe("afe_all", al)
    afe("afe_2002_10", early)
    afe("afe_2011_18", late)
    afe("afe_single_class", D["n_cls"] == 1)
    cnt = np.bincount(D["g_owner"])
    afe("afe_2_to_24", cnt[D["g_owner"]] <= 24)
    r10 = np.zeros(S.n, dtype=bool); r10[rr.renewal_rows(S)] = True
    for c in (3, 5, 7, 9, 35, 42, 45):
        m = (D["g_cls"] == c) & (D["n_cls"] == 1)
        go(f"class{c:03d}_common", m)
        go(f"class{c:03d}_classfit", m, terms=AL(S, "atyp_pc", "lead_pc") + design(S))
    for c in (9, 35, 5, 3):
        afe(f"afe_class{c:03d}", D["g_cls"] == c)
    # co-location
    hub = pl.read_parquet(rc.FRAME, columns=["has_hub"])["has_hub"].to_numpy()
    D["has_hub"] = hub
    A_ = col(D, "atyp"); G = col(D, "colocation"); H = col(D, "has_hub", float(hub.mean()))
    base = AL(S) + [("colocation", G), ("colocation:atyp", prod(G, A_))]
    mct = MultiwayOLS(D["g_cell"], D["g_owner"], {"ct2": D["g_ct2"]}, chunk=100_000)
    for tag, T in (("colocation_alone", base), ("colocation_with_center", base + [("has_hub", H), ("has_hub:atyp", prod(H, A_))])):
        r = fit(S, mct, None, "surv", T + design(S, extra=rc.MISSING), ["ct2"])
        out[tag] = slim(r)
        log(f"  {tag}: " + ", ".join(f"{k} {v['b']:+.2f} ({v['se_2way_ct2']:.2f})" for k, v in r["coef"].items()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="all", choices=["all", "single", "p1", "p2", "hA", "hB"])
    ap.add_argument("--blocks", nargs="*", default=["main", "bins", "years", "factors", "pace", "order", "classes"])
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    todo = [b for b in a.blocks if a.force or rc.read_part(f"{a.sample}_{b}") is None]
    if not todo:
        return 0
    S = rr.Sample(a.sample, "pub")
    for b in todo:
        t0 = time.time()
        if b == "factors":
            res = rr.block_paperB(S, True) if a.light else rr.block_paperB(S, False)
        elif b == "pace":
            f = pl.scan_parquet(rc.FRAME).select(pl.col("tp_raw").median().alias("tp"), pl.col("mp_raw").median().alias("mp")).collect()
            res = rr.block_pace(S, False, {"tp": float(f["tp"][0]), "mp": float(f["mp"][0])})
        else:
            res = {"main": block_main, "bins": block_bins, "years": block_years, "order": block_order, "classes": block_classes,
                   "extra": block_extra}[b](S)
        res["_meta"] = {"sample": a.sample, "n": S.n, "secs": time.time() - t0, "peak_gb": rc.peak_gb()}
        rc.save_part(f"{a.sample}_{b}", res)
        log(f"[block] {b} done in {time.time() - t0:.0f} s; peak {rc.peak_gb():.2f} GB")
        gc.collect()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
