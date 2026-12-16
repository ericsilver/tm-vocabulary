"""Measures for the additional conditions and outcomes considered for "When Does It Pay to Be Early?".

One row per registration in the paper's frame (paperB_frame_app.parquet), keyed by serial number.

  crowd      growth of the description's main theme in its class: log of the theme's average share of the class's
             applications in the five filing years after the mark's filing year over the five years before (the windows
             that define lead). Standardized over the frame.
  surge      the main theme surged in the class: its share reached at least 1% and at least twice its average over the
             three prior years, for the first time, in year y0 (y0 >= 1998); marks filed in y0, y0+1 or y0+2.
  surge_first  the mark was filed in y0 itself (defined only with surge).
  copied2    the description was copied: the mark is the first filing of an exact description (normalized text, same class)
             that 2 to 99 applications share, and another applicant filed the same text within two years.
  copier     the description repeats, word for word, an earlier application of another applicant in the same class
             (clusters of 2 to 99 applications).
  center     the applicant is within 25 miles of its class's industry center in the filing period: the 0.25-degree cell
             with the highest location quotient of distinct applicants among cells holding at least 20 of the class's
             applicants and 1% of them (periods 1995-99, ..., 2015-19). m_center = no location.
  refile_new the applicant filed a different mark in the same class with the same description (same set of words after
             normalization) within seven years after this mark's registration, and that application was registered.
  refile_same the applicant filed the same mark again in the same class within seven years after registration, and it
             was registered.
Applicants are the applicants as filed (applicant_filings.fkey). Output: data/processed/paperB_extra_conditions.parquet,
paper/results/paperB_extra_build.json
"""
from __future__ import annotations

import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
PROC, RES = REPO / "data" / "processed", REPO / "paper" / "results"
OUT, SUM = PROC / "paperB_extra_conditions.parquet", RES / "paperB_extra_build.json"
CLASSES = [f"{i:03d}" for i in range(1, 46)]
if len(sys.argv) > 1:   # test run on a few classes, written beside the real files
    CLASSES = sys.argv[1].split(",")
    OUT, SUM = OUT.with_name(OUT.stem + "_test.parquet"), SUM.with_name(SUM.stem + "_test.json")
W, SURGE_MIN, SURGE_X, PRIOR, SURGE_YEARS = 5, 0.01, 2.0, 3, 3
CL_LO, CL_HI, COPY_DAYS, REFILE_YEARS = 2, 99, 730, 7
CENTER_MIN_APPS, CENTER_MIN_SHARE, CENTER_MILES = 20, 0.01, 25.0
STOP = {"and", "or", "the", "of", "for", "in", "to", "a", "an", "with", "on", "by", "being", "namely", "as", "its", "their", "all", "other",
        "featuring", "including", "use", "used", "not", "be", "from", "at", "into", "that", "which", "same", "such", "related", "thereof"}


def log(m):
    print(m, file=sys.stderr, flush=True)


def norm_text(c):
    return pl.col(c).fill_null("").str.to_lowercase().str.replace_all(r"[^a-z0-9]+", " ").str.strip_chars()


def norm_mark(c):
    return pl.col(c).fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]+", "").str.strip_chars()


def days(c):
    return pl.col(c).cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False)


frame = pl.read_parquet(PROC / "paperB_frame_app.parquet", columns=["serial_number", "cls", "fy", "top_theme", "surv", "reg_year"])
app = pl.read_parquet(PROC / "applicant_filings.parquet", columns=["serial_number", "fdate", "reg", "fkey"])
S = {"n_frame": frame.height}


# ---------------------------------------------------------------- crowding and surges, from the class-year theme mixes
def theme_measures():
    rows = []
    for c in CLASSES:
        m = pl.read_parquet(PROC / "theme_full" / f"mix_class{c}.parquet").filter(pl.col("fy").is_between(1990, 2026))
        th = np.stack([m[f"theta_{k}"].to_numpy() for k in range(50)], axis=1)
        n, fy = m["n"].to_numpy().astype(float), m["fy"].to_numpy()
        yrs = np.arange(1990, 2027)
        S_ = np.full((len(yrs), 50), np.nan)
        N_ = np.zeros(len(yrs))
        for i, y in enumerate(fy):
            S_[y - 1990], N_[y - 1990] = th[i], n[i]
        for k in range(50):
            s = S_[:, k]

            def first_onset(x):
                for i, y in enumerate(yrs):
                    if y < 1998 or np.isnan(s[i]) or N_[i] < 100:
                        continue
                    pr = s[i - PRIOR:i]
                    if np.all(~np.isnan(pr)) and s[i] >= SURGE_MIN and s[i] >= x * pr.mean():
                        return int(y)
                return None
            onset, onset15 = first_onset(SURGE_X), first_onset(1.5)
            for i, y in enumerate(yrs):
                if not 1995 <= y <= 2018:
                    continue
                def wmean(lo, hi):
                    a, b = max(lo, 1990) - 1990, min(hi, 2026) - 1990 + 1
                    ss, nn = s[a:b], N_[a:b]
                    ok = ~np.isnan(ss) & (nn > 0)
                    return float((ss[ok] * nn[ok]).sum() / nn[ok].sum()) if ok.any() else np.nan
                pre, post = wmean(y - W, y - 1), wmean(y + 1, y + W)
                rows.append((c, int(y), k, pre, post, onset, onset15))
    t = pl.DataFrame(rows, schema={"cls": pl.Utf8, "fy": pl.Int64, "top_theme": pl.Int64, "pre": pl.Float64, "post": pl.Float64, "onset": pl.Int64,
                                   "onset15": pl.Int64}, orient="row")
    return t.with_columns((pl.col("post") / pl.col("pre")).log().alias("crowd_raw"))


T = theme_measures()
f = frame.with_columns(pl.col("fy").cast(pl.Int64), pl.col("top_theme").cast(pl.Int64)).join(
    T.with_columns(pl.col("top_theme").cast(pl.Int64)), on=["cls", "fy", "top_theme"], how="left")
f = f.with_columns(((pl.col("fy") >= pl.col("onset")) & (pl.col("fy") < pl.col("onset") + SURGE_YEARS)).fill_null(False).alias("surge"),
                   (pl.col("fy") == pl.col("onset")).fill_null(False).alias("surge_first"),
                   ((pl.col("fy") >= pl.col("onset15")) & (pl.col("fy") < pl.col("onset15") + SURGE_YEARS)).fill_null(False).alias("surge15"),
                   (pl.col("fy") == pl.col("onset15")).fill_null(False).alias("surge15_first"))
mu, sd = f["crowd_raw"].mean(), f["crowd_raw"].std()
f = f.with_columns(((pl.col("crowd_raw") - mu) / sd).fill_nan(None).fill_null(0.0).cast(pl.Float32).alias("crowd"))
S["crowd"] = {"raw_mean": mu, "raw_sd": sd, "missing": int(f["crowd_raw"].is_null().sum()),
              "episodes": int(T.filter(pl.col("onset").is_not_null()).select("cls", "top_theme").unique().height),
              "episodes15": int(T.filter(pl.col("onset15").is_not_null()).select("cls", "top_theme").unique().height),
              "share_in_surge": float(f["surge"].mean()), "share_in_surge15": float(f["surge15"].mean())}
log(f"themes: {S['crowd']}")
del T
gc.collect()

# surges among the 500 finer themes (the partition used in theme_surge_class.py): a theme reaching 1% of its class's
# applications and twice its average share over the three prior years, first such year y0; marks filed in y0..y0+2
C5 = pl.concat([pl.read_parquet(REPO / "paper" / "results" / "theme_novelty_cache" / f"{c}.parquet", columns=["serial_number", "cls", "fy", "theme", "thin"])
                for c in CLASSES])
thin = C5.filter(pl.col("thin") & pl.col("fy").is_between(1986, 2024))
sh = thin.group_by("theme", "cls", "fy").len().join(thin.group_by("cls", "fy").len().rename({"len": "N"}), on=["cls", "fy"]).with_columns(
    (pl.col("len") / pl.col("N")).alias("share"))
grid = sh.select("theme", "cls").unique().join(pl.DataFrame({"fy": list(range(1986, 2025))}, schema={"fy": pl.Int32}), how="cross")
sh = grid.join(sh, on=["theme", "cls", "fy"], how="left").with_columns(pl.col("share").fill_null(0.0)).sort("theme", "cls", "fy")
sh = sh.with_columns(pl.col("share").rolling_mean(window_size=PRIOR).shift(1).over(["theme", "cls"]).alias("prior"))
on5 = sh.filter((pl.col("share") >= SURGE_MIN) & (pl.col("prior") > 0) & (pl.col("share") >= SURGE_X * pl.col("prior"))).group_by("theme", "cls").agg(
    pl.col("fy").min().alias("y5"))
m5 = C5.unique(["serial_number", "cls"]).join(frame.select("serial_number", "cls"), on=["serial_number", "cls"], how="inner").join(on5, on=["theme", "cls"], how="left")
m5 = m5.select("serial_number", ((pl.col("fy") >= pl.col("y5")) & (pl.col("fy") < pl.col("y5") + SURGE_YEARS)).fill_null(False).alias("surge500"),
               (pl.col("fy") == pl.col("y5")).fill_null(False).alias("surge500_first"))
S["surge500"] = {"episodes": on5.height, "share": float(m5["surge500"].mean())}
log(f"surges (500 themes): {S['surge500']}")
f = f.join(m5, on="serial_number", how="left")
del C5, thin, sh, grid
gc.collect()


# ---------------------------------------------------------------- copying and refiling, class by class
parts, cstat = [], {"clusters": 0}
PARTS = PROC / "paperB_extra_parts"
PARTS.mkdir(exist_ok=True)
for c in CLASSES:
    pc = PARTS / f"{c}.parquet"
    if pc.exists() and len(sys.argv) == 1:
        parts.append(pl.read_parquet(pc))
        log(f"  {c}: cached")
        continue
    d = pl.read_parquet(PROC / f"tm_class{c}.parquet", columns=["serial_number", "mark_identification", "goods_services"]).unique("serial_number")
    d = d.join(app, on="serial_number", how="inner").with_columns(norm_text("goods_services").alias("gs"), norm_mark("mark_identification").alias("mk")).drop(
        "goods_services", "mark_identification").filter(pl.col("gs") != "")
    d = d.with_columns(days("fdate").alias("fd"), days("reg").alias("rd"))
    fr = frame.filter(pl.col("cls") == c).select("serial_number")
    # copying: exact description clusters of 2-99 applications
    cl = d.group_by("gs").agg(pl.len().alias("n"), pl.col("fkey").n_unique().alias("na"))
    cl = cl.filter(pl.col("n").is_between(CL_LO, CL_HI) & (pl.col("na") >= 2))
    cstat["clusters"] += cl.height
    x = d.join(cl.select("gs"), on="gs", how="inner").sort("gs", "fd", "serial_number")
    first = x.group_by("gs").agg(pl.col("fd").min().alias("fd0"))
    x = x.join(first, on="gs")
    orig = x.filter(pl.col("fd") == pl.col("fd0")).group_by("gs").agg(pl.len().alias("n0"), pl.col("serial_number").first().alias("osn"),
                                                                     pl.col("fkey").first().alias("okey"))
    orig = orig.filter(pl.col("n0") == 1)
    other = x.join(orig.select("gs", "okey"), on="gs").filter(pl.col("fkey") != pl.col("okey")).group_by("gs").agg(pl.col("fd").min().alias("fd_copy"))
    orig = orig.join(other, on="gs", how="left").join(first, on="gs")
    copied = orig.filter((pl.col("fd_copy") - pl.col("fd0")).dt.total_days().is_between(1, COPY_DAYS)).select(pl.col("osn").alias("serial_number"))
    # copier: an earlier application by another applicant has the same text
    y = x.select("gs", "serial_number", "fkey", "fd")
    earliest_by = y.group_by("gs", "fkey").agg(pl.col("fd").min().alias("fd_a"))
    e2 = earliest_by.sort("fd_a").group_by("gs", maintain_order=True).agg(pl.col("fkey").alias("keys"), pl.col("fd_a").alias("dates"))
    yy = y.join(fr, on="serial_number", how="inner").join(e2, on="gs", how="left")
    cop = yy.explode("keys", "dates").filter((pl.col("keys") != pl.col("fkey")) & (pl.col("dates") < pl.col("fd"))).select("serial_number").unique()
    # refiling: same applicant, same class, later application registered within seven years of this mark's registration
    tok = d.with_columns(pl.Series("ts", [" ".join(sorted({w for w in t.split() if len(w) > 1 and w not in STOP})) for t in d["gs"].to_list()]))
    # only specific descriptions: four or more distinct words, used by no more than three applicants in the class
    tok = tok.filter(pl.col("ts") != "").with_columns(pl.col("ts").str.count_matches(" ").alias("nw"), pl.col("fkey").n_unique().over("ts").alias("ts_apps"))
    tok = tok.filter((pl.col("nw") >= 3) & (pl.col("ts_apps") <= 3))
    me = tok.join(fr, on="serial_number", how="inner").filter(pl.col("rd").is_not_null()).select(
        "serial_number", "fkey", "ts", "mk", pl.col("rd").dt.offset_by("1d").alias("lo"), pl.col("rd").dt.offset_by(f"{REFILE_YEARS}y").alias("hi"))
    later = tok.filter(pl.col("rd").is_not_null()).select("fkey", "ts", "mk", pl.col("fd").alias("fd2")).drop_nulls("fd2").sort("fd2")

    def count_in_window(by):
        # registered applications by the same applicant with the same words (and, for by ending in mk, the same mark),
        # filed after this mark's registration and within seven years of it
        L = later.with_columns(pl.int_range(pl.len()).over(by).alias("ix"))
        a = me.sort("lo").join_asof(L.select(*by, "fd2", pl.col("ix").alias("ix_lo")), left_on="lo", right_on="fd2", by=by, strategy="forward")
        b = me.sort("hi").join_asof(L.select(*by, "fd2", pl.col("ix").alias("ix_hi")), left_on="hi", right_on="fd2", by=by, strategy="backward")
        n = a.select("serial_number", "ix_lo").join(b.select("serial_number", "ix_hi"), on="serial_number")
        return n.select("serial_number", (pl.col("ix_hi") - pl.col("ix_lo") + 1).clip(lower_bound=0).fill_null(0).alias("n"))

    na, ns = count_in_window(["fkey", "ts"]), count_in_window(["fkey", "ts", "mk"])
    nn = na.join(ns.rename({"n": "n_same"}), on="serial_number")
    rn = nn.filter(pl.col("n") > pl.col("n_same")).select("serial_number")
    rs = nn.filter(pl.col("n_same") > 0).select("serial_number")
    k = fr.with_columns(pl.col("serial_number").is_in(copied["serial_number"].implode()).alias("copied2"),
                        pl.col("serial_number").is_in(cop["serial_number"].implode()).alias("copier"),
                        pl.col("serial_number").is_in(rn["serial_number"].implode()).alias("refile_new"),
                        pl.col("serial_number").is_in(rs["serial_number"].implode()).alias("refile_same"))
    parts.append(k)
    if len(sys.argv) == 1:
        k.write_parquet(pc)
    log(f"  {c}: frame {fr.height:,} copied {k['copied2'].sum():,} copier {k['copier'].sum():,} refile new {k['refile_new'].sum():,} same {k['refile_same'].sum():,}")
    del d, x, y, yy, tok, me, later, nn
    gc.collect()
cp = pl.concat(parts)
S["copy_refile"] = {**cstat, **{c: float(cp[c].mean()) for c in ("copied2", "copier", "refile_new", "refile_same")}}


# ---------------------------------------------------------------- industry centers
def hav(la1, lo1, la2, lo2):
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


g = pl.read_parquet(PROC / "review_sales_geo.parquet", columns=["serial_number", "lat", "lon", "gy", "gx", "period"]).drop_nulls("lat")
g = g.join(frame.select("serial_number", "cls"), on="serial_number", how="inner").join(app.select("serial_number", "fkey"), on="serial_number", how="left")
a = pl.col("fkey").n_unique()
cpg = g.group_by("cls", "period", "gy", "gx").agg(a.alias("n_cpg"))
cpg = (cpg.join(g.group_by("cls", "period").agg(a.alias("n_cp")), on=["cls", "period"])
       .join(g.group_by("period", "gy", "gx").agg(a.alias("n_gp")), on=["period", "gy", "gx"])
       .join(g.group_by("period").agg(a.alias("n_p")), on="period"))
cpg = cpg.with_columns(((pl.col("n_cpg") / pl.col("n_cp")) / (pl.col("n_gp") / pl.col("n_p"))).alias("lq"), (pl.col("n_cpg") / pl.col("n_cp")).alias("share"))
cen = (cpg.filter((pl.col("n_cpg") >= CENTER_MIN_APPS) & (pl.col("share") >= CENTER_MIN_SHARE)).sort("lq", descending=True)
       .group_by("cls", "period", maintain_order=True).first().select("cls", "period", pl.col("gy").alias("cy"), pl.col("gx").alias("cx"), "lq", "n_cpg", "share"))
city = pl.read_parquet(PROC / "owner_ll.parquet", columns=["serial_number", "owner_city", "owner_state"])
gc_ = g.join(city, on="serial_number", how="left").group_by("cls", "period", "gy", "gx").agg(
    pl.col("owner_city").str.to_uppercase().mode().first().alias("city"), pl.col("owner_state").mode().first().alias("st"))
cen = cen.join(gc_.rename({"gy": "cy", "gx": "cx"}), on=["cls", "period", "cy", "cx"], how="left")
g = g.join(cen.select("cls", "period", "cy", "cx"), on=["cls", "period"], how="left")
dist = hav(g["lat"].to_numpy(), g["lon"].to_numpy(), g["cy"].to_numpy().astype(float) * 0.25, g["cx"].to_numpy().astype(float) * 0.25)
g = g.with_columns(pl.Series("d_center", dist)).with_columns((pl.col("d_center") <= CENTER_MILES).fill_null(False).alias("center"))
S["centers"] = {"class_periods": cen.height, "share_near": float(g["center"].mean()), "placed": g.height,
                "list": cen.sort("cls", "period").select("cls", "period", "city", "st", pl.col("lq").round(1), "n_cpg").rows()}

# ---------------------------------------------------------------- assemble
out = (frame.select("serial_number").join(f.select("serial_number", "crowd", "crowd_raw", "surge", "surge_first", "surge15", "surge15_first", "surge500", "surge500_first"), on="serial_number", how="left")
       .join(cp, on="serial_number", how="left").join(g.select("serial_number", "center", "d_center"), on="serial_number", how="left"))
out = out.with_columns(pl.col("center").is_null().cast(pl.Float32).alias("m_center"),
                       *[pl.col(c).fill_null(False).cast(pl.Float32) for c in ("surge", "surge_first", "surge15", "surge15_first", "surge500", "surge500_first", "copied2", "copier", "refile_new", "refile_same", "center")])
assert out.height == frame.height and out["serial_number"].n_unique() == frame.height
out.write_parquet(OUT)
fs = frame.join(out, on="serial_number")
S["survival"] = {c: {"share": fs[c].mean(), "surv_with": fs.filter(pl.col(c) == 1)["surv"].mean(),
                     "surv_without": fs.filter(pl.col(c) == 0)["surv"].mean()}
                 for c in ("surge500", "copied2", "copier", "refile_new", "refile_same", "center")}
S["failed_refiled"] = {c: float(fs.filter(pl.col("surv") == 0)[c].mean()) for c in ("refile_new", "refile_same")}
SUM.write_text(json.dumps(S, indent=1, default=str))
log(json.dumps({k: v for k, v in S.items() if k != "centers"}, indent=1, default=str))
log(f"centers: {S['centers']['class_periods']} class-periods, {S['centers']['share_near']:.3f} of placed marks near")
