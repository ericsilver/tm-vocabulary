"""Checks on review_sales.py results (run after it; reads its caches, writes paper/results/review_sales_checks.json).

A. Individuals: the sale rule excludes transfers by individuals, and 28% of first-time
   registrations (8% of others) come from individual applicants, but the models do not
   control for it. Re-estimate the family models with an individual-applicant control and on
   organizations only.
B. Ring-matched buyer placebo for F7: for each arm's-length sale to a US buyer, compare the
   buyer with the class-period's registrant locations at about the same distance from the
   seller (r/1.25 to 1.25r, distinct applicant x ZIP-centroid location, frame registrations).
   This holds how far the mark travels and asks whether it travels toward the leading cell.
"""
import json
import sys
import time

import numpy as np
import polars as pl

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_sales as rs  # noqa: E402
import review_geo as rg  # noqa: E402

OUT = {}
t0 = time.time()


def pick(res, keys):
    c = res["coef"]
    lc = res.get("lincomb", {})
    out = {}
    for k in keys:
        if k in lc:  # tercile combinations share names with the tercile dummies, so they come first
            out[k] = (round(lc[k]["b"], 3), round(lc[k]["se_2way_gcell"], 3))
        elif k in c:
            out[k] = (round(c[k]["b"], 3), round(c[k]["se_2way_gcell"], 3))
    return out


KEYS = {"M1a": ["ch_0_10", "ch_100_200"], "M1b": ["ch_0_10"], "M1": ["ch_0_10", "ch_100_200", "log_dens_cls"],
        "M1d": ["ch_0_10"], "M2": ["near25", "near25:cent"], "M2t": ["T1", "T2", "T3", "T3_minus_T1"],
        "M3": ["atyp", "lead"], "M5": ["near25:lead"], "M6": ["first", "first:near25", "near25"]}

# ---------------- A
d, meta = rs.fit_frame()
e = pl.read_parquet(rs.AFRAME, columns=["sn", "entity", "d_hub", "okey"]).filter(
    pl.col("d_hub").is_not_null() & pl.col("okey").is_not_null())
assert e.height == d.height and bool((e["sn"] == d["sn"]).all())
d = d.with_columns(pl.Series("indiv", (e["entity"].cast(pl.Utf8) == "01").cast(pl.Float32).to_numpy()))
del e
rs.BASE.append("indiv")
for m in list(KEYS):
    if m != "M1a":
        rs.MODELS[m + "_i"] = rs.MODELS[m] + [("indiv",)]
OUT["A_full_indiv_control"] = {}
S = rs.Sample(d, "full_indiv")
for m in ["M1b", "M1", "M1d", "M2", "M2t", "M3", "M5", "M6"]:
    for y in ["s5_all", "s5_al"]:
        r = S.fit(m + "_i", y, rs.TERCILE_LC if m == "M2t" else None)
        OUT["A_full_indiv_control"][f"{m}|{y}"] = {**pick(r, KEYS[m] + ["indiv"]), "mean": r["mean"], "n": r["n"]}
del S
d2 = d.filter(pl.col("indiv") == 0)
del d
OUT["A_org_only"] = {}
S = rs.Sample(d2, "org")
for m in ["M1a", "M1b", "M1", "M1d", "M2", "M2t", "M3", "M5", "M6"]:
    for y in ["s5_all", "s5_al"]:
        r = S.fit(m, y, rs.TERCILE_LC if m == "M2t" else None)
        OUT["A_org_only"][f"{m}|{y}"] = {**pick(r, KEYS[m]), "mean": r["mean"], "n": r["n"]}
del S, d2
print(f"A done {time.time() - t0:.0f}s", flush=True)

# ---------------- B
s = pl.read_parquet(rs.AFRAME, columns=["sn", "okey", "cls", "period", "hy", "hx", "d_hub", "rf_id", "ee_root",
                                        "sold5", "related", "geo"]) \
    .filter(pl.col("sold5").fill_null(False) & ~pl.col("related").fill_null(False) & pl.col("geo")) \
    .with_columns(pl.col("rf_id").cast(pl.Utf8))
bu = pl.read_parquet(rs.BUYERS).filter(pl.col("b_lat").is_not_null() & rs.in_us_box("b_lat", "b_lon")) \
    .sort("serial", "rf_id", "ee_name").unique(["serial", "rf_id"], keep="first") \
    .with_columns(pl.col("serial").cast(pl.Int64).alias("sn")).drop("serial")
s = s.join(bu, on=["sn", "rf_id"], how="inner")
g = pl.read_parquet(rs.GEO, columns=["serial_number", "lat", "lon"]).with_columns(
    pl.col("serial_number").cast(pl.Int64).alias("sn")).drop("serial_number")
s = s.join(g, on="sn", how="inner")
print(f"B sales with US buyer and seller geocode: {s.height:,}", flush=True)
fr = pl.read_parquet(rs.AFRAME, columns=["sn", "okey", "cls", "period", "geo"]).filter(pl.col("geo")) \
    .join(g, on="sn", how="inner")
loc = fr.group_by("cls", "period", "lat", "lon").agg(pl.col("okey").n_unique().alias("w"))
del fr, g
locs = {(int(k[0]), int(k[1])): (v["lat"].to_numpy().astype(np.float64), v["lon"].to_numpy().astype(np.float64),
                                 v["w"].to_numpy().astype(np.float64))
        for k, v in loc.group_by(["cls", "period"])}
del loc

ns = s.height
slat, slon = s["lat"].to_numpy().astype(np.float64), s["lon"].to_numpy().astype(np.float64)
blat, blon = s["b_lat"].to_numpy().astype(np.float64), s["b_lon"].to_numpy().astype(np.float64)
hlat, hlon = s["hy"].to_numpy() * 0.25, s["hx"].to_numpy() * 0.25
ds = rg.hav(slat, slon, hlat, hlon)
db = rg.hav(blat, blon, hlat, hlon)
rr = rg.hav(slat, slon, blat, blon)
pc = np.full(ns, np.nan)    # ring placebo: share of ring registrants closer to the leading cell than the seller
psh = np.full(ns, np.nan)   # ring placebo: mean change in distance to the leading cell
pn = np.zeros(ns)           # ring weight
keys = list(zip(s["cls"].to_list(), s["period"].to_list()))
idx_by = {}
for i, k in enumerate(keys):
    idx_by.setdefault((int(k[0]), int(k[1])), []).append(i)
for k, ix in idx_by.items():
    la, lo, w = locs[k]
    ix = np.asarray(ix)
    dl = rg.hav(la, lo, hlat[ix[0]], hlon[ix[0]])
    for a in range(0, len(ix), 300):
        j = ix[a:a + 300]
        dsl = rg.hav(slat[j][:, None], slon[j][:, None], la[None, :], lo[None, :])
        r = rr[j][:, None]
        W = ((dsl >= r / 1.25) & (dsl <= r * 1.25)) * w[None, :]
        tot = W.sum(1)
        ok = tot > 0
        pc[j[ok]] = 100 * (W * (dl[None, :] < ds[j][:, None])).sum(1)[ok] / tot[ok]
        psh[j[ok]] = (W * (dl[None, :] - ds[j][:, None])).sum(1)[ok] / tot[ok]
        pn[j] = tot
print(f"B ring placebo done {time.time() - t0:.0f}s", flush=True)

closer = 100 * (db < ds)
a_codes = rs.codes_of(s["okey"])
b_codes = rs.codes_of(s["ee_root"])


def summarize(mask, label):
    m = mask & np.isfinite(pc)
    out = {"n": int(m.sum()), "n_no_ring": int((mask & ~np.isfinite(pc)).sum()),
           "closer": round(float(closer[m].mean()), 2), "ring_placebo_closer": round(float(pc[m].mean()), 2),
           "median_r": round(float(np.median(rr[m])), 1), "median_ring_weight": float(np.median(pn[m]))}
    t = rs.mean_2way((closer - pc)[m], a_codes[m], b_codes[m])
    out["closer_minus_ring"] = (round(t["b"], 2), round(t["se_2way"], 2))
    t = rs.mean_2way(((db - ds) - psh)[m], a_codes[m], b_codes[m])
    out["shift_minus_ring_miles"] = (round(t["b"], 1), round(t["se_2way"], 1))
    OUT.setdefault("B_ring", {})[label] = out


base = rr >= 5
summarize(base, "r>=5 all")
summarize(base & (ds < 25), "r>=5 seller<25")
summarize(base & (ds >= 25) & (ds < 200), "r>=5 seller 25-200")
summarize(base & (ds >= 200), "r>=5 seller 200+")
summarize(base & (rr >= 50), "r>=50 all")
summarize(base & (rr >= 50) & (ds >= 200), "r>=50 seller 200+")
OUT["B_share_r_lt_5"] = round(float((rr < 5).mean() * 100), 2)
OUT["B_n"] = ns
json.dump(OUT, open(REPO / "paper" / "results" / "review_sales_checks.json", "w"), indent=1)
print(json.dumps(OUT, indent=1))
print(f"done {time.time() - t0:.0f}s")
