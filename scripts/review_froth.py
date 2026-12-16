"""Near an industry's centre: more failure, and more of the right tail?

US-domiciled, geocoded registrations 2002-2018 (as in review_geo.py). Distance
bands to the leading 0.25-degree cell of the registration's own class in its
filing period, and to the nearest of the ten national centres of filing.
Outcomes, each in percentage points with class x registration-year fixed
effects, design controls and counsel, owner-clustered SEs:

  registration level  passed the five-year proof; acquired (a full assignment or
                      merger recorded after filing to a different, non-individual
                      company; teece_acquired.parquet); acquired by an established
                      buyer (25+ marks)
  debut owners        (the owner's first filing in the record, filed 2001-2007)
                      filed 5+ further registrations within ten years; filed a
                      Form D after the debut filing; listed (IPO date) after it

Output: paper/results/review_froth.json
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import combined_model as cm  # noqa: E402
import review_geo as rg  # noqa: E402
import teece_common as tc  # noqa: E402

PROC, RES = cm.PROC, cm.RES
DESIGN = rg.DESIGN
EDGES = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200)]


def frame() -> tuple[pl.DataFrame, list[dict]]:
    d = rg.load()
    cs = rg.centres(d)
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    dn = np.min(np.column_stack([rg.hav(lat, lon, c["lat"], c["lon"]) for c in cs]), axis=1)
    top = (d.group_by("cls", "period", "gy", "gx").agg(pl.len().alias("n"))
           .sort("n", descending=True).group_by("cls", "period").first().rename({"gy": "hy", "gx": "hx"}))
    d = d.with_columns(pl.Series("d_nexus", dn)).join(top.drop("n"), on=["cls", "period"], how="left")
    d = d.with_columns(pl.Series("d_classhub", rg.hav(lat, lon, d["hy"].to_numpy() * 0.25,
                                                      d["hx"].to_numpy() * 0.25)))
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "prior"])
    a = pl.read_parquet(PROC / "teece_acquired.parquet", columns=["serial_number", "acquired", "acq_established"])
    d = d.join(b, on="serial_number", how="left").join(a, on="serial_number", how="left")
    d = d.with_columns(*[((pl.col("d_classhub") >= lo) & (pl.col("d_classhub") < hi)).cast(pl.Float64)
                         .alias(f"ch_{lo}_{hi}") for lo, hi in EDGES],
                       *[((pl.col("d_nexus") >= lo) & (pl.col("d_nexus") < hi)).cast(pl.Float64)
                         .alias(f"nx_{lo}_{hi}") for lo, hi in EDGES],
                       (100 * pl.col("acquired").fill_null(False).cast(pl.Float64)).alias("acq100"),
                       (100 * pl.col("acq_established").fill_null(False).cast(pl.Float64)).alias("acq_est100"))
    return d, cs


def fit(d: pl.DataFrame, y: str, xs: list[str]) -> dict:
    des = cm.Design(d)
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    r = des.ols(d[y].to_numpy().astype(np.float64), X, xs)
    out = {k: [round(v[0], 3), round(v[1], 3)] for k, v in r.items()
           if not k.startswith("_") and (k.startswith("ch_") or k.startswith("nx_"))}
    out["_n"] = des.n
    out["_mean"] = float(d[y].mean())
    del des, X
    gc.collect()
    return out


def raw_bands(d: pl.DataFrame, y: str, col: str) -> list:
    rows = []
    for lo, hi in EDGES + [(200, 1e9)]:
        s = d.filter((pl.col(col) >= lo) & (pl.col(col) < hi))
        rows.append([f"{lo}-{hi if hi < 1e8 else '+'}", s.height, round(float(s[y].mean()), 3)])
    return rows


def main() -> int:
    tc.mem_wait("froth", need=3.0)
    d, cs = frame()
    tc.log(f"[froth] {d.height} rows")
    ctrl = DESIGN + ["counsel"]
    chb = [f"ch_{lo}_{hi}" for lo, hi in EDGES]
    nxb = [f"nx_{lo}_{hi}" for lo, hi in EDGES]
    out = {"registrations": {}, "debut_owners": {}}
    for y in ["surv", "acq100", "acq_est100"]:
        out["registrations"][y] = {"class_hub": fit(d, y, chb + ctrl), "national": fit(d, y, nxb + ctrl),
                                   "raw_class_hub": raw_bands(d, y, "d_classhub")}
        tc.log(f"[froth] {y} done")
    # debut owners filed 2001-2007: growth, Form D, listing
    g = d.select("owner_key", "fy").group_by("owner_key").agg(pl.col("fy").sort().alias("fys"))
    deb = d.filter((pl.col("prior") == 0) & pl.col("fy").is_between(2001, 2007)).unique("owner_key", keep="first")
    deb = deb.join(g, on="owner_key", how="left")
    later = deb.select("serial_number", "fy", "fys").explode("fys").filter(
        (pl.col("fys") > pl.col("fy")) & (pl.col("fys") <= pl.col("fy") + 10)).group_by("serial_number").len()
    deb = deb.join(later.rename({"len": "n_later"}), on="serial_number", how="left").with_columns(
        pl.col("n_later").fill_null(0))
    fm = pl.read_parquet(PROC / "funding_owner_match.parquet", columns=["norm", "first_formd_date", "ipo_date"]) \
        .unique("norm")
    deb = deb.join(fm, left_on="owner_key", right_on="norm", how="left")
    deb = deb.with_columns(
        (100 * (pl.col("n_later") >= 5).cast(pl.Float64)).alias("grew5"),
        (100 * (pl.col("first_formd_date").is_not_null() & (pl.col("first_formd_date").dt.year() >= pl.col("fy")))
         .fill_null(False).cast(pl.Float64)).alias("formd100"),
        (100 * (pl.col("ipo_date").is_not_null() & (pl.col("ipo_date").dt.year() >= pl.col("fy")))
         .fill_null(False).cast(pl.Float64)).alias("ipo100"))
    out["debut_owners"]["n"] = deb.height
    out["debut_owners"]["matched_to_funding_file"] = float(deb["first_formd_date"].is_not_null().mean())
    for y in ["surv", "grew5", "formd100", "ipo100"]:
        out["debut_owners"][y] = {"class_hub": fit(deb, y, chb + ctrl), "national": fit(deb, y, nxb + ctrl),
                                  "raw_class_hub": raw_bands(deb, y, "d_classhub")}
        tc.log(f"[froth] debut {y} done")
    out["centres"] = cs
    (RES / "review_froth.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
