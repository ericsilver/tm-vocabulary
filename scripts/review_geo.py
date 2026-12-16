"""Distance from business centres, and owners who move: a first look.

US-domiciled registrations 2002-2018 with a geocoded applicant ZIP (owner_ll).

  nexus     : the ten national centres of filing are the 0.25-degree cells with
              the most US registrations, taken greedily with 150 miles between
              them. Each registration gets its distance to the nearest centre and
              to the leading cell of its own class in its filing period
              (1995-99, ..., 2015-19); survival is regressed on distance bands,
              with and without the log number of registrations filed from the
              same cell in the period (local density), with atypicality, lead,
              design controls, class x registration-year FE, owner-clustered SEs.
              The bands are then interacted with atypicality and lead.
  movers    : owners with registrations filed in two or more years. The owner's
              place in a year is the median coordinate of that year's filings. A
              move is a change of more than 50 miles between consecutive filing
              years; a clean move is a single move with every earlier year near
              the old place and every later year near the new one. For clean
              movers: direction relative to the national centres and to their
              class's leading cell, and the change in cell-adjusted survival
              from before to after, against the same split at the median year
              for owners who never move.

Owner identity is the normalized name, so two owners with one name can look
like a mover; clean moves and names of 12+ characters limit that.

Output: paper/results/review_geo.json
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
import teece_common as tc  # noqa: E402

PROC, RES = cm.PROC, cm.RES
DESIGN = ["log_len", "log_owner_n", "basis_44e", "basis_66a"]
OUT = RES / "review_geo.json"
R_MI = 3958.8


def hav(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi, dl = p2 - p1, np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * R_MI * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load() -> pl.DataFrame:
    d = pl.read_parquet(PROC / "review_frame.parquet",
                        columns=["serial_number", "cls", "cell", "owner_key", "surv", "lead", "atyp", "counsel"]
                        + DESIGN)
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "fy", "dom_us"])
    ll = pl.read_parquet(PROC / "owner_ll.parquet", columns=["serial_number", "owner_city", "owner_state", "lat", "lon"])
    d = d.join(b, on="serial_number", how="left").join(ll, on="serial_number", how="left")
    d = d.filter(pl.col("dom_us").fill_null(False) & pl.col("lat").is_not_null()
                 & pl.col("lat").is_between(18, 72) & pl.col("lon").is_between(-180, -60))
    return d.with_columns(
        (pl.col("lat") / 0.25).round().cast(pl.Int32).alias("gy"),
        (pl.col("lon") / 0.25).round().cast(pl.Int32).alias("gx"),
        (pl.col("fy").clip(1995, 2019) // 5 * 5).alias("period"))


def centres(d: pl.DataFrame, k: int = 10, sep: float = 150.0) -> list[dict]:
    g = (d.group_by("gy", "gx").agg(pl.len().alias("n"), pl.col("owner_city").mode().first().alias("city"),
                                    pl.col("owner_state").mode().first().alias("state"))
         .sort("n", descending=True))
    out = []
    for gy, gx, n, city, st in g.iter_rows():
        la, lo = gy * 0.25, gx * 0.25
        if all(hav(la, lo, c["lat"], c["lon"]) > sep for c in out):
            out.append({"lat": la, "lon": lo, "n": int(n), "label": f"{city}, {st}"})
        if len(out) == k:
            break
    tot = d.height
    for c in out:
        c["share_within_50mi"] = float((hav(d["lat"].to_numpy(), d["lon"].to_numpy(), c["lat"], c["lon"])
                                        <= 50).mean())
    return out


def bands(dist: pl.Expr, prefix: str) -> list[pl.Expr]:
    cuts = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200)]
    return [((dist >= lo) & (dist < hi)).cast(pl.Float64).alias(f"{prefix}_{lo}_{hi}") for lo, hi in cuts]


def fit(d: pl.DataFrame, xs: list[str]) -> dict:
    des = cm.Design(d)
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    r = des.ols(d["surv"].to_numpy().astype(np.float64), X, xs)
    out = {k: [round(v[0], 3), round(v[1], 3)] for k, v in r.items() if not k.startswith("_") and k not in DESIGN}
    out["_n"] = des.n
    del des, X
    gc.collect()
    return out


def nexus(d: pl.DataFrame) -> tuple[dict, pl.DataFrame]:
    cs = centres(d)
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    dn = np.min(np.column_stack([hav(lat, lon, c["lat"], c["lon"]) for c in cs]), axis=1)
    # own class's leading cell in the filing period
    top = (d.group_by("cls", "period", "gy", "gx").agg(pl.len().alias("n"))
           .sort("n", descending=True).group_by("cls", "period").first()
           .rename({"gy": "hy", "gx": "hx", "n": "hub_n"}))
    d = d.with_columns(pl.Series("d_nexus", dn)).join(top, on=["cls", "period"], how="left")
    d = d.with_columns(pl.Series("d_classhub", hav(lat, lon, d["hy"].to_numpy() * 0.25, d["hx"].to_numpy() * 0.25)))
    dens = d.group_by("gy", "gx", "period").agg(pl.len().alias("cell_n"))
    d = d.join(dens, on=["gy", "gx", "period"], how="left").with_columns(
        pl.col("cell_n").cast(pl.Float64).log().alias("log_density"))
    d = d.with_columns(*bands(pl.col("d_nexus"), "nx"), *bands(pl.col("d_classhub"), "ch"),
                       (pl.col("atyp") * pl.col("lead")).alias("atyp_x_lead"),
                       (pl.col("d_classhub") < 50).cast(pl.Float64).alias("near_classhub"),
                       (pl.col("d_nexus") < 25).cast(pl.Float64).alias("near_nexus"))
    d = d.with_columns((pl.col("near_classhub") * pl.col("atyp")).alias("near_ch_x_atyp"),
                       (pl.col("near_classhub") * pl.col("lead")).alias("near_ch_x_lead"),
                       (pl.col("near_nexus") * pl.col("atyp")).alias("near_nx_x_atyp"),
                       (pl.col("near_nexus") * pl.col("lead")).alias("near_nx_x_lead"))
    base = ["atyp", "lead", "atyp_x_lead"] + DESIGN
    nxb = [c for c in d.columns if c.startswith("nx_")]
    chb = [c for c in d.columns if c.startswith("ch_")]
    surv_band = lambda col, edges: [  # noqa: E731
        {"band": f"{lo}-{hi}", "share": float(((d[col] >= lo) & (d[col] < hi)).mean()),
         "survival_raw": float(d.filter((pl.col(col) >= lo) & (pl.col(col) < hi))["surv"].mean())}
        for lo, hi in edges]
    edges = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200), (200, 1e9)]
    out = {"centres": cs, "n": d.height,
           "bands_nexus": surv_band("d_nexus", edges), "bands_classhub": surv_band("d_classhub", edges),
           "m_nexus": fit(d, base + nxb), "m_nexus_density": fit(d, base + nxb + ["log_density"]),
           "m_classhub": fit(d, base + chb), "m_classhub_density": fit(d, base + chb + ["log_density"]),
           "m_both_counsel": fit(d, base + nxb + chb + ["log_density", "counsel"]),
           "m_interactions": fit(d, base + ["near_classhub", "near_ch_x_atyp", "near_ch_x_lead", "near_nexus",
                                            "near_nx_x_atyp", "near_nx_x_lead", "log_density"])}
    return out, d.select("serial_number", "owner_key", "fy", "cls", "cell", "surv", "lat", "lon", "d_nexus",
                         "d_classhub", "hy", "hx")


def movers(g: pl.DataFrame, cs: list[dict]) -> dict:
    g = g.filter(pl.col("owner_key").str.len_chars() >= 12)
    g = g.with_columns((pl.col("surv") - pl.col("surv").mean().over("cell")).alias("surv_adj"))
    oy = (g.group_by("owner_key", "fy").agg(pl.col("lat").median(), pl.col("lon").median(), pl.len().alias("k"))
          .sort("owner_key", "fy"))
    multi = oy.group_by("owner_key").agg(pl.len().alias("years")).filter(pl.col("years") >= 2)
    oy = oy.join(multi, on="owner_key", how="semi")
    oy = oy.with_columns(pl.col("lat").shift(1).over("owner_key").alias("plat"),
                         pl.col("lon").shift(1).over("owner_key").alias("plon"))
    step = hav(oy["lat"].to_numpy(), oy["lon"].to_numpy(), oy["plat"].fill_null(np.nan).to_numpy(),
               oy["plon"].fill_null(np.nan).to_numpy())
    oy = oy.with_columns(pl.Series("step", step).fill_nan(None))
    oy = oy.with_columns((pl.col("step") > 50).fill_null(False).alias("move"))
    per = oy.group_by("owner_key").agg(pl.col("move").sum().alias("n_moves"), pl.len().alias("years"),
                                       pl.col("fy").min().alias("y0"), pl.col("fy").max().alias("y1"))
    out = {"owners_multi_year": per.height, "owners_any_move": int((per["n_moves"] > 0).sum()),
           "share_any_move": float((per["n_moves"] > 0).mean()),
           "share_any_move_by_years": {str(k): round(v, 4) for k, v in
                                       per.group_by(pl.col("years").clip(2, 6)).agg((pl.col("n_moves") > 0).mean())
                                       .sort("years").iter_rows()}}
    # clean single moves
    one = per.filter(pl.col("n_moves") == 1).select("owner_key")
    o1 = oy.join(one, on="owner_key", how="semi")
    my = o1.filter(pl.col("move")).select("owner_key", pl.col("fy").alias("move_year"),
                                          pl.col("plat").alias("lat0"), pl.col("plon").alias("lon0"),
                                          pl.col("lat").alias("lat1"), pl.col("lon").alias("lon1"))
    o1 = o1.join(my, on="owner_key")
    before = o1["fy"].to_numpy() < o1["move_year"].to_numpy()
    d_old = hav(o1["lat"].to_numpy(), o1["lon"].to_numpy(), o1["lat0"].to_numpy(), o1["lon0"].to_numpy())
    d_new = hav(o1["lat"].to_numpy(), o1["lon"].to_numpy(), o1["lat1"].to_numpy(), o1["lon1"].to_numpy())
    o1 = o1.with_columns(pl.Series("ok", np.where(before, d_old <= 50, d_new <= 50)))
    clean = o1.group_by("owner_key").agg(pl.col("ok").all()).filter(pl.col("ok")).select("owner_key")
    my = my.join(clean, on="owner_key", how="semi")

    def dn(la, lo):
        return np.min(np.column_stack([hav(la, lo, c["lat"], c["lon"]) for c in cs]), axis=1)
    my = my.with_columns(pl.Series("dn0", dn(my["lat0"].to_numpy(), my["lon0"].to_numpy())),
                         pl.Series("dn1", dn(my["lat1"].to_numpy(), my["lon1"].to_numpy())),
                         pl.Series("dist", hav(my["lat0"].to_numpy(), my["lon0"].to_numpy(),
                                               my["lat1"].to_numpy(), my["lon1"].to_numpy())))
    # the owner's main class hub in the move year
    main = (g.group_by("owner_key", "cls").agg(pl.len().alias("n")).sort("n", descending=True)
            .group_by("owner_key").first().select("owner_key", pl.col("cls").alias("main_cls")))
    hubs = (g.with_columns((pl.col("fy").clip(1995, 2019) // 5 * 5).alias("period"))
            .group_by("cls", "period").agg(pl.col("hy").first(), pl.col("hx").first()))
    my = (my.join(main, on="owner_key", how="left")
          .with_columns((pl.col("move_year").clip(1995, 2019) // 5 * 5).alias("period"))
          .join(hubs, left_on=["main_cls", "period"], right_on=["cls", "period"], how="left"))
    hy, hx = my["hy"].to_numpy() * 0.25, my["hx"].to_numpy() * 0.25
    my = my.with_columns(pl.Series("dh0", hav(my["lat0"].to_numpy(), my["lon0"].to_numpy(), hy, hx)),
                         pl.Series("dh1", hav(my["lat1"].to_numpy(), my["lon1"].to_numpy(), hy, hx)))
    toward_nx = (my["dn1"] < my["dn0"] - 25)
    away_nx = (my["dn1"] > my["dn0"] + 25)
    toward_h = (my["dh1"] < my["dh0"] - 25)
    away_h = (my["dh1"] > my["dh0"] + 25)
    out.update({"clean_movers": my.height, "median_move_miles": float(my["dist"].median()),
                "toward_national_centre": float(toward_nx.mean()), "away_from_national_centre": float(away_nx.mean()),
                "toward_class_hub": float(toward_h.mean()), "away_from_class_hub": float(away_h.mean()),
                "start_within_25mi_of_centre": float((my["dn0"] <= 25).mean()),
                "end_within_25mi_of_centre": float((my["dn1"] <= 25).mean())})
    # pairs of origin and destination centres
    lab = [c["label"] for c in cs]

    def near(la, lo):
        dd = np.column_stack([hav(la, lo, c["lat"], c["lon"]) for c in cs])
        j = dd.argmin(1)
        return np.where(dd.min(1) <= 25, np.array(lab, dtype=object)[j], "elsewhere")
    o_lab, d_lab = near(my["lat0"].to_numpy(), my["lon0"].to_numpy()), near(my["lat1"].to_numpy(), my["lon1"].to_numpy())
    flows = pl.DataFrame({"from": o_lab.astype(str), "to": d_lab.astype(str)}).group_by("from", "to").len() \
        .sort("len", descending=True)
    out["top_flows"] = [dict(zip(flows.columns, r)) for r in flows.head(15).iter_rows()]
    net = {}
    for c in lab + ["elsewhere"]:
        net[c] = int((d_lab == c).sum() - (o_lab == c).sum())
    out["net_inflow_by_centre"] = net
    # survival before and after: movers vs never-movers split at their median year
    gm = g.join(my.select("owner_key", "move_year", toward_nx.alias("tw_nx"), toward_h.alias("tw_h")),
                on="owner_key", how="inner")
    gm = gm.with_columns((pl.col("fy") >= pl.col("move_year")).alias("post"))
    stay = per.filter(pl.col("n_moves") == 0).select("owner_key")
    gs = g.join(stay, on="owner_key", how="semi")
    gs = gs.with_columns((pl.col("fy") > pl.col("fy").median().over("owner_key")).alias("post"))

    def prepost(x: pl.DataFrame) -> dict:
        o = x.group_by("owner_key", "post").agg(pl.col("surv_adj").mean()).pivot(
            on="post", index="owner_key", values="surv_adj").drop_nulls()
        if o.height == 0:
            return {"owners": 0}
        diff = (o["true"] - o["false"]).to_numpy()
        return {"owners": int(len(diff)), "post_minus_pre": float(diff.mean()),
                "se": float(diff.std(ddof=1) / np.sqrt(len(diff)))}
    out["prepost_movers_all"] = prepost(gm)
    out["prepost_movers_toward_centre"] = prepost(gm.filter(pl.col("tw_nx")))
    out["prepost_movers_not_toward_centre"] = prepost(gm.filter(~pl.col("tw_nx")))
    out["prepost_movers_toward_class_hub"] = prepost(gm.filter(pl.col("tw_h")))
    out["prepost_never_movers"] = prepost(gs)
    # periphery to centre, centre to periphery, and moves into the Bay Area by tech owners
    od = my.select("owner_key", "main_cls", pl.Series("from_c", o_lab.astype(str)), pl.Series("to_c", d_lab.astype(str)),
                   pl.Series("to_bay", np.minimum(hav(my["lat1"].to_numpy(), my["lon1"].to_numpy(), 37.77, -122.42),
                                                  hav(my["lat1"].to_numpy(), my["lon1"].to_numpy(), 37.34, -121.89))
                             <= 50),
                   pl.Series("from_bay", np.minimum(hav(my["lat0"].to_numpy(), my["lon0"].to_numpy(), 37.77, -122.42),
                                                    hav(my["lat0"].to_numpy(), my["lon0"].to_numpy(), 37.34, -121.89))
                             <= 50))
    gmo = gm.join(od, on="owner_key", how="left")
    out["prepost_periphery_to_centre"] = prepost(gmo.filter((pl.col("from_c") == "elsewhere")
                                                            & (pl.col("to_c") != "elsewhere")))
    out["prepost_centre_to_periphery"] = prepost(gmo.filter((pl.col("from_c") != "elsewhere")
                                                            & (pl.col("to_c") == "elsewhere")))
    tech = pl.col("main_cls").is_in(["009", "042", "035", "038"])
    out["prepost_tech_into_bay_area"] = prepost(gmo.filter(tech & pl.col("to_bay") & ~pl.col("from_bay")))
    out["prepost_tech_other_moves"] = prepost(gmo.filter(tech & ~(pl.col("to_bay") & ~pl.col("from_bay"))))
    gst = gs.join(main, on="owner_key", how="left")
    out["prepost_tech_never_movers"] = prepost(gst.filter(tech))
    return out


def main() -> int:
    tc.mem_wait("geo", need=3.0)
    d = load()
    tc.log(f"[geo] {d.height} US geocoded registrations")
    res = {}
    res["nexus"], g = nexus(d)
    del d
    gc.collect()
    OUT.write_text(json.dumps(res, indent=1, default=float))
    res["movers"] = movers(g, res["nexus"]["centres"])
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
