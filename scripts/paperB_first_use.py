"""Entry order dated by first use instead of filing, for "When Does It Pay to Be Early?" (robustness for Section 4.7).

The paper dates a mark's entry into a named new product by its filing year and the product's arrival in a class by the first
filing year with at least five applications using its words. Here both are dated by the sworn date of first use in commerce
for the class (first use anywhere when commerce is blank). A first-use date that is more than five years before filing usually
belongs to an older mark that added goods, so it does not date entry into the new product; those claims are left out of both the
arrival years and the comparison (shown separately).

Stage 1 (cheap): arrival years by first use and each frame mark's years since arrival -> data/processed/paperB_first_use.parquet
Stage 2: the paper's entry-order model on the same rows, dated both ways -> paper/results/paperB_first_use.json
Usage: python scripts/paperB_first_use.py [build|fit|all]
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
import hypothesis_battery as hb  # noqa: E402

PROC, RES = REPO / "data" / "processed", REPO / "paper" / "results"
OUT, JS = PROC / "paperB_first_use.parquet", RES / "paperB_first_use.json"
CLASSES = [f"{i:03d}" for i in range(1, 46)]
EARLY = 5    # first use more than five years before filing: not a date of entry into the product


def log(m):
    print(m, file=sys.stderr, flush=True)


def build():
    fu = pl.read_parquet(PROC / "first_use.parquet").rename({"intl_class": "cls"}).with_columns(
        pl.when(pl.col("first_use_commerce").str.slice(0, 4).cast(pl.Int32, strict=False) >= 1800)
        .then(pl.col("first_use_commerce").str.slice(0, 4).cast(pl.Int32, strict=False))
        .otherwise(pl.col("first_use_anywhere").str.slice(0, 4).cast(pl.Int32, strict=False)).alias("fu"),
        pl.col("filing_date").str.slice(0, 4).cast(pl.Int32, strict=False).alias("fy")).filter(pl.col("fu").is_between(1800, 2026))
    fu = fu.with_columns((pl.col("fy") - pl.col("fu") <= EARLY).alias("credible")).unique(["serial_number", "cls"]).select(
        "serial_number", "cls", "fu", "credible")
    arr = []
    for c in CLASSES:
        d = pl.read_parquet(PROC / f"tm_class{c}.parquet", columns=["serial_number", "goods_services"]).unique("serial_number").with_columns(
            pl.col("goods_services").fill_null("").str.to_lowercase().alias("gs")).drop("goods_services")
        d = d.with_columns([pl.col("gs").str.contains(p).alias(f"v_{n}") for n, p in hb.VOCAB.items()]).drop("gs")
        d = d.join(fu.filter((pl.col("cls") == c) & pl.col("credible")).select("serial_number", "fu"), on="serial_number", how="inner")
        for n in hb.VOCAB:
            yr = d.filter(pl.col(f"v_{n}")).group_by("fu").len().filter(pl.col("len") >= hb.ARRIVE_MIN)["fu"].min()
            arr.append({"cls": c, "vocab": n, "arrive_fu": yr})
        log(f"  arrivals {c}")
        del d
        gc.collect()
    A = pl.DataFrame(arr)
    old = pl.read_parquet(PROC / "battery_vocab_arrivals.parquet").rename({"arrive": "arrive_fy"})
    A = A.join(old, on=["cls", "vocab"], how="left")
    fr = pl.read_parquet(PROC / "paperB_frame_app.parquet", columns=["serial_number", "cls", "fy", "anyvocab", "yrs_since_arrival"])
    V = pl.read_parquet(PROC / "paperB_vocab_app.parquet")
    k = fr.join(V, on="serial_number", how="left").join(fu, on=["serial_number", "cls"], how="left")
    for n in hb.VOCAB:
        k = k.join(A.filter(pl.col("vocab") == n).select("cls", pl.col("arrive_fu").cast(pl.Int64).alias(f"a_{n}")), on="cls", how="left")
    k = k.with_columns(pl.min_horizontal([pl.when(pl.col(f"v_{n}")).then(pl.col("fu").cast(pl.Int64) - pl.col(f"a_{n}")) for n in hb.VOCAB]).alias("ysa_fu"))
    out = k.select("serial_number", "fu", pl.col("credible").fill_null(False), "ysa_fu")
    assert out.height == fr.height
    out.write_parquet(OUT)
    a = A.drop_nulls("arrive_fu").drop_nulls("arrive_fy")
    S = {"arrivals": a.height, "arrival_fu_minus_fy": {"mean": float((a["arrive_fu"] - a["arrive_fy"]).mean()),
                                                         "median": float((a["arrive_fu"] - a["arrive_fy"]).median()),
                                                         "share_earlier": float((a["arrive_fu"] < a["arrive_fy"]).mean())},
         "frame_vocab_marks": int(k["anyvocab"].sum()), "credible_share_vocab_marks": float(k.filter(pl.col("anyvocab"))["credible"].fill_null(False).mean()),
         "arrivals_table": A.sort("vocab", "cls").rows()}
    JS.write_text(json.dumps({"build": S}, indent=1, default=str))
    log(json.dumps({x: y for x, y in S.items() if x != "arrivals_table"}, indent=1))


def fit():
    import paperB_early_models as pm
    from paperB_early_models import AL, const_arr, design, rr, slim, lincomb, log as plog
    S = rr.Sample("all", "pub")
    F = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(OUT), on="serial_number", how="left", maintain_order="left")
    V = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(PROC / "paperB_vocab_app.parquet"), on="serial_number", how="left", maintain_order="left")
    D = S.D
    av = D["anyvocab"] > 0
    cred = F["credible"].fill_null(False).to_numpy()
    ysa_fu = F["ysa_fu"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ysa_fy = D["yrs_since_arrival"].astype(np.float64)
    vt = [(f"v_{n}", const_arr(V[f"v_{n}"].fill_null(False).cast(pl.Float64).to_numpy())) for n in hb.VOCAB]
    dims = ["cell", "cfy", "ct"]
    R = {}

    def go(tag, rows, ysa):
        lv = [ysa[rows] <= 1, (ysa[rows] > 1) & (ysa[rows] <= 5)]
        pio, fol = np.zeros(S.n), np.zeros(S.n)
        pio[rows], fol[rows] = lv[0], lv[1]
        P = [("pioneer", const_arr(pio)), ("follower", const_arr(fol))]
        r = rr.fit(S, S.sub(rows, dims), rows, "surv", P + vt + design(S), dims, report=["pioneer", "follower"])
        o = slim(r)
        o["n"] = int(len(rows))
        o["n_levels"] = [int(x.sum()) for x in lv] + [int(len(rows) - sum(int(x.sum()) for x in lv))]
        o["mean_y"] = float(D["surv"][rows].astype(np.float64).mean())
        R[tag] = o
        c = o["coef"]
        se = lambda v: next((round(x, 2) for k, x in v.items() if k.startswith("se_")), None)  # noqa: E731
        log(f"  {tag}: n {o['n']:,} levels {o['n_levels']} pioneer {c['pioneer']['b']:+.2f} ({se(c['pioneer'])}) follower {c['follower']['b']:+.2f} ({se(c['follower'])})")

    base = av & np.isfinite(ysa_fy)
    go("filing_dates_paper_rows", np.flatnonzero(base), ysa_fy)
    both = base & cred & np.isfinite(ysa_fu)
    go("filing_dates_same_rows", np.flatnonzero(both), ysa_fy)
    go("first_use_dates", np.flatnonzero(both), ysa_fu)
    allfu = av & np.isfinite(ysa_fu)
    go("first_use_dates_all_claims", np.flatnonzero(allfu), ysa_fu)
    grp = {"invention": hb.INVENTION, "consumer": hb.CONSUMER, "gpt": hb.GPT}
    for g, names in grp.items():
        gv = np.zeros(S.n, dtype=bool)
        for n in names:
            gv |= V[f"v_{n}"].fill_null(False).to_numpy()
        go(f"first_use_{g}", np.flatnonzero(both & gv), ysa_fu)
        go(f"filing_same_rows_{g}", np.flatnonzero(both & gv), ysa_fy)
    J = json.loads(JS.read_text())
    J["fit"] = R
    JS.write_text(json.dumps(J, indent=1, default=str))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("build", "all"):
        build()
    if what in ("fit", "all"):
        fit()
