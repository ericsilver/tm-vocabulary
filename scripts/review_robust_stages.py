"""Paper B review: the stages table (main.tex, Table "The two positions at each
stage") on single-class debut filings, with class-count controls, and with
standard errors clustered by class x debut year and two-way.

Reproduces staged_outcomes_table.py: one row per owner (raw owner name), the
owner's earliest scored filing; outcome ~ z_level + z_lean + log_len with
class x debut-year fixed effects; z_level = standardized atypicality
((KL past + KL future)/2), z_lean = standardized lead (KL past - KL future);
coefficients in points per SD. Published SEs are heteroskedasticity-robust (HC1);
with one row per owner that is the owner-clustered SE. Added here: SEs clustered
by class x debut year (the fixed-effect cell) and two-way by owner and cell.

Differences from staged_outcomes_table.py, for memory: the earliest filing is
taken per class first and then across classes (the same result); where an
owner's earliest filing is one multi-class application, the row of its lowest
class is kept (a stable sort; the original sort did not fix this tie).

Versions: pub (published specification), single (debut filings that name one
Nice class; z-scores from the full panel), ncls (plus log number of classes and
dummies for 2, 3, 4+ classes).

`python scripts/review_robust_stages.py ties` re-picks the class row of the
debut filings scored in two or more classes (lowest class, highest class, two
random draws) and refits the five stages, to show how much the published table
depends on that tie (part stages_ties.json).

Inputs : data/processed/tm_class*.parquet, rolling_surprise_class*.parquet,
         case_events.parquet, funding_owner_match.parquet
Output : data/processed/review_robust_parts/stages.json, stages_ties.json
         data/processed/review_robust_stages_panel.parquet (cache)
Memory : the panel step peaked at 4.7 GB (case events and the per-class
         owner-first rows); the ties step at about 2 GB.
"""
from __future__ import annotations

import gc
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_robust_common as rc  # noqa: E402
from review_robust_common import PROC, MultiwayOLS, log, slim  # noqa: E402

CLASSES = [f"{i:03d}" for i in range(1, 46)]
GATE_LO, GATE_HI = 4.0, 8.5
CACHE = PROC / "review_robust_stages_panel.parquet"
TEST = os.environ.get("STAGES_TEST")          # e.g. "034": one class, separate cache, for checking the code
if TEST:
    CLASSES = TEST.split(",")
    CACHE = PROC / "review_robust_stages_panel_test.parquet"


def panel() -> pl.DataFrame:
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    parts = []
    for cls in CLASSES:
        m = pl.read_parquet(PROC / f"tm_class{cls}.parquet",
                            columns=["serial_number", "filing_date", "registration_date", "owner_name",
                                     "goods_services", "status_code", "nice_classes"]).filter(
            pl.col("owner_name").is_not_null() & (pl.col("filing_date").fill_null("").str.len_chars() >= 8)
        ).with_columns(
            pl.col("filing_date").str.slice(0, 4).cast(pl.Int32, strict=False).alias("fyear"),
            pl.col("goods_services").str.len_chars().alias("gs_len"),
            pl.col("nice_classes").list.len().cast(pl.Int16).alias("n_cls"),
            pl.lit(cls).alias("nice_class")).drop("goods_services", "nice_classes", "filing_date")
        t = pl.read_parquet(PROC / f"rolling_surprise_class{cls}.parquet",
                            columns=["serial_number", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl"]
                            ).filter(pl.col("topic_dkl").is_finite())
        x = m.join(t, on="serial_number", how="inner")
        x = x.sort(["owner_name", "fyear", "serial_number"], maintain_order=True).unique(
            subset="owner_name", keep="first", maintain_order=True)
        parts.append(x)
        log(f"[panel] class {cls}: {x.height:,} owner-first rows")
        del m, t, x
        gc.collect()
    df = pl.concat(parts)
    del parts
    gc.collect()
    df = df.sort(["owner_name", "fyear", "serial_number"], maintain_order=True).unique(
        subset="owner_name", keep="first", maintain_order=True)
    log(f"[panel] {df.height:,} debut owners")
    reg = df.filter(pl.col("registration_date").fill_null("").str.len_chars() >= 8).select(
        "serial_number", pl.col("registration_date").str.strptime(pl.Date, "%Y%m%d", strict=False).alias("reg_d"))
    c8 = pl.scan_parquet(PROC / "case_events.parquet").filter(
        pl.col("code").is_in(["C8..", "C71T"]) & (pl.col("date") > 19000000)
    ).select("serial_number", "date").join(reg.lazy().select("serial_number"), on="serial_number", how="semi"
    ).collect().with_columns(
        pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False).alias("c8_d")).drop_nulls("c8_d")
    ages = reg.join(c8, on="serial_number", how="inner").with_columns(
        ((pl.col("c8_d") - pl.col("reg_d")).dt.total_days() / 365.25).alias("age")).with_columns(
        ((pl.col("age") >= GATE_LO) & (pl.col("age") < GATE_HI)).alias("f1")).group_by("serial_number").agg(
        pl.col("f1").max().alias("failed1"))
    reg = reg.join(ages, on="serial_number", how="left").with_columns(
        (~pl.col("failed1").fill_null(False)).cast(pl.Int8).alias("passed_gate"),
        pl.col("reg_d").dt.year().alias("reg_year")).drop("failed1", "reg_d")
    df = df.join(reg, on="serial_number", how="left")
    fo = pl.read_parquet(PROC / "funding_owner_match.parquet")
    funded = set(fo["owner_name"].to_list())
    la = fo.with_columns(pl.col("ipo_date").cast(pl.Utf8), pl.col("first_formd_date").cast(pl.Utf8)).filter(
        (pl.col("in_8a") == 1) & pl.col("ipo_date").is_not_null() & pl.col("first_formd_date").is_not_null()
        & (pl.col("ipo_date") > pl.col("first_formd_date")))
    listed_after = set(la["owner_name"].to_list())
    df = df.with_columns(
        (pl.col("registration_date").fill_null("").str.len_chars() >= 8).cast(pl.Int8).alias("registered"),
        pl.when(pl.col("status_code") == "800").then(1).when(pl.col("status_code").is_in(["710", "900"]))
        .then(0).otherwise(None).cast(pl.Int8).alias("passed_gate2"),
        pl.col("owner_name").is_in(list(funded)).cast(pl.Int8).alias("funded"),
        pl.col("owner_name").is_in(list(listed_after)).cast(pl.Int8).alias("listed_after_funding"),
        ((pl.col("topic_kl_vs_past") + pl.col("topic_kl_vs_future")) / 2).alias("atyp"),
        pl.col("gs_len").fill_null(0).cast(pl.Float64).log1p().alias("log_len"))
    df = df.with_columns(
        ((pl.col("atyp") - pl.col("atyp").mean()) / pl.col("atyp").std(ddof=0)).alias("z_level"),
        ((pl.col("topic_dkl") - pl.col("topic_dkl").mean()) / pl.col("topic_dkl").std(ddof=0)).alias("z_lean"),
        (pl.col("nice_class") + "_" + pl.col("fyear").cast(pl.Utf8)).alias("cell"),
        pl.col("n_cls").fill_null(1).clip(1, 99))
    df = df.with_columns(
        pl.col("n_cls").cast(pl.Float64).log().alias("log_ncls"),
        (pl.col("n_cls") == 2).cast(pl.Float64).alias("ncls2"),
        (pl.col("n_cls") == 3).cast(pl.Float64).alias("ncls3"),
        (pl.col("n_cls") >= 4).cast(pl.Float64).alias("ncls4p"))
    df = df.select("owner_name", "serial_number", "nice_class", "fyear", "cell", "n_cls", "log_ncls", "ncls2",
                   "ncls3", "ncls4p", "z_level", "z_lean", "log_len", "registered", "passed_gate",
                   "passed_gate2", "reg_year", "funded", "listed_after_funding")
    df.write_parquet(CACHE)
    return df


def lpm(df: pl.DataFrame, y: str, xs: list[str]) -> dict:
    d = df.select([y, "cell", "owner_name"] + xs).drop_nulls()
    d = d.filter(pl.all_horizontal([pl.col(c).is_finite() for c in xs]))
    if d.height < 500:
        return {"skipped": "too few", "n": d.height}
    X = np.column_stack([d[c].cast(pl.Float64).to_numpy() for c in xs])
    yv = 100.0 * d[y].cast(pl.Float64).to_numpy()
    cell = rc.recode(d["cell"].cast(pl.Categorical).to_physical().to_numpy())[0]
    own = np.arange(d.height)          # one row per owner name: owner clusters are rows (HC1)
    m = MultiwayOLS(cell, own, {"cell": cell}, chunk=400_000)
    r = m.fit(yv, lambda ix: X[ix], xs)
    o = slim(r)
    o["base_rate_pct"] = float(yv.mean())
    o["n_cells"] = int(cell.max()) + 1
    return o


def ties() -> dict:
    """The published panel picks an owner's earliest filing with an unstable sort; when that filing is one
    multi-class application it appears once per class file, with class-specific scores and fixed-effect
    cell, and which row is kept is not fixed. Re-pick it four ways (lowest class, highest class, two random
    draws) and refit the five stages under the published specification."""
    df = pl.read_parquet(CACHE)
    multi = df.filter(pl.col("n_cls") >= 2).select("serial_number")
    cand = []
    for cls in CLASSES:
        t = pl.scan_parquet(PROC / f"rolling_surprise_class{cls}.parquet").select(
            "serial_number", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl").filter(
            pl.col("topic_dkl").is_finite()).join(multi.lazy(), on="serial_number", how="semi").collect()
        cand.append(t.unique("serial_number").with_columns(pl.lit(cls).alias("nice_class")))
    cand = pl.concat(cand)
    n_c = cand.group_by("serial_number").len()
    out = {"debut_multiclass": multi.height,
           "debut_scored_in_2plus_classes": int((n_c["len"] >= 2).sum())}
    rng = np.random.default_rng(31)
    cand = cand.with_columns(pl.Series("u1", rng.random(cand.height)), pl.Series("u2", rng.random(cand.height)))
    picks = {"lowest class": cand.sort("nice_class").unique("serial_number", keep="first", maintain_order=True),
             "highest class": cand.sort("nice_class", descending=True).unique("serial_number", keep="first",
                                                                                maintain_order=True),
             "random draw 1": cand.sort("u1").unique("serial_number", keep="first", maintain_order=True),
             "random draw 2": cand.sort("u2").unique("serial_number", keep="first", maintain_order=True)}
    base = df.select("owner_name", "serial_number", "fyear", "log_len", "registered", "passed_gate", "passed_gate2",
                     "reg_year", "funded", "listed_after_funding", "nice_class",
                     # scores of the row the cached panel kept are recovered below from its z-scores' sources
                     )
    raw = pl.concat([pl.scan_parquet(PROC / f"rolling_surprise_class{c}.parquet").select(
        "serial_number", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl").filter(
        pl.col("topic_dkl").is_finite()).join(df.filter(pl.col("nice_class") == c).select("serial_number").lazy(),
                                              on="serial_number", how="semi").collect().unique("serial_number")
        .with_columns(pl.lit(c).alias("nice_class")) for c in CLASSES])
    base = base.join(raw, on=["serial_number", "nice_class"], how="left")
    xs = ["z_level", "z_lean", "log_len"]
    for tag, pk in picks.items():
        p = pk.select("serial_number", pl.col("nice_class").alias("nc2"), pl.col("topic_kl_vs_past").alias("p2"),
                      pl.col("topic_kl_vs_future").alias("f2"), pl.col("topic_dkl").alias("d2"))
        d = base.join(p, on="serial_number", how="left").with_columns(
            pl.coalesce("nc2", "nice_class").alias("nice_class"),
            pl.coalesce("p2", "topic_kl_vs_past").alias("kp"), pl.coalesce("f2", "topic_kl_vs_future").alias("kf"),
            pl.coalesce("d2", "topic_dkl").alias("dk")).with_columns(
            ((pl.col("kp") + pl.col("kf")) / 2).alias("atyp")).with_columns(
            ((pl.col("atyp") - pl.col("atyp").mean()) / pl.col("atyp").std(ddof=0)).alias("z_level"),
            ((pl.col("dk") - pl.col("dk").mean()) / pl.col("dk").std(ddof=0)).alias("z_lean"),
            (pl.col("nice_class") + "_" + pl.col("fyear").cast(pl.Utf8)).alias("cell"))
        reg = d.filter(pl.col("registered") == 1)
        st = {
            "Registered, of all filed": lpm(d, "registered", xs),
            "Passed the five-year proof, of registered":
                lpm(reg.filter(pl.col("reg_year").is_between(2002, 2018)), "passed_gate", xs),
            "Renewed at year ten, of those that passed":
                lpm(reg.filter((pl.col("passed_gate") == 1) & pl.col("reg_year").is_between(2002, 2013)),
                    "passed_gate2", xs),
            "Filed a private-offering notice, of registered":
                lpm(reg.filter(pl.col("fyear").is_between(2009, 2018)), "funded", xs),
            "Listed after the offering, of those that filed one":
                lpm(d.filter((pl.col("funded") == 1) & pl.col("fyear").is_between(2009, 2018)),
                    "listed_after_funding", xs)}
        out[tag] = {k: {x: v["coef"][x] for x in ("z_level", "z_lean")} for k, v in st.items() if "coef" in v}
        log(f"  ties {tag}: " + "; ".join(f"{k[:12]} {v['z_level']['b']:+.3f}/{v['z_lean']['b']:+.3f}"
                                          for k, v in out[tag].items()))
        del d, reg
        gc.collect()
    return out


def main() -> int:
    if "ties" in sys.argv[1:]:
        res = ties()
        res["_meta"] = {"peak_gb": rc.peak_gb()}
        rc.save_part("stages_ties", res)
        return 0
    t0 = time.time()
    df = panel()
    log(f"[stages] panel {df.height:,} rows; peak {rc.peak_gb():.2f} GB")
    out = {}
    for version in ("pub", "single", "ncls"):
        xs = ["z_level", "z_lean", "log_len"] + (rc.NCLS if version == "ncls" else [])
        base = df.filter(pl.col("n_cls") == 1) if version == "single" else df
        reg = base.filter(pl.col("registered") == 1)
        st = {
            "Registered, of all filed": lpm(base, "registered", xs),
            "Passed the five-year proof, of registered":
                lpm(reg.filter(pl.col("reg_year").is_between(2002, 2018)), "passed_gate", xs),
            "Renewed at year ten, of those that passed":
                lpm(reg.filter((pl.col("passed_gate") == 1) & pl.col("reg_year").is_between(2002, 2013)),
                    "passed_gate2", xs),
            "Filed a private-offering notice, of registered":
                lpm(reg.filter(pl.col("fyear").is_between(2009, 2018)), "funded", xs),
            "Listed after the offering, of those that filed one":
                lpm(base.filter((pl.col("funded") == 1) & pl.col("fyear").is_between(2009, 2018)),
                    "listed_after_funding", xs),
        }
        out[version] = st
        for k, v in st.items():
            if "coef" in v:
                c = v["coef"]
                log(f"  {version} {k[:30]:30s} n={v['info']['n']:>9,} atyp {c['z_level']['b']:+.3f} "
                    f"({c['z_level']['se_owner']:.3f}; cell {c['z_level']['se_cell']:.3f}) lead "
                    f"{c['z_lean']['b']:+.3f} ({c['z_lean']['se_owner']:.3f}; cell {c['z_lean']['se_cell']:.3f})")
    out["_meta"] = {"secs": time.time() - t0, "peak_gb": rc.peak_gb(), "n_panel": df.height,
                    "single_share": float((df["n_cls"] == 1).mean())}
    rc.save_part("stages_test" if TEST else "stages", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
