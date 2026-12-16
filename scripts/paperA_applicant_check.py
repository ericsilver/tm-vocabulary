"""Do Paper A's owner-dependent estimates change when a registration belongs to its applicant and not its current owner?

Re-estimates, with the production scores and the published specifications:
  gate  the five-year-declaration regressions (gate_decisive_regression.py): standard errors clustered by the applicant and the
        owner filing count rebuilt on the applicant, first as published (all of the owner's registrations in the frame) and
        then as applications filed on earlier days only
        Each set is also fitted without the attorney-of-record control.
  sec   the SEC-reporting table (debut_edgar_substantiate.py): first filings of applicants and not of current owners
Nothing in paper/split/A_qss is read or changed. Output: paper/results/paperA_applicant_check.json
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import debut_edgar_substantiate as de  # noqa: E402
import gate_decisive_regression as gd  # noqa: E402

PROC, RES = gd.PROC, REPO / "paper" / "results"
KEYS = PROC / "applicant_filings.parquet"
OUT = RES / "paperA_applicant_check.json"


def save(k, v):
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d[k] = v
    OUT.write_text(json.dumps(d, indent=1))


def gate():
    df = gd.build_frame().drop("owner_name", "c8_d", "c8_age", "reg_d", "owner_country")
    gc.collect()
    k = (pl.scan_parquet(KEYS).select("serial_number", "fkey", "prior_date").join(df.lazy().select("serial_number"), on="serial_number", how="semi")
         .collect(engine="streaming").unique("serial_number"))
    df = df.join(k, on="serial_number", how="left").with_columns(pl.coalesce("fkey", "owner_key").alias("fkey"), pl.col("prior_date").fill_null(0))
    del k
    df = df.with_columns(pl.len().over("fkey").cast(pl.Float64).log1p().alias("n_frame"), pl.col("prior_date").cast(pl.Float64).log1p().alias("n_before"),
                         *[(pl.col("q") == qq).cast(pl.Float64).alias(f"q{qq + 1}") for qq in range(1, 5)],
                         *[pl.col(c).cast(pl.Float64) for c in ("has_attorney", "itu", "basis_44e", "basis_66a", "dom_us", "dom_cn")])
    q = ["q2", "q3", "q4", "q5"]
    c = ["has_attorney", "itu", "log_len", "log_owner_n", "dom_us", "dom_cn", "basis_44e", "basis_66a"]
    out = {}
    for tag, key, cnt in (("published", "owner_key", "log_owner_n"), ("applicant", "fkey", "n_frame"), ("applicant_earlier_only", "fkey", "n_before")):
        d = df.with_columns(pl.col(key).alias("owner_key"), pl.col(cnt).alias("log_owner_n"))
        s = [gd.lpm_fe_cluster(d, q, "1_FE_only"), gd.lpm_fe_cluster(d, q + c, "2_FE_controls"),
             gd.lpm_fe_cluster(d, ["z"] + c, "7_z_FE_controls"),
             gd.lpm_fe_cluster(d.filter(pl.col("has_attorney") == 1), q + c[1:], "3_counsel_only"),
             gd.lpm_fe_cluster(d.filter((pl.col("has_attorney") == 1) & (pl.col("dom_us") == 1)), q + c[1:4], "4_counsel_US_only"),
             gd.lpm_fe_cluster(d.filter(pl.col("has_attorney") == 0), q + c[1:], "5_self_filed_only")]
        # the attorney of record is the one on file when the data were extracted, which surviving owners update; drop it
        nc = [x for x in c if x != "has_attorney"]
        s += [gd.lpm_fe_cluster(d, q + nc, "2b_FE_controls_without_attorney"), gd.lpm_fe_cluster(d, ["z"] + nc, "7b_z_without_attorney"),
              gd.lpm_fe_cluster(d.filter(pl.col("dom_us") == 1), q + nc[:3], "4b_US_without_attorney")]
        out[tag] = {x["label"]: {"n": x["n"], "owners": x["n_owners"], **{v: x["coef"][v] for v in ("q5", "z") if v in x["coef"]}} for x in s}
        del d
        gc.collect()
    save("gate", out)


def sec():
    k = pl.read_parquet(KEYS, columns=["serial_number", "akey", "fkey", "fdate", "reg"])
    sn = (pl.read_parquet(PROC / "uspto_sec_crosswalk.parquet").select(gd.norm_owner(pl.col("owner_name")).alias("akey")).unique())
    keys = k.join(sn, on="akey", how="semi").select("fkey").unique()          # an applicant with any matched name
    first = k.with_columns(pl.col("fdate").min().over("fkey").alias("d0")).filter(pl.col("fdate") == pl.col("d0"))
    first = first.filter(pl.col("fdate").is_between(de.FILE_LO * 10000, de.FILE_HI * 10000 + 1231)).select("serial_number", "fkey", "fdate", "reg")
    del k
    gc.collect()
    rows = []
    for cls in de.all_classes():
        t = pl.read_parquet(PROC / f"rolling_surprise_class{cls}.parquet").filter(
            pl.col("topic_dkl").is_finite() & pl.col("topic_kl_vs_past").is_finite() & pl.col("topic_kl_vs_future").is_finite()).select(
            "serial_number", "topic_dkl", "topic_kl_vs_past", "topic_kl_vs_future")
        g = pl.read_parquet(PROC / f"tm_class{cls}.parquet", columns=["serial_number", "goods_services"]).with_columns(
            pl.col("goods_services").fill_null("").str.len_chars().alias("gs_len")).drop("goods_services").unique("serial_number")
        rows.append(first.join(t, on="serial_number", how="inner").join(g, on="serial_number", how="inner").with_columns(pl.lit(cls).alias("cls")))
    df = pl.concat(rows).sort("cls", "serial_number").unique(subset="serial_number", keep="first", maintain_order=True)
    df = df.sort("serial_number").unique(subset="fkey", keep="first", maintain_order=True)
    n_debut = df.height
    df = df.join(keys.with_columns(pl.lit(True).alias("in_sec")), on="fkey", how="left").with_columns(
        pl.col("in_sec").fill_null(False), (pl.col("fdate") // 10000).alias("fy"))
    reg = df.filter(pl.col("reg").is_not_null()).with_columns(
        pl.format("{}_{}", pl.col("cls"), pl.col("fy")).alias("cell"), (pl.col("gs_len").cast(pl.Float64) + 1).log().alias("log_len"),
        (0.5 * (pl.col("topic_kl_vs_past") + pl.col("topic_kl_vs_future"))).alias("topic_atyp")).filter(pl.len().over("cell") >= 100)
    for col, tag in (("topic_kl_vs_past", "p"), ("topic_kl_vs_future", "r"), ("topic_dkl", "d"), ("topic_atyp", "a")):
        reg = reg.sort(["cell", col, "fkey"]).with_columns(
            ((pl.col(col).rank("ordinal").over("cell") - 1) * 5 // pl.len().over("cell")).cast(pl.Int8).alias(f"q_{tag}"),
            ((pl.col(col) - pl.col(col).mean().over("cell")) / pl.col(col).std().over("cell")).alias(f"z_{tag}"))
    reg = reg.with_columns([(pl.col(f"q_{t}") == q).cast(pl.Float64).alias(f"{t}q{q + 1}") for t in ("a", "d") for q in range(1, 5)]
                           + [pl.col("z_d").abs().alias("abs_zd")])
    s = {"A2": de.lpm_fe(reg, ["aq2", "aq3", "aq4", "aq5", "log_len"], "A2"),
         "B3": de.lpm_fe(reg, ["dq2", "dq3", "dq4", "dq5", "log_len", "z_p", "z_r"], "B3"),
         "C": de.lpm_fe(reg, ["abs_zd", "z_d", "log_len"], "C")}
    s["first_filings"] = n_debut
    save("sec", s)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["gate", "sec"]:
        {"gate": gate, "sec": sec}[s]()
