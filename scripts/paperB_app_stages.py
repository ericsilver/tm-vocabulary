"""The two positions at each stage of an offering's life, for applicants' first filings.

Panel: data/processed/paperB_stages_app.parquet (one row per applicant, the first scored filing). Multi-class first filings
are scored on the statement of the row's class (statement_scores.parquet), with that statement's length. Atypicality and lead
are centered percentiles within class x filing year, so a coefficient is the difference between the top and the bottom of the
class-year distribution, as in the registration-level tables. Class x filing-year fixed effects; log description length held;
one row per applicant, two-way clustering by applicant and class-year reduces to clustering by class-year.

Output: paper/results/paperB_app_stages.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_robust_common as rc  # noqa: E402
from review_robust_common import PROC, RES, MultiwayOLS, log, slim  # noqa: E402

OUT = RES / "paperB_app_stages.json"


def main():
    p = pl.read_parquet(PROC / "paperB_stages_app.parquet")
    st = (pl.read_parquet(PROC / "statement_scores.parquet", columns=["serial_number", "nice_class", "kp", "kf", "nvocab", "nchar"])
          .filter((pl.col("nvocab") > 0) & pl.col("kp").is_finite() & pl.col("kf").is_finite()).drop("nvocab"))
    p = p.join(st, on=["serial_number", "nice_class"], how="left")
    use = ((pl.col("n_cls") >= 2) & pl.col("kp").is_not_null()).fill_null(False)
    p = p.with_columns(use.alias("use")).with_columns(
        pl.when("use").then("kp").otherwise("topic_kl_vs_past").alias("P"), pl.when("use").then("kf").otherwise("topic_kl_vs_future").alias("F"),
        pl.when("use").then(pl.col("nchar").cast(pl.Float64).log1p()).otherwise(pl.col("log_len")).alias("log_len"),
        (pl.col("nice_class") + "_" + pl.col("fyear").cast(pl.Utf8)).alias("cell"))
    p = p.filter(pl.len().over("cell") >= 100)

    def pct(e):
        return (e.rank("average").over("cell") - 0.5) / e.count().over("cell") - 0.5
    p = p.with_columns(pct((pl.col("P") + pl.col("F")) / 2).alias("atyp"), pct(pl.col("P") - pl.col("F")).alias("lead"))
    info = {"applicants": p.height, "multi_class": int((p["n_cls"] >= 2).sum()), "scored_on_statement": int(p["use"].sum()),
            "fyear": [int(p["fyear"].min()), int(p["fyear"].max())]}
    log(str(info))
    reg = p.filter(pl.col("registered") == 1)
    F = pl.col("fyear")
    S = {
        "registered": (p.filter(F.is_between(1995, 2018)), "registered"),
        "proof": (reg.filter(pl.col("reg_year").is_between(2002, 2018)), "passed_gate"),
        "renewed": (reg.filter((pl.col("passed_gate") == 1) & pl.col("reg_year").is_between(2002, 2013)), "passed_gate2"),
        "offering": (reg.filter(F.is_between(2009, 2018)), "funded"),
        "listed": (p.filter((pl.col("funded") == 1) & F.is_between(2009, 2018)), "listed_after_funding"),
    }
    out = {"_info": info}
    for k, (d, y) in S.items():
        d = d.filter(pl.col(y).is_not_null())
        for tag, dd in (("all", d), ("single", d.filter(pl.col("n_cls") == 1))):
            X = np.column_stack([dd[c].cast(pl.Float64).to_numpy() for c in ("atyp", "lead", "log_len")])
            m = MultiwayOLS(dd["cell"].to_numpy(), dd["fkey"].to_numpy(), {"cell": dd["cell"].to_numpy()})
            r = m.fit(100.0 * dd[y].cast(pl.Float64).to_numpy(), lambda ix: X[ix], ["atyp", "lead", "log_len"])
            o = slim(r)
            o["mean_y"] = float(100 * dd[y].cast(pl.Float64).mean())
            out.setdefault(k, {})[tag] = o
            c = o["coef"]
            log(f"  {k:10s} {tag:6s} n={dd.height:>9,} mean {o['mean_y']:.2f} atyp {c['atyp']['b']:+.3f} ({c['atyp']['se_2way_cell']:.3f}) "
                f"lead {c['lead']['b']:+.3f} ({c['lead']['se_2way_cell']:.3f})")
    OUT.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
