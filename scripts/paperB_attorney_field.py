"""How the attorney listed in the US case file relates to the outcome.

The case file holds one attorney name, the one on file when the data were extracted. Events ARAA and REAP record a change of
attorney. The check compares registrations that passed the five-year declaration with those that failed: the share that list an
attorney, and the share with a change of attorney after registration.
Output: paper/results/paperB_attorney_field.json
"""
import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
f = pl.read_parquet(P / "paperB_frame_app.parquet", columns=["serial_number", "reg_year", "surv", "china"])
c = pl.read_parquet(P / "review_robust_frame.parquet", columns=["serial_number", "counsel"])
k = pl.scan_parquet(P / "applicant_filings.parquet").select("serial_number", "reg").collect().unique("serial_number")
f = f.join(c, on="serial_number", how="left").join(k, on="serial_number", how="left")
ev = (pl.scan_parquet(P / "case_events.parquet").filter(pl.col("code").is_in(["ARAA", "REAP"]) & (pl.col("date") > 19000000))
      .select("serial_number", "date").join(f.lazy().select("serial_number", "reg"), on="serial_number", how="inner")
      .filter(pl.col("date") > pl.col("reg")).select("serial_number").unique().with_columns(pl.lit(True).alias("post")).collect(engine="streaming"))
f = f.join(ev, on="serial_number", how="left").with_columns(pl.col("post").fill_null(False), (pl.col("surv") == 100).alias("passed"),
                                                            (pl.col("reg_year") >= 2011).alias("late"))
agg = [pl.len().alias("n"), pl.col("counsel").mean().alias("lists_attorney"), pl.col("post").mean().alias("changed_after_registration")]
out = {"all": f.group_by("passed").agg(agg).sort("passed").to_dicts(),
       "by_period": f.group_by("late", "passed").agg(agg).sort("late", "passed").to_dicts(),
       "china_by_period": f.filter(pl.col("china") == 1).group_by("late", "passed").agg(agg).sort("late", "passed").to_dicts(),
       "by_year": f.group_by("reg_year", "passed").agg(agg).sort("reg_year", "passed").to_dicts()}
(ROOT / "paper" / "results" / "paperB_attorney_field.json").write_text(json.dumps(out, indent=1))
for q in ("all", "by_period", "china_by_period"):
    print(q)
    for r in out[q]:
        print("  ", {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()})
print([(r["reg_year"], r["passed"], round(r["lists_attorney"], 3)) for r in out["by_year"] if r["reg_year"] in (2002, 2010, 2018)])
