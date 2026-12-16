"""Who filed each application: the applicant, not the current owner.

The case files list the current owner first, so a mark that was sold reads as the buyer's
filing. This script keys every application to the applicant as filed (party type 10, otherwise
the earliest owner role: review_longrun_applicant.parquet) and joins the names one firm used
before and after it renamed itself. Acquisitions are kept apart.

A recorded change of name A -> B joins the two names only when
  1. the record (USPTO Trademark Assignment Dataset, conv_group 'name change') names one old and
     one new owner, and its text mentions no merger, assignment, sale or security interest;
  2. the new name had filed nothing more than a year before the change, and the old name filed
     nothing more than a year after it. A buyer that already had its own filings fails this
     (AdMob -> Google), and so does a name shared by unrelated firms that keep filing;
  3. the pair is each name's majority partner: B holds more than half of A's change-of-name
     records and A more than half of B's.

Outputs (data/processed)
  applicant_links.parquet     name, root (the component's first name), n_names
  applicant_filings.parquet   one row per application: serial_number, fdate, reg, minc, ncls,
                              cur_key (current owner), akey (applicant as filed), fkey (applicant
                              after the links), prior (fkey's applications filed earlier, ties by
                              serial), prior_date (filed on an earlier day), n_all, entity
  paper/results/applicant_keys.json   counts, and the share of applications whose owner changed
"""
from __future__ import annotations

import ctypes
import json
import sys
import time
from pathlib import Path

import polars as pl

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
REPO = Path(__file__).resolve().parents[1]
PROC, RES = REPO / "data" / "processed", REPO / "paper" / "results"
RAWA = REPO / "data" / "raw" / "tm_assignment"
sys.path.insert(0, str(REPO / "scripts"))
from gate_decisive_regression import norm_owner  # noqa: E402

SRC = PROC / "review_longrun_filings_app.parquet"
LINKS, OUT = PROC / "applicant_links.parquet", PROC / "applicant_filings.parquet"
YEAR = 365
NOT_RENAME = r"MERG|ASSIGN|SECURITY|SALE|ACQUI|TRANSFER|LICENSE|RELEASE|LIEN|CORRECT"
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def to_day(e: pl.Expr) -> pl.Expr:
    return e.cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False)


def links() -> dict:
    C = pl.read_csv(RAWA / "tm_convey.csv", infer_schema_length=0).filter(pl.col("conv_group") == "name change")
    sel = C.lazy().select("rf_id")
    T = pl.scan_csv(RAWA / "tm_assignment.csv", infer_schema_length=0).select("rf_id", "record_dt", "convey_text") \
        .join(sel, on="rf_id", how="semi").collect(engine="streaming")
    OR = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0).select("rf_id", "or_name", "exec_dt") \
        .join(sel, on="rf_id", how="semi").collect(engine="streaming")
    EE = pl.scan_csv(RAWA / "tm_assignee.csv", infer_schema_length=0).select("rf_id", "ee_name") \
        .join(sel, on="rf_id", how="semi").collect(engine="streaming")
    log(f"name-change records {C.height:,}")
    a = OR.with_columns(norm_owner(pl.col("or_name")).alias("a")).group_by("rf_id").agg(
        pl.col("a").n_unique().alias("na"), pl.col("a").first(), pl.col("exec_dt").first())
    b = EE.with_columns(norm_owner(pl.col("ee_name")).alias("b")).group_by("rf_id").agg(
        pl.col("b").n_unique().alias("nb"), pl.col("b").first())
    p = a.join(b, on="rf_id").join(T, on="rf_id")
    p = p.filter((pl.col("a") != pl.col("b")) & (pl.col("a").str.len_chars() >= 3) & (pl.col("b").str.len_chars() >= 3))
    n_dist = p.select("a", "b").n_unique()
    p = p.filter((pl.col("na") == 1) & (pl.col("nb") == 1)
                 & ~pl.col("convey_text").fill_null("").str.to_uppercase().str.contains(NOT_RENAME))
    p = p.with_columns(to_day(pl.col("exec_dt")).alias("x"), to_day(pl.col("record_dt")).alias("r")).with_columns(
        pl.when(pl.col("x").is_null() | (pl.col("x").dt.year() < 1950) | (pl.col("x") > pl.col("r")))
        .then(pl.col("r")).otherwise(pl.col("x")).alias("d")).drop_nulls("d")
    n_clean = p.select("a", "b").n_unique()
    # each name's applications: first and last filing day
    f = pl.scan_parquet(SRC).group_by("akey").agg(pl.col("fdate").min().alias("f0"), pl.col("fdate").max().alias("f1")) \
        .collect(engine="streaming").with_columns(to_day(pl.col("f0")).alias("f0"), to_day(pl.col("f1")).alias("f1"))
    q = p.group_by("a", "b").agg(pl.len().alias("n"), pl.col("d").min())
    q = q.join(f.select(pl.col("akey").alias("a"), pl.col("f1").alias("a_last")), on="a", how="left") \
        .join(f.select(pl.col("akey").alias("b"), pl.col("f0").alias("b_first")), on="b", how="left")
    q = q.with_columns(
        ((pl.col("a_last") - pl.col("d")).dt.total_days() <= YEAR).fill_null(True).alias("old_stops"),
        ((pl.col("d") - pl.col("b_first")).dt.total_days() <= YEAR).fill_null(True).alias("new_starts"),
        (pl.col("n") / pl.col("n").sum().over("a")).alias("sa"), (pl.col("n") / pl.col("n").sum().over("b")).alias("sb"))
    k = q.filter(pl.col("old_stops") & pl.col("new_starts") & (pl.col("sa") > 0.5) & (pl.col("sb") > 0.5))
    log(f"distinct pairs {n_dist:,}; plain change-of-name text, one old and one new {n_clean:,}; kept {k.height:,}")
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a_, b_ in k.sort("d", "a", "b").select("a", "b").iter_rows():
        ra, rb = find(a_), find(b_)
        if ra != rb:
            parent[rb] = ra                 # the older name is the root
    m = pl.DataFrame({"name": list(parent), "root": [find(x) for x in list(parent)]}).with_columns(
        pl.len().over("root").alias("n_names"))
    m.write_parquet(LINKS)
    k.sort("n", descending=True).write_parquet(PROC / "applicant_link_pairs.parquet")
    return {"records": C.height, "pairs": n_dist, "pairs_clean_text": n_clean, "pairs_kept": k.height,
            "pairs_rejected_timing": q.height - q.filter(pl.col("old_stops") & pl.col("new_starts")).height,
            "names": m.height, "components": m["root"].n_unique(), "largest": int(m["n_names"].max())}


def filings() -> dict:
    lk = pl.read_parquet(LINKS, columns=["name", "root"])
    f = (pl.scan_parquet(SRC).select("serial_number", "fdate", "reg", "minc", "ncls", "cur_key", "akey", "entity")
         .join(lk.lazy(), left_on="akey", right_on="name", how="left")
         .with_columns(pl.coalesce("root", "akey").alias("fkey")).drop("root").collect(engine="streaming"))
    log(f"applications {f.height:,}")
    h = f.select(pl.col("fkey").hash(seed=7).alias("h"), "fdate", pl.col("serial_number").cast(pl.Int64).alias("sn")) \
        .with_row_index("i").sort("h", "fdate", "sn")
    h = h.with_columns((pl.int_range(pl.len()).over("h")).cast(pl.Int32).alias("prior"),
                       pl.len().over("h").cast(pl.Int32).alias("n_all"),
                       (pl.col("fdate").rank("min").over("h") - 1).cast(pl.Int32).alias("prior_date")).sort("i")
    f = f.with_columns(h["prior"], h["prior_date"], h["n_all"])
    f.write_parquet(OUT)
    s = f.select(pl.len().alias("applications"),
                 (pl.col("akey") != pl.col("cur_key")).mean().alias("applicant_name_differs_from_current_owner"),
                 (pl.col("fkey") != pl.col("akey")).mean().alias("relabelled_by_rename_link"),
                 (pl.col("prior") == 0).mean().alias("first_time")).row(0, named=True)
    s["applicants"] = f["fkey"].n_unique()
    s["current_owners"] = f["cur_key"].n_unique()
    return s


if __name__ == "__main__":
    R = {"links": links()}
    log(R["links"])
    R["filings"] = filings()
    log(R["filings"])
    (RES / "applicant_keys.json").write_text(json.dumps(R, indent=1))
