"""Paper B's analysis frame and first-filing panel with the applicant, not the current owner, as the filer.

Starts from review_robust_frame_stmt.parquet (November 5: multi-class registrations scored on the
statement of their lowest class) and replaces every column that depends on who the owner is, using
applicant_filings.parquet (applicant_keys.py).

Steps (python scripts/paperB_app_frame.py <step> ...)
  demand  theme growth from first-time applicants (hypothesis_battery.theme_panel with applicant histories)
  frame   data/processed/paperB_frame_app.parquet. Columns replaced:
            owner_key, g_owner, half   the applicant (md5 halves as in combined_model)
            prior, debut, established  the applicant's applications filed earlier: 0; 25 or more
            log_owner_n                log(1 + applications the applicant filed on earlier days). The old control
                                       counted all of the current owner's registrations 2002-2018, later ones
                                       included; that count under the applicant key is kept as log_owner_n_frame
            patents                    any name of the applicant is in the PatentsView match;
            patents_pre                ... with a patent granted in or before the filing year
            foreign, china, dom_us, dom_cn   the applicant's country as filed (owner_geo)
            new_demand                 from step demand, standardized as before
  text    multi-class registrations described by one text throughout: atypicality, lead and length from the statement of the
          lowest class (statement_scores.parquet, checked against the November scores), and now also the factors read from
          the description or its primary theme (site, contract, platform, the vocabularies, imported, volatility, new_demand,
          co-location, years since a vocabulary arrived). Adds percentiles under themes fitted class by class
          (atyp_pc, lead_pc; whole text, so for single-class registrations) and n_all, the applicant's applications in the
          whole record. Overwrites paperB_frame_app.parquet in place of the version from step frame.
  panel   data/processed/paperB_stages_app.parquet: one row per applicant, its earliest scored application, lowest
          class, with registration, the five-year proof, renewal, Form D and 8-A outcomes matched on the applicant's
          own names
"""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import sys
import time
from pathlib import Path

import polars as pl

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
REPO = Path(__file__).resolve().parents[1]
PROC, RES, RAW = REPO / "data" / "processed", REPO / "paper" / "results", REPO / "data" / "raw"
sys.path.insert(0, str(REPO / "scripts"))
from gate_decisive_regression import norm_owner  # noqa: E402

KEYS = PROC / "applicant_filings.parquet"
OLD = PROC / "review_robust_frame_stmt.parquet"
FRAME = PROC / "paperB_frame_app.parquet"
DEMAND = PROC / "paperB_demand_app.parquet"
PANEL = PROC / "paperB_stages_app.parquet"
META = RES / "paperB_app_frame.json"
CL = [f"{i:03d}" for i in range(1, 46)]
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def note(k, v):
    d = json.loads(META.read_text()) if META.exists() else {}
    d[k] = v
    META.write_text(json.dumps(d, indent=1, default=str))
    log(f"{k}: {v}")


def step_demand():
    import hypothesis_battery as hb
    hist = pl.read_parquet(KEYS, columns=["serial_number", "prior"])
    p, _ = hb.theme_panel(hist)
    p.select("cls", "top_theme", "fy", "debut_share_fwd", "volatility", "s_pre", "s_pre_max_any").write_parquet(DEMAND)
    log(f"theme panel {p.height:,}")


def patent_names() -> pl.DataFrame:
    """First year with a granted patent for every matched owner name, normalized as the applicant key."""
    return (pl.read_csv(REPO / "data_publish" / "firm_year_patents_and_dkl.csv",
                        columns=["normalized_name", "uspto_owner_name", "year", "n_patents"],
                        schema_overrides={"normalized_name": pl.Utf8})
            .filter((pl.col("normalized_name").fill_null("") != "") & (pl.col("n_patents") > 0))
            .with_columns(norm_owner(pl.col("uspto_owner_name")).alias("name"))
            .group_by("name").agg(pl.col("year").min().alias("pat_y0")))


def step_frame():
    from combined_model import wz
    d = pl.read_parquet(OLD)
    n0 = d.height
    k = (pl.scan_parquet(KEYS).select("serial_number", "fkey", "akey", "cur_key", pl.col("prior").alias("prior_a"), "prior_date")
         .join(d.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming").unique("serial_number"))
    pn = patent_names()
    lk = pl.read_parquet(PROC / "applicant_links.parquet", columns=["name", "root"])
    # patents by any name of the linked applicant
    pk = pn.join(lk, on="name", how="left").with_columns(pl.coalesce("root", "name").alias("fkey")).group_by("fkey").agg(pl.col("pat_y0").min())
    g = (pl.scan_parquet(PROC / "owner_geo.parquet").select("serial_number", pl.col("owner_country").str.strip_chars().alias("c"))
         .join(d.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming").unique("serial_number"))
    x = (d.select("serial_number", "cls", "top_theme", "fy", "owner_key", pl.col("debut").alias("debut_o"),
                  pl.col("established").alias("est_o"), pl.col("patents").alias("pat_o")).with_row_index("_i")
         .join(k, on="serial_number", how="left").join(g, on="serial_number", how="left")
         .with_columns(pl.coalesce("fkey", "owner_key").alias("fkey"))
         .join(pk, on="fkey", how="left")
         .join(pl.read_parquet(DEMAND).with_columns(pl.col("fy").cast(pl.Int16), pl.col("top_theme").cast(pl.Int16)),
               on=["cls", "top_theme", "fy"], how="left").sort("_i"))
    assert x.height == n0 and (x["serial_number"] == d["serial_number"]).all()
    f32 = pl.Float32
    x = x.with_columns(
        pl.col("prior_a").fill_null(0).alias("prior_a"), pl.col("prior_date").fill_null(0), pl.col("c").fill_null(""),
        pl.len().over("fkey").alias("n_fr"))
    half = x.select("fkey").unique().with_columns(
        (pl.col("fkey").map_elements(lambda s: int(hashlib.md5(s.encode()).hexdigest()[:8], 16) % 2, return_dtype=pl.Int8)).alias("half"))
    x = x.join(half, on="fkey", how="left").sort("_i")
    x = x.with_columns(
        (pl.col("prior_a") == 0).cast(f32).alias("debut"), (pl.col("prior_a") >= 25).cast(f32).alias("established"),
        pl.col("prior_date").cast(pl.Float64).log1p().cast(f32).alias("log_owner_n"),
        pl.col("n_fr").cast(pl.Float64).log1p().cast(f32).alias("log_owner_n_frame"),
        pl.col("pat_y0").is_not_null().cast(f32).alias("patents_ever"),
        (pl.col("pat_y0") <= pl.col("fy")).fill_null(False).cast(f32).alias("patents"),
        (~pl.col("c").is_in(["US", "CN", ""])).cast(f32).alias("foreign"),
        (pl.col("c") == "CN").cast(f32).alias("china"), (pl.col("c") == "US").cast(f32).alias("dom_us"),
        (pl.col("c") == "CN").cast(f32).alias("dom_cn"),
        wz(pl.col("debut_share_fwd")).fill_null(0.0).cast(f32).alias("new_demand"),
        pl.col("prior_a").cast(pl.UInt32).alias("prior"))
    note("owner_changes", x.select(
        pl.len().alias("registrations"), pl.col("fkey").n_unique().alias("applicants"), pl.col("owner_key").n_unique().alias("current_owners"),
        (pl.col("akey") != pl.col("cur_key")).mean().alias("applicant_name_differs"),
        (pl.col("debut_o") == 1).mean().alias("first_old"), (pl.col("debut") == 1).mean().alias("first_new"),
        ((pl.col("debut_o") == 1) & (pl.col("debut") == 0)).mean().alias("first_old_only"),
        ((pl.col("debut_o") == 0) & (pl.col("debut") == 1)).mean().alias("first_new_only"),
        (pl.col("est_o") == 1).mean().alias("est_old"), (pl.col("established") == 1).mean().alias("est_new"),
        ((pl.col("est_o") == 1) & (pl.col("established") == 0)).mean().alias("est_old_only"),
        (pl.col("pat_o") == 1).mean().alias("patents_old"), (pl.col("patents_ever") == 1).mean().alias("patents_new"),
        (pl.col("patents") == 1).mean().alias("patents_by_filing_year")).row(0, named=True))
    # applicants whose name never appears as a current owner cannot be in the patent match
    cur = set(pl.scan_parquet(KEYS).select("cur_key").unique().collect(engine="streaming")["cur_key"].to_list())
    nm = x.select("akey").unique().drop_nulls()
    nm = nm.with_columns(pl.col("akey").is_in(list(cur)).alias("seen"))
    note("registrations_whose_applicant_name_is_never_a_current_owner",
         float(1 - x.select("akey").join(nm, on="akey", how="left")["seen"].fill_null(True).mean()))
    del cur, nm
    cols = ["debut", "established", "log_owner_n", "log_owner_n_frame", "patents", "patents_ever", "foreign", "china", "dom_us",
            "dom_cn", "new_demand", "prior", "half"]
    # the attorney field holds the attorney on file when the data were extracted; owners who keep a mark update it, so it is
    # not a property of the filing and is dropped
    d = d.drop([c for c in cols + ["owner_key", "g_owner", "counsel"] if c in d.columns]).hstack(
        x.select([pl.col("fkey").alias("owner_key")] + cols
                 + [pl.col("fkey").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("g_owner")]).get_columns())
    d.write_parquet(FRAME)
    log(f"wrote {FRAME.name}: {d.height:,} x {len(d.columns)}")


def step_text():
    from combined_model import wz
    import hypothesis_battery as hb
    f32 = pl.Float32
    d = pl.read_parquet(FRAME)
    k = d.select("serial_number", "cls", "cell", "fy", "n_cls", "atyp", "lead", "log_len", "top_theme").with_row_index("_i")
    raw, pcs = [], []
    for c in CL:
        s = k.filter(pl.col("cls") == c).select("serial_number")
        raw.append(pl.scan_parquet(PROC / f"rolling_surprise_class{c}.parquet")
                   .select("serial_number", "topic_kl_vs_past", "topic_kl_vs_future").join(s.lazy(), on="serial_number", how="semi")
                   .collect(engine="streaming").unique("serial_number").with_columns(pl.lit(c).alias("cls")))
        q = PROC / f"perclass_surprise_class{c}.parquet"
        if q.exists():
            pcs.append(pl.scan_parquet(q).select("serial_number", pl.col("topic_kl_vs_past").alias("pp"), pl.col("topic_kl_vs_future").alias("pf"))
                       .join(s.lazy(), on="serial_number", how="semi").collect(engine="streaming").unique("serial_number")
                       .with_columns(pl.lit(c).alias("cls")))
    st = pl.read_parquet(PROC / "statement_scores.parquet").filter((pl.col("nvocab") > 0) & pl.col("kp").is_finite() & pl.col("kf").is_finite()) \
        .rename({"nice_class": "cls", "top_theme": "th_s"})
    k = k.join(pl.concat(raw), on=["serial_number", "cls"], how="left").join(pl.concat(pcs), on=["serial_number", "cls"], how="left") \
        .join(st, on=["serial_number", "cls"], how="left")
    del raw, pcs, st
    gc.collect()
    use = (pl.col("n_cls") >= 2) & pl.col("kp").is_not_null()

    def pct(e):
        return (e.rank("average").over("cell") - 0.5) / e.count().over("cell") - 0.5
    k = k.with_columns(use.fill_null(False).alias("use"))
    k = k.with_columns(pl.when("use").then("kp").otherwise("topic_kl_vs_past").alias("P"), pl.when("use").then("kf").otherwise("topic_kl_vs_future").alias("F"),
                       pl.when("use").then(pl.col("th_s")).otherwise(pl.col("top_theme")).cast(pl.Int16).alias("th"))
    k = k.with_columns(pct((pl.col("P") + pl.col("F")) / 2).fill_null(0.0).cast(f32).alias("atyp_n"), pct(pl.col("P") - pl.col("F")).fill_null(0.0).cast(f32).alias("lead_n"),
                       pct((pl.col("pp") + pl.col("pf")) / 2).cast(f32).alias("atyp_pc"), pct(pl.col("pp") - pl.col("pf")).cast(f32).alias("lead_pc"),
                       pl.when("use").then(pl.col("nchar").cast(pl.Float64).log1p()).otherwise(pl.col("log_len")).cast(f32).alias("len_n"))
    note("text_check", k.select(
        pl.col("use").sum().alias("multi_class_scored_on_statement"), ((pl.col("n_cls") >= 2) & ~pl.col("use")).sum().alias("multi_class_whole_text"),
        (pl.col("atyp_n") - pl.col("atyp")).abs().quantile(0.999).alias("atyp_p999_vs_november"), (pl.col("lead_n") - pl.col("lead")).abs().quantile(0.999).alias("lead_p999"),
        (pl.col("len_n") - pl.col("log_len")).abs().quantile(0.999).alias("len_p999"),
        (pl.col("use") & (pl.col("th_s") != pl.col("top_theme"))).sum().alias("multi_class_primary_theme_changes"),
        pl.col("atyp_pc").is_not_null().mean().alias("share_with_per_class_scores")).row(0, named=True))
    # co-location of each class x theme x year group, from the registrations already placed in it
    g = (pl.read_parquet(PROC / "battery_frame.parquet", columns=["cls", "top_theme", "fy", "geo_L"]).drop_nulls("geo_L")
         .group_by("cls", "top_theme", "fy").agg(pl.col("geo_L").first()).with_columns(pl.col("top_theme").cast(pl.Int16), pl.col("fy").cast(pl.Int16)))
    p = pl.read_parquet(DEMAND).with_columns(pl.col("fy").cast(pl.Int16), pl.col("top_theme").cast(pl.Int16))
    k = k.join(g.rename({"top_theme": "th"}), on=["cls", "th", "fy"], how="left").join(p.rename({"top_theme": "th"}), on=["cls", "th", "fy"], how="left")
    arr = pl.read_parquet(PROC / "battery_vocab_arrivals.parquet")
    B = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number"] + [f"v_{n}" for n in hb.VOCAB] + ["r_site", "r_switching", "r_network"])
    k = k.join(B, on="serial_number", how="left", suffix="_w")
    del B
    fl = [f"v_{n}" for n in hb.VOCAB] + ["r_site", "r_switching", "r_network"]
    k = k.with_columns([pl.when("use").then(pl.col(c)).otherwise(pl.col(c + "_w")).fill_null(False).alias(c) for c in fl]).drop([c + "_w" for c in fl])
    for n in hb.VOCAB:
        a = arr.filter(pl.col("vocab") == n).select("cls", pl.col("arrive").cast(pl.Int64).alias(f"a_{n}"))
        k = k.join(a, on="cls", how="left")
    k = k.sort("_i")
    anyv = lambda ns: pl.any_horizontal([pl.col(f"v_{n}") for n in ns]).cast(f32)
    k = k.with_columns(
        pl.col("r_site").cast(f32).alias("site"), pl.col("r_switching").cast(f32).alias("contract"), pl.col("r_network").cast(f32).alias("platform"),
        anyv(hb.GPT).alias("gpt"), anyv(hb.INVENTION).alias("invention"), anyv(hb.CONSUMER).alias("consumer"),
        ((pl.col("s_pre") < 0.01) & (pl.col("s_pre_max_any") >= 0.05)).fill_null(False).cast(f32).alias("imported"),
        pl.any_horizontal([pl.col(f"v_{n}") for n in hb.VOCAB]).alias("anyvocab"),
        pl.min_horizontal([pl.when(pl.col(f"v_{n}")).then(pl.col("fy").cast(pl.Int64) - pl.col(f"a_{n}")) for n in hb.VOCAB]).alias("yrs_since_arrival"),
        wz(pl.col("volatility").log()).fill_null(0.0).cast(f32).alias("volatility_z"), wz(pl.col("debut_share_fwd")).fill_null(0.0).cast(f32).alias("new_demand"),
        wz(pl.col("geo_L")).fill_null(0.0).cast(f32).alias("colocation"), pl.col("geo_L").is_null().cast(f32).alias("m_geo"),
        pl.col("volatility").is_finite().not_().fill_null(True).alias("m_v"),
        (pl.col("cls").cast(pl.Int32) * 100 + pl.col("th").cast(pl.Int32)).alias("g_ct"))
    assert (k["serial_number"] == d["serial_number"]).all()
    k.select(["serial_number"] + [f"v_{n}" for n in hb.VOCAB]).write_parquet(PROC / "paperB_vocab_app.parquet")
    old = {c: float(d[c].mean()) for c in ("site", "contract", "platform", "gpt", "invention", "consumer", "imported")}
    n_all = pl.scan_parquet(KEYS).select("serial_number", "n_all").join(d.lazy().select("serial_number"), on="serial_number", how="semi") \
        .collect(engine="streaming").unique("serial_number")
    n_all = d.select("serial_number").join(n_all, on="serial_number", how="left", maintain_order="left")["n_all"]
    mk = d["mp_raw"].is_null()
    new = {"atyp": k["atyp_n"], "lead": k["lead_n"], "log_len": k["len_n"], "top_theme": k["th"], "volatility": k["volatility_z"], "g_ct": k["g_ct"],
           "g_ct2": (k["g_ct"] * 100 + (k["fy"].cast(pl.Int32) - 1990) // 2).cast(pl.Int32), "m_env": (k["m_v"] | mk).cast(f32),
           **{c: k[c] for c in ("site", "contract", "platform", "gpt", "invention", "consumer", "imported", "new_demand", "colocation", "m_geo",
                                "anyvocab", "yrs_since_arrival", "atyp_pc", "lead_pc")}, "n_all": n_all}
    d = d.with_columns([v.alias(c) for c, v in new.items()])
    note("factor_shares", {c: [round(old[c], 4), round(float(d[c].mean()), 4)] for c in old})
    d.write_parquet(FRAME)
    log(f"rewrote {FRAME.name}: {d.height:,} x {len(d.columns)}")


def step_panel():
    """One row per applicant: its earliest scored application, in that application's lowest scored class."""
    from sec_link import normalize
    keys = pl.read_parquet(KEYS, columns=["serial_number", "fkey", "akey", "fdate"])
    keys = keys.with_columns(pl.col("fkey").hash(seed=7).alias("h"))
    parts = []
    for c in CL:
        t = (pl.scan_parquet(PROC / f"rolling_surprise_class{c}.parquet").filter(pl.col("topic_dkl").is_finite())
             .select("serial_number", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl").collect().unique("serial_number"))
        x = t.join(keys.select("serial_number", "h", "fdate"), on="serial_number", how="inner").with_columns(
            pl.lit(int(c)).cast(pl.Int8).alias("ci"), pl.col("serial_number").cast(pl.Int64).alias("sn"))
        parts.append(x.sort("h", "fdate", "sn").unique("h", keep="first", maintain_order=True))
        del t, x
    df = pl.concat(parts).sort("h", "fdate", "sn", "ci").unique("h", keep="first", maintain_order=True)
    del parts
    gc.collect()
    log(f"applicants with a scored application {df.height:,}")
    df = df.join(keys.select("serial_number", "fkey", "akey"), on="serial_number", how="left")
    del keys
    gc.collect()
    ex = []
    for c in CL:
        s = df.filter(pl.col("ci") == int(c)).select("serial_number")
        ex.append(pl.scan_parquet(PROC / f"tm_class{c}.parquet").select(
            "serial_number", "filing_date", "registration_date", "status_code", pl.col("goods_services").str.len_chars().alias("gs_len"),
            pl.col("nice_classes").list.len().cast(pl.Int16).alias("n_cls")).join(s.lazy(), on="serial_number", how="semi")
            .collect(engine="streaming").unique("serial_number"))
    df = df.join(pl.concat(ex), on="serial_number", how="left")
    del ex
    df = df.with_columns(pl.col("filing_date").str.slice(0, 4).cast(pl.Int32, strict=False).alias("fyear"),
                         pl.col("registration_date").fill_null("").str.strptime(pl.Date, "%Y%m%d", strict=False).alias("reg_d"),
                         pl.col("ci").cast(pl.Utf8).str.zfill(3).alias("nice_class"))
    ev = pl.scan_parquet(PROC / "case_events.parquet").filter(pl.col("code").is_in(["C8..", "C71T"]) & (pl.col("date") > 19000000)) \
        .select("serial_number", "date").join(df.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming") \
        .with_columns(pl.col("date").cast(pl.Utf8).str.strptime(pl.Date, "%Y%m%d", strict=False).alias("e")).drop_nulls("e")
    # as gate_decisive_regression: the first cancellation event decides
    ev = ev.group_by("serial_number").agg(pl.col("e").min())
    df = df.join(ev, on="serial_number", how="left").with_columns(
        ((pl.col("e") - pl.col("reg_d")).dt.total_days() / 365.25).alias("age"))
    # offerings and listings, matched on the applicant's own names
    fd = pl.read_parquet(RAW / "formd" / "form_d_issuers.parquet")
    ops = fd.filter(~pl.col("is_pooled") & (pl.col("fund_type") == "") & pl.col("is_primary"))
    amb = ops.group_by("norm").agg(pl.col("cik").n_unique().alias("k")).filter(pl.col("k") > 1)["norm"].to_list()
    fr = ops.filter(~pl.col("is_amend") & pl.col("round_date").is_not_null() & (pl.col("norm") != "") & ~pl.col("norm").is_in(amb)) \
        .group_by("norm").agg(pl.col("cik").first(), pl.col("round_date").min().alias("fd0"))
    ap = pl.scan_parquet(PROC / "review_longrun_applicant.parquet").select("serial_number", "app_name", "cur_name") \
        .join(df.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming").unique("serial_number")
    ap = ap.with_columns(pl.when(pl.col("app_name").fill_null("") != "").then(pl.col("app_name")).otherwise(pl.col("cur_name")).alias("nm"))
    u = ap["nm"].drop_nulls().unique()
    nmap = pl.DataFrame({"nm": u, "norm": [normalize(s) for s in u.to_list()]})
    # names of the same applicant after a rename (a notice may carry the later name)
    lk = pl.read_parquet(PROC / "applicant_links.parquet", columns=["name", "root"]).rename({"root": "fkey"})
    fr2 = fr.with_columns(norm_owner(pl.col("norm")).alias("name")).join(lk, on="name", how="inner").select("fkey", "cik", "fd0") \
        .sort("fd0").unique("fkey", keep="first", maintain_order=True).rename({"cik": "cik2", "fd0": "fd2"})
    df = df.join(ap.select("serial_number", "nm"), on="serial_number", how="left").join(nmap, on="nm", how="left") \
        .join(fr, on="norm", how="left").join(fr2, on="fkey", how="left") \
        .with_columns(pl.coalesce("cik", "cik2").alias("cik"), pl.coalesce("fd0", "fd2").cast(pl.Utf8).alias("fd0")).drop("cik2", "fd2")
    cache_p = None
    import persist_funding_match as pf
    cache = json.loads(pf.CACHE.read_text())
    seen = set(int(k) for k in cache)
    ipo = pl.DataFrame({"cik": [int(k) for k, v in cache.items() if v], "ipo": [v for v in cache.values() if v]},
                       schema={"cik": pl.Int64, "ipo": pl.Utf8})
    fs = set(pl.read_parquet(PROC / "sec_firm_year.parquet", columns=["cik"])["cik"].to_list())
    df = df.with_columns(pl.col("cik").cast(pl.Int64)).join(ipo, on="cik", how="left")
    funded = df.filter(pl.col("cik").is_not_null())
    note("panel_match", {"applicants": df.height, "with_private_offering": funded.height,
                         "ciks_reporting_financials_but_never_looked_up_for_a_listing":
                         int(sum(1 for c in funded["cik"].unique().to_list() if c in fs and c not in seen))})
    df = df.with_columns(
        pl.col("reg_d").is_not_null().cast(pl.Int8).alias("registered"), pl.col("reg_d").dt.year().alias("reg_year"),
        pl.when(pl.col("reg_d").is_not_null()).then((~((pl.col("age") >= 4.0) & (pl.col("age") < 8.5)).fill_null(False)).cast(pl.Int8)).alias("passed_gate"),
        pl.when(pl.col("status_code") == "800").then(1).when(pl.col("status_code").is_in(["710", "900"])).then(0).otherwise(None)
        .cast(pl.Int8).alias("passed_gate2"),
        pl.col("cik").is_not_null().cast(pl.Int8).alias("funded"),
        (pl.col("ipo").is_not_null() & (pl.col("ipo") > pl.col("fd0"))).fill_null(False).cast(pl.Int8).alias("listed_after_funding"),
        pl.col("gs_len").fill_null(0).cast(pl.Float64).log1p().alias("log_len"), pl.col("n_cls").fill_null(1).clip(1, 99))
    df = df.select("fkey", "serial_number", "nice_class", "fyear", "fdate", "n_cls", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl",
                   "log_len", "registered", "reg_year", "passed_gate", "passed_gate2", "funded", "listed_after_funding")
    df.write_parquet(PANEL)
    log(f"wrote {PANEL.name}: {df.height:,}; registered {df['registered'].mean():.3f}; funded {df['funded'].sum():,}; "
        f"listed after {df['listed_after_funding'].sum():,}; multi-class {(df['n_cls'] >= 2).sum():,}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"demand": step_demand, "frame": step_frame, "text": step_text, "panel": step_panel}[s]()
