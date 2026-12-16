"""Long horizons: do owners that start away from an industry's center do better?

A question outside Paper B (the review assigns geography to a separate paper):
whether owners whose first filing comes from far from their industry's leading
location fall behind, keep pace or pull ahead of owners that start at it, and
whether the comparison moves in the periphery's favor as the horizon lengthens.

Inputs
  data/raw/apc18840407-20251231-*.zip     USPTO trademark backfile (applicant names, step applicants)
  data/processed/tm_class{CLS}.parquet    every application in the record (any status)
  data/processed/owner_ll.parquet         applicant ZIP geocodes (US), as in review_geo.py
  data/processed/owner_geo.parquet        applicant city, state, country as filed
  data/processed/case_extras.parquet      counsel and filing basis
  data/processed/case_events.parquet      ten-year renewal events (89AG, RNL1, 9G8P)
  data/raw/tm_assignment/*.csv            USPTO Trademark Assignment Dataset (to 2024-01-31)
  data/processed/funding_owner_match.parquet  Form D (2009q1-2026q2) and 8-A listing dates
  paper/results/review_geo.json           the ten national centers
  data/processed/review_frame.parquet, battery_frame.parquet, teece_acquired.parquet,
  paper/results/review_froth.json         checks

Owner identity
  The case file lists owners latest first, so the owner_name of the tm_class files (and
  of the 2002-2018 frame) is the current owner: a sold mark appears under its buyer.
  Main (--owner applicant): the applicant as filed (party type 10, otherwise the lowest
  party type, the rule extract_owner_geo.py uses for the location), normalized with
  norm_owner as in the frame and mapped to its component of recorded name changes
  (tm_convey 'name change'; components of more than 25 names are left unlinked).
  Check (--owner current): the current owner, as in the frame.

Cohort
  An owner's debut is its first application in the record (earliest filing date, lowest
  serial on that date). The cohort is every owner whose debut is dated 1995-01-01 to
  2009-12-31 and whose debut address is geocoded inside the US box used by review_geo.py.
  Applications in the record run to 2026-04-03, so every window below (at most 16 years
  after the debut) is observed in full.

Location at the debut
  class hub  distance to the leading 0.25-degree cell of the debut's lowest Nice class
             in its five-year filing period (1995-99, 2000-04, 2005-09): the cell with the
             most US registrations, here counted over every registration in the record
             (review_geo.py counts the 2002-2018 frame, which holds only the late
             registrations of 1995-2001 filings; agreement is reported)
  national   distance to the nearest of the ten national centers of review_geo.json
  Bay Area   technology debuts only (009, 038, 042): distance to the nearer of San
             Francisco and San Jose (by registration counts New York leads those classes)
  Bands 0-10, 10-25, 25-50, 50-100 and 100-200 miles, against 200+ miles.

Outcomes at h = 5, 10 and 15 years after the debut date (indicators in points, 0/100)
  still      any application by the owner dated h-1 to h+1 years after the debut
  n          further applications: dated after the debut day, at most h years after it
  ln         100 * log(1 + n)
  none       n = 0
  t10/t25/t50  n >= 10, 25, 50
  top1       n in the top 1% of the debut year x debut class (ties broken at random, seed 7)
  acq        one of the owner's applications acquired by debut + h: a full assignment or
             merger, recorded after filing, by its owner to a different, non-individual
             company, not distressed (the rule of teece_who_collects.py, names normalized
             with sec_link.normalize as there; in the main identity the owner is the
             applicant and the buyer must lie outside its name-change component).
             Assignment records end 2024-01-31.
  alive      still or acq
  ipo        an 8-A listing dated after the debut and by debut + h (funding_owner_match;
             owners reach that table only through a Form D filed since 2009)
  formd      a Form D dated after the debut (any time to 2026q2; not horizon-specific)
  renew      the debut registration renewed at ten years (89AG/RNL1/9G8P dated 9-12 years
             after registration), among debut applications registered by 2014-12-31

Model
  Linear probability (or linear) models with debut class x debut year fixed effects and
  controls: counsel, intent-to-use, 44(e), 66(a), multi-class debut application, log(1 +
  description length), log(1 + other applications filed on the debut day), log(1 +
  US registrations filed from the debut cell in the debut period by other owners; an
  owner's own registrations would tie density to its growth in thin cells). SEs clustered
  by debut cell (0.25 degree). Band coefficients are against 200+ miles. Right-tail rate
  ratios (100-200 and 200+ miles against 0-10) by horizon: raw, and adjusted (the 200+
  band's raw rate plus the adjusted band differences; delta-method SEs that treat the
  200+ rate as fixed). Changes from 5 to 15 years use the cross-horizon covariance of
  the clustered scores. Variants: fixed effects only; without density; with distance
  bands to the national centers. Subsamples: technology debut classes and the rest;
  owner names of 12+ characters; debut years 2001-2007; classes led by New York and the
  rest; owners with counsel; individuals and organizations (applicant entity code 01).

Steps (each run separately, the memory-heavy ones through heavy_run.py; each caches its output)
  repro        reproduces review_froth.json: debut owners 2001-2007, 5+ further frame
               registrations within ten years, class-hub 0-10 band (+0.292, SE 0.147)
  applicants   data/processed/review_longrun_applicant.parquet (applicant per case file)
  filings      data/processed/review_longrun_filings.parquet (one row per application,
               current-owner key)
  links        data/processed/review_longrun_namelinks.parquet (name-change components)
  filings_app  data/processed/review_longrun_filings_app.parquet (applicant key)
  cohort       data/processed/review_longrun_cohort[_current].parquet (one row per owner)
  extras       data/processed/review_longrun_extras[_current].parquet (acquisition,
               renewal, Form D, 8-A)
  fit          paper/results/review_longrun.json (main); data/processed/
               review_longrun_current_fit.json (--owner current, embedded in the main JSON)
  meta         merges the reproduction, identity and coverage checks into the main JSON
  tex          paper/split/B_teece/tab_review_longrun.tex
  Order: repro; applicants; filings; links; filings_app; cohort, extras and fit with
  --owner current; cohort, extras and fit; meta; tex.

Identity by normalized name merges owners that share a name and splits owners whose name
changes went unrecorded; names of 12+ characters limit the first problem.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import combined_model as cm  # noqa: E402
import teece_common as tc  # noqa: E402
import review_geo as rg  # noqa: E402
from gate_decisive_regression import norm_owner  # noqa: E402

PROC, RES = cm.PROC, cm.RES
RAWA = REPO / "data" / "raw" / "tm_assignment"
FILINGS_CUR = PROC / "review_longrun_filings.parquet"        # okey = current owner (as the frame)
FILINGS_APP = PROC / "review_longrun_filings_app.parquet"    # okey = applicant, linked by name changes
APPLICANT = PROC / "review_longrun_applicant.parquet"
NAMELINKS = PROC / "review_longrun_namelinks.parquet"
TEX = REPO / "paper" / "split" / "B_teece" / "tab_review_longrun.tex"
MODE = "applicant"
FILINGS = FILINGS_APP
COHORT = PROC / "review_longrun_cohort.parquet"
EXTRAS = PROC / "review_longrun_extras.parquet"
OUT = RES / "review_longrun.json"
SUFFIX = ""


def set_mode(mode: str) -> None:
    """applicant (main): owners are applicants as filed, linked through recorded name
    changes; current: owners are the current owner named first in the case file, the
    identity the 2002-2018 frame uses."""
    global MODE, FILINGS, COHORT, EXTRAS, OUT, SUFFIX
    MODE = mode
    SUFFIX = "" if mode == "applicant" else "_current"
    FILINGS = FILINGS_APP if mode == "applicant" else FILINGS_CUR
    COHORT = PROC / f"review_longrun_cohort{SUFFIX}.parquet"
    EXTRAS = PROC / f"review_longrun_extras{SUFFIX}.parquet"
    OUT = RES / "review_longrun.json" if mode == "applicant" else PROC / "review_longrun_current_fit.json"
CLASSES = [f"{i:03d}" for i in range(1, 46)]
D_LO, D_HI = 19950101, 20091231
HORIZONS = (5, 10, 15)
EDGES = [(0, 10), (10, 25), (25, 50), (50, 100), (100, 200)]
BANDS = [f"{lo}_{hi}" for lo, hi in EDGES]
TECH = (9, 38, 42)
DISTRESS = r"bankrupt|foreclos|court order|receiver|trustee|sheriff|liquidat|benefit of creditors"
RENEW_CODES = ["89AG", "RNL1", "9G8P"]
SEED = 7


def log(m: str):
    print(f"{time.strftime('%H:%M:%S')} {m}  [peak {cm.peak_gb():.2f} GB]", file=sys.stderr, flush=True)


def plus_years(d: pl.Expr, h: int) -> pl.Expr:
    """yyyymmdd integer h years later (comparisons only; Feb 29 needs no care)."""
    return d + h * 10000


# ------------------------------------------------------------------ step: repro
def step_repro() -> dict:
    """review_froth.py's debut-owner sample and its grew5 model, with lean columns."""
    d = pl.read_parquet(PROC / "review_frame.parquet",
                        columns=["serial_number", "cls", "cell", "owner_key", "counsel"] + rg.DESIGN)
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "fy", "dom_us", "prior"])
    ll = pl.read_parquet(PROC / "owner_ll.parquet", columns=["serial_number", "lat", "lon"])
    d = d.join(b, on="serial_number", how="left").join(ll, on="serial_number", how="left")
    del b, ll
    gc.collect()
    d = d.filter(pl.col("dom_us").fill_null(False) & pl.col("lat").is_not_null()
                 & pl.col("lat").is_between(18, 72) & pl.col("lon").is_between(-180, -60))
    d = d.with_columns((pl.col("lat") / 0.25).round().cast(pl.Int32).alias("gy"),
                       (pl.col("lon") / 0.25).round().cast(pl.Int32).alias("gx"),
                       (pl.col("fy").clip(1995, 2019) // 5 * 5).alias("period"))
    top = (d.group_by("cls", "period", "gy", "gx").agg(pl.len().alias("n"))
           .sort("n", descending=True).group_by("cls", "period").first().rename({"gy": "hy", "gx": "hx"}))
    d = d.join(top.drop("n"), on=["cls", "period"], how="left")
    d = d.with_columns(pl.Series("d_classhub", rg.hav(d["lat"].to_numpy(), d["lon"].to_numpy(),
                                                      d["hy"].to_numpy() * 0.25, d["hx"].to_numpy() * 0.25)))
    d = d.with_columns(*[((pl.col("d_classhub") >= lo) & (pl.col("d_classhub") < hi)).cast(pl.Float64)
                         .alias(f"ch_{lo}_{hi}") for lo, hi in EDGES])
    g = d.select("owner_key", "fy").group_by("owner_key").agg(pl.col("fy").sort().alias("fys"))
    deb = d.filter((pl.col("prior") == 0) & pl.col("fy").is_between(2001, 2007)).unique("owner_key", keep="first")
    deb = deb.join(g, on="owner_key", how="left")
    later = deb.select("serial_number", "fy", "fys").explode("fys").filter(
        (pl.col("fys") > pl.col("fy")) & (pl.col("fys") <= pl.col("fy") + 10)).group_by("serial_number").len()
    deb = deb.join(later.rename({"len": "n_later"}), on="serial_number", how="left").with_columns(
        pl.col("n_later").fill_null(0))
    deb = deb.with_columns((100 * (pl.col("n_later") >= 5).cast(pl.Float64)).alias("grew5"))
    del d, g, later
    gc.collect()
    xs = [f"ch_{lo}_{hi}" for lo, hi in EDGES] + rg.DESIGN + ["counsel"]
    des = cm.Design(deb)
    X = np.column_stack([deb[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    r = des.ols(deb["grew5"].to_numpy().astype(np.float64), X, xs)
    pub = json.loads((RES / "review_froth.json").read_text())["debut_owners"]["grew5"]["class_hub"]
    out = {"n": deb.height, "mean_grew5": float(deb["grew5"].mean()),
           "grew5_class_hub": {k: [round(r[k][0], 3), round(r[k][1], 3)] for k in xs[:5]},
           "published": {k: pub[k] for k in xs[:5]}, "published_n": pub["_n"]}
    out["match"] = all(abs(out["grew5_class_hub"][k][0] - pub[k][0]) < 0.0015
                       and abs(out["grew5_class_hub"][k][1] - pub[k][1]) < 0.0015 for k in xs[:5]) \
        and out["n"] == pub["_n"]
    log(f"[repro] n {out['n']} (published {pub['_n']}); 0-10 {out['grew5_class_hub']['ch_0_10']} "
        f"(published {pub['ch_0_10']}); match {out['match']}")
    return out


# ------------------------------------------------------------------ step: applicants
def applicant_part(zpath: str, shard_dir: str) -> str:
    """Applicant as filed for every case file in one backfile part: the owner entry with
    party type 10, otherwise the lowest party type (the rule extract_owner_geo.py uses
    for the location). The case file lists owners latest first, so the owner_name of the
    tm_class files is the current owner; both are kept."""
    import gzip
    import io
    import zipfile
    import pyarrow as pa
    import pyarrow.parquet as pq
    from lxml import etree
    zpath = Path(zpath)
    shard = Path(shard_dir) / f"{zpath.stem}.parquet"
    if shard.exists():
        return f"{zpath.name}: exists"
    t0 = time.time()
    cols = ("serial_number", "app_name", "app_pt", "app_entity", "cur_name", "n_owner_entries")
    rows = {c: [] for c in cols}

    def tx(e, tag):
        n = e.find(tag)
        return (n.text or "").strip() if n is not None and n.text else ""
    with zipfile.ZipFile(zpath) as zf:
        for member in zf.namelist():
            if not (member.endswith(".xml") or member.endswith(".xml.gz")):
                continue
            with zf.open(member) as fh:
                if member.endswith(".gz"):
                    fh = gzip.GzipFile(fileobj=io.BufferedReader(fh))
                for _, el in etree.iterparse(fh, events=("end",), tag="case-file", recover=True):
                    serial = tx(el, "serial-number")
                    best, best_pt, first, k = None, 10 ** 6, None, 0
                    owners = el.find("case-file-owners")
                    if owners is not None:
                        for o in owners.findall("case-file-owner"):
                            k += 1
                            if first is None:
                                first = o
                            try:
                                pt = int(tx(o, "party-type") or 999)
                            except ValueError:
                                pt = 999
                            if pt < best_pt:
                                best, best_pt = o, pt
                    if serial:
                        rows["serial_number"].append(serial)
                        rows["app_name"].append(tx(best, "party-name") if best is not None else "")
                        rows["app_pt"].append(best_pt if best is not None else -1)
                        rows["app_entity"].append(tx(best, "legal-entity-type-code") if best is not None else "")
                        rows["cur_name"].append(tx(first, "party-name") if first is not None else "")
                        rows["n_owner_entries"].append(k)
                    el.clear()
                    while el.getprevious() is not None:
                        del el.getparent()[0]
    schema = pa.schema([("serial_number", pa.string()), ("app_name", pa.string()), ("app_pt", pa.int16()),
                        ("app_entity", pa.string()), ("cur_name", pa.string()), ("n_owner_entries", pa.int16())])
    tmp = shard.with_suffix(".tmp")
    pq.write_table(pa.table(rows, schema=schema), tmp, compression="zstd")
    tmp.replace(shard)
    return f"{zpath.name}: {len(rows['serial_number']):,} in {time.time() - t0:.0f}s"


def step_applicants(shard_dir: Path, budget_min: float, workers: int) -> None:
    """Parse the backfile parts not yet done, starting no new part after budget_min
    minutes (so one wrapper call holds the lock briefly); combine when all are done."""
    from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
    shard_dir.mkdir(parents=True, exist_ok=True)
    parts = sorted((REPO / "data" / "raw").glob("apc*.zip"))
    todo = [p for p in parts if not (shard_dir / f"{p.stem}.parquet").exists()]
    todo.sort(key=lambda p: -p.stat().st_size)
    t0 = time.time()
    if workers == 1:      # in-process: one parser, no pool
        while todo and (time.time() - t0) / 60 < budget_min:
            log(f"[applicants] {applicant_part(str(todo.pop(0)), str(shard_dir))}")
            gc.collect()
        todo = []
    with ProcessPoolExecutor(max(workers, 1)) as ex:
        running = set()
        while todo or running:
            while todo and len(running) < workers and (time.time() - t0) / 60 < budget_min:
                running.add(ex.submit(applicant_part, str(todo.pop(0)), str(shard_dir)))
            if not running:
                break
            done, running = wait(running, return_when=FIRST_COMPLETED)
            for f in done:
                log(f"[applicants] {f.result()}")
    left = [p for p in parts if not (shard_dir / f"{p.stem}.parquet").exists()]
    log(f"[applicants] {len(parts) - len(left)} of {len(parts)} parts done")
    if not left:
        out = PROC / "review_longrun_applicant.parquet"
        pl.scan_parquet(sorted(shard_dir.glob("*.parquet"))).sink_parquet(out)
        log(f"[applicants] written {out.name}")


# ------------------------------------------------------------------ step: filings
def step_filings(classes: list[str], parts_dir: Path) -> None:
    """One row per application, kept in the file of its lowest Nice class (so no
    application appears twice). Read in row batches to bound memory; one part file
    per class, then streamed into FILINGS."""
    import pyarrow.parquet as pq
    parts_dir.mkdir(parents=True, exist_ok=True)
    cols = ["serial_number", "filing_date", "registration_date", "nice_classes", "owner_name", "goods_services"]
    for c in classes:
        part = parts_dir / f"filings_{c}.parquet"
        if part.exists():
            continue
        pf = pq.ParquetFile(PROC / f"tm_class{c}.parquet")
        out = []
        for batch in pf.iter_batches(batch_size=150_000, columns=cols):
            t = pl.from_arrow(batch)
            t = (t.with_columns(pl.col("nice_classes").list.eval(pl.element().cast(pl.Int16, strict=False))
                                .list.eval(pl.element().filter(pl.element().is_between(1, 45))).alias("nc"))
                 .with_columns(pl.col("nc").list.min().alias("minc"), pl.col("nc").list.n_unique().alias("ncls"))
                 .filter(pl.col("minc") == int(c))
                 .select("serial_number",
                         pl.col("filing_date").cast(pl.Int32, strict=False).alias("fdate"),
                         pl.col("registration_date").cast(pl.Int32, strict=False).alias("reg"),
                         pl.col("minc").cast(pl.Int8), pl.col("ncls").cast(pl.Int8),
                         norm_owner(pl.col("owner_name")).alias("okey"),
                         pl.col("goods_services").fill_null("").str.len_chars().cast(pl.UInt32).alias("gslen"))
                 .filter(pl.col("fdate").is_not_null() & (pl.col("okey") != "")))
            out.append(t)
            del batch
        t = pl.concat(out)
        del out
        t.write_parquet(part)
        log(f"[filings] {c}: {t.height:,}")
        del t
        gc.collect()
    if classes == CLASSES:
        pl.scan_parquet([parts_dir / f"filings_{c}.parquet" for c in CLASSES]).sink_parquet(FILINGS_CUR)
        f = pl.scan_parquet(FILINGS_CUR)
        s = f.select(pl.len().alias("n"), pl.col("serial_number").n_unique().alias("serials"),
                     pl.col("okey").n_unique().alias("owners"), pl.col("fdate").min().alias("first"),
                     pl.col("fdate").max().alias("last")).collect(engine="streaming")
        log(f"[filings] {s.row(0, named=True)}")


# ------------------------------------------------------------------ step: links
MAX_COMPONENT = 25


def step_links() -> None:
    """Recorded name changes (tm_convey conv_group 'name change'): old and new owner names,
    normalized with norm_owner, joined into components; a component with more than
    MAX_COMPONENT names is left unlinked (generic names chain unrelated owners)."""
    C = pl.read_csv(RAWA / "tm_convey.csv", infer_schema_length=0).filter(pl.col("conv_group") == "name change")
    OR = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0).select("rf_id", "or_name") \
        .join(C.lazy().select("rf_id"), on="rf_id", how="semi").collect(engine="streaming")
    EE = pl.scan_csv(RAWA / "tm_assignee.csv", infer_schema_length=0).select("rf_id", "ee_name") \
        .join(C.lazy().select("rf_id"), on="rf_id", how="semi").collect(engine="streaming")
    pairs = OR.join(EE, on="rf_id").select(norm_owner(pl.col("or_name")).alias("a"),
                                           norm_owner(pl.col("ee_name")).alias("b")) \
        .filter((pl.col("a") != pl.col("b")) & (pl.col("a").str.len_chars() >= 3)
                & (pl.col("b").str.len_chars() >= 3)).unique()
    log(f"[links] {C.height:,} name-change records, {pairs.height:,} distinct name pairs")
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs.iter_rows():
        ra, rb = find(a), find(b)
        if ra != rb:
            if rb < ra:
                ra, rb = rb, ra
            parent[rb] = ra
    names = list(parent)
    m = pl.DataFrame({"name": names, "root": [find(x) for x in names]})
    m = m.with_columns(pl.len().over("root").alias("comp_size"))
    big = m.filter(pl.col("comp_size") > MAX_COMPONENT)
    m = m.filter(pl.col("comp_size") <= MAX_COMPONENT)
    m.write_parquet(NAMELINKS)
    (PROC / "review_longrun_namelinks_meta.json").write_text(json.dumps(
        {"records": C.height, "pairs": pairs.height, "names_linked": m.height,
         "components": m["root"].n_unique(), "names_in_dropped_components": big.height,
         "dropped_components": big["root"].n_unique(),
         "largest_kept": int(m["comp_size"].max())}, indent=1))
    log(f"[links] {m.height:,} names in {m['root'].n_unique():,} components; "
        f"{big.height:,} names in {big['root'].n_unique()} components over {MAX_COMPONENT} left unlinked")


# ------------------------------------------------------------------ step: filings_app
def step_filings_app(parts_dir: Path) -> None:
    """FILINGS_CUR with the owner key replaced by the applicant's normalized name, mapped to
    its name-change component (the applicant name falls back to the current owner when the
    case file names no owner); cur_key keeps the current-owner key, entity the applicant's
    legal-entity code (01 = individual). Built class part by class part."""
    links = pl.read_parquet(NAMELINKS, columns=["name", "root"])
    out_dir = parts_dir.parent / "parts_app"
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in CLASSES:
        q = out_dir / f"filings_app_{c}.parquet"
        if q.exists():
            continue
        p = pl.read_parquet(parts_dir / f"filings_{c}.parquet")
        a = pl.scan_parquet(APPLICANT).select("serial_number", "app_name", "app_entity") \
            .join(p.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming") \
            .unique("serial_number", keep="first")
        f = (p.rename({"okey": "cur_key"}).join(a, on="serial_number", how="left")
             .with_columns(norm_owner(pl.col("app_name")).alias("akey"))
             .with_columns(pl.when(pl.col("akey").fill_null("") != "").then(pl.col("akey"))
                           .otherwise(pl.col("cur_key")).alias("akey"))
             .join(links, left_on="akey", right_on="name", how="left")
             .with_columns(pl.coalesce("root", "akey").alias("okey"),
                           pl.col("app_entity").fill_null("").alias("entity"))
             .select("serial_number", "fdate", "reg", "minc", "ncls", "okey", "gslen", "cur_key", "akey", "entity"))
        f.write_parquet(q)
        log(f"[filings_app] {c}: {f.height:,}")
        del p, a, f
        gc.collect()
    pl.scan_parquet([out_dir / f"filings_app_{c}.parquet" for c in CLASSES]).sink_parquet(FILINGS_APP)
    s = pl.scan_parquet(FILINGS_APP).select(
        pl.len().alias("n"), (pl.col("akey") != pl.col("cur_key")).mean().alias("applicant_differs"),
        (pl.col("okey") != pl.col("akey")).mean().alias("linked"),
        (pl.col("entity") == "01").mean().alias("individual")).collect(engine="streaming")
    log(f"[filings_app] {s.row(0, named=True)}")
    (PROC / "review_longrun_filings_app_meta.json").write_text(json.dumps(s.row(0, named=True), indent=1))


# ------------------------------------------------------------------ step: cohort
def leading_cells_full() -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Leading cell per class x period, registrations per cell x period, and each owner's
    own registrations per cell x period (for a leave-one-out density): every US geocoded
    registration in the record filed 1995-2009."""
    r = pl.scan_parquet(FILINGS).filter(pl.col("reg").is_not_null() & pl.col("fdate").is_between(D_LO, D_HI)) \
        .select("serial_number", "minc", (pl.col("fdate") // 10000 // 5 * 5).alias("period"),
                pl.col("okey").hash(seed=SEED).alias("okh")) \
        .collect(engine="streaming")
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon") \
        .join(r.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming")
    r = r.join(ll, on="serial_number", how="inner").filter(
        pl.col("lat").is_between(18, 72) & pl.col("lon").is_between(-180, -60)).with_columns(
        (pl.col("lat") / 0.25).round().cast(pl.Int32).alias("gy"),
        (pl.col("lon") / 0.25).round().cast(pl.Int32).alias("gx"))
    top = (r.group_by("minc", "period", "gy", "gx").agg(pl.len().alias("hub_n"))
           .sort(["hub_n", "gy", "gx"], descending=[True, False, False])
           .group_by("minc", "period", maintain_order=True).first().rename({"gy": "hy", "gx": "hx"}))
    dens = r.group_by("gy", "gx", "period").agg(pl.len().alias("cell_regs"))
    own = r.group_by("okh", "gy", "gx", "period").agg(pl.len().alias("own_regs"))
    return top, dens, own


def leading_cells_frame() -> pl.DataFrame:
    """review_geo.py's leading cells (2002-2018 frame registrations), periods 1995-2005."""
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "cls", "fy", "dom_us"])
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon") \
        .join(b.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming")
    d = b.join(ll, on="serial_number", how="left").filter(
        pl.col("dom_us").fill_null(False) & pl.col("lat").is_not_null()
        & pl.col("lat").is_between(18, 72) & pl.col("lon").is_between(-180, -60)).with_columns(
        (pl.col("lat") / 0.25).round().cast(pl.Int32).alias("gy"),
        (pl.col("lon") / 0.25).round().cast(pl.Int32).alias("gx"),
        (pl.col("fy").clip(1995, 2019) // 5 * 5).alias("period"))
    top = (d.group_by("cls", "period", "gy", "gx").agg(pl.len().alias("n"))
           .sort(["n", "gy", "gx"], descending=[True, False, False])
           .group_by("cls", "period", maintain_order=True).first())
    return top.filter(pl.col("period") <= 2005).select(
        pl.col("cls").cast(pl.Int16).cast(pl.Int8).alias("minc"), "period",
        pl.col("gy").alias("fy_hy"), pl.col("gx").alias("fy_hx"), pl.col("n").alias("frame_hub_n"))


def step_cohort() -> None:
    # owners are aggregated on a 64-bit hash of the normalized name (about 4.8 million
    # names, so a collision is improbable); the name itself is kept for cohort owners
    okh = pl.col("okey").hash(seed=SEED).alias("okh")
    first = pl.scan_parquet(FILINGS).select(okh, "fdate").group_by("okh").agg(pl.col("fdate").min().alias("d0")) \
        .collect(engine="streaming")
    n_owners_all = first.height
    coh = first.filter(pl.col("d0").is_between(D_LO, D_HI))
    del first
    gc.collect()
    extra = [c for c in ("entity", "cur_key", "akey") if c in pl.scan_parquet(FILINGS).collect_schema().names()]
    f = pl.scan_parquet(FILINGS).select("serial_number", "fdate", "reg", "minc", "ncls", "okey", "gslen", *extra) \
        .with_columns(okh).join(coh.lazy(), on="okh", how="inner").collect(engine="streaming")
    log(f"[cohort] {f.height:,} applications of {coh.height:,} owners whose first application is dated "
        f"{D_LO}-{D_HI} (of {n_owners_all:,} owners)")
    day = f.filter(pl.col("fdate") == pl.col("d0"))
    batch = day.group_by("okh").agg(pl.len().alias("nday"), pl.col("serial_number").min().alias("dserial"))
    deb = day.join(batch, left_on=["okh", "serial_number"], right_on=["okh", "dserial"], how="inner") \
        .select("okh", "okey", "d0", pl.col("serial_number").alias("dserial"), pl.col("minc").alias("dcls"),
                pl.col("ncls").alias("dncls"), pl.col("reg").alias("dreg"), "gslen", "nday",
                *[pl.col(c).alias(f"debut_{c}") for c in extra])
    del day, batch
    gc.collect()
    n_names = deb["okey"].n_unique()
    log(f"[cohort] {deb.height:,} debut rows, {n_names:,} distinct names")
    # later applications of cohort owners
    fl = f.select("okh", "fdate", "d0").filter(pl.col("fdate") > pl.col("d0"))
    del f
    gc.collect()
    agg = []
    for h in HORIZONS:
        agg += [((pl.col("fdate") <= plus_years(pl.col("d0"), h))).sum().cast(pl.Int32).alias(f"n{h}"),
                ((pl.col("fdate") >= plus_years(pl.col("d0"), h - 1))
                 & (pl.col("fdate") <= plus_years(pl.col("d0"), h + 1))).any().alias(f"still{h}")]
    later = fl.group_by("okh").agg(*agg, pl.len().cast(pl.Int32).alias("n_ever"))
    del fl
    gc.collect()
    deb = deb.join(later, on="okh", how="left").with_columns(
        *[pl.col(f"n{h}").fill_null(0) for h in HORIZONS], *[pl.col(f"still{h}").fill_null(False) for h in HORIZONS],
        pl.col("n_ever").fill_null(0))
    # illustration: Omniture and Shopify in the record
    illus = {}
    keycols = ["okey"] + [c for c in ("akey", "cur_key") if c in extra]
    for nm in ("OMNITURE", "SHOPIFY"):
        illus[nm] = pl.scan_parquet(FILINGS).filter(pl.any_horizontal([pl.col(c).str.contains(nm) for c in keycols])) \
            .collect(engine="streaming").sort("fdate", "serial_number")
    top, dens, own = leading_cells_full()
    gc.collect()
    # debut geocode
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon", "geo_src") \
        .join(deb.lazy().select(pl.col("dserial").alias("serial_number")), on="serial_number", how="semi") \
        .collect(engine="streaming").unique("serial_number", keep="first")
    og = pl.scan_parquet(PROC / "owner_geo.parquet").select("serial_number", "owner_city", "owner_state",
                                                            "owner_country") \
        .join(deb.lazy().select(pl.col("dserial").alias("serial_number")), on="serial_number", how="semi") \
        .collect(engine="streaming").unique("serial_number", keep="first")
    deb = deb.join(ll.rename({"serial_number": "dserial"}), on="dserial", how="left") \
        .join(og.rename({"serial_number": "dserial"}), on="dserial", how="left")
    del ll, og
    n_deb = deb.height
    ctry = deb.group_by(pl.col("owner_country").fill_null("?")).len().sort("len", descending=True).head(8)
    deb = deb.filter(pl.col("lat").is_not_null() & pl.col("lat").is_between(18, 72)
                     & pl.col("lon").is_between(-180, -60))
    log(f"[cohort] {deb.height:,} of {n_deb:,} debut owners geocoded in the US")
    deb = deb.with_columns((pl.col("lat") / 0.25).round().cast(pl.Int32).alias("gy"),
                           (pl.col("lon") / 0.25).round().cast(pl.Int32).alias("gx"),
                           (pl.col("d0") // 10000).cast(pl.Int16).alias("dyear"),
                           (pl.col("d0") // 10000 // 5 * 5).cast(pl.Int32).alias("period"))
    deb = deb.join(top, left_on=["dcls", "period"], right_on=["minc", "period"], how="left") \
        .join(dens, on=["gy", "gx", "period"], how="left").join(own, on=["okh", "gy", "gx", "period"], how="left") \
        .with_columns(pl.col("cell_regs").fill_null(0), pl.col("own_regs").fill_null(0)) \
        .with_columns((pl.col("cell_regs") - pl.col("own_regs")).alias("cell_regs_loo")).drop("okh")
    del own
    ftop = leading_cells_frame()
    deb = deb.join(ftop, left_on=["dcls", "period"], right_on=["minc", "period"], how="left")
    cs = json.loads((RES / "review_geo.json").read_text())["nexus"]["centres"]
    lat, lon = deb["lat"].to_numpy(), deb["lon"].to_numpy()
    dn = np.column_stack([rg.hav(lat, lon, c["lat"], c["lon"]) for c in cs])
    deb = deb.with_columns(
        pl.Series("d_hub", rg.hav(lat, lon, deb["hy"].to_numpy() * 0.25, deb["hx"].to_numpy() * 0.25)),
        pl.Series("d_hub_frame", rg.hav(lat, lon, deb["fy_hy"].fill_null(0).to_numpy() * 0.25,
                                        deb["fy_hx"].fill_null(0).to_numpy() * 0.25)),
        pl.Series("d_nexus", dn.min(1)), pl.Series("nexus_id", dn.argmin(1).astype(np.int8)))
    deb = deb.with_columns(pl.when(pl.col("fy_hy").is_null()).then(None).otherwise(pl.col("d_hub_frame"))
                           .alias("d_hub_frame"))
    # counsel and basis of the debut application
    ce = pl.scan_parquet(PROC / "case_extras.parquet").select(
        "serial_number", "attorney_name", "intent_to_use_in", "filing_basis_current_44e_in",
        "filing_basis_current_66a_in") \
        .join(deb.lazy().select(pl.col("dserial").alias("serial_number")), on="serial_number", how="semi") \
        .collect(engine="streaming").unique("serial_number", keep="first").select(
        pl.col("serial_number").alias("dserial"),
        (pl.col("attorney_name").fill_null("").str.len_chars() > 0).alias("counsel"),
        (pl.col("intent_to_use_in") == "T").fill_null(False).alias("itu"),
        (pl.col("filing_basis_current_44e_in") == "T").fill_null(False).alias("b44e"),
        (pl.col("filing_basis_current_66a_in") == "T").fill_null(False).alias("b66a"))
    deb = deb.join(ce, on="dserial", how="left").with_columns(
        *[pl.col(c).fill_null(False) for c in ("counsel", "itu", "b44e", "b66a")],
        pl.col("okey").str.len_chars().cast(pl.Int16).alias("name_len"))
    deb = deb.sort("okey")
    deb.write_parquet(COHORT)
    meta = {"owners_in_record": n_owners_all, "debut_owners_in_window": n_deb, "geocoded_us": deb.height,
            "debut_country_top": [list(r) for r in ctry.iter_rows()]}
    illus_out = {}
    for nm, s in illus.items():
        illus_out[nm] = {"n_applications": s.height, "owners": s["okey"].unique().to_list()[:10],
                         "first": [list(r) for r in s.head(5).select("serial_number", "fdate", *keycols, "minc")
                                   .iter_rows()]}
        ser = s.head(5)["serial_number"].to_list()
        g = pl.scan_parquet(PROC / "owner_geo.parquet").filter(pl.col("serial_number").is_in(ser)) \
            .select("serial_number", "owner_city", "owner_state", "owner_country").collect()
        illus_out[nm]["first_geo"] = [list(r) for r in g.iter_rows()]
    (PROC / f"review_longrun_cohort{SUFFIX}_meta.json").write_text(json.dumps({"meta": meta, "illustration": illus_out},
                                                                     indent=1, default=str))
    log(f"[cohort] written {COHORT.name}: {deb.height:,} owners")


# ------------------------------------------------------------------ step: extras
def norm_map(names: pl.Series, normalize) -> pl.DataFrame:
    u = names.drop_nulls().unique()
    return pl.DataFrame({"raw": u, "norm": [normalize(s) for s in u.to_list()]})


def step_extras() -> None:
    from sec_link import normalize
    coh = pl.read_parquet(COHORT, columns=["okey", "d0", "dserial", "dreg"])
    ap = pl.scan_parquet(FILINGS).select("serial_number", "okey", "fdate") \
        .join(coh.lazy().select("okey"), on="okey", how="semi").collect(engine="streaming")
    log(f"[extras] {ap.height:,} applications of {coh.height:,} cohort owners")
    # raw owner names of those applications (sec_link.normalize, as in teece_who_collects.py):
    # the applicant as filed (applicant mode) or the current owner (current mode)
    raw = []
    for c in CLASSES:
        raw.append(pl.scan_parquet(PROC / f"tm_class{c}.parquet").select("serial_number", "owner_name")
                   .join(ap.lazy().select("serial_number"), on="serial_number", how="semi")
                   .collect(engine="streaming"))
    raw = pl.concat(raw).unique("serial_number", keep="first")
    if MODE == "applicant":
        app = pl.scan_parquet(APPLICANT).select("serial_number", "app_name") \
            .join(ap.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming")
        raw = raw.join(app, on="serial_number", how="left").select(
            "serial_number", pl.when(pl.col("app_name").fill_null("") != "").then(pl.col("app_name"))
            .otherwise(pl.col("owner_name")).alias("owner_name"))
        del app
    onm = norm_map(raw["owner_name"], normalize).rename({"raw": "owner_name", "norm": "nn"})
    ap = ap.join(raw, on="serial_number", how="left").join(onm, on="owner_name", how="left").with_columns(
        pl.col("nn").str.split(" ").list.first().alias("nfirst"))
    del raw, onm
    gc.collect()
    log("[extras] owner names normalized")
    DOC = pl.scan_csv(RAWA / "tm_docid.csv", infer_schema_length=0).select("rf_id", "serial") \
        .filter(pl.col("serial").is_not_null()) \
        .join(ap.lazy().select(pl.col("serial_number").alias("serial")), on="serial", how="semi") \
        .collect(engine="streaming")
    rf = DOC.select("rf_id").unique()
    A = pl.scan_csv(RAWA / "tm_assignment.csv", infer_schema_length=0).select("rf_id", "record_dt", "convey_text") \
        .join(rf.lazy(), on="rf_id", how="semi").collect(engine="streaming")
    C = pl.read_csv(RAWA / "tm_convey.csv", infer_schema_length=0)
    T = A.join(C, on="rf_id").filter(pl.col("conv_group").is_in(["assignment", "merger"])).with_columns(
        pl.col("convey_text").fill_null("").str.to_lowercase().alias("ct"),
        pl.col("record_dt").cast(pl.Int32, strict=False).alias("rdt")).filter(
        ~pl.col("ct").str.contains("undivided")).with_columns(pl.col("ct").str.contains(DISTRESS).alias("distressed")) \
        .select("rf_id", "rdt", "distressed")
    del A, C
    OR = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0).select("rf_id", "or_name", "or_legal_entity_text") \
        .join(T.lazy().select("rf_id"), on="rf_id", how="semi").collect(engine="streaming")
    EE = pl.scan_csv(RAWA / "tm_assignee.csv", infer_schema_length=0).select("rf_id", "ee_name", "ee_legal_entity_text") \
        .join(T.lazy().select("rf_id"), on="rf_id", how="semi").collect(engine="streaming")
    orn = norm_map(OR["or_name"], normalize).rename({"raw": "or_name", "norm": "or_norm"})
    een = norm_map(EE["ee_name"], normalize).rename({"raw": "ee_name", "norm": "ee_norm"})
    T = T.join(DOC, on="rf_id").join(OR.join(orn, on="or_name"), on="rf_id").join(EE.join(een, on="ee_name"), on="rf_id")
    log(f"[extras] {T.height:,} transfer rows touching cohort applications")
    x = T.join(ap.select(pl.col("serial_number").alias("serial"), "okey", "nn", "nfirst", "fdate"), on="serial").filter(
        (pl.col("rdt") > pl.col("fdate")) & (pl.col("or_norm") == pl.col("nn")) & (pl.col("ee_norm") != pl.col("nn"))
        & (pl.col("ee_norm").str.split(" ").list.first() != pl.col("nfirst"))
        & (pl.col("or_legal_entity_text").fill_null("") != "INDIVIDUAL")
        & (pl.col("ee_legal_entity_text").fill_null("") != "INDIVIDUAL")
        & ~pl.col("distressed") & ~pl.col("or_name").str.to_lowercase().str.contains(DISTRESS))
    if MODE == "applicant":   # the buyer must lie outside the owner's name-change component
        x = x.with_columns(norm_owner(pl.col("ee_name")).alias("ee_key")).join(
            pl.read_parquet(NAMELINKS, columns=["name", "root"]), left_on="ee_key", right_on="name", how="left") \
            .filter(pl.coalesce("root", "ee_key") != pl.col("okey"))
    per_serial = x.group_by("serial").agg(pl.col("rdt").min().alias("acq_rdt"), pl.col("okey").first())
    acq = per_serial.group_by("okey").agg(pl.col("acq_rdt").min().alias("acq_date"),
                                          pl.len().cast(pl.Int32).alias("acq_serials"))
    # check against teece_acquired on frame registrations
    ta = pl.read_parquet(PROC / "teece_acquired.parquet", columns=["serial_number", "acquired"]) \
        .join(ap.select("serial_number"), on="serial_number", how="semi")
    chk = ta.join(per_serial.select(pl.col("serial").alias("serial_number"), pl.lit(True).alias("mine")),
                  on="serial_number", how="left").with_columns(pl.col("mine").fill_null(False))
    check = {"frame_serials": chk.height, "teece_rate": float(chk["acquired"].mean()),
             "this_rate": float(chk["mine"].mean()), "agree": float((chk["acquired"] == chk["mine"]).mean())}
    log(f"[extras] acquisitions: {acq.height:,} owners; frame check {check}")
    del T, x, OR, EE, DOC, ap, ta, chk
    gc.collect()
    # ten-year renewal of the debut registration
    ev = pl.scan_parquet(PROC / "case_events.parquet").filter(pl.col("code").is_in(RENEW_CODES)) \
        .select("serial_number", "date") \
        .join(coh.lazy().filter(pl.col("dreg").is_not_null()).select(pl.col("dserial").alias("serial_number")),
              on="serial_number", how="semi").collect(engine="streaming")
    ev = ev.join(coh.select(pl.col("dserial").alias("serial_number"), "dreg"), on="serial_number").filter(
        (pl.col("date") >= plus_years(pl.col("dreg"), 9)) & (pl.col("date") < plus_years(pl.col("dreg"), 12)))
    ren = ev.group_by("serial_number").agg(pl.col("date").min().alias("renew_date")).rename(
        {"serial_number": "dserial"})
    # Form D and 8-A listing, by owner key
    fm = pl.read_parquet(PROC / "funding_owner_match.parquet", columns=["owner_name", "first_formd_date", "ipo_date"]) \
        .with_columns(norm_owner(pl.col("owner_name")).alias("okey"))
    if MODE == "applicant":   # the same name-change components as the owner key
        fm = fm.join(pl.read_parquet(NAMELINKS, columns=["name", "root"]), left_on="okey", right_on="name",
                     how="left").with_columns(pl.coalesce("root", "okey").alias("okey")).drop("root")
    fm = fm.group_by("okey").agg(
        pl.col("first_formd_date").min(), pl.col("ipo_date").min()).with_columns(
        pl.col("first_formd_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("formd_date"),
        pl.col("ipo_date").dt.strftime("%Y%m%d").cast(pl.Int32).alias("ipo_d")).select("okey", "formd_date", "ipo_d")
    out = coh.select("okey", "dserial").join(acq, on="okey", how="left").join(ren, on="dserial", how="left") \
        .join(fm, on="okey", how="left").drop("dserial")
    out.write_parquet(EXTRAS)
    (PROC / f"review_longrun_extras{SUFFIX}_meta.json").write_text(json.dumps(
        {"acq_check_vs_teece_acquired": check, "assignment_record_end": 20240131}, indent=1))
    log(f"[extras] written {EXTRAS.name}: acquired {out['acq_date'].is_not_null().mean():.4f}, "
        f"renewed {out['renew_date'].is_not_null().mean():.4f}, Form D {out['formd_date'].is_not_null().mean():.4f}, "
        f"8-A {out['ipo_d'].is_not_null().mean():.4f}")


# ------------------------------------------------------------------ estimator
class FEMulti:
    """OLS of several outcomes on one regressor matrix, fixed effects absorbed by
    demeaning, cluster-robust covariance (G/(G-1) (n-1)/(n-k), as combined_model.Design),
    and the cross-outcome covariance from the stored cluster scores."""

    def __init__(self, fe: np.ndarray | None, cl: np.ndarray, X: np.ndarray, names: list[str]):
        self.fe = fe
        if fe is not None:
            self.nfe = int(fe.max()) + 1
            self.cnt = np.maximum(np.bincount(fe, minlength=self.nfe), 1).astype(np.float64)
        Xd = np.empty(X.shape, dtype=np.float64)
        for j in range(X.shape[1]):
            Xd[:, j] = self.dm(X[:, j].astype(np.float64))
        keep = (Xd ** 2).sum(0) > 1e-9 * len(Xd)
        self.names = [n for n, k in zip(names, keep) if k]
        self.Xd = np.ascontiguousarray(Xd[:, keep])
        del Xd
        self.inv = np.linalg.inv(self.Xd.T @ self.Xd)
        self.cl = cl
        self.G = int(cl.max()) + 1
        self.n, self.k = self.Xd.shape
        self.c = (self.G / (self.G - 1)) * ((self.n - 1) / (self.n - self.k))
        self.res: dict[str, tuple] = {}

    def dm(self, v: np.ndarray) -> np.ndarray:
        if self.fe is None:
            return v
        return v - (np.bincount(self.fe, weights=v, minlength=self.nfe) / self.cnt)[self.fe]

    def fit(self, name: str, y: np.ndarray) -> dict:
        yd = self.dm(np.asarray(y, dtype=np.float64))
        b = self.inv @ (self.Xd.T @ yd)
        e = yd - self.Xd @ b
        S = np.column_stack([np.bincount(self.cl, weights=self.Xd[:, j] * e, minlength=self.G)
                             for j in range(self.k)])
        self.res[name] = (b, S, float(np.mean(y)))
        V = self.c * self.inv @ (S.T @ S) @ self.inv
        return {nm: (float(b[i]), float(math.sqrt(max(V[i, i], 0)))) for i, nm in enumerate(self.names)}

    def V(self, a: str, b_: str) -> np.ndarray:
        return self.c * self.inv @ (self.res[a][1].T @ self.res[b_][1]) @ self.inv

    def idx(self, nm: str) -> int:
        return self.names.index(nm)


# ------------------------------------------------------------------ step: fit
CONTROLS = ["counsel", "itu", "b44e", "b66a", "multi", "log_len", "log_day", "log_dens"]


def build(d: pl.DataFrame) -> pl.DataFrame:
    e = pl.read_parquet(EXTRAS)
    d = d.join(e, on="okey", how="left")
    p = lambda b: (100 * b.cast(pl.Float64))  # noqa: E731
    cols = []
    for h in HORIZONS:
        acq = (pl.col("acq_date").is_not_null() & (pl.col("acq_date") <= plus_years(pl.col("d0"), h)))
        cols += [p(pl.col(f"still{h}")).alias(f"still{h}"),
                 (100 * pl.col(f"n{h}").cast(pl.Float64).log1p()).alias(f"ln{h}"),
                 p(pl.col(f"n{h}") == 0).alias(f"none{h}"),
                 *[p(pl.col(f"n{h}") >= t).alias(f"t{t}_{h}") for t in (10, 25, 50)],
                 p(acq).alias(f"acq{h}"), p(pl.col(f"still{h}") | acq).alias(f"alive{h}"),
                 p(pl.col("ipo_d").is_not_null() & (pl.col("ipo_d") > pl.col("d0"))
                   & (pl.col("ipo_d") <= plus_years(pl.col("d0"), h))).alias(f"ipo{h}")]
    cols += [p(pl.col("formd_date").is_not_null() & (pl.col("formd_date") > pl.col("d0"))).alias("formd"),
             pl.when(pl.col("dreg").is_not_null() & (pl.col("dreg") <= 20141231))
             .then(p(pl.col("renew_date").is_not_null())).otherwise(None).alias("renew")]
    d = d.with_columns(cols)
    # top 1% of further applications within debut year x class (random tie-break, seeded)
    rng = np.random.default_rng(SEED)
    d = d.with_columns(pl.Series("u", rng.random(d.height)))
    d = d.with_columns(*[(100 * (((pl.col(f"n{h}") + pl.col("u")).rank("ordinal").over("dcls", "dyear") - 0.5)
                                 / pl.len().over("dcls", "dyear") >= 0.99).cast(pl.Float64)).alias(f"top1_{h}")
                         for h in HORIZONS])
    d = d.with_columns(
        pl.col("counsel").cast(pl.Float64), pl.col("itu").cast(pl.Float64), pl.col("b44e").cast(pl.Float64),
        pl.col("b66a").cast(pl.Float64), (pl.col("dncls") >= 2).cast(pl.Float64).alias("multi"),
        (pl.col("gslen").cast(pl.Float64) + 1).log().alias("log_len"),
        (pl.col("nday") - 1).cast(pl.Float64).log1p().alias("log_day"),
        pl.col("cell_regs_loo").cast(pl.Float64).log1p().alias("log_dens"),
        *[((pl.col("d_hub") >= lo) & (pl.col("d_hub") < hi)).cast(pl.Float64).alias(f"ch_{lo}_{hi}")
          for lo, hi in EDGES],
        *[((pl.col("d_nexus") >= lo) & (pl.col("d_nexus") < hi)).cast(pl.Float64).alias(f"nx_{lo}_{hi}")
          for lo, hi in EDGES],
        (pl.col("d_hub") >= 200).cast(pl.Float64).alias("ch_200_up"),
        (pl.col("d_nexus") >= 200).cast(pl.Float64).alias("nx_200_up"),
        pl.format("{}_{}", pl.col("dcls"), pl.col("dyear")).alias("fe_key"),
        pl.format("{}_{}", pl.col("gy"), pl.col("gx")).alias("cl_key"),
        pl.col("dcls").is_in(list(TECH)).alias("tech"))
    # outcomes and dummies in float32 (sums are taken in float64 in FEMulti)
    f32 = [c for c in d.columns if c in OUTCOMES or c == "renew" or c.startswith(("ch_", "nx_"))]
    d = d.with_columns([pl.col(c).cast(pl.Float32) for c in f32])
    return d.drop([c for c in ("u", "geo_src", "owner_country") if c in d.columns])


OUTCOMES = [f"{o}{h}" for h in HORIZONS for o in ("still", "alive", "acq", "ipo", "ln", "none")] + \
           [f"{o}_{h}" for h in HORIZONS for o in ("t10", "t25", "t50", "top1")] + ["formd"]
TAIL = ["t10", "t25", "t50", "top1"]
FAMILIES = {"still": "still{}", "alive": "alive{}", "acq": "acq{}", "t10": "t10_{}", "t25": "t25_{}",
            "t50": "t50_{}", "top1": "top1_{}", "ln": "ln{}", "ipo": "ipo{}", "none": "none{}"}


codes = tc.codes


def run_model(d: pl.DataFrame, prefix: str, controls: list[str], outcomes: list[str],
              fe: bool = True) -> tuple[FEMulti, dict]:
    bands = [f"{prefix}_{b}" for b in BANDS]
    xs = bands + controls
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs])
    m = FEMulti(codes(d["fe_key"]) if fe else None, codes(d["cl_key"]), X, xs)
    del X
    out = {}
    nan = (float("nan"), float("nan"))
    for y in outcomes:
        yy = d[y].to_numpy().astype(np.float64)
        r = m.fit(y, yy)
        out[y] = {"bands": {b: [round(r.get(f"{prefix}_{b}", nan)[0], 4), round(r.get(f"{prefix}_{b}", nan)[1], 4)]
                            for b in BANDS},
                  "mean": round(float(yy.mean()), 4), "n": m.n}
    out["_n"], out["_clusters"] = m.n, m.G
    out["_band_n"] = {b: int(d[f"{prefix}_{b}"].sum()) for b in BANDS}
    out["_band_cells"] = {b: d.filter(pl.col(f"{prefix}_{b}") == 1)["cl_key"].n_unique() for b in BANDS}
    return m, out


def ratio_block(m: FEMulti, d: pl.DataFrame, prefix: str, fam: str, raw: bool) -> dict:
    """Rate in band k over rate in 0-10 for k = 100-200 and 200+, by horizon, and the
    change from 5 to 15 years. raw=True: m is the no-FE band-means model (all six bands)."""
    b0 = f"{prefix}_0_10"
    out = {}
    grads = {}
    far200 = f"{prefix}_200_up"
    for h in HORIZONS:
        y = FAMILIES[fam].format(h)
        b = m.res[y][0]
        V = m.V(y, y)
        if raw:
            m0, i0 = b[m.idx(b0)], m.idx(b0)
            rr = {}
            for far in (f"{prefix}_100_200", far200):
                i1 = m.idx(far)
                r = b[i1] / m0
                g = np.zeros(m.k); g[i1] = 1 / m0; g[i0] = -b[i1] / m0 ** 2
                rr[far.replace(prefix + "_", "")] = (r, g)
        else:
            base = float(d.filter(pl.col(far200) == 1)[y].mean())
            i0 = m.idx(b0)
            rr = {}
            for far in (f"{prefix}_100_200", far200):
                num = base + (b[m.idx(far)] if far != far200 else 0.0)
                den = base + b[i0]
                g = np.zeros(m.k)
                if far != far200:
                    g[m.idx(far)] = 1 / den
                g[i0] = -num / den ** 2
                rr[far.replace(prefix + "_", "")] = (num / den, g)
        out[str(h)] = {k: [round(float(v[0]), 4), round(float(math.sqrt(max(v[1] @ V @ v[1], 0))), 4)]
                       for k, v in rr.items()}
        grads[h] = {k: v for k, v in rr.items()}
    for k in grads[5]:
        r5, g5 = grads[5][k]
        r15, g15 = grads[15][k]
        y5, y15 = FAMILIES[fam].format(5), FAMILIES[fam].format(15)
        var = g15 @ m.V(y15, y15) @ g15 + g5 @ m.V(y5, y5) @ g5 - 2 * g15 @ m.V(y15, y5) @ g5
        out[f"change_15_minus_5_{k}"] = [round(float(r15 - r5), 4), round(float(math.sqrt(max(var, 0))), 4)]
    return out


def coef_change(m: FEMulti, fam: str, prefix: str) -> dict:
    """Band coefficient at 15 years minus at 5 years, with the cross-horizon covariance."""
    y5, y15 = FAMILIES[fam].format(5), FAMILIES[fam].format(15)
    out = {}
    for b in BANDS:
        i = m.idx(f"{prefix}_{b}")
        var = m.V(y15, y15)[i, i] + m.V(y5, y5)[i, i] - 2 * m.V(y15, y5)[i, i]
        out[b] = [round(float(m.res[y15][0][i] - m.res[y5][0][i]), 4), round(float(math.sqrt(max(var, 0))), 4)]
    return out


def check_design(d: pl.DataFrame, y: str) -> dict:
    """FEMulti against combined_model.Design.ols on one outcome (same FE and clusters)."""
    xs = [f"ch_{b}" for b in BANDS] + CONTROLS
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    dd = d.select(pl.col("fe_key").alias("fe"), pl.col("cl_key").alias("owner_key"))
    des = cm.Design(dd, fe="fe")
    r = des.ols(d[y].to_numpy().astype(np.float64), X, xs)
    m = FEMulti(codes(d["fe_key"]), codes(d["cl_key"]), X.astype(np.float64), xs)
    r2 = m.fit(y, d[y].to_numpy())
    diff = max(max(abs(r[k][0] - r2[k][0]), abs(r[k][1] - r2[k][1])) for k in xs[:5])
    return {"outcome": y, "design_0_10": [r["ch_0_10"][0], r["ch_0_10"][1]],
            "femulti_0_10": list(r2["ch_0_10"]), "max_abs_diff_bands": diff}


def step_fit() -> None:
    d = build(pl.read_parquet(COHORT))
    log(f"[fit] {d.height:,} owners, {d['cl_key'].n_unique():,} debut cells, {d['fe_key'].n_unique()} FE cells")
    res: dict = {"spec": {"cohort": f"first application dated {D_LO}-{D_HI}, US geocoded",
                          "fe": "debut class x debut year", "cluster": "debut 0.25-degree cell",
                          "controls": CONTROLS, "bands_against": "200+ miles", "tie_seed": SEED,
                          "record_last_filing": 20260403, "assignment_record_end": 20240131}}
    res["check_vs_design"] = check_design(d, "top1_15")
    log(f"[fit] estimator check {res['check_vs_design']}")
    # descriptives
    desc = {"n_owners": d.height, "debut_cells": d["cl_key"].n_unique(),
            "outcome_means": {y: round(float(d[y].mean()), 4) for y in OUTCOMES},
            "renew_sample": int(d["renew"].is_not_null().sum()),
            "renew_mean": round(float(d["renew"].mean()), 4),
            "further_mean": {str(h): round(float(d[f"n{h}"].mean()), 3) for h in HORIZONS},
            "further_p99": {str(h): float(d[f"n{h}"].quantile(0.99)) for h in HORIZONS},
            "tech_share": round(float(d["tech"].mean()), 4),
            "distinct_name_share": round(float((d["name_len"] >= 12).mean()), 4),
            "by_debut_year": {str(k): v for k, v in d.group_by("dyear").len().sort("dyear").iter_rows()}}
    for pre, col in (("ch", "d_hub"), ("nx", "d_nexus")):
        rows = []
        for lo, hi in EDGES + [(200, 1e9)]:
            s = d.filter((pl.col(col) >= lo) & (pl.col(col) < hi))
            rows.append({"band": f"{lo}-{hi if hi < 1e8 else '+'}", "n": s.height,
                         "share": round(s.height / d.height, 4), "cells": s["cl_key"].n_unique(),
                         **{y: round(float(s[y].mean()), 4) for y in
                            ["still5", "still10", "still15", "alive15", "acq15", "top1_5", "top1_15",
                             "t10_5", "t10_15", "t25_15", "t50_15", "formd", "ipo15"]},
                         "renew": round(float(s["renew"].mean()), 4) if s["renew"].is_not_null().any() else None,
                         "further15_mean": round(float(s["n15"].mean()), 3)})
        desc[f"bands_{pre}"] = rows
    # leading locations by class (1995-99, 2000-04, 2005-09) and agreement with review_geo's cells
    lead = d.group_by("dcls", "period").agg(pl.col("hy").first(), pl.col("hx").first(), pl.col("hub_n").first(),
                                             pl.col("fy_hy").first(), pl.col("fy_hx").first()).sort("dcls", "period")
    desc["hub_agreement_class_periods"] = round(float(((lead["hy"] == lead["fy_hy"]) & (lead["hx"] == lead["fy_hx"]))
                                                      .fill_null(False).mean()), 4)
    desc["hub_agreement_owners"] = round(float(((d["hy"] == d["fy_hy"]) & (d["hx"] == d["fy_hx"]))
                                               .fill_null(False).mean()), 4)
    cells = d.group_by("gy", "gx").agg(pl.col("owner_city").mode().first(), pl.col("owner_state").mode().first())
    lead = lead.join(cells.rename({"gy": "hy", "gx": "hx"}), on=["hy", "hx"], how="left")
    desc["hub_places"] = {k: v for k, v in lead.with_columns(pl.format("{}, {}", "owner_city", "owner_state")
                                                              .alias("place")).group_by("place").len()
                          .sort("len", descending=True).iter_rows()}
    desc["tech_hubs"] = [list(r) for r in lead.filter(pl.col("dcls").is_in(list(TECH))).select(
        "dcls", "period", "owner_city", "owner_state", "hub_n").iter_rows()]
    res["descriptives"] = desc
    log("[fit] descriptives done")
    # main models
    m_ch, res["class_hub"] = run_model(d, "ch", CONTROLS, OUTCOMES)
    res["class_hub_change_15_minus_5"] = {f: coef_change(m_ch, f, "ch") for f in FAMILIES}
    res["ratios_adjusted"] = {f: ratio_block(m_ch, d, "ch", f, raw=False) for f in TAIL + ["still", "alive"]}
    del m_ch
    gc.collect()
    log("[fit] class-hub models done")
    # raw rates by band and raw ratios
    xs = [f"ch_{b}" for b in BANDS] + ["ch_200_up"]
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs])
    mr = FEMulti(None, codes(d["cl_key"]), X, xs)
    del X
    raw = {}
    for y in [FAMILIES[f].format(h) for f in TAIL + ["still", "alive", "ln"] for h in HORIZONS]:
        r = mr.fit(y, d[y].to_numpy())
        raw[y] = {k.replace("ch_", ""): [round(v[0], 4), round(v[1], 4)] for k, v in r.items()}
    res["raw_rates"] = raw
    res["ratios_raw"] = {f: ratio_block(mr, d, "ch", f, raw=True) for f in TAIL + ["still", "alive"]}
    del mr
    gc.collect()
    m_nx, res["national"] = run_model(d, "nx", CONTROLS, OUTCOMES)
    res["national_change_15_minus_5"] = {f: coef_change(m_nx, f, "nx") for f in FAMILIES}
    res["national_ratios_adjusted"] = {f: ratio_block(m_nx, d, "nx", f, raw=False) for f in TAIL + ["still"]}
    del m_nx
    gc.collect()
    log("[fit] national models done")
    main = [FAMILIES[f].format(h) for f in ("still", "alive", "acq", "none", "t10", "top1", "ln") for h in HORIZONS]
    m_nd, res["class_hub_no_density"] = run_model(d, "ch", [c for c in CONTROLS if c != "log_dens"], main)
    res["class_hub_no_density"]["ratios_adjusted"] = {f: ratio_block(m_nd, d, "ch", f, raw=False)
                                                      for f in ("t10", "top1", "still", "alive")}
    res["class_hub_no_density"]["change_15_minus_5"] = {f: coef_change(m_nd, f, "ch")
                                                        for f in ("still", "alive", "t10", "top1", "ln", "none")}
    del m_nd
    gc.collect()
    _, res["class_hub_fe_only"] = run_model(d, "ch", [], main)
    # the industry's center net of distance to the nearest national center
    _, res["class_hub_with_national_bands"] = run_model(d, "ch", [f"nx_{b}" for b in BANDS] + CONTROLS, main)
    log("[fit] variants done")
    sub = {"tech": pl.col("tech"), "nontech": ~pl.col("tech"), "distinct_names": pl.col("name_len") >= 12,
           "debut_2001_2007": pl.col("dyear").is_between(2001, 2007)}
    hub_nyc = rg.hav(d["hy"].to_numpy() * 0.25, d["hx"].to_numpy() * 0.25, 40.75, -74.0) < 50
    d = d.with_columns(pl.Series("hub_nyc", hub_nyc))
    res["descriptives"]["share_owners_nyc_led_classes"] = round(float(hub_nyc.mean()), 4)
    sub["nyc_led_classes"] = pl.col("hub_nyc")
    sub["other_led_classes"] = ~pl.col("hub_nyc")
    sub["counsel"] = pl.col("counsel") == 1
    if "debut_entity" in d.columns:     # applicant's legal-entity code: 01 = individual
        sub["individuals"] = pl.col("debut_entity") == "01"
        sub["organizations"] = pl.col("debut_entity") != "01"
        res["descriptives"]["individual_share"] = round(float((d["debut_entity"] == "01").mean()), 4)
    res["subsamples"] = {}
    keep = (["fe_key", "cl_key", "ch_200_up"] + [f"ch_{b}" for b in BANDS] + CONTROLS + main
            + [FAMILIES[f].format(h) for f in ("t10", "top1", "still") for h in HORIZONS])
    keep = list(dict.fromkeys(keep))
    for k, cond in sub.items():
        s = d.lazy().filter(cond).select(keep).collect()
        m_s, r_s = run_model(s, "ch", CONTROLS, main)
        r_s["change_15_minus_5"] = {f: coef_change(m_s, f, "ch") for f in ("still", "alive", "t10", "top1", "ln")}
        r_s["ratios_adjusted"] = {f: ratio_block(m_s, s, "ch", f, raw=False) for f in ("t10", "top1", "still")}
        res["subsamples"][k] = r_s
        del m_s, s
        gc.collect()
        log(f"[fit] subsample {k} done")
    # technology debuts by distance to the Bay Area (nearer of San Francisco and San Jose, as in
    # review_geo.py); by registration counts the leading location of 009, 038 and 042 is New York
    lat, lon = d["lat"].to_numpy(), d["lon"].to_numpy()
    d = d.with_columns(pl.Series("d_bay", np.minimum(rg.hav(lat, lon, 37.77, -122.42),
                                                     rg.hav(lat, lon, 37.34, -121.89))))
    d = d.with_columns(*[((pl.col("d_bay") >= lo) & (pl.col("d_bay") < hi)).cast(pl.Float32).alias(f"bay_{lo}_{hi}")
                         for lo, hi in EDGES], (pl.col("d_bay") >= 200).cast(pl.Float32).alias("bay_200_up"))
    s = d.lazy().filter(pl.col("tech")).select(
        list(dict.fromkeys(["fe_key", "cl_key", "bay_200_up", "d_bay"] + [f"bay_{b}" for b in BANDS] + CONTROLS + main
                           + [FAMILIES[f].format(h) for f in ("t10", "top1", "still") for h in HORIZONS]))).collect()
    m_b, r_b = run_model(s, "bay", CONTROLS, main)
    r_b["change_15_minus_5"] = {f: coef_change(m_b, f, "bay") for f in ("still", "alive", "t10", "top1", "ln")}
    r_b["ratios_adjusted"] = {f: ratio_block(m_b, s, "bay", f, raw=False) for f in ("t10", "top1", "still")}
    r_b["raw_by_band"] = [{"band": f"{lo}-{hi if hi < 1e8 else '+'}",
                           "n": int(((s["d_bay"] >= lo) & (s["d_bay"] < hi)).sum()),
                           **{y: round(float(s.filter((pl.col("d_bay") >= lo) & (pl.col("d_bay") < hi))[y].mean()), 4)
                              for y in ("still5", "still15", "alive15", "acq15", "t10_15", "top1_5", "top1_15")}}
                          for lo, hi in EDGES + [(200, 1e9)]]
    res["tech_bay_area"] = r_b
    del m_b, s
    gc.collect()
    log("[fit] technology debuts by distance to the Bay Area done")
    # renewal of the debut registration (registered by 2014)
    s = d.lazy().filter(pl.col("renew").is_not_null()).select(
        ["fe_key", "cl_key", "renew"] + [f"{p}_{b}" for p in ("ch", "nx") for b in BANDS] + CONTROLS).collect()
    _, res["renew"] = run_model(s, "ch", CONTROLS, ["renew"])
    _, res["renew_national"] = run_model(s, "nx", CONTROLS, ["renew"])
    del s
    # illustration
    meta = json.loads((PROC / f"review_longrun_cohort{SUFFIX}_meta.json").read_text())
    res["cohort_meta"] = meta["meta"]
    il = meta["illustration"]
    labels = [c["label"] for c in json.loads((RES / "review_geo.json").read_text())["nexus"]["centres"]]
    for nm in il:
        rows = []
        for r in d.filter(pl.col("okey").is_in(il[nm]["owners"])).iter_rows(named=True):
            band = next((f"{lo}-{hi}" for lo, hi in EDGES if lo <= r["d_hub"] < hi), "200+")
            rows.append({**{k: r.get(k) for k in ("okey", "d0", "dserial", "dcls", "owner_city", "owner_state",
                                                    "d_hub", "d_nexus", "n5", "n10", "n15", "acq_date",
                                                    "still15", "debut_akey", "debut_cur_key")},
                         "class_hub_band": band, "nearest_centre": labels[int(r["nexus_id"])]})
        il[nm]["in_cohort"] = rows
    res["illustration"] = il
    cur = PROC / "review_longrun_current_fit.json"
    if MODE == "applicant" and cur.exists():
        c = json.loads(cur.read_text())
        res["current_owner_identity"] = {
            "n_owners": c["descriptives"]["n_owners"], "outcome_means": c["descriptives"]["outcome_means"],
            "class_hub": {y: c["class_hub"][y] for y in main},
            "ratios_adjusted": c["ratios_adjusted"], "change_15_minus_5": c["class_hub_change_15_minus_5"]}
    OUT.write_text(json.dumps(res, indent=1, default=float))
    log(f"[fit] written {OUT}")


# ------------------------------------------------------------------ step: meta
def step_meta() -> None:
    """Merge the small check and coverage files into the results JSON (no heavy reads)."""
    r = json.loads(OUT.read_text())

    def rd(name):
        p = PROC / name
        return json.loads(p.read_text()) if p.exists() else None
    r["reproduction_review_froth"] = rd("review_longrun_repro.json")
    r["identity"] = {"filings_app": rd("review_longrun_filings_app_meta.json"),
                     "name_links": rd("review_longrun_namelinks_meta.json"),
                     "acquisition_check_applicant": rd("review_longrun_extras_meta.json"),
                     "acquisition_check_current": rd("review_longrun_extras_current_meta.json"),
                     "cohort_current": (rd("review_longrun_cohort_current_meta.json") or {}).get("meta")}
    a = pl.scan_parquet(APPLICANT).select(
        pl.len().alias("case_files"), (pl.col("app_pt") == 10).mean().alias("share_party_type_10"),
        (pl.col("app_name") == "").mean().alias("share_no_owner")).collect(engine="streaming")
    r["identity"]["applicant_parse"] = a.row(0, named=True)
    f = pl.scan_parquet(FILINGS_CUR).select(pl.len().alias("applications"), pl.col("fdate").min().alias("first"),
                                            pl.col("fdate").max().alias("last")).collect(engine="streaming")
    r["record"] = f.row(0, named=True)
    c = pl.read_parquet(COHORT, columns=["d_hub", "cell_regs_loo"]).with_columns(
        pl.when(pl.col("d_hub") < 10).then(pl.lit("0-10")).when(pl.col("d_hub") < 200).then(pl.lit("10-200"))
        .otherwise(pl.lit("200+")).alias("b"))
    r["density_by_band"] = {b: {"owners": n, "median_other_registrations_in_cell": med}
                            for b, n, med in c.group_by("b").agg(pl.len(), pl.col("cell_regs_loo").median())
                            .sort("b").iter_rows()}
    # the frame's acquisition flag on Omniture's applications (current owner of record: Adobe)
    om = [row[0] for row in r.get("illustration", {}).get("OMNITURE", {}).get("first", [])]
    if om:
        t = pl.scan_parquet(PROC / "teece_acquired.parquet").filter(pl.col("serial_number").is_in(om)) \
            .select("serial_number", "acquired").collect()
        r["illustration"]["OMNITURE"]["teece_acquired_flags"] = {s: bool(a) for s, a in t.iter_rows()}
    OUT.write_text(json.dumps(r, indent=1, default=float))
    log(f"[meta] merged into {OUT}")


# ------------------------------------------------------------------ step: tex
def step_tex() -> None:
    r = json.loads(OUT.read_text())
    ch, rat = r["class_hub"], r["ratios_adjusted"]

    def cell(v):
        b = 0.0 if abs(v[0]) < 0.005 else v[0]
        return (f"${b:+.2f}$" if b else "$0.00$") + f" ({v[1]:.2f})"

    rows = [("Still filing", "still{}"), ("Filing or acquired", "alive{}"), ("Acquired", "acq{}"),
            ("No further application", "none{}"), ("10+ further", "t10_{}"),
            ("Top 1\\%", "top1_{}")]
    lines = [r"\begin{center}\small\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{llrrrrrr}", r"\toprule",
             r"Outcome & Years & Mean & 0--10 & 10--25 & 25--50 & 50--100 & 100--200 \\", r"\midrule"]
    for lab, pat in rows:
        for i, h in enumerate(HORIZONS):
            y = pat.format(h)
            b = ch[y]["bands"]
            lines.append(f"{lab if i == 0 else ''} & {h} & {ch[y]['mean']:.1f} & "
                         + " & ".join(cell(b[k]) for k in BANDS) + r" \\")
        if lab != rows[-1][0]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}", r"", r"\medskip",
              r"\begin{tabular}{llrrrr}", r"\toprule",
              r"Rate over the rate within 10 miles & Miles & 5 years & 10 years "
              r"& 15 years & 15 minus 5 \\", r"\midrule"]

    def rc(v):
        return f"{v[0]:.2f} ({v[1]:.2f})"

    def rd(v):
        return cell(v)

    for lab, f in (("Still filing", "still"), ("Filing or acquired", "alive"),
                   ("10+ further", "t10"), ("Top 1\\%", "top1")):
        for j, (far, flab) in enumerate((("100_200", "100--200"), ("200_up", "200+"))):
            lines.append(f"{lab if j == 0 else ''} & {flab} & "
                         + " & ".join(rc(rat[f][str(h)][far]) for h in HORIZONS)
                         + f" & {rd(rat[f]['change_15_minus_5_' + far])}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"", r"\medskip",
              r"\begin{tabular}{lrrrr}", r"\toprule",
              r"0--10 miles against 200+ & Top 1\%, 5 yrs & Top 1\%, 15 yrs & Still filing, 5 yrs "
              r"& Still filing, 15 yrs \\", r"\midrule"]
    for lab, key in (("Fixed effects only", "class_hub_fe_only"),
                     ("\\quad plus filing controls", "class_hub_no_density"),
                     ("\\quad plus local density (upper panels)", "class_hub"),
                     ("\\quad plus national-center bands", "class_hub_with_national_bands")):
        blk = r[key]
        lines.append(f"{lab} & " + " & ".join(cell(blk[y]["bands"]["0_10"])
                                               for y in ("top1_5", "top1_15", "still5", "still15")) + r" \\")
    n = r["descriptives"]["n_owners"]
    sh = [x["share"] * 100 for x in r["descriptives"]["bands_ch"]]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\footnotesize Owners whose first application is dated 1995--2009, with a US address at that "
              f"application ({n:,} owners). Upper panel: points against owners 200 or more miles from the leading "
              r"location of the debut class in the debut five-year period; debut class $\times$ debut year fixed "
              r"effects; controls for counsel, filing basis, multi-class debut, description length, other "
              r"applications on the debut day and other owners' registrations from the debut cell; SEs clustered "
              r"by debut 0.25-degree cell. Shares of owners by band: "
              + ", ".join(f"{s:.1f}" for s in sh[:5]) + f"\\%; {sh[5]:.1f}\\% are farther than 200 miles. "
              r"Still filing: any application within a year either side of the horizon. Acquired: a full "
              r"assignment or merger of one of the owner's applications to another company. Middle panel: the "
              r"200+ band's raw rate plus the adjusted band differences, divided by the same for the 0--10 band "
              r"(delta-method SEs, the 200+ rate held fixed); a ratio above 1 means the far band does better. "
              r"Lower panel: the 0--10 coefficient as controls are added. Owners are applicants as filed, linked "
              r"through recorded name changes.",
              r"\end{center}"]
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[tex] written {TEX}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True,
                    choices=["repro", "applicants", "filings", "links", "filings_app", "cohort", "extras", "fit", "meta",
                             "tex"])
    ap.add_argument("--owner", default="applicant", choices=["applicant", "current"],
                    help="owner identity for the cohort, extras and fit steps")
    ap.add_argument("--budget-min", type=float, default=15.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--classes", default="")
    ap.add_argument("--parts", default=str(Path.home() / "AppData/Local/Temp/claude/C--Users-epsil/"
                                           "c5cb51e9-e351-4844-91e4-e058bfc7b1b6/scratchpad/longrun/parts"),
                    help="folder for the per-class part files of the filings step")
    a = ap.parse_args()
    set_mode(a.owner)
    if a.step == "links":
        step_links()
    elif a.step == "filings_app":
        step_filings_app(Path(a.parts))
    elif a.step == "repro":
        out = step_repro()
        p = PROC / "review_longrun_repro.json"
        p.write_text(json.dumps(out, indent=1))
    elif a.step == "applicants":
        step_applicants(Path(a.parts).parent / "app_shards", a.budget_min, a.workers)
    elif a.step == "filings":
        step_filings(a.classes.split(",") if a.classes else CLASSES, Path(a.parts))
    elif a.step == "cohort":
        step_cohort()
    elif a.step == "extras":
        step_extras()
    elif a.step == "fit":
        step_fit()
    elif a.step == "meta":
        step_meta()
    elif a.step == "tex":
        step_tex()
    log(f"[done] {a.step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
