"""Which trademark registrations are sold, and does selling concentrate near an industry's center?

Question
  With owners identified as the applicant rather than the current owner, which registrations of
  the 2002-2018 frame are sold to another company, and is selling more common near the leading
  location of geographically centralized classes? The hypothesis under test: near an industry's
  center competition churns more (firms fail more, are bought more, move toward strength), so
  being away from the center may suit some businesses. A sold mark that its buyer keeps in use
  counts as the idea continuing, not as a failure.

Frame
  data/processed/review_frame.parquet: 3,104,534 registrations issued 2002-2018, one row per
  serial at its lowest Nice class. FE key `cell` = class x registration year. surv = 100 if the
  five-year Section 8 declaration passed, else 0. atyp and lead are centered percentiles within
  class x registration year, so their coefficients are most-minus-least differences. Controls
  from the frame: log_len, basis_44e, basis_66a, counsel.

Applicant identity (built by review_longrun.py)
  okey      the applicant as filed (party type 10, otherwise the lowest party type), normalized
            with norm_owner and mapped to its component of recorded name changes
            (review_longrun_namelinks.parquet; components over 25 names left unlinked)
  cur_root  the current owner (first owner in the case file, the frame's owner_key), mapped to
            its component the same way; cur_out = cur_root differs from okey
  prior_ord the applicant's applications in the record before this one, ordered by filing date
            and serial (the convention of hypothesis_battery.owner_history)
  first     prior_ord = 0: the applicant's first application in the record
  log_owner_n_app = log(1 + the applicant's applications dated before this filing date); it
            replaces the frame's log_owner_n (a current-owner count) in the design controls
  entity    the applicant's legal-entity code; 01 = individual, anything else = organization

Sale rule (review_longrun.py step_extras, applicant mode)
  A record of the USPTO Trademark Assignment Dataset (records to 2024-01-31) is a sale of a
  frame serial when: tm_convey conv_group is 'assignment' or 'merger'; the conveyance text does
  not contain 'undivided'; it was recorded after the filing date; the assignor's name,
  normalized with sec_link.normalize, equals the applicant's; the assignee's normalized name
  differs from the applicant's and does not share its first word; neither party is recorded as
  INDIVIDUAL; neither the conveyance text nor the assignor's name matches the DISTRESS pattern;
  and the assignee (norm_owner, mapped to its name-change component) lies outside the
  applicant's component.
  Sale date: the matching assignor's execution date (exec_dt); the record date when exec_dt is
  missing, before 1950 or after the record date. A sale executed before the filing date (and
  recorded after it) is dated at the filing date.
  sold5      the first sale dated no later than the fifth anniversary of registration
             (registration date + 5 years): before the Section 8 window opens, so the
             declaration is the buyer's decision
  sold_ever  any sale recorded by 2024-01-31 (exposure differs by registration year and is
             absorbed by the class x registration-year fixed effects)
  Outcomes are 0/100. Each serial's sale is its first qualifying record (earliest sale date,
  then lowest rf_id).

Classification of a sale (its first qualifying record)
  related party when any of
    R1  the buyer's postcode equals the seller's: the assignor's recorded postcode, otherwise
        the applicant's postcode as filed (owner_geo); first five digits for US ZIPs,
        letters and digits only for other postcodes (3+ characters)
    R2  the same street line on both sides (assignor street lines are blank in records since
        2000, so R2 binds only on older records)
    R3  a shared distinctive name token: seller tokens = norm_owner tokens of the applicant's
        name and the assignor's name, buyer tokens = those of the assignee's name; a token
        counts when it has 3+ characters, is not a legal-form or connector word (LEGAL_WORDS)
        and appears in at most DF_MAX distinct normalized owner names in the record
    R4  an IP-holding pattern in the buyer's name (IP_RE: IP, IPCO, intellectual property,
        brand(s), holding(s), holdco, licensing, license(s), trademark(s))
  arm's-length = not related party.
  portfolio   other serials move in the same record (rf_id) or in records by the same assignor
              (normalized name) on the same execution date; single-mark otherwise; sole = the
              applicant had filed no other application before the sale date
  buyer size  applications in the record whose current owner lies in the buyer's name-change
              component; established = 25+
  merger vs assignment (conv_group); US buyer = assignee country blank or United States with a
  US state or a 5-digit ZIP; foreign buyer = any other recorded country.

Hand check (stages sample, precision)
  A random sample of 150 sold5 sales (seed 20261101) printed with names, addresses, conveyance
  text and dates, each labeled by reading it: sale (a business or brand sold to an unrelated
  buyer), affiliate (affiliate or IP-holding transfer), founder (founder to own company),
  trading (brand trading), unclear. Labels: data/processed/review_sales_handcheck.csv.
  Precision of the arm's-length rule = share labeled 'sale' among sampled sales the rule calls
  arm's-length ('unclear' counts against). Decision, recorded before any model is estimated:
  the primary outcome is arm's-length sold5 if that precision is at least 0.80; otherwise all
  sold5 sales, with arm's-length sold5 as a check.

Geography (US applicants geocoded)
  location    the applicant's ZIP geocode (owner_ll.parquet), inside the US box of review_geo.py;
              0.25-degree cells (gy, gx)
  period      five-year filing period, filing year clipped to 1995-2019
  leading cell the cell with the most US registrations of the class (lowest Nice class) in the
              period, counted over every registration in the record filed 1995-2019 (the rule of
              review_longrun.leading_cells_full, extended from 1995-2009 to 1995-2019); ties go
              to the lower (gy, gx)
  bands       distance to the leading cell: 0-10, 10-25, 25-50, 50-100, 100-200 against 200+
              miles; near-center (near25) = within 25 miles
  density     log(1 + other applicants' US registrations filed from the cell in the period):
              all classes (log_dens_all) and the same class (log_dens_cls)
  national    distance to the nearest of the ten national centers of review_geo.json, same bands
  centralization (one pre-specified measure) cent50 = share of the class's US registrations in
              the period filed within 50 miles of its leading cell; robustness: the share filed
              from the leading cell itself (cent_lead). In models cent50 enters in units of 10
              percentage points, centered at its sample mean. Terciles: of the 225 class-periods
              by cent50 (unweighted).

Models (linear probability, outcomes 0/100; class x registration-year FE absorbed)
  D = log_len, log_owner_n_app, basis_44e, basis_66a, counsel;  DENS = log_dens_all, log_dens_cls
  M1  y ~ bands + atyp + lead + D + DENS                       (F1: the 0-10 band)
      sequence: bands only; + atyp, lead, D; + DENS (= M1); + national-center bands
  M2  y ~ near25 + near25 x cent + cent + atyp + lead + D + DENS   (F2: near25 x cent)
      tercile version: near25, near25 x T2, near25 x T3, T2, T3 (T1 = least centralized)
  M3  y ~ atyp + lead + D                                       (F3: lead; F4: atyp)
  M5  y ~ near25 + atyp + lead + near25 x lead + near25 x atyp + D + DENS  (F5: near25 x lead;
      near25 x atyp exploratory); M5x adds cent, near25 x cent, lead x cent, near25 x lead x
      cent (exploratory)
  M6  y ~ near25 + first + first x near25 + atyp + lead + D + DENS   (F6: first x near25)
  M1a-M1d, M2 (also without density, and with the leading-cell share as the centralization measure), M2t, M3,
  M5, M5x and M6 on the primary outcome; M1a-M1d, M2, M2t, M3, M5 and M6 on the two outcomes not chosen as primary
  (arm's-length or all sales as the check, related-party sales as the contrast); M1, M2, M3, M5 and M6 on the
  primary definition's sold_ever version. SEs: two-way clustered by applicant (okey) and 0.25-degree cell
  (Cameron, Gelbach and Miller 2011, review_robust_common.MultiwayOLS); applicant-only beside.

After the sale
  (a) surv on a sold5 indicator with class x registration-year FE, overall and by terciles of
      lead and of atypicality (within class x registration year); descriptive, since a mark
      sold before the fifth anniversary was alive when sold.
  (b) arm's-length sold5 sales of US-geocoded registrations to buyers whose postcode geocodes
      in the US (ZCTA centroid, zip3 or place fallback, as geocode_owners.py): d = distance to
      the class's leading cell in the filing period. F7 = 100 x mean[1(d_buyer < d_seller) -
      F_cp(d_seller)], F_cp = the distance distribution of the class-period's US registrants
      (distinct applicant x cell), i.e. the excess share of buyers closer to the leading
      location than the seller, against buyers drawn at random from the class-period's US
      registrants. SE two-way clustered by seller applicant and buyer component. Also: mean
      distance change (miles) against the placebo, and the share within 25 miles.

Test family (fixed before estimation)
  F1  0-10 band, with density (M1)          F5  lead x near-center (M5)
  F2  near-center x centralization (M2)     F6  first-time x near-center (M6)
  F3  lead (M3)                             F7  buyer distance shift vs placebo
  F4  atypicality (M3)
  F1-F6 on the primary outcome. Two-sided p-values from the two-way clustered SEs; Holm across
  F1-F7. Each test is re-estimated in registration halves (2002-2010 vs 2011-2018) and in
  applicant-hash halves (parity of the first 8 hex digits of md5(okey)); Holm across F1-F7
  within each half; a test holds in a split when its Holm-adjusted p is below 0.05 in both
  halves with the sign of the full-sample estimate. Everything else is descriptive or
  exploratory.

Owner-attribute checks for Papers A and B
  (a) frame registrations of first-time applicants (prior_ord = 0) that current-owner names
      (battery_frame prior) classify as experienced (prior >= 1); their lead and atypicality
      against other first-time registrations (raw and within class x registration year).
  (b) review_froth.json survival_by_owner_history.prior_25plus (survival within 10 miles of the
      leading cell for owners with 25+ prior filings, -8.04, SE 2.40; review_2026-10-31.tex
      cites it): reproduced from review_geo.load / review_froth.frame, then re-estimated with
      applicant-based counts (prior_ord >= 25), and the current-owner 25+ registrations split
      into self-filed (cur_root = okey) and purchased (cur_root differs).

Literature (stage lit): Crossref searches (no key, no email address), at most 10.

Stages (memory-heavy ones through heavy_run.py; each caches its output)
  prior      data/processed/review_sales_prior.parquet       applicant histories, frame serials
  transfers  data/processed/review_sales_transfers.parquet   qualifying sale records
             data/processed/review_sales_flags.parquet       one row per frame serial
  geo        data/processed/review_sales_geo.parquet         frame serials, US geocoded
             data/processed/review_sales_cells.parquet       class x period leading cells
             data/processed/review_sales_placebo.parquet     class-period registrant distances
  buyers     data/processed/review_sales_buyers.parquet      US buyer geocodes (ZCTA, zip3, place)
  sample     data/processed/review_sales_handcheck_sample.csv (printed for labeling)
  precision  reads data/processed/review_sales_handcheck.csv; writes the decision part
  frame      data/processed/review_sales_frame.parquet       analysis frame
  base, fit, after, checks, lit, extra   parts in data/processed/review_sales_parts/ (extra: exploratory checks of
             the 100-200 mile band without Delaware applicants and of buyer-seller distance)
  report     paper/results/review_sales.json, review_sales.md, paper/split/B_teece/tab_review_sales.tex
  Order: prior, transfers, geo, buyers, sample, (labels), precision, frame, base, fit, after, checks, lit, extra,
  report. data/processed/review_sales_tokens.parquet keeps the token frequencies behind R3.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import combined_model as cm  # noqa: E402
import review_geo as rg  # noqa: E402
import review_longrun as rl  # noqa: E402
import review_robust_common as rrc  # noqa: E402
from gate_decisive_regression import norm_owner  # noqa: E402

PROC, RES = cm.PROC, cm.RES
RAWA = rl.RAWA
FRAME = PROC / "review_frame.parquet"
PRIOR = PROC / "review_sales_prior.parquet"
TRANSFERS = PROC / "review_sales_transfers.parquet"
FLAGS = PROC / "review_sales_flags.parquet"
GEO = PROC / "review_sales_geo.parquet"
CELLS = PROC / "review_sales_cells.parquet"
PLACEBO = PROC / "review_sales_placebo.parquet"
BUYERS = PROC / "review_sales_buyers.parquet"
AFRAME = PROC / "review_sales_frame.parquet"
SAMPLE = PROC / "review_sales_handcheck_sample.csv"
LABELS = PROC / "review_sales_handcheck.csv"
PARTS = PROC / "review_sales_parts"
OUT = RES / "review_sales.json"
MD = RES / "review_sales.md"
TEX = REPO / "paper" / "split" / "B_teece" / "tab_review_sales.tex"
CLASSES = rl.CLASSES
SEED = 7
SAMPLE_SEED = 20261101
N_SAMPLE = 150
EDGES = rl.EDGES
BANDS = rl.BANDS
DISTRESS = rl.DISTRESS
P_LO, P_HI = 19950101, 20191231
REC_END = 20240131
ESTABLISHED = 25
DF_MAX = 1000
PRECISION_BAR = 0.80
IP_RE = (r"\bIP\b|\bIPCO\b|\bIP ?CO\b|INTELLECTUAL PROPERTY|\bBRANDS?\b|\bHOLDINGS?\b|\bHOLDCO\b"
         r"|\bLICENSING\b|\bLICENSES?\b|\bTRADE ?MARKS?\b")
LEGAL_WORDS = {
    "INC", "INCORPORATED", "LLC", "CORP", "CORPORATION", "LTD", "LIMITED", "CO", "COMPANY", "GMBH",
    "PLC", "LLP", "PTY", "THE", "AND", "OF", "FOR", "DBA", "AKA", "FKA", "USA", "LTDA", "SPA", "SRL",
    "SAS", "SARL", "SPRL", "KGAA", "OHG", "BHD", "SDN", "PVT", "PTE", "OYJ", "ASA", "APS", "NV",
    "BV", "AB", "AG", "SA", "KK", "LP", "PC", "PA", "PLLC", "LLLP", "TRUST", "TRUSTEE", "ESTATE",
    "PARTNERSHIP", "PARTNERS", "ENTERPRISES", "ENTERPRISE", "GROUP", "INTERNATIONAL", "INTL",
    "HOLDING", "HOLDINGS", "INDUSTRIES", "SERVICES", "WITH", "FROM", "ITS", "SUCCESSOR",
    "INTEREST", "SUBSIDIARY", "DIVISION", "AMERICA", "AMERICAN", "NORTH", "SOUTH", "EAST",
    "WEST", "UNITED", "STATES", "NATIONAL", "GLOBAL", "WORLD", "WORLDWIDE",
}
US_STATES = {
    "ALABAMA": "AL", "ALASKA": "AK", "ARIZONA": "AZ", "ARKANSAS": "AR", "CALIFORNIA": "CA",
    "COLORADO": "CO", "CONNECTICUT": "CT", "DELAWARE": "DE", "DISTRICT OF COLUMBIA": "DC",
    "FLORIDA": "FL", "GEORGIA": "GA", "HAWAII": "HI", "IDAHO": "ID", "ILLINOIS": "IL", "INDIANA": "IN",
    "IOWA": "IA", "KANSAS": "KS", "KENTUCKY": "KY", "LOUISIANA": "LA", "MAINE": "ME", "MARYLAND": "MD",
    "MASSACHUSETTS": "MA", "MICHIGAN": "MI", "MINNESOTA": "MN", "MISSISSIPPI": "MS", "MISSOURI": "MO",
    "MONTANA": "MT", "NEBRASKA": "NE", "NEVADA": "NV", "NEW HAMPSHIRE": "NH", "NEW JERSEY": "NJ",
    "NEW MEXICO": "NM", "NEW YORK": "NY", "NORTH CAROLINA": "NC", "NORTH DAKOTA": "ND", "OHIO": "OH",
    "OKLAHOMA": "OK", "OREGON": "OR", "PENNSYLVANIA": "PA", "RHODE ISLAND": "RI",
    "SOUTH CAROLINA": "SC", "SOUTH DAKOTA": "SD", "TENNESSEE": "TN", "TEXAS": "TX", "UTAH": "UT",
    "VERMONT": "VT", "VIRGINIA": "VA", "WASHINGTON": "WA", "WEST VIRGINIA": "WV", "WISCONSIN": "WI",
    "WYOMING": "WY", "PUERTO RICO": "PR"}
US_COUNTRY = ["UNITED STATES", "USA", "US", "U.S.A.", "UNITED STATES OF AMERICA"]
MAIN_OUTCOME_NAMES = {"al": "arm's-length sales", "all": "all sales", "rel": "related-party sales"}


def log(m: str):
    print(f"{time.strftime('%H:%M:%S')} {m}  [peak {cm.peak_gb():.2f} GB]", file=sys.stderr, flush=True)


def save_part(name: str, obj: dict):
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"[part] {p.name}")


def read_part(name: str) -> dict | None:
    p = PARTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def frame_serials() -> pl.DataFrame:
    return pl.read_parquet(FRAME, columns=["serial_number"])


def links() -> pl.DataFrame:
    return pl.read_parquet(rl.NAMELINKS, columns=["name", "root"])


def in_us_box(lat: str = "lat", lon: str = "lon") -> pl.Expr:
    return pl.col(lat).is_between(18, 72) & pl.col(lon).is_between(-180, -60)


def cells(lat: str = "lat", lon: str = "lon") -> list[pl.Expr]:
    return [(pl.col(lat) / 0.25).round().cast(pl.Int32).alias("gy"),
            (pl.col(lon) / 0.25).round().cast(pl.Int32).alias("gx")]


def period_of(fdate: pl.Expr) -> pl.Expr:
    return ((fdate // 10000).clip(1995, 2019) // 5 * 5).cast(pl.Int32)


# ------------------------------------------------------------------ stage: prior
def stage_prior() -> None:
    """Applicant histories (prior_ord, prior_date) for the frame's serials, from every application
    in the record (review_longrun_filings_app), in hash buckets of the applicant key."""
    fr = frame_serials()
    NB = 4
    parts = []
    for b in range(NB):
        f = (pl.scan_parquet(rl.FILINGS_APP).select("serial_number", "fdate", "okey")
             .with_columns(pl.col("okey").hash(seed=SEED).alias("okh"))
             .filter((pl.col("okh") % NB) == b)
             .select("serial_number", "fdate", "okh",
                     pl.col("serial_number").cast(pl.Int64, strict=False).alias("sn"))
             .collect(engine="streaming"))
        f = f.sort(["okh", "fdate", "sn"]).with_columns(
            (pl.col("sn").cum_count().over("okh") - 1).cast(pl.Int32).alias("prior_ord"),
            (pl.col("fdate").rank("min").over("okh") - 1).cast(pl.Int32).alias("prior_date"),
            pl.col("fdate").min().over("okh").alias("d0"),
            pl.len().over("okh").cast(pl.Int32).alias("n_app"))
        parts.append(f.join(fr, on="serial_number", how="semi")
                     .select("serial_number", "prior_ord", "prior_date", "d0", "n_app"))
        log(f"[prior] bucket {b}: {f.height:,} applications, {parts[-1].height:,} frame serials")
        del f
        gc.collect()
    p = pl.concat(parts)
    del parts
    fa = pl.scan_parquet(rl.FILINGS_APP).select("serial_number", "fdate", "reg", "minc", "okey", "cur_key",
                                                "akey", "entity") \
        .join(fr.lazy(), on="serial_number", how="semi").collect(engine="streaming")
    lk = links()
    fa = fa.join(lk, left_on="cur_key", right_on="name", how="left").with_columns(
        pl.coalesce("root", "cur_key").alias("cur_root")).drop("root")
    p = fa.join(p, on="serial_number", how="left").with_columns(
        (pl.col("cur_root") != pl.col("okey")).alias("cur_out"),
        (pl.col("prior_ord") == 0).alias("first"))
    p.write_parquet(PRIOR)
    s = p.select(pl.len().alias("n"), pl.col("prior_ord").is_null().sum().alias("no_history"),
                 pl.col("first").mean().alias("first"), (pl.col("prior_ord") >= 25).mean().alias("p25"),
                 pl.col("cur_out").mean().alias("cur_out"), (pl.col("entity") == "01").mean().alias("indiv"))
    log(f"[prior] written {PRIOR.name}: {s.row(0, named=True)}")


# ------------------------------------------------------------------ stage: transfers
def norm_map(names: pl.Series, fn) -> pl.DataFrame:
    return rl.norm_map(names, fn)


def zip5(e: pl.Expr) -> pl.Expr:
    return e.fill_null("").str.strip_chars().str.extract(r"^(\d{5})", 1)


def pc_norm(e: pl.Expr) -> pl.Expr:
    return e.fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")


def street_norm(e: pl.Expr) -> pl.Expr:
    return e.fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]+", " ").str.strip_chars()


def tokens(name: str) -> set[str]:
    return {t for t in name.split(" ") if len(t) >= 3 and t not in LEGAL_WORDS and not t.isdigit()}


def token_df(cands: set[str]) -> dict[str, int]:
    """Distinct normalized owner names (applicants and current owners, norm_owner) carrying each
    candidate token."""
    a = pl.scan_parquet(rl.FILINGS_APP).select(pl.col("akey").alias("k"))
    c = pl.scan_parquet(rl.FILINGS_APP).select(pl.col("cur_key").alias("k"))
    names = pl.concat([a, c]).unique()
    n = names.select(pl.len()).collect(engine="streaming").item()
    df = (names.select(pl.col("k").str.split(" ").list.unique().alias("t")).explode("t")
          .filter(pl.col("t").is_in(sorted(cands))).group_by("t").len().collect(engine="streaming"))
    log(f"[transfers] token document frequencies over {n:,} owner names: {df.height:,} candidate tokens")
    return dict(zip(df["t"].to_list(), df["len"].to_list()))


def applicant_names(sers: pl.DataFrame) -> tuple[pl.DataFrame, int]:
    """serial_number -> app_name: the applicant as filed; the current owner's name (tm_class owner_name)
    where the case file names no applicant (step_extras's fallback)."""
    app = pl.scan_parquet(rl.APPLICANT).select("serial_number", "app_name") \
        .join(sers.lazy(), on="serial_number", how="semi").collect(engine="streaming") \
        .unique("serial_number", keep="first")
    app = sers.join(app, on="serial_number", how="left")
    miss = app.filter(pl.col("app_name").fill_null("") == "").select("serial_number")
    if miss.height:
        own = pl.concat([pl.scan_parquet(PROC / f"tm_class{c}.parquet").select("serial_number", "owner_name")
                         .join(miss.lazy(), on="serial_number", how="semi").collect(engine="streaming")
                         for c in CLASSES]).unique("serial_number", keep="first")
        app = app.join(own, on="serial_number", how="left").with_columns(
            pl.when(pl.col("app_name").fill_null("") != "").then(pl.col("app_name"))
            .otherwise(pl.col("owner_name")).alias("app_name")).drop("owner_name")
    return app, miss.height


def stage_transfers() -> None:
    from sec_link import normalize
    pr = pl.read_parquet(PRIOR, columns=["serial_number", "fdate", "reg", "okey"])
    app, nmiss = applicant_names(pr.select("serial_number"))
    onm = norm_map(app["app_name"], normalize).rename({"raw": "app_name", "norm": "nn"})
    app = app.join(onm, on="app_name", how="left").select("serial_number", pl.col("nn").fill_null(""))
    del onm
    pr = pr.join(app, on="serial_number", how="left").with_columns(
        pl.col("nn").str.split(" ").list.first().alias("nfirst")).rename({"serial_number": "serial"})
    del app
    gc.collect()
    log(f"[transfers] {pr.height:,} frame serials; {nmiss:,} without an applicant name in the case file")
    DOC = pl.scan_csv(RAWA / "tm_docid.csv", infer_schema_length=0).select("rf_id", "serial") \
        .filter(pl.col("serial").is_not_null()) \
        .join(pr.lazy().select("serial"), on="serial", how="semi").collect(engine="streaming").unique()
    C = pl.read_csv(RAWA / "tm_convey.csv", infer_schema_length=0)
    full_rf = C.filter(pl.col("conv_group").is_in(["assignment", "merger"]))
    A = pl.scan_csv(RAWA / "tm_assignment.csv", infer_schema_length=0).select("rf_id", "record_dt", "convey_text") \
        .join(DOC.lazy().select("rf_id").unique(), on="rf_id", how="semi") \
        .join(full_rf.lazy(), on="rf_id", how="inner").collect(engine="streaming")
    T = A.with_columns(pl.col("convey_text").fill_null("").str.to_lowercase().alias("ct"),
                       pl.col("record_dt").cast(pl.Int32, strict=False).alias("rdt")) \
        .filter(~pl.col("ct").str.contains("undivided") & ~pl.col("ct").str.contains(DISTRESS)) \
        .select("rf_id", "rdt", "conv_group")
    n_doc = DOC.height
    x = T.join(DOC, on="rf_id").join(pr, on="serial").filter(pl.col("rdt") > pl.col("fdate"))
    del DOC, A
    gc.collect()
    log(f"[transfers] {n_doc:,} record-serial rows touch frame serials; {x.height:,} full assignments or mergers "
        f"recorded after filing")
    OR = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0) \
        .select("rf_id", "or_name", "or_legal_entity_text", "exec_dt") \
        .join(x.lazy().select("rf_id").unique(), on="rf_id", how="semi").collect(engine="streaming") \
        .unique(["rf_id", "or_name"], keep="first")
    orn = norm_map(OR["or_name"], normalize).rename({"raw": "or_name", "norm": "or_norm"})
    OR = OR.join(orn, on="or_name", how="left")
    del orn
    x = x.join(OR, on="rf_id").filter(
        (pl.col("or_norm") == pl.col("nn")) & (pl.col("nn") != "")
        & (pl.col("or_legal_entity_text").fill_null("") != "INDIVIDUAL")
        & ~pl.col("or_name").str.to_lowercase().str.contains(DISTRESS))
    del OR
    EE = pl.scan_csv(RAWA / "tm_assignee.csv", infer_schema_length=0) \
        .select("rf_id", "ee_name", "ee_legal_entity_text", "ee_address_1", "ee_address_2", "ee_city", "ee_state",
                "ee_postcode", "ee_country") \
        .join(x.lazy().select("rf_id").unique(), on="rf_id", how="semi").collect(engine="streaming") \
        .unique(["rf_id", "ee_name"], keep="first")
    een = norm_map(EE["ee_name"], normalize).rename({"raw": "ee_name", "norm": "ee_norm"})
    EE = EE.join(een, on="ee_name", how="left")
    x = x.join(EE, on="rf_id").filter(
        (pl.col("ee_norm") != pl.col("nn")) & (pl.col("ee_norm").str.split(" ").list.first() != pl.col("nfirst"))
        & (pl.col("ee_legal_entity_text").fill_null("") != "INDIVIDUAL"))
    del EE, een
    x = x.with_columns(norm_owner(pl.col("ee_name")).alias("ee_key")).join(
        links(), left_on="ee_key", right_on="name", how="left").with_columns(
        pl.coalesce("root", "ee_key").alias("ee_root")).drop("root").filter(pl.col("ee_root") != pl.col("okey"))
    del pr
    gc.collect()
    # wide columns for the qualifying rows only
    rfq = x.select("rf_id").unique()
    ct = pl.scan_csv(RAWA / "tm_assignment.csv", infer_schema_length=0).select("rf_id", "convey_text") \
        .join(rfq.lazy(), on="rf_id", how="semi").collect(engine="streaming")
    ora = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0) \
        .select("rf_id", "or_name", "or_address_1", "or_postcode") \
        .join(rfq.lazy(), on="rf_id", how="semi").collect(engine="streaming").unique(["rf_id", "or_name"], keep="first")
    app, _ = applicant_names(x.select(pl.col("serial").alias("serial_number")).unique())
    x = x.join(ct, on="rf_id", how="left").join(ora, on=["rf_id", "or_name"], how="left") \
        .join(app.rename({"serial_number": "serial"}), on="serial", how="left")
    del ct, ora, app
    # sale date: the assignor's execution date, else the record date; not before filing
    x = x.with_columns(pl.col("exec_dt").cast(pl.Int32, strict=False).alias("edt")).with_columns(
        pl.when(pl.col("edt").is_not_null() & (pl.col("edt") >= 19500101) & (pl.col("edt") <= pl.col("rdt")))
        .then(pl.col("edt")).otherwise(pl.col("rdt")).alias("sdate0")).with_columns(
        (pl.col("sdate0") < pl.col("fdate")).alias("exec_before_filing"),
        pl.max_horizontal("sdate0", "fdate").alias("sdate"),
        (pl.col("edt").is_null() | (pl.col("edt") < 19500101) | (pl.col("edt") > pl.col("rdt"))).alias("dated_by_record"))
    log(f"[transfers] {x.height:,} qualifying record-serial-party rows, {x['serial'].n_unique():,} serials")
    # seller's postcode: the assignor's as recorded, else the applicant's as filed
    og = pl.scan_parquet(PROC / "owner_geo.parquet").select(
        pl.col("serial_number").alias("serial"), "owner_city", "owner_state", "owner_postcode", "zip5",
        "owner_country").join(x.lazy().select("serial").unique(), on="serial", how="semi") \
        .collect(engine="streaming").unique("serial", keep="first")
    x = x.join(og, on="serial", how="left")
    del og
    ee_us = ((pl.col("ee_country").fill_null("").str.to_uppercase().str.strip_chars().is_in(US_COUNTRY + [""]))
             & (pl.col("ee_state").fill_null("").str.to_uppercase().is_in(list(US_STATES))
                | zip5(pl.col("ee_postcode")).is_not_null()))
    or_us = pl.col("or_postcode").fill_null("").str.strip_chars() != ""
    app_us = pl.col("owner_country").fill_null("").is_in(["US", ""]) & (pl.col("zip5").fill_null("") != "")
    x = x.with_columns(
        ee_us.alias("us_buyer"),
        ((pl.col("ee_country").fill_null("").str.strip_chars() != "")
         & ~pl.col("ee_country").fill_null("").str.to_uppercase().str.strip_chars().is_in(US_COUNTRY))
        .alias("foreign_buyer"),
        pl.when(or_us).then(pl.col("or_postcode")).otherwise(
            pl.when(app_us).then(pl.col("zip5")).otherwise(pl.col("owner_postcode"))).alias("seller_pc"))
    x = x.with_columns(
        pl.when(zip5(pl.col("ee_postcode")).is_not_null() & zip5(pl.col("seller_pc")).is_not_null())
        .then(zip5(pl.col("ee_postcode")) == zip5(pl.col("seller_pc")))
        .otherwise((pc_norm(pl.col("ee_postcode")) == pc_norm(pl.col("seller_pc")))
                   & (pc_norm(pl.col("ee_postcode")).str.len_chars() >= 3)).fill_null(False).alias("r1_postcode"),
        ((street_norm(pl.col("ee_address_1")) == street_norm(pl.col("or_address_1")))
         & (street_norm(pl.col("or_address_1")) != "")).fill_null(False).alias("r2_street"),
        pl.col("ee_name").fill_null("").str.to_uppercase().str.contains(IP_RE).alias("r4_ip"))
    # shared distinctive name token
    rows = x.select(norm_owner(pl.col("app_name")).alias("s1"), norm_owner(pl.col("or_name")).alias("s2"),
                    pl.col("ee_key").alias("b")).rows()
    cand, allc = [], set()
    for s1, s2, b in rows:
        c = (tokens(s1 or "") | tokens(s2 or "")) & tokens(b or "")
        cand.append(c)
        allc |= c
    del rows
    dfm = token_df(allc)
    pl.DataFrame({"token": list(dfm), "df": list(dfm.values())}).write_parquet(PROC / "review_sales_tokens.parquet")
    shared = [sorted(t for t in c if dfm.get(t, 0) <= DF_MAX) for c in cand]
    x = x.with_columns(pl.Series("r3_token", [bool(s) for s in shared]),
                       pl.Series("shared_tokens", [" ".join(s) for s in shared]),
                       pl.Series("cand_tokens", [" ".join(sorted(c)) for c in cand]))
    del dfm, cand, shared
    x = x.with_columns((pl.col("r1_postcode") | pl.col("r2_street") | pl.col("r3_token") | pl.col("r4_ip"))
                       .alias("related"))
    # buyer size: applications in the record whose current owner lies in the buyer's component
    cs = pl.scan_parquet(rl.FILINGS_APP).group_by("cur_key").len().collect(engine="streaming") \
        .join(links(), left_on="cur_key", right_on="name", how="left") \
        .with_columns(pl.coalesce("root", "cur_key").alias("r")).group_by("r").agg(pl.col("len").sum().alias("marks")) \
        .join(x.select(pl.col("ee_root").alias("r")).unique(), on="r", how="semi")
    x = x.join(cs.rename({"r": "ee_root"}), on="ee_root", how="left").with_columns(
        pl.col("marks").fill_null(0).cast(pl.Int32).alias("buyer_marks")).drop("marks")
    del cs
    gc.collect()
    # portfolio: serials per record, and per assignor name x execution date over all full records
    nrf = pl.scan_csv(RAWA / "tm_docid.csv", infer_schema_length=0).select("rf_id", "serial") \
        .join(rfq.lazy(), on="rf_id", how="semi").collect(engine="streaming") \
        .group_by("rf_id").agg(pl.col("serial").n_unique().alias("n_rf"))
    x = x.join(nrf, on="rf_id", how="left")
    keys = x.select("or_norm", "edt").filter(pl.col("edt").is_not_null()).unique()
    names = x.select("or_norm").unique()
    ORall = pl.scan_csv(RAWA / "tm_assignor.csv", infer_schema_length=0).select("rf_id", "or_name", "exec_dt") \
        .join(full_rf.lazy().select("rf_id"), on="rf_id", how="semi").collect(engine="streaming") \
        .with_columns(pl.col("exec_dt").cast(pl.Int32, strict=False).alias("edt")) \
        .join(keys.select("edt").unique(), on="edt", how="semi")
    allm = norm_map(ORall["or_name"], normalize).rename({"raw": "or_name", "norm": "or_norm"}) \
        .join(names, on="or_norm", how="semi")
    ORall = ORall.join(allm, on="or_name", how="inner").join(keys, on=["or_norm", "edt"], how="semi") \
        .select("rf_id", "or_norm", "edt").unique()
    day = pl.scan_csv(RAWA / "tm_docid.csv", infer_schema_length=0).select("rf_id", "serial") \
        .join(ORall.lazy().select("rf_id").unique(), on="rf_id", how="semi").collect(engine="streaming") \
        .join(ORall, on="rf_id").group_by("or_norm", "edt").agg(pl.col("serial").n_unique().alias("n_day"))
    x = x.join(day, on=["or_norm", "edt"], how="left").with_columns(
        pl.col("n_day").fill_null(1).cast(pl.Int32), pl.col("n_rf").fill_null(1).cast(pl.Int32))
    del ORall, allm, day, nrf, C, full_rf
    gc.collect()
    # the applicant's applications filed before the sale date
    sk = x.select("okey").unique()
    apps = pl.scan_parquet(rl.FILINGS_APP).select("okey", pl.col("fdate").alias("afdate")) \
        .join(sk.lazy(), on="okey", how="semi").collect(engine="streaming").sort("okey", "afdate").with_columns(
        pl.int_range(1, pl.len() + 1).over("okey").cast(pl.Int32).alias("n_before"))
    x = x.sort("sdate").join_asof(apps.sort("afdate"), left_on="sdate", right_on="afdate", by="okey",
                                  strategy="backward", allow_exact_matches=False) \
        .with_columns(pl.col("n_before").fill_null(0)).drop("afdate", strict=False)
    del apps
    keep = ["rf_id", "serial", "okey", "fdate", "reg", "rdt", "edt", "sdate", "exec_before_filing",
            "dated_by_record", "conv_group", "convey_text", "app_name", "nn", "or_name", "or_norm",
            "or_legal_entity_text", "or_address_1", "or_postcode", "ee_name", "ee_norm", "ee_key", "ee_root",
            "ee_legal_entity_text", "ee_address_1", "ee_address_2", "ee_city", "ee_state", "ee_postcode",
            "ee_country", "owner_city", "owner_state", "owner_postcode", "zip5", "owner_country", "seller_pc",
            "us_buyer", "foreign_buyer", "r1_postcode", "r2_street", "r3_token", "shared_tokens", "cand_tokens",
            "r4_ip", "related", "buyer_marks", "n_rf", "n_day", "n_before"]
    x = x.select(keep).sort("serial", "sdate", "rf_id", "ee_name")
    x.write_parquet(TRANSFERS)
    # one row per frame serial: its first qualifying record (related if any party pair of the record is)
    rec = x.group_by("serial", "rf_id").agg(
        pl.col("sdate").min(), pl.col("related").any(), pl.col("r1_postcode").any(), pl.col("r2_street").any(),
        pl.col("r3_token").any(), pl.col("r4_ip").any(), pl.col("us_buyer").first(), pl.col("foreign_buyer").first(),
        pl.col("buyer_marks").max(), pl.col("conv_group").first(), pl.col("n_rf").max(), pl.col("n_day").max(),
        pl.col("n_before").max(), pl.col("ee_root").first(), pl.col("exec_before_filing").first(),
        pl.col("dated_by_record").first(), pl.col("rdt").first())
    first = rec.sort("serial", "sdate", "rf_id").group_by("serial", maintain_order=True).first()
    nrec = rec.group_by("serial").agg(pl.len().alias("n_sale_records"))
    fl = pl.read_parquet(PRIOR, columns=["serial_number", "reg"]).rename({"serial_number": "serial"}) \
        .join(first, on="serial", how="left").join(nrec, on="serial", how="left").with_columns(
        pl.col("sdate").is_not_null().alias("sold_ever"),
        (pl.col("sdate").is_not_null() & (pl.col("sdate") <= rl.plus_years(pl.col("reg"), 5))).alias("sold5"),
        ((pl.col("n_rf") >= 2) | (pl.col("n_day") >= 2)).alias("portfolio"),
        (pl.col("n_before") <= 1).alias("sole"),
        (pl.col("buyer_marks") >= ESTABLISHED).alias("est_buyer"),
        (pl.col("conv_group") == "merger").alias("merger"))
    fl = fl.rename({"serial": "serial_number"})
    fl.write_parquet(FLAGS)
    s = fl.select(pl.len().alias("n"), pl.col("sold_ever").mean().alias("sold_ever"),
                  pl.col("sold5").mean().alias("sold5"),
                  (pl.col("sold5") & ~pl.col("related")).mean().alias("sold5_al"))
    log(f"[transfers] written {TRANSFERS.name} ({x.height:,} rows) and {FLAGS.name}: {s.row(0, named=True)}")


# ------------------------------------------------------------------ stage: geo
def centres() -> list[dict]:
    return json.loads((RES / "review_geo.json").read_text())["nexus"]["centres"]


def stage_geo() -> None:
    """Leading cells, centralization and density from every US geocoded registration in the record
    filed 1995-2019; geography of the frame's US geocoded applicants; placebo distances."""
    okh = pl.col("okey").hash(seed=SEED).alias("okh")
    r = pl.scan_parquet(rl.FILINGS_APP).filter(pl.col("reg").is_not_null() & pl.col("fdate").is_between(P_LO, P_HI)) \
        .select("serial_number", "minc", period_of(pl.col("fdate")).alias("period"), okh) \
        .collect(engine="streaming")
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon") \
        .join(r.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming") \
        .unique("serial_number", keep="first")
    n_reg = r.height
    r = r.join(ll, on="serial_number", how="inner").filter(in_us_box()).with_columns(cells())
    del ll
    gc.collect()
    log(f"[geo] {n_reg:,} registrations filed 1995-2019, {r.height:,} geocoded in the US")
    top = (r.group_by("minc", "period", "gy", "gx").agg(pl.len().alias("hub_n"))
           .sort(["hub_n", "gy", "gx"], descending=[True, False, False])
           .group_by("minc", "period", maintain_order=True).first().rename({"gy": "hy", "gx": "hx"}))
    tot = r.group_by("minc", "period").len().rename({"len": "class_regs"})
    r = r.join(top.select("minc", "period", "hy", "hx"), on=["minc", "period"], how="left")
    r = r.with_columns(pl.Series("d", rg.hav(r["lat"].to_numpy(), r["lon"].to_numpy(), r["hy"].to_numpy() * 0.25,
                                             r["hx"].to_numpy() * 0.25)).cast(pl.Float32))
    cent = r.group_by("minc", "period").agg((pl.col("d") < 50).mean().alias("cent50"),
                                            (pl.col("d") < 25).mean().alias("cent25"))
    tab = top.join(tot, on=["minc", "period"]).join(cent, on=["minc", "period"]).with_columns(
        (pl.col("hub_n") / pl.col("class_regs")).alias("cent_lead")).sort("minc", "period")
    tab = tab.with_columns(((pl.col("cent50").rank("ordinal") - 1) * 3 // pl.len()).cast(pl.Int8).alias("tercile"))
    # place of each leading cell: the modal city and state of its registrations
    hubs = tab.select(pl.col("hy").alias("gy"), pl.col("hx").alias("gx")).unique()
    hs = r.join(hubs, on=["gy", "gx"], how="semi").select("serial_number", "gy", "gx")
    hc = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "owner_city", "owner_state") \
        .join(hs.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming") \
        .unique("serial_number", keep="first").join(hs, on="serial_number") \
        .group_by("gy", "gx").agg(pl.col("owner_city").str.to_uppercase().mode().first().alias("city"),
                                  pl.col("owner_state").mode().first().alias("state"))
    tab = tab.join(hc.rename({"gy": "hy", "gx": "hx"}), on=["hy", "hx"], how="left")
    tab.write_parquet(CELLS)
    del hs, hc
    # placebo: distinct applicant x cell registrants of each class-period, with their registrations
    plc = r.group_by("minc", "period", "okh", "gy", "gx").agg(pl.col("d").first(), pl.len().alias("w")) \
        .select("minc", "period", "d", pl.col("w").cast(pl.Int32))
    plc.write_parquet(PLACEBO)
    log(f"[geo] {tab.height} class-periods; placebo {plc.height:,} applicant x cell registrants")
    del plc
    # density: all classes and the same class, with the applicant's own registrations for leave-one-out
    dens = r.group_by("gy", "gx", "period").agg(pl.len().alias("cell_regs"))
    dcls = r.group_by("minc", "gy", "gx", "period").agg(pl.len().alias("cls_regs"))
    own = r.group_by("okh", "gy", "gx", "period").agg(pl.len().alias("own_regs"))
    ownc = r.group_by("okh", "minc", "gy", "gx", "period").agg(pl.len().alias("own_cls_regs"))
    del r
    gc.collect()
    # the frame's US geocoded applicants
    f = pl.read_parquet(PRIOR, columns=["serial_number", "fdate", "minc", "okey"]).with_columns(
        period_of(pl.col("fdate")).alias("period"), okh)
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon", "geo_src") \
        .join(f.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming") \
        .unique("serial_number", keep="first")
    f = f.join(ll, on="serial_number", how="inner").filter(in_us_box()).with_columns(cells())
    f = f.join(tab.select("minc", "period", "hy", "hx", "cent50", "cent_lead", "tercile"), on=["minc", "period"],
               how="left") \
        .join(dens, on=["gy", "gx", "period"], how="left").join(dcls, on=["minc", "gy", "gx", "period"], how="left") \
        .join(own, on=["okh", "gy", "gx", "period"], how="left") \
        .join(ownc, on=["okh", "minc", "gy", "gx", "period"], how="left") \
        .with_columns(*[pl.col(c).fill_null(0) for c in ("cell_regs", "cls_regs", "own_regs", "own_cls_regs")])
    f = f.with_columns((pl.col("cell_regs") - pl.col("own_regs")).clip(0).alias("dens_all_loo"),
                       (pl.col("cls_regs") - pl.col("own_cls_regs")).clip(0).alias("dens_cls_loo"))
    lat, lon = f["lat"].to_numpy(), f["lon"].to_numpy()
    dn = np.column_stack([rg.hav(lat, lon, c["lat"], c["lon"]) for c in centres()])
    f = f.with_columns(
        pl.Series("d_hub", rg.hav(lat, lon, f["hy"].to_numpy() * 0.25, f["hx"].to_numpy() * 0.25)).cast(pl.Float32),
        pl.Series("d_nexus", dn.min(1)).cast(pl.Float32), pl.Series("nexus_id", dn.argmin(1).astype(np.int8)))
    f = f.select("serial_number", "lat", "lon", "geo_src", "gy", "gx", "period", "hy", "hx", "d_hub", "d_nexus",
                 "nexus_id", "cent50", "cent_lead", "tercile", "dens_all_loo", "dens_cls_loo", "cell_regs", "cls_regs")
    f.write_parquet(GEO)
    log(f"[geo] written {GEO.name}: {f.height:,} frame registrations with a US geocoded applicant; "
        f"within 10 miles {float((f['d_hub'] < 10).mean()):.4f}")


# ------------------------------------------------------------------ stage: buyers
def stage_buyers() -> None:
    """Buyer locations for sales to US buyers: ZCTA centroid of the assignee's ZIP, the mean of its
    zip3 otherwise, the city's Census place centroid otherwise (geocode_owners.py's rule)."""
    import geocode_owners as go
    x = pl.read_parquet(TRANSFERS, columns=["serial", "rf_id", "ee_name", "ee_postcode", "ee_city", "ee_state",
                                            "us_buyer"]).filter(pl.col("us_buyer"))
    z = go.gaz("2020_Gaz_zcta_national.txt").select(
        pl.col("GEOID").alias("zip5"), pl.col("INTPTLAT").str.strip_chars().cast(pl.Float64).alias("lat"),
        pl.col("INTPTLONG").str.strip_chars().cast(pl.Float64).alias("lon"))
    z3 = z.with_columns(pl.col("zip5").str.slice(0, 3).alias("zip3")).group_by("zip3").agg(
        pl.col("lat").mean().alias("lat3"), pl.col("lon").mean().alias("lon3"))
    pla = go.gaz("2020_Gaz_place_national.txt").select(
        pl.col("USPS").alias("st"),
        go.norm_city(pl.col("NAME").str.replace(
            r"\s+(city|town|village|CDP|borough|municipality|city and borough|"
            r"consolidated government|metropolitan government|unified government)(\s.*)?$", "")).alias("city_n"),
        pl.col("INTPTLAT").str.strip_chars().cast(pl.Float64).alias("latp"),
        pl.col("INTPTLONG").str.strip_chars().cast(pl.Float64).alias("lonp"),
        pl.col("ALAND").cast(pl.Float64).alias("aland")).sort("aland", descending=True) \
        .unique(["st", "city_n"], keep="first").drop("aland")
    st = pl.DataFrame({"ee_state_u": list(US_STATES), "st": list(US_STATES.values())})
    x = x.with_columns(zip5(pl.col("ee_postcode")).alias("zip5"),
                       pl.col("ee_state").fill_null("").str.to_uppercase().str.strip_chars().alias("ee_state_u"),
                       go.norm_city(pl.col("ee_city")).alias("city_n")) \
        .with_columns(pl.col("zip5").str.slice(0, 3).alias("zip3")) \
        .join(st, on="ee_state_u", how="left").join(z, on="zip5", how="left").join(z3, on="zip3", how="left") \
        .join(pla, on=["st", "city_n"], how="left")
    x = x.with_columns(
        pl.when(pl.col("lat").is_not_null()).then(pl.lit("zcta")).when(pl.col("lat3").is_not_null()).then(pl.lit("zip3"))
        .when(pl.col("latp").is_not_null()).then(pl.lit("place")).alias("b_src"),
        pl.coalesce("lat", "lat3", "latp").alias("b_lat"), pl.coalesce("lon", "lon3", "lonp").alias("b_lon"))
    x = x.select("serial", "rf_id", "ee_name", "b_lat", "b_lon", "b_src").unique(["serial", "rf_id", "ee_name"])
    x.write_parquet(BUYERS)
    log(f"[buyers] {x.height:,} US buyer rows; geocoded {float(x['b_lat'].is_not_null().mean()):.4f}; "
        f"{x.group_by('b_src').len().sort('len', descending=True).rows()}")


# ------------------------------------------------------------------ stage: sample (hand check)
SAMPLE_COLS = ["serial", "rf_id", "cls", "mark", "fdate", "reg", "edt", "rdt", "conv_group", "app_name", "entity",
               "owner_city", "owner_state", "owner_postcode", "owner_country", "or_name", "or_legal_entity_text",
               "ee_name", "ee_legal_entity_text", "ee_address_1", "ee_city", "ee_state", "ee_postcode", "ee_country",
               "cur_key", "convey_text", "n_rf", "n_day", "n_before", "buyer_marks", "shared_tokens", "r1_postcode",
               "r2_street", "r3_token", "r4_ip", "related"]


def stage_sample() -> None:
    fl = pl.read_parquet(FLAGS, columns=["serial_number", "rf_id", "sold5"]).filter(pl.col("sold5"))
    rng = np.random.default_rng(SAMPLE_SEED)
    fl = fl.sort("serial_number")
    pick = fl[np.sort(rng.choice(fl.height, size=N_SAMPLE, replace=False))]
    x = pl.read_parquet(TRANSFERS).join(pick.select(pl.col("serial_number").alias("serial"), "rf_id"),
                                        on=["serial", "rf_id"], how="semi")
    rel = x.group_by("serial").agg(pl.col("related").any().alias("rec_related"))
    x = x.unique(["serial", "rf_id"], keep="first").join(rel, on="serial").drop("related") \
        .rename({"rec_related": "related"})
    pr = pl.read_parquet(PRIOR, columns=["serial_number", "minc", "entity", "cur_key"]) \
        .rename({"serial_number": "serial"})
    x = x.join(pr, on="serial", how="left")
    mk = []
    for c in sorted(x["minc"].unique().to_list()):
        mk.append(pl.scan_parquet(PROC / f"tm_class{int(c):03d}.parquet").select("serial_number", "mark_identification")
                  .join(x.filter(pl.col("minc") == c).select(pl.col("serial").alias("serial_number")).lazy(),
                        on="serial_number", how="semi").collect(engine="streaming"))
    mk = pl.concat(mk).unique("serial_number").rename({"serial_number": "serial", "mark_identification": "mark"})
    x = x.join(mk, on="serial", how="left").with_columns(pl.col("minc").cast(pl.Int32).alias("cls"))
    x = x.select(SAMPLE_COLS).sort("serial").with_row_index("i", offset=1)
    x.write_csv(SAMPLE)
    for r in x.iter_rows(named=True):
        print(f"#{r['i']} {r['serial']} rf {r['rf_id']} cls {r['cls']} mark [{r['mark']}] filed {r['fdate']} reg {r['reg']} "
              f"exec {r['edt']} rec {r['rdt']} {r['conv_group']} | rel={r['related']} "
              f"(pc {r['r1_postcode']}, st {r['r2_street']}, tok {r['r3_token']}:{r['shared_tokens']}, ip {r['r4_ip']})")
        print(f"   APPLICANT {r['app_name']} [ent {r['entity']}] {r['owner_city']}, {r['owner_state']} {r['owner_postcode']} "
              f"{r['owner_country']} | other apps before sale {r['n_before']}")
        print(f"   ASSIGNOR {r['or_name']} [{r['or_legal_entity_text']}]")
        print(f"   ASSIGNEE {r['ee_name']} [{r['ee_legal_entity_text']}] {r['ee_address_1']}, {r['ee_city']}, "
              f"{r['ee_state']} {r['ee_postcode']} {r['ee_country']} | buyer marks {r['buyer_marks']} | "
              f"serials in record {r['n_rf']}, same day {r['n_day']} | current owner {r['cur_key']}")
        print(f"   TEXT {r['convey_text']}")
    log(f"[sample] {x.height} sales written to {SAMPLE.name}")


LABEL_SET = {"sale", "affiliate", "founder", "trading", "unclear"}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [c - h, c + h]


def stage_precision() -> None:
    lab = pl.read_csv(LABELS, infer_schema_length=0).with_columns(pl.col("label").str.strip_chars())
    bad = set(lab["label"].unique().to_list()) - LABEL_SET
    if bad:
        raise SystemExit(f"[precision] unknown labels {bad}")
    s = pl.read_csv(SAMPLE, infer_schema_length=0).select("serial", "rf_id", "related", "r1_postcode", "r2_street",
                                                            "r3_token", "r4_ip")
    d = s.join(lab.select("serial", "label", "note"), on="serial", how="left")
    if d["label"].null_count():
        raise SystemExit("[precision] unlabeled rows")
    d = d.with_columns((pl.col("related") == "true").alias("rel"), (pl.col("label") == "sale").alias("ok"))
    al = d.filter(~pl.col("rel"))
    rel = d.filter(pl.col("rel"))
    k, n = int(al["ok"].sum()), al.height
    prec = k / n
    out = {"n_sample": d.height, "seed": SAMPLE_SEED,
           "labels": dict(d.group_by("label").len().sort("label").rows()),
           "labels_arms_length": dict(al.group_by("label").len().sort("label").rows()),
           "labels_related": dict(rel.group_by("label").len().sort("label").rows()),
           "n_arms_length": n, "precision_arms_length": prec, "precision_arms_length_wilson95": wilson(k, n),
           "precision_all_sales": float(d["ok"].mean()),
           "precision_all_sales_wilson95": wilson(int(d["ok"].sum()), d.height),
           "related_precision": float((rel["label"] != "sale").mean()) if rel.height else None,
           "sale_labels_called_arms_length": float((~d.filter(pl.col("ok"))["rel"]).mean()),
           "by_rule": {r: dict(d.filter(pl.col(r) == "true").group_by("label").len().sort("label").rows())
                       for r in ("r1_postcode", "r2_street", "r3_token", "r4_ip")},
           "bar": PRECISION_BAR}
    out["primary"] = "al" if prec >= PRECISION_BAR else "all"
    out["decision"] = (f"Precision of the arm's-length rule is {prec:.3f} ({k} of {n}); the primary outcome is "
                       + ("arm's-length sold5." if out["primary"] == "al" else
                          "all sold5 sales, with arm's-length sold5 as a check."))
    save_part("decision", out)
    log(f"[precision] {out['decision']}")


# ------------------------------------------------------------------ stage: frame
def h2(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % 2


def stage_frame() -> None:
    """Analysis frame: one row per frame registration with outcomes, applicant attributes and geography,
    keyed by the integer serial (sn), in compact types."""
    sn = pl.col("serial_number").cast(pl.Int64).alias("sn")
    cat = lambda c: pl.col(c).cast(pl.Categorical)  # noqa: E731
    f32 = lambda c: pl.col(c).cast(pl.Float32)  # noqa: E731
    f = pl.read_parquet(FRAME, columns=["serial_number", "cls", "cell", "reg_year", "owner_key", "surv", "lead", "atyp",
                                        "log_len", "log_owner_n", "basis_44e", "basis_66a", "counsel", "n_cls"])         .select(sn, pl.col("cls").cast(pl.Int8), cat("cell"), pl.col("reg_year").cast(pl.Int16), cat("owner_key"),
                *[f32(c) for c in ("surv", "lead", "atyp", "log_len", "log_owner_n", "basis_44e", "basis_66a", "counsel")],
                pl.col("n_cls").cast(pl.Int16))
    pr = pl.read_parquet(PRIOR, columns=["serial_number", "fdate", "reg", "okey", "entity", "prior_ord", "prior_date",
                                         "first", "cur_out"])         .select(sn, "fdate", "reg", cat("okey"), cat("entity"), "prior_ord", "prior_date", "first", "cur_out")
    f = f.join(pr, on="sn", how="left")
    del pr
    gc.collect()
    fl = pl.read_parquet(FLAGS, columns=["serial_number", "sold5", "sold_ever", "related", "portfolio", "sole",
                                         "est_buyer", "merger", "us_buyer", "foreign_buyer", "sdate", "n_rf", "n_day",
                                         "buyer_marks", "r1_postcode", "r2_street", "r3_token", "r4_ip",
                                         "exec_before_filing", "dated_by_record", "n_sale_records", "ee_root", "rf_id"])         .with_columns(sn, cat("ee_root"), cat("rf_id"), pl.col("n_sale_records").cast(pl.Int16)).drop("serial_number")
    f = f.join(fl, on="sn", how="left")
    del fl
    gc.collect()
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "prior", "dom_us", "fy"])         .select(sn, pl.col("prior").cast(pl.Int32), "dom_us", pl.col("fy").cast(pl.Int16))
    f = f.join(b, on="sn", how="left")
    del b
    g = pl.read_parquet(GEO).drop("lat", "lon", "geo_src").with_columns(sn).drop("serial_number")         .with_columns(pl.col("period").cast(pl.Int16), *[f32(c) for c in ("d_hub", "d_nexus", "cent50", "cent_lead")])
    f = f.join(g, on="sn", how="left")
    del g
    gc.collect()
    p100 = lambda e: (100 * e.fill_null(False).cast(pl.Float32)).cast(pl.Float32)  # noqa: E731
    rel = pl.col("related").fill_null(False)
    f = f.with_columns(
        p100(pl.col("sold5")).alias("s5_all"), p100(pl.col("sold5") & ~rel).alias("s5_al"),
        p100(pl.col("sold5") & rel).alias("s5_rel"),
        p100(pl.col("sold_ever")).alias("se_all"), p100(pl.col("sold_ever") & ~rel).alias("se_al"),
        p100(pl.col("sold_ever") & rel).alias("se_rel"),
        pl.col("prior_date").cast(pl.Float64).log1p().cast(pl.Float32).alias("log_owner_n_app"),
        pl.col("d_hub").is_not_null().alias("geo"),
        (pl.col("reg_year") >= 2011).cast(pl.Int8).alias("h_reg"))
    keys = f.select(pl.col("okey").cast(pl.Utf8)).unique().drop_nulls()
    keys = keys.with_columns(pl.col("okey").map_elements(h2, return_dtype=pl.Int8).alias("h_hash"))
    f = f.with_columns(pl.col("okey").cast(pl.Utf8).alias("_k")).join(
        keys.rename({"okey": "_k"}), on="_k", how="left").drop("_k")
    f.write_parquet(AFRAME)
    log(f"[frame] written {AFRAME.name}: {f.height:,} rows, {len(f.columns)} columns, "
        f"{int(f['geo'].sum()):,} with a US geocoded applicant")


# ------------------------------------------------------------------ stage: base
def rate_table(d: pl.DataFrame, by: str | pl.Expr, name: str) -> list[dict]:
    g = d.group_by(by).agg(pl.len().alias("n"), *[pl.col(c).mean().round(3).alias(c) for c in
                                                   ("s5_all", "s5_al", "s5_rel", "se_all", "se_al", "se_rel")],
                           (100 * pl.col("cur_out").cast(pl.Float64).mean()).round(3).alias("cur_out"))
    return g.sort(g.columns[0]).to_dicts()


def stage_base() -> None:
    d = pl.read_parquet(AFRAME, columns=["sn", "reg_year", "first", "entity", "cur_out", "s5_all", "s5_al",
                                         "s5_rel", "se_all", "se_al", "se_rel", "sold5", "sold_ever", "related",
                                         "portfolio", "sole", "est_buyer", "merger", "us_buyer", "foreign_buyer",
                                         "r1_postcode", "r2_street", "r3_token", "r4_ip", "exec_before_filing",
                                         "dated_by_record", "sdate", "reg", "fdate", "geo", "prior_ord",
                                         "n_sale_records"])
    d = d.with_columns(pl.col("cur_out").fill_null(False), (pl.col("entity") == "01").alias("indiv"))
    out = {"n": d.height,
           "overall": {c: round(float(d[c].mean()), 4) for c in ("s5_all", "s5_al", "s5_rel", "se_all", "se_al",
                                                                 "se_rel")},
           "cur_out_share": round(100 * float(d["cur_out"].mean()), 3),
           "by_reg_year": rate_table(d, "reg_year", "reg_year"),
           "by_first": rate_table(d.with_columns(pl.col("first").fill_null(False)), "first", "first"),
           "by_individual": rate_table(d, "indiv", "indiv"),
           "by_experience": rate_table(d.with_columns(
               pl.when(pl.col("prior_ord") == 0).then(pl.lit("0")).when(pl.col("prior_ord") < 25).then(pl.lit("1-24"))
               .otherwise(pl.lit("25+")).alias("exp")), "exp", "exp"),
           "by_geo": rate_table(d, "geo", "geo")}
    # agreement between recorded sales and the current owner lying outside the applicant's component
    out["cur_out_given_sold_ever"] = round(100 * float(d.filter(pl.col("sold_ever").fill_null(False))["cur_out"].mean()), 3)
    out["sold_ever_given_cur_out"] = round(float(d.filter(pl.col("cur_out"))["se_all"].mean()), 3)
    out["sold_ever_given_not_cur_out"] = round(float(d.filter(~pl.col("cur_out"))["se_all"].mean()), 3)
    # classification of sales
    for nm, cond in (("sold5", pl.col("sold5").fill_null(False)), ("sold_ever", pl.col("sold_ever").fill_null(False))):
        s = d.filter(cond).with_columns(
            pl.when(pl.col("portfolio")).then(pl.lit("portfolio")).when(pl.col("sole")).then(pl.lit("sole"))
            .otherwise(pl.lit("single")).alias("kind"))
        o = {"n": s.height}
        for c in ("related", "portfolio", "sole", "est_buyer", "merger", "us_buyer", "foreign_buyer", "r1_postcode",
                  "r2_street", "r3_token", "r4_ip", "exec_before_filing", "dated_by_record"):
            o[c] = round(100 * float(s[c].fill_null(False).mean()), 3)
        o["kind"] = {k: round(100 * v / s.height, 3) for k, v in s.group_by("kind").len().rows()}
        o["arms_length_by_kind"] = {k: round(100 * float(v), 3) for k, v in
                                    s.group_by("kind").agg((~pl.col("related")).mean()).rows()}
        al = s.filter(~pl.col("related"))
        o["arms_length"] = {c: round(100 * float(al[c].fill_null(False).mean()), 3)
                            for c in ("portfolio", "sole", "est_buyer", "merger", "us_buyer", "foreign_buyer")}
        o["before_registration"] = round(100 * float((s["sdate"] < s["reg"]).mean()), 3)
        o["years_filing_to_sale_median"] = float(((s["sdate"] // 10000) - (s["fdate"] // 10000)).median())
        o["multiple_sale_records"] = round(100 * float((s["n_sale_records"] > 1).mean()), 3)
        out[f"classification_{nm}"] = o
    save_part("base", out)
    log(f"[base] overall {out['overall']}; current owner outside the applicant's component {out['cur_out_share']}%")


# ------------------------------------------------------------------ stage: fit
CH = [f"ch_{b}" for b in BANDS]
NX = [f"nx_{b}" for b in BANDS]
BASE = (["atyp", "lead", "log_len", "log_owner_n_app", "basis_44e", "basis_66a", "counsel"] + CH + NX
        + ["log_dens_all", "log_dens_cls", "near25", "cent", "centl", "T2", "T3", "first"])
D_T = [("log_len",), ("log_owner_n_app",), ("basis_44e",), ("basis_66a",), ("counsel",)]
AL_T = [("atyp",), ("lead",)]
DENS_T = [("log_dens_all",), ("log_dens_cls",)]
CH_T = [(c,) for c in CH]
NX_T = [(c,) for c in NX]
MODELS = {
    "M1a": CH_T,
    "M1b": CH_T + AL_T + D_T,
    "M1": CH_T + AL_T + D_T + DENS_T,
    "M1d": CH_T + AL_T + D_T + DENS_T + NX_T,
    "M2": [("near25",), ("near25", "cent"), ("cent",)] + AL_T + D_T + DENS_T,
    "M2_nodens": [("near25",), ("near25", "cent"), ("cent",)] + AL_T + D_T,
    "M2_lead": [("near25",), ("near25", "centl"), ("centl",)] + AL_T + D_T + DENS_T,
    "M2t": [("near25",), ("near25", "T2"), ("near25", "T3"), ("T2",), ("T3",)] + AL_T + D_T + DENS_T,
    "M3": AL_T + D_T,
    "M5": [("near25",)] + AL_T + [("near25", "lead"), ("near25", "atyp")] + D_T + DENS_T,
    "M5x": ([("near25",)] + AL_T + [("near25", "lead"), ("near25", "atyp"), ("cent",), ("near25", "cent"),
                                    ("lead", "cent"), ("near25", "lead", "cent")] + D_T + DENS_T),
    "M6": [("near25",), ("first",), ("first", "near25")] + AL_T + D_T + DENS_T,
}
FAMILY = {"F1": ("M1", "ch_0_10"), "F2": ("M2", "near25:cent"), "F3": ("M3", "lead"), "F4": ("M3", "atyp"),
          "F5": ("M5", "near25:lead"), "F6": ("M6", "first:near25")}
FAMILY_LABEL = {"F1": "0-10 miles of the leading cell, density held", "F2": "near-center x centralization",
                "F3": "lead", "F4": "atypicality", "F5": "lead x near-center", "F6": "first-time x near-center",
                "F7": "buyer closer to the leading cell than the seller, against the placebo"}
FAMILY_MODELS = ["M1", "M2", "M3", "M5", "M6"]
CONTRAST_MODELS = ["M1a", "M1b", "M1", "M1d", "M2", "M2t", "M3", "M5", "M6"]
EVER_MODELS = ["M1", "M2", "M3", "M5", "M6"]


def pnorm2(b: float, se: float) -> float:
    return math.erfc(abs(b / se) / math.sqrt(2)) if se and se > 0 and np.isfinite(se) else float("nan")


def codes_of(s: pl.Series) -> np.ndarray:
    return s.cast(pl.Utf8).cast(pl.Categorical).to_physical().to_numpy().astype(np.int64)


def fit_frame() -> tuple[pl.DataFrame, dict]:
    cols = ["sn", "cell", "okey", "gy", "gx", "reg_year", "h_reg", "h_hash", "cls", "period", "atyp", "lead",
            "log_len", "log_owner_n_app", "basis_44e", "basis_66a", "counsel", "d_hub", "d_nexus", "dens_all_loo",
            "dens_cls_loo", "cent50", "cent_lead", "tercile", "first", "s5_all", "s5_al", "s5_rel", "se_all", "se_al",
            "se_rel"]
    d = pl.read_parquet(AFRAME, columns=cols).filter(pl.col("d_hub").is_not_null() & pl.col("okey").is_not_null())
    f32 = lambda e: e.cast(pl.Float32)  # noqa: E731
    mean_c = float(d["cent50"].mean())
    mean_l = float(d["cent_lead"].mean())
    d = d.with_columns(
        *[f32((pl.col("d_hub") >= lo) & (pl.col("d_hub") < hi)).alias(f"ch_{lo}_{hi}") for lo, hi in EDGES],
        *[f32((pl.col("d_nexus") >= lo) & (pl.col("d_nexus") < hi)).alias(f"nx_{lo}_{hi}") for lo, hi in EDGES],
        f32(pl.col("dens_all_loo").cast(pl.Float64).log1p()).alias("log_dens_all"),
        f32(pl.col("dens_cls_loo").cast(pl.Float64).log1p()).alias("log_dens_cls"),
        f32(pl.col("d_hub") < 25).alias("near25"),
        f32((pl.col("cent50") - mean_c) * 10).alias("cent"),
        f32((pl.col("cent_lead") - mean_l) * 10).alias("centl"),
        f32(pl.col("tercile") == 1).alias("T2"), f32(pl.col("tercile") == 2).alias("T3"),
        f32(pl.col("first").fill_null(False)).alias("first"),
        *[f32(pl.col(c)) for c in ("atyp", "lead", "log_len", "log_owner_n_app", "basis_44e", "basis_66a", "counsel")],
        (pl.col("gy").cast(pl.Int64) * 100000 + pl.col("gx").cast(pl.Int64)).alias("gcell"))
    meta = {"cent50_mean": mean_c, "cent_lead_mean": mean_l}
    return d, meta


class Sample:
    """One MultiwayOLS setup (FE = class x registration year, clusters = applicant and cell) for a row subset."""

    def __init__(self, d: pl.DataFrame, label: str):
        self.label = label
        self.d = d
        self.B = np.ascontiguousarray(np.column_stack([d[c].to_numpy() for c in BASE]).astype(np.float32))
        self.idx = {c: j for j, c in enumerate(BASE)}
        self.m = rrc.MultiwayOLS(codes_of(d["cell"]), codes_of(d["okey"]), {"gcell": d["gcell"].to_numpy()})

    def builder(self, terms: list[tuple]):
        cols = [[self.idx[t] for t in term] for term in terms]
        need = sorted({j for js in cols for j in js})
        pos = {j: i for i, j in enumerate(need)}
        B = self.B

        def build(ix):
            Bi = B[np.ix_(ix, need)].astype(np.float64)
            out = np.empty((len(ix), len(cols)))
            for k, js in enumerate(cols):
                v = Bi[:, pos[js[0]]].copy()
                for j in js[1:]:
                    v *= Bi[:, pos[j]]
                out[:, k] = v
            return out
        return build

    def fit(self, model: str, y: str, lincombs: dict | None = None) -> dict:
        terms = MODELS[model]
        names = [":".join(t) for t in terms]
        t0 = time.time()
        res = self.m.fit(self.d[y].to_numpy().astype(np.float64), self.builder(terms), names)
        out = {"coef": {k: {kk: round(vv, 5) for kk, vv in v.items()} for k, v in res["coef"].items()},
               "n": res["_info"]["n"], "clusters": res["_info"]["clusters"], "neg_eig": res["_info"]["neg_eig"],
               "mean": round(float(self.d[y].mean()), 4), "model": model, "outcome": y, "sample": self.label}
        for k, v in out["coef"].items():
            v["p_2way"] = pnorm2(v["b"], v["se_2way_gcell"])
            v["p_owner"] = pnorm2(v["b"], v["se_owner"])
        if lincombs:
            out["lincomb"] = {}
            for nm, w in lincombs.items():
                lc = rrc.lincomb(res, w)
                lc["p_2way"] = pnorm2(lc["b"], lc["se_2way_gcell"])
                out["lincomb"][nm] = {k: round(v, 5) for k, v in lc.items()}
        log(f"[fit] {self.label} {model} {y}: n {out['n']:,} in {time.time() - t0:.0f}s")
        return out


TERCILE_LC = {"T1": {"near25": 1.0}, "T2": {"near25": 1.0, "near25:T2": 1.0}, "T3": {"near25": 1.0, "near25:T3": 1.0},
              "T3_minus_T1": {"near25:T3": 1.0}}


def stage_fit() -> None:
    dec = read_part("decision")
    if dec is None:
        raise SystemExit("[fit] the hand-check decision (stage precision) must come first")
    prim = dec["primary"]
    others = [o for o in ("al", "all", "rel") if o != prim]
    d, meta = fit_frame()
    log(f"[fit] {d.height:,} US geocoded frame registrations; primary outcome s5_{prim}")
    out = {"primary": prim, "meta": meta, "n": d.height, "full": {}, "halves": {}}
    # descriptive: raw sale rates by distance band and by centralization tercile
    band = (pl.when(pl.col("d_hub") < 10).then(pl.lit("0-10")).when(pl.col("d_hub") < 25).then(pl.lit("10-25"))
            .when(pl.col("d_hub") < 50).then(pl.lit("25-50")).when(pl.col("d_hub") < 100).then(pl.lit("50-100"))
            .when(pl.col("d_hub") < 200).then(pl.lit("100-200")).otherwise(pl.lit("200+")))
    ys = ["s5_all", "s5_al", "s5_rel", "se_all", "se_al", "se_rel"]
    out["raw_by_band"] = d.group_by(band.alias("band")).agg(pl.len().alias("n"), *[pl.col(y).mean().round(4) for y in ys]) \
        .sort("band").to_dicts()
    out["raw_by_tercile_near"] = d.group_by("tercile", pl.col("near25").alias("near")).agg(
        pl.len().alias("n"), *[pl.col(y).mean().round(4) for y in ys]).sort("tercile", "near").to_dicts()
    out["raw_by_first_near"] = d.group_by(pl.col("first").alias("first"), pl.col("near25").alias("near")).agg(
        pl.len().alias("n"), *[pl.col(y).mean().round(4) for y in ys]).sort("first", "near").to_dicts()
    S = Sample(d, "full")
    res = out["full"]
    y0 = f"s5_{prim}"
    for mdl in ["M1a", "M1b", "M1", "M1d", "M2", "M2_nodens", "M2_lead", "M2t", "M3", "M5", "M5x", "M6"]:
        res[f"{mdl}|{y0}"] = S.fit(mdl, y0, TERCILE_LC if mdl == "M2t" else None)
    for o in others:
        for mdl in CONTRAST_MODELS:
            res[f"{mdl}|s5_{o}"] = S.fit(mdl, f"s5_{o}", TERCILE_LC if mdl == "M2t" else None)
    for mdl in EVER_MODELS:
        res[f"{mdl}|se_{prim}"] = S.fit(mdl, f"se_{prim}")
    save_part("fit_full", out)
    del S
    gc.collect()
    # halves
    for split, col in (("reg", "h_reg"), ("hash", "h_hash")):
        for h in (0, 1):
            sub = d.filter(pl.col(col) == h)
            Sh = Sample(sub, f"{split}{h}")
            for mdl in FAMILY_MODELS:
                out["halves"][f"{split}{h}|{mdl}|{y0}"] = Sh.fit(mdl, y0)
            del Sh, sub
            gc.collect()
    # the family's estimates
    fam = {}
    for k, (mdl, term) in FAMILY.items():
        r = out["full"][f"{mdl}|{y0}"]["coef"][term]
        fam[k] = {"label": FAMILY_LABEL[k], "model": mdl, "term": term, "b": r["b"], "se_2way": r["se_2way_gcell"],
                  "se_owner": r["se_owner"], "p_2way": r["p_2way"],
                  "halves": {f"{s}{h}": {kk: out["halves"][f"{s}{h}|{mdl}|{y0}"]["coef"][term][kk]
                                         for kk in ("b", "se_2way_gcell", "p_2way")}
                             for s in ("reg", "hash") for h in (0, 1)}}
    out["family_f1_f6"] = fam
    # centralization by class: pooled over periods, and by period
    tab = pl.read_parquet(CELLS)
    pooled = tab.group_by("minc").agg(
        ((pl.col("cent50") * pl.col("class_regs")).sum() / pl.col("class_regs").sum()).alias("cent50"),
        ((pl.col("cent_lead") * pl.col("class_regs")).sum() / pl.col("class_regs").sum()).alias("cent_lead"),
        pl.col("class_regs").sum().alias("regs"),
        pl.format("{}, {}", pl.col("city"), pl.col("state")).mode().first().alias("modal_leading_place")).sort("minc")
    out["centralization_by_class"] = pooled.to_dicts()
    out["centralization_by_class_period"] = tab.select(
        "minc", "period", "hy", "hx", "city", "state", "hub_n", "class_regs", "cent50", "cent25", "cent_lead",
        "tercile").to_dicts()
    out["tercile_cuts"] = tab.group_by("tercile").agg(pl.col("cent50").min().alias("lo"), pl.col("cent50").max().alias("hi"),
                                                      pl.len().alias("class_periods")).sort("tercile").to_dicts()
    save_part("fit_full", out)
    log("[fit] done")


# ------------------------------------------------------------------ stage: after
def mean_2way(y: np.ndarray, a: np.ndarray, b: np.ndarray) -> dict:
    """Mean of y with one-way and two-way (CGM) clustered SEs: V = V_a + V_b - V_ab."""
    n = len(y)
    e = y - y.mean()

    def v(g):
        _, inv = np.unique(g, return_inverse=True)
        G = int(inv.max()) + 1
        s = np.bincount(inv.ravel(), weights=e, minlength=G)
        return (G / (G - 1)) * float(s @ s) / n ** 2 if G > 1 else float("nan"), G
    va, ga = v(a)
    vb, gb = v(b)
    _, ab = np.unique(np.column_stack([a, b]), axis=0, return_inverse=True)
    vab, gab = v(ab.ravel())
    v2 = max(va + vb - vab, 0.0)
    m = float(y.mean())
    return {"b": m, "se_2way": math.sqrt(v2), "se_seller": math.sqrt(va), "se_buyer": math.sqrt(vb),
            "p_2way": pnorm2(m, math.sqrt(v2)), "n": n, "sellers": ga, "buyers": gb}


def placebo_cdf() -> dict:
    """Per class-period: sorted registrant distances, cumulative registration weights, and means."""
    p = pl.read_parquet(PLACEBO).sort("minc", "period", "d")
    out = {}
    for (c, per), g in p.group_by(["minc", "period"], maintain_order=True):
        dd = g["d"].to_numpy().astype(np.float64)
        w = g["w"].to_numpy().astype(np.float64)
        out[(int(c), int(per))] = (dd, np.cumsum(w), float(dd.mean()), float((dd * w).sum() / w.sum()),
                                   float((dd < 25).mean()), float(w[dd < 25].sum() / w.sum()))
    return out


def f7_table(s: pl.DataFrame, cdf: dict) -> pl.DataFrame:
    ds = s["d_hub"].to_numpy().astype(np.float64)
    db = s["d_buyer"].to_numpy().astype(np.float64)
    keys = list(zip(s["minc"].to_list(), s["period"].to_list()))
    F, Fw, md, mdw, p25, p25w = (np.empty(len(ds)) for _ in range(6))
    for i, (k, x) in enumerate(zip(keys, ds)):
        dd, cw, m, mw, q, qw = cdf[(int(k[0]), int(k[1]))]
        j = np.searchsorted(dd, x, side="left")
        F[i] = j / len(dd)
        Fw[i] = (cw[j - 1] / cw[-1]) if j > 0 else 0.0
        md[i], mdw[i], p25[i], p25w[i] = m, mw, q, qw
    closer = (db < ds).astype(np.float64)
    return s.with_columns(
        pl.Series("closer", 100 * closer), pl.Series("F", 100 * F), pl.Series("Fw", 100 * Fw),
        pl.Series("y", 100 * (closer - F)), pl.Series("yw", 100 * (closer - Fw)),
        pl.Series("shift", db - ds), pl.Series("shift_placebo", md - ds), pl.Series("shift_placebo_w", mdw - ds),
        pl.Series("near_b", 100 * (db < 25).astype(np.float64)), pl.Series("near_p", 100 * p25),
        pl.Series("near_pw", 100 * p25w))


def stage_after() -> None:
    dec = read_part("decision")
    prim = dec["primary"]
    out = {"primary": prim}
    # (a) Section 8 pass rate of registrations sold before the fifth anniversary, against unsold ones
    d = pl.read_parquet(AFRAME, columns=["cell", "okey", "surv", "lead", "atyp", "s5_all", "s5_al", "s5_rel", "est_buyer",
                                         "portfolio", "sold5", "related", "geo"]).filter(pl.col("okey").is_not_null())
    f32 = lambda e: e.cast(pl.Float32)  # noqa: E731
    d = d.with_columns(f32(pl.col("s5_all") / 100).alias("s"), f32(pl.col("s5_al") / 100).alias("sal"),
                       f32(pl.col("s5_rel") / 100).alias("srel"),
                       *[f32(pl.col(v) >= -1 / 6).alias(f"{v}2") for v in ("lead", "atyp")],
                       *[f32(pl.col(v) >= 1 / 6).alias(f"{v}3") for v in ("lead", "atyp")])
    d = d.with_columns(*[f32(pl.col(f"{v}2") - pl.col(f"{v}3")).alias(f"{v}2") for v in ("lead", "atyp")])
    d = d.with_columns(*[f32(1 - pl.col(f"{v}2") - pl.col(f"{v}3")).alias(f"{v}1") for v in ("lead", "atyp")])
    base = ["s", "sal", "srel", "lead1", "lead2", "lead3", "atyp1", "atyp2", "atyp3"]
    B = np.ascontiguousarray(np.column_stack([d[c].to_numpy() for c in base]).astype(np.float32))
    ix_ = {c: j for j, c in enumerate(base)}
    m = rrc.MultiwayOLS(codes_of(d["cell"]), codes_of(d["okey"]))
    y = d["surv"].to_numpy().astype(np.float64)

    def run(terms, label):
        cols = [[ix_[t] for t in term] for term in terms]
        names = [":".join(t) for t in terms]

        def build(ix):
            Bi = B[ix].astype(np.float64)
            o = np.empty((len(ix), len(cols)))
            for k, js in enumerate(cols):
                v = Bi[:, js[0]].copy()
                for j in js[1:]:
                    v *= Bi[:, j]
                o[:, k] = v
            return o
        r = m.fit(y, build, names)
        log(f"[after] {label}")
        return {k: {"b": round(v["b"], 4), "se_owner": round(v["se_owner"], 4)} for k, v in r["coef"].items()}
    sec8 = {"n": d.height, "pass_unsold": round(float(d.filter(pl.col("s") == 0)["surv"].mean()), 3),
            "pass_sold5": round(float(d.filter(pl.col("s") == 1)["surv"].mean()), 3),
            "pass_sold5_al": round(float(d.filter(pl.col("sal") == 1)["surv"].mean()), 3),
            "pass_sold5_rel": round(float(d.filter(pl.col("srel") == 1)["surv"].mean()), 3),
            "pass_sold5_est_buyer": round(float(d.filter((pl.col("s") == 1) & pl.col("est_buyer"))["surv"].mean()), 3),
            "pass_sold5_small_buyer": round(float(d.filter((pl.col("s") == 1) & ~pl.col("est_buyer"))["surv"].mean()), 3),
            "pass_sold5_portfolio": round(float(d.filter((pl.col("s") == 1) & pl.col("portfolio"))["surv"].mean()), 3),
            "pass_sold5_single": round(float(d.filter((pl.col("s") == 1) & ~pl.col("portfolio"))["surv"].mean()), 3),
            "share_sold5": round(float(d["s"].mean()) * 100, 3)}
    sec8["fe_all"] = run([("s",)], "surv ~ sold5")
    sec8["fe_split"] = run([("sal",), ("srel",)], "surv ~ arm's-length + related")
    for v in ("lead", "atyp"):
        sec8[f"fe_{v}_terciles_all"] = run([("s", f"{v}1"), ("s", f"{v}2"), ("s", f"{v}3"), (f"{v}2",), (f"{v}3",)],
                                          f"surv by {v} tercile, all sales")
        sec8[f"fe_{v}_terciles_split"] = run(
            [("sal", f"{v}1"), ("sal", f"{v}2"), ("sal", f"{v}3"), ("srel", f"{v}1"), ("srel", f"{v}2"),
             ("srel", f"{v}3"), (f"{v}2",), (f"{v}3",)], f"surv by {v} tercile, arm's-length and related")
        sec8[f"raw_{v}_terciles"] = d.with_columns(
            (pl.col(f"{v}2") + 2 * pl.col(f"{v}3")).cast(pl.Int8).alias("t")).group_by("t", "s").agg(
            pl.len().alias("n"), pl.col("surv").mean().round(3).alias("pass")).sort("t", "s").to_dicts()
    out["section8"] = sec8
    del d, B, m, y
    gc.collect()
    # (b) buyer distance to the leading cell against the seller's and against the placebo (F7)
    s = pl.read_parquet(AFRAME, columns=["sn", "okey", "cls", "period", "hy", "hx", "d_hub", "h_reg", "h_hash",
                                         "rf_id", "ee_root", "sold5", "related", "geo"]) \
        .filter(pl.col("sold5").fill_null(False) & ~pl.col("related").fill_null(False) & pl.col("geo"))         .with_columns(pl.col("rf_id").cast(pl.Utf8))
    n_al_geo = s.height
    bu = pl.read_parquet(BUYERS).filter(pl.col("b_lat").is_not_null() & in_us_box("b_lat", "b_lon")) \
        .sort("serial", "rf_id", "ee_name").unique(["serial", "rf_id"], keep="first")         .with_columns(pl.col("serial").cast(pl.Int64).alias("sn")).drop("serial")
    s = s.join(bu, on=["sn", "rf_id"], how="inner")
    s = s.with_columns(pl.col("cls").cast(pl.Int32).alias("minc"),
                       pl.Series("d_buyer", rg.hav(s["b_lat"].to_numpy(), s["b_lon"].to_numpy(),
                                                   s["hy"].to_numpy() * 0.25, s["hx"].to_numpy() * 0.25)))
    cdf = placebo_cdf()
    t = f7_table(s, cdf)
    a_codes = codes_of(t["okey"])
    b_codes = codes_of(t["ee_root"])
    f7 = {"n_arms_length_sold5_geocoded_seller": n_al_geo, "n_with_us_buyer_geocoded": t.height}
    for k in ("y", "yw", "closer", "F", "shift", "shift_placebo", "shift_placebo_w", "near_b", "near_p", "near_pw"):
        f7[k] = mean_2way(t[k].to_numpy().astype(np.float64), a_codes, b_codes)
    f7["shift_minus_placebo"] = mean_2way((t["shift"] - t["shift_placebo"]).to_numpy(), a_codes, b_codes)
    f7["near_minus_placebo"] = mean_2way((t["near_b"] - t["near_p"]).to_numpy(), a_codes, b_codes)
    f7["seller_within_25"] = round(100 * float((t["d_hub"] < 25).mean()), 3)
    f7["median_seller_miles"] = float(t["d_hub"].median())
    f7["median_buyer_miles"] = float(t["d_buyer"].median())
    f7["same_cell_as_seller"] = None
    f7["by_seller_band"] = {}
    for lab, cond in (("seller_0_25", pl.col("d_hub") < 25), ("seller_25_200", pl.col("d_hub").is_between(25, 200, closed="left")),
                      ("seller_200_up", pl.col("d_hub") >= 200)):
        g = t.filter(cond)
        if g.height > 10:
            f7["by_seller_band"][lab] = {"n": g.height,
                                         "y": mean_2way(g["y"].to_numpy(), codes_of(g["okey"]), codes_of(g["ee_root"])),
                                         "closer": round(float(g["closer"].mean()), 3),
                                         "placebo_closer": round(float(g["F"].mean()), 3),
                                         "near_b": round(float(g["near_b"].mean()), 3),
                                         "near_p": round(float(g["near_p"].mean()), 3)}
    f7["halves"] = {}
    for split, col in (("reg", "h_reg"), ("hash", "h_hash")):
        for h in (0, 1):
            g = t.filter(pl.col(col) == h)
            f7["halves"][f"{split}{h}"] = mean_2way(g["y"].to_numpy(), codes_of(g["okey"]), codes_of(g["ee_root"]))
    # sold_ever arm's-length sales (check)
    s2 = pl.read_parquet(AFRAME, columns=["sn", "okey", "cls", "period", "hy", "hx", "d_hub", "rf_id",
                                          "ee_root", "sold_ever", "related", "geo"]) \
        .filter(pl.col("sold_ever").fill_null(False) & ~pl.col("related").fill_null(False) & pl.col("geo")) \
        .with_columns(pl.col("rf_id").cast(pl.Utf8)).join(bu, on=["sn", "rf_id"], how="inner")
    s2 = s2.with_columns(pl.col("cls").cast(pl.Int32).alias("minc"),
                         pl.Series("d_buyer", rg.hav(s2["b_lat"].to_numpy(), s2["b_lon"].to_numpy(),
                                                     s2["hy"].to_numpy() * 0.25, s2["hx"].to_numpy() * 0.25)))
    t2 = f7_table(s2, cdf)
    f7["sold_ever_check"] = {k: mean_2way(t2[k].to_numpy().astype(np.float64), codes_of(t2["okey"]), codes_of(t2["ee_root"]))
                             for k in ("y", "closer", "F", "near_b", "near_p")}
    out["f7"] = f7
    save_part("after", out)
    log(f"[after] F7 {f7['y']}")


# ------------------------------------------------------------------ stage: checks (Papers A and B)
def froth_like() -> pl.DataFrame:
    """review_geo.load + review_froth.frame, with lean reads: US-domiciled (current owner, battery dom_us) frame
    registrations with an owner_ll geocode in the US box; frame-based leading cells by class x filing period."""
    d = pl.read_parquet(FRAME, columns=["serial_number", "cls", "cell", "owner_key", "surv", "lead", "atyp", "counsel"]
                        + rg.DESIGN)
    b = pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "fy", "dom_us", "prior"])
    ll = pl.scan_parquet(PROC / "owner_ll.parquet").select("serial_number", "lat", "lon") \
        .join(d.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming")
    d = d.join(b, on="serial_number", how="left").join(ll, on="serial_number", how="left")
    d = d.filter(pl.col("dom_us").fill_null(False) & pl.col("lat").is_not_null() & in_us_box()).with_columns(
        *cells(), (pl.col("fy").clip(1995, 2019) // 5 * 5).alias("period"))
    top = (d.group_by("cls", "period", "gy", "gx").agg(pl.len().alias("n"))
           .sort("n", descending=True).group_by("cls", "period").first().rename({"gy": "hy", "gx": "hx"}))
    d = d.join(top.drop("n"), on=["cls", "period"], how="left")
    d = d.with_columns(pl.Series("d_classhub", rg.hav(d["lat"].to_numpy(), d["lon"].to_numpy(),
                                                      d["hy"].to_numpy() * 0.25, d["hx"].to_numpy() * 0.25)))
    d = d.with_columns(*[((pl.col("d_classhub") >= lo) & (pl.col("d_classhub") < hi)).cast(pl.Float64)
                         .alias(f"ch_{lo}_{hi}") for lo, hi in EDGES],
                       (pl.col("atyp") * pl.col("lead")).alias("atyp_x_lead"))
    return d


def froth_fit(d: pl.DataFrame, xs: list[str], owner: str = "owner_key") -> dict:
    d = d.filter(pl.col(owner).is_not_null())
    des = cm.Design(d.select(pl.col("cell"), pl.col(owner).alias("owner_key")))
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    r = des.ols(d["surv"].to_numpy().astype(np.float64), X, xs)
    out = {k: [round(v[0], 3), round(v[1], 3)] for k, v in r.items() if not k.startswith("_") and k.startswith("ch_")}
    out["_n"] = des.n
    out["_mean"] = round(float(d["surv"].mean()), 3)
    out["_share_within_10mi"] = round(float((d["d_classhub"] < 10).mean()), 5)
    out["_raw_0_10"] = round(float(d.filter(pl.col("d_classhub") < 10)["surv"].mean()), 3)
    out["_raw_200_up"] = round(float(d.filter(pl.col("d_classhub") >= 200)["surv"].mean()), 3)
    del des, X
    gc.collect()
    return out


def stage_checks() -> None:
    out = {}
    # (a) first-time applicants that current-owner names classify as experienced
    a = pl.read_parquet(AFRAME, columns=["cell", "okey", "first", "prior", "prior_ord", "lead", "atyp", "cur_out",
                                         "sold_ever", "sold5", "geo"]).filter(pl.col("okey").is_not_null())
    a = a.with_columns(pl.col("first").fill_null(False), pl.col("cur_out").fill_null(False),
                       pl.col("sold_ever").fill_null(False), pl.col("sold5").fill_null(False))
    ft = a.filter(pl.col("first"))
    ft = ft.with_columns((pl.col("prior") >= 1).fill_null(False).alias("mis"))
    o = {"frame_n": a.height, "first_time_n": ft.height,
         "first_time_share_of_frame": round(100 * ft.height / a.height, 3),
         "first_time_classified_experienced": round(100 * float(ft["mis"].mean()), 3),
         "first_time_classified_25plus": round(100 * float((ft["prior"] >= 25).mean()), 3),
         "mis_cur_out": round(100 * float(ft.filter(pl.col("mis"))["cur_out"].mean()), 3),
         "mis_sold_ever": round(100 * float(ft.filter(pl.col("mis"))["sold_ever"].mean()), 3),
         "other_first_cur_out": round(100 * float(ft.filter(~pl.col("mis"))["cur_out"].mean()), 3),
         "current_debuts_n": int((a["prior"] == 0).sum()),
         "current_debut_applicant_experienced": round(100 * float((a.filter(pl.col("prior") == 0)["prior_ord"] >= 1).mean()), 3),
         "raw": {}}
    for v in ("lead", "atyp"):
        o["raw"][v] = {"misclassified": round(float(ft.filter(pl.col("mis"))[v].mean()), 4),
                       "other_first_time": round(float(ft.filter(~pl.col("mis"))[v].mean()), 4),
                       "all_frame": round(float(a[v].mean()), 4)}
    m = rrc.MultiwayOLS(codes_of(ft["cell"]), codes_of(ft["okey"]))
    X = ft["mis"].cast(pl.Float64).to_numpy()
    for v in ("lead", "atyp"):
        r = m.fit(ft[v].to_numpy().astype(np.float64), lambda ix: X[ix][:, None], ["mis"])
        o[f"within_cell_{v}"] = {"b": round(r["coef"]["mis"]["b"], 5), "se_owner": round(r["coef"]["mis"]["se_owner"], 5)}
    out["first_time_misclassified"] = o
    del a, ft, m, X
    gc.collect()
    log(f"[checks] (a) {o['first_time_classified_experienced']}% of first-time registrations look experienced")
    # (b) the 25+ survival penalty within 10 miles of the leading cell
    d = froth_like()
    pr = pl.read_parquet(PRIOR, columns=["serial_number", "okey", "prior_ord", "prior_date", "cur_out"])
    d = d.join(pr, on="serial_number", how="left").with_columns(
        pl.col("prior_date").cast(pl.Float64).log1p().alias("log_owner_n_app"), pl.col("cur_out").fill_null(False))
    chb = [f"ch_{lo}_{hi}" for lo, hi in EDGES]
    ctrl = rg.DESIGN + ["counsel"]
    pub = json.loads((RES / "review_froth.json").read_text())["survival_by_owner_history"]
    rep = {"published": pub, "n_sample": d.height}
    groups = {"debut": pl.col("prior") == 0, "prior_1_24": pl.col("prior").is_between(1, 24),
              "prior_25plus": pl.col("prior") >= 25}
    for spec, xs in (("bands_design_counsel", chb + ctrl),
                     ("bands_atyp_lead_design_counsel", chb + ["atyp", "lead", "atyp_x_lead"] + ctrl)):
        rep[spec] = {g: froth_fit(d.filter(c), xs) for g, c in groups.items()}
        g = rep[spec]["prior_25plus"]
        rep[spec]["match"] = (abs(g["ch_0_10"][0] - pub["prior_25plus"]["ch_0_10"][0]) < 0.0015
                              and abs(g["ch_0_10"][1] - pub["prior_25plus"]["ch_0_10"][1]) < 0.0015
                              and g["_n"] == pub["prior_25plus"]["_n"])
        log(f"[checks] (b) reproduction {spec}: 25+ 0-10 {g['ch_0_10']} n {g['_n']} match {rep[spec]['match']}")
    spec = next((s for s in ("bands_design_counsel", "bands_atyp_lead_design_counsel") if rep[s]["match"]),
                "bands_design_counsel")
    xs = chb + ctrl if spec == "bands_design_counsel" else chb + ["atyp", "lead", "atyp_x_lead"] + ctrl
    rep["reproduced_with"] = spec
    xs_app = [c if c != "log_owner_n" else "log_owner_n_app" for c in xs]
    re = {}
    app25 = pl.col("prior_ord") >= 25
    re["applicant_25plus_same_controls"] = froth_fit(d.filter(app25), xs)
    re["applicant_25plus_applicant_controls"] = froth_fit(d.filter(app25), xs_app, owner="okey")
    re["applicant_1_24_applicant_controls"] = froth_fit(d.filter(pl.col("prior_ord").is_between(1, 24)), xs_app, owner="okey")
    re["applicant_first_applicant_controls"] = froth_fit(d.filter(pl.col("prior_ord") == 0), xs_app, owner="okey")
    cur25 = pl.col("prior") >= 25
    re["current_25plus_self_filed"] = froth_fit(d.filter(cur25 & ~pl.col("cur_out")), xs)
    re["current_25plus_purchased"] = froth_fit(d.filter(cur25 & pl.col("cur_out")), xs)
    re["share_current_25plus_purchased"] = round(100 * float(d.filter(cur25)["cur_out"].mean()), 3)
    re["share_current_25plus_purchased_within_10mi"] = round(
        100 * float(d.filter(cur25 & (pl.col("d_classhub") < 10))["cur_out"].mean()), 3)
    re["share_current_25plus_purchased_200_up"] = round(
        100 * float(d.filter(cur25 & (pl.col("d_classhub") >= 200))["cur_out"].mean()), 3)
    re["share_current_25plus_applicant_first_time"] = round(100 * float((d.filter(cur25)["prior_ord"] == 0).mean()), 3)
    re["share_current_25plus_applicant_under_25"] = round(100 * float((d.filter(cur25)["prior_ord"] < 25).mean()), 3)
    rep["reestimates"] = re
    out["owner25_check"] = rep
    save_part("checks", out)
    log(f"[checks] (b) self-filed {re['current_25plus_self_filed']['ch_0_10']}, purchased "
        f"{re['current_25plus_purchased']['ch_0_10']}")


# ------------------------------------------------------------------ stage: lit
LIT_QUERIES = [
    "determinants of trademark assignments",
    "market for trademarks trademark transactions",
    "trademark reassignment mergers and acquisitions product lines",
    "which trademarks are sold secondary market for brands",
    "trademark transfers firm exit acquisition startups",
    "brand acquisitions value of acquired brands",
    "trademark assignment dataset USPTO",
    "trademark trading squatting registrations resale",
    "selling intellectual property small firms trademarks",
    "trademarks mergers acquisitions target selection",
]


def stage_lit() -> None:
    import urllib.parse
    import urllib.request
    out = {"queries": [], "note": "Crossref REST API, no key, no email address in requests"}
    for q in LIT_QUERIES:
        u = "https://api.crossref.org/works?" + urllib.parse.urlencode(
            {"query.bibliographic": q, "rows": 12,
             "select": "DOI,title,author,container-title,issued,volume,issue,page,type,abstract"})
        req = urllib.request.Request(u, headers={"User-Agent": "review-sales-lit-check/0.1"})
        try:
            items = json.load(urllib.request.urlopen(req, timeout=60))["message"]["items"]
        except Exception as e:  # noqa: BLE001
            out["queries"].append({"q": q, "error": str(e)})
            continue
        rows = []
        for x in items:
            rows.append({"doi": x.get("DOI"), "title": (x.get("title") or [""])[0],
                         "authors": "; ".join(f"{a.get('family', '')}, {a.get('given', '')}" for a in x.get("author", [])[:6]),
                         "year": ((x.get("issued") or {}).get("date-parts") or [[None]])[0][0],
                         "journal": (x.get("container-title") or [""])[0], "volume": x.get("volume"),
                         "issue": x.get("issue"), "page": x.get("page"), "type": x.get("type"),
                         "abstract": (x.get("abstract") or "")[:1200]})
        out["queries"].append({"q": q, "items": rows})
        log(f"[lit] {q}: {len(rows)} items")
        time.sleep(1.5)
    save_part("lit_raw", out)


# ------------------------------------------------------------------ stage: extra (exploratory)
def stage_extra() -> None:
    """Exploratory: (i) the 100-200 mile band and applicants filing from Delaware (holding companies);
    (ii) distance between buyer and seller in the F7 sample."""
    out = {}
    d, meta = fit_frame()
    st = pl.scan_parquet(PROC / "owner_ll.parquet").select(
        pl.col("serial_number").cast(pl.Int64, strict=False).alias("sn"), "owner_state", "lat", "lon") \
        .join(d.lazy().select("sn"), on="sn", how="semi").collect(engine="streaming").unique("sn", keep="first")
    d = d.join(st, on="sn", how="left")
    de = pl.col("owner_state").fill_null("") == "DE"
    band = pl.col("ch_100_200") == 1
    out["de_share_of_frame_us"] = round(100 * float(d.select(de.mean()).item()), 3)
    out["de_share_of_100_200_band"] = round(100 * float(d.filter(band).select(de.mean()).item()), 3)
    out["sold5_rate_de"] = round(float(d.filter(de)["s5_all"].mean()), 3)
    out["sold5_rate_not_de"] = round(float(d.filter(~de)["s5_all"].mean()), 3)
    out["sold5_rate_100_200_de"] = round(float(d.filter(band & de)["s5_all"].mean()), 3)
    out["sold5_rate_100_200_not_de"] = round(float(d.filter(band & ~de)["s5_all"].mean()), 3)
    out["related_share_of_sold5_de"] = round(100 * float(d.filter(de & (pl.col("s5_all") > 0))["s5_rel"].mean() / 100), 3)
    S = Sample(d.filter(~de), "not_de")
    out["M1_not_de"] = S.fit("M1", "s5_all")
    out["M1_not_de_al"] = S.fit("M1", "s5_al")
    del S
    gc.collect()
    # (ii) buyer-seller distance in the F7 sample
    s = d.filter((pl.col("s5_al") > 0)).select("sn", "lat", "lon", "d_hub")
    fl = pl.read_parquet(AFRAME, columns=["sn", "rf_id"]).join(s.select("sn"), on="sn", how="semi") \
        .with_columns(pl.col("rf_id").cast(pl.Utf8))
    bu = pl.read_parquet(BUYERS).filter(pl.col("b_lat").is_not_null() & in_us_box("b_lat", "b_lon")) \
        .sort("serial", "rf_id", "ee_name").unique(["serial", "rf_id"], keep="first") \
        .with_columns(pl.col("serial").cast(pl.Int64).alias("sn")).drop("serial")
    s = s.join(fl, on="sn").join(bu, on=["sn", "rf_id"], how="inner")
    bs = rg.hav(s["lat"].to_numpy(), s["lon"].to_numpy(), s["b_lat"].to_numpy(), s["b_lon"].to_numpy())
    s = s.with_columns(pl.Series("bs", bs))
    o = {"n": s.height, "median_miles": round(float(np.median(bs)), 1),
         "within_25": round(100 * float((bs < 25).mean()), 3), "within_50": round(100 * float((bs < 50).mean()), 3),
         "within_200": round(100 * float((bs < 200).mean()), 3)}
    for lab, cond in (("seller_0_25", pl.col("d_hub") < 25), ("seller_25_200", pl.col("d_hub").is_between(25, 200, closed="left")),
                      ("seller_200_up", pl.col("d_hub") >= 200)):
        g = s.filter(cond)
        o[lab] = {"n": g.height, "median_miles": round(float(g["bs"].median()), 1),
                  "within_50": round(100 * float((g["bs"] < 50).mean()), 3)}
    out["buyer_seller_distance"] = o
    save_part("extra", out)
    log(f"[extra] DE share of 100-200 band {out['de_share_of_100_200_band']}%; M1 without DE 100-200 "
        f"{out['M1_not_de']['coef']['ch_100_200']}; buyer-seller median {o['median_miles']} miles")


# ------------------------------------------------------------------ stage: report
LIT_FINDINGS = [
    {"cite": "Hsu, Li, Liu and Wu (2022), Consolidating Product Lines via Mergers and Acquisitions: Evidence From the "
             "USPTO Trademark Data, Journal of Financial and Quantitative Analysis 57(8):2968-2992",
     "doi": "10.1017/s0022109022000230", "status": "verified (Crossref record and abstract)",
     "finding": "With a trademark-based product-market competition measure and trademark-merger data for 1983-2016, "
                "firms facing more product-market competition are more likely to be acquirers, and after mergers "
                "acquirers discontinue more existing product lines and develop fewer new ones than non-acquiring "
                "peers (from the abstract). The unit is the acquiring firm, not the individual registration."},
    {"cite": "Hsu, Li, Liu and Wu (2018), Product Market Dynamics and Mergers and Acquisitions: Insights from the USPTO "
             "Trademark Data, SSRN working paper", "doi": "10.2139/ssrn.3178132",
     "status": "UNVERIFIED (Crossref record only, no abstract; its relation to the 2022 article is not checked)",
     "finding": "Same authors and data source as the 2022 article."},
    {"cite": "Marco, Graham and Apple, The USPTO Trademark Assignment Dataset: Descriptions and Insights, SSRN",
     "doi": "10.2139/ssrn.2848558", "status": "UNVERIFIED (Crossref record only, no abstract)",
     "finding": "Documentation of the assignment data used here."},
    {"cite": "Graham, Marco and Myers (2018), JEMS 27(3):403-432", "doi": "10.1111/jems.12261",
     "status": "verified (already in the verified list; abstract from Crossref)",
     "finding": "Among registrations issued 1978-2013, more than 31% were affected by some recorded transaction, 21% "
                "were transferred to different parties and 12% were involved in a security interest (abstract)."},
]
LIT_SUMMARY = ("Ten Crossref searches (120 records screened) found no study that models which trademark registrations "
               "are sold, that is, mark-level predictors such as atypicality, lead or location. The nearest is Hsu, Li, "
               "Liu and Wu (2022), which uses trademark data on the acquirer side. The other records were legal "
               "commentary, valuation texts, practitioner books or unrelated uses of the word 'assignment'.")


def f2(v: float) -> str:
    v = 0.0 if abs(v) < 0.005 else v
    return f"{v:+.2f}"


def cse(c: dict, se: str = "se_2way_gcell") -> str:
    return f"{f2(c['b'])} (SE {c[se]:.2f})"


def stage_report() -> None:
    dec, base, fit, aft, chk, ext, lit = (read_part(n) for n in ("decision", "base", "fit_full", "after", "checks",
                                                                  "extra", "lit_raw"))
    prim = dec["primary"]
    y0 = f"s5_{prim}"
    F = fit["full"]
    # ---- the test family, Holm in the full sample and within each half
    fam = {k: dict(v) for k, v in fit["family_f1_f6"].items()}
    f7 = aft["f7"]
    fam["F7"] = {"label": FAMILY_LABEL["F7"], "model": "after (b)", "term": "y", "b": f7["y"]["b"],
                 "se_2way": f7["y"]["se_2way"], "se_owner": f7["y"]["se_seller"], "p_2way": f7["y"]["p_2way"],
                 "halves": {h: {"b": v["b"], "se_2way_gcell": v["se_2way"], "p_2way": v["p_2way"]}
                            for h, v in f7["halves"].items()}}
    hf = rrc.holm({k: v["p_2way"] for k, v in fam.items()})
    hfo = rrc.holm({k: pnorm2(v["b"], v["se_owner"]) for k, v in fam.items()})
    for k in fam:
        fam[k]["p_holm"] = hf[k]
        fam[k]["p_owner"] = pnorm2(fam[k]["b"], fam[k]["se_owner"])
        fam[k]["p_holm_owner"] = hfo[k]
    for h in ("reg0", "reg1", "hash0", "hash1"):
        hh = rrc.holm({k: v["halves"][h]["p_2way"] for k, v in fam.items()})
        for k in fam:
            fam[k]["halves"][h]["p_holm"] = hh[k]
    for k, v in fam.items():
        sgn = np.sign(v["b"])
        for split in ("reg", "hash"):
            v[f"holds_{split}"] = bool(all(v["halves"][f"{split}{i}"]["p_holm"] < 0.05
                                           and np.sign(v["halves"][f"{split}{i}"]["b"]) == sgn for i in (0, 1)))
        v["holds_full"] = bool(v["p_holm"] < 0.05)
        v["holds_both_splits"] = bool(v["holds_full"] and v["holds_reg"] and v["holds_hash"])
    # ---- hand-check failure modes (from the labels)
    lab = pl.read_csv(LABELS, infer_schema_length=0)
    al = lab.filter(pl.col("related") == "false")
    inside = al.filter((pl.col("label") == "affiliate") & pl.col("note").str.contains("after the acquisition|inside "
                                                                                      "the group|after the merger"))
    dec["arms_length_failure_modes"] = {
        "internal_after_acquisition": inside.height,
        "other_affiliate_or_ip_holding": int((al["label"] == "affiliate").sum()) - inside.height,
        "founder": int((al["label"] == "founder").sum()), "trading": int((al["label"] == "trading").sum()),
        "unclear": int((al["label"] == "unclear").sum())}
    g = pl.read_parquet(GEO, columns=["serial_number"]).rename({"serial_number": "serial"}) \
        .with_columns(pl.lit(True).alias("geo"))
    lg = lab.join(g, on="serial", how="left").with_columns(pl.col("geo").fill_null(False)).filter(pl.col("geo"))
    alg = lg.filter(pl.col("related") == "false")
    dec["us_geocoded"] = {"n": lg.height, "n_arms_length": alg.height,
                          "sales": int((lg["label"] == "sale").sum()), "sales_arms_length": int((alg["label"] == "sale").sum()),
                          "precision_all_sales": float((lg["label"] == "sale").mean()),
                          "precision_arms_length": float((alg["label"] == "sale").mean())}
    k_al = int((al["label"] == "sale").sum()) + int((al["label"] == "unclear").sum())
    dec["precision_arms_length_unclear_as_sale"] = k_al / al.height
    res = {"spec": {"frame": "review_frame.parquet, registrations issued 2002-2018",
                    "owner": "applicant as filed, linked through recorded name changes",
                    "outcome_primary": y0, "fe": "class x registration year",
                    "se": "two-way clustered by applicant and 0.25-degree cell (CGM); applicant-only alongside",
                    "assignment_record_end": REC_END, "df_max": DF_MAX, "ip_pattern": IP_RE,
                    "precision_bar": PRECISION_BAR},
           "decision": dec, "base_rates": base, "models": fit, "after_sale": aft, "owner_checks": chk,
           "exploratory": ext, "family": fam,
           "derived": {"nyc_leading_class_periods": sum(1 for x in fit["centralization_by_class_period"]
                                                         if x["city"] == "NEW YORK"),
                       "class_periods": len(fit["centralization_by_class_period"]),
                       "paper_b_reference_surv": {"atyp": 5.42, "lead": -2.19},
                       "reproduction_gap": round(chk["owner25_check"][chk["owner25_check"]["reproduced_with"]]
                                                 ["prior_25plus"]["ch_0_10"][0]
                                                 - chk["owner25_check"]["published"]["prior_25plus"]["ch_0_10"][0], 4)},
           "literature": {"findings": LIT_FINDINGS, "summary": LIT_SUMMARY,
                          "queries": [q["q"] for q in lit["queries"]],
                          "records_screened": sum(len(q.get("items", [])) for q in lit["queries"])}}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"[report] written {OUT}")
    write_md(res)
    write_tex(res)


def write_md(r: dict) -> None:
    dec, b, m, a, c, e, fam = (r["decision"], r["base_rates"], r["models"], r["after_sale"], r["owner_checks"],
                               r["exploratory"], r["family"])
    F = m["full"]
    prim = dec["primary"]
    y0 = f"s5_{prim}"

    def co(model, y, term):
        return F[f"{model}|{y}"]["coef"].get(term)

    def pp(cf, se="se_2way_gcell"):
        """prose: +0.94 points (SE 0.35)"""
        return f"{f2(cf['b'])} points (SE {cf[se]:.2f})"

    def tb(cf, se="se_2way_gcell"):
        """table cell: +0.94 (0.35)"""
        return f"{f2(cf['b'])} ({cf[se]:.2f})"

    def p(model, y, term):
        return pp(co(model, y, term))

    def plc(model, y, name):
        return pp(F[f"{model}|{y}"]["lincomb"][name])

    def place(rows: list[dict]) -> str:
        cnt: dict[str, list[int]] = {}
        for x in rows:
            nm = f"{(x['city'] or '').title()}, {x['state']}"
            cnt.setdefault(nm, []).append(x["period"])
        return max(cnt.items(), key=lambda kv: (len(kv[1]), max(kv[1])))[0]

    ov = b["overall"]
    cl5 = b["classification_sold5"]
    yr = {x["reg_year"]: x for x in b["by_reg_year"]}
    first = {x["first"]: x for x in b["by_first"]}
    ind = {x["indiv"]: x for x in b["by_individual"] if x["indiv"] is not None}
    exp = {x["exp"]: x for x in b["by_experience"]}
    s8 = a["section8"]
    f7 = a["f7"]
    sb = f7["by_seller_band"]
    ft = c["first_time_misclassified"]
    oc = c["owner25_check"]
    re_ = oc["reestimates"]
    rep = oc[oc["reproduced_with"]]["prior_25plus"]
    pub = oc["published"]["prior_25plus"]
    bsd = e["buyer_seller_distance"]
    cp = m["centralization_by_class_period"]
    cent = sorted(m["centralization_by_class"], key=lambda x: -x["cent50"])
    tc = {t["tercile"]: t for t in m["tercile_cuts"]}
    lab = dec["labels"]
    fm = dec["arms_length_failure_modes"]
    rb = dec["by_rule"]
    nyc = r["derived"]["nyc_leading_class_periods"]
    pbr = r["derived"]["paper_b_reference_surv"]
    gmm = r["literature"]["findings"][3]
    seq = [("Class x registration-year fixed effects only", "M1a"), ("plus filing controls", "M1b"),
           ("plus local density (main)", "M1"), ("plus national-center bands", "M1d")]
    L = []
    A = L.append
    A("# Selling is not concentrated near an industry's leading location once filing controls are held; buyers "
      "sit nearer it only when the seller is nearby\n")
    A(f"**Answer.** With owners identified as the applicant, {ov['s5_all']:.1f}% of the 3.10 million registrations "
      f"issued 2002-2018 are sold to another company by the fifth anniversary of registration, and "
      f"{ov['se_all']:.1f}% by January 2024. Once filing controls are held, selling is not concentrated near the "
      "leading location of geographically centralized classes.\n")
    A(f"- **Near the leading location.** Against registrations 200 or more miles from their class's leading cell, "
      f"those within 10 miles are sold {p('M1a', y0, 'ch_0_10')} more often with class x registration-year fixed "
      f"effects only, on a base of {F['M1a|' + y0]['mean']:.2f}%. The difference is {p('M1b', y0, 'ch_0_10')} with "
      f"filing controls and {p('M1', y0, 'ch_0_10')} with local density held as well.")
    A(f"- **Centralization.** The difference within 25 miles falls, rather than rises, with centralization: "
      f"{p('M2', y0, 'near25:cent')} per 10 points of the class's registrations filed within 50 miles of its "
      f"leading cell. By tercile of centralization it is {plc('M2t', y0, 'T1')}, {plc('M2t', y0, 'T2')} and "
      f"{plc('M2t', y0, 'T3')}.")
    A(f"- **Which marks are sold.** Atypical registrations are sold less often, most minus least "
      f"{p('M3', y0, 'atyp')}. Leading registrations are not sold less often overall, {p('M3', y0, 'lead')}, but "
      f"arm's-length buyers take them less often, {p('M3', 's5_al', 'lead')}, and related parties more often, "
      f"{p('M3', 's5_rel', 'lead')}. Registrations of first-time applicants are sold "
      f"{abs(co('M6', y0, 'first')['b']):.2f} points less often (SE {co('M6', y0, 'first')['se_2way_gcell']:.2f}), "
      f"near the leading location or not: the interaction is {p('M6', y0, 'first:near25')}.")
    A(f"- **Where sold marks go.** Of arm's-length sales to US buyers, {f7['closer']['b']:.1f}% go to a buyer closer to "
      f"the leading cell than the seller, against {f7['F']['b']:.1f}% for buyers drawn at random from the "
      f"class-period's US registrants, a difference of {f2(f7['y']['b'])} points (SE {f7['y']['se_2way']:.2f}). The "
      f"excess comes from sellers within 200 miles of the leading cell; for sellers farther away it is "
      f"{f2(sb['seller_200_up']['y']['b'])} points (SE {sb['seller_200_up']['y']['se_2way']:.2f}).")
    A(f"- **After the sale.** Against unsold registrations of the same class and year, registrations sold before the "
      f"fifth anniversary pass the Section 8 declaration {pp(s8['fe_all']['s'], 'se_owner')} more often: "
      f"{pp(s8['fe_split']['srel'], 'se_owner')} after related-party transfers and "
      f"{pp(s8['fe_split']['sal'], 'se_owner')} after arm's-length sales.")
    A(f"- **The sale measure.** In a hand check of {dec['n_sample']} flagged sales, {lab['sale']} "
      f"({100 * dec['precision_all_sales']:.0f}%) are sales of a business or brand to an unrelated buyer. Of the "
      f"{dec['n_arms_length']} that the arm's-length rule keeps, {dec['labels_arms_length']['sale']} are "
      f"({100 * dec['precision_arms_length']:.0f}%; 95% interval {100 * dec['precision_arms_length_wilson95'][0]:.0f}-"
      f"{100 * dec['precision_arms_length_wilson95'][1]:.0f}%), below the 80% bar, so the primary outcome is all "
      "recorded sales, with arm's-length sales as a check.\n")
    A("Table: `paper/split/B_teece/tab_review_sales.tex`. All numbers: `paper/results/review_sales.json`. Script: "
      "`scripts/review_sales.py`, whose docstring holds the specification and the test family. Hand-check labels: "
      "`data/processed/review_sales_handcheck.csv`.\n")
    # ---- base rates
    A(f"## Recorded sales reach {ov['s5_all']:.1f}% of registrations by the fifth anniversary, and four in five move "
      "with other marks\n")
    A(f"- **By registration year.** {yr[2002]['s5_all']:.1f}% of 2002 registrations are sold by the fifth "
      f"anniversary, {yr[2010]['s5_all']:.1f}% of 2010 registrations and {yr[2018]['s5_all']:.1f}% of 2018 "
      "registrations. Records end 2024-01-31, so sales of recent registrations recorded after that date are missing.")
    A(f"- **By applicant.** {first[True]['s5_all']:.1f}% of first-time applicants' registrations are sold, against "
      f"{exp['1-24']['s5_all']:.1f}% for applicants with 1-24 earlier applications and {exp['25+']['s5_all']:.1f}% "
      f"for 25 or more. Organizations' registrations: {ind[False]['s5_all']:.1f}%; individuals': "
      f"{ind[True]['s5_all']:.1f}%, because the rule excludes transfers by parties recorded as individuals.")
    A(f"- **Current owner against applicant.** The current owner lies outside the applicant's name-change component "
      f"for {b['cur_out_share']:.1f}% of registrations; Graham, Marco and Myers (2018) report that 21% of "
      f"registrations issued 1978-2013 were transferred to different parties. {b['cur_out_given_sold_ever']:.1f}% of "
      f"registrations with a recorded sale have an outside current owner, and recorded sales account for "
      f"{b['sold_ever_given_cur_out']:.1f}% of the registrations that have one. The rest moved through transfers the "
      "rule excludes (individual parties, distressed transfers, partial interests) or through unlinked name changes.")
    A(f"- **What the sales are.** {100 - cl5['related']:.1f}% of sales by the fifth anniversary are arm's-length "
      f"under the rule. Related-party flags: same postcode {cl5['r1_postcode']:.1f}%, shared distinctive name token "
      f"{cl5['r3_token']:.1f}%, IP-holding name {cl5['r4_ip']:.1f}%; assignor street lines are blank on records since "
      f"2000. {cl5['kind']['portfolio']:.1f}% move with other marks of the seller (same record or same execution "
      f"date), {cl5['kind']['sole']:.1f}% are the applicant's only application and {cl5['kind']['single']:.1f}% are "
      f"single marks carved out of a larger holding. {cl5['est_buyer']:.1f}% go to buyers holding 25 or more marks, "
      f"{cl5['merger']:.1f}% are recorded as mergers and {cl5['foreign_buyer']:.1f}% go to foreign buyers. "
      f"{cl5['before_registration']:.1f}% are dated before registration; the median sale comes "
      f"{cl5['years_filing_to_sale_median']:.0f} years after filing.\n")
    # ---- hand check
    A("## More than half of the flagged transfers are not sales to unrelated buyers\n")
    A(f"- **Labels.** Of {dec['n_sample']} sales drawn at random from those dated by the fifth anniversary: "
      f"{lab['sale']} sales of a business or brand to an unrelated buyer, {lab['affiliate']} affiliate or IP-holding "
      f"transfers, {lab['founder']} founder-to-company transfers, {lab['trading']} brand trades and {lab['unclear']} "
      "unclear.")
    A(f"- **Arm's-length rule.** {dec['labels_arms_length']['sale']} of the {dec['n_arms_length']} kept sales are sales "
      f"to unrelated buyers, {100 * dec['precision_arms_length']:.1f}%. Counting every unclear case as a sale gives "
      f"{100 * dec['precision_arms_length_unclear_as_sale']:.1f}%, still below 80%. The kept non-sales: "
      f"{fm['internal_after_acquisition']} transfers inside groups that had bought the applicant before the mark was "
      f"filed, such as Pleasant Company to Mattel and Reynolds Metals to Alcoa; {fm['other_affiliate_or_ip_holding']} "
      "other affiliate or IP-holding transfers under unrelated names, such as Nordstrom to NIHC; "
      f"{fm['trading']} brand trades; {fm['founder']} founder transfer; and {fm['unclear']} unclear cases.")
    ug = dec["us_geocoded"]
    A(f"- **US-geocoded applicants, the regression sample.** {ug['n']} of the sampled sales: {ug['sales']} "
      f"({100 * ug['precision_all_sales']:.0f}%) are sales to unrelated buyers, and {ug['sales_arms_length']} of the "
      f"{ug['n_arms_length']} kept as arm's-length ({100 * ug['precision_arms_length']:.0f}%).")
    A(f"- **Related-party flags.** {100 * dec['related_precision']:.0f}% of the flagged transfers are not sales. The "
      f"postcode rule flags {rb['r1_postcode'].get('affiliate', 0)} affiliate transfers and "
      f"{rb['r1_postcode'].get('sale', 0)} sales, since buyers often record the acquired business's address; the "
      f"IP-holding name rule flags {rb['r4_ip'].get('affiliate', 0)} affiliate transfers and "
      f"{rb['r4_ip'].get('sale', 0)} sales, among them buyers such as Spectrum Brands and IP Unity; the shared-token "
      f"rule {rb['r3_token'].get('affiliate', 0)} and {rb['r3_token'].get('sale', 0)}. "
      f"{100 * dec['sale_labels_called_arms_length']:.0f}% of the genuine sales are kept as arm's-length.")
    A(f"- **Decision.** The arm's-length rule's precision is {100 * dec['precision_arms_length']:.1f}% "
      f"({dec['labels_arms_length']['sale']} of {dec['n_arms_length']}), so the primary outcome is all sales by the "
      "fifth anniversary, with arm's-length sales as a check; the hand check fixed the choice before estimation. The "
      "labels come from one reader of the printed records, using general knowledge of the larger firms; small-firm "
      "cases rest on names, addresses and dates alone.\n")
    # ---- which marks
    A("## Atypical registrations are sold less often; leading ones are sold less often only at arm's length\n")
    A("| Most minus least (points) | All sales | Arm's-length | Related party |")
    A("|---|---|---|---|")
    A(f"| Mean | {F['M3|s5_all']['mean']:.2f} | {F['M3|s5_al']['mean']:.2f} | {F['M3|s5_rel']['mean']:.2f} |")
    for t, lb in (("atyp", "Atypicality"), ("lead", "Lead")):
        A(f"| {lb} | " + " | ".join(tb(co("M3", y, t)) for y in ("s5_all", "s5_al", "s5_rel")) + " |")
    A("| First-time applicant | " + " | ".join(tb(co("M6", y, "first")) for y in ("s5_all", "s5_al", "s5_rel")) + " |")
    A("")
    A(f"- **Design.** US geocoded applicants, {m['n']:,} registrations; class x registration-year fixed effects; "
      "controls for description length, the applicant's earlier applications, 44(e) and 66(a) bases and counsel. "
      "The first-time row comes from the model with distance and density (M6). SEs in parentheses, two-way clustered "
      "by applicant and cell.")
    A(f"- **Other controls.** Counsel: {p('M3', y0, 'counsel')}; log(1 + the applicant's earlier applications): "
      f"{p('M3', y0, 'log_owner_n_app')}. Atypical registrations, which pass the Section 8 declaration more often in "
      f"Paper B's model ({pbr['atyp']:+.2f}), are sold less often; leading registrations, which pass less often "
      f"({pbr['lead']:+.2f}), are not sold more often.")
    A(f"- **Sold at any time by 2024.** Lead {p('M3', 'se_all', 'lead')}; atypicality {p('M3', 'se_all', 'atyp')}.\n")
    # ---- center gradient
    A("## Selling near the leading location exceeds selling 200+ miles away only before filing controls are held\n")
    A("| Within 10 miles, against 200+ (points) | All sales | Arm's-length | Related party |")
    A("|---|---|---|---|")
    for lb, mdl in seq:
        A(f"| {lb} | " + " | ".join(tb(co(mdl, y, "ch_0_10")) for y in ("s5_all", "s5_al", "s5_rel")) + " |")
    A("")
    rb_ = {x["band"]: x for x in m["raw_by_band"]}
    A(f"- **Raw rates.** {rb_['0-10']['s5_all']:.2f}% within 10 miles, {rb_['10-25']['s5_all']:.2f}% at 10-25, "
      f"{rb_['25-50']['s5_all']:.2f}% at 25-50, {rb_['50-100']['s5_all']:.2f}% at 50-100, "
      f"{rb_['100-200']['s5_all']:.2f}% at 100-200 and {rb_['200+']['s5_all']:.2f}% beyond 200 miles.")
    A(f"- **Density.** With density held, same-class density goes with more selling, {p('M1', y0, 'log_dens_cls')} "
      f"per log point of other applicants' same-class registrations from the cell, and all-class density with less, "
      f"{p('M1', y0, 'log_dens_all')}.")
    A(f"- **100-200 miles.** Registrations 100-200 miles away are sold {p('M1', y0, 'ch_100_200')} more often. "
      f"Applicants filing from Delaware, often holding companies, are {e['de_share_of_frame_us']:.1f}% of US "
      f"registrations but {e['de_share_of_100_200_band']:.1f}% of that band, since Wilmington lies 100-200 miles from "
      f"New York, the leading cell of most classes; {e['sold5_rate_de']:.1f}% of their registrations are sold. Without "
      f"them the 100-200 difference is {pp(e['M1_not_de']['coef']['ch_100_200'])} and the 0-10 difference "
      f"{pp(e['M1_not_de']['coef']['ch_0_10'])} (exploratory).")
    A(f"- **Applicant-clustered SE.** For the 0-10 band with density, {co('M1', y0, 'ch_0_10')['se_owner']:.2f} "
      f"against {co('M1', y0, 'ch_0_10')['se_2way_gcell']:.2f} two-way. The band holds {rb_['0-10']['n']:,} "
      "registrations.\n")
    # ---- centralization
    A("## The near-center difference does not rise with centralization\n")
    A(f"- **Continuous.** Within 25 miles x centralization: {p('M2', y0, 'near25:cent')} per 10 points; "
      f"arm's-length {p('M2', 's5_al', 'near25:cent')}; related party {p('M2', 's5_rel', 'near25:cent')}. At mean "
      f"centralization, {100 * m['meta']['cent50_mean']:.1f}% of a class's registrations within 50 miles of its leading "
      f"cell, the near-center difference is {p('M2', y0, 'near25')}.")
    A(f"- **Terciles of class-periods.** Least centralized, {100 * tc[0]['lo']:.1f}-{100 * tc[0]['hi']:.1f}%: "
      f"{plc('M2t', y0, 'T1')}. Middle, {100 * tc[1]['lo']:.1f}-{100 * tc[1]['hi']:.1f}%: {plc('M2t', y0, 'T2')}. "
      f"Most, {100 * tc[2]['lo']:.1f}% and up: {plc('M2t', y0, 'T3')}. Most minus least: "
      f"{plc('M2t', y0, 'T3_minus_T1')}.")
    A(f"- **Checks.** With the leading cell's own share as the measure: {p('M2_lead', y0, 'near25:centl')} per 10 "
      f"points; without density: {p('M2_nodens', y0, 'near25:cent')}.")
    pl_ = {k: place([x for x in cp if x["minc"] == k]) for k in {x["minc"] for x in cp}}
    top = "; ".join(f"{x['minc']:03d}, {100 * x['cent50']:.1f}%, {pl_[x['minc']]}" for x in cent[:6])
    bot = "; ".join(f"{x['minc']:03d}, {100 * x['cent50']:.1f}%, {pl_[x['minc']]}" for x in cent[-6:])
    A(f"- **Class values**, the share of US registrations of 1995-2019 filings within 50 miles of the period's "
      f"leading cell, with the most frequent leading location. Most centralized: {top}. Least: {bot}. New York is the "
      f"leading cell in {nyc} of the 225 class-periods; every class's value is in the JSON.\n")
    # ---- first-time and lead
    A("## First-time applicants are sold less often everywhere, and lead and atypicality do not change the near-center "
      "difference\n")
    A(f"- **First-time x near-center:** {p('M6', y0, 'first:near25')}; arm's-length {p('M6', 's5_al', 'first:near25')}.")
    A(f"- **Lead x near-center:** {p('M5', y0, 'near25:lead')}; arm's-length {p('M5', 's5_al', 'near25:lead')}. "
      f"Atypicality x near-center, exploratory: {p('M5', y0, 'near25:atyp')}.")
    A(f"- **Lead x near-center x centralization, exploratory:** {p('M5x', y0, 'near25:lead:cent')}.\n")
    # ---- after the sale
    A("## Sold registrations pass the Section 8 declaration about as often as unsold ones; arm's-length buyers keep "
      "lagging marks less often\n")
    A(f"- **Raw.** {s8['pass_sold5']:.1f}% of registrations sold before the fifth anniversary pass, against "
      f"{s8['pass_unsold']:.1f}% of unsold ones; {s8['pass_sold5_al']:.1f}% after arm's-length sales and "
      f"{s8['pass_sold5_rel']:.1f}% after related-party transfers.")
    lt, at = s8["fe_lead_terciles_split"], s8["fe_atyp_terciles_split"]
    A("- **Same class and year, by lead tercile** from least to most leading, points (SE). Arm's-length: "
      + ", ".join(tb(lt[f"sal:lead{i}"], "se_owner") for i in (1, 2, 3)) + ". Related party: "
      + ", ".join(tb(lt[f"srel:lead{i}"], "se_owner") for i in (1, 2, 3)) + ".")
    A("- **By atypicality tercile.** Arm's-length: " + ", ".join(tb(at[f"sal:atyp{i}"], "se_owner") for i in (1, 2, 3))
      + ". Related party: " + ", ".join(tb(at[f"srel:atyp{i}"], "se_owner") for i in (1, 2, 3)) + ".")
    A("- **The comparisons are descriptive.** A mark sold before the fifth anniversary was alive when sold, while "
      "the unsold group includes marks already abandoned; the comparison does not estimate what selling does to a "
      "mark's survival. SEs are clustered by applicant.\n")
    # ---- F7
    A("## Buyers sit nearer the leading location than random registrants only when the seller is within 200 miles "
      "of it\n")
    A(f"- **All arm's-length sales to geocoded US buyers, {f7['n_with_us_buyer_geocoded']:,}.** Buyer closer to the "
      f"leading cell than the seller: {f7['closer']['b']:.1f}%, against {f7['F']['b']:.1f}% for a random registrant of "
      f"the class-period, a difference of {f2(f7['y']['b'])} points (SE {f7['y']['se_2way']:.2f}); weighting "
      f"registrants by their registrations, {f2(f7['yw']['b'])} (SE {f7['yw']['se_2way']:.2f}). Buyer within 25 miles "
      f"of the leading cell: {f7['near_b']['b']:.1f}%, against {f7['near_p']['b']:.1f}%, a difference of "
      f"{f2(f7['near_minus_placebo']['b'])} (SE {f7['near_minus_placebo']['se_2way']:.2f}).")
    for lb, k in (("Sellers within 25 miles", "seller_0_25"), ("Sellers 25-200 miles away", "seller_25_200"),
                  ("Sellers 200+ miles away", "seller_200_up")):
        v = sb[k]
        A(f"- **{lb}, {v['n']:,} sales.** Buyer closer: {v['closer']:.1f}% against {v['placebo_closer']:.1f}%, "
          f"{f2(v['y']['b'])} points (SE {v['y']['se_2way']:.2f}). Buyer within 25 miles of the leading cell: "
          f"{v['near_b']:.1f}% against {v['near_p']:.1f}%.")
    A(f"- **Buyers are often local.** The median buyer is {bsd['median_miles']:.0f} miles from the seller, and "
      f"{bsd['within_50']:.1f}% are within 50 miles; for sellers within 25 miles of the leading cell, "
      f"{bsd['seller_0_25']['within_50']:.1f}%. The placebo draws registrants from the whole class-period, so a seller "
      "near the center that sells to a neighbor counts as a move toward the center. For sellers 200+ miles away, "
      "whose neighbors are also far from it, buyers are closer to the leading cell than the seller about as often as "
      "random registrants and are less often within 25 miles of it.")
    A(f"- **Sold at any time by 2024:** {f2(f7['sold_ever_check']['y']['b'])} points (SE "
      f"{f7['sold_ever_check']['y']['se_2way']:.2f}). SEs are two-way clustered by seller and buyer.\n")
    # ---- owner checks
    A(f"## First-time applicants that current-owner names call experienced are "
      f"{ft['first_time_classified_experienced']:.1f}% of first-time registrations\n")
    A(f"- **Debut flags for Papers A and B.** {ft['first_time_share_of_frame']:.1f}% of frame registrations are the "
      f"applicant's first application. Current-owner names classify {ft['first_time_classified_experienced']:.1f}% of "
      f"them as filed by an owner with earlier filings and {ft['first_time_classified_25plus']:.2f}% as filed by an "
      f"owner with 25 or more. {ft['mis_cur_out']:.1f}% of the misclassified have a current owner outside the "
      f"applicant's component, and {ft['mis_sold_ever']:.1f}% a recorded sale. In the other direction, "
      f"{ft['current_debut_applicant_experienced']:.1f}% of current-owner debuts come from applicants with earlier "
      "applications.")
    A(f"- **Their lead and atypicality.** Within class x registration year, the misclassified first-time "
      f"registrations differ from other first-time registrations by {f2(100 * ft['within_cell_lead']['b'])} percentile "
      f"points on lead (SE {100 * ft['within_cell_lead']['se_owner']:.2f}) and {f2(100 * ft['within_cell_atyp']['b'])} "
      f"on atypicality (SE {100 * ft['within_cell_atyp']['se_owner']:.2f}).\n")
    A("## The 25+ owner survival penalty near the leading location is in self-filed marks, not purchased ones\n")
    A(f"- **Reproduction.** The figure is in `review_froth.json` (survival_by_owner_history), not `review_geo.json`: "
      f"{pub['ch_0_10'][0]:+.3f} points (SE {pub['ch_0_10'][1]:.3f}, {pub['_n']:,} registrations) within 10 miles "
      f"for owners with 25+ earlier filings. `review_geo.py`'s sample with `review_froth.py`'s leading cells and "
      f"controls (bands, design controls, counsel) gives {rep['ch_0_10'][0]:+.3f} (SE {rep['ch_0_10'][1]:.3f}, "
      f"{rep['_n']:,}). The 0.004 gap is consistent with an unordered tie-break between leading cells with equal "
      "counts.")
    A(f"- **Applicant-based counts.** Owners with 25+ earlier applications as applicants: "
      f"{f2(re_['applicant_25plus_same_controls']['ch_0_10'][0])} points (SE "
      f"{re_['applicant_25plus_same_controls']['ch_0_10'][1]:.2f}) with the same controls and "
      f"{f2(re_['applicant_25plus_applicant_controls']['ch_0_10'][0])} (SE "
      f"{re_['applicant_25plus_applicant_controls']['ch_0_10'][1]:.2f}) with the applicant's filing count and "
      f"applicant clusters. First-time applicants: {f2(re_['applicant_first_applicant_controls']['ch_0_10'][0])} "
      f"(SE {re_['applicant_first_applicant_controls']['ch_0_10'][1]:.2f}).")
    A(f"- **Self-filed against purchased.** {re_['share_current_25plus_purchased']:.1f}% of the current-owner 25+ "
      f"registrations were filed by another applicant. Self-filed: {f2(re_['current_25plus_self_filed']['ch_0_10'][0])} "
      f"points (SE {re_['current_25plus_self_filed']['ch_0_10'][1]:.2f}); raw survival "
      f"{re_['current_25plus_self_filed']['_raw_0_10']:.1f}% within 10 miles against "
      f"{re_['current_25plus_self_filed']['_raw_200_up']:.1f}% beyond 200. Purchased: "
      f"{f2(re_['current_25plus_purchased']['ch_0_10'][0])} (SE {re_['current_25plus_purchased']['ch_0_10'][1]:.2f}); "
      f"raw {re_['current_25plus_purchased']['_raw_0_10']:.1f}% and {re_['current_25plus_purchased']['_raw_200_up']:.1f}%. "
      "The penalty is not buyer pruning. For a purchased mark the distance is the seller's, since the geocode is the "
      "applicant's address.\n")
    # ---- family
    A("## Only the buyer-location shift holds in both halves after Holm\n")
    A("| Test | Estimate (SE) | p | Holm p | 2002-10 | 2011-18 | Hash A | Hash B | Holds |")
    A("|---|---|---|---|---|---|---|---|---|")
    for k in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        v = fam[k]
        hv = v["halves"]
        A(f"| {k} {v['label']} | {f2(v['b'])} ({v['se_2way']:.2f}) | {v['p_2way']:.3f} | {v['p_holm']:.3f} | "
          + " | ".join(f"{f2(hv[h]['b'])} ({hv[h]['se_2way_gcell']:.2f})" for h in ("reg0", "reg1", "hash0", "hash1"))
          + f" | {'yes' if v['holds_both_splits'] else 'no'} |")
    A("")
    A("- **Rule.** Two-sided p-values from the two-way clustered SEs; Holm across F1-F7 in the full sample and within "
      "each half. A test holds when its Holm-adjusted p is below 0.05 in the full sample and in both halves of both "
      "splits, with the full-sample sign. F1-F6 use the primary outcome, all sales; F7 uses arm's-length sales.")
    held = [k for k in fam if fam[k]["holds_both_splits"]]
    full = [k for k in fam if fam[k]["holds_full"]]
    f4 = fam["F4"]["halves"]
    A(f"- **Result.** Significant after Holm in the full sample: {', '.join(full) if full else 'none'}. Holding in "
      f"both splits: {', '.join(held) if held else 'none'}. Atypicality (F4) keeps its sign in all four halves, but its "
      f"Holm-adjusted p is {f4['reg1']['p_holm']:.3f} in 2011-18 registrations and {f4['hash0']['p_holm']:.3f} in "
      "hash half A. With applicant-clustered SEs, significant after Holm in the full sample: "
      + ", ".join(k for k in fam if fam[k]["p_holm_owner"] < 0.05) + ".\n")
    # ---- literature
    A("## One study uses trademark data on what acquirers do with product lines; none found models which "
      "registrations are sold\n")
    A(f"- {r['literature']['summary']}")
    for x in r["literature"]["findings"][:3]:
        A(f"- **{x['cite']}**, doi:{x['doi']}. {x['finding']} Status: {x['status']}.")
    A("")
    # ---- definitions
    A("## Sample, rule and model\n")
    A("- **Owners.** The applicant as filed (party type 10, otherwise the lowest party type), normalized as in the "
      "frame and linked through recorded name changes (`review_longrun.py`). The frame's owner key is the current "
      "owner, which for a sold mark is the buyer.")
    A("- **Sale.** A full assignment or merger record (not 'undivided'), recorded after filing, by an assignor whose "
      "normalized name equals the applicant's, to a non-individual assignee with a different name and first word, "
      "outside the applicant's name-change component, not distressed; dated by the assignor's execution date. Sold "
      "by the fifth anniversary: dated no later than registration plus five years, before the Section 8 window "
      "opens.")
    A("- **Location.** The applicant's ZIP centroid. The class's leading cell is the 0.25-degree cell with the most "
      "US registrations of the class among 1995-2019 filings in the five-year filing period. Bands 0-10, 10-25, "
      "25-50, 50-100 and 100-200 miles against 200+. Density counts other applicants' registrations from the cell in "
      "the period, all classes and the same class.")
    A("- **Model.** Linear probability, outcomes 0/100, class x registration-year fixed effects, controls for "
      "description length, log(1 + the applicant's earlier applications), 44(e) and 66(a) bases and counsel. SEs "
      f"two-way clustered by applicant and cell ({F['M1|' + y0]['clusters']['owner']:,} applicants, "
      f"{F['M1|' + y0]['clusters']['gcell']:,} cells); applicant-only SEs are in the JSON.\n")
    A("## Caveats\n")
    A("- **What recorded assignments capture.** A stock acquisition leaves the marks with the acquired company until "
      "the buyer consolidates them, so the measure catches brand sales and later consolidation, with lags, and misses "
      "acquisitions whose marks are never reassigned. Consolidations inside a group that bought the applicant before "
      "the mark was filed also pass the rule; with other affiliate transfers they make up most of the false "
      "positives in the hand check.")
    A(f"- **Precision.** {100 * dec['precision_all_sales']:.0f}% of flagged sales are sales to unrelated buyers. "
      "Coefficients on all sales mix sales with affiliate transfers; the arm's-length and related-party columns "
      "separate the two only in part.")
    A("- **Location is chosen.** The bands compare applicants that chose different places; they do not estimate the "
      "effect of locating near the center.")
    A("- **Name-based identity.** Shared names merge applicants, and unrecorded name changes split them.")
    A("- **Record end.** Sales recorded after 2024-01-31 are missing, which lowers the rates of the latest "
      "registration years.")
    A("- **The placebo.** Random class-period registrants ignore the tendency of buyers to be near sellers, which "
      "raises F7 for sellers near the center.")
    MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[report] written {MD}")


def write_tex(r: dict) -> None:
    dec, m, a, fam = r["decision"], r["models"], r["after_sale"], r["family"]
    F = m["full"]

    def cell(c: dict | None, se: str = "se_2way_gcell") -> str:
        if c is None:
            return ""
        v = 0.0 if abs(c["b"]) < 0.005 else c["b"]
        return (f"${v:+.2f}$" if v else "$0.00$") + f" ({c[se]:.2f})"

    def row(lab, getter):
        return f"{lab} & " + " & ".join(getter(y) for y in ("s5_all", "s5_al", "s5_rel")) + r" \\"

    co = lambda mdl, y, t: F[f"{mdl}|{y}"]["coef"].get(t)  # noqa: E731
    lcm = lambda mdl, y, t: F[f"{mdl}|{y}"]["lincomb"][t]  # noqa: E731
    L = [r"\begin{center}\small\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lrrr}", r"\toprule",
         r"Sold by the fifth anniversary (points) & All sales & Arm's-length & Related party \\", r"\midrule",
         f"Mean & {F['M1|s5_all']['mean']:.2f} & {F['M1|s5_al']['mean']:.2f} & {F['M1|s5_rel']['mean']:.2f}" + r" \\",
         row("Atypicality, most minus least", lambda y: cell(co("M3", y, "atyp"))),
         row("Lead, most minus least", lambda y: cell(co("M3", y, "lead"))),
         row("First-time applicant", lambda y: cell(co("M6", y, "first"))),
         r"\addlinespace", r"\multicolumn{4}{l}{Within 10 miles of the leading cell, against 200+ miles} \\",
         row(r"\quad fixed effects only", lambda y: cell(co("M1a", y, "ch_0_10"))),
         row(r"\quad plus filing controls", lambda y: cell(co("M1b", y, "ch_0_10"))),
         row(r"\quad plus local density", lambda y: cell(co("M1", y, "ch_0_10"))),
         row(r"\quad plus national-center bands", lambda y: cell(co("M1d", y, "ch_0_10"))),
         r"\addlinespace", r"\multicolumn{4}{l}{Within 25 miles of the leading cell} \\",
         row(r"\quad $\times$ centralization (per 10 points)", lambda y: cell(co("M2", y, "near25:cent"))),
         row(r"\quad least centralized tercile", lambda y: cell(lcm("M2t", y, "T1"))),
         row(r"\quad middle tercile", lambda y: cell(lcm("M2t", y, "T2"))),
         row(r"\quad most centralized tercile", lambda y: cell(lcm("M2t", y, "T3"))),
         row(r"\quad $\times$ lead", lambda y: cell(co("M5", y, "near25:lead"))),
         row(r"\quad $\times$ first-time applicant", lambda y: cell(co("M6", y, "first:near25"))),
         r"\bottomrule", r"\end{tabular}", "", r"\medskip", r"\begin{tabular}{lrrrr}", r"\toprule",
         r"Section 8 pass, sold against unsold (points) & All & Least leading & Middle & Most leading \\",
         r"\midrule"]
    s8 = a["section8"]
    ls, la = s8["fe_lead_terciles_all"], s8["fe_lead_terciles_split"]
    so = lambda c: cell(c, "se_owner")  # noqa: E731
    L += [f"All sales & {so(s8['fe_all']['s'])} & " + " & ".join(so(ls[f's:lead{i}']) for i in (1, 2, 3)) + r" \\",
          f"Arm's-length & {so(s8['fe_split']['sal'])} & " + " & ".join(so(la[f'sal:lead{i}']) for i in (1, 2, 3))
          + r" \\",
          f"Related party & {so(s8['fe_split']['srel'])} & " + " & ".join(so(la[f'srel:lead{i}']) for i in (1, 2, 3))
          + r" \\", r"\bottomrule", r"\end{tabular}", "", r"\medskip", r"\begin{tabular}{lrrr}", r"\toprule",
          r"Arm's-length sales to US buyers (\%) & Buyers & Random registrants & Difference \\", r"\midrule"]
    f7 = a["f7"]
    dd = lambda v: (f"${v['b']:+.2f}$ ({v['se_2way']:.2f})")  # noqa: E731
    L += [f"Buyer closer to the leading cell than the seller & {f7['closer']['b']:.1f} & {f7['F']['b']:.1f} & "
          f"{dd(f7['y'])}" + r" \\",
          f"Buyer within 25 miles of the leading cell & {f7['near_b']['b']:.1f} & {f7['near_p']['b']:.1f} & "
          f"{dd(f7['near_minus_placebo'])}" + r" \\"]
    for lab, k in ((r"\quad closer, sellers within 25 miles", "seller_0_25"),
                   (r"\quad closer, sellers 25--200 miles", "seller_25_200"),
                   (r"\quad closer, sellers 200+ miles", "seller_200_up")):
        v = f7["by_seller_band"][k]
        L.append(f"{lab} & {v['closer']:.1f} & {v['placebo_closer']:.1f} & {dd(v['y'])}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}", "", r"\medskip", r"{\footnotesize\setlength{\tabcolsep}{3pt}",
          r"\begin{tabular}{lrrrrrr}", r"\toprule",
          r"Test & Estimate & Holm $p$ & 2002--10 & 2011--18 & Hash A & Hash B \\", r"\midrule"]
    names = {"F1": "F1 0--10 miles, density held", "F2": r"F2 near $\times$ centralization", "F3": "F3 lead",
             "F4": "F4 atypicality", "F5": r"F5 lead $\times$ near", "F6": r"F6 first-time $\times$ near",
             "F7": "F7 buyer closer, vs placebo"}
    for k in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        v = fam[k]
        hv = v["halves"]
        c = lambda b_, s_: (f"${b_:+.2f}$ ({s_:.2f})")  # noqa: E731
        L.append(f"{names[k]} & {c(v['b'], v['se_2way'])} & {v['p_holm']:.3f} & "
                 + " & ".join(c(hv[h]["b"], hv[h]["se_2way_gcell"]) for h in ("reg0", "reg1", "hash0", "hash1")) + r" \\")
    n = m["n"]
    L += [r"\bottomrule", r"\end{tabular}}",
          r"\par\footnotesize Registrations issued 2002--2018 whose applicant (as filed, linked through recorded name "
          f"changes) has a US ZIP geocode ({n:,}). Sold: a full assignment or merger by the applicant to a "
          r"non-individual company outside its name-change component, recorded after filing and by January 2024, not "
          r"distressed, executed by the fifth anniversary of registration (0/100). Related party: the buyer shares the "
          r"seller's postcode or a distinctive name token, or has an IP-holding name; arm's-length: the rest. In a "
          r"hand check "
          f"of 150 sales, {100 * dec['precision_all_sales']:.0f}\\% are sales to unrelated buyers, and "
          f"{100 * dec['precision_arms_length']:.0f}\\% of those called arm's-length (below the 80\\% bar), so all "
          r"sales are the primary outcome. Upper panel: linear probability, class $\times$ registration-year fixed "
          r"effects, controls for description length, log(1 + the applicant's earlier applications), 44(e), 66(a) "
          r"and counsel; density: other applicants' all-class and same-class registrations from the 0.25-degree cell "
          r"in the five-year filing period; leading cell: the most US registrations of the class in the period; "
          r"centralization: the class's share of US registrations within 50 miles of it; SEs two-way clustered by "
          r"applicant and cell. Second panel: Section 8 pass, descriptive (sold marks were alive when sold); lead "
          r"terciles within class $\times$ year; applicant-clustered SEs. Third panel: random registrants are "
          r"applicant $\times$ cell pairs of the class-period; SEs two-way clustered by seller and buyer. Lower "
          r"panel: Holm across F1--F7 (F1--F6 all sales, F7 arm's-length); halves by registration year and by "
          r"applicant hash.",
          r"\end{center}"]
    TEX.write_text("\n".join(L) + "\n", encoding="utf-8")
    log(f"[report] written {TEX}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True)
    a = ap.parse_args()
    {"prior": stage_prior, "transfers": stage_transfers, "geo": stage_geo, "buyers": stage_buyers,
     "sample": stage_sample, "precision": stage_precision, "frame": stage_frame, "base": stage_base,
     "fit": stage_fit, "after": stage_after, "checks": stage_checks, "lit": stage_lit,
     "extra": stage_extra, "report": stage_report}[a.step]()
    log(f"[done] {a.step}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
