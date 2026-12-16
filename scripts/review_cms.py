"""Industry appropriability from the Carnegie Mellon Survey and the value of unusual and early offerings.

Replaces the owner-level proxies in Paper B's Teece tests (the owner holds patents; the
filing went through counsel) with industry appropriability conditions from Cohen, Nelson
and Walsh (2000), NBER Working Paper 7552, Tables 1-2: the mean percentage of product
(process) innovations for which secrecy, patents, other legal means, lead time,
complementary sales/service and complementary manufacturing are effective, by industry
(ISIC Rev. 3). CMS industries are mapped to the Nice goods classes 001-034; the service
classes 035-045 have no CMS counterpart and are excluded.

Inputs
  data/external/cms_appropriability.csv   CMS Tables 1 (product) and 2 (process), transcribed
  data/external/cms_w7552.pdf              the NBER PDF (transcription checked against its text layer)
  paper/results/bls_concordance.csv        NAICS code(s) per Nice class (bls_concordance.py)
  data/processed/review_frame.parquet      review_checks.py cache: surv, atypicality, lead, design controls
  data/processed/battery_frame.parquet     the factors of the draft's Table 2 (owner patents, counsel, ...)
  data/processed/theme_mix_theta.parquet   50-theme mix per registration (class-009 weights and rows)
  data/processed/tm_class{CLS}.parquet     owner names, filing and registration dates; class-035 text
  paper/results/paperB_models.json, review_checks.json   published estimates to reproduce
Outputs
  data/external/nice_to_cms.csv            crosswalk: weights, ISIC, NAICS, rationale, confidence, class values
  paper/results/review_cms.json            every number reported in review_cms.md
  paper/split/B_teece/tab_review_cms.tex   table fragment
  data/processed/review_cms_*.parquet      caches (class theme means, class-009 theme shares, class
                                           values, owner types, analysis frame)

Specification
  Outcome surv = 100 * (1 - failed1): passing the five-year Section 8 declaration, in points.
  Linear probability model with class x registration-year fixed effects. Atypicality (A, mean of
  KL(past) and KL(future)) and lead (L, z) are centered percentiles within class x registration
  year, so a coefficient is a top-minus-bottom difference. Every model has A, L, A x L and the
  design controls log_len, log_owner_n, basis_44e, basis_66a. A CMS measure m is the weighted mean
  of the CMS industries mapped to the class (product innovations, Table 1), standardized across the
  34 goods classes (each class once); it enters as m x A and m x L (its main effect is absorbed by
  the fixed effects), so a coefficient is the change in the atypicality or lead effect, in points,
  per SD of m across classes. Sample: registrations 2002-2018 in goods classes 001-034.
  Inference: SEs clustered by class; p-values from the wild cluster restricted bootstrap (Webb
  six-point weights, 999 draws, null imposed; Cameron, Gelbach and Miller 2008; Webb 2023), computed
  from per-class cross-products of the within-cell demeaned design (Roodman et al. 2019). Owner-
  clustered SEs (the paper's convention) are reported beside them.
  Complementary assets: owner type E, 0/1 and uncentered: E_reg = the owner held a registration in
  any class issued before the application's filing date; E_035 = the owner held a class-035
  registration for retail, wholesale or distribution services issued before the filing date. The
  model adds E, E x A, E x L, CA x A, CA x L, CA x E, CA x E x A, CA x E x L, so CA x L is the change in
  the lead effect for new owners and CA x E x L the difference for established owners.

Steps (python scripts/review_cms.py <step>, or several joined by '+'; each caches its output; run in
this order; peak working set measured on 2026-10-31 in brackets; run the heavy ones through the shared
memory wrapper)
  crosswalk  transcription checks, class theme mass, crosswalk, class values              [0.6 GB, 10 s]
  owners     owner registration history -> E_reg, E_035 for every registration              [2.8 GB, 30 s]
  frame      analysis frame: review_frame + draft factors + owner types + class-009 shares   [4.2 GB in the run
             that built the cache; the factor block has since been made lazy and review_frame is read after
             it (same output on a 200,000-row check), not yet rerun at full scale]
  reproduce  draft Table 2 columns 1 and 3, owner patents and counsel alone, full sample    [2.7 GB, 15 s]
  cms        CMS interaction models, owner-patent comparison, sensitivity variants          [2.7 GB, 1.5 min]
  perclass   per-class atypicality and lead effects; precision-weighted cross-class regressions [0.6 GB]
  table      prediction verdicts, derived numbers and the LaTeX fragment from review_cms.json [light]
"""
from __future__ import annotations

import csv
import gc
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import combined_model as cm  # noqa: E402
import teece_common as tc  # noqa: E402

PROC, RES = cm.PROC, cm.RES
EXT = REPO / "data" / "external"
CMS_CSV = EXT / "cms_appropriability.csv"
CMS_PDF = EXT / "cms_w7552.pdf"
XWALK_CSV = EXT / "nice_to_cms.csv"
BLS_CSV = RES / "bls_concordance.csv"
OUT = RES / "review_cms.json"
TEX = REPO / "paper" / "split" / "B_teece" / "tab_review_cms.tex"
C_THEMES = PROC / "review_cms_class_themes.parquet"
C_009 = PROC / "review_cms_class009_themes.parquet"
C_VALS = PROC / "review_cms_class_values.parquet"
C_OWNER = PROC / "review_cms_owner.parquet"
C_FRAME = PROC / "review_cms_frame.parquet"

DESIGN = ["log_len", "log_owner_n", "basis_44e", "basis_66a"]
MEAS = ["patents", "lead_time", "comp_sales_service", "comp_mfg", "secrecy", "other_legal"]
TEECE4 = MEAS[:4]
SHORT = {"patents": "pat", "lead_time": "lt", "comp_sales_service": "cs", "comp_mfg": "cmf",
         "secrecy": "sec", "other_legal": "leg"}
LABEL = {"patents": "Patents", "lead_time": "Lead time", "comp_sales_service": "Complementary sales/service",
         "comp_mfg": "Complementary manufacturing", "secrecy": "Secrecy", "other_legal": "Other legal"}
GOODS = [f"{i:03d}" for i in range(1, 35)]
ELEC = ["3010", "3100", "3210", "3211", "3220", "3230", "3312", "3314"]   # class-009 hardware
TH_HW, TH_MEDIA, TH_SW = (0, 1, 13), (18,), (5, 9)   # electronic apparatus, accessories, scientific; media; software
HW_MIN = 0.5            # class-009 hardware rows: hardware themes hold at least half of the theme mass
B_DRAWS = 999
SEED = 20261031
WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
RETAIL = (r"retail|wholesale|distributorship|store services|on-?line store|mail[- ]order|"
          r"catalog(ue)? (ordering|sales|services)|department store|import(ing)? and export(ing)? agenc")

# --------------------------------------------------------------------------- crosswalk
# class: (content, ISIC Rev. 3, CMS weights, confidence, rationale). Class 009's weights come
# from the class's theme mass (crosswalk step): media themes -> 2200, hardware themes -> ELEC.
XW = {
    "001": ("Industrial, agricultural and photographic chemicals; unprocessed resins; adhesives",
            "2411, 2412, 2413, 2429", {"2411": .5, "2413": .2, "2429": .2, "2400": .1}, "medium",
            "Basic chemicals (ISIC 2411; NAICS 3251) with plastics in primary forms (2413) and adhesives and "
            "other chemical products (2429); fertilizers (2412) fall in CMS Chemicals nec."),
    "002": ("Paints, varnishes, colorants, printing inks", "2422", {"2400": 1.0}, "medium",
            "Paints, varnishes and inks (ISIC 2422; NAICS 325510) have no CMS industry of their own and fall in "
            "the residual Chemicals nec."),
    "003": ("Cosmetics, toiletries, cleaning preparations, essential oils", "2424, 2429",
            {"2400": .85, "2429": .15}, "medium",
            "Soaps, cleaners and toilet preparations (ISIC 2424; NAICS 3256) fall in Chemicals nec; essential "
            "oils (2429) in Miscellaneous Chemicals."),
    "004": ("Industrial oils, lubricants, fuels, candles", "2320, 3699", {"2320": .6, "3600": .4}, "medium",
            "Lubricants and fuels (ISIC 2320; NAICS 324191) and candles (3699); weights from the class's theme "
            "mass (lubricant, energy and oil themes 0.32, candle theme 0.20)."),
    "005": ("Pharmaceuticals, medical preparations, supplements", "2423", {"2423": 1.0}, "high",
            "Pharmaceutical preparations, medicinal chemicals and botanical products (ISIC 2423; NAICS 325412, "
            "325411); dietary supplements are about a third of the theme mass."),
    "006": ("Common metals, metal building materials, hardware, containers", "2710, 2720, 28",
            {"2800": .7, "2700": .15, "2710": .15}, "medium",
            "Metal hardware, fittings and containers (ISIC 28; NAICS 3325) with common metals and alloys "
            "(2710, 2720)."),
    "007": ("Machines, machine tools, motors and engines, power tools", "291, 292, 2922",
            {"2910": .45, "2920": .3, "2922": .25}, "medium",
            "Engines, pumps and transmission parts (ISIC 291; NAICS 3339), agricultural and other special "
            "machinery (292), machine and power tools (2922); domestic appliances (2930) have no CMS industry."),
    "008": ("Hand tools, cutlery, razors", "2893", {"2800": 1.0}, "high",
            "Cutlery, hand tools and general hardware (ISIC 2893; NAICS 332216) are fabricated metal products."),
    "009": ("Scientific and electronic apparatus, recorded and downloadable media, software", "22, 30-33, 7221",
            None, "low",
            "Weights from the class's theme mass: recorded media (0.24; ISIC 22, publishing and reproduction of "
            "recorded media) to Printing/Publishing, electronic apparatus, accessories and scientific apparatus "
            "(0.17; ISIC 30-33) to eight electronics and instrument industries equally; software (0.26; ISIC 7221) "
            "has no CMS industry and is left out of the weights."),
    "010": ("Medical, surgical and dental apparatus", "3311", {"3311": 1.0}, "high",
            "Medical and surgical equipment (ISIC 3311; NAICS 339112)."),
    "011": ("Lighting, heating, cooling, cooking, water-supply and sanitary apparatus", "2919, 2930, 3150, 2691",
            {"2910": .55, "3100": .35, "2600": .1}, "medium",
            "Heating, cooling and water apparatus (ISIC 2919, 2930; NAICS 333415; theme mass 0.33) to General "
            "Purpose Machinery, lighting (3150; theme mass 0.24) to Electrical Equipment, ceramic sanitary ware "
            "(2691) to Mineral Products."),
    "012": ("Vehicles and parts", "3410, 3430, 3530, 2511", {"3410": .35, "3430": .45, "3530": .1, "2500": .1},
            "medium",
            "Motor vehicles (ISIC 3410; NAICS 336110) and parts and accessories (3430; vehicle-parts theme 0.44), "
            "aircraft and boats (3530), tires (2511)."),
    "013": ("Firearms, ammunition, explosives, fireworks", "2927, 2429", {"2920": .75, "2429": .25}, "low",
            "Weapons and ammunition (ISIC 2927; NAICS 332994) sit in CMS Special Purpose Machinery nec and "
            "explosives and fireworks (2429) in Miscellaneous Chemicals; neither industry centres on them."),
    "014": ("Jewelry, precious metals, watches", "3691, 3330, 2720", {"3600": .8, "3312": .1, "2700": .1},
            "medium",
            "Jewelry (ISIC 3691; NAICS 339910) in Other Manufacturing; watches (3330, no CMS industry) to "
            "Precision Instruments; precious metals (2720) to Metal nec."),
    "015": ("Musical instruments", "3692", {"3600": 1.0}, "high",
            "Musical instruments (ISIC 3692; NAICS 339992) are part of CMS Other Manufacturing (ISIC 36)."),
    "016": ("Paper goods, printed matter, stationery", "21, 22", {"2200": .6, "2100": .4}, "medium",
            "Printed matter and publications (ISIC 22; NAICS 513130) and paper goods and stationery (ISIC 21; "
            "NAICS 3222)."),
    "017": ("Rubber and plastics, semi-finished; insulation; hoses", "25", {"2500": 1.0}, "high",
            "Rubber and plastic products (ISIC 25; NAICS 326)."),
    "018": ("Leather goods, luggage, bags, umbrellas, pet articles", "1912, 3699", {"1700": .7, "3600": .3},
            "low",
            "Luggage, handbags and saddlery (ISIC 1912; NAICS 316) have no CMS industry; Textiles is the nearest "
            "soft-goods industry, umbrellas and pet articles (3699) Other Manufacturing."),
    "019": ("Non-metallic building materials", "26, 2610, 2694-2695", {"2600": .5, "2695": .3, "2610": .2},
            "medium",
            "Non-metallic mineral products (ISIC 26; NAICS 327): cement and concrete (2694-2695), building glass "
            "(2610); lumber (ISIC 20) has no CMS industry."),
    "020": ("Furniture, mirrors, frames", "3610", {"3600": 1.0}, "high",
            "Furniture (ISIC 3610; NAICS 337) is part of CMS Other Manufacturing (ISIC 36)."),
    "021": ("Household utensils, cookware, glassware, tableware, brushes", "2610, 2691, 2899, 2520, 3699",
            {"2610": .25, "2600": .2, "2800": .25, "2500": .2, "3600": .1}, "low",
            "Glassware (ISIC 2610; NAICS 327212), ceramic tableware (2691; NAICS 327110), metal cookware (2899), "
            "plastic housewares (2520) and brushes (3699): no single industry."),
    "022": ("Ropes, nets, tents, sacks, padding, raw fibres", "1721, 1723", {"1700": 1.0}, "high",
            "Made-up textile articles, cordage and netting (ISIC 1721, 1723; NAICS 3149)."),
    "023": ("Yarns and threads", "1711", {"1700": 1.0}, "high",
            "Spinning of textile fibres (ISIC 1711; NAICS 3131)."),
    "024": ("Textiles, household linens", "1711, 1712, 1721", {"1700": 1.0}, "high",
            "Fabrics and household textiles (ISIC 1711-1721; NAICS 3141, 3133)."),
    "025": ("Clothing, footwear, headwear", "18, 1730, 1920", {"1700": 1.0}, "low",
            "Apparel (ISIC 18; NAICS 315) and footwear (1920) have no CMS industry; Textiles (ISIC 17, which "
            "includes knitted articles, 1730) is the nearest."),
    "026": ("Lace, ribbons, buttons, pins, artificial flowers, hair articles", "1729, 3699, 2899",
            {"3600": .6, "1700": .3, "2800": .1}, "low",
            "Buttons, artificial flowers and hair articles (ISIC 3699; NAICS 339993), lace and ribbons (1729), "
            "pins and needles (2899)."),
    "027": ("Carpets, rugs, mats, floor and wall coverings", "1722, 2520, 2109", {"1700": .8, "2500": .1, "2100": .1},
            "medium",
            "Carpets and rugs (ISIC 1722; NAICS 314110); resilient floor coverings (2520) and wallpaper (2109)."),
    "028": ("Toys, games, sporting goods", "3693, 3694", {"3600": 1.0}, "high",
            "Sports goods, games and toys (ISIC 3693-3694; NAICS 339920) are part of CMS Other Manufacturing."),
    "029": ("Meat, fish, dairy, preserved foods", "151, 152", {"1500": 1.0}, "high",
            "Meat, fish, fruit, vegetable, oil and dairy products (ISIC 151-152; NAICS 3116, 3115)."),
    "030": ("Coffee, bakery, confectionery, staples", "153, 154", {"1500": 1.0}, "high",
            "Grain mill, bakery, sugar, confectionery and other food products (ISIC 153-154; NAICS 3118)."),
    "031": ("Agricultural produce, plants, live animals, animal feed", "01, 1533", {"1500": 1.0}, "low",
            "Pet food, animal feed and malt (ISIC 1533, 1553) map to Food; raw produce, plants and live animals "
            "(ISIC 01; about half of the theme mass) have no CMS industry."),
    "032": ("Beer, soft drinks, waters, juices", "1553, 1554", {"1500": 1.0}, "high",
            "Malt liquors and soft drinks (ISIC 1553-1554; NAICS 3121); CMS Food is ISIC division 15, food "
            "products and beverages."),
    "033": ("Wine and spirits", "1551, 1552", {"1500": 1.0}, "high",
            "Distilling and wines (ISIC 1551-1552; NAICS 312130, 312140)."),
    "034": ("Tobacco, e-cigarettes, smokers' articles", "1600", {"1500": 1.0}, "low",
            "Tobacco products (ISIC 1600; NAICS 3122) have no CMS industry; Food (ISIC 15) is the adjacent "
            "division; e-cigarette devices are electronics."),
}
LOW = [c for c, v in XW.items() if v[3] == "low"]


# --------------------------------------------------------------------------- utilities
def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", file=sys.stderr, flush=True)


def load_res() -> dict:
    return json.loads(OUT.read_text()) if OUT.exists() else {}


def save_res(res: dict):
    RES.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"[save] {OUT}")


def r4(x):
    return None if x is None or (isinstance(x, float) and not math.isfinite(x)) else round(float(x), 4)


def load_cms() -> pl.DataFrame:
    return pl.read_csv(CMS_CSV, schema_overrides={"isic": pl.Utf8, "n": pl.Int64})


def cms_table(d: pl.DataFrame, innovation: str) -> dict:
    x = d.filter((pl.col("innovation") == innovation) & (pl.col("row_type") == "industry"))
    return {r["isic"]: {**{m: float(r[m]) for m in MEAS}, "n": int(r["n"]), "industry": r["industry"]}
            for r in x.iter_rows(named=True)}


# --------------------------------------------------------------------------- step: crosswalk
def check_transcription(d: pl.DataFrame) -> dict:
    """Respondent-weighted industry means against the ALL row; values against the PDF text layer."""
    out = {}
    for inn in ("product", "process"):
        x = d.filter((pl.col("innovation") == inn) & (pl.col("row_type") == "industry"))
        a = d.filter((pl.col("innovation") == inn) & (pl.col("row_type") == "all")).to_dicts()[0]
        rec = {"industries": x.height, "sum_n": int(x["n"].sum()), "all_n": int(a["n"])}
        for m in MEAS:
            wm = float((x[m] * x["n"]).sum() / x["n"].sum())
            rec[m] = {"n_weighted_mean": round(wm, 3), "published_all": float(a[m]), "diff": round(wm - float(a[m]), 3)}
        rec["max_abs_diff"] = max(abs(rec[m]["diff"]) for m in MEAS)
        out[inn] = rec
    if CMS_PDF.exists():
        import fitz  # PyMuPDF
        doc = fitz.open(CMS_PDF)
        for inn, page in (("product", 33), ("process", 34)):
            pool = Counter(re.findall(r"\d+\.\d\d", doc[page - 1].get_text()))
            x = d.filter((pl.col("innovation") == inn) & (pl.col("row_type") != "all_se"))
            found, miss = 0, []
            for r in x.iter_rows(named=True):
                for m in MEAS:
                    s = f"{r[m]:.2f}"
                    if pool[s] > 0:
                        pool[s] -= 1
                        found += 1
                    else:
                        miss.append(f"{r['isic']} {m} {s}")
            out[inn].update({"pdf_page": page, "values": found + len(miss), "found_in_text_layer": found,
                             "not_found_in_text_layer": miss})
        doc.close()
    return out


def class_themes() -> pl.DataFrame:
    if C_THEMES.exists():
        return pl.read_parquet(C_THEMES)
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(PROC / "theme_mix_theta.parquet")     # one row group at a time (~25 MB each)
    tcols = [f"t{k}" for k in range(50)]
    parts = []
    for i in range(pf.num_row_groups):
        rg = pl.from_arrow(pf.read_row_group(i, columns=["cls"] + tcols))
        parts.append(rg.group_by("cls").agg([pl.col(c).cast(pl.Float64).sum() for c in tcols] + [pl.len().alias("n")]))
        del rg
    s = pl.concat(parts).group_by("cls").agg([pl.col(c).sum() for c in tcols] + [pl.col("n").sum()])
    g = s.with_columns([(pl.col(c) / pl.col("n")) for c in tcols]).sort("cls")
    g.write_parquet(C_THEMES)
    return g


def class009_rows() -> pl.DataFrame:
    if C_009.exists():
        return pl.read_parquet(C_009)
    t = (pl.scan_parquet(PROC / "theme_mix_theta.parquet").filter(pl.col("cls") == "009")
         .select("serial_number", "cls",
                 pl.sum_horizontal([pl.col(f"t{k}") for k in TH_HW]).alias("th_hw"),
                 pl.sum_horizontal([pl.col(f"t{k}") for k in TH_MEDIA]).alias("th_media"),
                 pl.sum_horizontal([pl.col(f"t{k}") for k in TH_SW]).alias("th_sw"))
         .collect(engine="streaming"))
    t.write_parquet(C_009)
    return t


def weights(themes: pl.DataFrame) -> tuple[dict, dict]:
    r = themes.filter(pl.col("cls") == "009").to_dicts()[0]
    hw = sum(r[f"t{k}"] for k in TH_HW)
    md = sum(r[f"t{k}"] for k in TH_MEDIA)
    sw = sum(r[f"t{k}"] for k in TH_SW)
    w9 = {"2200": md / (hw + md)}
    for i in ELEC:
        w9[i] = hw / (hw + md) / len(ELEC)
    W = {c: dict(v[2]) for c, v in XW.items() if v[2] is not None}
    W["009"] = w9
    return W, {"hardware_themes": hw, "media_themes": md, "software_themes": sw, "other_themes": 1 - hw - md - sw}


def values(W: dict, T: dict) -> dict:
    return {c: {m: sum(wi * T[i][m] for i, wi in w.items()) / sum(w.values()) for m in MEAS} for c, w in W.items()}


def step_crosswalk(res: dict):
    d = load_cms()
    res["transcription_check"] = check_transcription(d)
    log(f"[check] product max |diff| {res['transcription_check']['product']['max_abs_diff']}, "
        f"process {res['transcription_check']['process']['max_abs_diff']}")
    T1, T2 = cms_table(d, "product"), cms_table(d, "process")
    themes = class_themes()
    class009_rows()
    W, sh9 = weights(themes)
    primary = {c: max(w.items(), key=lambda kv: kv[1])[0] for c, w in W.items()}
    variants = {"main": values(W, T1), "primary": values({c: {primary[c]: 1.0} for c in W}, T1),
                "hw009": values({**W, "009": {i: 1 / len(ELEC) for i in ELEC}}, T1),
                "process": values(W, T2)}
    # standardize across the 34 goods classes, each class once (process: its own constants)
    std = {}
    for base in ("main", "process"):
        std[base] = {m: (float(np.mean([variants[base][c][m] for c in GOODS])),
                         float(np.std([variants[base][c][m] for c in GOODS], ddof=1))) for m in MEAS}
    rows = []
    for c in GOODS:
        row = {"cls": c, "confidence": XW[c][3], "primary_cms": primary[c]}
        for v, vals in variants.items():
            s = std["process" if v == "process" else "main"]
            for m in MEAS:
                row[f"{v}_{m}"] = vals[c][m]
                row[f"z_{v}_{SHORT[m]}"] = (vals[c][m] - s[m][0]) / s[m][1]
        rows.append(row)
    pl.DataFrame(rows).write_parquet(C_VALS)
    # correlations of the class-level measures (main), for collinearity
    M = np.array([[variants["main"][c][m] for m in MEAS] for c in GOODS])
    corr = np.corrcoef(M.T)
    # NAICS per class from the BLS concordance
    bls = pl.read_csv(BLS_CSV, infer_schema_length=0).filter(pl.col("unit_type") == "class")
    naics = {}
    for r in bls.iter_rows(named=True):          # primary series first, then distinct alternates
        lst = naics.setdefault(r["unit"], [])
        tag = r["naics"] + (" (primary)" if r["role"] == "primary" else "")
        if r["naics"] not in [x.split(" ")[0] for x in lst]:
            lst.append(tag)
    names = {i: T1[i]["industry"] for i in T1}
    with open(XWALK_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["cls", "class_content", "bls_naics", "isic_rev3", "cms_weights", "cms_industries",
                    "primary_cms", "confidence", "rationale"]
                   + [f"prod_{m}" for m in MEAS] + [f"proc_{m}" for m in MEAS])
        for c in GOODS:
            wc = W[c]
            w.writerow([c, XW[c][0], "; ".join(dict.fromkeys(naics.get(c, []))), XW[c][1],
                        "; ".join(f"{i}:{wi:.3f}" for i, wi in sorted(wc.items(), key=lambda kv: -kv[1])),
                        "; ".join(names[i] for i, _ in sorted(wc.items(), key=lambda kv: -kv[1])),
                        primary[c], XW[c][3], XW[c][4]]
                       + [f"{variants['main'][c][m]:.2f}" for m in MEAS]
                       + [f"{variants['process'][c][m]:.2f}" for m in MEAS])
        for c in [f"{i:03d}" for i in range(35, 46)]:
            w.writerow([c, "", "; ".join(dict.fromkeys(naics.get(c, []))), "", "", "", "", "excluded",
                        "Service class: no CMS counterpart (the survey covers manufacturing R&D units)."]
                       + [""] * 12)
    log(f"[save] {XWALK_CSV}")
    res["crosswalk"] = {
        "classes": {c: {"weights": {i: round(wi, 4) for i, wi in W[c].items()}, "primary": primary[c],
                        "confidence": XW[c][3],
                        "product": {m: round(variants["main"][c][m], 3) for m in MEAS},
                        "process": {m: round(variants["process"][c][m], 3) for m in MEAS}} for c in GOODS},
        "class009_theme_mass": {k: round(v, 4) for k, v in sh9.items()},
        "class009_hardware_rows_min_share": HW_MIN,
        "standardization": {b: {m: {"mean": round(s[m][0], 3), "sd": round(s[m][1], 3)} for m in MEAS}
                            for b, s in std.items()},
        "corr_main": {MEAS[i]: {MEAS[j]: round(float(corr[i, j]), 3) for j in range(len(MEAS))}
                      for i in range(len(MEAS))},
        "low_confidence": LOW, "confidence_counts": dict(Counter(XW[c][3] for c in GOODS)),
        "distinct_product_profiles": len({tuple(round(variants["main"][c][m], 6) for m in MEAS) for c in GOODS}),
    }


# --------------------------------------------------------------------------- step: owners
def step_owners(res: dict):
    from gate_decisive_regression import norm_owner
    first = None
    for c in tc.CLASSES:
        a = (pl.scan_parquet(PROC / f"tm_class{c}.parquet")
             .select("registration_date", "owner_name")
             .filter(pl.col("registration_date").is_not_null())
             .select(norm_owner(pl.col("owner_name")).alias("owner_key"),
                     pl.col("registration_date").cast(pl.Int32, strict=False).alias("rd"))
             .filter((pl.col("owner_key") != "") & pl.col("rd").is_not_null())
             .group_by("owner_key").agg(pl.col("rd").min())
             .collect())
        first = a if first is None else pl.concat([first, a]).group_by("owner_key").agg(pl.col("rd").min())
        del a
        gc.collect()
        log(f"[owners] {c}: {first.height:,} owners with a registration; peak {cm.peak_gb():.2f} GB")
    r35 = (pl.scan_parquet(PROC / "tm_class035.parquet")
           .select("registration_date", "owner_name", "goods_services")
           .filter(pl.col("registration_date").is_not_null())
           .select(norm_owner(pl.col("owner_name")).alias("owner_key"),
                   pl.col("registration_date").cast(pl.Int32, strict=False).alias("rd"),
                   pl.col("goods_services").fill_null("").str.to_lowercase().str.contains(RETAIL).alias("retail"))
           .filter((pl.col("owner_key") != "") & pl.col("rd").is_not_null())
           .group_by("owner_key").agg(pl.col("rd").min().alias("rd_035any"),
                                      pl.col("rd").filter(pl.col("retail")).min().alias("rd_035r"))
           .collect(engine="streaming"))
    log(f"[owners] class 035: {r35.height:,} owners, {r35['rd_035r'].is_not_null().sum():,} with retail/distribution")
    keys = pl.read_parquet(PROC / "review_frame.parquet", columns=["serial_number", "cls", "owner_key"])
    fd = []
    for c in tc.CLASSES:
        k = keys.filter(pl.col("cls") == c).select("serial_number")
        f = (pl.scan_parquet(PROC / f"tm_class{c}.parquet").select("serial_number", "filing_date")
             .join(k.lazy(), on="serial_number", how="semi").unique("serial_number")
             .select("serial_number", pl.lit(c).alias("cls"),
                     pl.col("filing_date").cast(pl.Int32, strict=False).alias("fd"))
             .collect())
        fd.append(f)
    fd = pl.concat(fd)
    o = (keys.join(fd, on=["serial_number", "cls"], how="left")
         .join(first.rename({"rd": "rd_any"}), on="owner_key", how="left")
         .join(r35, on="owner_key", how="left")
         .with_columns((pl.col("rd_any") < pl.col("fd")).fill_null(False).cast(pl.Int8).alias("e_reg"),
                       (pl.col("rd_035r") < pl.col("fd")).fill_null(False).cast(pl.Int8).alias("e_035"),
                       (pl.col("rd_035any") < pl.col("fd")).fill_null(False).cast(pl.Int8).alias("e_035any"))
         .select("serial_number", "cls", "fd", "e_reg", "e_035", "e_035any"))
    o.write_parquet(C_OWNER)
    g = o.filter(pl.col("cls").is_in(GOODS))
    res["owners"] = {"frame_rows": o.height, "missing_filing_date": int(o["fd"].is_null().sum()),
                     "share_e_reg_all": r4(o["e_reg"].mean()), "share_e_035_all": r4(o["e_035"].mean()),
                     "goods_rows": g.height, "share_e_reg_goods": r4(g["e_reg"].mean()),
                     "share_e_035_goods": r4(g["e_035"].mean()), "share_e_035any_goods": r4(g["e_035any"].mean()),
                     "retail_regex": RETAIL}
    log(f"[owners] goods: E_reg {res['owners']['share_e_reg_goods']}, E_035 {res['owners']['share_e_035_goods']}; "
        f"peak {cm.peak_gb():.2f} GB")


# --------------------------------------------------------------------------- step: frame
FACT_BIN = [k for k, _, _ in cm.BINARY]
FACT_CON = [k for k, _, _ in cm.CONTINUOUS]


def step_frame(res: dict):
    drop = {"failed1", "z", "cell", "reg_year", "owner_key", "log_len", "log_owner_n", "basis_44e", "basis_66a"}
    # the factors exactly as combined_model.frame() builds them (same rows, so the same winsorizing);
    # evaluated lazily so the float64 intermediates are not all held at once
    bf = (pl.scan_parquet(PROC / "battery_frame.parquet").select([c for c in cm.FRAME_COLS if c not in drop])
          .with_columns(
              *[e.fill_null(0.0).alias(k) for k, _, e in cm.BINARY],
              *[cm.wz(e).alias(k) for k, _, e in cm.CONTINUOUS],
              pl.col("geo_L").is_null().cast(pl.Float64).alias("m_geo"),
              (pl.col("volatility").is_finite().not_() | pl.col("mkt_pace").is_null()).fill_null(True)
              .cast(pl.Float64).alias("m_env"))
          .with_columns([pl.col(k).fill_null(0.0) for k in FACT_CON])
          .select(["serial_number", "cls"] + [pl.col(k).cast(pl.Float32) for k in FACT_BIN]
                  + [pl.col(k).cast(pl.Float64) for k in FACT_CON]
                  + [pl.col("m_geo").cast(pl.Float32), pl.col("m_env").cast(pl.Float32), "prior", "fy"])
          .collect())
    gc.collect()
    log(f"[frame] factors built; peak {cm.peak_gb():.2f} GB")
    rf = pl.read_parquet(PROC / "review_frame.parquet",       # read after the factors, to lower the peak
                         columns=["serial_number", "cls", "cell", "reg_year", "owner_key", "surv", "lead", "atyp",
                                  "n_cls"] + DESIGN)
    d = rf.join(bf, on=["serial_number", "cls"], how="inner")
    del rf, bf
    gc.collect()
    o = pl.read_parquet(C_OWNER, columns=["serial_number", "cls", "e_reg", "e_035", "e_035any"])
    d = d.join(o, on=["serial_number", "cls"], how="left").with_columns(
        [pl.col(c).fill_null(0).cast(pl.Float32) for c in ("e_reg", "e_035", "e_035any")])
    t9 = class009_rows().select("serial_number", "cls", "th_hw", "th_media", "th_sw")
    d = d.join(t9, on=["serial_number", "cls"], how="left")
    d.write_parquet(C_FRAME)
    res["frame"] = {"rows": d.height, "goods_rows": int(d["cls"].is_in(GOODS).sum()),
                    "class009_rows": int((d["cls"] == "009").sum()),
                    "class009_hardware_rows": int(((d["cls"] == "009") & (d["th_hw"] >= HW_MIN)).sum())}
    log(f"[frame] {d.height:,} rows -> {C_FRAME}; peak {cm.peak_gb():.2f} GB")


# --------------------------------------------------------------------------- estimation
def build(d: pl.DataFrame, terms: list[str], controls: list[str]) -> tuple[np.ndarray, list[str]]:
    """Term 'a:b:c' is the product of columns a, b, c; a name ending '~c' is centered on the sample.
    Each column is computed in float64 and stored in float32 (as paperB_models.design)."""
    names = terms + controls
    X = np.empty((d.height, len(names)), dtype=np.float32)
    cache: dict[str, np.ndarray] = {}
    last = {}
    for j, t in enumerate(names):
        for p in t.split(":"):
            last[p] = j

    def col(c):
        if c not in cache:
            if c.endswith("~c"):
                v = d[c[:-2]].cast(pl.Float64).fill_null(0.0).to_numpy().astype(np.float64)
                cache[c] = v - float(v.mean())
            else:
                cache[c] = d[c].cast(pl.Float64).fill_null(0.0).to_numpy().astype(np.float64)
        return cache[c]

    for j, t in enumerate(names):
        parts = t.split(":")
        v = col(parts[0]).copy()
        for p in parts[1:]:
            v *= col(p)
        X[:, j] = v
        del v
        for p in set(parts):            # free a column after its last use
            if last[p] == j:
                cache.pop(p, None)
    del cache
    return X, names


def cluster_xprod(des: cm.Design, X: np.ndarray, y: np.ndarray, g: np.ndarray, G: int, step: int = 200_000):
    """Per-cluster X'X and X'y of the data demeaned within FE cells (cells nested in clusters)."""
    k = X.shape[1]
    C = len(des.cnt)
    cntc = np.maximum(des.cnt, 1)[:, None]
    M = np.column_stack([np.bincount(des.cell, weights=X[:, j], minlength=C) for j in range(k)]) / cntc
    my = np.bincount(des.cell, weights=y, minlength=C) / cntc[:, 0]
    Hg, qg = np.zeros((G, k, k)), np.zeros((G, k))
    order = np.argsort(g, kind="stable")
    bounds = np.searchsorted(g[order], np.arange(G + 1))
    for gi in range(G):
        ix_all = order[bounds[gi]:bounds[gi + 1]]
        for a in range(0, len(ix_all), step):
            ix = ix_all[a:a + step]
            c = des.cell[ix]
            Xc = X[ix].astype(np.float64) - M[c]
            yc = y[ix] - my[c]
            Hg[gi] += Xc.T @ Xc
            qg[gi] += Xc.T @ yc
    return Hg, qg


def crve(Hg, qg, n):
    G, k = qg.shape
    H = Hg.sum(0)
    Hinv = np.linalg.inv(H)
    b = Hinv @ qg.sum(0)
    u = qg - np.einsum("gij,j->gi", Hg, b)
    c = G / (G - 1) * (n - 1) / (n - k)
    return b, c * Hinv @ (u.T @ u) @ Hinv


def wcr(Hg, qg, n, r, v):
    """Wild cluster restricted bootstrap for H0: r'b = 0. Returns (t, p, se)."""
    G, k = qg.shape
    H = Hg.sum(0)
    Hinv = np.linalg.inv(H)
    b = Hinv @ qg.sum(0)
    c = G / (G - 1) * (n - 1) / (n - k)
    a = Hinv @ r
    u = qg - np.einsum("gij,j->gi", Hg, b)
    se = math.sqrt(c * float(((u @ a) ** 2).sum()))
    t = float(r @ b) / se
    bt = b - a * float(r @ b) / float(r @ a)                 # restricted estimate, r'bt = 0
    s = qg - np.einsum("gij,j->gi", Hg, bt)                  # restricted cluster scores
    alpha = s @ a
    beta = np.einsum("ij,gjk,k->gi", Hinv, Hg, a)            # Hinv H_g a
    S = v @ s                                                # (B, k)
    W = v * alpha[None, :] - S @ beta.T                      # (B, G)
    tstar = (S @ a) / np.sqrt(c * (W ** 2).sum(1))
    return t, float(np.mean(np.abs(tstar) >= abs(t))), se


def fit(d, des, g, G, terms, controls, tests=(), lincombs=None, v=None, groups=None):
    """Owner-clustered OLS (Design.ols) plus class-clustered SEs and WCR bootstrap p-values."""
    X, names = build(d, terms, controls)
    y = d["surv"].to_numpy().astype(np.float64)
    r = des.ols(y, X, names)
    Hg, qg = cluster_xprod(des, X, y, g, G)
    del X
    gc.collect()
    b, V = crve(Hg, qg, des.n)
    out = {"n": des.n, "clusters": G, "owners": des.G, "coef": {},
           "max_abs_diff_owner_vs_class_pass": float(max(abs(b[i] - r[t][0]) for i, t in enumerate(names) if t in r))}
    for i, t in enumerate(terms):
        out["coef"][t] = {"b": r4(r[t][0]), "se_owner": r4(r[t][1]), "se_class": r4(math.sqrt(V[i, i]))}
    for t in tests:
        e = np.zeros(len(names))
        e[names.index(t)] = 1.0
        tv, p, _ = wcr(Hg, qg, des.n, e, v)
        out["coef"][t].update({"t_class": r4(tv), "p_wcr": r4(p)})
    for nm, w in (lincombs or {}).items():
        e = np.zeros(len(names))
        for t, wt in w.items():
            e[names.index(t)] = wt
        tv, p, se = wcr(Hg, qg, des.n, e, v)
        out.setdefault("lincomb", {})[nm] = {"b": r4(float(e @ b)), "se_class": r4(se), "t_class": r4(tv),
                                             "p_wcr": r4(p), "weights": w}
    if groups is not None:          # coarser clusters: classes grouped by primary CMS industry
        gm, GG = groups
        Hc = np.zeros((GG,) + Hg.shape[1:])
        qc = np.zeros((GG, qg.shape[1]))
        for gi in range(G):
            Hc[gm[gi]] += Hg[gi]
            qc[gm[gi]] += qg[gi]
        vv = v[:, :GG] if v.shape[1] >= GG else None
        alt = {}
        for t in tests:
            e = np.zeros(len(names))
            e[names.index(t)] = 1.0
            tv, p, se = wcr(Hc, qc, des.n, e, vv)
            alt[t] = {"se": r4(se), "t": r4(tv), "p_wcr": r4(p)}
        out["industry_clusters"] = {"clusters": GG, "coef": alt}
    return out


def webb_draws(G: int) -> np.ndarray:
    rng = np.random.default_rng(SEED)
    return WEBB[rng.integers(0, 6, size=(B_DRAWS, G))]


# --------------------------------------------------------------------------- step: reproduce
def step_reproduce(res: dict):
    import paperB_models as pbm
    facs = [k for k, _, _ in pbm.FACTORS]
    d = pl.read_parquet(C_FRAME, columns=["cls", "cell", "owner_key", "surv", "atyp", "lead"] + DESIGN
                        + cm.MISSING + facs)
    log(f"[reproduce] {d.height:,} rows; peak {cm.peak_gb():.2f} GB")
    des = cm.Design(d)
    y = d["surv"].to_numpy().astype(np.float64)
    d = d.drop("cls", "cell", "owner_key", "surv")      # the Design holds the codes it needs
    gc.collect()
    base = ["atyp", "lead", "atyp:lead"]
    out = {}

    def run(key, terms, controls, keep):
        X, names = build(d, terms, controls)
        r = des.ols(y, X, names)
        out[key] = {t: {"b": r4(r[t][0]), "se": r4(r[t][1])} for t in keep}
        del X
        gc.collect()
        log(f"[reproduce] {key}: " + ", ".join(f"{t} {r[t][0]:+.3f} ({r[t][1]:.3f})" for t in keep[:6])
            + f"; peak {cm.peak_gb():.2f} GB")

    run("col1_design", base, DESIGN, base)
    run("col1_design_missing", base, DESIGN + cm.MISSING, base)
    for f in ("patents", "counsel"):
        run(f"alone_{f}", base + [f"{f}~c", f"{f}~c:atyp", f"{f}~c:lead"], DESIGN + cm.MISSING,
            [f"{f}~c", f"{f}~c:atyp", f"{f}~c:lead"])
    t3 = base + [x for f in facs for x in (f"{f}~c", f"{f}~c:atyp", f"{f}~c:lead")]
    keep3 = base + [x for f in ("patents", "counsel") for x in (f"{f}~c", f"{f}~c:atyp", f"{f}~c:lead")]
    run("col3_full", t3, DESIGN + cm.MISSING, keep3)
    # published numbers
    pb = json.loads((RES / "paperB_models.json").read_text())
    rc = json.loads((RES / "review_checks.json").read_text())
    pub = {"col1_design": {k: rc["multiclass"]["all_col1"][k.replace("atyp:lead", "atyp_x_lead")] for k in base},
           "col1_design_missing": {k: dict(zip(("b", "se"), pb["restricted"]["coef"][k])) for k in base}}
    for f in ("patents", "counsel"):
        pub[f"alone_{f}"] = {f"{f}~c{s}": dict(zip(("b", "se"), pb["alone"][f][f"{f}{s}"])) for s in ("", ":atyp", ":lead")}
    pub["col3_full"] = {k: dict(zip(("b", "se"), pb["full"]["coef"][k.replace("~c", "")])) for k in keep3}
    diffs = {}
    for key, est in out.items():
        for t, v in est.items():
            p = pub[key][t]
            diffs[f"{key}/{t}"] = {"b": r4(v["b"] - p["b"]), "se": r4(v["se"] - p["se"])}
    res["reproduce"] = {"estimates": out, "published": pub, "differences": diffs,
                        "max_abs_diff_b": max(abs(x["b"]) for x in diffs.values()),
                        "max_abs_diff_se": max(abs(x["se"]) for x in diffs.values())}
    log(f"[reproduce] max |diff| b {res['reproduce']['max_abs_diff_b']}, se {res['reproduce']['max_abs_diff_se']}")


# --------------------------------------------------------------------------- step: cms
def goods_frame(cols: list[str]) -> pl.DataFrame:
    d = pl.scan_parquet(C_FRAME).select(cols).filter(pl.col("cls").is_in(GOODS)).collect()
    vals = pl.read_parquet(C_VALS)
    zc = [c for c in vals.columns if c.startswith("z_")]
    return d.join(vals.select(["cls"] + [pl.col(c).cast(pl.Float32) for c in zc]), on="cls", how="left")


def sample_design(d: pl.DataFrame, primary: dict):
    des = cm.Design(d)
    g = tc.codes(d["cls"])
    G = int(g.max()) + 1
    cls_arr = d["cls"].to_numpy()
    _, first_idx = np.unique(g, return_index=True)
    cls_of = {i: cls_arr[first_idx[i]] for i in range(G)}
    inds = sorted({primary[cls_of[i]] for i in range(G)})
    gm = np.array([inds.index(primary[cls_of[i]]) for i in range(G)])
    return des, g, G, (gm, len(inds))


def zt(m: str, v: str = "main") -> str:
    return f"z_{v}_{SHORT[m]}"


def step_cms(res: dict, parts: list[str]):
    import paperB_models as pbm
    facs = [k for k, _, _ in pbm.FACTORS]
    cols = ["cls", "cell", "owner_key", "surv", "atyp", "lead", "e_reg", "e_035", "th_hw"] + DESIGN
    if "main" in parts:             # the draft's factors are needed only for the owner-patent models
        cols += cm.MISSING + facs
    d = goods_frame(cols)
    primary = {c: v["primary"] for c, v in res["crosswalk"]["classes"].items()}
    log(f"[cms] goods sample {d.height:,} rows; peak {cm.peak_gb():.2f} GB")
    base = ["atyp", "lead", "atyp:lead"]
    R = res.setdefault("cms", {})

    def one_set(dd, v, key):
        des, g, G, grp = sample_design(dd, primary)
        vdraw = webb_draws(max(G, 40))[:, :G] if G <= 40 else webb_draws(G)
        out = {"base": fit(dd, des, g, G, base, DESIGN, v=vdraw)}
        for m in MEAS:
            tt = [f"{zt(m, v)}:atyp", f"{zt(m, v)}:lead"]
            out[f"one_{SHORT[m]}"] = fit(dd, des, g, G, base + tt, DESIGN, tests=tt, v=vdraw,
                                         groups=grp if key == "main" else None)
            log(f"[cms] {key} one_{SHORT[m]}: " + ", ".join(
                f"{t} {out[f'one_{SHORT[m]}']['coef'][t]['b']:+.2f} ({out[f'one_{SHORT[m]}']['coef'][t]['se_class']:.2f}) "
                f"p={out[f'one_{SHORT[m]}']['coef'][t]['p_wcr']}" for t in tt))
        tt = [f"{zt(m, v)}:{x}" for m in TEECE4 for x in ("atyp", "lead")]
        out["teece4"] = fit(dd, des, g, G, base + tt, DESIGN, tests=tt, v=vdraw,
                            groups=grp if key == "main" else None)
        log(f"[cms] {key} teece4 done; peak {cm.peak_gb():.2f} GB")
        return out, des, g, G, grp, vdraw

    if "main" in parts:
        out, des, g, G, grp, vdraw = one_set(d, "main", "main")
        # three-way: complementary assets x owner type x lead
        for ca in ("comp_sales_service", "comp_mfg"):
            z = zt(ca)
            for e in ("e_reg", "e_035"):
                terms = base + [e, f"{e}:atyp", f"{e}:lead", f"{z}:atyp", f"{z}:lead", f"{z}:{e}",
                                f"{z}:{e}:atyp", f"{z}:{e}:lead"]
                key = f"three_{SHORT[ca]}_{e}"
                out[key] = fit(d, des, g, G, terms, DESIGN, tests=[f"{z}:lead", f"{z}:{e}:lead", f"{z}:atyp"],
                               lincombs={"lead_x_ca_established": {f"{z}:lead": 1.0, f"{z}:{e}:lead": 1.0}},
                               v=vdraw)
                c_ = out[key]["coef"]
                log(f"[cms] {key}: new-owner {c_[f'{z}:lead']['b']:+.2f} p={c_[f'{z}:lead']['p_wcr']}, "
                    f"3-way {c_[f'{z}:{e}:lead']['b']:+.2f} p={c_[f'{z}:{e}:lead']['p_wcr']}")
        # owner patents (and counsel) with and without the CMS terms
        pat = ["patents~c", "patents~c:atyp", "patents~c:lead"]
        cou = ["counsel~c", "counsel~c:atyp", "counsel~c:lead"]
        zp = [f"{zt('patents')}:atyp", f"{zt('patents')}:lead"]
        z4 = [f"{zt(m)}:{x}" for m in TEECE4 for x in ("atyp", "lead")]
        specs = {"own_pat": (pat, []), "own_pat_cmspat": (pat + zp, zp), "own_pat_teece4": (pat + z4, z4),
                 "own_pat_cou": (pat + cou, []), "own_pat_cou_teece4": (pat + cou + z4, z4),
                 # not pre-specified: does the owner-patent premium on atypicality rise with the industry's
                 # patent effectiveness?
                 "own_pat_by_cmspat": (pat + zp + [f"patents~c:{zt('patents')}", f"patents~c:{zt('patents')}:atyp",
                                                   f"patents~c:{zt('patents')}:lead"],
                                       zp + [f"patents~c:{zt('patents')}:atyp", f"patents~c:{zt('patents')}:lead"])}
        for key, (extra, tests) in specs.items():
            out[key] = fit(d, des, g, G, base + extra, DESIGN, tests=tests, v=vdraw)
            c_ = out[key]["coef"]
            log(f"[cms] {key}: patents x A {c_['patents~c:atyp']['b']:+.2f} ({c_['patents~c:atyp']['se_owner']:.2f}), "
                f"x L {c_['patents~c:lead']['b']:+.2f}")
        # the draft's column 3 (all 24 factors) on the goods sample, with and without CMS terms
        t3 = base + [x for f in facs for x in (f"{f}~c", f"{f}~c:atyp", f"{f}~c:lead")]
        for key, extra, tests in (("col3", [], []), ("col3_cmspat", zp, zp), ("col3_teece4", z4, z4)):
            out[key] = fit(d, des, g, G, t3 + extra, DESIGN + cm.MISSING, tests=tests, v=vdraw)
            c_ = out[key]["coef"]
            out[key]["coef"] = {k: c_[k] for k in base + pat + cou + extra}
            log(f"[cms] {key}: patents x A {c_['patents~c:atyp']['b']:+.2f} ({c_['patents~c:atyp']['se_owner']:.2f}); "
                f"peak {cm.peak_gb():.2f} GB")
        R["main"] = out
        R.setdefault("samples", {})["main"] = {"rows": des.n, "classes": G, "owners": des.G,
                                               "industry_clusters": grp[1]}
        save_res(res)
        del des
        gc.collect()

    keepv = (["cls", "cell", "owner_key", "surv", "atyp", "lead", "e_reg", "e_035", "th_hw"] + DESIGN
             + [c for c in d.columns if c.startswith("z_")])
    variants = {"drop009": ("main", pl.col("cls") != "009"),               # built one at a time below
                "hw009": ("hw009", (pl.col("cls") != "009") | (pl.col("th_hw") >= HW_MIN)),
                "droplow": ("main", ~pl.col("cls").is_in(LOW)),
                "primary": ("primary", None),
                "process": ("process", None)}
    for vk in [p for p in parts if p in variants]:
        v, keep = variants[vk]
        dd = d.select(keepv) if keep is None else d.select(keepv).filter(keep)
        out, des, g, G, grp, vdraw = one_set(dd, v, vk)
        if vk == "drop009":
            for ca in ("comp_sales_service", "comp_mfg"):
                z = zt(ca)
                for e in ("e_reg", "e_035"):
                    terms = base + [e, f"{e}:atyp", f"{e}:lead", f"{z}:atyp", f"{z}:lead", f"{z}:{e}",
                                    f"{z}:{e}:atyp", f"{z}:{e}:lead"]
                    out[f"three_{SHORT[ca]}_{e}"] = fit(dd, des, g, G, terms, DESIGN,
                                                        tests=[f"{z}:lead", f"{z}:{e}:lead"], v=vdraw)
        R.setdefault("variants", {})[vk] = out
        R.setdefault("samples", {})[vk] = {"rows": des.n, "classes": G, "owners": des.G}
        del des, dd
        gc.collect()
        save_res(res)


# --------------------------------------------------------------------------- step: perclass
def meta(b: np.ndarray, se: np.ndarray, x: np.ndarray | None) -> dict:
    """Precision-weighted (1/se^2, HC1) and random-effects (1/(se^2 + tau^2), DerSimonian-Laird)
    regressions of per-class coefficients on a class-level measure."""
    import statsmodels.api as sm
    X = np.ones((len(b), 1)) if x is None else sm.add_constant(x.reshape(-1, 1), has_constant="add")
    w = 1 / se ** 2
    fe = sm.WLS(b, X, weights=w).fit()
    Q = float((w * (b - X @ fe.params) ** 2).sum())
    XtWX_inv = np.linalg.inv(X.T @ (w[:, None] * X))
    trP = float(w.sum() - np.trace(XtWX_inv @ (X.T @ ((w ** 2)[:, None] * X))))
    tau2 = max(0.0, (Q - (len(b) - X.shape[1])) / trP)
    wr = 1 / (se ** 2 + tau2)
    re_ = sm.WLS(b, X, weights=wr).fit()
    re_se = np.sqrt(np.diag(np.linalg.inv(X.T @ (wr[:, None] * X))))
    out = {"tau2": r4(tau2), "Q": r4(Q), "k": len(b)}
    if x is not None:
        hc = fe.get_robustcov_results(cov_type="HC1")
        out.update({"wls_b": r4(fe.params[1]), "wls_se_hc1": r4(hc.bse[1]), "wls_p_hc1": r4(hc.pvalues[1]),
                    "re_b": r4(re_.params[1]), "re_se": r4(re_se[1]),
                    "re_p": r4(math.erfc(abs(re_.params[1] / re_se[1]) / math.sqrt(2)))})
    return out


def step_perclass(res: dict):
    # the columns needed here are review_frame's own, so read them from there (streamed)
    d = (pl.scan_parquet(PROC / "review_frame.parquet")
         .select(["cls", "cell", "owner_key", "surv", "atyp", "lead"] + DESIGN)
         .filter(pl.col("cls").is_in(GOODS)).collect(engine="streaming"))
    log(f"[perclass] {d.height:,} goods rows; peak {cm.peak_gb():.2f} GB")
    vals = pl.read_parquet(C_VALS)
    base = ["atyp", "lead", "atyp:lead"]
    per = {}
    for c in GOODS:
        dc = d.filter(pl.col("cls") == c)
        des = cm.Design(dc)
        X, names = build(dc, base, DESIGN)
        r = des.ols(dc["surv"].to_numpy().astype(np.float64), X, names)
        per[c] = {"n": dc.height, "atyp": {"b": r4(r["atyp"][0]), "se": r4(r["atyp"][1])},
                  "lead": {"b": r4(r["lead"][0]), "se": r4(r["lead"][1])}}
        del des, X, dc
        gc.collect()
    log("[perclass] per-class estimates done")
    out = {"per_class": per, "meta": {}}
    # where patenting owners file: share of each class's registrations whose owner holds patents
    ps = (pl.scan_parquet(PROC / "battery_frame.parquet").select("cls", "patenter")
          .filter(pl.col("cls").is_in(GOODS)).group_by("cls")
          .agg(pl.col("patenter").cast(pl.Float64).fill_null(0.0).mean().alias("share")).collect())
    share = dict(zip(ps["cls"].to_list(), ps["share"].to_list()))
    for c in GOODS:
        per[c]["owner_patents_share"] = r4(share[c])
    zp = np.array([vals.filter(pl.col("cls") == c)[zt("patents")].item() for c in GOODS])
    sp = np.array([share[c] for c in GOODS])
    nn = np.array([per[c]["n"] for c in GOODS], dtype=float)
    out["owner_patents_share_vs_cms_patents"] = {
        "corr_classes": r4(np.corrcoef(zp, sp)[0, 1]),
        "corr_registration_weighted": r4(float(np.cov(zp, sp, aweights=nn)[0, 1]
                                               / math.sqrt(np.cov(zp, zp, aweights=nn)[0, 1] * np.cov(sp, sp, aweights=nn)[0, 1])))}
    for sample, keep in (("all34", GOODS), ("drop009", [c for c in GOODS if c != "009"]),
                         ("droplow", [c for c in GOODS if c not in LOW])):
        mres = {}
        for eff in ("atyp", "lead"):
            b = np.array([per[c][eff]["b"] for c in keep])
            se = np.array([per[c][eff]["se"] for c in keep])
            mres[eff] = {"intercept_only": meta(b, se, None)}
            for m in MEAS:
                z = np.array([vals.filter(pl.col("cls") == c)[zt(m)].item() for c in keep])
                mm = meta(b, se, z)
                t0 = mres[eff]["intercept_only"]["tau2"]
                mm["tau2_share_explained"] = r4((t0 - mm["tau2"]) / t0) if t0 and t0 > 0 else None
                mres[eff][m] = mm
        out["meta"][sample] = mres
    res["perclass"] = out
    for eff in ("atyp", "lead"):
        log(f"[perclass] {eff}: " + "; ".join(
            f"{SHORT[m]} {out['meta']['all34'][eff][m]['wls_b']:+.2f} ({out['meta']['all34'][eff][m]['wls_se_hc1']:.2f})"
            for m in MEAS))


# --------------------------------------------------------------------------- predictions
PREDICTIONS = [  # (id, model, term, expected sign)
    ("a", "one_pat", f"z_main_pat:atyp", +1),
    ("b1", "one_pat", f"z_main_pat:lead", +1),
    ("b2", "one_lt", f"z_main_lt:lead", +1),
    ("c1", "three_cs_e_reg", "z_main_cs:e_reg:lead", +1),
    ("c1", "three_cs_e_035", "z_main_cs:e_035:lead", +1),
    ("c1", "three_cmf_e_reg", "z_main_cmf:e_reg:lead", +1),
    ("c1", "three_cmf_e_035", "z_main_cmf:e_035:lead", +1),
    ("c2", "three_cs_e_reg", "z_main_cs:lead", -1),
    ("c2", "three_cs_e_035", "z_main_cs:lead", -1),
    ("c2", "three_cmf_e_reg", "z_main_cmf:lead", -1),
    ("c2", "three_cmf_e_035", "z_main_cmf:lead", -1),
]
VARIANT_KEYS = ["drop009", "hw009", "droplow", "primary", "process"]


def classify(res: dict) -> list[dict]:
    """Decision rule stated before estimation: holds if the predicted sign and bootstrap p < 0.05;
    fails if p < 0.05 with the opposite sign; otherwise not detected (primary specification)."""
    from scipy import stats
    M = res["cms"]["main"]
    G = res["cms"]["samples"]["main"]["classes"]
    tcrit = float(stats.t.ppf(0.975, G - 1))
    out = []
    for pid, model, term, sign in PREDICTIONS:
        c_ = M[model]["coef"][term]
        p = c_["p_wcr"]
        verdict = ("holds" if p < 0.05 and np.sign(c_["b"]) == sign else
                   "fails (opposite sign)" if p < 0.05 else "not detected")
        rec = {"id": pid, "model": model, "term": term, "expected": "+" if sign > 0 else "-", "b": c_["b"],
               "se_class": c_["se_class"], "se_owner": c_["se_owner"], "p_wcr": p, "verdict": verdict,
               # approximate interval from the class-clustered SE with t(G-1); minimum detectable
               # effect at 80% power and 5% two-sided = 2.8 SE
               "ci95_crve_t": [r4(c_["b"] - tcrit * c_["se_class"]), r4(c_["b"] + tcrit * c_["se_class"])],
               "mde80": r4(2.8 * c_["se_class"]), "sensitivity": {}}
        for vk in VARIANT_KEYS:
            V = res["cms"].get("variants", {}).get(vk, {})
            vterm = term.replace("z_main_", {"hw009": "z_hw009_", "primary": "z_primary_",
                                             "process": "z_process_"}.get(vk, "z_main_"))
            if model in V and vterm in V[model]["coef"]:
                cv = V[model]["coef"][vterm]
                rec["sensitivity"][vk] = {"b": cv["b"], "se_class": cv["se_class"], "p_wcr": cv.get("p_wcr")}
        out.append(rec)
    return out


# --------------------------------------------------------------------------- step: table
def fmt(b, se=None, p=None, dec=2):
    s = f"${'+' if b >= 0 else '-'}{abs(b):.{dec}f}$"
    if se is not None:
        s += f" ({se:.{dec}f})"
    if p is not None:
        s += f" [{p:.2f}]" if p >= 0.01 else " [$<$0.01]"
    return s


def summarize(res: dict) -> dict:
    """Derived numbers quoted in review_cms.md."""
    from scipy import stats
    M = res["cms"]["main"]
    G = res["cms"]["samples"]["main"]["classes"]
    tcrit = float(stats.t.ppf(0.975, G - 1))
    one = {}
    ratios = []
    for m in MEAS:
        for x in ("atyp", "lead"):
            c_ = M[f"one_{SHORT[m]}"]["coef"][f"{zt(m)}:{x}"]
            ratios.append(c_["se_class"] / c_["se_owner"])
            one[f"{SHORT[m]}:{x}"] = {"b": c_["b"], "se_class": c_["se_class"], "se_owner": c_["se_owner"],
                                     "p_wcr": c_["p_wcr"], "p_wcr_industry_clusters":
                                     M[f"one_{SHORT[m]}"]["industry_clusters"]["coef"][f"{zt(m)}:{x}"]["p_wcr"],
                                     "ci95_crve_t": [r4(c_["b"] - tcrit * c_["se_class"]),
                                                     r4(c_["b"] + tcrit * c_["se_class"])],
                                     "mde80": r4(2.8 * c_["se_class"])}
    pc = res["perclass"]["meta"]
    pat = {k: {"patents_x_atyp": M[k]["coef"]["patents~c:atyp"], "patents_x_lead": M[k]["coef"]["patents~c:lead"]}
           for k in ("own_pat", "own_pat_cmspat", "own_pat_teece4", "own_pat_cou", "own_pat_cou_teece4",
                     "own_pat_by_cmspat", "col3", "col3_cmspat", "col3_teece4")}
    return {"t_crit_G_minus_1": r4(tcrit), "goods_base": M["base"]["coef"], "one_at_a_time": one,
            "se_ratio_class_to_owner": {"min": r4(min(ratios)), "max": r4(max(ratios))},
            "between_class_sd": {s: {e: r4(math.sqrt(pc[s][e]["intercept_only"]["tau2"])) for e in ("atyp", "lead")}
                                 for s in pc},
            "max_tau2_share_explained": {s: {e: max((pc[s][e][m]["tau2_share_explained"] or 0) for m in MEAS)
                                             for e in ("atyp", "lead")} for s in pc},
            "owner_patents": pat,
            "owner_patents_triple_exploratory": M["own_pat_by_cmspat"]["coef"]["patents~c:z_main_pat:atyp"]}


def step_table(res: dict):
    res["predictions"] = classify(res)
    res["summary"] = summarize(res)
    M = res["cms"]["main"]
    lines = [r"\begin{center}\small", r"\begin{tabular}{lrrrr}", r"\toprule",
             r"& \multicolumn{2}{c}{Atypicality effect} & \multicolumn{2}{c}{Lead effect} \\",
             r"\cmidrule(lr){2-3}\cmidrule(l){4-5}",
             r"CMS measure, per SD & Pred. & Change (SE) [$p$] & Pred. & Change (SE) [$p$] \\",
             r"\midrule"]
    pred = {"patents": ("$+$", "$+$"), "lead_time": ("", "$+$"), "comp_sales_service": ("", ""),
            "comp_mfg": ("", ""), "secrecy": ("", ""), "other_legal": ("", "")}
    for m in MEAS:
        c_ = M[f"one_{SHORT[m]}"]["coef"]
        a, l = c_[f"{zt(m)}:atyp"], c_[f"{zt(m)}:lead"]
        lines.append(f"{LABEL[m]} & {pred[m][0]} & {fmt(a['b'], a['se_class'], a['p_wcr'])} & {pred[m][1]} & "
                     f"{fmt(l['b'], l['se_class'], l['p_wcr'])} \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\emph{Complementary assets (CA) and the lead effect, by owner type}} \\",
              r"& \multicolumn{2}{c}{New owners: CA $\times$ L} & \multicolumn{2}{c}{Established $-$ new} \\",
              r"\cmidrule(lr){2-3}\cmidrule(l){4-5}"]
    for ca, clab in (("comp_sales_service", "Sales/service"), ("comp_mfg", "Manufacturing")):
        for e, elab in (("e_reg", "earlier registration"), ("e_035", "earlier class-35 retail")):
            c_ = M[f"three_{SHORT[ca]}_{e}"]["coef"]
            z = zt(ca)
            nw, tw = c_[f"{z}:lead"], c_[f"{z}:{e}:lead"]
            lines.append(f"{clab}; {elab} & $-$ & {fmt(nw['b'], nw['se_class'], nw['p_wcr'])} & $+$ & "
                         f"{fmt(tw['b'], tw['se_class'], tw['p_wcr'])} \\\\")
    lines += [r"\midrule", r"\multicolumn{5}{l}{\emph{Owner holds patents (SEs clustered by owner)}} \\",
              r"& \multicolumn{2}{c}{Owner patents $\times$ A} & \multicolumn{2}{c}{Owner patents $\times$ L} \\",
              r"\cmidrule(lr){2-3}\cmidrule(l){4-5}"]
    full = res["reproduce"]["estimates"]["col3_full"]
    lines.append(f"Draft column 3, all classes & & {fmt(full['patents~c:atyp']['b'], full['patents~c:atyp']['se'])} & & "
                 f"{fmt(full['patents~c:lead']['b'], full['patents~c:lead']['se'])} \\\\")
    for key, lab in (("col3", "Column 3, goods classes"), ("col3_cmspat", r"\quad plus CMS patents $\times$ A, $\times$ L"),
                     ("col3_teece4", r"\quad plus four CMS measures $\times$ A, $\times$ L"),
                     ("own_pat", "Owner patents only, goods classes"),
                     ("own_pat_teece4", r"\quad plus four CMS measures $\times$ A, $\times$ L")):
        c_ = M[key]["coef"]
        a, l = c_["patents~c:atyp"], c_["patents~c:lead"]
        lines.append(f"{lab} & & {fmt(a['b'], a['se_owner'])} & & {fmt(l['b'], l['se_owner'])} \\\\")
    S = res["cms"]["samples"]["main"]
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize Linear probability models of passing the five-year declaration (points), "
              f"registrations 2002--2018 in Nice goods classes 1--34 ({S['rows']:,} registrations, {S['classes']} classes); "
              r"class $\times$ registration-year fixed effects, atypicality, lead, their product and the design controls. "
              r"CMS measures are the mean percentage of product innovations for which a mechanism is effective "
              r"\citep[Table 1]{cohen2000protecting}, mapped from CMS industries to classes (\texttt{nice\_to\_cms.csv}) "
              r"and standardized across the 34 classes; one measure per model in the first panel. A coefficient is the "
              r"change, per SD, in the top-minus-bottom atypicality or lead effect. SEs clustered by class; "
              r"[$p$]: wild cluster restricted bootstrap, Webb weights, 999 draws. CA: the complementary-asset "
              r"measure named in the row (complementary sales/service or manufacturing). Owner types: an earlier "
              r"registration in any class, or an earlier class-35 registration for retail, wholesale or distribution "
              r"services, each before the application's filing date; CA $\times$ lead is the change for owners "
              r"without the earlier registration, the three-way term the difference for owners with it. Owner "
              r"patents: centered indicator that the owner holds US patents, with its interactions, SEs clustered by "
              r"owner. Predicted signs from \citet{teece1986}, stated before estimation.\end{minipage}",
              r"\end{center}"]
    # sensitivity of the CMS interactions
    V = res["cms"].get("variants", {})
    cols = [("main", "All 34"), ("drop009", "No 9"), ("hw009", "9 hardware"),
            ("droplow", "High/med."), ("primary", "Primary"), ("process", "Process")]
    rows = [("one_pat", "patents", "atyp", r"Patents $\times$ A (+)"),
            ("one_pat", "patents", "lead", r"Patents $\times$ L (+)"),
            ("one_lt", "lead_time", "lead", r"Lead time $\times$ L (+)"),
            ("one_cs", "comp_sales_service", "lead", r"Compl.\ sales/service $\times$ L"),
            ("one_cmf", "comp_mfg", "lead", r"Compl.\ manufacturing $\times$ L"),
            ("one_cs", "comp_sales_service", "atyp", r"Compl.\ sales/service $\times$ A"),
            ("one_cmf", "comp_mfg", "atyp", r"Compl.\ manufacturing $\times$ A"),
            ("one_leg", "other_legal", "atyp", r"Other legal $\times$ A")]
    vz = {"main": "main", "drop009": "main", "hw009": "hw009", "droplow": "main", "primary": "primary",
          "process": "process"}
    lines += ["", r"\begin{center}\small", r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
              "CMS term (predicted sign) & " + " & ".join(lab for _, lab in cols) + r" \\", r"\midrule"]
    for model, m, x, lab in rows:
        est, ps = [], []
        for vk, _ in cols:
            src = M if vk == "main" else V.get(vk, {})
            term = f"{zt(m, vz[vk])}:{x}"
            if model in src and term in src[model]["coef"]:
                c_ = src[model]["coef"][term]
                est.append(fmt(c_["b"]))
                ps.append(f"[{c_['p_wcr']:.2f}]" if c_["p_wcr"] >= 0.01 else "[$<$0.01]")
            else:
                est.append("")
                ps.append("")
        lines.append(f"{lab} & " + " & ".join(est) + r" \\")
        lines.append(r"\quad bootstrap $p$ & " + " & ".join(ps) + r" \\")
    ns = res["cms"].get("samples", {})
    lines.append(r"\midrule")
    lines.append("Registrations (000s) & " + " & ".join(f"{ns[vk]['rows'] / 1000:,.0f}" if vk in ns else ""
                                                         for vk, _ in cols) + r" \\")
    lines.append("Classes & " + " & ".join(f"{ns[vk]['classes']}" if vk in ns else "" for vk, _ in cols) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize Change in the atypicality (A) or lead (L) "
              r"effect per SD of the CMS measure across the 34 goods classes, one measure per model, specification "
              r"as in the table above; $p$: wild cluster restricted bootstrap by class. No 9: class 9 dropped. "
              r"9 hardware: of class 9, only registrations whose theme mass is at least half electronic apparatus, "
              r"accessories and scientific apparatus, mapped to the eight electronics and instrument industries. "
              r"High/med.: the eight low-confidence classes (9, 13, 18, 21, 25, 26, 31, 34) dropped. Primary: each "
              r"class mapped to its largest-weight CMS industry. Process: CMS Table 2, process innovations.\end{minipage}",
              r"\end{center}"]
    TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"[save] {TEX}")


# --------------------------------------------------------------------------- main
def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    steps, rest = sys.argv[1].split("+"), sys.argv[2:]     # e.g. "owners+frame" runs both in order
    if len(steps) > 1:
        for s in steps:
            sys.argv = [sys.argv[0], s]
            if main() != 0:
                return 1
            gc.collect()
        return 0
    step = steps[0]
    res = load_res()
    res.setdefault("meta", {})["spec"] = {
        "outcome": "surv = 100*(1-failed1), passing the five-year Section 8 declaration",
        "sample": "registrations 2002-2018, one row per serial at its lowest Nice class; CMS models on goods classes 001-034",
        "fixed_effects": "class x registration year", "controls": DESIGN,
        "cms_measure": "product-innovation effectiveness (CMS Table 1), class = weighted mean of mapped industries, "
                       "standardized across the 34 goods classes (each class once, SD ddof=1)",
        "inference": f"class-clustered CRVE; wild cluster restricted bootstrap, Webb six-point weights, {B_DRAWS} draws, seed {SEED}",
    }
    t0 = time.time()
    if step == "crosswalk":
        step_crosswalk(res)
    elif step == "owners":
        step_owners(res)
    elif step == "frame":
        step_frame(res)
    elif step == "reproduce":
        step_reproduce(res)
    elif step == "cms":
        step_cms(res, rest or ["main", "drop009", "hw009", "droplow", "primary", "process"])
    elif step == "perclass":
        step_perclass(res)
    elif step == "table":
        step_table(res)
    else:
        print(__doc__)
        return 2
    res["meta"].setdefault("steps_run", {})[step + ("" if not rest else ":" + ",".join(rest))] = {
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes": round((time.time() - t0) / 60, 2),
        "peak_gb": round(cm.peak_gb(), 2)}
    save_res(res)
    log(f"[done] {step} in {(time.time() - t0) / 60:.1f} min; peak {cm.peak_gb():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
