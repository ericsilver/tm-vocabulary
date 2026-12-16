"""Assemble the review_robust results (Paper B review, October 31, 2026).

Reads data/processed/review_robust_parts/*.json (written by review_robust.py and
review_robust_stages.py) and the published results the paper's numbers come
from (paperB_models.json, where_it_accrues.json, pace_quadrants_trend.json,
hypothesis_battery.json, teece_segment_scores.json, beer_tobacco.json,
staged_outcomes.json).

1. Reproduction: every headline coefficient re-estimated under the published
   specification against the published value.
2. Inference: for each headline coefficient, SEs clustered by owner (published),
   by the group at which the regressor varies, two-way by owner and group, a wild
   cluster bootstrap p where the regressor varies across few groups; and the
   estimate on single-class registrations and with class-count controls.
3. Heterogeneity: every heterogeneity claim the text states, with Holm and
   Benjamini-Hochberg adjustment across the whole family of heterogeneity tests
   the paper reports, and re-estimated in two splits (registered 2002-2010 vs
   2011-2018; owner-hash halves, hA = the half used to form the class groups,
   hB = the other). A claim holds in the held-out half (2011-2018; hB) when the
   estimate has the stated sign and p < 0.05 (owner-clustered, as published);
   a null claim holds when p >= 0.05.

Outputs: paper/results/review_robust.json, paper/results/review_robust.md,
         paper/split/B_teece/tab_review_robust_inference.tex,
         paper/split/B_teece/tab_review_robust_holdout.tex
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import review_robust_common as rc  # noqa: E402
from class_profiles import NAMES  # noqa: E402

RES = rc.RES
TEX = REPO / "paper" / "split" / "B_teece"
P = lambda name: json.loads((RES / name).read_text())  # noqa: E731
PUB = {"pm": P("paperB_models.json"), "wa": P("where_it_accrues.json"), "pq": P("pace_quadrants_trend.json"),
       "hb": P("hypothesis_battery.json"), "ts": P("teece_segment_scores.json"), "bt": P("beer_tobacco.json"),
       "so": P("staged_outcomes.json")}
DIMLAB = {"cell": "class $\\times$ reg.\\ year", "cfy": "class $\\times$ filing year",
          "ct2": "class $\\times$ theme $\\times$ 2 yrs", "ct": "class $\\times$ theme", "cls": "class",
          "seg": "segment", "cellc": "reg.\\ year (within class)"}
REFERENCES = {  # checked on Crossref, October 31, 2026
    "cameron2011robust": "Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2011). Robust inference with multiway "
                         "clustering. Journal of Business & Economic Statistics, 29(2), 238-249. doi:10.1198/jbes.2010.07136",
    "cameron2008bootstrap": "Cameron, A. C., Gelbach, J. B., & Miller, D. L. (2008). Bootstrap-based improvements for "
                            "inference with clustered errors. Review of Economics and Statistics, 90(3), 414-427. "
                            "doi:10.1162/rest.90.3.414",
    "webb2023reworking": "Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian "
                         "Journal of Economics, 56(3), 839-858. doi:10.1111/caje.12661",
    "roodman2019fast": "Roodman, D., Nielsen, M. O., MacKinnon, J. G., & Webb, M. D. (2019). Fast and wild: Bootstrap "
                       "inference in Stata using boottest. Stata Journal, 19(1), 4-60. doi:10.1177/1536867X19830877",
    "mackinnon2023cluster": "MacKinnon, J. G., Nielsen, M. O., & Webb, M. D. (2023). Cluster-robust inference: A guide "
                            "to empirical practice. Journal of Econometrics, 232(2), 272-299. "
                            "doi:10.1016/j.jeconom.2022.04.001",
    "mackinnon2017wild": "MacKinnon, J. G., & Webb, M. D. (2017). Wild bootstrap inference for wildly different "
                         "cluster sizes. Journal of Applied Econometrics, 32(2), 233-254. doi:10.1002/jae.2508",
    "benjamini1995controlling": "Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: A "
                                "practical and powerful approach to multiple testing. Journal of the Royal Statistical "
                                "Society Series B, 57(1), 289-300. doi:10.1111/j.2517-6161.1995.tb02031.x",
    "holm1979simple": "UNVERIFIED (not found on Crossref): Holm, S. (1979). A simple sequentially rejective multiple "
                      "test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.",
}
THEME_F = {"imported", "volatility", "new_demand", "colocation", "has_hub", "in_hub"}
CY_F = {"tech_pace", "mkt_pace", "trend", "boom", "bust"}


def part(name):
    p = rc.read_part(name)
    if p is None:
        raise SystemExit(f"missing part {name}")
    return p


def pv(b, se):
    return rc.pnorm2(b / se) if se and se > 0 else float("nan")


def dim_of(term: str) -> str:
    f = term.split(":")[0]
    if f in THEME_F:
        return "ct2"
    if f in CY_F:
        return "cfy"
    return "cell"


# ------------------------------------------------------------------ getters
def gp(parts, sample, version, block):
    return parts.setdefault((sample, version, block), rc.read_part(f"{sample}_{version}_{block}"))


def neg(c):
    """Flip the sign of an estimate (failure scale <-> survival scale)."""
    if c is None:
        return None
    o = dict(c)
    o["b"] = -o["b"]
    return o


class Getter:
    def __init__(self):
        self.cache = {}

    def __call__(self, sample, version, block, *path):
        p = gp(self.cache, sample, version, block)
        if p is None:
            return None
        for k in path:
            if p is None or k not in p:
                return None
            p = p[k]
        return p


G = Getter()
_ST = {}


def ST(version, stage, x):
    if "p" not in _ST:
        _ST["p"] = rc.read_part("stages") or {}
    v = _ST["p"].get(version, {}).get(stage, {})
    return v.get("coef", {}).get(x)


# ------------------------------------------------------------------ headline rows
def headline_rows():
    """(id, panel, label, fetch(sample, version) -> coef dict, published (b, se), dim, wcr dim)"""
    pm, wa, pq, hb, ts, bt = PUB["pm"], PUB["wa"], PUB["pq"], PUB["hb"], PUB["ts"], PUB["bt"]
    R = []

    def add(i, panel, label, fetch, pub, dim, wcr=None):
        R.append({"id": i, "panel": panel, "label": label, "fetch": fetch, "pub": pub, "dim": dim, "wcr": wcr})

    A = "A. Headline estimates (survival at the five-year proof, points)"
    add("col1_atyp", A, "Atypicality, column 1", lambda s, v: G(s, v, "paperB", "restricted", "coef", "atyp"),
        pm["restricted"]["coef"]["atyp"], "cell")
    add("col1_lead", A, "Lead, column 1", lambda s, v: G(s, v, "paperB", "restricted", "coef", "lead"),
        pm["restricted"]["coef"]["lead"], "cell")
    add("col1_axl", A, "Atypicality $\\times$ lead, column 1",
        lambda s, v: G(s, v, "paperB", "restricted", "coef", "atyp:lead"), pm["restricted"]["coef"]["atyp:lead"], "cell")
    for k, lab in (("atyp", "Atypicality"), ("lead", "Lead")):
        add(f"col2_{k}", A, f"{lab}, column 2 (17 factors)", lambda s, v, k=k: G(s, v, "paperB", "significant", "coef", k),
            pm["significant"]["coef"][k], "cell")
        add(f"col3_{k}", A, f"{lab}, column 3 (24 factors)", lambda s, v, k=k: G(s, v, "paperB", "full", "coef", k),
            pm["full"]["coef"][k], "cell")
    for k, lab in (("atyp", "Atypicality"), ("lead", "Lead"), ("atyp:lead", "Atypicality $\\times$ lead")):
        add(f"ren_{k}", A, f"{lab}, renewal at year ten",
            lambda s, v, k=k: G(s, v, "paperB", "renewal_restricted", "coef", k),
            pm["renewal_restricted"]["coef"][k], "cell")
    S = "B. The two positions at each stage (first-time filers, points per SD)"
    so = {st["stage"] + "|" + st["conditioned_on"]: st for st in PUB["so"]["stages"]}
    stmap = [("Registered, of all filed", "Reached registration|filed"),
             ("Passed the five-year proof, of registered", "Passed the five-year proof|registered"),
             ("Renewed at year ten, of those that passed", "Renewed at year ten|passed the proof"),
             ("Filed a private-offering notice, of registered", "Filed any Form D notice|registered"),
             ("Listed after the offering, of those that filed one", "Listed after the round|funded")]
    for lab, key in stmap:
        for x, xl in (("z_level", "atypicality"), ("z_lean", "lead")):
            pub = so[key][x]
            add(f"stage_{key}_{x}", S, f"{lab}: {xl}",
                lambda s, v, lab=lab, x=x: ST("single" if s == "single" else v, lab, x),
                (pub["b_pp"], pub["se_pp"]), "cell")
    F = "C. Factors estimated one at a time (survival difference, points)"
    for f, lab in (("counsel", "Represented by counsel"), ("established", "Owner has 25+ earlier filings"),
                   ("debut", "Owner's first-ever filing"), ("itu", "Intent-to-use filing"),
                   ("consumer", "Emergent consumer-category vocabulary"), ("invention", "New-invention vocabulary"),
                   ("platform", "Platform or network offering"), ("gpt", "General-purpose-technology vocabulary"),
                   ("site", "Site-based offering"), ("patents", "Owner files patents")):
        add(f"alone_{f}", F, lab, lambda s, v, f=f: G(s, v, "paperB", "alone", f, "coef", f),
            pm["alone"][f][f], "cell")
    E = "D. What changes the value of each position (column 3 interactions, points)"
    for t, lab in (("mkt_pace:atyp", "Class filing-volume growth $\\times$ atypicality"),
                   ("colocation:atyp", "Theme co-location $\\times$ atypicality"),
                   ("has_hub:atyp", "Theme has a hub $\\times$ atypicality"),
                   ("debut:atyp", "First-ever filing $\\times$ atypicality"),
                   ("patents:atyp", "Owner files patents $\\times$ atypicality"),
                   ("site:atyp", "Site-based $\\times$ atypicality"),
                   ("gpt:atyp", "GPT vocabulary $\\times$ atypicality"),
                   ("china:atyp", "Owner in China $\\times$ atypicality"),
                   ("platform:atyp", "Platform $\\times$ atypicality"),
                   ("counsel:atyp", "Counsel $\\times$ atypicality"),
                   ("counsel:lead", "Counsel $\\times$ lead"),
                   ("platform:lead", "Platform $\\times$ lead"),
                   ("gpt:lead", "GPT vocabulary $\\times$ lead"),
                   ("patents:lead", "Owner files patents $\\times$ lead"),
                   ("tech_pace:lead", "Class theme-mix turnover $\\times$ lead"),
                   ("colocation:lead", "Theme co-location $\\times$ lead"),
                   ("boom:lead", "Filed in a boom $\\times$ lead"),
                   ("bust:lead", "Filed in a bust $\\times$ lead"),
                   ("colocation", "Theme co-location (main effect)"),
                   ("in_hub", "Filer located in a hub (main effect)"),
                   ("imported", "Primary theme imported (main effect)")):
        add(f"col3_{t}", E, lab, lambda s, v, t=t: G(s, v, "paperB", "full", "coef", t), pm["full"]["coef"][t], dim_of(t))
    M = "E. Moderators at renewal, periods, waves and pace (points)"
    for mname, lab in (("counsel", "Counsel"), ("platform", "Platform"), ("gpt", "GPT vocabulary")):
        add(f"ren_{mname}:lead", M, f"{lab} $\\times$ lead, renewal",
            lambda s, v, m=mname: G(s, v, "accrue", "moderators", m, "renewal", "coef", f"{m}:lead"),
            wa["moderators"][mname]["renewal"][f"{mname}:lead"], "cell")
    for per in ("2002-2007", "2008-2012", "2013-2018"):
        add(f"period_{per}", M, f"Lead, registered {per.replace('-', '--')}",
            lambda s, v, per=per: G(s, v, "accrue", "by_period", per, "coef", "lead"),
            wa["by_period"][per]["lead"], "cell")
    h = hb["H15"]["groups"]
    for i, (lvl, lab) in enumerate((("pioneer (arrival year or next)", "Vocabulary in its arrival year or next"),
                                    ("early follower (2-5 years in)", "Vocabulary 2--5 years after arrival"),
                                    ("later (6+ years in)", "Vocabulary 6+ years after arrival"))):
        add(f"h15_{i}", M, lab, lambda s, v, i=i: G(s, v, "h15", "coef", f"c_{i}"),
            (-h[lvl]["excess_pp"], h[lvl]["se_pp"]), "cfy")
    add("h15_diff", M, "Arrival year or next minus 2--5 years",
        lambda s, v: G(s, v, "h15", "contrasts", "pioneer minus early follower"),
        (-hb["H15"]["diff_pp"], hb["H15"]["se_pp"]), "cfy")
    for q in ("calm", "technology leads", "market leads", "rough"):
        add(f"pace_{q}", M, f"Lead, {q} class-years (trend held)",
            lambda s, v, q=q: G(s, v, "pace", "with trend", "slopes", q), pq["with trend"][q], "cfy")
    for q in ("technology leads", "market leads", "rough"):
        add(f"pacec_{q}", M, f"\\quad {q.capitalize()} minus calm",
            lambda s, v, q=q: G(s, v, "pace", "with trend", "coef", f"lead:{q}"),
            (pq["with trend"][q][0] - pq["with trend"]["calm"][0], None), "cfy", "cls")
    I = "F. Industries (points)"
    for g, lab, k in (("least", "classes where leading costs least", "classes where leading costs least"),
                      ("most", "classes where leading costs most", "classes where leading costs most"),
                      ("middle", "middle classes", "middle classes")):
        add(f"group_{g}_atyp", I, f"Atypicality, {lab}", lambda s, v, g=g: G(s, v, "accrue", "by_group", g, "proof",
                                                                             "coef", "atyp"),
            wa["by_group"][k]["proof"]["atyp"], "cell")
    for g, k in (("least", "classes where leading costs least"), ("most", "classes where leading costs most")):
        add(f"groupc_{g}_atyp", I, f"\\quad {'Least' if g == 'least' else 'Most'}-cost classes minus middle",
            lambda s, v, g=g: G(s, v, "accrue", "by_group", "pooled_proof", "coef", f"atyp@{g}"),
            (wa["by_group"][k]["proof"]["atyp"][0] - wa["by_group"]["middle classes"]["proof"]["atyp"][0], None),
            "cls", "cls")
    for c, lab in (("034", "Tobacco, vaping (34)"), ("042", "Technology, science services (42)"),
                   ("032", "Beer, soft drinks (32)"), ("037", "Construction, repair (37)"),
                   ("009", "Electronics, software (9)")):
        add(f"class_{c}_lead", I, f"Lead, {lab}", lambda s, v, c=c: G(s, v, "accrue", "by_class", c, "proof", "coef", "lead"),
            wa["by_class"][c]["proof"]["lead"], "cellc", "cell")
    add("bt_34_late", I, "Lead, class 34, registered 2013--18",
        lambda s, v: G(s, v, "bt", "034", "by_period", "2013-2018", "coef", "lead"),
        bt["034"]["by_period"]["2013-2018"]["lead"], "cellc", "cell")
    add("bt_34_vape", I, "Vaping vs other class-34 registrations",
        lambda s, v: G(s, v, "bt", "034", "by_product", "coef", "e-cigarettes / vaping"),
        bt["034"]["by_product"]["e-cigarettes / vaping"]["survival"], "cellc", "cell")
    add("bt_32_beer", I, "Beer vs other class-32 registrations",
        lambda s, v: G(s, v, "bt", "032", "by_product", "coef", "beer"),
        bt["032"]["by_product"]["beer"]["survival"], "cellc", "cell")
    add("bt_32_beerlead", I, "Lead among beer registrations",
        lambda s, v: G(s, v, "bt", "032", "by_product", "lead_with", "beer"),
        bt["032"]["by_product"]["beer"]["lead_with"], "cellc")
    SG = "G. Product segments (60 segments; points per SD of the score)"
    tv = ts["validation"]
    for c, lab, key, sect in (("entry_debut", "Segment lead effect on first-time-filer share", "lead_on_teece",
                               "b_lead_on_teece_scale"),
                              ("incumbent_share", "Segment lead effect on incumbent share", "lead_on_teece",
                               "b_lead_on_teece_scale"),
                              ("platform_power", "Segment survival on platform dependence", "surv_on_force",
                               "a_survival_on_forces"),
                              ("entry_owner_growth", "Segment survival on owner growth", "surv_on_force",
                               "a_survival_on_forces")):
        x = tv[sect]["alone"][c]
        add(f"seg_{c}", SG, lab, lambda s, v, c=c, key=key: G(s, v, "seg", "wls", key, c), (x["b"], x["se"]), "seg")
    H_ = "H. Coarser clusters for regressors built on overlapping windows (column 3, points)"
    for t, lab, d, w in (("colocation", "Theme co-location", "ct", None),
                         ("colocation:atyp", "Theme co-location $\\times$ atypicality", "ct", None),
                         ("colocation:lead", "Theme co-location $\\times$ lead", "ct", None),
                         ("has_hub:atyp", "Theme has a hub $\\times$ atypicality", "ct", None),
                         ("in_hub", "Filer located in a hub", "ct", None),
                         ("mkt_pace:atyp", "Filing-volume growth $\\times$ atypicality", "cls", "cls"),
                         ("mkt_pace:lead", "Filing-volume growth $\\times$ lead", "cls", "cls"),
                         ("tech_pace:atyp", "Theme-mix turnover $\\times$ atypicality", "cls", "cls"),
                         ("tech_pace:lead", "Theme-mix turnover $\\times$ lead", "cls", "cls")):
        add(f"coarse_{t}", H_, lab + (" (class $\\times$ theme)" if d == "ct" else " (class)"),
            lambda s, v, t=t: G(s, v, "paperB", "full", "coef", t), pm["full"]["coef"][t], d, w)
    for c, t, lab in (("entry_debut", "lead:score", "Lead $\\times$ first-time-filer share"),
                      ("incumbent_share", "lead:score", "Lead $\\times$ incumbent share"),
                      ("platform_power", "score", "Platform dependence"),
                      ("entry_owner_growth", "score", "Owner growth")):
        add(f"segreg_{c}", SG, f"\\quad registration level: {lab}$^\\ddagger$",
            lambda s, v, c=c, t=t: G(s, v, "seg", "registration_level", c, "coef", t), None, "seg", "seg")
    return R


def row_groups(rid: str, dim: str):
    """Clusters in the group dimension of a headline row when they are few (t reference), else None."""
    if dim == "cls":
        return 45
    if dim == "seg":
        return 60
    if dim == "cellc":
        if rid.startswith("class_"):
            return G("all", "pub", "accrue", "by_class", rid.split("_")[1], "proof", "info", "clusters", "cell")
        if rid == "bt_34_late":
            return G("all", "pub", "bt", "034", "by_period", "2013-2018", "info", "clusters", "cell")
        c = "032" if rid.startswith("bt_32") else "034"
        return G("all", "pub", "bt", c, "by_product", "info", "clusters", "cell")
    return None


def coef_text(c, se_key="se_owner"):
    if not c or se_key not in c:
        return None
    return {"b": c["b"], "se": c[se_key]}


def inference(rows):
    out = []
    for r in rows:
        f = r["fetch"]
        pub = r["pub"]
        if pub is None:
            pb, pse = None, None
        else:
            pb, pse = (pub[0], pub[1]) if isinstance(pub, (list, tuple)) else (pub["b"], pub["se"])
        mine = f("all", "pub")
        single = f("single", "pub")
        ncls = f("all", "ncls")
        d = r["dim"]
        seg = r["id"].startswith("seg_")
        e = {"id": r["id"], "panel": r["panel"], "label": r["label"], "published": {"b": pb, "se": pse}, "dim": d}
        if mine is None:
            e["missing"] = True
            out.append(e)
            continue
        if seg:
            e["reproduced"] = {"b": mine["b"], "se": mine["se_hc1"]}
            e["p_owner"] = mine["p_hc1"]
            e["p_wild_segment"] = mine["p_wild"]
            reg = None
        else:
            dk = "cell" if d == "cellc" else d
            Gn = row_groups(r["id"], d)
            e["groups"] = Gn
            e["reproduced"] = {"b": mine["b"], "se": mine.get("se_owner")}
            e["se_group"] = mine.get(f"se_{dk}")
            e["se_twoway"] = mine.get(f"se_2way_{dk}")
            e["p_owner"] = pv(mine["b"], mine.get("se_owner"))
            e["p_group"] = pt(mine["b"], e["se_group"], Gn) if e["se_group"] else None
            e["p_twoway"] = pt(mine["b"], e["se_twoway"], Gn) if e["se_twoway"] else None
            if r["wcr"]:
                e["p_wcr"] = mine.get(f"p_wcr_{r['wcr']}")
                e["wcr_dim"] = r["wcr"]
        e["match"] = (True if pb is None else abs(e["reproduced"]["b"] - pb) < 0.006
                      and (pse is None or abs(e["reproduced"]["se"] - pse) < 0.006))
        e["new_estimand"] = pb is None
        for tag, c in (("single", single), ("ncls", ncls)):
            if c is None:
                e[tag] = None
                continue
            sek = "se_hc1" if seg else "se_owner"
            e[tag] = {"b": c["b"], "se": c[sek]}
            if not seg:
                dk = "cell" if d == "cellc" else d
                e[tag]["se_twoway"] = c.get(f"se_2way_{dk}")
        out.append(e)
    return out


def variant_metrics(INF):
    """How the headline estimates move under each variant: same sign; significant at 0.05 when the
    published estimate is; ratio to the published estimate; SE ratios."""
    import numpy as np
    out = {}
    base = [e for e in INF if not e.get("missing") and not e["id"].startswith("coarse_")]
    sig = lambda b, se: se is not None and se > 0 and abs(b / se) > 1.959964  # noqa: E731
    for tag in ("single", "ncls"):
        xs = [e for e in base if e.get(tag)]
        pubsig = [e for e in xs if sig(e["reproduced"]["b"], e["reproduced"]["se"])]
        out[tag] = {"rows": len(xs),
                    "same_sign": sum(np.sign(e[tag]["b"]) == np.sign(e["reproduced"]["b"]) for e in xs),
                    "published_significant": len(pubsig),
                    "still_significant_same_sign": sum(sig(e[tag]["b"], e[tag]["se"]) and np.sign(e[tag]["b"])
                                                       == np.sign(e["reproduced"]["b"]) for e in pubsig),
                    "lost_significance": [e["id"] for e in pubsig if not sig(e[tag]["b"], e[tag]["se"])],
                    "median_ratio_to_published": float(np.median([e[tag]["b"] / e["reproduced"]["b"]
                                                                  for e in pubsig]))}
    xs = [e for e in base if e.get("se_twoway")]
    out["twoway"] = {"rows": len(xs),
                     "median_se_ratio_twoway_to_owner": float(np.median([e["se_twoway"] / e["reproduced"]["se"]
                                                                         for e in xs])),
                     "max_se_ratio": max((e["se_twoway"] / e["reproduced"]["se"], e["id"]) for e in xs),
                     "published_significant": sum(sig(e["reproduced"]["b"], e["reproduced"]["se"]) for e in xs),
                     "lost_significance": [e["id"] for e in xs if sig(e["reproduced"]["b"], e["reproduced"]["se"])
                                           and not sig(e["reproduced"]["b"], e["se_twoway"])],
                     "by_dim": {}}
    for d in ("cell", "cfy", "ct2", "cellc", "cls"):
        ys = [e for e in xs if e["dim"] == d]
        if ys:
            out["twoway"]["by_dim"][d] = {"rows": len(ys), "median_se_ratio": float(np.median(
                [e["se_twoway"] / e["reproduced"]["se"] for e in ys])), "max_se_ratio": float(max(
                    e["se_twoway"] / e["reproduced"]["se"] for e in ys))}
    w = [e for e in base if e.get("p_wcr") is not None]
    out["wild"] = {e["id"]: {"p_owner": e.get("p_owner"), "p_twoway": e.get("p_twoway"), "p_wild": e["p_wcr"]}
                   for e in w}
    return out


def contrast_wcr(rows):
    """Wild cluster bootstrap p for the contrasts that vary across classes (pace quadrants,
    class groups), from the pooled models."""
    res = {}
    pq = G("all", "pub", "pace", "with trend", "coef")
    if pq:
        for q in ("technology leads", "market leads", "rough"):
            c = pq.get(f"lead:{q}")
            res[f"pace: {q} minus calm"] = c
    for tag in ("proof", "renewal"):
        c = G("all", "pub", "accrue", "by_group", f"pooled_{tag}", "coef")
        if c:
            for k in ("atyp@least", "atyp@most", "lead@least", "lead@most"):
                res[f"class groups {tag}: {k.replace('@', ' ')} minus middle"] = c.get(k)
    return res


# ------------------------------------------------------------------ heterogeneity family and claims
def pattern(p, r):
    if p <= -2 and r <= -2:
        return "penalty persists"
    if p <= -2 and r > -1:
        return "penalty fades"
    if p > -2 and r <= -3:
        return "penalty appears late"
    if p >= 1.5 and r >= 1.5:
        return "benefit persists"
    if p >= 2 and r < 1:
        return "benefit fades"
    return "small"


def claims_list():
    """Every heterogeneity claim stated in main.tex / collect.tex (and the brief's segment claim).
    kind: dir (stated sign) or null (stated as not distinguishable from zero / not differing)."""
    pm, wa, pq, hb, ts, bt = PUB["pm"], PUB["wa"], PUB["pq"], PUB["hb"], PUB["ts"], PUB["bt"]
    C = []

    def add(i, label, fetch, pub, kind, sign=None, splits=("period", "owner"), dim="cell", fam=True, section=""):
        if sign is None and kind == "dir":
            sign = 1 if pub[0] > 0 else -1
        C.append({"id": i, "label": label, "fetch": fetch, "pub": pub, "kind": kind, "sign": sign, "splits": splits,
                  "dim": dim, "section": section})

    full = lambda t: (lambda s: G(s, "pub", "paperB", "full", "coef", t))  # noqa: E731
    pf = pm["full"]["coef"]
    for t, lab in (("patents:atyp", "Patents raise the value of atypicality"),
                   ("debut:atyp", "First-time filers keep less of the atypicality advantage"),
                   ("china:atyp", "Owners in China keep more of the atypicality advantage"),
                   ("site:atyp", "Site-based businesses keep more of the atypicality advantage"),
                   ("gpt:atyp", "GPT vocabulary raises the value of atypicality"),
                   ("colocation:atyp", "Co-location erodes the atypicality advantage"),
                   ("has_hub:atyp", "A theme with a hub keeps more of the atypicality advantage"),
                   ("mkt_pace:atyp", "Filing-volume growth erodes the atypicality advantage"),
                   ("platform:atyp", "Platforms keep less of the atypicality advantage"),
                   ("counsel:lead", "Counsel lowers the cost of leading"),
                   ("platform:lead", "Platforms pay more for leading"),
                   ("gpt:lead", "GPT vocabulary pays more for leading"),
                   ("tech_pace:lead", "Theme-mix turnover raises the cost of leading")):
        add(f"c3:{t}", lab, full(t), pf[t], "dir", dim=dim_of(t), section="Sections 4-6 (column 3)")
    add("c1:atyp:lead", "Atypicality and lead do not interact (column 1)",
        lambda s: G(s, "pub", "paperB", "restricted", "coef", "atyp:lead"), pm["restricted"]["coef"]["atyp:lead"],
        "null", section="Section 3")
    for t, lab in (("atyp:lead", "A filing's own lead does not change the atypicality advantage (column 3)"),
                   ("patents:lead", "Patents do not change the cost of leading"),
                   ("counsel:atyp", "Counsel does not change the value of atypicality"),
                   ("colocation:lead", "Co-location does not change the lead effect"),
                   ("in_hub", "A filer in a hub fares no differently"),
                   ("in_hub:atyp", "Being in a hub does not change the atypicality effect"),
                   ("in_hub:lead", "Being in a hub does not change the lead effect"),
                   ("boom:lead", "Booms do not change the lead effect (trend held)"),
                   ("bust:lead", "Busts do not change the lead effect (trend held)"),
                   ("imported", "An imported primary theme adds nothing once atypicality is held")):
        add(f"c3:{t}", lab, full(t), pf[t], "null", dim=dim_of(t), section="Sections 5-7 (column 3)")
    add("ren:atyp:lead", "Lead does not change the atypicality advantage at renewal",
        lambda s: G(s, "pub", "paperB", "renewal_restricted", "coef", "atyp:lead"),
        pm["renewal_restricted"]["coef"]["atyp:lead"], "null", section="Section 5")
    mo = wa["moderators"]
    add("ren:counsel:lead", "Counsel lowers the cost of leading at renewal",
        lambda s: G(s, "pub", "accrue", "moderators", "counsel", "renewal", "coef", "counsel:lead"),
        mo["counsel"]["renewal"]["counsel:lead"], "dir", section="Section 6")
    add("ren:platform:lead", "Platforms pay more for leading at renewal",
        lambda s: G(s, "pub", "accrue", "moderators", "platform", "renewal", "coef", "platform:lead"),
        mo["platform"]["renewal"]["platform:lead"], "dir", section="Section 6")
    add("ren:gpt:lead", "The extra cost for GPT vocabulary is not paid at renewal",
        lambda s: G(s, "pub", "accrue", "moderators", "gpt", "renewal", "coef", "gpt:lead"),
        mo["gpt"]["renewal"]["gpt:lead"], "null", section="Section 6")
    bp = wa["by_period"]
    for k, lo in (("lead 2008-12 minus 2002-07", "2008-2012"), ("lead 2013-18 minus 2002-07", "2013-2018")):
        add(f"period:{k}", f"The cost of leading grew: {k.replace('-', '--')}",
            lambda s, k=k: G(s, "pub", "accrue", "by_period", "pooled", "contrasts", k),
            (bp[lo]["lead"][0] - bp["2002-2007"]["lead"][0], None), "dir", splits=("owner",), section="Section 6")
    w = pq["with trend"]
    for q, kind in (("rough", "dir"), ("market leads", "dir"), ("technology leads", "null")):
        add(f"pace:{q}", f"Lead effect, {q} minus calm class-years",
            lambda s, q=q: G(s, "pub", "pace", "with trend", "coef", f"lead:{q}"),
            (w[q][0] - w["calm"][0], None), kind, dim="cfy", section="Section 5")
    h = hb["H15"]["groups"]
    add("h15:pioneer-follower", "Pioneers and early followers fail alike",
        lambda s: G(s, "pub", "h15", "contrasts", "pioneer minus early follower"),
        (-hb["H15"]["diff_pp"], hb["H15"]["se_pp"]), "null", dim="cfy", section="Sections 5, 6a")
    add("h15:follower-later", "Early followers fail more than later entrants",
        lambda s: G(s, "pub", "h15", "contrasts", "early follower minus later"),
        (-(h["early follower (2-5 years in)"]["excess_pp"] - h["later (6+ years in)"]["excess_pp"]), None),
        "dir", dim="cfy", section="Sections 5, 6a")
    bg = wa["by_group"]
    mid = bg["middle classes"]["proof"]
    for g, k in (("least", "classes where leading costs least"), ("most", "classes where leading costs most")):
        add(f"group:atyp:{g}", f"Atypicality is worth less in the {k} than in the middle classes",
            lambda s, g=g: G(s, "pub", "accrue", "by_group", "pooled_proof", "coef", f"atyp@{g}"),
            (bg[k]["proof"]["atyp"][0] - mid["atyp"][0], None), "dir", splits=("period", "owner"), section="Section 8")
        add(f"group:lead:{g}", f"Lead effect, {k} minus middle classes (the grouping itself)",
            lambda s, g=g: G(s, "pub", "accrue", "by_group", "pooled_proof", "coef", f"lead@{g}"),
            (bg[k]["proof"]["lead"][0] - mid["lead"][0], None), "dir", splits=("period", "owner"), section="Section 8")
    b34, b32 = bt["034"], bt["032"]
    bp34 = {k: v["lead"][0] for k, v in b34["by_period"].items()}
    add("bt:34:late", f"Class 34: leading costs in 2013-18 ({bp34['2013-2018']:+.1f}), not in 2002-07 "
        f"({bp34['2002-2007']:+.1f}) or 2008-12 ({bp34['2008-2012']:+.1f}); later minus earlier",
        lambda s: G(s, "pub", "bt", "034", "by_period", "late_minus_earlier", "coef", "lead@late"),
        (None, None), "dir", sign=-1, splits=("owner",), section="Section 8")
    add("bt:34:vape", "Class 34: vaping registrations survive less",
        lambda s: G(s, "pub", "bt", "034", "by_product", "coef", "e-cigarettes / vaping"),
        b34["by_product"]["e-cigarettes / vaping"]["survival"], "dir", section="Section 8")
    for k in ("e-cigarettes / vaping", "cigars", "cigarettes", "hookah / shisha"):
        add(f"bt:34:{k}", f"Class 34: leading not penalized within {k}",
            lambda s, k=k: G(s, "pub", "bt", "034", "by_product", "lead_with", k),
            b34["by_product"][k]["lead_with"], "null", section="Section 8")
    add("bt:32:beer", "Class 32: beer registrations survive more",
        lambda s: G(s, "pub", "bt", "032", "by_product", "coef", "beer"), b32["by_product"]["beer"]["survival"],
        "dir", section="Section 8")
    add("bt:32:beerlead", "Class 32: leading beer filings survive more",
        lambda s: G(s, "pub", "bt", "032", "by_product", "lead_with", "beer"), b32["by_product"]["beer"]["lead_with"],
        "dir", section="Section 8")
    # classes named in the text, at the stage(s) the pattern names (tab_classes)
    bc = wa["by_class"]
    for c, v in sorted(bc.items()):
        if "lead" not in v["proof"] or "lead" not in v["renewal"]:
            continue
        pat = pattern(v["proof"]["lead"][0], v["renewal"]["lead"][0])
        stages = {"penalty persists": ("proof", "renewal"), "penalty fades": ("proof",),
                  "penalty appears late": ("renewal",), "benefit persists": ("proof", "renewal"),
                  "benefit fades": ("proof",), "small": ()}[pat]
        for st in stages:
            add(f"class:{c}:lead:{st}", f"Class {int(c)} ({NAMES[int(c)]}): lead at the {st} ({pat})",
                lambda s, c=c, st=st: G(s, "pub", "accrue", "by_class", c, st, "coef", "lead"),
                v[st]["lead"], "dir", dim="cellc", section="Section 8, Appendix A")
        if pat == "penalty fades":
            add(f"class:{c}:lead:renewal", f"Class {int(c)} ({NAMES[int(c)]}): no lead effect at renewal",
                lambda s, c=c: G(s, "pub", "accrue", "by_class", c, "renewal", "coef", "lead"),
                v["renewal"]["lead"], "null", dim="cellc", section="Section 8, Appendix A")
    for c in ("009", "035", "038", "005", "007", "045", "001", "002"):
        add(f"class:{c}:atyp:proof", f"Class {int(c)} ({NAMES[int(c)]}): atypicality at the proof",
            lambda s, c=c: G(s, "pub", "accrue", "by_class", c, "proof", "coef", "atyp"),
            bc[c]["proof"]["atyp"], "dir", dim="cellc", section="Section 8")
    tv = ts["validation"]
    add("seg:lead~entry_debut", "Leading costs more in segments of first-time filers (brief)",
        lambda s: G(s, "pub", "seg", "wls", "lead_on_teece", "entry_debut"),
        (tv["b_lead_on_teece_scale"]["alone"]["entry_debut"]["b"], tv["b_lead_on_teece_scale"]["alone"]["entry_debut"]["se"]),
        "dir", dim="seg", section="Brief, result 4")
    add("seg:surv~platform_power", "Segments dependent on platforms survive less (brief)",
        lambda s: G(s, "pub", "seg", "wls", "surv_on_force", "platform_power"),
        (tv["a_survival_on_forces"]["alone"]["platform_power"]["b"], tv["a_survival_on_forces"]["alone"]["platform_power"]["se"]),
        "dir", dim="seg", section="Brief, result 5")
    add("seg:surv~entry_owner_growth", "Segments with fast owner growth survive less (brief)",
        lambda s: G(s, "pub", "seg", "wls", "surv_on_force", "entry_owner_growth"),
        (tv["a_survival_on_forces"]["alone"]["entry_owner_growth"]["b"], tv["a_survival_on_forces"]["alone"]["entry_owner_growth"]["se"]),
        "dir", dim="seg", section="Brief, result 5")
    return C


def pt(b, se, G):
    """Two-sided p from a t reference with G - 1 degrees of freedom (normal when G is large)."""
    if not se or se <= 0:
        return float("nan")
    if G is None or G >= 200:
        return pv(b, se)
    from scipy.stats import t as tdist
    return float(2 * tdist.sf(abs(b / se), G - 1))


def ngroups(key: str, sample: str = "all"):
    """Number of clusters of the few-cluster dimension behind a test or claim id (None if many)."""
    import re
    m = re.match(r"^class (\d{3}) (proof|renewal) ", key) or re.match(r"^class:(\d{3}):\w+:(proof|renewal)$", key)
    if m:
        return G(sample, "pub", "accrue", "by_class", m.group(1), m.group(2), "info", "clusters", "cell")
    if key.startswith(("class groups", "group:")):
        return 45
    if key.startswith(("segment", "seg:")):
        return 60
    m = re.match(r"^class (0\d\d) (survival|lead within) ", key)
    if m or key.startswith(("bt:", "class 34 lead")):
        c = "032" if ("032" in key or "bt:32" in key) else "034"
        return G(sample, "pub", "bt", c, "by_product", "info", "clusters", "cell")
    return None


def est(c, dim="cell", Gn=None):
    """b, owner SE and p (as published), two-way SE and p (t reference with G - 1 df when the group
    dimension has few clusters) from a coefficient or lincomb dict, or a segment WLS result."""
    if c is None:
        return None
    if "se_hc1" in c:
        n = c.get("n", 60)
        return {"b": c["b"], "se": c["se_hc1"], "p": c["p_hc1"], "se2": c["se_hc1"],
                "p2": pt(c["b"], c["se_hc1"], n - 1), "p_wild": c.get("p_wild")}
    dk = "cell" if dim == "cellc" else dim
    se = c.get("se_owner")
    se2 = c.get(f"se_2way_{dk}")
    out = {"b": c["b"], "se": se, "p": pv(c["b"], se), "se2": se2, "p2": pt(c["b"], se2, Gn) if se2 else None}
    for k, v in c.items():
        if k.startswith("p_wcr"):
            out["p_wild"] = v
    return out


def family():
    """Every heterogeneity test the paper reports, with its full-sample p (owner-clustered, as published)
    and two-way p (owner and the regressor's group)."""
    F = {}

    def put(key, c, dim="cell"):
        F[key] = est(c, dim, ngroups(key))
    full = G("all", "pub", "paperB", "full", "coef")
    alone = G("all", "pub", "paperB", "alone")
    for t, c in full.items():
        if ":" in t:
            put(f"col3 {t}", c, dim_of(t))
    for f, v in alone.items():
        for t in (f"{f}:atyp", f"{f}:lead"):
            put(f"alone {t}", v["coef"][t], dim_of(t))
    for m in ("counsel", "platform", "gpt"):
        for t in (f"{m}:lead", f"{m}:atyp"):
            put(f"renewal {t}", G("all", "pub", "accrue", "moderators", m, "renewal", "coef", t))
    for k, c in (G("all", "pub", "accrue", "by_period", "pooled", "contrasts") or {}).items():
        if "2008-18" not in k:
            put(f"period {k}", c)
    for q in ("technology leads", "market leads", "rough"):
        put(f"pace {q} minus calm", G("all", "pub", "pace", "with trend", "coef", f"lead:{q}"), "cfy")
    for k, c in G("all", "pub", "h15", "contrasts").items():
        put(f"h15 {k}", c, "cfy")
    for tag in ("proof", "renewal"):
        for k in ("atyp@least", "atyp@most", "lead@least", "lead@most"):
            put(f"class groups {tag} {k}", G("all", "pub", "accrue", "by_group", f"pooled_{tag}", "coef", k), "cls")
    for c, v in G("all", "pub", "accrue", "by_class").items():
        for st in ("proof", "renewal"):
            for t in ("lead", "atyp"):
                if "coef" in v[st]:
                    put(f"class {c} {st} {t}", v[st]["coef"][t], "cellc")
    for key in ("surv_on_force", "lead_on_teece"):
        for c, v in G("all", "pub", "seg", "wls", key).items():
            put(f"segment {key} {c}", v, "seg")
    b = G("all", "pub", "bt")
    put("class 34 lead 2013-18 minus earlier", b["034"]["by_period"]["late_minus_earlier"]["coef"]["lead@late"])
    for c, ks in (("034", ["e-cigarettes / vaping", "cigars", "cigarettes", "hookah / shisha"]), ("032", ["beer"])):
        for k in ks:
            put(f"class {c} survival {k}", b[c]["by_product"]["coef"][k])
            put(f"class {c} lead within {k}", b[c]["by_product"]["lead_with"][k])
    return {k: v for k, v in F.items() if v is not None}


def stage_ties():
    """Range of the stage coefficients across ways of picking the class row of a multi-class debut filing,
    against the published values."""
    T = rc.read_part("stages_ties")
    if not T:
        return None
    so = {st["stage"] + "|" + st["conditioned_on"]: st for st in PUB["so"]["stages"]}
    keys = {"Registered, of all filed": "Reached registration|filed",
            "Passed the five-year proof, of registered": "Passed the five-year proof|registered",
            "Renewed at year ten, of those that passed": "Renewed at year ten|passed the proof",
            "Filed a private-offering notice, of registered": "Filed any Form D notice|registered",
            "Listed after the offering, of those that filed one": "Listed after the round|funded"}
    picks = [k for k in T if not k.startswith("_") and k not in ("debut_multiclass", "debut_scored_in_2plus_classes")]
    out = {"debut_multiclass": T.get("debut_multiclass"), "debut_scored_in_2plus_classes":
           T.get("debut_scored_in_2plus_classes"), "picks": picks, "rows": {}}
    for lab, k in keys.items():
        for x in ("z_level", "z_lean"):
            vals = {p: T[p][lab][x]["b"] for p in picks if lab in T[p]}
            out["rows"][f"{lab}: {x}"] = {"published": so[k][x]["b_pp"], **vals,
                                          "min": min(vals.values()), "max": max(vals.values()),
                                          "se_owner_lowest": T[picks[0]][lab][x]["se_owner"]}
    return out


def composition(FAM) -> dict:
    import re
    cats = [("column-3 interactions", r"^col3 "), ("one-at-a-time interactions", r"^alone "),
            ("moderators at renewal", r"^renewal "), ("period contrasts", r"^period "),
            ("pace contrasts", r"^pace "), ("wave contrasts", r"^h15 "), ("class-group contrasts", r"^class groups "),
            ("class effects", r"^class \d{3} (proof|renewal) "), ("segment regressions", r"^segment "),
            ("product splits", r"^class (\d{3} (survival|lead within)|34 lead)")]
    return {name: sum(1 for k in FAM if re.search(rx, k)) for name, rx in cats}


def holdout(claims):
    out = []
    for c in claims:
        e = {"id": c["id"], "label": c["label"], "kind": c["kind"], "sign": c["sign"], "section": c["section"],
             "published": {"b": c["pub"][0] if isinstance(c["pub"], (list, tuple)) else c["pub"]["b"],
                           "se": (c["pub"][1] if isinstance(c["pub"], (list, tuple)) else c["pub"]["se"])}}
        e["full"] = est(c["fetch"]("all"), c["dim"], ngroups(c["id"], "all"))
        for s in ("p1", "p2", "hA", "hB"):
            split = "period" if s in ("p1", "p2") else "owner"
            e[s] = est(c["fetch"](s), c["dim"], ngroups(c["id"], s)) if split in c["splits"] else None
        for split, held in (("period", "p2"), ("owner", "hB")):
            x = e[held]
            if x is None or x["se"] is None:
                e[f"holds_{split}"] = None
                e[f"holds_{split}_2way"] = None
                continue
            if c["kind"] == "dir":
                e[f"holds_{split}"] = bool(math.copysign(1, x["b"]) == c["sign"] and x["p"] < 0.05)
                e[f"holds_{split}_2way"] = (bool(math.copysign(1, x["b"]) == c["sign"] and x["p2"] < 0.05)
                                            if x["p2"] is not None else None)
            else:
                e[f"holds_{split}"] = bool(x["p"] >= 0.05)
                e[f"holds_{split}_2way"] = bool(x["p2"] >= 0.05) if x["p2"] is not None else None
            e[f"sign_{split}"] = (bool(math.copysign(1, x["b"]) == c["sign"]) if c["kind"] == "dir" else None)
            other = e["p1" if split == "period" else "hA"]
            if other is not None and c["kind"] == "dir":
                e[f"both_halves_{split}"] = bool(e[f"holds_{split}"] and math.copysign(1, other["b"]) == c["sign"]
                                                 and other["p"] < 0.05)
        out.append(e)
    return out


def k_of_n(H, key, kind, pred=lambda e: True):
    xs = [e[key] for e in H if e["kind"] == kind and pred(e) and e.get(key) is not None]
    return {"k": int(sum(xs)), "n": len(xs)}


# ------------------------------------------------------------------ formatting
def f2(x, d=2):
    if x is None or (isinstance(x, float) and not math.isfinite(x)):
        return "---"
    s = f"{x:+.{d}f}"
    return s.replace("-", "$-$")


def fse(x, d=2):
    return "---" if x is None else f"({x:.{d}f})"


def fpc(p):
    """Compact p for narrow columns."""
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "---"
    return "$<$.001" if p < 0.001 else f"{p:.3f}".lstrip("0")


def fp(p):
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "---"
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def mdnum(x, d=2):
    return "—" if x is None else f"{x:+.{d}f}"


def main() -> int:
    rows = headline_rows()
    INF = inference(rows)
    rep_ok = [e for e in INF if not e.get("missing") and not e.get("new_estimand")
              and not e["id"].startswith("coarse_")]
    mism = [e["id"] for e in rep_ok if not e["match"]]
    FAM = family()
    praw = {k: v["p"] for k, v in FAM.items()}
    p2 = {k: (v["p2"] if v["p2"] is not None else v["p"]) for k, v in FAM.items()}
    holm_raw, bh_raw = rc.holm(praw), rc.bh(praw)
    holm_2, bh_2 = rc.holm(p2), rc.bh(p2)
    claims = claims_list()
    H = holdout(claims)
    # attach family-wide adjustments to claims where the claim is a family member
    keymap = {}
    for e in H:
        i = e["id"]
        k = None
        if i.startswith("c3:") and ":" in i[3:]:
            k = f"col3 {i[3:]}"
        elif i.startswith("ren:") and i != "ren:atyp:lead":
            k = f"renewal {i[4:]}"
        elif i.startswith("period:"):
            k = f"period {i[7:]}"
        elif i.startswith("pace:"):
            k = f"pace {i[5:]} minus calm"
        elif i == "h15:pioneer-follower":
            k = "h15 pioneer minus early follower"
        elif i == "h15:follower-later":
            k = "h15 early follower minus later"
        elif i.startswith("group:"):
            _, t, g = i.split(":")
            k = f"class groups proof {t}@{g}"
        elif i.startswith("class:"):
            _, c, t, st = i.split(":")
            k = f"class {c} {st} {t}"
        elif i.startswith("seg:"):
            a, b_ = i[4:].split("~")
            k = f"segment {'lead_on_teece' if a == 'lead' else 'surv_on_force'} {b_}"
        elif i == "bt:34:late":
            k = "class 34 lead 2013-18 minus earlier"
        elif i == "bt:34:vape":
            k = "class 034 survival e-cigarettes / vaping"
        elif i.startswith("bt:34:"):
            k = f"class 034 lead within {i[6:]}"
        elif i == "bt:32:beer":
            k = "class 032 survival beer"
        elif i == "bt:32:beerlead":
            k = "class 032 lead within beer"
        if k in FAM:
            keymap[i] = k
            e["family_key"] = k
            e["p_holm_family"] = holm_raw.get(k)
            e["p_bh_family"] = bh_raw.get(k)
            e["p_holm_family_2way"] = holm_2.get(k)
            e["p_bh_family_2way"] = bh_2.get(k)
    # published Holm within panels (column 3) for the column-3 claims
    full = G("all", "pub", "paperB", "full", "coef")
    panels = {"x_atyp": [t for t in full if t.endswith(":atyp")] + ["atyp:lead"],
              "x_lead": [t for t in full if t.endswith(":lead") and t != "atyp:lead"]}
    within = {}
    for pn, ks in panels.items():
        within.update(rc.holm({t: pv(full[t]["b"], full[t]["se_owner"]) for t in ks}))
    for e in H:
        if e["id"].startswith("c3:") and e["id"][3:] in within:
            e["p_holm_within_panel"] = within[e["id"][3:]]
    # counts: factors changing atypicality / lead after adjustment
    fac_atyp = [t for t in panels["x_atyp"] if t != "atyp:lead"]
    fac_lead = panels["x_lead"]
    counts = {}
    for tag, adj in (("within panel (published)", within),
                     ("Holm across the family", {t: holm_raw.get(f"col3 {t}") for t in fac_atyp + fac_lead}),
                     ("BH across the family", {t: bh_raw.get(f"col3 {t}") for t in fac_atyp + fac_lead}),
                     ("Holm across the family, two-way SEs", {t: holm_2.get(f"col3 {t}") for t in fac_atyp + fac_lead})):
        counts[tag] = {"x_atyp": sorted(t.split(":")[0] for t in fac_atyp if (adj.get(t) or 1) < 0.05),
                       "x_lead": sorted(t.split(":")[0] for t in fac_lead if (adj.get(t) or 1) < 0.05)}
    fam_summary = {"n_tests": len(FAM), "reject_raw_05": sum(v < 0.05 for v in praw.values()),
                   "reject_holm_05": sum(v < 0.05 for v in holm_raw.values()),
                   "reject_bh_05": sum(v < 0.05 for v in bh_raw.values()),
                   "reject_raw_05_2way": sum(v < 0.05 for v in p2.values()),
                   "reject_holm_05_2way": sum(v < 0.05 for v in holm_2.values()),
                   "reject_bh_05_2way": sum(v < 0.05 for v in bh_2.values()),
                   "composition": composition(FAM)}
    stated = [e for e in H if e.get("family_key")]
    summ = {
        "directional_held_out_period": k_of_n(H, "holds_period", "dir"),
        "directional_held_out_owner": k_of_n(H, "holds_owner", "dir"),
        "directional_held_out_period_2way": k_of_n(H, "holds_period_2way", "dir"),
        "directional_held_out_owner_2way": k_of_n(H, "holds_owner_2way", "dir"),
        "directional_both_halves_period": k_of_n(H, "both_halves_period", "dir"),
        "directional_both_halves_owner": k_of_n(H, "both_halves_owner", "dir"),
        "directional_same_sign_period": k_of_n(H, "sign_period", "dir"),
        "directional_same_sign_owner": k_of_n(H, "sign_owner", "dir"),
        "null_held_out_period": k_of_n(H, "holds_period", "null"),
        "null_held_out_owner": k_of_n(H, "holds_owner", "null"),
        "directional_nonclass_period": k_of_n(H, "holds_period", "dir", lambda e: not e["id"].startswith("class:")),
        "directional_nonclass_owner": k_of_n(H, "holds_owner", "dir", lambda e: not e["id"].startswith("class:")),
        "directional_class_period": k_of_n(H, "holds_period", "dir", lambda e: e["id"].startswith("class:")),
        "directional_class_owner": k_of_n(H, "holds_owner", "dir", lambda e: e["id"].startswith("class:")),
        "stated_directional_holm_family_05": {
            "k": sum(1 for e in stated if e["kind"] == "dir" and (e["p_holm_family"] or 1) < 0.05),
            "n": sum(1 for e in stated if e["kind"] == "dir")},
        "stated_directional_bh_family_05": {
            "k": sum(1 for e in stated if e["kind"] == "dir" and (e["p_bh_family"] or 1) < 0.05),
            "n": sum(1 for e in stated if e["kind"] == "dir")},
    }
    # split-half reliability of class effects
    rel = {}
    import numpy as np
    for split in (("hA", "hB"), ("p1", "p2")):
        for st in ("proof", "renewal"):
            for t in ("lead", "atyp"):
                xa, xb = [], []
                for c in range(1, 46):
                    a = G(split[0], "pub", "accrue", "by_class", f"{c:03d}", st, "coef", t)
                    b_ = G(split[1], "pub", "accrue", "by_class", f"{c:03d}", st, "coef", t)
                    if a and b_:
                        xa.append(a["b"]); xb.append(b_["b"])
                if len(xa) > 5:
                    rel[f"{split[0]} vs {split[1]}, {st}, {t}"] = {"r": float(np.corrcoef(xa, xb)[0, 1]),
                                                                  "classes": len(xa)}
    for t in ("lead", "atyp"):
        xa, xb = [], []
        for c in range(1, 46):
            a = G("all", "pub", "accrue", "by_class", f"{c:03d}", "proof", "coef", t)
            b_ = G("all", "pub", "accrue", "by_class", f"{c:03d}", "renewal", "coef", t)
            if a and b_:
                xa.append(a["b"]); xb.append(b_["b"])
        rel[f"full sample, proof vs renewal, {t}"] = {"r": float(np.corrcoef(xa, xb)[0, 1]), "classes": len(xa)}
    # class-level inference: how often class effects lose significance under two-way / wild bootstrap
    cl = {}
    for st in ("proof", "renewal"):
        for t in ("lead", "atyp"):
            n_o = n_2 = n_w = n = 0
            ratios = []
            for c in range(1, 46):
                x = G("all", "pub", "accrue", "by_class", f"{c:03d}", st, "coef", t)
                if not x:
                    continue
                n += 1
                n_o += pv(x["b"], x["se_owner"]) < 0.05
                n_2 += pv(x["b"], x["se_2way_cell"]) < 0.05
                n_w += (x.get("p_wcr_cell") or 1) < 0.05
                ratios.append(x["se_2way_cell"] / x["se_owner"])
            cl[f"{st} {t}"] = {"classes": n, "p05_owner": int(n_o), "p05_twoway": int(n_2), "p05_wild": int(n_w),
                               "median_se_ratio_twoway_to_owner": float(np.median(ratios)),
                               "max_se_ratio": float(np.max(ratios))}
    CW = contrast_wcr(rows)
    out = {"reproduction": {"rows": len(rep_ok), "mismatches": mism,
                            "max_abs_diff_b": max(abs(e["reproduced"]["b"] - e["published"]["b"]) for e in rep_ok),
                            "max_abs_diff_se": max(abs(e["reproduced"]["se"] - e["published"]["se"]) for e in rep_ok
                                                   if e["published"]["se"] is not None)},
           "inference": INF, "variant_metrics": variant_metrics(INF), "contrast_wild_bootstrap": CW,
           "class_level_inference": cl,
           "family": {"summary": fam_summary, "tests": {k: {**v, "p_holm": holm_raw.get(k), "p_bh": bh_raw.get(k),
                                                           "p_holm_2way": holm_2.get(k), "p_bh_2way": bh_2.get(k)}
                                                       for k, v in FAM.items()},
                      "factor_counts": counts},
           "holdout": {"claims": H, "summary": summ, "class_reliability": rel},
           "stages_meta": (rc.read_part("stages") or {}).get("_meta"),
           "stages_tie_break": stage_ties(),
           "acquisitions": {k: v for k, v in (G("all", "pub", "acq") or {}).items() if not k.startswith("_")},
           "references": REFERENCES}
    (RES / "review_robust.json").write_text(json.dumps(out, indent=1, default=float))
    write_tex_inference(INF)
    write_tex_holdout(H, summ, len(FAM))
    write_md(out)
    rc.log(f"[report] {len(INF)} headline rows ({len(mism)} not matching), {len(H)} claims, family {len(FAM)}")
    return 0


# ------------------------------------------------------------------ LaTeX
def write_tex_inference(INF):
    L = []
    panels = []
    for e in INF:
        if e["panel"] not in panels:
            panels.append(e["panel"])
    for pn in panels:
        L += [r"\begin{center}\small\setlength{\tabcolsep}{4pt}",
              r"\begin{tabular}{>{\raggedright\arraybackslash}p{4.6cm}rrrrrr}", r"\toprule",
              r"\multicolumn{7}{l}{\textbf{" + pn + r"}} \\",
              r"& Published & \multicolumn{3}{c}{Standard error or $p$} & Single-class & Class-count \\",
              r"\cmidrule(lr){3-5}",
              r"& (owner SE) & Group & Two-way & Wild $p$ & registrations & controls \\", r"\midrule"]
        for e in [x for x in INF if x["panel"] == pn]:
            if e.get("missing"):
                continue
            r = e["reproduced"]
            mark = "" if e["match"] else r"$^\dagger$"
            if e["id"].startswith("seg_"):
                g, tw, wp = "---", "---", fp(e.get("p_wild_segment"))
            else:
                g, tw, wp = fse(e.get("se_group")), fse(e.get("se_twoway")), fp(e.get("p_wcr"))
            s = e.get("single") or {}
            n = e.get("ncls") or {}
            L.append(f"{e['label']} & {f2(r['b'])} {fse(r['se'])}{mark} & {g} & {tw} & {wp} & "
                     f"{f2(s.get('b'))} {fse(s.get('se'))} & {f2(n.get('b'))} {fse(n.get('se'))} \\\\")
        L += [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    L.append(r"\begin{center}\footnotesize\begin{minipage}{0.95\textwidth}"
             r"Published: the paper's estimate re-estimated under its own specification, with the owner-clustered "
             r"standard error ($^\dagger$: differs from the published value by more than 0.005). Group: clustered by "
             r"the group at which the regressor varies --- class $\times$ registration year for atypicality, lead, "
             r"owner and description factors and the stages (class $\times$ debut year); class $\times$ filing year "
             r"for filing-volume growth, theme-mix turnover, the year types and the vocabulary waves; class $\times$ "
             r"primary theme $\times$ two-year bin of filing year for co-location, hubs and the other theme factors; "
             r"registration year within the class for class-level estimates. Two-way: owner and group "
             r"(Cameron, Gelbach and Miller 2011), each term with its own small-sample factor, negative eigenvalues "
             r"set to zero. "
             r"Wild $p$: wild cluster restricted bootstrap over the class's registration-year cells (classes, "
             r"classes' products), or a wild bootstrap over the 60 segments (segment rows, whose published "
             r"standard errors are heteroskedasticity-robust across segments); Webb weights, 999 draws. Single-class: "
             r"registrations that name one Nice class (2,531,432), percentiles as in the full frame. Class-count "
             r"controls: log number of classes and indicators for 2, 3 and 4 or more. Stage rows: one row per owner, "
             r"so the published robust standard error is the owner-clustered one. $^\ddagger$: not in the paper; the "
             r"segment relation estimated on registrations (survival on the segment's standardized score, or on lead "
             r"$\times$ score, with lead, the controls and class $\times$ registration-year fixed effects), so that "
             r"owner, segment and two-way clustering apply; wild $p$ over the 60 segments.\end{minipage}\end{center}")
    (TEX / "tab_review_robust_inference.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


FSHORT = {"counsel": "Counsel", "patents": "Patents", "debut": "First filing", "established": "25+ earlier filings",
          "itu": "Intent to use", "foreign": "Foreign owner", "china": "Owner in China", "site": "Site-based",
          "contract": "Contract", "platform": "Platform", "gpt": "GPT vocabulary", "invention": "Invention vocabulary",
          "consumer": "Consumer-category vocabulary", "imported": "Imported theme", "volatility": "Theme volatility",
          "new_demand": "Theme growth from new filers", "colocation": "Co-location", "has_hub": "Theme has a hub",
          "in_hub": "Filer in a hub", "tech_pace": "Theme-mix turnover", "mkt_pace": "Filing-volume growth",
          "trend": "Filing year", "boom": "Boom year", "bust": "Bust year", "atyp": "Atypicality", "lead": "Lead"}


def short_label(e) -> str:
    """Compact claim label for the LaTeX table (the JSON and markdown keep the full wording)."""
    i = e["id"]
    x = r" $\times$ "
    if i.startswith(("c1:", "c3:")):
        parts = i[3:].split(":")
        if parts == ["atyp", "lead"]:
            return "Atypicality" + x + "lead, column " + i[1]
        if len(parts) == 1:
            return FSHORT[parts[0]]
        return FSHORT[parts[0]] + x + ("atypicality" if parts[1] == "atyp" else "lead")
    if i == "ren:atyp:lead":
        return "Atypicality" + x + "lead, renewal"
    if i.startswith("ren:"):
        return FSHORT[i.split(":")[1]] + x + "lead, renewal"
    if i.startswith("period:"):
        return "Lead, " + i.split(" ")[1].replace("-", "--") + " minus 2002--07"
    if i.startswith("pace:"):
        return "Lead, " + i[5:] + " minus calm"
    if i == "h15:pioneer-follower":
        return "Arrival year or next minus 2--5 years"
    if i == "h15:follower-later":
        return "2--5 years minus 6+ years after arrival"
    if i.startswith("group:"):
        _, t, g = i.split(":")
        return f"{FSHORT[t]}, {'least' if g == 'least' else 'most'}-cost minus middle classes"
    if i == "bt:34:late":
        return "Class 34: lead, 2013--18 minus 2002--12"
    if i == "bt:34:vape":
        return "Class 34: vaping minus other"
    if i.startswith("bt:34:"):
        return "Class 34: lead within " + i[6:].split(" /")[0]
    if i == "bt:32:beer":
        return "Class 32: beer minus other"
    if i == "bt:32:beerlead":
        return "Class 32: lead within beer"
    if i.startswith("seg:"):
        a, b_ = i[4:].split("~")
        return {"entry_debut": "Segments: lead on first-filer share",
                "platform_power": "Segments: survival on platform use",
                "entry_owner_growth": "Segments: survival on owner growth"}[b_]
    if i.startswith("class:"):
        _, c, t, st = i.split(":")
        return f"{int(c)} {NAMES[int(c)]}: {'lead' if t == 'lead' else 'atypicality'}, {st}"
    return e["label"]


def write_tex_holdout(H, summ, n_family):
    def cell_(x, holds):
        if x is None:
            return "n.a."
        m = "" if holds is None else (r"$^{\checkmark}$" if holds else r"$^{\times}$")
        return f"{f2(x['b'], 1)} {fse(x['se'], 1)}{m}"

    def row(e):
        pb = e["published"]
        hp, bp = e.get("p_holm_family"), e.get("p_bh_family")
        adj = "---" if hp is None else f"{fpc(hp)}/{fpc(bp)}"
        lab = short_label(e).replace("&", r"\&").replace("%", r"\%")
        if e["kind"] == "null":
            lab += " (null)"
        return (f"{lab} & {f2(pb['b'], 1)} & {adj} & {cell_(e['p1'], None)} & "
                f"{cell_(e['p2'], e.get('holds_period'))} & {cell_(e['hA'], None)} & "
                f"{cell_(e['hB'], e.get('holds_owner'))} \\\\")

    head = [r"\begin{center}\small\setlength{\tabcolsep}{2.5pt}",
            r"\begin{tabular}{>{\raggedright\arraybackslash}p{3.8cm}rrrrrr}", r"\toprule",
            r"& & & \multicolumn{2}{c}{Registered} & \multicolumn{2}{c}{Owner-hash half} \\",
            r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}",
            r"Claim & Published & Holm / BH & 2002--10 & 2011--18 & A & B \\", r"\midrule"]
    tail = [r"\bottomrule", r"\end{tabular}", r"\end{center}"]
    groups = [("Claims about factors, periods, waves, pace, class groups, products and segments",
               [e for e in H if not e["id"].startswith("class:")]),
              ("Claims about named classes (Section 8 and Appendix A)", [e for e in H if e["id"].startswith("class:")])]
    L = []
    for title, es in groups:
        for i in range(0, len(es), 24):
            L += head + [r"\multicolumn{7}{l}{\emph{" + title + (r", continued" if i else "") + r"}} \\"]
            L += [row(e) for e in es[i:i + 24]] + tail
    s = summ
    L += [r"\begin{center}\small", r"\begin{tabular}{lrr}", r"\toprule",
          r"Claims holding in the held-out half & 2011--18 & Owner half B \\", r"\midrule",
          f"Directional: sign and $p<0.05$ (owner SE) & {s['directional_held_out_period']['k']} of "
          f"{s['directional_held_out_period']['n']} & {s['directional_held_out_owner']['k']} of "
          f"{s['directional_held_out_owner']['n']} \\\\",
          f"\\quad two-way SE & {s['directional_held_out_period_2way']['k']} of "
          f"{s['directional_held_out_period_2way']['n']} & {s['directional_held_out_owner_2way']['k']} of "
          f"{s['directional_held_out_owner_2way']['n']} \\\\",
          f"\\quad named classes only & {s['directional_class_period']['k']} of {s['directional_class_period']['n']} & "
          f"{s['directional_class_owner']['k']} of {s['directional_class_owner']['n']} \\\\",
          f"\\quad all other claims & {s['directional_nonclass_period']['k']} of "
          f"{s['directional_nonclass_period']['n']} & {s['directional_nonclass_owner']['k']} of "
          f"{s['directional_nonclass_owner']['n']} \\\\",
          f"Directional, in both halves & {s['directional_both_halves_period']['k']} of "
          f"{s['directional_both_halves_period']['n']} & {s['directional_both_halves_owner']['k']} of "
          f"{s['directional_both_halves_owner']['n']} \\\\",
          f"Null: $p \\ge 0.05$ & {s['null_held_out_period']['k']} of {s['null_held_out_period']['n']} & "
          f"{s['null_held_out_owner']['k']} of {s['null_held_out_owner']['n']} \\\\",
          r"\bottomrule", r"\end{tabular}",
          r"\par\footnotesize\begin{minipage}{0.95\textwidth}Estimates in points, standard errors clustered by "
          r"owner as published. Holm / BH: $p$ adjusted by Holm and by Benjamini--Hochberg across all "
          + f"{n_family}"
          + r" heterogeneity tests the paper reports (column-3 and one-at-a-time interactions, moderators at "
          r"renewal, period, pace, wave and class-group contrasts, 45 classes' lead and atypicality effects at both "
          r"tests, segment regressions, product splits). $^{\checkmark}$: the held-out half (registered 2011--18; "
          r"owner half B, the half not used to form the class groups) has the stated sign and $p<0.05$, or for a "
          r"null claim $p \ge 0.05$; $^{\times}$: it does not. n.a.: the claim compares periods. The claims were "
          r"formed on the full sample, so the split is a stability check, not a pre-registered confirmation."
          r"\end{minipage}", r"\end{center}"]
    (TEX / "tab_review_robust_holdout.tex").write_text("\n".join(L) + "\n", encoding="utf-8")


def summary_lines(out) -> list[str]:
    """Findings first, with the numbers they rest on."""
    INF = {e["id"]: e for e in out["inference"] if not e.get("missing")}
    vm, fs, s = out["variant_metrics"], out["family"]["summary"], out["holdout"]["summary"]
    rp, cl, fc = out["reproduction"], out["class_level_inference"], out["family"]["factor_counts"]
    HC = {e["id"]: e for e in out["holdout"]["claims"]}
    rel = out["holdout"]["class_reliability"]

    def v(i, tag="reproduced"):
        x = INF[i].get(tag) or {}
        return f"{x.get('b', float('nan')):+.2f} ({x.get('se', float('nan')):.2f})"

    def tw(i):
        return f"{INF[i]['se_twoway']:.2f}"

    def kn(d):
        return f"{d['k']} of {d['n']}"

    def hv(cid, half):
        x = HC[cid][half]
        return "n.a." if x is None else f"{x['b']:+.2f} ({x['se']:.2f})"

    lab = {e["id"]: e["label"].replace("$\\times$", "x").replace("\\quad ", "").replace("--", "-")
           .replace("$^\\ddagger$", "") for e in out["inference"]}
    st = out.get("stages_tie_break")
    nstage = sum(1 for e in out["inference"] if e["id"].startswith("stage_"))
    nonstage = rp["rows"] - nstage
    ok_nonstage = nonstage - sum(1 for m in rp["mismatches"] if not m.startswith("stage_"))
    acq = out.get("acquisitions") or {}
    L = ["# Paper B: the headline estimates hold on single-class registrations and under two-way clustering; the "
         "industry pattern of lead effects and several interactions do not hold across periods", ""]
    if st:
        rows = st["rows"]
        spread = max(r["max"] - r["min"] for r in rows.values())
        inside = sum(1 for r in rows.values() if r["min"] - 0.005 <= r["published"] <= r["max"] + 0.005)
        tie = (f" Re-picking the class row of the {st['debut_scored_in_2plus_classes']:,} debut filings scored in two "
               f"or more classes (lowest class, highest class, two random draws) moves the ten stage coefficients by "
               f"up to {spread:.2f} points; {inside} of the 10 published values lie within that range.")
    else:
        tie = ""
    L += ["## Summary", "",
          f"- **Reproduction.** {ok_nonstage} of the {nonstage} distinct headline coefficients outside the stages "
          f"table match the published estimate and owner-clustered SE to within 0.005 points. The stages table "
          f"matches every published sample size but not the coefficients (largest difference "
          f"{rp['max_abs_diff_b']:.2f} points): staged_outcomes_table.py keeps an owner's first scored filing with an "
          f"unstable sort, and when that filing is one multi-class application its class row, scores and fixed-effect "
          f"cell are not fixed." + tie + " The single-class version of the table has no such tie.",
          f"- **Multi-class applications.** On single-class registrations, "
          f"{vm['single']['still_significant_same_sign']} of the {vm['single']['published_significant']} headline "
          f"coefficients significant at 5% keep their sign and significance; with class-count controls, "
          f"{vm['ncls']['still_significant_same_sign']} of {vm['ncls']['published_significant']}. Column 1: atypicality "
          f"{v('col1_atyp')} published, {v('col1_atyp', 'single')} single-class, {v('col1_atyp', 'ncls')} with "
          f"class-count controls; lead {v('col1_lead')}, {v('col1_lead', 'single')}, {v('col1_lead', 'ncls')}. "
          f"Not significant on single-class registrations: " + "; ".join(lab[i] for i in vm["single"]["lost_significance"])
          + f". Atypicality in the stages table falls among single-class debut filings: passing the proof "
          f"{v('stage_Passed the five-year proof|registered_z_level')} to "
          f"{v('stage_Passed the five-year proof|registered_z_level', 'single')} per SD, renewal "
          f"{v('stage_Renewed at year ten|passed the proof_z_level')} to "
          f"{v('stage_Renewed at year ten|passed the proof_z_level', 'single')}. Two null claims fail among "
          f"single-class registrations: counsel x atypicality {v('col3_counsel:atyp', 'single')} and GPT x lead at "
          f"renewal {v('ren_gpt:lead', 'single')}.",
          f"- **Group-level clustering.** Two-way SEs (owner and the regressor's group) are a median "
          f"{vm['twoway']['median_se_ratio_twoway_to_owner']:.1f} times the published owner SEs. Column 1 "
          f"atypicality: SE {INF['col1_atyp']['reproduced']['se']:.2f} by owner, {tw('col1_atyp')} two-way; lead "
          f"{INF['col1_lead']['reproduced']['se']:.2f} and {tw('col1_lead')}. Estimates significant at 5% by owner SE "
          f"that are not under two-way SEs: " + "; ".join(lab[i] for i in vm["twoway"]["lost_significance"]) + ".",
          f"- **Regressors built on overlapping windows.** Co-location uses filers within two years either side, so "
          f"adjacent two-year bins share filers; clustered by class x theme, co-location x atypicality has SE "
          f"{INF['coarse_colocation:atyp']['se_twoway']:.2f} (two-way, p {md_p(INF['coarse_colocation:atyp']['p_twoway'])}) "
          f"and hub x atypicality {INF['coarse_has_hub:atyp']['se_twoway']:.2f} (p "
          f"{md_p(INF['coarse_has_hub:atyp']['p_twoway'])}). Filing-volume growth uses five-year windows; clustered by "
          f"class, growth x atypicality has SE {INF['coarse_mkt_pace:atyp']['se_group']:.2f} and wild bootstrap p "
          f"{md_p(INF['coarse_mkt_pace:atyp'].get('p_wcr'))} over 45 classes.",
          f"- **Few-cluster regressors.** The class-group contrast behind 'where leading pays, unusual language does "
          f"not' (atypicality in the least-cost classes minus the middle classes, "
          f"{INF['groupc_least_atyp']['reproduced']['b']:+.2f}) has owner SE {INF['groupc_least_atyp']['reproduced']['se']:.2f}, "
          f"class SE {INF['groupc_least_atyp']['se_group']:.2f} and wild bootstrap p "
          f"{md_p(INF['groupc_least_atyp'].get('p_wcr'))} over 45 classes, four of which form the least-cost group; "
          f"most-cost minus middle {INF['groupc_most_atyp']['reproduced']['b']:+.2f}, wild p "
          f"{md_p(INF['groupc_most_atyp'].get('p_wcr'))}. The pace contrasts against calm class-years: rough "
          f"{INF['pacec_rough']['reproduced']['b']:+.2f}, wild p {md_p(INF['pacec_rough'].get('p_wcr'))}; market-leads "
          f"{INF['pacec_market leads']['reproduced']['b']:+.2f}, wild p {md_p(INF['pacec_market leads'].get('p_wcr'))}. "
          f"Of the 44 class lead effects at the proof, {cl['proof lead']['p05_owner']} have p < 0.05 with owner SEs, "
          f"{cl['proof lead']['p05_twoway']} with two-way SEs and {cl['proof lead']['p05_wild']} under the wild bootstrap "
          f"over the class's registration years. Segment regressions (60 segments): wild bootstrap p "
          f"{md_p(INF['seg_entry_debut'].get('p_wild_segment'))} for the lead effect on first-time-filer share and "
          f"{md_p(INF['seg_platform_power'].get('p_wild_segment'))} for survival on platform dependence; at the "
          f"registration level the first relation is {v('segreg_entry_debut')} (wild p "
          f"{md_p(INF['segreg_entry_debut'].get('p_wcr'))}) and the second {v('segreg_platform_power')} (wild p "
          f"{md_p(INF['segreg_platform_power'].get('p_wcr'))}).",
          f"- **Correction across the family.** The paper reports {fs['n_tests']} heterogeneity tests. At 5%, "
          f"{fs['reject_raw_05']} are significant unadjusted, {fs['reject_holm_05']} after Holm and "
          f"{fs['reject_bh_05']} after Benjamini-Hochberg across the whole family (owner SEs); with two-way SEs "
          f"(t reference with G-1 degrees of freedom where clusters are few) {fs['reject_raw_05_2way']}, "
          f"{fs['reject_holm_05_2way']} and {fs['reject_bh_05_2way']}. Factors that change the value of atypicality / "
          f"of lead in column 3: {len(fc['within panel (published)']['x_atyp'])} / "
          f"{len(fc['within panel (published)']['x_lead'])} with Holm within panels as published, "
          f"{len(fc['Holm across the family']['x_atyp'])} / {len(fc['Holm across the family']['x_lead'])} with Holm "
          f"across the family, {len(fc['Holm across the family, two-way SEs']['x_atyp'])} / "
          f"{len(fc['Holm across the family, two-way SEs']['x_lead'])} with family-wide Holm and two-way SEs ("
          + ", ".join(fc['Holm across the family, two-way SEs']['x_atyp']) + " / "
          + ", ".join(fc['Holm across the family, two-way SEs']['x_lead']) + ").",
          f"- **Holdout.** Of {s['directional_held_out_owner']['n']} directional heterogeneity claims, "
          f"{s['directional_held_out_owner']['k']} have the stated sign and p < 0.05 in owner half B (the half not "
          f"used to form the class groups), {s['directional_held_out_owner_2way']['k']} with two-way SEs; "
          f"{s['directional_both_halves_owner']['k']} hold in both owner halves. In registrations of 2011-2018, "
          f"{kn(s['directional_held_out_period'])} hold, but only {kn(s['directional_both_halves_period'])} hold in "
          f"both 2002-2010 and 2011-2018. Named-class claims hold least often: {kn(s['directional_class_owner'])} in half B "
          f"and {kn(s['directional_class_period'])} in 2011-2018, against {kn(s['directional_nonclass_owner'])} and "
          f"{kn(s['directional_nonclass_period'])} for the other claims. Null claims stay null in "
          f"{kn(s['null_held_out_owner'])} (half B) and {kn(s['null_held_out_period'])} (2011-2018). The claims were "
          f"formed on the full sample, so the split is a stability check, not a confirmation.",
          f"- **Industry patterns.** Class lead effects at the proof correlate "
          f"{rel['hA vs hB, proof, lead']['r']:.2f} between owner halves and "
          f"{rel['p1 vs p2, proof, lead']['r']:.2f} between registrations of 2002-2010 and 2011-2018; class "
          f"atypicality effects correlate {rel['hA vs hB, proof, atyp']['r']:.2f} and {rel['p1 vs p2, proof, atyp']['r']:.2f}. "
          f"The published proof-renewal correlations ({rel['full sample, proof vs renewal, lead']['r']:.2f} for lead, "
          f"{rel['full sample, proof vs renewal, atyp']['r']:.2f} for atypicality) reproduce.",
          f"- **Period-specific interactions.** Counsel x lead is {hv('c3:counsel:lead', 'p1')} among registrations "
          f"of 2002-2010 and {hv('c3:counsel:lead', 'p2')} among those of 2011-2018; growth x atypicality "
          f"{hv('c3:mkt_pace:atyp', 'p1')} and {hv('c3:mkt_pace:atyp', 'p2')}; patents x atypicality "
          f"{hv('c3:patents:atyp', 'p1')} and {hv('c3:patents:atyp', 'p2')}. The published null for counsel x "
          f"atypicality ({v('col3_counsel:atyp')}) averages {hv('c3:counsel:atyp', 'p1')} and "
          f"{hv('c3:counsel:atyp', 'p2')}.", ""]
    if acq:
        a = acq.get("pub", {})
        sg = acq.get("single", {})
        L += [f"- **Acquisitions (approximation).** acquisition_rung.py cannot be rerun within the memory limit. On "
              f"the paper's frame (each owner's earliest registration filed 2009-2018, {acq.get('n_debut', 0):,} "
              f"owners, flags from teece_acquired.parquet, fifths of lead within class x registration year), the most "
              f"leading fifth of first registrations minus the most lagging: acquired "
              f"{a.get('acquired', {}).get('diff_pp', float('nan')):+.3f} points "
              f"(t {a.get('acquired', {}).get('t_two_proportion', float('nan')):.1f}; published -0.037, t -2.1), "
              f"bought by an established firm {a.get('acq_established', {}).get('diff_pp', float('nan')):+.3f} "
              f"(t {a.get('acq_established', {}).get('t_two_proportion', float('nan')):.1f}; published -0.023, t -3.1). "
              f"Single-class first registrations: {sg.get('acquired', {}).get('diff_pp', float('nan')):+.3f} "
              f"(t {sg.get('acquired', {}).get('t_two_proportion', float('nan')):.1f}) and "
              f"{sg.get('acq_established', {}).get('diff_pp', float('nan')):+.3f} "
              f"(t {sg.get('acq_established', {}).get('t_two_proportion', float('nan')):.1f}).", ""]
    L += ["## Caveats", "",
          "- Column 1 here is the published column (design controls plus the two missing-value flags m_geo and m_env "
          "of paperB_models.py): +5.43 / -2.21. review_checks.py omits the two flags and gets +5.42 / -2.19; its "
          "single-class (+4.25 / -1.89) and class-count (+4.58 / -1.86) versions therefore differ from the ones here "
          "in the second decimal.",
          "- Single-class versions keep the percentiles computed on the full frame; factors are re-centered in each sample.",
          "- With four classes on one side of the class-group contrast, the wild cluster bootstrap tends to be "
          "conservative and the analytic class-clustered SE liberal (MacKinnon and Webb 2017); the class-group "
          "results should be read with both p-values.",
          "- Bootstrap p-values from 999 draws cannot fall below 0.001, so the family-wide adjustments use analytic "
          "p-values (owner SEs as published; two-way SEs with a t reference where clusters are few).",
          "- Registrations of 2011-2018 are the larger half and weigh most in the full-sample estimates the claims "
          "were read from, so agreement in that half is weaker evidence than agreement in both halves.",
          "- Registration-level segment regressions weight segments by registrations; the published segment "
          "regressions weight them by precision. They estimate different quantities.",
          "- Holm (1979, Scandinavian Journal of Statistics 6:65-70) could not be found on Crossref (UNVERIFIED); the "
          "other method references are in review_robust.json under 'references', checked on Crossref.", ""]
    return L


def md_est(x, d=2):
    if not x:
        return "—"
    s = f"{x['b']:+.{d}f}"
    if x.get("se") is not None:
        s += f" ({x['se']:.{d}f})"
    return s


def md_p(p):
    if p is None or (isinstance(p, float) and not math.isfinite(p)):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def write_md(out):
    L = summary_lines(out)
    rp = out["reproduction"]
    L += ["## Reproduction of the published estimates", "",
          f"{rp['rows'] - len(rp['mismatches'])} of {rp['rows']} headline coefficients re-estimated under the "
          f"published specifications match the published estimate and owner-clustered SE to within 0.005 points "
          f"(largest differences {rp['max_abs_diff_b']:.4f} in an estimate, {rp['max_abs_diff_se']:.4f} in an SE)."
          + (" Not matching: " + ", ".join(rp["mismatches"]) + "." if rp["mismatches"] else ""), ""]
    L += ["## Headline coefficients: SE variants, single-class and class-count versions", "",
          "Points of survival. Group: the level at which the regressor varies (see the table note in "
          "tab_review_robust_inference.tex). Two-way: owner and group, CGM (2011). Wild p: wild cluster "
          "restricted bootstrap, Webb weights, 999 draws.", "",
          "| Estimate | Published (owner SE) | Group SE | Two-way SE | p owner | p two-way | Wild p | Single-class | "
          "Class-count controls |", "|---|---|---|---|---|---|---|---|---|"]
    for e in out["inference"]:
        if e.get("missing"):
            continue
        lab = (e["label"].replace("$\\times$", "x").replace("\\quad ", "  ").replace("--", "-")
               .replace("$^\\ddagger$", " (not in the paper)"))
        r = e["reproduced"]
        if e["id"].startswith("seg_"):
            g, t, p2, w = "—", "—", "—", md_p(e.get("p_wild_segment"))
        else:
            g = f"{e['se_group']:.2f}" if e.get("se_group") else "—"
            t = f"{e['se_twoway']:.2f}" if e.get("se_twoway") else "—"
            p2, w = md_p(e.get("p_twoway")), md_p(e.get("p_wcr"))
        L.append(f"| {lab} | {md_est(r)} | {g} | {t} | {md_p(e.get('p_owner'))} | {p2} | {w} | "
                 f"{md_est(e.get('single'))} | {md_est(e.get('ncls'))} |")
    cl = out["class_level_inference"]
    L += ["", "Class-by-class estimates (tab_classes; classes with 2,000+ registrations in the sample), number of "
          "classes with p < 0.05:", "",
          "| Estimate | Classes | Owner SE | Two-way SE (owner, reg. year) | Wild bootstrap over reg. years | "
          "Median two-way/owner SE |", "|---|---|---|---|---|---|"]
    for k, v in cl.items():
        L.append(f"| {k} | {v['classes']} | {v['p05_owner']} | {v['p05_twoway']} | {v['p05_wild']} | "
                 f"{v['median_se_ratio_twoway_to_owner']:.2f} |")
    fs = out["family"]["summary"]
    L += ["", "## The family of heterogeneity tests", "",
          f"{fs['n_tests']} tests (composition: " + ", ".join(f"{k} {v}" for k, v in fs["composition"].items() if v)
          + "). At 0.05: " + f"{fs['reject_raw_05']} unadjusted, {fs['reject_holm_05']} after Holm, "
          f"{fs['reject_bh_05']} after Benjamini-Hochberg (owner SEs); with two-way SEs "
          f"{fs['reject_raw_05_2way']}, {fs['reject_holm_05_2way']} and {fs['reject_bh_05_2way']}.", ""]
    for tag, v in out["family"]["factor_counts"].items():
        L.append(f"- Column-3 factors changing atypicality / lead, {tag}: {len(v['x_atyp'])} "
                 f"({', '.join(v['x_atyp'])}) / {len(v['x_lead'])} ({', '.join(v['x_lead'])})")
    s = out["holdout"]["summary"]
    L += ["", "## Holdout, claim by claim", "",
          "Held-out halves: registered 2011-2018, and owner-hash half B (the half combined_model.py did not use to "
          "form the class groups). Holds: stated sign and p < 0.05 (owner SE), or p >= 0.05 for a null claim.", "",
          f"- Directional claims holding in 2011-2018: {s['directional_held_out_period']['k']} of "
          f"{s['directional_held_out_period']['n']}; in owner half B: {s['directional_held_out_owner']['k']} of "
          f"{s['directional_held_out_owner']['n']} (two-way SEs: {s['directional_held_out_period_2way']['k']} of "
          f"{s['directional_held_out_period_2way']['n']}; {s['directional_held_out_owner_2way']['k']} of "
          f"{s['directional_held_out_owner_2way']['n']}).",
          f"- Named-class claims: {s['directional_class_period']['k']} of {s['directional_class_period']['n']} "
          f"(2011-2018), {s['directional_class_owner']['k']} of {s['directional_class_owner']['n']} (half B); other "
          f"claims {s['directional_nonclass_period']['k']} of {s['directional_nonclass_period']['n']} and "
          f"{s['directional_nonclass_owner']['k']} of {s['directional_nonclass_owner']['n']}.",
          f"- Null claims still null: {s['null_held_out_period']['k']} of {s['null_held_out_period']['n']} "
          f"(2011-2018), {s['null_held_out_owner']['k']} of {s['null_held_out_owner']['n']} (half B).",
          f"- Stated directional claims surviving family-wide Holm: {s['stated_directional_holm_family_05']['k']} of "
          f"{s['stated_directional_holm_family_05']['n']}; Benjamini-Hochberg: "
          f"{s['stated_directional_bh_family_05']['k']} of {s['stated_directional_bh_family_05']['n']}.", "",
          "| Claim | Kind | Published | Full (owner SE) | Holm family | BH family | 2002-10 | 2011-18 | holds | "
          "Half A | Half B | holds |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    yn = lambda v: "—" if v is None else ("yes" if v else "no")  # noqa: E731
    for e in out["holdout"]["claims"]:
        pbv = "—" if e['published']['b'] is None else f"{e['published']['b']:+.2f}"
        L.append(f"| {e['label'].replace('--', '-')} | {e['kind']} | {pbv} | {md_est(e['full'])} | "
                 f"{md_p(e.get('p_holm_family'))} | {md_p(e.get('p_bh_family'))} | {md_est(e['p1'])} | "
                 f"{md_est(e['p2'])} | {yn(e.get('holds_period'))} | {md_est(e['hA'])} | {md_est(e['hB'])} | "
                 f"{yn(e.get('holds_owner'))} |")
    L += ["", "Split-half correlation of the class effects:", ""]
    for k, v in out["holdout"]["class_reliability"].items():
        L.append(f"- {k}: r = {v['r']:.2f} ({v['classes']} classes)")
    (RES / "review_robust.md").write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
