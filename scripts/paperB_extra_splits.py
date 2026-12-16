"""Additional conditions and outcomes for "When Does It Pay to Be Early?", estimated exactly as the paper's 21 conditions.

Conditions (paperB_extra_build.py): crowd (growth of the main theme, +/- one SD), surge500 (filed into a surging theme),
copied2 (the description was copied by another applicant within two years), copier (the description repeats another applicant's
earlier text), center (within 25 miles of the class's industry center; no-location indicator added to that model).
For each, one model with lead, atypicality, the condition and its products with both, the controls and class x year fixed
effects; "with" / "without" gaps, their difference, the condition's own association with survival, and the paper's rule
(Holm over the paper's 42 tests plus these 10, and the same sign with p < 0.05 in 2002-10, 2011-18 and both applicant halves).

Also: the lead effect with theme growth held constant; entry order inside surges; survival counted as continuing when a
failed mark's applicant registered a new mark for the same goods (refile_new) or the same mark again (refile_same).
Output: paper/results/paperB_extra_splits.json
"""
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperB_early_models import AL, design, fit, lincomb, log, rc, rr, slim, two  # noqa: E402
from review_robust import col, const_arr, prod  # noqa: E402

NEW = ["crowd", "surge500", "copied2", "copier", "center"]
CONT = {"crowd"}
DIM = {"crowd": "2way_ct2", "surge500": "2way_ct2", "copied2": "2way_cell", "copier": "2way_cell", "center": "2way_cell"}
OUT = rc.RES / "paperB_extra_splits.json"
X = rc.PROC / "paperB_extra_conditions.parquet"


def p(b, se):
    return math.erfc(abs(b / se) / math.sqrt(2)) if se > 0 else 1.0


def attach(S):
    E = pl.DataFrame({"serial_number": S.serial}).join(pl.read_parquet(X), on="serial_number", how="left", maintain_order="left")
    for c in NEW + ["m_center", "surge500_first", "refile_new", "refile_same"]:
        S.D[c] = E[c].fill_null(0.0).cast(pl.Float32).to_numpy()
    s = S.D["surv"].astype(np.float32)
    S.D["surv_new"] = np.where((s == 0) & (S.D["refile_new"] > 0), 100.0, s).astype(np.float32)
    S.D["surv_any"] = np.where((s == 0) & ((S.D["refile_new"] > 0) | (S.D["refile_same"] > 0)), 100.0, s).astype(np.float32)


def run(sample):
    S = rr.Sample(sample, "pub")
    attach(S)
    m = S.model()
    out = {}
    for f in NEW:
        mu = rr.mean_of(S, f, None)
        T = rr.terms_paperB(S, None, [f]) + ([("m_center", col(S.D, "m_center"))] if f == "center" else [])
        r = fit(S, m, None, "surv", T, rr.MAIN_DIMS)
        d = "se_" + DIM[f]
        hi, lo = (1.0, -1.0) if f in CONT else (1 - mu, -mu)
        out[f] = {"mean": float(mu), "main": [r["coef"][f]["b"], r["coef"][f][d]], "lead_at_mean": [r["coef"]["lead"]["b"], r["coef"]["lead"][d]]}
        for e in ("lead", "atyp"):
            w, o = lincomb(r, {e: 1, f"{f}:{e}": hi}), lincomb(r, {e: 1, f"{f}:{e}": lo})
            c = r["coef"][f"{f}:{e}"]
            out[f][e] = {"with": [w["b"], w[d]], "without": [o["b"], o[d]], "diff": [(hi - lo) * c["b"], (hi - lo) * c[d]], "p": p(c["b"], c[d])}
        log(f"  {sample} {f}: main {out[f]['main'][0]:+.2f} lead with {out[f]['lead']['with'][0]:+.1f} without {out[f]['lead']['without'][0]:+.1f}"
            f" | atyp with {out[f]['atyp']['with'][0]:+.1f} without {out[f]['atyp']['without'][0]:+.1f}")
        del r
        gc.collect()
    if sample == "all":
        X_ = {}
        # the lead effect with theme growth held constant (no interactions)
        o, _ = two(S, terms=AL(S) + [("crowd", col(S.D, "crowd"))] + design(S))
        X_["lead_holding_growth"] = o
        o, _ = two(S, terms=AL(S) + design(S))
        X_["lead_baseline"] = o
        r = np.corrcoef(S.D["lead"].astype(np.float64), S.D["crowd"].astype(np.float64))[0, 1]
        X_["corr_lead_growth"] = float(r)
        # entry order inside surges: first year of the surge against its second and third years
        rows = np.flatnonzero(S.D["surge500"] > 0)
        rr_ = fit(S, S.sub(rows, ["cell", "ct2"]), rows, "surv", [("surge_first", const_arr(S.D["surge500_first"].astype(np.float64)))] + AL(S) + design(S),
                  ["cell", "ct2"], report=["surge_first", "atyp", "lead"])
        X_["surge_entry_order"] = {**slim(rr_), "n": int(len(rows)), "n_first": int(S.D["surge500_first"][rows].sum()),
                                   "mean_y": float(S.D["surv"][rows].astype(np.float64).mean())}
        # survival counted as continuing under a new registration of the same applicant
        for y in ("surv", "surv_new", "surv_any"):
            o, _ = two(S, y=y, terms=AL(S) + design(S))
            X_[f"outcome_{y}"] = o
        failed = np.flatnonzero(S.D["surv"] == 0)
        S.D["rf100"] = (S.D["refile_new"] * 100).astype(np.float32)
        o, _ = two(S, failed, y="rf100", terms=AL(S) + design(S))
        X_["failed_refile_new"] = o
        surv = np.flatnonzero(S.D["surv"] == 100)
        o, _ = two(S, surv, y="rf100", terms=AL(S) + design(S))
        X_["survived_refile_new"] = o
        out["_extra"] = X_
        for k, v in X_.items():
            if isinstance(v, dict) and "coef" in v:
                log(f"  {k}: " + " ".join(f"{t} {v['coef'][t]['b']:+.2f}" for t in ("lead", "atyp", "surge_first") if t in v["coef"]) + f" mean {v.get('mean_y', 0):.1f}")
    return out


if __name__ == "__main__":
    R = {s: run(s) for s in ("all", "p1", "p2", "hA", "hB")}
    old = json.loads((rc.RES / "paperB_early_splits.json").read_text())["all"]
    P = {f"{f}:{e}": old[f][e]["p"] for f in old for e in ("lead", "atyp")}
    P.update({f"new:{f}:{e}": R["all"][f][e]["p"] for f in NEW for e in ("lead", "atyp")})
    h = rc.holm(P)
    for f in NEW:
        for e in ("lead", "atyp"):
            a = R["all"][f][e]
            a["holm52"] = h[f"new:{f}:{e}"]
            a["holds"] = bool(a["holm52"] < 0.05 and all(R[s][f][e]["p"] < 0.05 and R[s][f][e]["diff"][0] * a["diff"][0] > 0 for s in ("p1", "p2", "hA", "hB")))
    R["_old_holds_after_52"] = {k: bool(h[k] < 0.05) for k in P if not k.startswith("new:")}
    OUT.write_text(json.dumps(R, indent=1, default=float))
    for e in ("lead", "atyp"):
        print("==", e)
        for f in NEW:
            a = R["all"][f][e]
            print(f"{f:9s} main {R['all'][f]['main'][0]:+5.2f} ({R['all'][f]['main'][1]:.2f}) with {a['with'][0]:+5.1f} ({a['with'][1]:.1f}) without {a['without'][0]:+5.1f} "
                  f"({a['without'][1]:.1f}) diff {a['diff'][0]:+.2f} ({a['diff'][1]:.2f}) holm {a['holm52']:.3f} | "
                  + " ".join(f"{s} {R[s][f][e]['diff'][0]:+.1f}{'*' if R[s][f][e]['p'] < .05 else ''}" for s in ("p1", "p2", "hA", "hB")) + ("  HOLDS" if a["holds"] else ""))
