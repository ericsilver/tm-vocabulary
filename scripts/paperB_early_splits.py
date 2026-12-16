"""The lead and atypicality gaps in survival with and without each of the 21 conditions, one condition at a time.

For each condition one model on all registrations: lead, atypicality, the condition, its products with both, the controls and
class x registration-year fixed effects. "With" and "without" are the gaps (most leading minus most lagging; most atypical
minus most typical) when the condition holds and when it does not; for continuous conditions, one standard deviation above and
below the mean. The difference replicates when it is significant after a Holm adjustment over the 42 differences and has the
same sign with p < 0.05 in registrations of 2002-10, of 2011-18 and in both random halves of applicants.
Output: paper/results/paperB_early_splits.json
"""
import gc
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperB_early_models import FACTORS, fit, lincomb, log, rc, rr  # noqa: E402
from paperB_early_screen import DIM  # noqa: E402

CONT = {"volatility", "new_demand", "colocation", "tech_pace", "mkt_pace", "trend"}
OUT = rc.RES / "paperB_early_splits.json"


def p(b, se):
    return math.erfc(abs(b / se) / math.sqrt(2)) if se > 0 else 1.0


def run(sample):
    S = rr.Sample(sample, "pub")
    m = S.model()
    out = {}
    for f in FACTORS:
        if sample != "all" and np.nanstd(S.D[f].astype(np.float64)) == 0:
            continue
        mu = rr.mean_of(S, f, None)
        r = fit(S, m, None, "surv", rr.terms_paperB(S, None, [f]), rr.MAIN_DIMS)
        d = "se_" + DIM[f]
        hi, lo = (1.0, -1.0) if f in CONT else (1 - mu, -mu)
        out[f] = {"mean": float(mu)}
        for e in ("lead", "atyp"):
            w, o = lincomb(r, {e: 1, f"{f}:{e}": hi}), lincomb(r, {e: 1, f"{f}:{e}": lo})
            k = hi - lo
            c = r["coef"][f"{f}:{e}"]
            out[f][e] = {"with": [w["b"], w[d]], "without": [o["b"], o[d]], "diff": [k * c["b"], k * c[d]], "p": p(c["b"], c[d])}
        log(f"  {sample} {f}: lead with {out[f]['lead']['with'][0]:+.1f} without {out[f]['lead']['without'][0]:+.1f}")
        del r
        gc.collect()
    return out


if __name__ == "__main__":
    R = {s: run(s) for s in ("all", "p1", "p2", "hA", "hB")}
    h = rc.holm({f"{f}:{e}": R["all"][f][e]["p"] for f in FACTORS for e in ("lead", "atyp")})
    for f in FACTORS:
        for e in ("lead", "atyp"):
            a = R["all"][f][e]
            a["holm"] = h[f"{f}:{e}"]
            a["holds"] = bool(a["holm"] < 0.05 and all(f in R[s] and R[s][f][e]["p"] < 0.05 and R[s][f][e]["diff"][0] * a["diff"][0] > 0
                                                       for s in ("p1", "p2", "hA", "hB")))
    OUT.write_text(json.dumps(R, indent=1))
    for e in ("lead", "atyp"):
        print("==", e)
        for f in FACTORS:
            a = R["all"][f][e]
            print(f"{f:12s} with {a['with'][0]:+5.1f} ({a['with'][1]:.1f}) without {a['without'][0]:+5.1f} ({a['without'][1]:.1f}) diff {a['diff'][0]:+.2f} ({a['diff'][1]:.2f}) holm {a['holm']:.3f} | "
                  + " ".join(f"{s} {R[s][f][e]['diff'][0]:+.1f}{'*' if R[s][f][e]['p'] < .05 else ''}" if f in R[s] else s + " --" for s in ("p1", "p2", "hA", "hB")) + ("  HOLDS" if a["holds"] else ""))
