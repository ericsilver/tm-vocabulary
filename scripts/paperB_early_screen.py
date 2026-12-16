"""Which of the 21 factors change what atypicality and lead are worth, and do the changes replicate?

Reads the factor models of paperB_early_models.py (all factors together, each entered alone and with atypicality and lead).
A change is reported as a finding when it is significant at 5% after a Holm adjustment over the 42 interactions in the full
sample and has the same sign and p < 0.05 among registrations of 2002-2010, of 2011-2018 and in each random half of
applicants. Standard errors are two-way clustered by applicant and by the group in which the factor varies.
Output: paper/results/paperB_early_screen.json
"""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import review_robust_common as rc  # noqa: E402

PARTS = rc.PROC / "paperB_early_parts"
F = [f for f in rc.FACTORS if f not in ("has_hub", "in_hub", "counsel")]
DIM = {**{f: "2way_cell" for f in F}, **{f: "2way_ct2" for f in ("colocation", "volatility", "new_demand", "imported")},
       **{f: "2way_cfy" for f in ("mkt_pace", "tech_pace", "trend", "boom", "bust")}}


def pv(c, f):
    return math.erfc(abs(c["b"] / c["se_" + DIM[f]]) / math.sqrt(2))


def main():
    P = {s: json.loads((PARTS / f"{s}_factors.json").read_text()) for s in ("all", "p1", "p2", "hA", "hB", "single")}
    full = P["all"]["full"]["coef"]
    keys = {"main": {f: f for f in F}, "atyp": {f: f"{f}:atyp" for f in F}, "lead": {f: f"{f}:lead" for f in F}}
    hm = rc.holm({k: pv(full[k], f) for f, k in keys["main"].items()})
    hx = rc.holm({k: pv(full[k], f) for g in ("atyp", "lead") for f, k in keys[g].items()})
    out = {"n_interactions": len(hx), "means": P["all"]["full"]["means"], "rows": {}}
    for g, ks in keys.items():
        print("==", g)
        for f, k in ks.items():
            H = (hm if g == "main" else hx)[k]
            r = {"b": full[k]["b"], "se": full[k]["se_" + DIM[f]], "p": pv(full[k], f), "holm": H}
            ok = H < 0.05
            for s in ("p1", "p2", "hA", "hB"):
                c = P[s]["full"]["coef"].get(k)
                if c is None:
                    r[s], ok = None, False
                    continue
                r[s] = {"b": c["b"], "se": c["se_" + DIM[f]], "p": pv(c, f)}
                ok &= r[s]["p"] < 0.05 and c["b"] * r["b"] > 0
            r["single"] = {"b": P["single"]["full"]["coef"][k]["b"], "se": P["single"]["full"]["coef"][k]["se_" + DIM[f]]}
            a = P["all"]["alone"][f]["coef"][k]
            r["alone"] = {"b": a["b"], "se": a["se_" + DIM[f]]}
            r["holds"] = bool(ok)
            out["rows"][k] = r
            print(f"{f:12s} {r['b']:+6.2f} ({r['se']:.2f}) holm {H:.3f} | " + " ".join(
                "  --  " if r[s] is None else f"{r[s]['b']:+5.1f}{'*' if r[s]['p'] < .05 else ' '}" for s in ("p1", "p2", "hA", "hB"))
                + f" | single {r['single']['b']:+.2f} | alone {r['alone']['b']:+.2f} ({r['alone']['se']:.2f}) {'HOLDS' if ok else ''}")
    (rc.RES / "paperB_early_screen.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
