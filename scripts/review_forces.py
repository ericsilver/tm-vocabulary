"""Relative importance of the five forces across the 60 product segments.

For each outcome (segment survival at the five-year proof relative to its
class-years; the segment's lead effect; the segment's producer gross margin)
and each measurement of the forces (the mean of the three blind language-model
ratings; the record-based scores), fits a precision-weighted regression on the
five standardized forces and reports:
  - standardized coefficients with HC1 SEs;
  - in-sample R2 and leave-one-segment-out predictive R2;
  - general dominance weights (Azen & Budescu 2003): each force's average
    increment to R2 over all subsets of the other forces, which sum to the full
    R2; with bootstrap 5-95% intervals (1,000 resamples of segments) and the
    share of resamples in which each force ranks first;
  - the correlations among the rated forces and the share of their variance on
    the first principal component (a halo check).

Weights: survival 1/se^2; lead effect 1/se^2; margin by effective number of
matched SEC firms. 60 segments (53 rated with a lead effect in ratings_compare).

Output: paper/results/review_forces.json
"""
from __future__ import annotations

import glob
import itertools
import json
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "paper" / "results"
FORCES = ["entry", "rivalry", "substitutes", "buyer", "supplier"]
RATER_ITEMS = {"entry": "entry_threat", "rivalry": "rivalry", "substitutes": "substitutes",
               "buyer": "buyer_power", "supplier": "supplier_power"}
RECORD_ITEMS = {"entry": "entry_owner_growth", "rivalry": "rivalry_owners", "substitutes": "substitutes",
                "buyer": "buyer_power", "supplier": "platform_power"}
rng = np.random.default_rng(20261031)


def wls(y, X, w):
    Xc = np.column_stack([np.ones(len(y)), X])
    sw = np.sqrt(w)
    b, *_ = np.linalg.lstsq(Xc * sw[:, None], y * sw, rcond=None)
    e = y - Xc @ b
    ybar = np.average(y, weights=w)
    r2 = 1 - np.sum(w * e ** 2) / np.sum(w * (y - ybar) ** 2)
    n, k = Xc.shape
    bread = np.linalg.inv((Xc * w[:, None]).T @ Xc)
    meat = (Xc * (w * e)[:, None]).T @ (Xc * (w * e)[:, None])
    V = bread @ meat @ bread * n / (n - k)
    return b, np.sqrt(np.diag(V)), r2


def r2_of(y, X, w):
    if X.shape[1] == 0:
        return 0.0
    return wls(y, X, w)[2]


def dominance(y, X, w):
    k = X.shape[1]
    gen = np.zeros(k)
    for j in range(k):
        others = [i for i in range(k) if i != j]
        by_size = []
        for s in range(k):
            incs = [r2_of(y, X[:, list(S) + [j]], w) - r2_of(y, X[:, list(S)], w)
                    for S in itertools.combinations(others, s)]
            by_size.append(np.mean(incs))
        gen[j] = np.mean(by_size)
    return gen


def loo_r2(y, X, w):
    pred = np.empty(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        b, _, _ = wls(y[m], X[m], w[m])
        pred[i] = b[0] + X[i] @ b[1:]
    ybar = np.average(y, weights=w)
    return 1 - np.sum(w * (y - pred) ** 2) / np.sum(w * (y - ybar) ** 2)


def analyse(y, X, w, names):
    Xs = (X - X.mean(0)) / X.std(0)
    b, se, r2 = wls(y, Xs, w)
    gen = dominance(y, Xs, w)
    boots, firsts = [], np.zeros(len(names))
    for _ in range(1000):
        ix = rng.integers(0, len(y), len(y))
        Xb = Xs[ix]
        if np.any(Xb.std(0) < 1e-9):
            continue
        g = dominance(y[ix], (Xb - Xb.mean(0)) / Xb.std(0), w[ix])
        boots.append(g)
        firsts[np.argmax(g)] += 1
    boots = np.array(boots)
    return {"n": int(len(y)), "r2": float(r2), "loo_r2": float(loo_r2(y, Xs, w)),
            "forces": {nm: {"beta_per_sd": float(b[i + 1]), "se": float(se[i + 1]),
                            "dominance_r2": float(gen[i]),
                            "dominance_share": float(gen[i] / gen.sum()) if gen.sum() > 0 else None,
                            "dominance_p05": float(np.percentile(boots[:, i], 5)),
                            "dominance_p95": float(np.percentile(boots[:, i], 95)),
                            "ranked_first_share": float(firsts[i] / len(boots))}
                       for i, nm in enumerate(names)}}


def main() -> int:
    sc = pl.read_parquet(REPO / "data" / "processed" / "segment_scores.parquet")
    sc = {int(r["seg"]): r for r in sc.to_dicts()}
    raters = {}
    for f in sorted(glob.glob(str(REPO / "paper" / "ratings" / "ratings_*.json"))):
        raters[Path(f).stem] = {r["segment"]: r for r in json.loads(Path(f).read_text(encoding="utf-8"))}
    marg = {s["seg"]: s for s in json.loads((RES / "margins_competition.json").read_text())["test2_segments"]
            ["segments"]}
    segs = sorted(sc)
    rated = {s: {f: float(np.mean([raters[r][f"S{s:02d}"][it] for r in raters])) for f, it in RATER_ITEMS.items()}
             for s in segs if all(f"S{s:02d}" in raters[r] for r in raters)}
    out = {"raters": list(raters), "notes": {
        "record_items": RECORD_ITEMS, "rater_items": RATER_ITEMS,
        "outcomes": "survival = surv_adj (w 1/se^2); lead = lead_b (w 1/se^2); margin = gm_unw x 100 (w eff_firms)"}}
    # halo check on the rated forces
    R = np.array([[rated[s][f] for f in FORCES] for s in rated])
    C = np.corrcoef(R.T)
    ev = np.linalg.eigvalsh(C)[::-1]
    out["rated_force_correlations"] = {f"{a}~{b}": float(C[i, j]) for i, a in enumerate(FORCES)
                                       for j, b in enumerate(FORCES) if j > i}
    out["rated_first_pc_share"] = float(ev[0] / ev.sum())
    for label, getx, pool in [("rated", lambda s: [rated[s][f] for f in FORCES], [s for s in segs if s in rated]),
                              ("record", lambda s: [float(sc[s][RECORD_ITEMS[f]]) for f in FORCES], segs)]:
        for oname, gety, getw, ok in [
            ("survival", lambda s: sc[s]["surv_adj"], lambda s: 1 / sc[s]["surv_adj_se"] ** 2,
             lambda s: sc[s]["surv_adj_se"] and sc[s]["surv_adj_se"] > 0),
            ("lead_effect", lambda s: sc[s]["lead_b"], lambda s: 1 / sc[s]["lead_se"] ** 2,
             lambda s: sc[s]["lead_se"] and sc[s]["lead_se"] > 0),
            ("gross_margin", lambda s: 100 * marg[s]["gm_unw"], lambda s: marg[s]["eff_firms"],
             lambda s: s in marg)]:
            ss = [s for s in pool if ok(s) and all(np.isfinite(getx(s)))]
            y = np.array([gety(s) for s in ss], float)
            X = np.array([getx(s) for s in ss], float)
            w = np.array([getw(s) for s in ss], float)
            w = w / w.mean()
            out[f"{label}:{oname}"] = analyse(y, X, w, FORCES)
            r = out[f"{label}:{oname}"]
            print(f"\n{label:7s} {oname:12s} n={r['n']} R2={r['r2']:.2f} LOO R2={r['loo_r2']:.2f}")
            for f in FORCES:
                v = r["forces"][f]
                print(f"   {f:12s} beta/SD {v['beta_per_sd']:+6.2f} ({v['se']:.2f})  dominance {v['dominance_r2']:.3f}"
                      f" [{v['dominance_p05']:.3f}, {v['dominance_p95']:.3f}]  share {100 * (v['dominance_share'] or 0):4.0f}%"
                      f"  first {100 * v['ranked_first_share']:3.0f}%")
    print("\nrated-force correlations:", {k: round(v, 2) for k, v in out["rated_force_correlations"].items()})
    print("first PC share of rated forces:", round(out["rated_first_pc_share"], 2))
    (RES / "review_forces.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
