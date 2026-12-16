"""Entry order dated by first use, holding years of prior use constant, in the paper's four subsamples (2002-10, 2011-18, applicant
halves A and B), as in paperB_extra_checks.py. Output: paper/results/paperB_first_use_halves.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_battery as hb  # noqa: E402
from paperB_early_models import const_arr, design, fit, log, rc, rr, slim  # noqa: E402


def se(v):
    return v["se_2way_ct"]   # applicant and class-theme, as in the entry-order table of the paper


def run(sample):
    S = rr.Sample(sample, "pub")
    key = pl.DataFrame({"serial_number": S.serial})
    F = key.join(pl.read_parquet(rc.PROC / "paperB_first_use.parquet"), on="serial_number", how="left", maintain_order="left")
    V = key.join(pl.read_parquet(rc.PROC / "paperB_vocab_app.parquet"), on="serial_number", how="left", maintain_order="left")
    fr = key.join(pl.read_parquet(rc.PROC / "paperB_frame_app.parquet", columns=["serial_number", "fy", "itu"]), on="serial_number", how="left",
                  maintain_order="left")
    age = fr["fy"].cast(pl.Float64).to_numpy() - F["fu"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ysa = F["ysa_fu"].cast(pl.Float64).fill_null(np.nan).to_numpy()
    ok = (S.D["anyvocab"] > 0) & F["credible"].fill_null(False).to_numpy() & np.isfinite(ysa)
    pio, fol = np.zeros(S.n), np.zeros(S.n)
    pio[ok], fol[ok] = ysa[ok] <= 1, (ysa[ok] > 1) & (ysa[ok] <= 5)
    vt = [(f"v_{n}", const_arr(V[f"v_{n}"].fill_null(False).cast(pl.Float64).to_numpy())) for n in hb.VOCAB]
    U = [(k, const_arr(np.nan_to_num(m).astype(np.float64))) for k, m in
         {"use0": age == 0, "use1": age == 1, "use2": age == 2, "use3": age == 3, "use45": (age >= 4) & (age <= 5)}.items()]
    U.append(("itu", const_arr(fr["itu"].fill_null(0).cast(pl.Float64).to_numpy())))
    P = [("pioneer", const_arr(pio)), ("follower", const_arr(fol))]
    dims = ["cell", "cfy", "ct"]
    out = {}
    for tag, rows, T in (("holding_prior_use", np.flatnonzero(ok), P + U + vt + design(S)),
                         ("no_prior_use", np.flatnonzero(ok & (age <= 0)), P + [U[-1]] + vt + design(S))):
        r = slim(fit(S, S.sub(rows, dims), rows, "surv", T, dims, report=["pioneer", "follower"]))
        c = r["coef"]
        out[tag] = {k: [c[k]["b"], c[k]["se_2way_ct"]] for k in ("pioneer", "follower")} | {"n": int(len(rows)), "n_pioneer": int(pio[rows].sum()), "coef": c}
        log(f"  {sample} {tag}: pioneer {c['pioneer']['b']:+.2f} ({se(c['pioneer']):.2f}) follower {c['follower']['b']:+.2f} ({se(c['follower']):.2f}) "
            f"n {len(rows):,} pioneers {int(pio[rows].sum()):,}")
    return out


if __name__ == "__main__":
    R = {s: run(s) for s in ("all", "p1", "p2", "hA", "hB")}
    (rc.RES / "paperB_first_use_halves.json").write_text(json.dumps(R, indent=1, default=float))
