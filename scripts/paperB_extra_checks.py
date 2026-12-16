"""Checks on two results in paperB_first_use.json and paperB_extra_splits.json.

1. Entry order by first use, holding constant how long the mark had been in use when it was filed (years from first use to
   filing: after filing, 0, 1, 2, 3, 4-5) and whether it was filed before use. A pioneer by first-use date is often an offering
   already on sale for some years before the filing, and such offerings have already survived those years.
2. Copied descriptions against descriptions no one else used (the comparison in timed_copy_outcomes.py, August), and against
   all other marks (the comparison in paperB_extra_splits.py).
Output: paper/results/paperB_extra_checks.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hypothesis_battery as hb  # noqa: E402
from paperB_early_models import AL, const_arr, design, fit, log, rc, rr, slim  # noqa: E402

S = rr.Sample("all", "pub")
D = S.D
key = pl.DataFrame({"serial_number": S.serial})
F = key.join(pl.read_parquet(rc.PROC / "paperB_first_use.parquet"), on="serial_number", how="left", maintain_order="left")
V = key.join(pl.read_parquet(rc.PROC / "paperB_vocab_app.parquet"), on="serial_number", how="left", maintain_order="left")
E = key.join(pl.read_parquet(rc.PROC / "paperB_extra_conditions.parquet"), on="serial_number", how="left", maintain_order="left")
fr = key.join(pl.read_parquet(rc.PROC / "paperB_frame_app.parquet", columns=["serial_number", "cls", "fy", "itu"]), on="serial_number", how="left",
              maintain_order="left")
R = {}


def se(v):
    return next((x for k, x in v.items() if k.startswith("se_")), None)


# 1. first use with years of prior use held
fy, fu = fr["fy"].cast(pl.Float64).to_numpy(), F["fu"].cast(pl.Float64).fill_null(np.nan).to_numpy()
age = fy - fu
cred = F["credible"].fill_null(False).to_numpy()
ysa = F["ysa_fu"].cast(pl.Float64).fill_null(np.nan).to_numpy()
av = D["anyvocab"] > 0
rows = np.flatnonzero(av & cred & np.isfinite(ysa))
vt = [(f"v_{n}", const_arr(V[f"v_{n}"].fill_null(False).cast(pl.Float64).to_numpy())) for n in hb.VOCAB]
pio, fol = np.zeros(S.n), np.zeros(S.n)
pio[rows], fol[rows] = ysa[rows] <= 1, (ysa[rows] > 1) & (ysa[rows] <= 5)
P = [("pioneer", const_arr(pio)), ("follower", const_arr(fol))]
bands = {"use0": age == 0, "use1": age == 1, "use2": age == 2, "use3": age == 3, "use45": (age >= 4) & (age <= 5)}
U = [(k, const_arr(np.nan_to_num(v).astype(np.float64))) for k, v in bands.items()] + [("itu", const_arr(fr["itu"].fill_null(0).cast(pl.Float64).to_numpy()))]
dims = ["cell", "cfy", "ct"]
R["prior_use_years"] = {k: {"n": int(v[rows].sum()), "surv": float(D["surv"][rows][v[rows]].astype(np.float64).mean())} for k, v in bands.items()}
R["prior_use_years"]["after_filing"] = {"n": int((age[rows] < 0).sum()), "surv": float(D["surv"][rows][age[rows] < 0].astype(np.float64).mean())}
R["pioneer_mean_prior_use"] = {g: float(np.nanmean(age[rows][m])) for g, m in (("pioneer", pio[rows] > 0), ("follower", fol[rows] > 0),
                                                                                  ("later", (pio[rows] == 0) & (fol[rows] == 0)))}
for tag, T in (("first_use", P + vt + design(S)), ("first_use_holding_prior_use", P + U + vt + design(S))):
    r = fit(S, S.sub(rows, dims), rows, "surv", T, dims, report=["pioneer", "follower"] + ([k for k, _ in U] if "holding" in tag else []))
    R[tag] = slim(r)
    c = R[tag]["coef"]
    log(f"  {tag}: pioneer {c['pioneer']['b']:+.2f} ({se(c['pioneer']):.2f}) follower {c['follower']['b']:+.2f} ({se(c['follower']):.2f})")
# the same, only marks filed after first use began within the year (no prior use) or filed before use
r0 = np.flatnonzero(av & cred & np.isfinite(ysa) & (age <= 0))
r = fit(S, S.sub(r0, dims), r0, "surv", P + [U[-1]] + vt + design(S), dims, report=["pioneer", "follower"])
R["first_use_no_prior_use"] = {**slim(r), "n": int(len(r0)), "n_pioneer": int(pio[r0].sum()), "n_follower": int(fol[r0].sum())}
c = R["first_use_no_prior_use"]["coef"]
log(f"  no prior use: n {len(r0):,} pioneer {c['pioneer']['b']:+.2f} ({se(c['pioneer']):.2f}) follower {c['follower']['b']:+.2f} ({se(c['follower']):.2f})")

# 2. copied descriptions against unique descriptions
dup = pl.concat([pl.read_parquet(rc.RES / "dup_flags" / f"{c:03d}.parquet", columns=["serial_number", "dupN"]).with_columns(
    pl.lit(f"{c:03d}").alias("cls")) for c in range(1, 46)])
U2 = fr.select("serial_number", "cls").join(dup, on=["serial_number", "cls"], how="left", maintain_order="left")
uniq = (U2["dupN"].fill_null(0).to_numpy() == 1)
cop = E["copied2"].fill_null(0).to_numpy() > 0
for tag, m in (("copied_vs_unique", cop | uniq), ("copied_vs_all", np.ones(S.n, dtype=bool))):
    rows = np.flatnonzero(m)
    r = fit(S, S.sub(rows, ["cell"]), rows, "surv", [("copied2", const_arr(cop.astype(np.float64)))] + AL(S) + design(S), ["cell"], report=["copied2", "lead", "atyp"])
    R[tag] = {**slim(r), "n": int(len(rows)), "n_copied": int(cop[rows].sum()), "unique_share": float(uniq.mean())}
    c = R[tag]["coef"]["copied2"]
    log(f"  {tag}: copied {c['b']:+.2f} ({se(c):.2f}) n {len(rows):,}")
    r = fit(S, S.sub(rows, ["cell"]), rows, "surv", [("copied2", const_arr(cop.astype(np.float64)))], ["cell"], report=["copied2"])
    R[tag + "_fe_only"] = slim(r)
    c = R[tag + "_fe_only"]["coef"]["copied2"]
    log(f"  {tag} (class-year only): copied {c['b']:+.2f} ({se(c):.2f})")
(rc.RES / "paperB_extra_checks.json").write_text(json.dumps(R, indent=1, default=float))
