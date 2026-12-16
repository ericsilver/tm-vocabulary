"""The main estimates with the applicant as filed and with the current owner, on the same registrations and scores.

Only the owner-based inputs change: the count of earlier filings, first filings, 25+ filings, and the cluster.
The current-owner values come from data/processed/review_robust_frame_stmt.parquet.
Output: paper/results/paperB_owner_vs_applicant.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paperB_early_models import AL, col, design, fit, rc, rr, slim  # noqa: E402
from review_robust_common import MultiwayOLS  # noqa: E402

S = rr.Sample("all", "pub")
D = S.D
o = pl.read_parquet(rc.PROC / "review_robust_frame_stmt.parquet", columns=["serial_number", "owner_key", "log_owner_n", "debut", "established"])
o = pl.DataFrame({"serial_number": S.serial}).join(o, on="serial_number", how="left", maintain_order="left")
own = o["owner_key"].rank("dense").to_numpy().astype(np.int64)
out = {}
for tag, cl, cnt, deb in (("applicant", D["g_owner"], D["log_owner_n"], D["debut"]),
                          ("current_owner", own, o["log_owner_n"].to_numpy().astype(np.float32), o["debut"].to_numpy().astype(np.float32))):
    D["_cnt"] = cnt
    T = AL(S) + [(c if c != "log_owner_n" else "_cnt", col(D, c if c != "log_owner_n" else "_cnt")) for c in rc.DESIGN]
    m = MultiwayOLS(D["g_cell"], cl, {"cell": D["g_cell"]})
    r = slim(fit(S, m, None, "surv", T, ["cell"]))
    out[tag] = {"base": r["coef"], "n": r["info"]["n"], "clusters": r["info"]["clusters"]["owner"]}
    for nm, v in (("first", 1), ("later", 0)):
        ix = np.flatnonzero(deb == v)
        mm = MultiwayOLS(D["g_cell"][ix], cl[ix], {"cell": D["g_cell"][ix]})
        q = slim(fit(S, mm, ix, "surv", T, ["cell"]))
        out[tag][nm] = {"coef": q["coef"], "n": int(len(ix)), "mean": float(D["surv"][ix].mean())}
    for k, v in out[tag].items():
        c = v if k == "base" else v.get("coef") if isinstance(v, dict) else None
        if c:
            print(tag, k, {e: (round(c[e]["b"], 2), round(c[e]["se_2way_cell"], 2)) for e in ("lead", "atyp")}, None if k == "base" else (v["n"], round(v["mean"], 1)))
(rc.RES / "paperB_owner_vs_applicant.json").write_text(json.dumps(out, indent=1, default=float))
