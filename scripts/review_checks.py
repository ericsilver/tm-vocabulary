"""Checks raised by the October 2026 review of Paper B.

  multiclass : does the atypicality effect survive holding the number of Nice
               classes on the application? The description scored is the whole
               application's text, compared with the filings of its lowest class,
               so goods claimed in other classes can read as imported themes; and a
               multi-class registration stays alive if any one class is maintained.
  deletions  : goods deleted after registration appear in square brackets. Among
               registrations that passed the proof, how much of the description had
               been deleted by the data date, by atypicality and lead; and survival
               redefined as passing with at most half of the description deleted.
  variance   : share of the variance in passing the proof that lies between
               classes, class-years, product segments and owners (adjusted R2 of
               each set of fixed effects; owner and class-year jointly by
               alternating projections), and the partial R2 of atypicality, lead
               and counsel within class-year.

Sample and conventions as in paperB_models.py: registrations 2002-2018, one row
per serial at its lowest class, class x registration-year fixed effects,
owner-clustered SEs, design controls (log description length, log owner filing
count, 44(e) and 66(a) bases). Atypicality and lead are centred percentiles
within class and registration year, so a coefficient is top minus bottom.

Output: paper/results/review_checks.json
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import combined_model as cm  # noqa: E402
import teece_common as tc  # noqa: E402

PROC, RES = cm.PROC, cm.RES
DESIGN = ["log_len", "log_owner_n", "basis_44e", "basis_66a"]
OUT = RES / "review_checks.json"


CACHE = PROC / "review_frame.parquet"


def load() -> pl.DataFrame:
    if CACHE.exists():
        return pl.read_parquet(CACHE)
    tc.mem_wait("load", need=3.0)
    d = pl.read_parquet(PROC / "battery_frame.parquet",
                        columns=["serial_number", "cls", "cell", "reg_year", "owner_key", "failed1", "z",
                                 "has_attorney"] + DESIGN)
    d = d.with_columns(
        (100 * (1 - pl.col("failed1").cast(pl.Float64))).alias("surv"),
        ((pl.col("z").rank("average").over("cell") - 0.5) / pl.len().over("cell") - 0.5).alias("lead"),
        pl.col("has_attorney").cast(pl.Float64).fill_null(0.0).alias("counsel"),
        *[pl.col(c).cast(pl.Float64).fill_null(0.0) for c in DESIGN]).drop("failed1", "z", "has_attorney")
    keys = d.select("serial_number", "cls")
    parts, extra = [], []
    for c in sorted(d["cls"].unique().to_list()):
        k = keys.filter(pl.col("cls") == c)
        a = (pl.scan_parquet(PROC / f"rolling_surprise_class{c}.parquet")
             .select("serial_number", "topic_kl_vs_past", "topic_kl_vs_future")
             .join(k.lazy(), on="serial_number", how="semi")
             .unique("serial_number")
             .select("serial_number", ((pl.col("topic_kl_vs_past") + pl.col("topic_kl_vs_future")) / 2)
                     .alias("atyp_raw"))
             .collect())
        parts.append(a.with_columns(pl.lit(c).alias("cls")))
        gs = pl.col("goods_services").fill_null("")
        t = (pl.scan_parquet(PROC / f"tm_class{c}.parquet")
             .select("serial_number", "nice_classes", "goods_services")
             .join(k.lazy(), on="serial_number", how="semi")
             .unique("serial_number")
             .select("serial_number",
                     pl.col("nice_classes").list.len().cast(pl.Int16).alias("n_cls"),
                     gs.str.len_chars().alias("len_all"),
                     gs.str.extract_all(r"\[[^\]]*\]").list.join("").str.len_chars().alias("len_del"))
             .collect())
        extra.append(t.with_columns(pl.lit(c).alias("cls")))
        tc.log(f"[load] class {c}: {a.height} scores, {t.height} texts")
        gc.collect()
    d = d.join(pl.concat(parts), on=["serial_number", "cls"], how="left")
    d = d.join(pl.concat(extra), on=["serial_number", "cls"], how="left")
    seg = pl.read_parquet(PROC / "theme_segments.parquet", columns=["serial_number", "cls", "seg"])
    d = d.join(seg, on=["serial_number", "cls"], how="left")
    d = d.with_columns(
        ((pl.col("atyp_raw").rank("average").over("cell") - 0.5) / pl.len().over("cell") - 0.5)
        .fill_null(0.0).alias("atyp"),
        pl.col("n_cls").fill_null(1).clip(1, 99),
        (pl.col("len_del") / pl.col("len_all").clip(1, None)).fill_null(0.0).alias("del_share"))
    d = d.with_columns(
        pl.col("n_cls").cast(pl.Float64).log().alias("log_ncls"),
        (pl.col("n_cls") == 2).cast(pl.Float64).alias("ncls2"),
        (pl.col("n_cls") == 3).cast(pl.Float64).alias("ncls3"),
        (pl.col("n_cls") >= 4).cast(pl.Float64).alias("ncls4p"),
        (pl.col("del_share") > 0).cast(pl.Float64).alias("any_del"),
        pl.when(pl.col("surv") > 50).then(100.0 * (pl.col("del_share") <= 0.5).cast(pl.Float64))
        .otherwise(0.0).alias("surv_kept_half"))
    d = d.drop("atyp_raw", "len_all", "len_del")
    d.write_parquet(CACHE)
    return d


def fit(d: pl.DataFrame, y: str, xs: list[str]) -> dict:
    des = cm.Design(d)
    X = np.column_stack([d[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
    r = des.ols(d[y].to_numpy().astype(np.float64), X, xs)
    out = {k: {"b": round(v[0], 3), "se": round(v[1], 3)} for k, v in r.items()
           if not k.startswith("_") and k not in DESIGN}
    out["_n"] = des.n
    out["_mean_y"] = float(d[y].mean())
    del des, X
    gc.collect()
    return out


def multiclass(d: pl.DataFrame) -> dict:
    d = d.with_columns((pl.col("atyp") * pl.col("lead")).alias("atyp_x_lead"))
    base = ["atyp", "lead", "atyp_x_lead"] + DESIGN
    ncls = ["log_ncls", "ncls2", "ncls3", "ncls4p"]
    out = {"share_by_n_cls": {str(k): v for k, v in
                              d.group_by(pl.col("n_cls").clip(1, 4)).agg(pl.len()).sort("n_cls").iter_rows()},
           "survival_by_n_cls": {str(k): round(v, 2) for k, v in
                                 d.group_by(pl.col("n_cls").clip(1, 4)).agg(pl.col("surv").mean())
                                 .sort("n_cls").iter_rows()},
           "atyp_pct_mean_by_n_cls": {str(k): round(v + 0.5, 3) for k, v in
                                      d.group_by(pl.col("n_cls").clip(1, 4)).agg(pl.col("atyp").mean())
                                      .sort("n_cls").iter_rows()}}
    out["all_col1"] = fit(d, "surv", base)
    out["all_col1_plus_ncls"] = fit(d, "surv", base + ncls)
    out["single_class_only"] = fit(d.filter(pl.col("n_cls") == 1), "surv", base)
    # within the multi-class rows the three count dummies sum to one: drop the first
    out["multi_class_only"] = fit(d.filter(pl.col("n_cls") >= 2), "surv", base + ["log_ncls", "ncls3", "ncls4p"])
    out["single_class_with_counsel"] = fit(d.filter(pl.col("n_cls") == 1), "surv", base + ["counsel"])
    return out


def deletions(d: pl.DataFrame) -> dict:
    d = d.with_columns((pl.col("atyp") * pl.col("lead")).alias("atyp_x_lead"),
                       (100 * pl.col("any_del")).alias("any_del100"),
                       (100 * pl.col("del_share")).alias("del_share100"))
    base = ["atyp", "lead", "atyp_x_lead"] + DESIGN
    p = d.filter(pl.col("surv") > 50)
    out = {"passed_share_with_deletion": float(p["any_del"].mean()),
           "passed_mean_deleted_share": float(p["del_share"].mean()),
           "failed_share_with_deletion": float(d.filter(pl.col("surv") < 50)["any_del"].mean())}
    dec = (p.with_columns(((pl.col("atyp") + 0.5) * 10).floor().clip(0, 9).alias("a10"))
           .group_by("a10").agg(pl.col("any_del").mean(), pl.col("del_share").mean()).sort("a10"))
    out["passed_by_atyp_decile"] = [dict(zip(dec.columns, r)) for r in dec.iter_rows()]
    out["passed_any_deletion"] = fit(p, "any_del100", base)
    out["passed_deleted_share"] = fit(p, "del_share100", base)
    out["passed_any_deletion_single_class"] = fit(p.filter(pl.col("n_cls") == 1), "any_del100", base)
    out["survival_kept_half"] = fit(d, "surv_kept_half", base)
    out["survival_kept_half_single_class"] = fit(d.filter(pl.col("n_cls") == 1), "surv_kept_half", base)
    return out


def r2_groups(y: np.ndarray, g: np.ndarray) -> tuple[float, float, int]:
    G = int(g.max()) + 1
    cnt = np.bincount(g, minlength=G)
    m = np.bincount(g, weights=y, minlength=G) / np.maximum(cnt, 1)
    sst = float(((y - y.mean()) ** 2).sum())
    ssr = float(((y - m[g]) ** 2).sum())
    n, k = len(y), int((cnt > 0).sum())
    r2 = 1 - ssr / sst
    return r2, 1 - (1 - r2) * (n - 1) / (n - k), k


def variance(d: pl.DataFrame) -> dict:
    y = d["surv"].to_numpy().astype(np.float64)
    out = {"n": len(y), "mean": float(y.mean()), "var": float(y.var())}
    groups = {"class": d["cls"], "registration_year": d["reg_year"].cast(pl.Utf8), "class_x_year": d["cell"],
              "owner": d["owner_key"]}
    ds = d.filter(pl.col("seg").is_not_null())
    for name, s in groups.items():
        r2, ar2, k = r2_groups(y, tc.codes(s))
        out[name] = {"r2": round(r2, 4), "adj_r2": round(ar2, 4), "groups": k}
    ys = ds["surv"].to_numpy().astype(np.float64)
    for name, s in {"segment": ds["seg"].cast(pl.Utf8),
                    "segment_x_year": ds.select(pl.concat_str([pl.col("seg").cast(pl.Utf8),
                                                               pl.col("reg_year").cast(pl.Utf8)],
                                                              separator="_")).to_series(),
                    "class_x_year_same_rows": ds["cell"]}.items():
        r2, ar2, k = r2_groups(ys, tc.codes(s))
        out[name] = {"r2": round(r2, 4), "adj_r2": round(ar2, 4), "groups": k, "n": len(ys)}
    # owner and class-year jointly: alternating projections on y alone
    f1, f2 = tc.codes(d["cell"]), tc.codes(d["owner_key"])
    n1, n2 = int(f1.max()) + 1, int(f2.max()) + 1
    c1 = np.maximum(np.bincount(f1, minlength=n1), 1).astype(np.float64)
    c2 = np.maximum(np.bincount(f2, minlength=n2), 1).astype(np.float64)
    r = y - y.mean()
    for it in range(200):
        prev = r.copy()
        r -= (np.bincount(f1, weights=r, minlength=n1) / c1)[f1]
        r -= (np.bincount(f2, weights=r, minlength=n2) / c2)[f2]
        if np.max(np.abs(r - prev)) < 1e-6:
            break
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - float((r ** 2).sum()) / sst
    k = n1 + n2 - 1
    out["owner_plus_class_x_year"] = {"r2": round(r2, 4),
                                      "adj_r2": round(1 - (1 - r2) * (len(y) - 1) / (len(y) - k), 4),
                                      "iterations": it + 1}
    # partial R2 within class-year of atypicality+lead, and of counsel
    des = cm.Design(d)
    yd = des.dm(y)
    sst_w = float((yd ** 2).sum())

    def partial(cols):
        X = np.column_stack([des.dm(d[c].to_numpy().astype(np.float64)) for c in cols])
        b = np.linalg.lstsq(X, yd, rcond=None)[0]
        return round(1 - float(((yd - X @ b) ** 2).sum()) / sst_w, 5)

    out["within_class_year_partial_r2"] = {"atyp_and_lead": partial(["atyp", "lead"]),
                                           "counsel": partial(["counsel"]),
                                           "design_controls": partial(DESIGN),
                                           "all_of_these": partial(["atyp", "lead", "counsel"] + DESIGN)}
    return out


def main() -> int:
    which = sys.argv[1:] or ["multiclass", "deletions", "variance"]
    d = load()
    tc.log(f"[frame] {d.height} rows, own peak {cm.peak_gb():.2f} GB")
    res = json.loads(OUT.read_text()) if OUT.exists() else {}
    for w in which:
        tc.mem_wait(w, need=2.5)
        res[w] = globals()[w](d)
        OUT.write_text(json.dumps(res, indent=1, default=float))
        tc.log(f"[done] {w}")
    print(json.dumps(res, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
