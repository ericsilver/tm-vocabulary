"""Industry appropriability (Carnegie Mellon survey) and the value of unusual and early offerings, on applicants as filed.

Runs the models and the eleven predictions of review_cms.py on paperB_frame_app.parquet. Owner type is the applicant's:
e_reg = the applicant held a registration issued before the application's filing date; e_035 = it held a class-35
registration for retail, wholesale or distribution services issued before that date.

Output: paper/results/paperB_app_cms.json; data/processed/paperB_app_cms_frame.parquet
"""
from __future__ import annotations

import ctypes
import gc
import sys
from pathlib import Path

import polars as pl

if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import combined_model as cm  # noqa: E402
import paperB_models as pbm  # noqa: E402
import review_cms as rv  # noqa: E402

PROC, RES = cm.PROC, cm.RES
OLD = RES / "review_cms.json"
rv.OUT = RES / "paperB_app_cms.json"
rv.C_FRAME = PROC / "paperB_app_cms_frame.parquet"
rv.TEX = None
pbm.FACTORS = [f for f in pbm.FACTORS if f[0] not in ("has_hub", "in_hub", "counsel")]

_fit = rv.fit


def fit_without_counsel(d, des, g, G, terms, controls, **kw):
    """The attorney field is not a property of the filing (paperB_app_frame.py), so terms that use it are left out."""
    out = _fit(d, des, g, G, [t for t in terms if not t.startswith("counsel")], controls, **kw)
    out["coef"].update({t: None for t in ("counsel~c", "counsel~c:atyp", "counsel~c:lead")})
    return out


rv.fit = fit_without_counsel


def build():
    d = pl.read_parquet(PROC / "paperB_frame_app.parquet",
                        columns=["serial_number", "cls", "cell", "owner_key", "surv", "atyp", "lead"] + rv.DESIGN + cm.MISSING
                        + [f[0] for f in pbm.FACTORS])
    k = pl.scan_parquet(PROC / "applicant_filings.parquet").select("serial_number", "fkey", "fdate", pl.col("reg").cast(pl.Int32, strict=False).alias("rd"))
    first = k.filter(pl.col("rd") > 0).group_by("fkey").agg(pl.col("rd").min().alias("rd_any")).collect(engine="streaming")
    r35 = (pl.scan_parquet(PROC / "tm_class035.parquet").select("serial_number", pl.col("goods_services").fill_null("").str.to_lowercase()
                                                                .str.contains(rv.RETAIL).alias("retail"))
           .filter("retail").select("serial_number").unique().collect(engine="streaming"))
    r35 = (k.filter(pl.col("rd") > 0).join(r35.lazy(), on="serial_number", how="semi").group_by("fkey")
           .agg(pl.col("rd").min().alias("rd_035")).collect(engine="streaming"))
    f = k.select("serial_number", "fdate").join(d.lazy().select("serial_number"), on="serial_number", how="semi").collect(engine="streaming").unique("serial_number")
    t9 = rv.class009_rows().select("serial_number", "cls", "th_hw")
    d = (d.with_columns(pl.col("cls").cast(pl.Utf8)).join(f, on="serial_number", how="left")
         .join(first.rename({"fkey": "owner_key"}), on="owner_key", how="left").join(r35.rename({"fkey": "owner_key"}), on="owner_key", how="left")
         .join(t9, on=["serial_number", "cls"], how="left"))
    fd = pl.col("fdate").cast(pl.Int32, strict=False)
    d = d.with_columns((pl.col("rd_any") < fd).fill_null(False).cast(pl.Float32).alias("e_reg"),
                       (pl.col("rd_035") < fd).fill_null(False).cast(pl.Float32).alias("e_035")).drop("rd_any", "rd_035", "fdate", "serial_number")
    d.write_parquet(rv.C_FRAME)
    g = d.filter(pl.col("cls").is_in(rv.GOODS))
    rv.log(f"[frame] {d.height:,} rows, goods {g.height:,}; e_reg {g['e_reg'].mean():.4f}, e_035 {g['e_035'].mean():.4f}")
    return {"rows": d.height, "goods_rows": g.height, "share_e_reg_goods": float(g["e_reg"].mean()), "share_e_035_goods": float(g["e_035"].mean())}


def main():
    import json
    old = json.loads(OLD.read_text())
    res = {"crosswalk": old["crosswalk"], "frame": build()}
    gc.collect()
    rv.save_res(res)
    rv.step_cms(res, ["main", "drop009", "hw009", "droplow", "primary", "process"])
    res["predictions"] = rv.classify(res)
    rv.save_res(res)
    for p in res["predictions"]:
        rv.log(f"{p['id']:3s} {p['model']:16s} {p['term']:24s} expected {p['expected']} b {p['b']:+.2f} ({p['se_class']:.2f}) p {p['p_wcr']:.2f} {p['verdict']}")


if __name__ == "__main__":
    main()
