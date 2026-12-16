"""Scores for multi-class applications on the goods-and-services statement of one class.

An application naming two or more Nice classes carries one statement per class. Scoring the whole text
against one class's filings counts the other classes' words as unusual, so each application is scored on the
statement of the class it is counted in (its lowest), against that class's windows on the filing day
(review_goods_win_class*.parquet, the production windows).

Covers the multi-class registrations of Paper B's frame and the multi-class first filings of its stages panel.
Steps: want | xml | score   (data/processed/statement_parts/ holds one part per archive)
Output: data/processed/statement_scores.parquet  serial_number, nice_class, kp, kf, nvocab, nchar, the statement's
primary theme (top_theme, the largest share; no tie rule needed) and the vocabulary and business-type flags of
hypothesis_battery.py matched in the statement (v_*, r_site, r_switching, r_network), so that the factors of a
multi-class registration describe the same text as its scores.
"""
from __future__ import annotations

import ctypes
import gc
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import polars as pl

ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)
REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
PARTS = PROC / "statement_parts"
WANT, OUT = PROC / "statement_want.parquet", PROC / "statement_scores.parquet"
CL = [f"{i:03d}" for i in range(1, 46)]
T, EPS = 50, 1e-12
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:7.0f}s] {m}", flush=True)


def want():
    f = pl.read_parquet(PROC / "paperB_frame_app.parquet", columns=["serial_number", "cls", "n_cls"]).filter(pl.col("n_cls") >= 2) \
        .select("serial_number", pl.col("cls").alias("nice_class"))
    p = pl.read_parquet(PROC / "paperB_stages_app.parquet", columns=["serial_number", "nice_class", "n_cls"]).filter(pl.col("n_cls") >= 2) \
        .select("serial_number", "nice_class")
    w = pl.concat([f, p]).unique()
    days = []
    for c in CL:
        g = w.filter(pl.col("nice_class") == c)
        x = pl.scan_parquet(PROC / f"tm_class{c}.parquet").select("serial_number", "filing_date").join(g.lazy(), on="serial_number", how="semi") \
            .collect(engine="streaming").unique("serial_number")
        days.append(x.with_columns(pl.lit(c).alias("nice_class"),
                                   pl.col("filing_date").str.strptime(pl.Date, "%Y%m%d", strict=False).cast(pl.Int32).alias("day"))
                    .select("serial_number", "nice_class", "day"))
    w = pl.concat(days)
    w.write_parquet(WANT)
    log(f"applications to read: {w['serial_number'].n_unique():,} (frame {f.height:,}, first filings {p.height:,})")


def _zip(a):
    from lxml import etree
    zp, part = a
    W = {}
    w = pl.read_parquet(WANT, columns=["serial_number", "nice_class"])
    for s, c in w.iter_rows():
        W.setdefault(s, set()).add(c)
    rows = []
    with zipfile.ZipFile(zp) as zf:
        for mb in zf.namelist():
            if not mb.endswith(".xml"):
                continue
            with zf.open(mb) as fh:
                for _, el in etree.iterparse(fh, events=("end",), tag="case-file", recover=True):
                    sn = (el.findtext("serial-number") or "").strip()
                    cs = W.get(sn)
                    if cs:
                        st = el.find("case-file-statements")
                        if st is not None:
                            for i, s in enumerate(st.findall("case-file-statement")):
                                tc = (s.findtext("type-code") or "").strip()
                                if tc.startswith("GS") and tc[2:5] in cs:
                                    tx = (s.findtext("text") or "").strip()
                                    if tx:
                                        rows.append((sn, i, tc, tx))
                    el.clear()
                    while el.getprevious() is not None:
                        del el.getparent()[0]
    tmp = Path(str(part) + ".tmp")
    pl.DataFrame(rows, schema={"serial_number": pl.Utf8, "pos": pl.Int32, "type_code": pl.Utf8, "text": pl.Utf8}, orient="row").write_parquet(tmp)
    os.replace(tmp, part)
    return Path(zp).name, len(rows)


def xml():
    import multiprocessing as mp
    PARTS.mkdir(exist_ok=True)
    zips = sorted((REPO / "data" / "raw").glob("apc*.zip"))
    todo = [(str(z), str(PARTS / f"{z.stem}.parquet")) for z in zips if not (PARTS / f"{z.stem}.parquet").exists()]
    log(f"{len(todo)} of {len(zips)} archives to read")
    with mp.Pool(int(os.environ.get("XML_WORKERS", "4"))) as pool:
        for i, (nm, k) in enumerate(pool.imap_unordered(_zip, todo), 1):
            if i % 10 == 0 or i == len(todo):
                log(f"  {i}/{len(todo)} {nm}: {k:,} statements")


def score():
    import joblib
    sys.path.insert(0, str(REPO / "scripts"))
    from hypothesis_battery import REGEX, VOCAB
    from sklearn.feature_extraction.text import CountVectorizer
    w = pl.read_parquet(WANT)
    m = joblib.load(PROC / "topic_model.joblib")
    vec = CountVectorizer(vocabulary=m["vocabulary"], lowercase=True, token_pattern=r"(?u)\b[a-z][a-z\-]{2,}\b", ngram_range=(1, 2))
    lda = m["lda"]
    lda.n_jobs = 1
    res, B = [], 20000
    src = pl.scan_parquet([p for p in sorted(PARTS.glob("*.parquet"))]).with_columns(pl.col("type_code").str.slice(2, 3).alias("nice_class"))
    for c in CL:
        d = src.filter(pl.col("nice_class") == c).collect(engine="streaming").unique(["serial_number", "pos", "type_code", "text"]) \
            .join(w.filter(pl.col("nice_class") == c), on=["serial_number", "nice_class"], how="inner").sort("serial_number", "pos")
        g = d.group_by("serial_number", maintain_order=True).agg(pl.col("text").str.join(" "), pl.col("day").first())
        del d
        win = pl.read_parquet(PROC / f"review_goods_win_class{c}.parquet")
        wd = win["day"].to_numpy()
        lp = np.log(np.clip(win.select([f"p{j}" for j in range(T)]).to_numpy(), EPS, None))
        lf = np.log(np.clip(win.select([f"f{j}" for j in range(T)]).to_numpy(), EPS, None))
        ok = win["ok"].to_numpy()
        for s in range(0, g.height, B):
            h = g.slice(s, B)
            X = vec.transform(h["text"].to_list())
            th = lda.transform(X)
            np.clip(th, EPS, None, out=th)
            th /= th.sum(1, keepdims=True)
            H = (th * np.log(th)).sum(1)
            dd = h["day"].to_numpy()
            ix = np.searchsorted(wd, dd, side="right") - 1
            good = ix >= 0
            good[good] &= (wd[ix[good]] == dd[good]) & ok[ix[good]]
            kp, kf = np.full(h.height, np.nan), np.full(h.height, np.nan)
            kp[good] = H[good] - (th[good] * lp[ix[good]]).sum(1)
            kf[good] = H[good] - (th[good] * lf[ix[good]]).sum(1)
            res.append(h.select("serial_number").with_columns(
                pl.lit(c).alias("nice_class"), pl.Series("kp", kp), pl.Series("kf", kf),
                pl.Series("nvocab", np.asarray(X.sum(1)).ravel().astype(np.int32)), h["text"].str.len_chars().alias("nchar"),
                pl.Series("top_theme", th.argmax(1).astype(np.int16)),
                *[h["text"].str.to_lowercase().str.contains(p).alias(f"v_{n}") for n, p in VOCAB.items()],
                *[h["text"].str.to_lowercase().str.contains(REGEX[n]).alias(f"r_{n}") for n in ("site", "switching", "network")]))
        log(f"  class {c}: {g.height:,}")
        del g, win, lp, lf
        gc.collect()
    r = pl.concat(res)
    r.write_parquet(OUT)
    log(f"scored {r.height:,} of {w.height:,}; no vocabulary {(r['nvocab'] == 0).sum():,}; no window {r['kp'].is_nan().sum():,}")


if __name__ == "__main__":
    for s in sys.argv[1:]:
        {"want": want, "xml": xml, "score": score}[s]()
