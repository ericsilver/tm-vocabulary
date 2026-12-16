"""Survival at the level of goods: the kept and the deleted parts of each description, scored apart.

Goods deleted from a registration after it issues appear in square brackets in
its goods/services text. The production scores (rolling_rescore_all.py) score
the whole text, brackets included. This script scores the text outside the
brackets (kept goods) and inside them (deleted goods) separately, against the
same past and future five-year windows as the full description, and compares
them with placebo splits of the same description.

Stages  (python -u scripts/review_goods.py <stage> [class ...]); run in this order
  windows  Per class: the T=50 theme mix of every filing in tm_class{C} exactly
           as rolling_rescore_all.py computes it (same vectorizer, LDA transform,
           clip at 1e-12 and renormalize), summed by filing day. Because both
           windows are unions of whole days ([d-1826, d-1] and [d+1, d+1826]),
           the past and future window means of a filing depend only on its
           filing day; they are cached per day. The full text of every filing is
           then re-scored against them and compared with the stored rolling
           scores (largest absolute difference). Two passes keep memory low: the
           mixes are spilled batch by batch to a temporary file in GOODS_TMP
           (default: the system temp folder) and read back for the rescoring.
           The texts of frame registrations with any square bracket are cached
           for the parts stage. Classes with a check file are skipped, and a run
           stops starting classes after BUDGET_MIN minutes, so reruns resume.
  xml      Multi-class registrations: one pass over the raw USPTO XML
           (data/raw/apc*.zip) keeps, for the multi-class frame registrations with
           brackets, each goods/services statement with its class (type code
           GSccc1); the statements joined in XML order equal the stored text. The
           parts stage then also scores the lowest class's own statement alone.
  events   Dated partial deletions from case_events.parquet: partial acceptance
           of the 6-year Section 8 or 71 declaration, partial acceptance at
           renewal (10-year), Section 7 partial surrender, other partial
           cancellations (Madrid partial invalidation, Board, court).
  parts    Per class: each cached description is parsed into runs inside and
           outside brackets (any depth counts as deleted; stray or unclosed
           brackets are flagged). A bracketed run followed directly by asterisked
           wording ("[ good ] * goods *") is an amendment of wording, not a
           deletion of goods, and is set aside from both parts. The kept text, the
           deleted text and placebo splits are scored with the production
           transform against the cached windows of the filing's day. Removed text
           breaks bigrams: segments that were not adjacent are joined by a token
           outside the vocabulary. Placebos, each drawn from the kept and deleted
           goods together with at least one good on each side and the vocabulary
           count closest to the actual deletion's:
             g  scattered goods (cuts at semicolons, commas and bracket
                boundaries), 3 draws -- the main placebo;
             c  whole clauses (cuts at semicolons and bracket boundaries), 3 draws;
             b  a run of consecutive goods from a random start, 2 draws.
  analyze  Joins the parts with the review frame (review_checks.py cache) and
           writes the results and the table.

Specification of the comparisons (analyze)
  Scores per part: KL past, KL future, atypicality = their mean, lead = KL past
  minus KL future; raw, and as centered percentiles (-0.5..+0.5) of the class x
  registration-year distribution of full-text production scores across the
  3,104,534 frame registrations, so a part sits on the paper's scale.
  (a) deleted minus kept, per registration; the same for each placebo split;
      net = actual difference minus the mean placebo difference. Means with
      owner-clustered SEs. Main sample: single-class registrations that passed
      the declaration, with at least one deleted run, at least one vocabulary
      term in each part and balanced brackets (the text does not say which
      class a good belongs to, so multi-class registrations are reported
      separately: whole text, and the lowest class's own statement from the
      XML). By registration period, counsel and dated stage.
  (b) the lead percentile of the description with and without its deleted goods
      (production full-text score against kept-only score), net of the same
      shift for the placebo-kept parts.
  (c) among passing registrations with deletions, the deleted share of the
      description (characters, x100) on the lead and atypicality percentiles of
      the deleted and of the kept part, with the design controls, class x
      registration-year fixed effects and owner-clustered SEs; the same with the
      placebo parts in place of the actual ones (same outcome; the placebo parts
      have the actual parts' sizes, so no part-size controls), and the
      difference (draws stacked, owner-clustered).
  Deletion timing: goods deleted within a class carry an ordinary acceptance
  code, so a deletion is placed by the filings on record: only the 6-year
  declaration, renewed since, a Section 7 amendment, a Madrid partial
  invalidation, or a Board or court cancellation.

Reads   data/processed/tm_class{C}.parquet, rolling_surprise_class{C}.parquet,
        topic_model.joblib, battery_frame.parquet, review_frame.parquet,
        theme_mix_theta.parquet (check only), case_events.parquet, data/raw/apc*.zip
Writes  data/processed/review_goods_win_class{C}.parquet    per-day window means
        data/processed/review_goods_text_class{C}.parquet   bracketed frame texts
        data/processed/review_goods_check_class{C}.json     reproduction check
        data/processed/review_goods_parts_class{C}.parquet  part scores
        data/processed/review_goods_xml_parts/, review_goods_xml.parquet,
        review_goods_events.parquet, review_goods_analysis_frame.parquet
        paper/results/review_goods.json        (review_goods.md is written by hand from it)
        paper/split/B_teece/tab_review_goods.tex
"""
from __future__ import annotations

import gc
import json
import math
import re
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import polars as pl
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from combined_model import peak_gb  # noqa: E402

PROC = REPO / "data" / "processed"
RES = REPO / "paper" / "results"
TEX = REPO / "paper" / "split" / "B_teece" / "tab_review_goods.tex"
CLASSES = [f"{i:03d}" for i in range(1, 46)]
T = 50
WDAYS = 1826
MIN_REF = 500
YEAR_LO, YEAR_HI = 1995, 2019
EPS = 1e-12
BATCH = 20_000                   # rows per text batch; some row groups average 5 KB of text per row
TOKEN = r"(?u)\b[a-z][a-z\-]{2,}\b"
SEP = " zqxsep "                 # not in the vocabulary: no unigram, and no bigram across it
N_G, N_C, N_B = 3, 3, 2          # placebo draws: scattered goods, clauses, contiguous block of goods
THETA_CHECK = ("014", "032")     # classes where the theme_mix_theta cache is checked
BUDGET_MIN = 16.0                # stop starting new classes after this many minutes

warnings.filterwarnings("ignore")


def log(m: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {m}", file=sys.stderr, flush=True)


def model():
    import joblib
    from sklearn.feature_extraction.text import CountVectorizer
    m = joblib.load(PROC / "topic_model.joblib")
    vec = CountVectorizer(vocabulary=m["vocabulary"], lowercase=True, token_pattern=TOKEN, ngram_range=(1, 2))
    lda = m["lda"]
    lda.n_jobs = 1
    assert "zqxsep" not in m["vocabulary"]
    return vec, lda


def theta_of(texts: list[str], vec, lda) -> np.ndarray:
    """Production transform: LDA mix, clipped at EPS and renormalized (float64)."""
    th = lda.transform(vec.transform(texts))
    np.clip(th, EPS, None, out=th)
    th /= th.sum(axis=1, keepdims=True)
    return th


def kl_rows(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
    Q = np.clip(Q, EPS, None)
    Q = Q / Q.sum(axis=1, keepdims=True)
    return np.einsum("ij,ij->i", P, np.log(P) - np.log(Q))


# ====================================================================== windows
def frame_serials() -> pl.DataFrame:
    return pl.read_parquet(PROC / "battery_frame.parquet", columns=["serial_number", "cls"])


DAY0 = int(np.datetime64("1800-01-01", "D").astype(np.int64))
NDAYS = int(np.datetime64("2040-01-01", "D").astype(np.int64)) - DAY0


def tmp_dir() -> Path:
    import os
    import tempfile
    p = Path(os.environ.get("GOODS_TMP", tempfile.gettempdir()))
    p.mkdir(parents=True, exist_ok=True)
    return p


def windows_class(cls: str, frame: pl.DataFrame, vec, lda) -> dict:
    """Two passes so that no class-wide n x 50 array is held in memory: pass 1
    transforms each batch, adds its theta to per-day sums and spills it to a
    temporary file; pass 2 reads the batches back and scores them against the
    windows."""
    src = PROC / f"tm_class{cls}.parquet"
    pf = pq.ParquetFile(src)
    n_all = pf.metadata.num_rows
    frs = frame.filter(pl.col("cls") == cls)["serial_number"]
    spill = tmp_dir() / f"review_goods_theta_{cls}.bin"
    S = np.zeros((NDAYS, T))
    N = np.zeros(NDAYS, dtype=np.int64)
    days_l, sers, tgt, sizes = [], [], [], []
    with open(spill, "wb") as fh:
        for rb in pf.iter_batches(batch_size=BATCH, columns=["serial_number", "filing_date", "goods_services"]):
            b = pl.from_arrow(rb).filter(
                pl.col("goods_services").is_not_null()
                & (pl.col("filing_date").fill_null("").str.len_chars() >= 8)
            ).with_columns(
                pl.col("filing_date").str.strptime(pl.Date, "%Y%m%d", strict=False).alias("fd")
            ).drop_nulls("fd")
            del rb
            m = b.height
            if m == 0:
                continue
            th = theta_of(b["goods_services"].to_list(), vec, lda)
            dd = b["fd"].to_numpy().astype("datetime64[D]").astype(np.int64) - DAY0
            for j in range(T):
                S[:, j] += np.bincount(dd, weights=th[:, j], minlength=NDAYS)
            N += np.bincount(dd, minlength=NDAYS)
            fh.write(th.tobytes())
            sizes.append(m)
            days_l.append(dd)
            sers.append(b["serial_number"])
            t = b.filter(pl.col("serial_number").is_in(frs) & pl.col("goods_services").str.contains(r"[\[\]]"))
            if t.height:
                tgt.append(t.select("serial_number", (pl.col("fd").cast(pl.Int32)).alias("day"),
                                    pl.col("goods_services").alias("text")))
            del b, th, t
    days = np.concatenate(days_l) + DAY0
    del days_l
    k = len(days)
    ser = pl.concat(sers)
    del sers
    gc.collect()

    # the two windows of every filing day, from cumulative per-day sums
    d0, d1 = int(days.min()), int(days.max())
    di = days - d0
    nd = d1 - d0 + 1
    cum = np.zeros((nd + 1, T))
    cum[1:] = np.cumsum(S[d0 - DAY0:d1 - DAY0 + 1], axis=0)
    ncum = np.zeros(nd + 1, dtype=np.int64)
    ncum[1:] = np.cumsum(N[d0 - DAY0:d1 - DAY0 + 1])
    del S, N
    ud = np.unique(di)
    lo_p = np.maximum(ud - WDAYS, 0)
    hi_f = np.minimum(ud + WDAYS + 1, nd)
    n_p = ncum[ud] - ncum[lo_p]
    n_f = ncum[hi_f] - ncum[ud + 1]
    with np.errstate(invalid="ignore", divide="ignore"):
        q_p = (cum[ud] - cum[lo_p]) / n_p[:, None]
        q_f = (cum[hi_f] - cum[ud + 1]) / n_f[:, None]
    del cum
    dayval = ud + d0
    years = dayval.astype("datetime64[D]").astype("datetime64[Y]").astype(np.int64) + 1970
    ok = ((n_p >= MIN_REF) & (n_f >= MIN_REF) & (dayval - WDAYS >= d0) & (dayval + WDAYS <= d1)
          & (years >= YEAR_LO) & (years <= YEAR_HI))
    win = pl.DataFrame({"day": dayval.astype(np.int32), "n_p": n_p, "n_f": n_f, "ok": ok,
                        **{f"p{j}": q_p[:, j] for j in range(T)}, **{f"f{j}": q_f[:, j] for j in range(T)}})
    win.write_parquet(PROC / f"review_goods_win_class{cls}.parquet")

    # full-text rescoring of every filing, compared with the stored production scores
    pos = np.searchsorted(ud, di)
    kp = np.empty(k)
    kf = np.empty(k)
    keep_rows = None
    if cls in THETA_CHECK:
        keep_rows = ser.is_in(frs).to_numpy()
        kept_theta = []
    s = 0
    with open(spill, "rb") as fh:
        for m in sizes:
            th = np.fromfile(fh, dtype=np.float64, count=m * T).reshape(m, T)
            kp[s:s + m] = kl_rows(th, q_p[pos[s:s + m]])
            kf[s:s + m] = kl_rows(th, q_f[pos[s:s + m]])
            if keep_rows is not None:
                kept_theta.append(th[keep_rows[s:s + m]])
            s += m
            del th
    spill.unlink()
    okr = ok[pos]
    kp[~okr] = np.nan
    kf[~okr] = np.nan
    mine = pl.DataFrame({"serial_number": ser, "kp": kp, "kf": kf})
    prod = pl.read_parquet(PROC / f"rolling_surprise_class{cls}.parquet",
                           columns=["serial_number", "topic_kl_vs_past", "topic_kl_vs_future", "topic_dkl"])
    j = mine.join(prod, on="serial_number", how="inner")
    both = j.filter(pl.col("kp").is_not_nan() & pl.col("topic_kl_vs_past").is_not_nan())
    jf = both.filter(pl.col("serial_number").is_in(frs))
    chk = {"cls": cls, "rows_file": n_all, "rows_scored_input": k, "rows_stored": prod.height,
           "rows_matched": j.height,
           "finite_mismatch": int(((j["kp"].is_nan()) != (j["topic_kl_vs_past"].is_nan())).sum()),
           "n_compared": both.height,
           "max_abs_diff_kl_past": float((both["kp"] - both["topic_kl_vs_past"]).abs().max() or 0.0),
           "max_abs_diff_kl_future": float((both["kf"] - both["topic_kl_vs_future"]).abs().max() or 0.0),
           "max_abs_diff_lead": float(((both["kp"] - both["kf"]) - both["topic_dkl"]).abs().max() or 0.0),
           "n_compared_frame": jf.height,
           "max_abs_diff_frame_kl_past": float((jf["kp"] - jf["topic_kl_vs_past"]).abs().max() or 0.0),
           "max_abs_diff_frame_kl_future": float((jf["kf"] - jf["topic_kl_vs_future"]).abs().max() or 0.0),
           "n_days": int(len(ud)), "n_targets": int(sum(t.height for t in tgt))}

    if keep_rows is not None:
        rows = np.flatnonzero(keep_rows)
        chk["theta_cache"] = theta_cache_check(cls, ser.filter(pl.Series(keep_rows)), np.vstack(kept_theta),
                                               di, prod, rows)
        del kept_theta

    tg = pl.concat(tgt) if tgt else pl.DataFrame(schema={"serial_number": pl.Utf8, "day": pl.Int32, "text": pl.Utf8})
    tg = tg.unique("serial_number", keep="first")
    tg.join(mine.rename({"kp": "kp_full", "kf": "kf_full"}), on="serial_number", how="left"
            ).write_parquet(PROC / f"review_goods_text_class{cls}.parquet")
    (PROC / f"review_goods_check_class{cls}.json").write_text(json.dumps(chk, indent=1))
    del days, di, kp, kf, mine, prod, j, both, q_p, q_f
    gc.collect()
    try:
        import pyarrow as pa
        pa.default_memory_pool().release_unused()
    except Exception:
        pass
    return chk


def theta_cache_check(cls, ser_sub, theta_sub, di, prod, rows_all) -> dict:
    """Does data/processed/theme_mix_theta.parquet reproduce the production scores?
    It holds the frame registrations only (float32); windows built from it omit
    every filing that never entered the frame. ser_sub/theta_sub: the class's
    frame registrations; rows_all: their row positions among all filings."""
    tc = pl.scan_parquet(PROC / "theme_mix_theta.parquet").filter(pl.col("cls") == cls).collect()
    idx = pl.DataFrame({"serial_number": ser_sub, "i": np.arange(len(ser_sub))})
    tj = tc.join(idx, on="serial_number", how="inner")
    ii = tj["i"].to_numpy()
    TC = tj.select([f"t{j}" for j in range(T)]).to_numpy().astype(np.float64)
    out = {"frame_rows": len(ii), "class_filings": int(len(di)),
           "max_abs_diff_theta": float(np.abs(TC - theta_sub[ii]).max())}
    # windows from the cache alone
    TCc = np.clip(TC, EPS, None)
    TCc /= TCc.sum(1, keepdims=True)
    d = di[rows_all[ii]]
    nd = int(di.max()) + 1
    cum = np.zeros((nd + 1, T))
    for j in range(T):
        cum[1:, j] = np.cumsum(np.bincount(d, weights=TCc[:, j], minlength=nd))
    nc = np.zeros(nd + 1, dtype=np.int64)
    nc[1:] = np.cumsum(np.bincount(d, minlength=nd))
    lo = np.maximum(d - WDAYS, 0)
    hi = np.minimum(d + WDAYS + 1, nd)
    with np.errstate(invalid="ignore", divide="ignore"):
        qp = (cum[d] - cum[lo]) / (nc[d] - nc[lo])[:, None]
        qf = (cum[hi] - cum[d + 1]) / (nc[hi] - nc[d + 1])[:, None]
    kp = kl_rows(TCc, qp)
    kf = kl_rows(TCc, qf)
    c = pl.DataFrame({"serial_number": tj["serial_number"], "kp": kp, "kf": kf}).join(
        prod, on="serial_number", how="inner").filter(pl.col("topic_kl_vs_past").is_not_nan()
                                                      & pl.col("kp").is_finite() & pl.col("kf").is_finite())
    dp = (c["kp"] - c["topic_kl_vs_past"]).abs()
    df_ = (c["kf"] - c["topic_kl_vs_future"]).abs()
    out.update({"n_compared": c.height, "max_abs_diff_kl_past": float(dp.max()),
                "median_abs_diff_kl_past": float(dp.median()), "max_abs_diff_kl_future": float(df_.max()),
                "median_abs_diff_kl_future": float(df_.median()),
                "corr_lead": float(np.corrcoef((c["kp"] - c["kf"]).to_numpy(), c["topic_dkl"].to_numpy())[0, 1]),
                "median_stored_kl_past": float(c["topic_kl_vs_past"].median())})
    return out


def stage_windows(classes: list[str]) -> None:
    vec, lda = model()
    frame = frame_serials()
    t0 = time.time()
    for cls in classes:
        if (PROC / f"review_goods_check_class{cls}.json").exists():
            continue
        if (time.time() - t0) / 60 > BUDGET_MIN:
            log(f"[windows] time budget reached before class {cls}; rerun to continue")
            break
        t1 = time.time()
        chk = windows_class(cls, frame, vec, lda)
        log(f"[windows] {cls}: {chk['rows_scored_input']:,} filings, {chk['n_targets']:,} targets, "
            f"max|d| past {chk['max_abs_diff_kl_past']:.2e} future {chk['max_abs_diff_kl_future']:.2e}, "
            f"finite mismatch {chk['finite_mismatch']}, {time.time() - t1:.0f}s, peak {peak_gb():.2f} GB")


# ====================================================================== parsing
RUN = re.compile(r"[\[\]]|[^\[\]]+")
STAR_NEXT = re.compile(r"^[\s,;:.]*\*")
WORD = re.compile(TOKEN)


def segments(s: str):
    """Runs of text with status 0 kept / 1 deleted (inside brackets, any depth) /
    2 replaced wording (a bracketed run followed directly by asterisked new wording).
    Also returns the count of stray closing brackets and whether a bracket is left open."""
    segs, depth, stray, buf = [], 0, 0, []
    for m in RUN.finditer(s):
        t = m.group(0)
        if t == "[":
            if depth == 0 and buf:
                segs.append(["".join(buf), 0]); buf = []
            depth += 1
        elif t == "]":
            if depth == 0:
                stray += 1
                continue
            depth -= 1
            if depth == 0:
                segs.append(["".join(buf), 1]); buf = []
        else:
            buf.append(t)
    unclosed = depth > 0
    if buf:
        segs.append(["".join(buf), 1 if unclosed else 0])
    for i in range(len(segs) - 1):
        if segs[i][1] == 1 and segs[i + 1][1] == 0 and STAR_NEXT.match(segs[i + 1][0]):
            segs[i][1] = 2
    return segs, stray, unclosed


def max_depth(s: str) -> int:
    d = mx = 0
    for m in RUN.finditer(s):
        t = m.group(0)
        if t == "[":
            d += 1
            mx = max(mx, d)
        elif t == "]":
            d = max(d - 1, 0)
    return mx


def items_of(segs, cut: re.Pattern):
    """Token-bearing items in text order: (text, status). Items without a word
    token are dropped, since they carry no unigram and break no bigram."""
    out = []
    for txt, st in segs:
        for piece in cut.split(txt):
            if WORD.search(piece.lower()):
                out.append((piece, st))
    return out


def join_items(texts: list[str], chosen: np.ndarray) -> str:
    """Chosen items in order; adjacent items joined by a space (bigrams kept as in
    the description), non-adjacent ones by the out-of-vocabulary separator."""
    parts, prev = [], -2
    for i in np.flatnonzero(chosen):
        if parts:
            parts.append(" " if i == prev + 1 else SEP)
        parts.append(texts[i])
        prev = i
    return "".join(parts)


CUT_G = re.compile(r"[;,]")
CUT_C = re.compile(r";")


def placebo(texts, status, feats, ndraw, rng, block: bool = False):
    """Pseudo-deletions drawn from the kept and deleted items together, at least
    one item on each side, with the vocabulary count closest to the actual
    deletion's. Scattered (block=False): a random set of items. Block: a run of
    consecutive items from a random start, wrapping at the end. Returns a list of
    (pseudo-deleted text, pseudo-kept text, vocabulary count) per draw."""
    pool = np.flatnonzero(status != 2)
    m = len(pool)
    out = []
    if m < 2:
        return [(None, None, 0)] * ndraw
    target = feats[status == 1].sum()
    for _ in range(ndraw):
        if block:
            s = int(rng.integers(0, m))
            seq = pool[(s + np.arange(m)) % m]
        else:
            seq = rng.permutation(pool)
        cs = np.cumsum(feats[seq])[: m - 1]
        k = int(np.argmin(np.abs(cs - target))) + 1
        ch = np.zeros(len(texts), dtype=bool)
        ch[seq[:k]] = True
        rest = np.zeros(len(texts), dtype=bool)
        rest[pool] = True
        rest &= ~ch
        out.append((join_items(texts, ch), join_items(texts, rest), int(cs[k - 1])))
    return out


def item_features(lists: list[list[str]], vec) -> list[np.ndarray]:
    """Vocabulary count of every item, vectorized in one pass."""
    flat = [t for L in lists for t in L]
    f = np.asarray(vec.transform(flat).sum(1)).ravel() if flat else np.zeros(0)
    out, s = [], 0
    for L in lists:
        out.append(f[s:s + len(L)])
        s += len(L)
    return out


def parts_frame(tg: pl.DataFrame, vec, rng) -> tuple[pl.DataFrame, dict]:
    """Parse targets and build every text to be scored. Returns the per-target
    descriptors and a dict of text lists keyed by part name."""
    names = ["full", "kept", "del"] + [f"{p}{s}{j}" for p, n in (("g", N_G), ("c", N_C), ("b", N_B))
                                       for j in range(n) for s in ("d", "k")]
    rows, texts = [], {k: [] for k in names}
    sers, raw = tg["serial_number"].to_list(), tg["text"].to_list()
    parsed = [segments(s) for s in raw]
    IG = [items_of(p[0], CUT_G) for p in parsed]
    IC = [items_of(p[0], CUT_C) for p in parsed]
    FG = item_features([[t for t, _ in ig] for ig in IG], vec)
    FC = item_features([[t for t, _ in ic] for ic in IC], vec)
    for ser, s, (segs, stray, unclosed), ig, ic, gf, cf in zip(sers, raw, parsed, IG, IC, FG, FC):
        gt = [t for t, _ in ig]
        gs = np.array([st for _, st in ig], dtype=np.int8)
        ct = [t for t, _ in ic]
        cs = np.array([st for _, st in ic], dtype=np.int8)
        kept = join_items(gt, gs == 0)
        dele = join_items(gt, gs == 1)
        draws = {"g": placebo(gt, gs, gf, N_G, rng), "c": placebo(ct, cs, cf, N_C, rng),
                 "b": placebo(gt, gs, gf, N_B, rng, block=True)}
        chars = [sum(len(t) for t, st in segs if st == v) for v in (0, 1, 2)]
        rows.append({"serial_number": ser, "stray_close": stray, "unclosed": unclosed, "nested": max_depth(s) >= 2,
                     "n_seg_del": sum(1 for t, st in segs if st == 1 and WORD.search(t.lower())),
                     "n_seg_repl": sum(1 for _, st in segs if st == 2),
                     "chars_kept": chars[0], "chars_del": chars[1], "chars_repl": chars[2],
                     "n_goods": int((gs != 2).sum()), "n_goods_del": int((gs == 1).sum()),
                     "n_clauses": int((cs != 2).sum()), "n_clauses_del": int((cs == 1).sum()),
                     "feat_items_del": int(gf[gs == 1].sum()),
                     **{f"feat_{p}d{j}": d[j][2] for p, d in draws.items() for j in range(len(d))}})
        texts["full"].append(s)
        texts["kept"].append(kept)
        texts["del"].append(dele)
        for p, d in draws.items():
            for j in range(len(d)):
                texts[f"{p}d{j}"].append(d[j][0] or "")
                texts[f"{p}k{j}"].append(d[j][1] or "")
    return pl.DataFrame(rows), texts


def score_parts(tg: pl.DataFrame, win: pl.DataFrame, vec, lda, rng, prefix: str = "",
                chunk: int = 15_000) -> pl.DataFrame:
    """Score in chunks of targets (the random draws continue across chunks)."""
    if tg.height > chunk:
        return pl.concat([score_parts(tg.slice(s, chunk), win, vec, lda, rng, prefix, chunk)
                          for s in range(0, tg.height, chunk)])
    desc, texts = parts_frame(tg, vec, rng)
    w = tg.select("serial_number", "day").join(win, on="day", how="left", maintain_order="left")
    assert w["serial_number"].to_list() == tg["serial_number"].to_list()
    qp = w.select([f"p{j}" for j in range(T)]).to_numpy()
    qf = w.select([f"f{j}" for j in range(T)]).to_numpy()
    okw = w["ok"].fill_null(False).to_numpy()
    cols = {"serial_number": tg["serial_number"], "win_ok": okw}
    for name, tx in texts.items():
        X = vec.transform(tx)
        nf = np.asarray(X.sum(1)).ravel()
        th = lda.transform(X)
        np.clip(th, EPS, None, out=th)
        th /= th.sum(axis=1, keepdims=True)
        kp = kl_rows(th, qp)
        kf = kl_rows(th, qf)
        bad = (nf == 0) | ~okw
        kp[bad] = np.nan
        kf[bad] = np.nan
        cols[f"kp_{name}"] = kp
        cols[f"kf_{name}"] = kf
        cols[f"nf_{name}"] = nf.astype(np.int32)
    out = desc.join(pl.DataFrame(cols), on="serial_number", how="left")
    if prefix:
        out = out.rename({c: prefix + c for c in out.columns if c != "serial_number"})
    return out


def stage_parts(classes: list[str]) -> None:
    vec, lda = model()
    xml = pl.read_parquet(PROC / "review_goods_xml.parquet") if (PROC / "review_goods_xml.parquet").exists() else None
    for cls in classes:
        out = PROC / f"review_goods_parts_class{cls}.parquet"
        src = PROC / f"review_goods_text_class{cls}.parquet"
        if out.exists() or not src.exists():
            continue
        t1 = time.time()
        tg = pl.read_parquet(src)
        win = pl.read_parquet(PROC / f"review_goods_win_class{cls}.parquet")
        rng = np.random.default_rng(int(cls) * 7919 + 17)
        res = score_parts(tg, win, vec, lda, rng)
        if xml is not None:
            st = xml.filter(pl.col("frame_cls") == cls).join(tg.select("serial_number", "day"), on="serial_number")
            st = st.filter(pl.col("text").str.contains(r"[\[\]]"))
            if st.height:
                sres = score_parts(st.select("serial_number", "day", "text"), win, vec, lda,
                                   np.random.default_rng(int(cls) * 104729 + 3), prefix="s_")
                res = res.join(sres, on="serial_number", how="left")
        res.write_parquet(out)
        log(f"[parts] {cls}: {res.height:,} targets in {time.time() - t1:.0f}s, peak {peak_gb():.2f} GB")
        del tg, win, res
        gc.collect()


# ====================================================================== xml
XML_PARTS = PROC / "review_goods_xml_parts"


def stage_xml(only: list[str] | None = None) -> None:
    """Per-class goods/services statements of the multi-class frame registrations
    with any bracket, from the raw XML. One part file per zip, so a rerun skips
    finished zips; then the frame class's own statement per registration."""
    from lxml import etree
    import zipfile
    rf = pl.read_parquet(PROC / "review_frame.parquet", columns=["serial_number", "cls", "n_cls", "any_del"])
    want = dict(rf.filter((pl.col("n_cls") >= 2) & (pl.col("any_del") > 0))
                .select("serial_number", "cls").iter_rows())
    del rf
    gc.collect()
    log(f"[xml] {len(want):,} multi-class registrations with brackets")
    XML_PARTS.mkdir(exist_ok=True)
    zips = sorted((REPO / "data" / "raw").glob("apc*.zip"))
    t0 = time.time()
    for zi, zp in enumerate(zips, 1):
        part = XML_PARTS / f"{zp.stem}.parquet"
        if part.exists() or (only and not any(o in zp.name for o in only)):
            continue
        rows = []
        with zipfile.ZipFile(zp) as zf:
            for member in zf.namelist():
                if not member.endswith(".xml"):
                    continue
                with zf.open(member) as fh:
                    for _, el in etree.iterparse(fh, events=("end",), tag="case-file", recover=True):
                        sn = (el.findtext("serial-number") or "").strip()
                        if sn in want:
                            st = el.find("case-file-statements")
                            if st is not None:
                                for i, s in enumerate(st.findall("case-file-statement")):
                                    tc = (s.findtext("type-code") or "").strip()
                                    tx = (s.findtext("text") or "").strip()
                                    if tc.startswith("GS") and tx:
                                        rows.append((sn, i, tc, tx, want[sn]))
                        el.clear()
                        while el.getprevious() is not None:
                            del el.getparent()[0]
        pl.DataFrame(rows, schema={"serial_number": pl.Utf8, "pos": pl.Int32, "type_code": pl.Utf8,
                                   "text": pl.Utf8, "frame_cls": pl.Utf8}, orient="row").write_parquet(part)
        log(f"[xml] {zi}/{len(zips)} {zp.name}: {len(rows):,} statements, {(time.time() - t0) / 60:.1f} min, "
            f"peak {peak_gb():.2f} GB")
        del rows
        gc.collect()
    if any(not (XML_PARTS / f"{zp.stem}.parquet").exists() for zp in zips):
        log("[xml] not all zips parsed yet; statements not assembled")
        return
    d = pl.concat([pl.read_parquet(p) for p in sorted(XML_PARTS.glob("*.parquet"))])
    d = d.with_columns(pl.col("type_code").str.slice(2, 3).alias("stmt_cls"))
    # the frame class's own statement(s), in XML order
    own = (d.filter(pl.col("stmt_cls") == pl.col("frame_cls")).sort("serial_number", "pos")
           .group_by("serial_number", maintain_order=True)
           .agg(pl.col("text").str.join(" "), pl.col("frame_cls").first(), pl.len().alias("n_stmt")))
    allc = (d.sort("serial_number", "pos").group_by("serial_number", maintain_order=True)
            .agg(pl.col("text").str.join(" ").alias("all_text"), pl.col("stmt_cls").n_unique().alias("n_stmt_cls")))
    own.join(allc, on="serial_number", how="left").write_parquet(PROC / "review_goods_xml.parquet")
    log(f"[xml] {own.height:,} lowest-class statements written")


# ====================================================================== events
# Event-code sets (a code may sit in more than one). The partial-acceptance codes
# record classes dropped from multi-class registrations; goods deleted within a
# class carry an ordinary acceptance code, so a single-class deletion is dated by
# the maintenance filings on record instead.
EVENT_SETS = {
    "acc6": ["8.OK", "C15A", "8.PR", "C15P", "S86A", "S85A", "S85R", "SP6A",          # 6-year Section 8
             "71AG", "C75A", "71.P", "C75P", "S71A"],                                  # Section 71 (Madrid)
    "renew": ["8OKT", "89AG", "9G8P", "8PRT", "SP1A", "S8OA", "S89G", "S89R", "RNWL"]
             + [f"RNL{i}" for i in range(1, 10)] + [f"REN{i}" for i in range(1, 6)],
    "sec7": ["A7OK", "C.7C", "COC.", "7.PR", "C7P.", "B7MD", "C7PF", "NCP7"],         # amendment, correction, surrender
    "madrid": ["INPR", "INNP", "PCNX", "C71P"],                                        # partial invalidation via the IB
    "board": ["C18P", "C37P", "C6AP", "C6BP", "OROR", "PCOI"],                         # Board, court, expungement
    "part6": ["8.PR", "C15P", "SP6A", "71.P", "C75P", "C8P."],                         # partial 6-year acceptance
    "part10": ["8PRT", "NP89", "SP1A"],                                                # partial renewal
}
EVENT_STAGE = EVENT_SETS
STAGE_LABEL = {"six_year_only": "6-year declaration only", "renewed": "renewed since",
               "section7": "Section 7 amendment", "madrid": "Madrid partial invalidation",
               "board": "Board or court cancellation", "none": "no maintenance filing"}


def stage_events() -> None:
    codes = sorted({c for v in EVENT_SETS.values() for c in v})
    ev = (pl.scan_parquet(PROC / "case_events.parquet").filter(pl.col("code").is_in(codes))
          .select("serial_number", "code", "date").collect(engine="streaming"))
    ev.write_parquet(PROC / "review_goods_events.parquet")
    log(f"[events] {ev.height:,} events, {ev['serial_number'].n_unique():,} serials, peak {peak_gb():.2f} GB")


# ====================================================================== analyze
DESIGN = ["log_len", "log_owner_n", "basis_44e", "basis_66a"]
PERIODS = [("2002-07", 2002, 2007), ("2008-12", 2008, 2012), ("2013-18", 2013, 2018)]
DRAWS = {"g": N_G, "c": N_C, "b": N_B}
PLACEBO_LABEL = {"g": "scattered goods", "c": "clauses", "b": "contiguous block of goods"}
MAIN_PLACEBO = "g"


def frame_scores(classes: list[str]) -> pl.DataFrame:
    """Review frame plus the production raw scores of every frame registration."""
    rf = pl.read_parquet(PROC / "review_frame.parquet",
                         columns=["serial_number", "cls", "cell", "reg_year", "owner_key", "surv", "lead", "atyp",
                                  "counsel", "n_cls", "any_del", "del_share"] + DESIGN)
    if len(classes) < len(CLASSES):
        rf = rf.filter(pl.col("cls").is_in(classes))
    keys = rf.select("serial_number", "cls")
    parts = []
    for c in classes:
        k = keys.filter(pl.col("cls") == c).select("serial_number")
        parts.append(pl.scan_parquet(PROC / f"rolling_surprise_class{c}.parquet")
                     .select("serial_number", pl.col("topic_kl_vs_past").alias("kp0"),
                             pl.col("topic_kl_vs_future").alias("kf0"))
                     .join(k.lazy(), on="serial_number", how="semi").collect())
    rf = rf.join(pl.concat(parts), on="serial_number", how="left")
    return rf.with_columns(((pl.col("kp0") + pl.col("kf0")) / 2).alias("atyp_raw0"),
                           (pl.col("kp0") - pl.col("kf0")).alias("lead_raw0"))


class CellDist:
    """Sorted full-text production scores per class x registration-year cell; a
    query value's centered percentile is (#below + #equal/2) / n - 0.5, the same
    mid-rank definition the paper's percentiles use."""

    def __init__(self, cell: np.ndarray, vals: np.ndarray):
        o = np.lexsort((vals, cell))
        self.c, self.v = cell[o], vals[o]
        nc = int(cell.max()) + 1
        self.lo = np.searchsorted(self.c, np.arange(nc), "left")
        self.hi = np.searchsorted(self.c, np.arange(nc), "right")

    def pct(self, cq: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.full(len(x), np.nan)
        idx = np.flatnonzero(np.isfinite(x))
        if len(idx) == 0:
            return out
        o = idx[np.argsort(cq[idx], kind="stable")]
        cs = cq[o]
        cuts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1], True])
        for a, b in zip(cuts[:-1], cuts[1:]):
            c = cs[a]
            seg = self.v[self.lo[c]:self.hi[c]]
            xx = x[o[a:b]]
            l = np.searchsorted(seg, xx, "left")
            r = np.searchsorted(seg, xx, "right")
            out[o[a:b]] = (l + (r - l) / 2) / len(seg) - 0.5
        return out


def mcl(y: np.ndarray, g: np.ndarray) -> dict:
    """Mean with an owner-clustered SE (CR1)."""
    y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(y)
    y, g = y[ok], g[ok]
    n = len(y)
    if n < 30:
        return {"b": float("nan"), "se": float("nan"), "n": int(n)}
    _, gi = np.unique(g, return_inverse=True)
    G = int(gi.max()) + 1
    e = y - y.mean()
    s = np.bincount(gi, weights=e, minlength=G)
    return {"b": float(y.mean()), "se": float(math.sqrt(G / (G - 1) * float((s ** 2).sum())) / n),
            "n": int(n), "owners": G}


def part_names(prefix: str = "") -> list[str]:
    return [prefix + p for p in ["full", "kept", "del"]
            + [f"{t}{s}{j}" for t, n in DRAWS.items() for j in range(n) for s in ("d", "k")]]


def add_scores(t: pl.DataFrame, dist_a: CellDist, dist_l: CellDist, cell: np.ndarray, prefix: str = "") -> pl.DataFrame:
    """Raw atypicality and lead of each part and their percentiles in the cell's
    full-text distribution; kp_/kf_ columns are renamed kp_raw_/kf_raw_."""
    new, ren = {}, {}
    for p in part_names(prefix):
        if f"kp_{p}" not in t.columns:
            continue
        kp, kf = t[f"kp_{p}"].to_numpy(), t[f"kf_{p}"].to_numpy()
        a, l = (kp + kf) / 2, kp - kf
        new[f"atyp_raw_{p}"], new[f"lead_raw_{p}"] = a, l
        new[f"atyp_pct_{p}"], new[f"lead_pct_{p}"] = dist_a.pct(cell, a), dist_l.pct(cell, l)
        ren[f"kp_{p}"], ren[f"kf_{p}"] = f"kp_raw_{p}", f"kf_raw_{p}"
    # stored as float32 to halve memory; every statistic is computed in float64
    t = t.with_columns([pl.Series(k, v.astype(np.float32)) for k, v in new.items()]
                       + [pl.col(c).cast(pl.Float32) for c in ren])
    return t.rename(ren)


MEASURES = ["lead_pct", "atyp_pct", "lead_raw", "atyp_raw", "kp_raw", "kf_raw"]


def diff_arrays(t: pl.DataFrame, m: str, prefix: str = "") -> dict:
    """Actual deleted-minus-kept, the mean placebo difference of each type, and net."""
    def col(c):
        return t[c].to_numpy().astype(np.float64)

    act = col(f"{m}_{prefix}del") - col(f"{m}_{prefix}kept")
    out = {"actual": act}
    for ty, n in DRAWS.items():
        D = np.column_stack([col(f"{m}_{prefix}{ty}d{j}") - col(f"{m}_{prefix}{ty}k{j}") for j in range(n)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pm = np.nanmean(D, axis=1)
        out[f"placebo_{ty}"] = pm
        out[f"net_{ty}"] = act - pm
    return out


def diff_block(t: pl.DataFrame, g: np.ndarray, prefix: str = "", measures=MEASURES) -> dict:
    res = {"n": t.height}
    for m in measures:
        arrs = diff_arrays(t, m, prefix)
        # compare like with like: rows where the main placebo exists
        ok = np.isfinite(arrs[f"net_{MAIN_PLACEBO}"])
        res[m] = {k: mcl(v[ok], g[ok]) for k, v in arrs.items()}
        res[m]["level_del"] = mcl(t[f"{m}_{prefix}del"].to_numpy()[ok], g[ok])
        res[m]["level_kept"] = mcl(t[f"{m}_{prefix}kept"].to_numpy()[ok], g[ok])
    return res


def shift_block(t: pl.DataFrame, g: np.ndarray) -> dict:
    """(b) lead and atypicality percentiles with and without the deleted goods."""
    out = {"n": t.height}
    for v, full in (("lead_pct", "lead"), ("atyp_pct", "atyp")):
        f = t[full].to_numpy().astype(np.float64)
        k = t[f"{v}_kept"].to_numpy().astype(np.float64)
        ty = MAIN_PLACEBO
        PK = np.column_stack([t[f"{v}_{ty}k{j}"].to_numpy().astype(np.float64) for j in range(DRAWS[ty])])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pk = np.nanmean(PK, axis=1)
            pk_lead = np.nanmean(np.where(np.isfinite(PK), (PK > 0).astype(float), np.nan), axis=1)
            pk_top = np.nanmean(np.where(np.isfinite(PK), (PK > 0.3).astype(float), np.nan), axis=1)
        ok = np.isfinite(k) & np.isfinite(pk)
        f, k, pk, pk_lead, pk_top, gg = f[ok], k[ok], pk[ok], pk_lead[ok], pk_top[ok], g[ok]
        lead_half, top = f > 0, f > 0.3
        out[v] = {
            "full": mcl(f, gg), "kept_only": mcl(k, gg), "placebo_kept": mcl(pk, gg),
            "shift": mcl(k - f, gg), "placebo_shift": mcl(pk - f, gg), "net_shift": mcl(k - pk, gg),
            "share_full_above_median": mcl((f > 0).astype(float), gg),
            "share_kept_above_median": mcl((k > 0).astype(float), gg),
            "share_placebo_kept_above_median": mcl(pk_lead, gg),
            "of_full_above_median_kept_above": mcl((k[lead_half] > 0).astype(float), gg[lead_half]),
            "of_full_above_median_placebo_kept_above": mcl(pk_lead[lead_half], gg[lead_half]),
            "of_full_above_median_net": mcl((k[lead_half] > 0).astype(float) - pk_lead[lead_half], gg[lead_half]),
            "of_full_top_quintile_kept_top": mcl((k[top] > 0.3).astype(float), gg[top]),
            "of_full_top_quintile_placebo_kept_top": mcl(pk_top[top], gg[top]),
            "of_full_top_quintile_net": mcl((k[top] > 0.3).astype(float) - pk_top[top], gg[top]),
            "share_full_top_quintile": mcl(top.astype(float), gg),
            "shift_quantiles": {str(q): float(np.quantile(k - f, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
            "net_shift_quantiles": {str(q): float(np.quantile(k - pk, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
        }
    return out


def ols_fe(d: pl.DataFrame, y: np.ndarray, X: np.ndarray, names: list[str], fe: str = "cell") -> dict:
    from combined_model import Design
    des = Design(d, fe=fe)
    r = des.ols(y, X, names)
    V, vn = r["_V"]
    return {"coef": {k: {"b": v[0], "se": v[1]} for k, v in r.items() if not k.startswith("_")},
            "V": V, "vn": vn, "n": des.n, "owners": des.G}


C_LABEL = ["lead of deleted part", "lead of kept part", "atypicality of deleted part", "atypicality of kept part"]


def c_matrix(t: pl.DataFrame, which: str) -> np.ndarray:
    """Regressors for (c): actual parts (which='') or a placebo draw (which='g0').
    No part-size controls: the placebo parts have the sizes of the actual parts,
    so the placebo regression carries the mechanical link between the deleted
    share and the scores of parts of those sizes."""
    if which == "":
        cols = [t["lead_pct_del"], t["lead_pct_kept"], t["atyp_pct_del"], t["atyp_pct_kept"]]
    else:
        ty, j = which[0], which[1:]
        cols = [t[f"lead_pct_{ty}d{j}"], t[f"lead_pct_{ty}k{j}"], t[f"atyp_pct_{ty}d{j}"], t[f"atyp_pct_{ty}k{j}"]]
    des = [t[c].to_numpy() for c in DESIGN]
    return np.column_stack([np.asarray(c, dtype=np.float64) for c in cols] + des)


def reg_c(t: pl.DataFrame) -> dict:
    """(c) deleted share on the scores of the deleted and the kept part; actual,
    placebo (draws stacked, common coefficients), and their difference."""
    ty = MAIN_PLACEBO
    ok = np.ones(t.height, dtype=bool)
    for j in range(DRAWS[ty]):
        ok &= np.isfinite(c_matrix(t, f"{ty}{j}")).all(1)
    ok &= np.isfinite(c_matrix(t, "")).all(1)
    t = t.filter(pl.Series(ok))
    y = (100 * t["chars_del"] / (t["chars_kept"] + t["chars_del"])).to_numpy().astype(np.float64)
    nk = len(C_LABEL) + len(DESIGN)
    names_a = [f"a:{v}" for v in C_LABEL] + [f"a:{c}" for c in DESIGN]
    names_p = [f"p:{v}" for v in C_LABEL] + [f"p:{c}" for c in DESIGN]
    out = {"n": t.height, "mean_y": float(y.mean())}
    Xa = c_matrix(t, "")
    out["actual"] = {k: v for k, v in ols_fe(t, y, Xa, names_a)["coef"].items() if k.startswith("a:")}
    # reference: the full-text scores of the same registrations
    Xf = np.column_stack([t["lead"].to_numpy(), t["atyp"].to_numpy()] + [t[c].to_numpy() for c in DESIGN])
    out["full_text"] = {k: v for k, v in ols_fe(t, y, Xf, ["lead", "atyp"] + DESIGN)["coef"].items()
                        if k in ("lead", "atyp")}
    # stacked: copy 0 actual, copies 1..n the placebo draws
    stk, Xs, ys = [], [], []
    for cp in range(DRAWS[ty] + 1):
        stk.append(t.select("owner_key", (pl.col("cell") + f"_{cp}").alias("cellcp")))
        Xc = Xa if cp == 0 else c_matrix(t, f"{ty}{cp - 1}")
        blk = np.zeros((t.height, 2 * nk))
        if cp == 0:
            blk[:, :nk] = Xc
        else:
            blk[:, nk:] = Xc
        Xs.append(blk)
        ys.append(y)
    S = pl.concat(stk)
    r = ols_fe(S, np.concatenate(ys), np.vstack(Xs), names_a + names_p, fe="cellcp")
    V, vn = r["V"], r["vn"]
    ix = {n: i for i, n in enumerate(vn)}
    out["placebo"] = {k: v for k, v in r["coef"].items() if k.startswith("p:")}
    out["difference"] = {}
    for lab in C_LABEL:
        a, p = ix[f"a:{lab}"], ix[f"p:{lab}"]
        b = r["coef"][f"a:{lab}"]["b"] - r["coef"][f"p:{lab}"]["b"]
        out["difference"][lab] = {"b": float(b), "se": float(math.sqrt(max(V[a, a] + V[p, p] - 2 * V[a, p], 0)))}
    return out


def stage_labels(serials: pl.Series) -> pl.DataFrame:
    p = PROC / "review_goods_events.parquet"
    if not p.exists():
        return pl.DataFrame({"serial_number": serials, "stage": ["unknown"] * len(serials)})
    ev = pl.read_parquet(p).filter(pl.col("serial_number").is_in(serials.implode()))
    f = ev.group_by("serial_number").agg([pl.col("code").is_in(v).any().alias(f"ev_{k}")
                                          for k, v in EVENT_SETS.items()])
    f = pl.DataFrame({"serial_number": serials}).join(f, on="serial_number", how="left").fill_null(False)
    # where the deletion can have been made, from the filings on record
    f = f.with_columns(pl.when(pl.col("ev_sec7")).then(pl.lit("section7"))
                       .when(pl.col("ev_madrid")).then(pl.lit("madrid"))
                       .when(pl.col("ev_board")).then(pl.lit("board"))
                       .when(pl.col("ev_renew")).then(pl.lit("renewed"))
                       .when(pl.col("ev_acc6")).then(pl.lit("six_year_only"))
                       .otherwise(pl.lit("none")).alias("stage"))
    return f.select("serial_number", "stage", *[f"ev_{k}" for k in EVENT_SETS])


def stage_analyze(classes: list[str]) -> None:
    t0 = time.time()
    full_run = len(classes) == len(CLASSES)
    fr = frame_scores(classes)
    log(f"[analyze] frame {fr.height:,}, peak {peak_gb():.2f} GB")
    from teece_common import codes
    cell_all = codes(fr["cell"])
    cmap = dict(zip(fr["cell"].to_list(), cell_all.tolist()))
    dist_a = CellDist(cell_all, fr["atyp_raw0"].to_numpy())
    dist_l = CellDist(cell_all, fr["lead_raw0"].to_numpy())
    # the frame's own percentiles, rebuilt from the raw scores (sanity check on the scale)
    chk_l = dist_l.pct(cell_all, fr["lead_raw0"].to_numpy()) - fr["lead"].to_numpy()
    chk_a = dist_a.pct(cell_all, fr["atyp_raw0"].to_numpy()) - fr["atyp"].to_numpy()
    res: dict = {"frame_n": fr.height,
                 "percentile_scale_check": {"max_abs_diff_lead": float(np.nanmax(np.abs(chk_l))),
                                            "max_abs_diff_atyp": float(np.nanmax(np.abs(chk_a)))}}
    del chk_l, chk_a
    if full_run:
        res["review_checks_reproduced"] = reproduce_review(fr)
        log(f"[analyze] review numbers reproduced, peak {peak_gb():.2f} GB")
    # reproduction of the production scores (windows stage)
    chks = [json.loads((PROC / f"review_goods_check_class{c}.json").read_text()) for c in classes
            if (PROC / f"review_goods_check_class{c}.json").exists()]
    res["reproduction"] = {
        "classes": len(chks), "filings_compared": int(sum(c["n_compared"] for c in chks)),
        "filings_input": int(sum(c["rows_scored_input"] for c in chks)),
        "finite_mismatch": int(sum(c["finite_mismatch"] for c in chks)),
        "unmatched_rows": int(sum(c["rows_scored_input"] - c["rows_matched"] for c in chks)),
        "max_abs_diff_kl_past": max(c["max_abs_diff_kl_past"] for c in chks),
        "max_abs_diff_kl_future": max(c["max_abs_diff_kl_future"] for c in chks),
        "max_abs_diff_lead": max(c["max_abs_diff_lead"] for c in chks),
        "frame_registrations_compared": int(sum(c["n_compared_frame"] for c in chks)),
        "theta_cache": {c["cls"]: c["theta_cache"] for c in chks if "theta_cache" in c}}

    parts = [pl.read_parquet(PROC / f"review_goods_parts_class{c}.parquet") for c in classes
             if (PROC / f"review_goods_parts_class{c}.parquet").exists()]
    t = pl.concat(parts, how="diagonal_relaxed")     # classes without statement-level rows lack s_ columns
    del parts
    t = t.join(fr.drop("kp0", "kf0"), on="serial_number", how="left")
    cq = np.array([cmap[c] for c in t["cell"].to_list()], dtype=np.int64)
    t = add_scores(t, dist_a, dist_l, cq)
    if "s_kp_kept" in t.columns:
        t = add_scores(t.rename({c: c.replace("s_", "", 1).replace("kp_", "kp_s_").replace("kf_", "kf_s_")
                                 for c in t.columns if c.startswith("s_kp_") or c.startswith("s_kf_")}),
                       dist_a, dist_l, cq, prefix="s_")
    t = t.join(stage_labels(t["serial_number"]), on="serial_number", how="left")
    t = t.with_columns(pl.when(pl.col("reg_year") <= 2007).then(pl.lit("2002-07"))
                       .when(pl.col("reg_year") <= 2012).then(pl.lit("2008-12")).otherwise(pl.lit("2013-18"))
                       .alias("period"))
    if full_run:
        t.write_parquet(PROC / "review_goods_analysis_frame.parquet")
    log(f"[analyze] {t.height:,} bracketed registrations assembled, peak {peak_gb():.2f} GB")
    res.update(describe(t, fr))
    del fr
    gc.collect()
    from teece_common import codes as _codes
    g_all = _codes(t["owner_key"])
    t = t.with_columns(pl.Series("g", g_all))
    clean = ((pl.col("stray_close") == 0) & ~pl.col("unclosed") & (pl.col("n_seg_del") >= 1)
             & (pl.col("nf_del") >= 1) & (pl.col("nf_kept") >= 1) & pl.col("win_ok"))
    passed = pl.col("surv") > 50
    single = clean & passed & (pl.col("n_cls") == 1)
    filters = {"single_class": single,
               "single_class_min10": single & (pl.col("nf_del") >= 10) & (pl.col("nf_kept") >= 10),
               "single_class_failed": clean & ~passed & (pl.col("n_cls") == 1),
               "multi_class_whole_text": clean & passed & (pl.col("n_cls") >= 2),
               "all_whole_text": clean & passed}
    res.update({"samples": {}, "a_deleted_minus_kept": {}, "b_without_deleted_goods": {}, "c_deleted_share": {}})
    for k, cond in filters.items():          # one sample in memory at a time
        s = t.filter(cond)
        g = s["g"].to_numpy()
        res["samples"][k] = s.height
        res["a_deleted_minus_kept"][k] = diff_block(s, g)
        if k != "single_class_failed":
            res["b_without_deleted_goods"][k] = shift_block(s, g)
        if k == "multi_class_whole_text":
            res["c_deleted_share"][k] = reg_c(s)
        log(f"[analyze] sample {k}: {s.height:,}, peak {peak_gb():.2f} GB")
        del s, g
        gc.collect()
    res["a_multi_by_period"] = {}
    if "kp_raw_s_kept" in t.columns:
        sclean = ((pl.col("s_stray_close") == 0) & ~pl.col("s_unclosed") & (pl.col("s_n_seg_del") >= 1)
                  & (pl.col("s_nf_del") >= 1) & (pl.col("s_nf_kept") >= 1) & pl.col("s_win_ok"))
        sm = t.filter(sclean.fill_null(False) & passed & (pl.col("n_cls") >= 2))
        res["samples"]["multi_class_lowest_class_statement"] = sm.height
        res["a_deleted_minus_kept"]["multi_class_lowest_class_statement"] = diff_block(sm, sm["g"].to_numpy(),
                                                                                       prefix="s_")
        for p, _, _ in PERIODS:
            s = sm.filter(pl.col("period") == p)
            res["a_multi_by_period"][p] = diff_block(s, s["g"].to_numpy(), prefix="s_",
                                                     measures=["lead_pct", "atyp_pct"])
        del sm
        gc.collect()
    main = t.filter(single)
    for key, col, levels in (("a_by_period", "period", [p for p, _, _ in PERIODS]),
                             ("a_by_counsel", "counsel", [0.0, 1.0]),
                             ("a_by_stage", "stage", list(STAGE_LABEL))):
        res[key] = {}
        for lv in levels:
            s = main.filter(pl.col(col) == lv)
            res[key][str(lv)] = diff_block(s, s["g"].to_numpy(), measures=["lead_pct", "atyp_pct"])
    res["c_deleted_share"]["single_class"] = reg_c(main)
    res["placebo_matching"] = matching(main)
    del main
    gc.collect()
    res["multiclass_layout"] = multiclass_layout(t)
    res["runtime_min"] = (time.time() - t0) / 60
    RES.mkdir(parents=True, exist_ok=True)
    # a run on a subset of classes is a test: its output goes to GOODS_TEST_OUT or the temp folder
    import os
    import tempfile
    out = RES / "review_goods.json" if full_run else Path(
        os.environ.get("GOODS_TEST_OUT", Path(tempfile.gettempdir()) / "review_goods_test.json"))
    out.write_text(json.dumps(res, indent=1, default=float))
    tex = TEX if full_run else out.with_suffix(".tex")
    tex.write_text(table_tex(res), encoding="utf-8")
    log(f"[analyze] wrote {out} and {tex}, peak {peak_gb():.2f} GB")


def _f(r: dict | None, scale: float = 100.0, dec: int = 1, sign: bool = True) -> str:
    if not r or r.get("b") is None or not math.isfinite(r["b"]):
        return "--"
    b, se = r["b"] * scale, r["se"] * scale
    if round(b, dec) == 0:
        b = 0.0
        sign = False
    s = f"{b:+.{dec}f}" if sign else f"{b:.{dec}f}"
    return f"${s}$ ({se:.{dec}f})"


def table_tex(res: dict) -> str:
    """One table answering (a)-(c), in the review's table style."""
    A = res["a_deleted_minus_kept"]
    ty = MAIN_PLACEBO

    def arow(label: str, blk: dict, t: str = ty) -> str:
        m = blk["lead_pct"]
        cells = [_f(m["actual"]), _f(m[f"placebo_{t}"]), _f(m[f"net_{t}"]), _f(blk["atyp_pct"][f"net_{t}"])]
        return f"{label} & " + " & ".join(cells) + f" & {m[f'net_{t}']['n']:,} \\\\"

    L = [r"\begin{center}\small", r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"\multicolumn{6}{l}{\textit{A. Deleted minus kept goods of the same description, percentile points}} \\",
         r" & \multicolumn{3}{c}{Lead} & Atypicality & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
         r" & Actual & Placebo & Net & Net & Registrations \\", r"\midrule"]
    L.append(arow("Single-class registrations", A["single_class"]))
    for p, _, _ in PERIODS:
        L.append(arow(rf"\quad registered {p.replace('-', '--')}", res["a_by_period"][p]))
    L.append(arow(r"\quad self-filed", res["a_by_counsel"]["0.0"]))
    L.append(arow(r"\quad with counsel", res["a_by_counsel"]["1.0"]))
    for k, lab in STAGE_LABEL.items():
        if res["a_by_stage"].get(k, {}).get("n", 0) >= 1000:
            L.append(arow(rf"\quad {lab}", res["a_by_stage"][k]))
    L.append(arow(r"\quad placebo of whole clauses", A["single_class"], "c"))
    L.append(arow(r"\quad placebo of a run of goods", A["single_class"], "b"))
    L.append(arow(r"\quad 10+ terms in each part", A["single_class_min10"]))
    if "multi_class_lowest_class_statement" in A:
        L.append(arow("Multi-class, lowest class only", A["multi_class_lowest_class_statement"]))
    L.append(arow("Multi-class, whole text", A["multi_class_whole_text"]))

    B = res["b_without_deleted_goods"]["single_class"]
    L += [r"\midrule",
          r"\multicolumn{6}{l}{\textit{B. Single-class registrations without their deleted goods}} \\",
          r" & \multicolumn{3}{c}{Lead} & Atypicality & \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
          r" & Actual & Placebo & Net & Net & \\", r"\midrule"]

    def brow(label, keys, levels: bool):
        cells = [_f(B["lead_pct"][k], sign=(not levels) or i == 2) for i, k in enumerate(keys)]
        cells.append(_f(B["atyp_pct"][keys[2]]))
        return f"{label} & " + " & ".join(cells) + r" & \\"

    L.append(brow("Change in percentile, points", ("shift", "placebo_shift", "net_shift"), False))
    L.append(brow(r"Above the median: \% still above",
                  ("of_full_above_median_kept_above", "of_full_above_median_placebo_kept_above",
                   "of_full_above_median_net"), True))
    L.append(brow(r"Top quintile: \% still in it",
                  ("of_full_top_quintile_kept_top", "of_full_top_quintile_placebo_kept_top",
                   "of_full_top_quintile_net"), True))

    C = res["c_deleted_share"]["single_class"]
    L += [r"\midrule",
          r"\multicolumn{6}{l}{\textit{C. Deleted share of the description, points, on the scores of its parts}} \\",
          r" & Actual & Placebo & Difference & & \\", r"\midrule"]
    for i, (lab, nm) in enumerate((("Lead of the deleted part", "lead of deleted part"),
                                   ("Lead of the kept part", "lead of kept part"),
                                   ("Atypicality of the deleted part", "atypicality of deleted part"),
                                   ("Atypicality of the kept part", "atypicality of kept part"))):
        cells = [_f(C["actual"][f"a:{nm}"], 1), _f(C["placebo"][f"p:{nm}"], 1), _f(C["difference"][nm], 1)]
        n = f"{C['n']:,}" if i == 0 else ""
        L.append(f"{lab} & " + " & ".join(cells) + f" & & {n} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    L.append(r"\par\footnotesize "
             + "Registrations 2002--2018 that passed the five-year declaration, with deleted goods (square "
             + "brackets) and at least one vocabulary term in each part. Each part is scored against the past "
             + "and future windows of the full description and placed in the class $\\times$ registration-year "
             + "distribution of full-text scores (centered percentiles, in points). Placebo: random sets of goods "
             + "from the same description matched to the deletion's vocabulary count "
             + f"({DRAWS[ty]} draws); net = actual minus placebo. Timing rows use the maintenance filings on "
             + "record. Lowest class only: that class's own statement in the USPTO XML, scored against its "
             + "windows. Panel~B: kept text against full text "
             + f"(mean full-text lead percentile {100 * B['lead_pct']['full']['b']:+.1f}). Panel~C: deleted "
             + f"share in characters (mean {C['mean_y']:.1f}); class $\\times$ year fixed effects and design "
             + "controls; placebo parts have the actual parts' sizes; coefficients are top minus bottom of each "
             + "percentile; placebo draws stacked. Owner-clustered standard errors.")
    L.append(r"\end{center}")
    return "\n".join(L) + "\n"


def reproduce_review(fr: pl.DataFrame) -> dict:
    """The numbers this item starts from (review_checks.py: column 1 of the draft,
    and the deletions block), re-estimated from the same cached frame."""
    from combined_model import Design
    d = fr.with_columns((pl.col("atyp") * pl.col("lead")).alias("atyp_x_lead"),
                        (100 * pl.col("del_share")).alias("del_share100"))
    xs = ["atyp", "lead", "atyp_x_lead"] + DESIGN

    def fit(s: pl.DataFrame, y: str) -> dict:
        des = Design(s)
        X = np.column_stack([s[c].to_numpy().astype(np.float64) for c in xs]).astype(np.float32)
        r = des.ols(s[y].to_numpy().astype(np.float64), X, xs)
        out = {k: {"b": round(r[k][0], 3), "se": round(r[k][1], 3)} for k in ("atyp", "lead")}
        out["n"] = des.n
        return out

    p = d.filter(pl.col("surv") > 50)
    out = {"column1_survival": fit(d, "surv"),
           "passed_share_with_bracket_pair": float(p["any_del"].mean()),
           "failed_share_with_bracket_pair": float(d.filter(pl.col("surv") < 50)["any_del"].mean()),
           "passed_mean_deleted_share": float(p["del_share"].mean()),
           "passed_deleted_share_x100": fit(p, "del_share100")}
    gc.collect()
    return out


def multiclass_layout(t: pl.DataFrame) -> dict:
    """Multi-class descriptions are the class statements joined by spaces, with no
    class marker in the text; the raw XML gives each statement's class."""
    p = PROC / "review_goods_xml.parquet"
    if not p.exists() or not XML_PARTS.exists():
        return {}
    x = pl.read_parquet(p)
    mc = t.filter(pl.col("n_cls") >= 2).select("serial_number", "surv")
    txt = pl.concat([pl.read_parquet(q, columns=["serial_number", "text"]).join(mc, on="serial_number", how="semi")
                     for q in sorted(PROC.glob("review_goods_text_class*.parquet"))])
    m = mc.join(txt, on="serial_number", how="left").join(x.select("serial_number", "all_text"),
                                                           on="serial_number", how="left")
    out = {"multi_class_bracketed": m.height,
           "with_xml_statements": int(m["all_text"].is_not_null().sum()),
           "xml_joined_equals_text": int((m["all_text"] == m["text"]).sum())}
    st = pl.concat([pl.read_parquet(q) for q in sorted(XML_PARTS.glob("*.parquet"))])
    st = st.join(m.filter(pl.col("surv") > 50).select("serial_number"), on="serial_number", how="semi")
    rows = []
    for ser, tx in zip(st["serial_number"].to_list(), st["text"].to_list()):
        segs, stray, unclosed = segments(tx)
        kept_tok = any(s == 0 and WORD.search(x_.lower()) for x_, s in segs)
        del_tok = any(s == 1 and WORD.search(x_.lower()) for x_, s in segs)
        rows.append((ser, del_tok and not kept_tok, del_tok,
                     sum(len(x_) for x_, s in segs if s == 1)))
    s = pl.DataFrame(rows, schema={"serial_number": pl.Utf8, "whole": pl.Boolean, "some": pl.Boolean,
                                   "del_chars": pl.Int64}, orient="row")
    r = s.group_by("serial_number").agg(pl.col("whole").any(), pl.col("some").any(),
                                         pl.col("del_chars").filter(pl.col("whole")).sum().alias("whole_chars"),
                                         pl.col("del_chars").sum())
    r = r.filter(pl.col("some"))
    out.update({"passed_with_deletion": r.height,
                "share_deleting_a_whole_class": float(r["whole"].mean()),
                "share_of_deleted_chars_in_whole_classes": float(r["whole_chars"].sum() / max(r["del_chars"].sum(), 1)),
                "statements_per_registration": float(st.height / max(st["serial_number"].n_unique(), 1))})
    return out


def matching(t: pl.DataFrame) -> dict:
    """How closely each placebo matches the size of the actual deletion."""
    out = {}
    a = t["feat_items_del"].to_numpy().astype(float)
    for ty, n in DRAWS.items():
        F = np.column_stack([t[f"feat_{ty}d{j}"].to_numpy() for j in range(n)]).astype(float)
        rel = np.abs(F - a[:, None]) / np.maximum(a[:, None], 1)
        out[ty] = {"label": PLACEBO_LABEL[ty], "median_rel_gap": float(np.median(rel)),
                   "mean_rel_gap": float(rel.mean()), "share_within_10pct": float((rel <= 0.10).mean()),
                   "mean_feat_actual": float(a.mean()), "mean_feat_placebo": float(F.mean())}
    out["share_one_deleted_run"] = float((t["n_seg_del"] == 1).mean())
    out["mean_goods"] = float(t["n_goods"].mean())
    out["mean_goods_deleted"] = float(t["n_goods_del"].mean())
    out["mean_clauses"] = float(t["n_clauses"].mean())
    return out


def describe(t: pl.DataFrame, fr: pl.DataFrame) -> dict:
    """Bracket conventions among frame registrations."""
    out = {}
    nb = fr.select((pl.col("surv") > 50).alias("passed")).with_columns(
        pl.col("passed").cast(pl.Int8)).group_by("passed").len()
    n_pass = int(nb.filter(pl.col("passed") == 1)["len"].sum())
    n_fail = int(nb.filter(pl.col("passed") == 0)["len"].sum())
    malformed = (pl.col("stray_close") > 0) | pl.col("unclosed")
    real = (pl.col("n_seg_del") >= 1)
    for lab, cond, n in (("passed", pl.col("surv") > 50, n_pass), ("failed", pl.col("surv") < 50, n_fail)):
        s = t.filter(cond)
        out[f"brackets_{lab}"] = {
            "registrations": n, "with_any_bracket": s.height, "share_with_any_bracket": s.height / n,
            "share_with_deletion": s.filter(real & ~malformed).height / n,
            "of_bracketed_malformed": s.filter(malformed).height / max(s.height, 1),
            "of_bracketed_replacement_only": s.filter(~real & (pl.col("n_seg_repl") > 0)).height / max(s.height, 1),
            "of_bracketed_with_replacement": s.filter(pl.col("n_seg_repl") > 0).height / max(s.height, 1),
            "of_bracketed_no_vocab_deleted": s.filter(real & (pl.col("nf_del") == 0)).height / max(s.height, 1),
            "of_bracketed_single_class": s.filter(pl.col("n_cls") == 1).height / max(s.height, 1),
            "of_bracketed_stage": {k: v / max(s.height, 1) for k, v in
                                   s.group_by("stage").len().iter_rows()} if "stage" in s.columns else {},
            "of_bracketed_with_event": {k: float(s[f"ev_{k}"].mean()) for k in EVENT_STAGE
                                        if f"ev_{k}" in s.columns},
            "of_bracketed_nested": float(s["nested"].mean()) if "nested" in s.columns else None,
            "deleted_char_share_mean_given_deletion": float(
                s.filter(real & ~malformed).select(pl.col("chars_del") / (pl.col("chars_del") + pl.col("chars_kept")))
                .to_series().mean() or 0.0)}
    out["nesting"] = {"note": "depth >= 2 brackets are counted inside the outer deletion"}
    return out


# ====================================================================== main
def main() -> int:
    stage = sys.argv[1]
    classes = sys.argv[2:] or CLASSES
    if stage == "windows":
        stage_windows(classes)
    elif stage == "parts":
        stage_parts(classes)
    elif stage == "xml":
        stage_xml(sys.argv[2:])
    elif stage == "events":
        stage_events()
    elif stage == "analyze":
        stage_analyze(classes)
    else:
        raise SystemExit(f"unknown stage {stage}")
    log(f"[done] {stage}, peak {peak_gb():.2f} GB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
