"""Did a theme's words spread in print when the theme spread in the register?

For each of the 50 production themes, the ten most relevant single words (relevance of Sievert and Shirley, lambda 0.6,
the measure the paper's theme labels use) are looked up in the Google Books Ngram corpus of American English (en-US,
through 2022, case-insensitive, no smoothing). A theme's print index is the weighted geometric mean of its words'
frequencies relative to a base window, each word weighted by its probability in the theme, and is compared with the
average of the 50 themes in the same years. Its register index is the
theme's share of applications relative to the same window.

A theme whose words rose in print along with its share of applications was being discussed outside the register; one
whose words did not rise in print was spreading only through applications.

Stages:
  fetch     query the Ngram JSON endpoint for every word (cached in data/processed/ngram_enUS_cache.json)
  analyze   national series 1985-2022 for all 50 themes, and the 30 class-theme episodes of Table S10
  figure    50 small multiples: register share and print frequency, each relative to 1995-1999

Output: paper/results/paperB_ngrams.json, paper/figures/fig_theme_ngrams.{pdf,png}
"""
from __future__ import annotations

import json
import math
import sys
import textwrap
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
RES = REPO / "paper" / "results"
FIG = REPO / "paper" / "figures"
CACHE = PROC / "ngram_enUS_cache.json"
CORPUS, Y0, Y1 = "en-US", 1985, 2022
NWORDS, LAM = 10, 0.6
BASE = (1995, 1999)
URL = "https://books.google.com/ngrams/json"

sys.path.insert(0, str(Path(__file__).resolve().parent))
from themes_t50_page import LABELS  # noqa: E402


def log(s):
    print(s, flush=True)


def theme_words():
    import joblib
    m = joblib.load(PROC / "topic_model.joblib")
    inv = {i: w for w, i in m["vocabulary"].items()}
    comp = m["lda"].components_
    pwk = comp / comp.sum(1, keepdims=True)
    pw = comp.sum(0) / comp.sum()
    rel = LAM * np.log(pwk) + (1 - LAM) * np.log(pwk / pw)
    uni = np.array([" " not in inv[i] for i in range(comp.shape[1])])
    out = {}
    for k in range(comp.shape[0]):
        idx = [i for i in np.argsort(rel[k])[::-1] if uni[i]][:NWORDS]
        out[k] = {"words": [inv[i] for i in idx], "p": [float(pwk[k, i]) for i in idx]}
    return out


def query_term(w):
    return w.replace("-", " - ")   # the Ngram corpus splits hyphenated words into three tokens


def fetch():
    W = theme_words()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    words = {w for v in W.values() for w in v["words"]}
    # hyphenated words (six ID Manual words such as non-downloadable) return nothing in en-US through 2022, with or without
    # case folding; they are asked once more as written and otherwise left out of their themes' print index
    todo = sorted(w for w in words - set(cache) if "-" not in w) + sorted(w for w in words if "-" in w and cache.get(w) is None)
    log(f"  {len(todo)} words to fetch, {len(cache)} cached")
    for j in range(0, len(todo), 10):
        batch = todo[j:j + 10]
        ci = "false" if any("-" in w for w in batch) else "true"
        if ci == "false" and not all("-" in w for w in batch):
            raise RuntimeError("mixed batch")
        q = urllib.parse.urlencode({"content": ",".join(query_term(w) for w in batch), "year_start": Y0, "year_end": Y1,
                                    "corpus": CORPUS, "smoothing": 0, "case_insensitive": ci})
        for attempt in range(6):
            try:
                req = urllib.request.Request(f"{URL}?{q}", headers={"User-Agent": "Mozilla/5.0 (compatible; research script)"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = json.loads(r.read())
                break
            except Exception as e:  # rate limits come back as HTTP 429
                wait = 20 * (attempt + 1)
                log(f"    {e}; waiting {wait}s")
                time.sleep(wait)
        else:
            raise RuntimeError("Ngram endpoint kept failing")
        got = {}
        for d in data:
            name = d["ngram"].replace(" (All)", "")
            if d["type"] == "CASE_INSENSITIVE" or (d["type"] == "NGRAM" and name not in got):
                got[name] = d["timeseries"]
        for w in batch:
            ts = got.get(query_term(w))
            cache[w] = ts if ts is not None else None
        CACHE.write_text(json.dumps(cache))
        log(f"  {j + len(batch)}/{len(todo)}  missing: {[w for w in batch if cache[w] is None]}")
        time.sleep(2.5)


def register_national():
    num, den = None, None
    for c in [f"{i:03d}" for i in range(1, 46)]:
        m = pl.read_parquet(PROC / "theme_full" / f"mix_class{c}.parquet").filter(pl.col("fy").is_between(Y0, Y1)).sort("fy")
        yrs = m["fy"].to_numpy()
        n = m["n"].to_numpy().astype(float)
        th = np.column_stack([m[f"theta_{k}"].to_numpy() for k in range(50)])
        a = np.zeros((Y1 - Y0 + 1, 50))
        b = np.zeros(Y1 - Y0 + 1)
        a[yrs - Y0] = th * n[:, None]
        b[yrs - Y0] = n
        num = a if num is None else num + a
        den = b if den is None else den + b
    return num / den[:, None]


def wmean(s, lo, hi):
    return float(np.mean(s[lo - Y0:hi - Y0 + 1]))


def print_change(W, F, k, pre, post):
    """Weighted mean of log(post/pre) frequency over the theme's words found in print in both windows."""
    lw, ws, used = [], [], []
    for w, p in zip(W[k]["words"], W[k]["p"]):
        s = F.get(w)
        if s is None:
            continue
        a, b = wmean(s, *pre), wmean(s, *post)
        if a > 0 and b > 0:
            lw.append(math.log(b / a))
            ws.append(p)
            used.append((w, math.log(b / a)))
    if not ws:
        return None, []
    return float(np.average(lw, weights=ws)), used


def print_index(W, F, k):
    """Weighted geometric mean of word frequency relative to the base window, by year."""
    rows, ws = [], []
    for w, p in zip(W[k]["words"], W[k]["p"]):
        s = F.get(w)
        if s is None:
            continue
        s = np.asarray(s)
        b = wmean(s, *BASE)
        if b <= 0 or (s <= 0).any():
            continue
        rows.append(np.log(s / b))
        ws.append(p)
    return np.exp(np.average(np.vstack(rows), axis=0, weights=ws)) if rows else None


def boot_se(W, F, k, pre, post, B=2000):
    """Standard error of a theme's print change from resampling its words (spread across words, not years)."""
    _, used = print_change(W, F, k, pre, post)
    p = dict(zip(W[k]["words"], W[k]["p"]))
    d = np.array([u[1] for u in used])
    w = np.array([p[u[0]] for u in used])
    idx = np.random.default_rng(k).integers(0, len(d), (B, len(d)))
    return float(np.std((d[idx] * w[idx]).sum(1) / w[idx].sum(1)))


def analyze():
    """Print changes are measured against the average of the 50 themes in the same years: the words of trademark goods and
    services lose ground in the corpus as a whole (by 0.2 log points from 1995-99 to 2010-14), so a theme's words "rose in
    print" when they gained on the other themes' words."""
    W = theme_words()
    F = {w: np.asarray(v) for w, v in json.loads(CACHE.read_text()).items() if v is not None}
    R = register_national()
    memo = {}

    def rel(k, pre, post):
        if (pre, post) not in memo:
            memo[(pre, post)] = float(np.mean([print_change(W, F, j, pre, post)[0] for j in range(50)]))
        return print_change(W, F, k, pre, post)[0] - memo[(pre, post)]

    idx = {k: print_index(W, F, k) for k in range(50)}
    avg = np.exp(np.mean(np.log(np.vstack([idx[k] for k in range(50)])), axis=0))
    out = {"corpus": CORPUS, "years": [Y0, Y1], "base": BASE, "words": {k: W[k] for k in W}, "national": {}, "episodes": []}
    pre, post = (1995, 1999), (2010, 2014)
    for k in range(50):
        r = R[:, k]
        e = {"label": LABELS[k], "register_index": (r / wmean(r, *BASE)).tolist(), "print_index_relative": (idx[k] / avg).tolist(),
             "register": math.log(wmean(r, *post) / wmean(r, *pre)), "print": rel(k, pre, post), "print_se": boot_se(W, F, k, pre, post),
             "word_changes": print_change(W, F, k, pre, post)[1]}
        out["national"][k] = e
    out["drift_1995_2014"] = memo[(pre, post)]
    ep = json.loads((RES / "paperB_crowded_themes.json").read_text())["episodes"]
    for x in ep:
        k, y = x["theme"], x["y"]
        A, B, C = (y - 10, y - 6), (y - 5, y - 1), (y + 1, y + 5)
        out["episodes"].append({**{f: x[f] for f in ("cls", "theme", "y", "pre", "post", "n", "rel_all", "early_minus_late", "words")},
                                "register_class": math.log(x["post"] / x["pre"]),
                                "register_national_before": math.log(wmean(R[:, k], *B) / wmean(R[:, k], *A)),
                                "print_before": rel(k, A, B), "print_during": rel(k, B, C), "print_total": rel(k, A, C),
                                "print_total_se": boot_se(W, F, k, A, C), "word_changes": print_change(W, F, k, A, C)[1]})
    E = out["episodes"]
    T = np.array([e["print_total"] for e in E])
    EL = np.array([e["early_minus_late"][0] for e in E])
    V = np.array([e["early_minus_late"][1] ** 2 for e in E])
    S = np.array([e["rel_all"] for e in E])
    N = np.array([e["n"] for e in E], dtype=float)
    out["thirds"] = []
    for name, g in zip(("lowest", "middle", "highest"), np.array_split(np.argsort(T), 3)):
        w = 1 / V[g]
        out["thirds"].append({"third": name, "print": [float(T[g].min()), float(T[g].max())], "n": int(N[g].sum()),
                              "early_minus_late": [float((w * EL[g]).sum() / w.sum()), float(math.sqrt(1 / w.sum()))],
                              "survival": float(np.average(S[g], weights=N[g]))})
        log(f"  {name:8s} print {T[g].min():+.2f}..{T[g].max():+.2f} early-late {out['thirds'][-1]['early_minus_late'][0]:+.2f} "
            f"({out['thirds'][-1]['early_minus_late'][1]:.2f}) survival {out['thirds'][-1]['survival']:+.2f}")
    lo, hi = out["thirds"][0]["early_minus_late"], out["thirds"][2]["early_minus_late"]
    out["early_minus_late_low_minus_high"] = [lo[0] - hi[0], math.sqrt(lo[1] ** 2 + hi[1] ** 2)]
    reg = np.array([out["national"][k]["register"] for k in range(50)])
    prt = np.array([out["national"][k]["print"] for k in range(50)])
    out["national_corr"] = float(np.corrcoef(reg, prt)[0, 1])
    log(f"  national: corr(register, print) {out['national_corr']:+.2f}; drift {out['drift_1995_2014']:+.2f}")
    (RES / "paperB_ngrams.json").write_text(json.dumps(out, indent=1, default=float))


def figure(name="fig_theme_ngrams", size=(7.0, 12.2), wrap=30):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = json.loads((RES / "paperB_ngrams.json").read_text())
    yrs = np.arange(Y0, Y1 + 1)
    keep = (yrs >= 1990) & (yrs <= 2019)
    plt.rcParams.update({"font.size": 6.5, "font.family": "serif"})
    fig, axs = plt.subplots(10, 5, figsize=size, sharex=True, sharey=True)
    for k in range(50):
        ax = axs[k // 5, k % 5]
        e = D["national"][str(k)]
        ax.plot(yrs[keep], np.asarray(e["register_index"])[keep], color="black", lw=1.1, label="Share of applications")
        ax.plot(yrs[keep], np.asarray(e["print_index_relative"])[keep], color="0.45", lw=1.1, ls=(0, (3, 1.5)),
                label="Frequency in print, against the average theme")
        ax.set_yscale("log")
        ax.set_ylim(0.2, 8)
        ax.axhline(1, color="0.85", lw=0.5, zorder=0)
        ax.set_yticks([0.25, 0.5, 1, 2, 4])
        ax.set_yticklabels(["¼", "½", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xticks([1990, 2000, 2010])
        ax.set_xticklabels(["1990", "2000", "2010"])
        ax.set_title(textwrap.fill(f"{k}. {e['label']}", wrap), fontsize=5.6, loc="left", pad=2, linespacing=0.95)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(length=2, pad=1)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0), fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.985), h_pad=0.6, w_pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200)
    log("  figure written")


NOTE = REPO / "paper" / "split" / "B_early" / "notes_ngrams"


def table():
    from paperB_v5_tables import CLS, f, se, n
    D = json.loads((RES / "paperB_ngrams.json").read_text())
    NOTE.mkdir(exist_ok=True)
    pct = lambda x: 100 * (math.exp(x) - 1)  # noqa: E731
    N = D["national"]
    rows = []
    for k in sorted(N, key=lambda k: -N[k]["register"]):
        e = N[k]
        rows.append(f"{k} & {e['label']} & {f(pct(e['register']), 0)} & {f(pct(e['print']), 0)} & {se(100 * e['print_se'], 0)} \\\\")
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Change in each theme's share of applications and in its words' frequency in print, 1995--1999 to 2010--2014}\label{tab:ngnat}
\begin{tabular}{@{}rlrr@{\ }l@{}}
\toprule
& Theme & Share of & \multicolumn{2}{c}{Print, against} \\
& & applications (\%) & \multicolumn{2}{c}{average theme (\%)} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{0.8\linewidth}\scriptsize Print is the weighted geometric mean of the change in frequency of the theme's ten
most relevant words in the Google Books corpus of American English, each word weighted by its probability in the theme, minus the same
mean for all 50 themes. In parentheses, the standard error from resampling the theme's words (in percentage points, approximately).
\end{minipage}
\end{table}
"""
    (NOTE / "tab_ngnat.tex").write_text(t, encoding="utf-8")

    E = sorted(D["episodes"], key=lambda e: e["print_total"])
    rows = []
    for e in E:
        w = ", ".join(e["words"][:3])
        d = e["early_minus_late"]
        rows.append(f"{CLS.get(e['cls'], str(int(e['cls'])))} & {e['y']} & {w} & {f(pct(e['register_class']), 0)} & "
                    f"{f(pct(e['print_before']), 0)} & {f(pct(e['print_during']), 0)} & {n(e['n'])} & {f(e['rel_all'], 1)} & {f(d[0], 1)} & {se(d[1], 1)} \\\\")
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{2.5pt}
\caption{The 30 class themes whose share rose most, by the change in their words' frequency in print}\label{tab:ngep}
\begin{tabular}{@{}ll>{\raggedright\arraybackslash}p{3.4cm}rrrrrr@{\ }l@{}}
\toprule
Class & Peak & Theme words & Share & \multicolumn{2}{c}{Print, against average} & Marks & Survival vs. & \multicolumn{2}{c}{Filed by peak} \\
\cmidrule(lr){5-6}
& year & & (\%) & before (\%) & during (\%) & & class-year & \multicolumn{2}{c}{minus after} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\scriptsize Episodes as in Table S10, with each theme's three most relevant words, listed by the change in print from ten to six years before
the peak year to one to five years after it. Share: the change in the theme's share of the class's applications from the five years before
the peak year to the five years after. Print before: from ten to six years before the peak year to five to one years before; print during:
from five to one years before to one to five years after; both against the average of the 50 themes over the same years. Survival and the
last column as in Table S10.\end{minipage}
\end{table}
"""
    (NOTE / "tab_ngep.tex").write_text(t, encoding="utf-8")
    # thirds of the print change, with and without the finance episode of 2002
    for tag, keep in (("all", lambda e: True), ("without class 36 in 2002", lambda e: not (e["cls"] == "036" and e["y"] == 2002))):
        X = [e for e in D["episodes"] if keep(e)]
        T = np.array([e["print_total"] for e in X])
        for name, g in zip(("lowest", "middle", "highest"), np.array_split(np.argsort(T), 3)):
            w = np.array([1 / X[i]["early_minus_late"][1] ** 2 for i in g])
            v = np.array([X[i]["early_minus_late"][0] for i in g])
            log(f"  {tag:26s} {name:8s} k={len(g)} early-late {np.sum(w * v) / w.sum():+.2f} ({math.sqrt(1 / w.sum()):.2f})")


if __name__ == "__main__":
    for s in sys.argv[1:] or ["fetch", "analyze", "figure", "table"]:
        log(f"== {s}")
        {"fetch": fetch, "analyze": analyze, "figure": figure, "table": table}[s]()
