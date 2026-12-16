"""Shared pieces for the review_robust_* scripts (Paper B review, October 2026).

Estimator
  MultiwayOLS: least squares with one set of fixed effects absorbed by
  within-group demeaning (class x registration year unless stated), streamed in
  owner-aligned chunks, with these covariance matrices for every coefficient:
    owner      clustered by owner (the paper's published standard errors; the
               small-sample factor G/(G-1) (n-1)/(n-k) of combined_model.Design)
    <dim>      clustered by a second dimension (class-year, class x theme x
               two-year bin, segment, ...)
    2way_<dim> Cameron, Gelbach and Miller (2011): V_owner + V_dim - V_(owner x dim),
               each term with its own factor G/(G-1) (n-1)/(n-k), G the number of
               non-empty clusters of that term; if the sum has negative
               eigenvalues they are set to zero (CGM 2011, section 2.3) and the
               number replaced is recorded.
  Regressors are built chunk by chunk from base columns (a builder function),
  so no demeaned copy of the design is ever held whole.

  Wild cluster restricted bootstrap (Cameron, Gelbach and Miller 2008; the
  algebra of Roodman, MacKinnon, Nielsen and Webb 2019): for a coefficient j and
  a cluster dimension with few clusters, the null b_j = 0 is imposed, restricted
  residuals are multiplied by Webb six-point weights drawn per cluster, and the
  bootstrap t statistics use the same one-way CRVE as the observed t. 999 draws;
  symmetric p-value. Fixed effects are partialled out first (FWL); the
  bootstrap is exact when the fixed-effect groups nest within the clusters
  (cells within classes) and an approximation otherwise (segments).

Multiple testing: holm(), bh() over dicts of p-values.

Frame: build_frame() writes data/processed/review_robust_frame.parquet, one row
per registration of the paper's frame (3,104,534 rows), with every column the
models need, float32 where precision allows, and integer codes for each
clustering dimension.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

REPO = Path(__file__).resolve().parents[1]
PROC = REPO / "data" / "processed"
RES = REPO / "paper" / "results"
PARTS = PROC / "review_robust_parts"
FRAME = PROC / "review_robust_frame.parquet"
sys.path.insert(0, str(REPO / "scripts"))

DESIGN = ["log_len", "log_owner_n", "basis_44e", "basis_66a"]
MISSING = ["m_geo", "m_env"]
NCLS = ["log_ncls", "ncls2", "ncls3", "ncls4p"]
# where_it_accrues.py controls
CTRL_W = ["counsel", "itu", "log_len", "log_owner_n", "foreign", "china", "basis_44e", "basis_66a"]
# hypothesis_battery.py / teece_common.py / beer_tobacco.py controls
CTRL_B = ["counsel", "itu", "log_len", "log_owner_n", "dom_us", "dom_cn", "basis_44e", "basis_66a"]
FACTORS = ["counsel", "patents", "debut", "established", "itu", "foreign", "china", "site", "contract",
           "platform", "gpt", "invention", "consumer", "imported", "volatility", "new_demand", "colocation",
           "has_hub", "in_hub", "tech_pace", "mkt_pace", "trend", "boom", "bust"]
CLASS_GROUPS_FILE = RES / "combined_model.json"


def log(m: str):
    print(f"{time.strftime('%H:%M:%S')} {m}", file=sys.stderr, flush=True)


def peak_gb() -> float:
    from combined_model import peak_gb as pk
    return pk()


# ------------------------------------------------------------------ helpers
def recode(a: np.ndarray) -> tuple[np.ndarray, int]:
    u, inv = np.unique(np.asarray(a), return_inverse=True)
    return inv.astype(np.int64).ravel(), int(len(u))


def onehot(codes: np.ndarray, G: int) -> sp.csr_matrix:
    n = len(codes)
    return sp.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(G, n))


def webb(G: int, B: int, rng: np.random.Generator) -> np.ndarray:
    v = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5), math.sqrt(0.5), 1.0, math.sqrt(1.5)])
    return v[rng.integers(0, 6, size=(G, B))]


def pnorm2(t: float) -> float:
    return math.erfc(abs(t) / math.sqrt(2)) if np.isfinite(t) else float("nan")


def holm(ps: dict) -> dict:
    items = sorted(((k, p) for k, p in ps.items() if p == p), key=lambda kv: kv[1])
    m, run, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def bh(ps: dict) -> dict:
    items = sorted(((k, p) for k, p in ps.items() if p == p), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 1.0
    for i in range(m - 1, -1, -1):
        k, p = items[i]
        run = min(run, p * m / (i + 1))
        out[k] = min(1.0, run)
    return out


def psd_fix(V: np.ndarray) -> tuple[np.ndarray, int]:
    V = (V + V.T) / 2
    w, U = np.linalg.eigh(V)
    neg = int((w < 0).sum())
    if neg:
        V = (U * np.clip(w, 0, None)) @ U.T
    return V, neg


# ------------------------------------------------------------------ estimator
class MultiwayOLS:
    """Within-FE OLS with owner, group and two-way clustered covariances."""

    def __init__(self, fe: np.ndarray, owner: np.ndarray, dims: dict[str, np.ndarray] | None = None,
                 chunk: int = 200_000):
        self.fe, self.C = recode(fe)
        self.cnt = np.maximum(np.bincount(self.fe, minlength=self.C), 1).astype(np.float64)
        self.owner, self.Go = recode(owner)
        self.n = len(self.fe)
        self.dims = {k: recode(v) for k, v in (dims or {}).items()}
        self.order = np.argsort(self.owner, kind="stable")
        os_ = self.owner[self.order]
        self.starts = np.flatnonzero(np.r_[True, os_[1:] != os_[:-1]])
        cuts = [0]
        for t in range(chunk, self.n, chunk):
            j = int(np.searchsorted(self.starts, t))
            if j < len(self.starts) and self.starts[j] > cuts[-1]:
                cuts.append(int(self.starts[j]))
        cuts.append(self.n)
        self.cuts = sorted(set(cuts))

    def _chunks(self):
        for a, b_ in zip(self.cuts[:-1], self.cuts[1:]):
            yield a, b_, self.order[a:b_]

    def fit(self, y: np.ndarray, build, names: list[str], wcr: dict[str, list[str]] | None = None,
            B: int = 999, seed: int = 20261031, report: list[str] | None = None,
            use: list[str] | None = None) -> dict:
        """y: outcome (n,), build(ix) -> (len(ix), k) float64 design rows, names: k labels.
        wcr: {dim: [coefficient names]} for wild cluster restricted bootstrap p-values.
        report: coefficient names to return (default: all). use: dimensions to compute
        (default: all given at construction)."""
        all_dims = self.dims
        if use is not None:
            self.dims = {k: v for k, v in all_dims.items() if k in use}
        try:
            return self._fit(y, build, names, wcr, B, seed, report)
        finally:
            self.dims = all_dims

    def _fit(self, y, build, names, wcr, B, seed, report) -> dict:
        y = np.asarray(y, dtype=np.float64)
        k = len(names)
        C = self.C
        Sx = np.zeros((C, k))
        for a, b_, ix in self._chunks():
            Sx += onehot(self.fe[ix], C) @ build(ix)
        M = Sx / self.cnt[:, None]
        my = np.bincount(self.fe, weights=y, minlength=C) / self.cnt
        del Sx
        XtX = np.zeros((k, k))
        Xty = np.zeros(k)
        for a, b_, ix in self._chunks():
            c = self.fe[ix]
            Xc = build(ix) - M[c]
            yc = y[ix] - my[c]
            XtX += Xc.T @ Xc
            Xty += Xc.T @ yc
        keep = np.diag(XtX) > 1e-9
        # drop columns that are exact linear combinations of earlier kept columns (e.g. log number of
        # classes inside a sample where no application names five or more classes)
        idx_k = []
        for j in np.where(keep)[0]:
            if idx_k:
                Kx = np.array(idx_k)
                g = XtX[Kx, j]
                r = XtX[j, j] - g @ np.linalg.lstsq(XtX[np.ix_(Kx, Kx)], g, rcond=None)[0]
                if r <= 1e-9 * XtX[j, j]:
                    keep[j] = False
                    continue
            idx_k.append(j)
        kk = int(keep.sum())
        XtXk = XtX[np.ix_(keep, keep)]
        Xtyk = Xty[keep]
        b = np.linalg.solve(XtXk, Xtyk)
        A = np.linalg.inv(XtXk)
        Mk = M[:, keep]
        meat_o = np.zeros((kk, kk))
        Sd = {d: np.zeros((G, kk)) for d, (_, G) in self.dims.items()}
        meat_i = {d: np.zeros((kk, kk)) for d in self.dims}
        n_i = {d: 0 for d in self.dims}
        sse = 0.0
        for a, b_, ix in self._chunks():
            c = self.fe[ix]
            Xc = build(ix)[:, keep] - Mk[c]
            e = (y[ix] - my[c]) - Xc @ b
            sse += float(e @ e)
            U = Xc * e[:, None]
            st = self.starts[(self.starts >= a) & (self.starts < b_)] - a
            So = np.add.reduceat(U, st, axis=0)
            meat_o += So.T @ So
            for d, (codes, G) in self.dims.items():
                g = codes[ix]
                Sd[d] += onehot(g, G) @ U
                _, inv = np.unique(self.owner[ix] * G + g, return_inverse=True)
                inv = inv.ravel()
                ni = int(inv.max()) + 1
                Si = onehot(inv, ni) @ U
                meat_i[d] += Si.T @ Si
                n_i[d] += ni
            del Xc, e, U, So
        n = self.n

        def fac(G):
            return (G / (G - 1)) * ((n - 1) / (n - kk)) if G > 1 else float("nan")

        Vs = {"owner": fac(self.Go) * A @ meat_o @ A}
        info = {"n": n, "k": kk, "clusters": {"owner": self.Go}, "neg_eig": {}}
        for d, (_, G) in self.dims.items():
            md = Sd[d].T @ Sd[d]
            Vd = fac(G) * A @ md @ A
            Vi = fac(n_i[d]) * A @ meat_i[d] @ A
            V2, neg = psd_fix(Vs["owner"] + Vd - Vi)
            Vs[d] = Vd
            Vs[f"2way_{d}"] = V2
            info["clusters"][d] = G
            info["clusters"][f"owner_x_{d}"] = n_i[d]
            info["neg_eig"][d] = neg
        idx = np.where(keep)[0]
        kept = [names[j] for j in idx]
        out = {"_info": info, "_names": kept, "_b": b, "_V": Vs}
        rep = set(report) if report else set(kept)
        coefs = {}
        for i, nm in enumerate(kept):
            if nm not in rep:
                continue
            row = {"b": float(b[i])}
            for t, V in Vs.items():
                row[f"se_{t}"] = float(math.sqrt(max(V[i, i], 0.0)))
            coefs[nm] = row
        out["coef"] = coefs
        if wcr:
            for d, js in wcr.items():
                js = [j for j in js if j in kept]
                if not js:
                    continue
                pw = self._wcr(y, build, keep, Mk, my, A, b, XtXk, Xtyk, d, [kept.index(j) for j in js],
                               Vs[d], kk, B, seed)
                for j, p in zip(js, pw):
                    if j in coefs:
                        coefs[j][f"p_wcr_{d}"] = p
        return out

    def _wcr(self, y, build, keep, Mk, my, A, b, XtX, Xty, d, js, Vd, kk, B, seed):
        codes, G = self.dims[d]
        J = len(js)
        BT = np.zeros((kk, J))
        for jj, j in enumerate(js):
            o = [i for i in range(kk) if i != j]
            BT[o, jj] = np.linalg.solve(XtX[np.ix_(o, o)], Xty[o])
        S = np.zeros((J, G, kk))
        Q = np.zeros((J, G, kk))
        # for clusters that do not nest the fixed-effect groups: Z[g, f] = sum over rows in
        # g and f of x'a_j, E[f, h] = sum over rows in f and h of the restricted residual,
        # so the re-demeaning of the wild residuals enters exactly
        C = self.C
        Z = np.zeros((J, G, C))
        E_ = np.zeros((J, C, G))
        Aj = A[:, js]
        for a, b_, ix in self._chunks():
            c = self.fe[ix]
            g = codes[ix]
            Xc = build(ix)[:, keep] - Mk[c]
            yc = y[ix] - my[c]
            H = onehot(g, G)
            E = yc[:, None] - Xc @ BT
            Vv = Xc @ Aj
            for jj in range(J):
                S[jj] += H @ (Xc * E[:, jj:jj + 1])
                Q[jj] += H @ (Xc * Vv[:, jj:jj + 1])
                Z[jj] += np.bincount(g * C + c, weights=Vv[:, jj], minlength=G * C).reshape(G, C)
                E_[jj] += np.bincount(c * G + g, weights=E[:, jj], minlength=C * G).reshape(C, G)
            del Xc, E, Vv
        n = self.n
        f = (G / (G - 1)) * ((n - 1) / (n - kk))
        out = []
        for jj, j in enumerate(js):
            rng = np.random.default_rng(seed + 7919 * jj + 104729 * G)
            W = webb(G, B, rng)
            cg = S[jj] @ A[:, j]
            R = S[jj] @ A
            D = Q[jj] @ R.T + (Z[jj] / self.cnt[None, :]) @ E_[jj]
            bstar = cg @ W
            U = cg[:, None] * W - D @ W
            vstar = f * (U ** 2).sum(0)
            tstar = bstar / np.sqrt(np.maximum(vstar, 1e-300))
            tobs = b[j] / math.sqrt(max(Vd[j, j], 1e-300))
            # a draw of all-equal weights reproduces |t| exactly; count such ties as exceedances
            out.append(float((np.abs(tstar) >= abs(tobs) * (1 - 1e-9)).mean()))
        return out


def lincomb(res: dict, w: dict[str, float]) -> dict:
    """Estimate and SE of sum_k w_k b_k under every covariance in res."""
    names = res["_names"]
    a = np.zeros(len(names))
    for k, wk in w.items():
        a[names.index(k)] = wk
    out = {"b": float(a @ res["_b"])}
    for t, V in res["_V"].items():
        out[f"se_{t}"] = float(math.sqrt(max(a @ V @ a, 0.0)))
    return out


def slim(res: dict, keep_V: list[str] | None = None) -> dict:
    """JSON-ready copy of a fit: coefficients, info, and (optionally) covariance blocks."""
    o = {"coef": res["coef"], "info": res["_info"]}
    if keep_V:
        names = res["_names"]
        ix = [names.index(k) for k in keep_V if k in names]
        o["V"] = {"names": [names[i] for i in ix],
                  **{t: V[np.ix_(ix, ix)].tolist() for t, V in res["_V"].items()}}
    return o


# ------------------------------------------------------------------ frame
def build_frame() -> None:
    """One row per frame registration with every column the review_robust models use."""
    import combined_model as cm
    t0 = time.time()
    d = cm.frame()
    log(f"[frame] combined_model.frame: {d.height:,} rows, peak {peak_gb():.2f} GB")
    flt = [c for c in d.columns if d[c].dtype in (pl.Float64,) and c not in ("surv", "tp_raw", "mp_raw")]
    d = d.with_columns([pl.col(c).cast(pl.Float32) for c in flt] + [pl.col("surv").cast(pl.Float32)])
    gc.collect()
    # extra columns are joined onto a narrow key frame and attached by position (hstack),
    # so the wide frame is never copied by a join
    key = d.select("serial_number", "cls").with_row_index("_i")
    rf = pl.read_parquet(PROC / "review_frame.parquet",
                         columns=["serial_number", "cls", "atyp", "n_cls", "seg"] + NCLS)
    ex = key.join(rf.with_columns([pl.col(c).cast(pl.Float32) for c in ["atyp"] + NCLS]),
                  on=["serial_number", "cls"], how="left")
    del rf
    gc.collect()
    from hypothesis_battery import VOCAB
    bcols = (["serial_number", "fy", "top_theme", "dom_us", "dom_cn", "tech_pace", "mkt_pace", "q", "z", "prior"]
             + [f"v_{n}" for n in VOCAB] + [f"arr_{n}" for n in VOCAB])
    bf = pl.read_parquet(PROC / "battery_frame.parquet", columns=bcols)
    # hypothesis_battery.py H15: years since the vocabulary's arrival in the class
    ords = [pl.when(pl.col(f"v_{n}")).then(pl.col("fy") - pl.col(f"arr_{n}")) for n in VOCAB]
    bf = bf.with_columns(pl.min_horizontal(ords).alias("yrs_since_arrival"),
                         pl.any_horizontal([pl.col(f"v_{n}") for n in VOCAB]).fill_null(False).alias("anyvocab"))
    bf = bf.select("serial_number", "top_theme", pl.col("dom_us").cast(pl.Float32).fill_null(0.0),
                   pl.col("dom_cn").cast(pl.Float32).fill_null(0.0),
                   pl.col("tech_pace").alias("tp_raw"),
                   pl.col("mkt_pace").alias("mp_raw"), "q", pl.col("z").cast(pl.Float32),
                   "prior", "yrs_since_arrival", "anyvocab")
    ex = ex.join(bf, on="serial_number", how="left")
    del bf
    gc.collect()
    st = []
    for c in sorted(key["cls"].unique().to_list()):
        s = pl.read_parquet(PROC / f"tm_class{c}.parquet", columns=["serial_number", "status_code"])
        st.append(s.join(key.filter(pl.col("cls") == c).select("serial_number"), on="serial_number", how="semi"))
    st = pl.concat(st).unique("serial_number")
    ex = ex.join(st, on="serial_number", how="left").with_columns(
        pl.when(pl.col("status_code") == "800").then(100.0)
        .when(pl.col("status_code").is_in(["710", "900"])).then(0.0).otherwise(None)
        .cast(pl.Float32).alias("renew")).drop("status_code")
    del st, key
    gc.collect()
    ex = ex.sort("_i")
    if ex.height != d.height or not (ex["serial_number"] == d["serial_number"]).all():
        raise SystemExit("[frame] extra columns are not aligned with the frame")
    d = d.hstack(ex.drop("_i", "serial_number", "cls").get_columns())
    del ex
    gc.collect()
    log(f"[frame] extras attached; peak {peak_gb():.2f} GB")
    # clustering codes
    d = d.with_columns(
        pl.col("cell").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("g_cell"),
        pl.col("owner_key").cast(pl.Categorical).to_physical().cast(pl.Int32).alias("g_owner"),
        pl.col("cls").cast(pl.Int32).alias("g_cls"),
        (pl.col("cls").cast(pl.Int32) * 100 + (pl.col("fy") - 1950)).cast(pl.Int32).alias("g_cfy"),
        (pl.col("cls").cast(pl.Int32) * 100 + pl.col("top_theme").cast(pl.Int32)).alias("g_ct"),
        ((pl.col("cls").cast(pl.Int32) * 100 + pl.col("top_theme").cast(pl.Int32)) * 100
         + (pl.col("fy") - 1990) // 2).cast(pl.Int32).alias("g_ct2"),
        pl.col("seg").cast(pl.Int32).alias("g_seg"),
        pl.col("reg_year").cast(pl.Int16), pl.col("fy").cast(pl.Int16), pl.col("half").cast(pl.Int8),
        pl.col("n_cls").cast(pl.Int16))
    d = d.drop("lasso_rows")
    d.write_parquet(FRAME)
    log(f"[frame] wrote {FRAME} ({d.height:,} rows, {len(d.columns)} columns) in {time.time() - t0:.0f} s; "
        f"peak {peak_gb():.2f} GB")


def load(cols: list[str], sample: str = "all") -> pl.DataFrame:
    """Read the frame (only cols) restricted to a sample:
    all | single (one Nice class) | p1 (registered 2002-2010) | p2 (2011-2018) |
    hA (owner-hash half used to form the class groups) | hB (the other half)."""
    need = list(dict.fromkeys(cols + ["n_cls", "reg_year", "half"]))
    lf = pl.scan_parquet(FRAME).select(need)
    flt = {"all": None, "single": pl.col("n_cls") == 1, "p1": pl.col("reg_year") <= 2010,
           "p2": pl.col("reg_year") >= 2011, "hA": pl.col("half") == 0, "hB": pl.col("half") == 1,
           "test": pl.col("g_cls").is_in([3, 32, 34])}[sample]
    if flt is not None:
        lf = lf.filter(flt)
    return lf.collect()


def save_part(name: str, obj: dict):
    PARTS.mkdir(parents=True, exist_ok=True)
    p = PARTS / f"{name}.json"
    p.write_text(json.dumps(obj, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    log(f"[part] {p.name}")


def read_part(name: str) -> dict | None:
    p = PARTS / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None
