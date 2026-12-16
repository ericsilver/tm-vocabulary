"""Dates of first use claimed for each class of each application, from the USPTO trademark annual archives.

Each <classification> in a case file carries the applicant's sworn dates of first use anywhere and first use in commerce for
that class. Use-based applications state them at filing; intent-to-use applications state them later, in the statement of
use. Dates are YYYYMMDD; the office records a missing day or month as 00.

Reads the local archives in data/raw (no download), one worker per part.

Output: data/processed/first_use.parquet, one row per serial number and international class:
  serial_number, filing_date, intl_class, first_use_anywhere, first_use_commerce
"""
from __future__ import annotations

import gzip
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from lxml import etree

REPO = Path(__file__).resolve().parents[1]
RAW = REPO / "data" / "raw"
SHARDS = REPO / "data" / "processed" / "first_use_shards"
OUT = REPO / "data" / "processed" / "first_use.parquet"
SCHEMA = pa.schema([(c, pa.string()) for c in ("serial_number", "filing_date", "intl_class", "first_use_anywhere", "first_use_commerce")])


def _t(e, tag):
    n = e.find(tag) if e is not None else None
    return (n.text or "").strip() if n is not None and n.text else ""


def one_part(zpath: str) -> str:
    zpath = Path(zpath)
    shard = SHARDS / f"{zpath.stem}.parquet"
    if shard.exists():
        return f"{zpath.name}: exists"
    rows = {c: [] for c in SCHEMA.names}
    with zipfile.ZipFile(zpath) as zf:
        for member in zf.namelist():
            if not (member.endswith(".xml") or member.endswith(".xml.gz")):
                continue
            with zf.open(member) as fh:
                if member.endswith(".gz"):
                    fh = gzip.GzipFile(fileobj=io.BufferedReader(fh))
                for _, el in etree.iterparse(fh, events=("end",), tag="case-file", recover=True):
                    serial = _t(el, "serial-number")
                    fdate = _t(el.find("case-file-header"), "filing-date")
                    cl = el.find("classifications")
                    if serial and cl is not None:
                        for c in cl.findall("classification"):
                            fa, fc = _t(c, "first-use-anywhere-date"), _t(c, "first-use-in-commerce-date")
                            codes = [(x.text or "").strip() for x in c.findall("international-code")] or [""]
                            for code in codes:
                                rows["serial_number"].append(serial)
                                rows["filing_date"].append(fdate)
                                rows["intl_class"].append(code)
                                rows["first_use_anywhere"].append(fa)
                                rows["first_use_commerce"].append(fc)
                    el.clear()
                    while el.getprevious() is not None:
                        del el.getparent()[0]
    tmp = shard.with_suffix(".tmp")
    pq.write_table(pa.table(rows, schema=SCHEMA), tmp, compression="zstd")
    tmp.replace(shard)
    return f"{zpath.name}: {len(rows['serial_number']):,}"


def main() -> int:
    SHARDS.mkdir(parents=True, exist_ok=True)
    parts = sorted(RAW.glob("apc*.zip"))
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    with ProcessPoolExecutor(workers) as ex:
        futs = [ex.submit(one_part, str(p)) for p in parts]
        for i, f in enumerate(as_completed(futs), 1):
            print(f"[{i}/{len(parts)}] {f.result()}", flush=True)
    with pq.ParquetWriter(OUT, SCHEMA, compression="zstd") as w:
        for s in sorted(SHARDS.glob("*.parquet")):
            w.write_table(pq.read_table(s))
    print(f"wrote {OUT}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
