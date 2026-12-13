#!/usr/bin/env python3
"""Scrape closed Mac.Bid auctions into SQLite, keeping bid histories only for
lots that pass a filter (default: condition LIKE NEW, retail price > $500).

Uses the unauthenticated JSON API the mac.bid front end calls:
  GET /auctions/{auction_id}?pg=N&ppg=50   auction metadata + one page of lots
  GET /auctions/lot/{lot_id}/bid-history   every bid, incl. hidden proxy maxima

/past-auctions ignores paging (latest 50 only), so auctions are enumerated by
their sequential integer IDs. The run is resumable: scanned auctions are
recorded and skipped next time.

Usage:
  python macbid_scrape.py --db macbid.sqlite --from-id 105200 --to-id 100000
  python macbid_scrape.py --db macbid.sqlite --latest 300     # newest ~300 IDs
Options: --min-retail 500 --conditions "LIKE NEW" --delay 1.0

Timestamp caveat: lot `closed_date` / `expected_close_date` appear to be US
Eastern local time labelled 'Z'; bid `bid_time` / `lot_end_time` are true UTC.
Use the bid-history times for timing analysis.
"""
import argparse, json, sqlite3, sys, time, urllib.error, urllib.request

API = "https://api.macdiscount.com"
UA = "Mozilla/5.0 (research scraper; low rate)"

SCHEMA = """
CREATE TABLE IF NOT EXISTS auctions (
  id INTEGER PRIMARY KEY, auction_number TEXT, location_id INTEGER, location_name TEXT,
  opening_date TEXT, closing_date TEXT, auction_type_id INTEGER, is_open INTEGER,
  extension_window_seconds INTEGER, time_extension_seconds INTEGER,
  stagger_close_seconds INTEGER, lot_fee_override REAL, buyers_premium_override REAL,
  n_lots INTEGER, n_kept INTEGER, raw TEXT);
CREATE TABLE IF NOT EXISTS scanned (auction_id INTEGER PRIMARY KEY, status TEXT, ts TEXT);
CREATE TABLE IF NOT EXISTS lots (
  id INTEGER PRIMARY KEY, auction_id INTEGER, lot_number TEXT, inventory_id INTEGER,
  asin TEXT, title TEXT, product_name TEXT, category TEXT, condition_name TEXT,
  retail_price REAL, is_pallet INTEGER, total_bids INTEGER, unique_bidders INTEGER,
  winning_bid_amount REAL, winning_customer_id INTEGER, closed_date TEXT,
  date_created TEXT, raw TEXT, bids_fetched INTEGER DEFAULT 0);
CREATE TABLE IF NOT EXISTS bids (
  lot_id INTEGER, seq INTEGER, anon_id TEXT, bid_type TEXT, bid_amount REAL,
  displayed_bid REAL, bid_time TEXT, lot_end_time TEXT, is_matched_proxy INTEGER,
  is_current_winner INTEGER, PRIMARY KEY (lot_id, seq));
CREATE INDEX IF NOT EXISTS lots_asin ON lots(asin);
CREATE INDEX IF NOT EXISTS bids_lot ON bids(lot_id);
"""


class Client:
    def __init__(self, delay):
        self.delay, self.last = delay, 0.0

    def get(self, path, tries=5):
        for k in range(tries):
            wait = self.delay - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            try:
                req = urllib.request.Request(API + path, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code in (403, 404):
                    return None
                if e.code == 429 or e.code >= 500:
                    time.sleep(min(60, 2 ** (k + 2)))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
                time.sleep(min(60, 2 ** (k + 2)))
        print(f"  giving up on {path}", file=sys.stderr)
        return None


def keep(lot, conditions, min_retail):
    return ((lot.get("condition_name") or "").strip().upper() in conditions
            and (lot.get("retail_price") or 0) > min_retail)


def scan_auction(db, cli, aid, conditions, min_retail):
    lots, meta, pg = [], None, 1
    while True:
        d = cli.get(f"/auctions/{aid}?pg={pg}&ppg=50")
        if not d or "id" not in d:
            return "missing" if pg == 1 else "partial"
        if meta is None:
            meta = {k: v for k, v in d.items() if k != "items"}
            if meta.get("is_open"):
                return "open"  # revisit after it closes
        items = d.get("items") or []
        lots += items
        if len(items) < 50:
            break
        pg += 1
    kept = [l for l in lots if keep(l, conditions, min_retail)]
    db.execute("INSERT OR REPLACE INTO auctions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
        aid, meta.get("auction_number"), meta.get("location_id"), meta.get("location_name"),
        meta.get("opening_date"), meta.get("closing_date"), meta.get("auction_type_id"),
        meta.get("is_open"), meta.get("extension_window_seconds"),
        meta.get("time_extension_seconds"), meta.get("stagger_close_seconds"),
        meta.get("lot_fee_override"), meta.get("buyers_premium_override"),
        len(lots), len(kept), json.dumps(meta)))
    for l in kept:
        db.execute("""INSERT OR IGNORE INTO lots (id,auction_id,lot_number,inventory_id,asin,title,
            product_name,category,condition_name,retail_price,is_pallet,total_bids,unique_bidders,
            winning_bid_amount,winning_customer_id,closed_date,date_created,raw)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""", (
            l["id"], aid, l.get("lot_number"), l.get("inventory_id"), l.get("upc"), l.get("title"),
            l.get("product_name"), l.get("category"), l.get("condition_name"), l.get("retail_price"),
            l.get("is_pallet"), l.get("total_bids"), l.get("unique_bidders"),
            l.get("winning_bid_amount"), l.get("winning_customer_id"), l.get("closed_date"),
            l.get("date_created"), json.dumps(l)))
    db.commit()
    return f"ok lots={len(lots)} kept={len(kept)}"


def fetch_bids(db, cli):
    todo = db.execute("SELECT id FROM lots WHERE bids_fetched=0 AND total_bids>0").fetchall()
    for (lid,) in todo:
        d = cli.get(f"/auctions/lot/{lid}/bid-history")
        if d is None:
            continue
        bids = d.get("bids") or []
        # API returns newest first; store chronological sequence
        for seq, b in enumerate(reversed(bids)):
            db.execute("INSERT OR REPLACE INTO bids VALUES (?,?,?,?,?,?,?,?,?,?)", (
                lid, seq, b.get("anonId"), b.get("bidType"), b.get("bid_amount"),
                b.get("displayedBid"), b.get("bid_time"), b.get("lot_end_time"),
                int(bool(b.get("isMatchedProxy"))), int(bool(b.get("isCurrentWinner")))))
        db.execute("UPDATE lots SET bids_fetched=1 WHERE id=?", (lid,))
        db.commit()
    db.execute("UPDATE lots SET bids_fetched=1 WHERE total_bids=0")
    db.commit()
    return len(todo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="macbid.sqlite")
    ap.add_argument("--from-id", type=int, help="highest auction ID to scan (inclusive)")
    ap.add_argument("--to-id", type=int, help="lowest auction ID to scan (inclusive)")
    ap.add_argument("--latest", type=int, help="scan this many IDs below the newest closed auction")
    ap.add_argument("--min-retail", type=float, default=500.0)
    ap.add_argument("--conditions", default="LIKE NEW", help="comma-separated, case-insensitive")
    ap.add_argument("--delay", type=float, default=1.0, help="seconds between requests")
    ap.add_argument("--rescan", action="store_true", help="rescan auctions already marked done")
    a = ap.parse_args()

    conditions = {c.strip().upper() for c in a.conditions.split(",")}
    db = sqlite3.connect(a.db)
    db.executescript(SCHEMA)
    cli = Client(a.delay)

    if a.latest:
        newest = max(x["id"] for x in cli.get("/past-auctions?pg=1&ppg=50"))
        hi, lo = newest, newest - a.latest + 1
    else:
        if a.from_id is None or a.to_id is None:
            ap.error("give --latest N or both --from-id and --to-id")
        hi, lo = max(a.from_id, a.to_id), min(a.from_id, a.to_id)

    done = {r[0] for r in db.execute(
        "SELECT auction_id FROM scanned WHERE status LIKE 'ok%' OR status='missing'")}
    for aid in range(hi, lo - 1, -1):
        if aid in done and not a.rescan:
            continue
        status = scan_auction(db, cli, aid, conditions, a.min_retail)
        db.execute("INSERT OR REPLACE INTO scanned VALUES (?,?,datetime('now'))", (aid, status))
        db.commit()
        print(aid, status, flush=True)
        if status.startswith("ok") and " kept=0" not in status:
            fetch_bids(db, cli)
    n = fetch_bids(db, cli)
    lots = db.execute("SELECT count(*) FROM lots").fetchone()[0]
    bids = db.execute("SELECT count(*) FROM bids").fetchone()[0]
    print(f"done: {lots} lots kept, {bids} bids stored ({n} histories fetched in final pass)")


if __name__ == "__main__":
    main()
