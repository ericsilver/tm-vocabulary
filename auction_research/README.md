# Mac.Bid auction research

Scraper and (later) agent-based model for studying how bidders on Mac.Bid form
and reveal willingness to pay.

## Data source

Mac.Bid's web front end reads an unauthenticated JSON API at `api.macdiscount.com`
(`robots.txt` on www.mac.bid is `Allow: /`). Endpoints used:

| Endpoint | Content |
|---|---|
| `/auctions/{id}?pg=N&ppg=50` | auction rules (`extension_window_seconds`, `time_extension_seconds`, `stagger_close_seconds`, fees) + 50 lots per page: ASIN (`upc`), `retail_price`, `condition_name`, `total_bids`, `unique_bidders`, `winning_bid_amount`, `winning_customer_id` |
| `/auctions/lot/{id}/bid-history` | every bid: `anonId` (per-lot bidder number), `bidType` (manual/proxy), `bid_amount` (the bidder's proxy **maximum**, hidden on the site), `displayedBid`, ms timestamps |

`/past-auctions` ignores paging and returns only the latest 50 auctions, so the
scraper walks auction IDs, which are sequential. Histories are present back to at
least 2025.

Known limits:
- `anonId` is per lot. Losing bidders can't be followed across lots; winners can
  (`winning_customer_id`).
- Lot `closed_date` looks like US Eastern time labelled `Z`; bid times are true UTC.
- Bid history rows exceed `total_bids` because automatic proxy responses are listed.
- Undocumented API: it can change or close without notice.

## Usage

```
python macbid_scrape.py --db macbid.sqlite --latest 500          # newest 500 auction IDs
python macbid_scrape.py --db macbid.sqlite --from-id 105200 --to-id 90000
```

Defaults: condition `LIKE NEW`, `retail_price > 500`, 1 request/second. Every lot
of every auction must still be listed to apply the filter; only bid histories are
restricted. Resumable: rerun the same command and finished auctions are skipped.
Auctions still open are recorded as `open` and picked up on a later run.

Tables: `auctions`, `scanned`, `lots` (filtered lots only), `bids` (chronological
`seq` per lot).

## Model note: how much to bid immediately under absence risk

Private value v, unknown now, with mean μ given current information. The bidder
places a proxy maximum b now. With probability q they can't return before the
close; with probability 1−q they return, learn v, and can raise (not lower) the
maximum. Rivals are passive (the price p they set doesn't react to b).

Expected payoff:

    q·E[(v−p)·1{p<b}] + (1−q)·E[(v−p)·1{p<max(b,v)}]

Differentiating in b, the price density f_p(b) factors out, giving

    q·(μ − b) = (1 − q)·E[(b − v)⁺]

- q = 0: b* = any value ≤ the lower bound L of v (bidding L now is harmless).
- q = 1: b* = μ (standard result for a second-price auction with uncertain own value).
- 0 < q < 1: L < b* < μ, increasing in q. "Bid your known minimum now" is too
  timid whenever there is any risk of absence. Bidding a known maximum H now is
  too aggressive unless q = 1 and μ = H.

This does not hold when rivals react to early bids (step-by-step bidders,
attachment, herding). The agent-based model is for measuring how much those
reactions cost.

## Running locally (multi-day scrape)

Needs only Python 3.8+ (standard library). From this folder:

```
# resume the main backfill: both conditions, retail > $500, newest to older
python3 macbid_scrape.py --db data/macbid_full.sqlite --from-id 105480 --to-id 90000 \
    --conditions "LIKE NEW,OPEN BOX" --min-retail 500 --delay 1.0

# later, pick up auctions that were open during the first pass, plus new ones
python3 macbid_scrape.py --db data/macbid_full.sqlite --from-id 106500 --to-id 105000 \
    --conditions "LIKE NEW,OPEN BOX" --min-retail 500
```

Interrupt with Ctrl-C at any time; rerunning skips finished auctions and fetches any
bid histories not yet stored. Auctions marked `open` are retried on each run.
To keep a laptop awake on macOS: prefix the command with `caffeinate -i`.

State at hand-off (2026-12-14): `data/macbid_full.sqlite` has auctions
105332–105480 scanned (many still open at the time). `data/test_likenew.sqlite` is the
earlier test pass (105000–105130, LIKE NEW only) and can be discarded once the full
run covers that range.

## Findings so far

- Open lots: the bid-history endpoint returns the current leader's proxy maximum
  (`bid_amount` on the row with `isCurrentWinner`), which the site hides. Example:
  leader max $60 while the site displays $41.
- Money left on the table (winner's stated max − price), test pass, 70 lots:
  $1,461 on $22,376 of revenue = 6.5%. 71% of winners show no gap, because their
  winning bid was a manual bid at the price, so this is a lower bound.
