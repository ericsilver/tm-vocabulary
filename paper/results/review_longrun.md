# Owners that start far from their industry's leading location do not catch up over 15 years

**Answer.** No, not in the trademark record. The cohort is 935,152 US owners whose first application is dated 1995-2009. Those that start within 10 miles of their class's leading location are more likely to reach the right tail at 5, 10 and 15 years. The periphery's relative position changes little between 5 and 15 years:

- **Raw rates.** 1.50% of owners within 10 miles reach the top 1% of further applications by five years, against 0.96% of owners 200 or more miles away. At 15 years the rates are 1.45% and 0.96%. The far-to-center ratio is 0.65 (SE 0.03) at 5 years and 0.67 (SE 0.03) at 15, a change of +0.02 (SE 0.01).
- **Adjusted.** With debut class x year fixed effects, filing controls and local density, the right-tail difference is near zero at every horizon: +0.01 points (SE 0.05) at 5 years and -0.04 (SE 0.05) at 15. The ratio goes from 0.99 to 1.04, a change of +0.05 (SE 0.03).
- **Where the periphery gains with the horizon, the gains are small.**
  - Still filing: the far-to-center ratio rises from 0.98 to 1.04 (change +0.07, SE 0.02), or from 0.82 to 0.90 without the density control.
  - 10+ further applications, without the density control: from 0.77 to 0.82 (change +0.05, SE 0.01).
  - The top 1% shows no comparable gain.

Tables: `paper/split/B_teece/tab_review_longrun.tex`. All numbers: `paper/results/review_longrun.json`.

## Holding local density removes the center's right-tail lead at every horizon

| Within 10 miles, against 200+ (points) | Top 1%, 5 yrs | Top 1%, 15 yrs | Still filing, 5 yrs | Still filing, 15 yrs |
|---|---|---|---|---|
| Class x year fixed effects only | +0.54 (0.05) | +0.49 (0.05) | +1.76 (0.14) | +0.60 (0.07) |
| plus filing controls | +0.37 (0.04) | +0.33 (0.04) | +1.33 (0.11) | +0.40 (0.06) |
| plus local density (main) | +0.01 (0.05) | -0.04 (0.05) | +0.16 (0.14) | -0.14 (0.10) |
| plus national-center bands | +0.01 (0.08) | -0.01 (0.08) | +0.33 (0.17) | -0.05 (0.10) |

- **The lead goes with local filing density, which peaks at the leading location.** Within 10 miles, the median debut cell holds 31,518 other owners' registrations in the period, against 996 beyond 200 miles. New York leads 80 of 135 class-periods, and leading cells within 50 miles of New York cover the classes of 89% of owners. Adding distance to the nearest national center leaves the top-1% coefficients near zero.
- **Without the density control, the center's top-1% lead is nearly the same at 15 years as at 5.** The far-to-center ratio is 0.72 (SE 0.02) at 5 years and 0.74 (SE 0.02) at 15.

## Acquisitions are more common near the center only before local density is held

- **Fixed effects only.** Owners within 10 miles are more often acquired by 15 years (+1.01 points, SE 0.13, on a 5.2% base). They are less often one-and-done (no further application: -4.65, SE 0.40).
- **With local density held,** both signs reverse. Acquisitions are -0.42 (SE 0.21) and one-and-done is +0.80 (SE 0.32).
- **Within 10 miles of a national center,** density held, acquisitions by 15 years are -1.22 (SE 0.24) and still filing or acquired is -1.43 (SE 0.27).

## Organizations do better far from the leading location and individuals worse; neither gap changes with the horizon

- **Organizations (68% of owners).** Owners 200+ miles away reach 10+ further applications more often than owners within 10 miles: ratio 1.14 (SE 0.07) at 5 years and 1.13 (SE 0.04) at 15. Within 10 miles, organizations are less often acquired (-0.63, SE 0.23, at 15 years) and more often one-and-done (+1.50, SE 0.40).
- **Individuals (32%).** The ratio is 0.67 (SE 0.09) at 5 years and 0.70 (SE 0.08) at 15.

## In technology classes the leading location is New York, where debuts do worse; near the Bay Area debuts are acquired and grow more

- **The leading location.** By registration counts, New York leads classes 009, 038 and 042 in all three periods. Technology debuts within 10 miles of New York are less often in the top 1% at 5 years (-0.21, SE 0.09) and at 15 (-0.20, SE 0.08). Their far-to-center ratio is 1.28 (SE 0.14) at 5 years and 1.26 (SE 0.13) at 15.
- **Near the Bay Area.** Technology debuts within 10 miles of San Francisco or San Jose number 7,615 owners in 7 cells. Against debuts 200+ miles away, they are more often acquired by 15 years (+2.38, SE 0.60, on a 6.5% base) and more often reach 10+ further applications (+1.36, SE 0.44).
- **Their still-filing edge fades.** It is +1.15 (SE 0.49) at 5 years and -0.10 (SE 0.23) at 15, consistent with acquired firms ceasing to file under their own name. Still filing or acquired stays +2.25 (SE 0.65) at 15 years. The far-to-near ratio rises from 0.86 to 1.03 for still filing (change +0.17, SE 0.07) and from 0.81 to 0.91 for the top 1% (change +0.10, SE 0.06). For 10+ further applications it is 0.76 (SE 0.11) at 5 years and 0.73 (SE 0.06) at 15.

## Other checks

- **Other samples.** The near-zero top-1% difference within 10 miles at 15 years holds for owner names of 12+ characters (-0.01, SE 0.05) and for debut years 2001-2007 (+0.06, SE 0.06).
- **Current-owner names, the frame's identity (951,431 owners).** The top-1% difference within 10 miles is -0.03 (SE 0.05) at 5 years and +0.01 (SE 0.05) at 15. The still-filing ratio goes from 0.96 to 1.00.
- **Leading cells.** The full-record leading cell matches `review_geo.py`'s frame-based cell in 84% of class-periods, covering 96% of owners.
- **Renewal.** The debut registration's ten-year renewal (25.1% of debut applications registered by 2014) is 1.41 points (SE 0.51) higher within 10 miles and 1.41 (SE 0.42) higher at 100-200 miles.
- **Form D and listing.** A Form D after the debut (0.97%) is 0.26 points (SE 0.11) less common within 10 miles. A listing within 15 years (0.071%) is 0.035 points (SE 0.014) less common there.

## Omniture and Shopify (illustration only)

- **Omniture.** Its first application in the record (2003-03-31, class 35) came from Orem, Utah, 1,963 miles from class 35's leading location (New York) and 471 miles from the nearest national center (Phoenix). It filed 7 further applications within five years and assigned its marks to Adobe Systems Incorporated (recorded 2009-11-12). Under current-owner names those applications belong to Adobe, and `teece_acquired.parquet` flags none of them.
- **Shopify.** Its US applications, from 2006 on, were filed from Ottawa, Ontario, first as Jaded Pixel Technologies. They fall outside the US geocoding.
- **Why these cases cannot test the claim.** They were chosen because they succeeded (Denrell 2003).

## Cohort, location and outcomes

- **Owners are applicants as filed.** The case file lists owners latest first, so the owner name in the class files and the 2002-2018 frame is the current owner. On 12.0% of the 12,805,024 applications, the normalized applicant name differs from it. The applicant comes from each of the 13,993,768 case files: party type 10 (89%), otherwise the lowest party type, the rule `owner_geo` uses for the location. Names are normalized as in the frame and linked through 288,852 recorded name changes (157,493 name pairs; 5 components of more than 25 names left unlinked).
- **Cohort.** The owner's first application is dated 1995-01-01 to 2009-12-31, with a geocoded US address at that application. Applications in the record run from 1884-04-07 to 2026-04-03. The 1995 start leaves over a decade of earlier record. 2009 is the last debut year whose 15-year still-filing window (14 to 16 years after the debut) closes inside the record. The window holds 1,122,420 debut owners, of whom 935,152 are geocoded in the US.
- **Location.** Distance from the debut ZIP centroid to:
  - the leading 0.25-degree cell (most US registrations) of the debut's lowest class in its five-year filing period;
  - the nearest of the ten national centers in `review_geo.json`.
- **Outcomes at 5, 10 and 15 years:**
  - still filing: any application from one year before to one year after the horizon;
  - further applications after the debut day: 10+, 25+, 50+, and the top 1% within debut year x class;
  - acquired: a full assignment or merger of one of the owner's applications to another company, under the rule of `teece_who_collects.py` with the applicant's name; assignment records end 2024-01-31;
  - Form D (from 2009) and listing.
- **Model.** Linear probability models with debut class x debut year fixed effects and SEs clustered by debut cell. Controls: counsel, filing basis, multi-class debut, description length, other applications on the debut day, and other owners' registrations from the debut cell.

## Reproduction and identity checks

- **`review_froth.json` reproduces exactly.** 216,986 debut owners of 2001-2007; five or more further frame registrations within ten years is +0.292 points (SE 0.147) within 10 miles, and the other four bands match.
- **Acquisition rule, current-owner names.** It reproduces `teece_acquired.parquet` on the 1,023,084 frame registrations of current-owner cohort owners (1.10%, agreement 100%).
- **Acquisition rule, applicant names.** It flags 11.2% of the cohort owners' 1,140,303 frame registrations, against 1.18% in `teece_acquired.parquet`. The frame's owner name is usually the buyer once a mark is sold, so the frame-based flag misses most sales. Owner-level acquisition by 15 years is 5.2% with applicant names and 1.1% with current-owner names.

## Caveats

- **Location is chosen.** The bands compare owners that chose different places; they do not estimate the effect of moving.
- **Name-based identity.** Shared names merge owners, and unrecorded name changes split them. Acquisitions are recorded sales of marks, not corporate acquisitions as such.
- **Density comparison.** Holding local density compares the center with the densest places elsewhere and leans on the log-linear density term. The 0-10 band rests on 71 debut cells (7 near the Bay Area), so its SEs come from few clusters.
- **Form D and listings.** Form D notices start in 2009, and listings are found only through a Form D match, so both outcomes are thin and biased toward zero.
