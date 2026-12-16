# Excluding individuals leaves the sale results unchanged; buyers sit no closer to the leading location than registrants at the same distance from the seller

Checks on `review_sales.md`. Script: `scripts/review_sales_checks.py`, which reads the `review_sales` caches. All numbers: `paper/results/review_sales_checks.json`.

## Organizations only and an individual-applicant control give the same coefficients

The sale rule excludes transfers by parties recorded as individuals. Individuals file 14.2% of the US-geocoded registrations, 27.8% of first-time applicants' registrations and 7.9% of the rest, and 0.03% of their registrations are flagged as sold. The models in `review_sales.md` do not control for individual applicants.

| Points (SE) | Main | Individual control | Organizations only |
|---|---|---|---|
| Within 10 miles vs 200+, fixed effects only | +0.94 (0.35) | n/a | +0.72 (0.44) |
| plus filing controls | -0.01 (0.56) | -0.03 (0.53) | -0.02 (0.61) |
| plus local density | -1.13 (0.57) | -1.02 (0.58) | -1.19 (0.67) |
| plus national-center bands | -0.68 (0.66) | -0.57 (0.69) | -0.70 (0.80) |
| Within 25 miles x centralization, per 10 points | -1.34 (1.13) | -1.46 (1.07) | -1.66 (1.18) |
| Within 25 miles, least centralized tercile | +0.30 (0.80) | +0.47 (0.79) | +0.43 (0.87) |
| Within 25 miles, middle tercile | -0.76 (0.40) | -0.60 (0.40) | -0.71 (0.46) |
| Within 25 miles, most centralized tercile | -1.41 (0.70) | -1.32 (0.68) | -1.58 (0.80) |
| Atypicality, most minus least | -0.48 (0.17) | -0.50 (0.17) | -0.61 (0.19) |
| Lead, most minus least | -0.11 (0.11) | +0.01 (0.11) | +0.09 (0.13) |
| Lead, arm's-length sales | -0.33 (0.10) | -0.25 (0.10) | -0.23 (0.11) |
| First-time applicant | -2.48 (0.23) | -1.94 (0.22) | -2.54 (0.24) |
| First-time x within 25 miles | +0.08 (0.43) | +0.08 (0.43) | +0.03 (0.45) |
| Same-class density, per log point | +0.49 (0.11) | +0.45 (0.11) | +0.51 (0.13) |
| Mean of the outcome | 7.07 | 7.07 | 8.23 |
| Registrations | 2,437,308 | 2,437,308 | 2,091,432 |

- All sales by the fifth anniversary unless noted; models, controls and two-way clustered SEs as in `review_sales.md`.
- Individual applicants' registrations are sold 5.9 points (SE 0.14) less often with the control in the density model.
- Among organizations, first-time applicants' registrations are sold by the fifth anniversary at 4.7%, against 9.5% for the others.

## Holding the distance a mark travels, buyers are no closer to the leading location than other registrants

The buyer comparison in `review_sales.md` (F7) draws comparison registrants from anywhere in the class-period. Buyers are often near sellers (28.9% within 50 miles), so a seller near the leading cell that sells to a neighbor counts there as a move toward the center. The comparison below draws registrants at the same distance from the seller as the buyer, 0.8 to 1.25 times the seller-buyer distance. A sale moves toward the center when its buyer is closer to the leading cell than the seller, more often than these registrants are.

| Arm's-length sales to US buyers 5+ miles away | Sales | Buyer closer (%) | Same-distance registrants closer (%) | Difference (SE) | Buyer minus registrants, miles to the leading cell (SE) |
|---|---|---|---|---|---|
| All | 95,766 | 51.3 | 51.2 | +0.11 (0.31) | -15.9 (3.2) |
| Sellers within 25 miles | 7,791 | 9.2 | 11.1 | -1.92 (0.50) | +4.4 (2.2) |
| Sellers 25-200 miles away | 14,063 | 29.8 | 31.6 | -1.76 (0.99) | -1.9 (2.0) |
| Sellers 200+ miles away | 73,912 | 59.8 | 59.1 | +0.68 (0.35) | -20.7 (4.1) |
| Buyers 50+ miles away | 74,630 | 51.6 | 51.1 | +0.52 (0.34) | -20.5 (4.1) |
| Buyers 50+ miles away, sellers 200+ miles away | 57,784 | 62.2 | 61.4 | +0.80 (0.39) | -26.5 (5.2) |

- **Against registrants drawn from the whole class-period** (`review_sales.md`): +2.87 (SE 0.50) for all sales, +12.59 for sellers within 25 miles, +15.64 for sellers 25-200 miles away and -0.71 for sellers 200+ miles away. The excess near the center reflects buyers near their sellers.
- **Sellers far from the leading location.** Their buyers are closer to the leading cell than same-distance registrants 0.7 points more often (SE 0.35), and 21 miles (SE 4) nearer it on average. The median seller-buyer distance is 630 miles.
- **Excluded sales.** In 8.3% of the 105,011 sales the buyer is within 5 miles of the seller, where the direction of travel is undefined. In another 574, no registrant lies at the buyer's distance.

## Definitions

- **Comparison registrants.** Distinct applicants at each ZIP-centroid location among the frame's US-geocoded registrations (issued 2002-2018) of the sold mark's class and five-year filing period. `review_sales.md` instead draws from every US registration filed 1995-2019.
- **Distances.** Haversine distances between ZIP centroids and the center of the leading 0.25-degree cell.
- **SEs.** Two-way clustered by seller applicant and buyer component.
