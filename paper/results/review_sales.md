# Selling is not concentrated near an industry's leading location once filing controls are held; buyers sit nearer it only when the seller is nearby

**Answer.** With owners identified as the applicant, 6.8% of the 3.10 million registrations issued 2002-2018 are sold to another company by the fifth anniversary of registration, and 9.8% by January 2024. Once filing controls are held, selling is not concentrated near the leading location of geographically centralized classes.

- **Near the leading location.** Against registrations 200 or more miles from their class's leading cell, those within 10 miles are sold +0.94 points (SE 0.35) more often with class x registration-year fixed effects only, on a base of 7.07%. The difference is -0.01 points (SE 0.56) with filing controls and -1.13 points (SE 0.57) with local density held as well.
- **Centralization.** The difference within 25 miles falls, rather than rises, with centralization: -1.34 points (SE 1.13) per 10 points of the class's registrations filed within 50 miles of its leading cell. By tercile of centralization it is +0.30 points (SE 0.80), -0.76 points (SE 0.40) and -1.41 points (SE 0.70).
- **Which marks are sold.** Atypical registrations are sold less often, most minus least -0.48 points (SE 0.17). Leading registrations are not sold less often overall, -0.11 points (SE 0.11), but arm's-length buyers take them less often, -0.33 points (SE 0.10), and related parties more often, +0.22 points (SE 0.07). Registrations of first-time applicants are sold 2.48 points less often (SE 0.23), near the leading location or not: the interaction is +0.08 points (SE 0.43).
- **Where sold marks go.** Of arm's-length sales to US buyers, 51.0% go to a buyer closer to the leading cell than the seller, against 48.1% for buyers drawn at random from the class-period's US registrants, a difference of +2.87 points (SE 0.50). The excess comes from sellers within 200 miles of the leading cell; for sellers farther away it is -0.71 points (SE 0.55).
- **After the sale.** Against unsold registrations of the same class and year, registrations sold before the fifth anniversary pass the Section 8 declaration +0.89 points (SE 0.22) more often: +5.09 points (SE 0.36) after related-party transfers and -1.06 points (SE 0.25) after arm's-length sales.
- **The sale measure.** In a hand check of 150 flagged sales, 68 (45%) are sales of a business or brand to an unrelated buyer. Of the 98 that the arm's-length rule keeps, 55 are (56%; 95% interval 46-66%), below the 80% bar, so the primary outcome is all recorded sales, with arm's-length sales as a check.

Table: `paper/split/B_teece/tab_review_sales.tex`. All numbers: `paper/results/review_sales.json`. Script: `scripts/review_sales.py`, whose docstring holds the specification and the test family. Hand-check labels: `data/processed/review_sales_handcheck.csv`.

## Recorded sales reach 6.8% of registrations by the fifth anniversary, and four in five move with other marks

- **By registration year.** 9.1% of 2002 registrations are sold by the fifth anniversary, 6.6% of 2010 registrations and 5.6% of 2018 registrations. Records end 2024-01-31, so sales of recent registrations recorded after that date are missing.
- **By applicant.** 3.8% of first-time applicants' registrations are sold, against 7.7% for applicants with 1-24 earlier applications and 9.9% for 25 or more. Organizations' registrations: 7.9%; individuals': 0.4%, because the rule excludes transfers by parties recorded as individuals.
- **Current owner against applicant.** The current owner lies outside the applicant's name-change component for 17.8% of registrations; Graham, Marco and Myers (2018) report that 21% of registrations issued 1978-2013 were transferred to different parties. 93.7% of registrations with a recorded sale have an outside current owner, and recorded sales account for 51.9% of the registrations that have one. The rest moved through transfers the rule excludes (individual parties, distressed transfers, partial interests) or through unlinked name changes.
- **What the sales are.** 68.4% of sales by the fifth anniversary are arm's-length under the rule. Related-party flags: same postcode 21.8%, shared distinctive name token 4.6%, IP-holding name 9.2%; assignor street lines are blank on records since 2000. 79.7% move with other marks of the seller (same record or same execution date), 9.3% are the applicant's only application and 11.0% are single marks carved out of a larger holding. 42.8% go to buyers holding 25 or more marks, 12.1% are recorded as mergers and 20.7% go to foreign buyers. 25.3% are dated before registration; the median sale comes 3 years after filing.

## More than half of the flagged transfers are not sales to unrelated buyers

- **Labels.** Of 150 sales drawn at random from those dated by the fifth anniversary: 68 sales of a business or brand to an unrelated buyer, 57 affiliate or IP-holding transfers, 2 founder-to-company transfers, 2 brand trades and 21 unclear.
- **Arm's-length rule.** 55 of the 98 kept sales are sales to unrelated buyers, 56.1%. Counting every unclear case as a sale gives 73.5%, still below 80%. The kept non-sales: 9 transfers inside groups that had bought the applicant before the mark was filed, such as Pleasant Company to Mattel and Reynolds Metals to Alcoa; 14 other affiliate or IP-holding transfers under unrelated names, such as Nordstrom to NIHC; 2 brand trades; 1 founder transfer; and 17 unclear cases.
- **US-geocoded applicants, the regression sample.** 124 of the sampled sales: 60 (48%) are sales to unrelated buyers, and 47 of the 78 kept as arm's-length (60%).
- **Related-party flags.** 75% of the flagged transfers are not sales. The postcode rule flags 24 affiliate transfers and 5 sales, since buyers often record the acquired business's address; the IP-holding name rule flags 7 affiliate transfers and 7 sales, among them buyers such as Spectrum Brands and IP Unity; the shared-token rule 5 and 3. 81% of the genuine sales are kept as arm's-length.
- **Decision.** The arm's-length rule's precision is 56.1% (55 of 98), so the primary outcome is all sales by the fifth anniversary, with arm's-length sales as a check; the hand check fixed the choice before estimation. The labels come from one reader of the printed records, using general knowledge of the larger firms; small-firm cases rest on names, addresses and dates alone.

## Atypical registrations are sold less often; leading ones are sold less often only at arm's length

| Most minus least (points) | All sales | Arm's-length | Related party |
|---|---|---|---|
| Mean | 7.07 | 4.67 | 2.40 |
| Atypicality | -0.48 (0.17) | -0.34 (0.14) | -0.14 (0.07) |
| Lead | -0.11 (0.11) | -0.33 (0.10) | +0.22 (0.07) |
| First-time applicant | -2.48 (0.23) | -1.59 (0.17) | -0.89 (0.09) |

- **Design.** US geocoded applicants, 2,437,308 registrations; class x registration-year fixed effects; controls for description length, the applicant's earlier applications, 44(e) and 66(a) bases and counsel. The first-time row comes from the model with distance and density (M6). SEs in parentheses, two-way clustered by applicant and cell.
- **Other controls.** Counsel: +3.63 points (SE 0.08); log(1 + the applicant's earlier applications): +1.01 points (SE 0.10). Atypical registrations, which pass the Section 8 declaration more often in Paper B's model (+5.42), are sold less often; leading registrations, which pass less often (-2.19), are not sold more often.
- **Sold at any time by 2024.** Lead -0.42 points (SE 0.13); atypicality -0.15 points (SE 0.22).

## Selling near the leading location exceeds selling 200+ miles away only before filing controls are held

| Within 10 miles, against 200+ (points) | All sales | Arm's-length | Related party |
|---|---|---|---|
| Class x registration-year fixed effects only | +0.94 (0.35) | +0.52 (0.22) | +0.42 (0.18) |
| plus filing controls | -0.01 (0.56) | -0.10 (0.32) | +0.09 (0.27) |
| plus local density (main) | -1.13 (0.57) | -0.88 (0.33) | -0.24 (0.30) |
| plus national-center bands | -0.68 (0.66) | -0.51 (0.40) | -0.17 (0.37) |

- **Raw rates.** 7.47% within 10 miles, 7.12% at 10-25, 7.49% at 25-50, 6.76% at 50-100, 8.83% at 100-200 and 6.89% beyond 200 miles.
- **Density.** With density held, same-class density goes with more selling, +0.49 points (SE 0.11) per log point of other applicants' same-class registrations from the cell, and all-class density with less, -0.17 points (SE 0.09).
- **100-200 miles.** Registrations 100-200 miles away are sold +1.75 points (SE 0.71) more often. Applicants filing from Delaware, often holding companies, are 1.0% of US registrations but 14.2% of that band, since Wilmington lies 100-200 miles from New York, the leading cell of most classes; 16.7% of their registrations are sold. Without them the 100-200 difference is +0.73 points (SE 0.30) and the 0-10 difference -1.03 points (SE 0.58) (exploratory).
- **Applicant-clustered SE.** For the 0-10 band with density, 0.52 against 0.57 two-way. The band holds 168,256 registrations.

## The near-center difference does not rise with centralization

- **Continuous.** Within 25 miles x centralization: -1.34 points (SE 1.13) per 10 points; arm's-length -1.07 points (SE 0.77); related party -0.28 points (SE 0.46). At mean centralization, 12.4% of a class's registrations within 50 miles of its leading cell, the near-center difference is -0.80 points (SE 0.34).
- **Terciles of class-periods.** Least centralized, 1.8-9.4%: +0.30 points (SE 0.80). Middle, 9.5-13.2%: -0.76 points (SE 0.40). Most, 13.4% and up: -1.41 points (SE 0.70). Most minus least: -1.71 points (SE 1.15).
- **Checks.** With the leading cell's own share as the measure: -1.22 points (SE 1.17) per 10 points; without density: -0.96 points (SE 1.16).
- **Class values**, the share of US registrations of 1995-2019 filings within 50 miles of the period's leading cell, with the most frequent leading location. Most centralized: 014, 25.5%, New York, NY; 023, 22.9%, New York, NY; 024, 22.0%, New York, NY; 003, 20.9%, New York, NY; 026, 20.7%, New York, NY; 018, 18.8%, New York, NY. Least: 007, 5.8%, Houston, TX; 037, 5.8%, New York, NY; 013, 5.7%, Youngstown, OH; 001, 5.6%, Houston, TX; 031, 5.1%, New York, NY; 019, 4.6%, Portland, OR. New York is the leading cell in 146 of the 225 class-periods; every class's value is in the JSON.

## First-time applicants are sold less often everywhere, and lead and atypicality do not change the near-center difference

- **First-time x near-center:** +0.08 points (SE 0.43); arm's-length +0.21 points (SE 0.28).
- **Lead x near-center:** +0.72 points (SE 0.61); arm's-length +0.72 points (SE 0.62). Atypicality x near-center, exploratory: +0.52 points (SE 0.63).
- **Lead x near-center x centralization, exploratory:** +0.36 points (SE 1.17).

## Sold registrations pass the Section 8 declaration about as often as unsold ones; arm's-length buyers keep lagging marks less often

- **Raw.** 49.0% of registrations sold before the fifth anniversary pass, against 47.6% of unsold ones; 47.1% after arm's-length sales and 53.0% after related-party transfers.
- **Same class and year, by lead tercile** from least to most leading, points (SE). Arm's-length: -2.36 (0.36), -0.72 (0.34), -0.08 (0.35). Related party: +4.66 (0.49), +5.31 (0.51), +5.30 (0.52).
- **By atypicality tercile.** Arm's-length: -1.19 (0.38), -0.52 (0.35), -1.43 (0.34). Related party: +5.55 (0.57), +5.01 (0.49), +4.73 (0.50).
- **The comparisons are descriptive.** A mark sold before the fifth anniversary was alive when sold, while the unsold group includes marks already abandoned; the comparison does not estimate what selling does to a mark's survival. SEs are clustered by applicant.

## Buyers sit nearer the leading location than random registrants only when the seller is within 200 miles of it

- **All arm's-length sales to geocoded US buyers, 105,011.** Buyer closer to the leading cell than the seller: 51.0%, against 48.1% for a random registrant of the class-period, a difference of +2.87 points (SE 0.50); weighting registrants by their registrations, +1.84 (SE 0.50). Buyer within 25 miles of the leading cell: 10.5%, against 8.3%, a difference of +2.17 (SE 0.43).
- **Sellers within 25 miles, 10,004 sales.** Buyer closer: 16.8% against 4.2%, +12.59 points (SE 1.02). Buyer within 25 miles of the leading cell: 37.1% against 9.5%.
- **Sellers 25-200 miles away, 14,879 sales.** Buyer closer: 30.5% against 14.9%, +15.64 points (SE 1.48). Buyer within 25 miles of the leading cell: 13.7% against 8.6%.
- **Sellers 200+ miles away, 80,128 sales.** Buyer closer: 59.1% against 59.8%, -0.71 points (SE 0.55). Buyer within 25 miles of the leading cell: 6.6% against 8.1%.
- **Buyers are often local.** The median buyer is 464 miles from the seller, and 28.9% are within 50 miles; for sellers within 25 miles of the leading cell, 42.8%. The placebo draws registrants from the whole class-period, so a seller near the center that sells to a neighbor counts as a move toward the center. For sellers 200+ miles away, whose neighbors are also far from it, buyers are closer to the leading cell than the seller about as often as random registrants and are less often within 25 miles of it.
- **Sold at any time by 2024:** +2.91 points (SE 0.47). SEs are two-way clustered by seller and buyer.

## First-time applicants that current-owner names call experienced are 8.3% of first-time registrations

- **Debut flags for Papers A and B.** 32.9% of frame registrations are the applicant's first application. Current-owner names classify 8.3% of them as filed by an owner with earlier filings and 0.96% as filed by an owner with 25 or more. 54.4% of the misclassified have a current owner outside the applicant's component, and 25.8% a recorded sale. In the other direction, 7.8% of current-owner debuts come from applicants with earlier applications.
- **Their lead and atypicality.** Within class x registration year, the misclassified first-time registrations differ from other first-time registrations by -2.11 percentile points on lead (SE 0.10) and +1.06 on atypicality (SE 0.10).

## The 25+ owner survival penalty near the leading location is in self-filed marks, not purchased ones

- **Reproduction.** The figure is in `review_froth.json` (survival_by_owner_history), not `review_geo.json`: -8.037 points (SE 2.399, 494,428 registrations) within 10 miles for owners with 25+ earlier filings. `review_geo.py`'s sample with `review_froth.py`'s leading cells and controls (bands, design controls, counsel) gives -8.041 (SE 2.399, 494,428). The 0.004 gap is consistent with an unordered tie-break between leading cells with equal counts.
- **Applicant-based counts.** Owners with 25+ earlier applications as applicants: -7.55 points (SE 2.34) with the same controls and -5.43 (SE 1.67) with the applicant's filing count and applicant clusters. First-time applicants: +0.02 (SE 0.24).
- **Self-filed against purchased.** 22.9% of the current-owner 25+ registrations were filed by another applicant. Self-filed: -8.92 points (SE 2.29); raw survival 42.7% within 10 miles against 55.6% beyond 200. Purchased: -0.21 (SE 2.22); raw 61.3% and 63.5%. The penalty is not buyer pruning. For a purchased mark the distance is the seller's, since the geocode is the applicant's address.

## Only the buyer-location shift holds in both halves after Holm

| Test | Estimate (SE) | p | Holm p | 2002-10 | 2011-18 | Hash A | Hash B | Holds |
|---|---|---|---|---|---|---|---|---|
| F1 0-10 miles of the leading cell, density held | -1.13 (0.57) | 0.050 | 0.251 | -1.49 (0.75) | -0.83 (0.50) | -0.45 (0.31) | -1.55 (0.83) | no |
| F2 near-center x centralization | -1.34 (1.13) | 0.236 | 0.936 | -1.76 (1.31) | -0.83 (1.02) | +0.20 (0.60) | -2.26 (1.49) | no |
| F3 lead | -0.11 (0.11) | 0.295 | 0.936 | -0.59 (0.20) | +0.29 (0.15) | +0.04 (0.16) | -0.28 (0.18) | no |
| F4 atypicality | -0.48 (0.17) | 0.004 | 0.026 | -0.63 (0.23) | -0.34 (0.19) | -0.43 (0.17) | -0.56 (0.24) | no |
| F5 lead x near-center | +0.72 (0.61) | 0.234 | 0.936 | +0.14 (1.19) | +1.22 (0.54) | +0.58 (0.42) | +0.76 (1.14) | no |
| F6 first-time x near-center | +0.08 (0.43) | 0.846 | 0.936 | +0.30 (0.56) | -0.11 (0.40) | -0.62 (0.23) | +0.55 (0.64) | no |
| F7 buyer closer to the leading cell than the seller, against the placebo | +2.87 (0.50) | 0.000 | 0.000 | +3.30 (0.64) | +2.41 (0.64) | +2.12 (0.62) | +3.63 (0.70) | yes |

- **Rule.** Two-sided p-values from the two-way clustered SEs; Holm across F1-F7 in the full sample and within each half. A test holds when its Holm-adjusted p is below 0.05 in the full sample and in both halves of both splits, with the full-sample sign. F1-F6 use the primary outcome, all sales; F7 uses arm's-length sales.
- **Result.** Significant after Holm in the full sample: F4, F7. Holding in both splits: F7. Atypicality (F4) keeps its sign in all four halves, but its Holm-adjusted p is 0.335 in 2011-18 registrations and 0.062 in hash half A. With applicant-clustered SEs, significant after Holm in the full sample: F4, F7.

## One study uses trademark data on what acquirers do with product lines; none found models which registrations are sold

- Ten Crossref searches (120 records screened) found no study that models which trademark registrations are sold, that is, mark-level predictors such as atypicality, lead or location. The nearest is Hsu, Li, Liu and Wu (2022), which uses trademark data on the acquirer side. The other records were legal commentary, valuation texts, practitioner books or unrelated uses of the word 'assignment'.
- **Hsu, Li, Liu and Wu (2022), Consolidating Product Lines via Mergers and Acquisitions: Evidence From the USPTO Trademark Data, Journal of Financial and Quantitative Analysis 57(8):2968-2992**, doi:10.1017/s0022109022000230. With a trademark-based product-market competition measure and trademark-merger data for 1983-2016, firms facing more product-market competition are more likely to be acquirers, and after mergers acquirers discontinue more existing product lines and develop fewer new ones than non-acquiring peers (from the abstract). The unit is the acquiring firm, not the individual registration. Status: verified (Crossref record and abstract).
- **Hsu, Li, Liu and Wu (2018), Product Market Dynamics and Mergers and Acquisitions: Insights from the USPTO Trademark Data, SSRN working paper**, doi:10.2139/ssrn.3178132. Same authors and data source as the 2022 article. Status: UNVERIFIED (Crossref record only, no abstract; its relation to the 2022 article is not checked).
- **Marco, Graham and Apple, The USPTO Trademark Assignment Dataset: Descriptions and Insights, SSRN**, doi:10.2139/ssrn.2848558. Documentation of the assignment data used here. Status: UNVERIFIED (Crossref record only, no abstract).

## Sample, rule and model

- **Owners.** The applicant as filed (party type 10, otherwise the lowest party type), normalized as in the frame and linked through recorded name changes (`review_longrun.py`). The frame's owner key is the current owner, which for a sold mark is the buyer.
- **Sale.** A full assignment or merger record (not 'undivided'), recorded after filing, by an assignor whose normalized name equals the applicant's, to a non-individual assignee with a different name and first word, outside the applicant's name-change component, not distressed; dated by the assignor's execution date. Sold by the fifth anniversary: dated no later than registration plus five years, before the Section 8 window opens.
- **Location.** The applicant's ZIP centroid. The class's leading cell is the 0.25-degree cell with the most US registrations of the class among 1995-2019 filings in the five-year filing period. Bands 0-10, 10-25, 25-50, 50-100 and 100-200 miles against 200+. Density counts other applicants' registrations from the cell in the period, all classes and the same class.
- **Model.** Linear probability, outcomes 0/100, class x registration-year fixed effects, controls for description length, log(1 + the applicant's earlier applications), 44(e) and 66(a) bases and counsel. SEs two-way clustered by applicant and cell (988,504 applicants, 7,937 cells); applicant-only SEs are in the JSON.

## Caveats

- **What recorded assignments capture.** A stock acquisition leaves the marks with the acquired company until the buyer consolidates them, so the measure catches brand sales and later consolidation, with lags, and misses acquisitions whose marks are never reassigned. Consolidations inside a group that bought the applicant before the mark was filed also pass the rule; with other affiliate transfers they make up most of the false positives in the hand check.
- **Precision.** 45% of flagged sales are sales to unrelated buyers. Coefficients on all sales mix sales with affiliate transfers; the arm's-length and related-party columns separate the two only in part.
- **Location is chosen.** The bands compare applicants that chose different places; they do not estimate the effect of locating near the center.
- **Name-based identity.** Shared names merge applicants, and unrecorded name changes split them.
- **Record end.** Sales recorded after 2024-01-31 are missing, which lowers the rates of the latest registration years.
- **The placebo.** Random class-period registrants ignore the tendency of buyers to be near sellers, which raises F7 for sellers near the center.
