# Industry appropriability (Carnegie Mellon Survey) and the value of unusual and early offerings

## None of the Teece predictions holds when industry appropriability replaces the owner proxies

Sample: registrations 2002-2018 in Nice goods classes 001-034 (1,944,066 registrations, 34 classes, 774,154 owners). Class x registration-year fixed effects, atypicality (A), lead (L), A x L and the design controls. Each CMS measure is the class's percentage of product innovations for which the mechanism is effective, standardized across the 34 classes, entered as m x A and m x L; a coefficient is the change in the top-minus-bottom effect, in points, per SD of the measure. SEs clustered by class; p from the wild cluster restricted bootstrap (Webb weights, 999 draws). On this sample the atypicality effect is +5.79 (owner-clustered SE 0.37) and the lead effect -2.38 (0.32).

| Prediction | Term | Expected | Estimate (class SE) | Bootstrap p | Verdict |
|---|---|---|---|---|---|
| (a) | A x patents | + | -2.30 (2.14) | 0.47 | not detected |
| (b1) | L x patents | + | +0.41 (0.92) | 0.71 | not detected |
| (b2) | L x lead time | + | +0.95 (0.87) | 0.47 | not detected |
| (c1) | L x sales/service x E_reg | + | +0.79 (1.16) | 0.59 | not detected |
| (c1) | L x sales/service x E_035 | + | +0.54 (1.41) | 0.75 | not detected |
| (c1) | L x manufacturing x E_reg | + | -0.23 (1.44) | 0.89 | not detected |
| (c1) | L x manufacturing x E_035 | + | -1.40 (2.09) | 0.58 | not detected |
| (c2) | L x sales/service, owners with E_reg = 0 | - | -0.58 (0.91) | 0.63 | not detected |
| (c2) | L x sales/service, owners with E_035 = 0 | - | -0.44 (0.63) | 0.56 | not detected |
| (c2) | L x manufacturing, owners with E_reg = 0 | - | +0.19 (0.94) | 0.86 | not detected |
| (c2) | L x manufacturing, owners with E_035 = 0 | - | +0.11 (0.59) | 0.87 | not detected |

- **(a) The atypicality advantage is not detectably larger where patents are effective.** The estimate is negative, -2.30 points per SD (class SE 2.14; approximate 95% interval -6.7 to +2.1 from the class-clustered SE with t(33)), and its sign depends on class 9: without class 9 the estimate is +0.29 (1.31); with class 9 limited to its electronics registrations, +0.27 (1.29). Class 9 combines the largest atypicality effect of any goods class (+17.8 points, SE 0.8, in its own regression) with low patent effectiveness under the main mapping (19.7% of innovations, against a mean of 30.0 across classes), because 58% of its mapped weight goes to Printing/Publishing.
- **(b) Neither lead time nor patents detectably reduces the cost of leading.** The lead-time interaction has the predicted sign in all six specifications (+0.29 to +0.95 points per SD) with bootstrap p from 0.46 to 0.69. The patent interaction with lead changes sign across specifications (-0.42 to +0.70).
- **(c) Where complementary assets are effective, the cost of leading does not detectably differ between established and new owners.** For complementary sales/service the signs match the predictions (new owners -0.58 and -0.44; established minus new +0.79 and +0.54; all p >= 0.56); for complementary manufacturing both signs are opposite to the predictions (new owners +0.19 and +0.11; established minus new -0.23 and -1.40; all p >= 0.58). Without class 9 the sales/service terms for E_reg reverse (+0.46 for new owners, -0.61 for the difference); those for E_035 do not (-0.02, +0.65). Owners with an earlier registration pass the declaration 11.5 points more often than new owners (class SE 0.9).
- **No CMS measure changes the lead effect when owner types are pooled:** the six interactions run from -0.46 to +0.95 points per SD, all with p >= 0.47. Entered together, the four Teece measures give no term with p below 0.17.
- **Unpredicted terms.** Other legal x A is +2.84 (1.41), p = 0.036, and complementary sales/service x A +3.99 (1.94), p = 0.074. The primary specification has twelve CMS x A and x L terms, so one p below 0.05 is within chance (0.6 expected under the null). The other-legal term falls to +1.36 (p = 0.28) under the primary-industry mapping and to -1.57 (p = 0.90) with the process-innovation measures.

## Holding industry patent effectiveness does not shrink the owner-patent interaction

| Specification (SEs clustered by owner) | Owner patents x A | Owner patents x L |
|---|---|---|
| Draft Table 2 column 3, all classes (reproduced) | +3.91 (0.89) | +0.29 (0.73) |
| Column 3, goods classes | +5.06 (0.99) | +0.61 (0.86) |
| plus CMS patents x A, x L | +5.41 (0.99) | +0.46 (0.85) |
| plus four CMS measures x A, x L | +4.82 (1.02) | +0.49 (0.86) |
| Owner patents only, goods classes | +5.84 (1.12) | +1.89 (1.10) |
| plus CMS patents x A, x L | +6.71 (1.12) | +1.78 (1.08) |
| plus four CMS measures x A, x L | +5.98 (1.18) | +1.93 (1.12) |

- Holding the industry measures moves the owner-patent x atypicality term by -0.24 to +0.87 points.
- Patenting owners do concentrate where CMS patents are effective: across the 34 classes, the share of registrations whose owner holds patents correlates 0.73 with CMS patent effectiveness (0.64 weighted by registrations). The industry measure is correlated with where patenting owners file, and holding the measure leaves the owner-level interaction in place.
- Not pre-specified: the owner-patent premium on atypicality does not rise with the industry's patent effectiveness. Owner patents x CMS patents x A is -2.17 (class SE 1.09, bootstrap p = 0.09; owner SE 0.89).

## Per-class estimates: the CMS measures explain at most 13% of the between-class spread in the atypicality effect and none of the spread in the lead effect

- Estimated within each goods class (draft column 1 specification, owner-clustered SEs), the atypicality effect runs from -11.9 points (class 7) to +17.8 (class 9) and the lead effect from -13.1 (class 34) to +8.9 (class 32). Net of sampling error (DerSimonian-Laird tau), the between-class SD is 6.9 points for atypicality and 3.1 for lead.
- Precision-weighted slopes across the 34 classes (weights 1/se^2, HC1 SEs), per SD of the measure. Atypicality effect on patents -2.10 (1.54), lead time -0.12 (1.37), complementary sales/service +2.46 (1.46), complementary manufacturing +3.08 (1.20), p = 0.015 (random-effects weights: +2.31 (1.22), p = 0.058). Lead effect on patents -0.55 (0.75), lead time +0.45 (0.57), complementary sales/service -0.26 (0.53), complementary manufacturing +0.23 (0.50).
- The largest share of between-class variance explained by one measure is 13% for the atypicality effect (complementary manufacturing) and 0% for the lead effect (5% without class 9).

## Class clustering raises the SEs on the CMS terms 1.4 to 8 times over owner clustering

- Under owner clustering, the draft's convention, the patent x A term (-2.30) would carry an SE of 0.31 (t = -7.5). The CMS measures vary only across classes and the atypicality and lead effects differ across classes well beyond sampling error, so class clustering is the relevant inference. Grouping the 34 classes into 16 clusters by primary CMS industry gives bootstrap p from 0.08 to 0.81 for the twelve primary terms.
- Minimum detectable effects (80% power, 5% two-sided; 2.8 class SEs) are 4.0 to 6.0 points per SD for the CMS x A terms and 1.4 to 2.8 for the CMS x L terms, about the size of the goods-sample atypicality (+5.8) and lead (-2.4) effects themselves. Only industry gradients that large are ruled out.

## Data, crosswalk and reproduction

- **CMS tables.** Cohen, Nelson and Walsh (2000), Tables 1 (product) and 2 (process), pages 33-34 of the 50-page NBER PDF: 34 industries with ISIC Rev. 3 codes, 1,118 and 1,087 respondents, six mechanisms (`data/external/cms_appropriability.csv`; source PDF `data/external/cms_w7552.pdf`). Checks: every row read twice from 300-dpi renders; the respondent-weighted means of the 34 industry rows reproduce the published ALL row within 0.011 points in all 12 columns; 413 of the 420 values match the PDF's OCR text layer exactly, and the seven that do not are text-layer misreads ("18,75", "27.o7", "31 .59" and similar), each confirmed against the page image.
- **Crosswalk** (`data/external/nice_to_cms.csv`): for each goods class, ISIC codes, the NAICS codes of `bls_concordance.csv`, CMS industry weights, a one-line rationale and a confidence flag (14 high, 12 medium, 8 low: classes 9, 13, 18, 21, 25, 26, 31, 34). The 34 classes carry 24 distinct CMS profiles: classes 29-34 all take Food, 22-25 Textiles, 15, 20 and 28 Other Manufacturing. Class 9's weights come from its theme mass: recorded media 0.24 to Printing/Publishing (ISIC 22 includes publishing and reproduction of recorded media), electronic apparatus, accessories and scientific apparatus 0.17 to eight electronics and instrument industries in equal parts; software, 0.26 of the theme mass, has no CMS industry and is left out. Service classes 35-45 have no CMS counterpart and are excluded.
- **Spread of the measures across classes** (SD, percentage of innovations): patents 10.1, lead time 6.4, complementary sales/service 6.5, complementary manufacturing 5.7, secrecy 6.8, other legal 4.5. Correlations across classes: patents with complementary manufacturing -0.57 and with secrecy -0.41; lead time with other legal 0.72; complementary sales/service with complementary manufacturing 0.66.
- **Owner types.** E_reg = 1 for 53.7% of goods registrations, E_035 = 1 for 11.8% (any earlier class-035 registration: 17.2%). Earlier registrations are matched on the normalized current owner name across all 45 class files; the class-035 match uses the description text (retail, wholesale, distributorship, store services, online store, mail order, catalog sales, import-export agency).
- **Reproduction.** Draft column 1: +5.42 (0.24) and -2.19 (0.21) with the design controls, +5.43 (0.24) and -2.21 (0.21) with the missing-data flags of `paperB_models.py`. Column 3: owner patents x A +3.91 (0.89), x L +0.29 (0.73); counsel x A +0.25 (0.36), x L +5.05 (0.37). Owner patents alone: x A +4.67 (1.01); counsel alone: x L +4.79 (0.38). Every coefficient and SE matches `paperB_models.json` to four decimals and `review_checks.json` (stored to three decimals) to within 0.0005.

## Caveats

- The CMS surveyed R&D units of US manufacturing firms in 1994. Most trademark owners in these classes do no R&D, the registrations come 8 to 24 years later, and the measures describe the protection of technological innovations, not of brands or product descriptions.
- The crosswalk is judgmental. Eight of the 34 classes are low-confidence, six classes share the Food profile, and the sign of the patent x atypicality term depends on class 9 (22% of the sample).
- With 34 clusters and one large cluster at the extreme of several measures, the bootstrap p-values for those measures are conservative (secrecy x A: t = -1.87, p = 0.71).
- Owner types use the current owner name on each record, so registrations acquired by assignment count as the owner's own; the class-035 text match has not been audited by hand.

## Predictions, stated before estimation

Recorded 2026-10-31, before any model with the CMS measures was estimated. They are kept as written whatever the estimates show.

**Measures.** Industry appropriability comes from Cohen, Nelson and Walsh (2000), Table 1: the mean percentage of product innovations for which each mechanism is effective, by industry (34 manufacturing industries, 1,118 R&D units surveyed in 1994). Each Nice goods class 001-034 receives the weighted mean of the CMS industries mapped to it (`data/external/nice_to_cms.csv`); the class values are standardized across the 34 classes (mean 0, SD 1, each class counted once). Service classes 035-045 have no CMS counterpart and are excluded. Process-innovation effectiveness (Table 2) is a sensitivity check.

**Model.** Linear probability model of passing the five-year declaration (points), registrations 2002-2018 in goods classes 001-034: atypicality (A), lead (L), A x L, the design controls (log description length, log owner filing count, 44(e) and 66(a) bases), class x registration-year fixed effects, and a CMS measure m interacted with A and with L (the main effect of m is absorbed by the fixed effects). One measure at a time is the primary test; the four Teece measures together (patents, lead time, complementary sales/service, complementary manufacturing) are secondary. Standard errors are clustered by class; p-values come from the wild cluster restricted bootstrap (Webb six-point weights, 999 draws, null imposed). Owner-clustered SEs are reported beside them.

**Owner types for the complementary-asset test.** E_reg = 1 if the owner held a registration (any class) issued before the application's filing date; E_035 = 1 if the owner held a class-035 registration for retail, wholesale or distribution services issued before the filing date. New owners have E = 0. The model adds E, E x A, E x L, CA x A, CA x L, CA x E, CA x E x A and CA x E x L, with E entered as 0/1, so CA x L is the change in the lead effect for new owners and CA x E x L the difference for established owners.

**Expected signs (Teece 1986; Cohen, Nelson and Walsh 2000).**

| | Term | Expected sign | Reasoning |
|---|---|---|---|
| (a) | A x patent effectiveness | + | Where patents protect a new product from imitation, an unusual offering keeps more of what it earns. |
| (b1) | L x patent effectiveness | + | Patents protect the early entrant against followers, so the cost of leading is smaller. |
| (b2) | L x lead-time effectiveness | + | Where being first is itself an effective protection, the early filer keeps more. |
| (c1) | L x complementary assets x established owner (sales/service and manufacturing; E_reg and E_035) | + | Where complementary assets decide who captures value, an early filer that already holds them keeps more; E_035 with complementary sales/service is the closest match to the construct. |
| (c2) | L x complementary assets, new owners (E = 0) | - | A new owner without the assets loses the market it opened to followers that hold them. |
| (c3) | L x complementary assets, owner types pooled | none | The sign depends on the mix of owners. |
| | A x secrecy, A x other legal, L x secrecy, L x other legal, A x lead time, A x complementary assets | none | Reported without a prediction. |

**Owner-level patents.** No directional prediction. If the paper's owner-patent x atypicality term (+3.91, Table 2 column 3) reflects the industry's regime, it falls toward zero on the goods sample once CMS patent effectiveness x A is held; if it reflects the owner's own protection, it does not change.

**Decision rule.** A prediction holds if the estimate has the predicted sign and the bootstrap p < 0.05 (two-sided); it fails if p < 0.05 with the opposite sign; otherwise it is not detected. The classification uses the primary specification (all 34 goods classes, product-innovation measures, one measure at a time). Sensitivity checks are reported, not used to reclassify: dropping class 009; class 009 restricted to registrations whose theme mass is mainly electronic apparatus, accessories and cables, or scientific apparatus, mapped to the electronics industries only; dropping the low-confidence classes; mapping each class to its largest-weight CMS industry only; process-innovation measures. A second check regresses per-class atypicality and lead coefficients on each CMS measure across the 34 classes with precision weights (1/se^2, HC1 SEs) and with random-effects weights 1/(se^2 + tau^2).

## References

- Cohen, W. M., Nelson, R. R., and Walsh, J. P. (2000). Protecting Their Intellectual Assets: Appropriability Conditions and Why U.S. Manufacturing Firms Patent (or Not). NBER Working Paper 7552. doi:10.3386/w7552 (`review_bib.tex`: cohen2000protecting).
- Teece, D. J. (1986). Profiting from technological innovation. Research Policy 15(6): 285-305. doi:10.1016/0048-7333(86)90027-2 (teece1986).
- Cameron, A. C., Gelbach, J. B., and Miller, D. L. (2008). Bootstrap-Based Improvements for Inference with Clustered Errors. Review of Economics and Statistics 90(3): 414-427. doi:10.1162/rest.90.3.414 (verified on Crossref; not in `review_bib.tex`).
- Webb, M. D. (2023). Reworking wild bootstrap-based inference for clustered errors. Canadian Journal of Economics 56(3): 839-858. doi:10.1111/caje.12661 (verified on Crossref; not in `review_bib.tex`).
- Roodman, D., Nielsen, M. O., MacKinnon, J. G., and Webb, M. D. (2019). Fast and wild: Bootstrap inference in Stata using boottest. Stata Journal 19(1): 4-60. doi:10.1177/1536867X19830877 (verified on Crossref; not in `review_bib.tex`).

## Files

- `scripts/review_cms.py` (steps crosswalk, owners, frame, reproduce, cms, perclass, table); results `paper/results/review_cms.json`; table fragment `paper/split/B_teece/tab_review_cms.tex`.
- `data/external/cms_appropriability.csv`, `data/external/cms_w7552.pdf`, `data/external/nice_to_cms.csv`; caches `data/processed/review_cms_*.parquet`.

