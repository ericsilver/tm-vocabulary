# Paper B: the headline estimates hold on single-class registrations and under two-way clustering; the industry pattern of lead effects and several interactions do not hold across periods

## Summary

- **Reproduction.** 76 of the 76 distinct headline coefficients outside the stages table match the published estimate and owner-clustered SE to within 0.005 points. The stages table matches every published sample size but not the coefficients (largest difference 0.20 points): staged_outcomes_table.py keeps an owner's first scored filing with an unstable sort, and when that filing is one multi-class application its class row, scores and fixed-effect cell are not fixed. Re-picking the class row of the 512,991 debut filings scored in two or more classes (lowest class, highest class, two random draws) moves the ten stage coefficients by up to 0.27 points; 9 of the 10 published values lie within that range. The single-class version of the table has no such tie.
- **Multi-class applications.** On single-class registrations, 72 of the 75 headline coefficients significant at 5% keep their sign and significance; with class-count controls, 73 of 75. Column 1: atypicality +5.43 (0.24) published, +4.30 (0.28) single-class, +4.61 (0.24) with class-count controls; lead -2.21 (0.21), -1.96 (0.24), -1.90 (0.21). Not significant on single-class registrations: Theme has a hub x atypicality; GPT vocabulary x atypicality; Lead, technology leads class-years (trend held). Atypicality in the stages table falls among single-class debut filings: passing the proof +1.27 (0.05) to +0.82 (0.06) per SD, renewal +1.30 (0.11) to +0.69 (0.12). Two null claims fail among single-class registrations: counsel x atypicality -1.17 (0.40) and GPT x lead at renewal -2.29 (0.90).
- **Group-level clustering.** Two-way SEs (owner and the regressor's group) are a median 1.8 times the published owner SEs. Column 1 atypicality: SE 0.24 by owner, 0.60 two-way; lead 0.21 and 0.45. Estimates significant at 5% by owner SE that are not under two-way SEs: Lead, renewal at year ten; Renewed at year ten, of those that passed: lead; Class theme-mix turnover x lead; Lead, calm class-years (trend held); Lead, technology leads class-years (trend held); Atypicality, classes where leading costs most; Most-cost classes minus middle.
- **Regressors built on overlapping windows.** Co-location uses filers within two years either side, so adjacent two-year bins share filers; clustered by class x theme, co-location x atypicality has SE 0.83 (two-way, p 0.039) and hub x atypicality 1.44 (p 0.143). Filing-volume growth uses five-year windows; clustered by class, growth x atypicality has SE 0.60 and wild bootstrap p 0.056 over 45 classes.
- **Few-cluster regressors.** The class-group contrast behind 'where leading pays, unusual language does not' (atypicality in the least-cost classes minus the middle classes, -8.72) has owner SE 0.90, class SE 2.46 and wild bootstrap p 0.090 over 45 classes, four of which form the least-cost group; most-cost minus middle -5.12, wild p 0.123. The pace contrasts against calm class-years: rough -3.69, wild p 0.025; market-leads -1.72, wild p 0.056. Of the 44 class lead effects at the proof, 23 have p < 0.05 with owner SEs, 17 with two-way SEs and 11 under the wild bootstrap over the class's registration years. Segment regressions (60 segments): wild bootstrap p 0.031 for the lead effect on first-time-filer share and 0.020 for survival on platform dependence; at the registration level the first relation is -0.09 (0.24) (wild p 0.890) and the second -2.82 (0.07) (wild p <0.001).
- **Correction across the family.** The paper reports 315 heterogeneity tests. At 5%, 150 are significant unadjusted, 81 after Holm and 126 after Benjamini-Hochberg across the whole family (owner SEs); with two-way SEs (t reference with G-1 degrees of freedom where clusters are few) 116, 37 and 87. Factors that change the value of atypicality / of lead in column 3: 8 / 4 with Holm within panels as published, 8 / 4 with Holm across the family, 6 / 1 with family-wide Holm and two-way SEs (china, colocation, debut, mkt_pace, patents, site / counsel).
- **Holdout.** Of 82 directional heterogeneity claims, 60 have the stated sign and p < 0.05 in owner half B (the half not used to form the class groups), 55 with two-way SEs; 48 hold in both owner halves. In registrations of 2011-2018, 58 of 76 hold, but only 32 of 76 hold in both 2002-2010 and 2011-2018. Named-class claims hold least often: 31 of 51 in half B and 34 of 48 in 2011-2018, against 29 of 31 and 24 of 28 for the other claims. Null claims stay null in 21 of 24 (half B) and 17 of 24 (2011-2018). The claims were formed on the full sample, so the split is a stability check, not a confirmation.
- **Industry patterns.** Class lead effects at the proof correlate 0.60 between owner halves and 0.03 between registrations of 2002-2010 and 2011-2018; class atypicality effects correlate 0.83 and 0.84. The published proof-renewal correlations (0.67 for lead, 0.74 for atypicality) reproduce.
- **Period-specific interactions.** Counsel x lead is -0.73 (0.52) among registrations of 2002-2010 and +8.47 (0.51) among those of 2011-2018; growth x atypicality -2.14 (0.29) and +0.21 (0.33); patents x atypicality +1.73 (1.00) and +5.82 (1.07). The published null for counsel x atypicality (+0.25 (0.36)) averages +3.36 (0.55) and -1.55 (0.43).

- **Acquisitions (approximation).** acquisition_rung.py cannot be rerun within the memory limit. On the paper's frame (each owner's earliest registration filed 2009-2018, 745,002 owners, flags from teece_acquired.parquet, fifths of lead within class x registration year), the most leading fifth of first registrations minus the most lagging: acquired -0.027 points (t -1.4; published -0.037, t -2.1), bought by an established firm -0.017 (t -2.1; published -0.023, t -3.1). Single-class first registrations: -0.040 (t -2.0) and -0.018 (t -2.1).

## Caveats

- Column 1 here is the published column (design controls plus the two missing-value flags m_geo and m_env of paperB_models.py): +5.43 / -2.21. review_checks.py omits the two flags and gets +5.42 / -2.19; its single-class (+4.25 / -1.89) and class-count (+4.58 / -1.86) versions therefore differ from the ones here in the second decimal.
- Single-class versions keep the percentiles computed on the full frame; factors are re-centered in each sample.
- With four classes on one side of the class-group contrast, the wild cluster bootstrap tends to be conservative and the analytic class-clustered SE liberal (MacKinnon and Webb 2017); the class-group results should be read with both p-values.
- Bootstrap p-values from 999 draws cannot fall below 0.001, so the family-wide adjustments use analytic p-values (owner SEs as published; two-way SEs with a t reference where clusters are few).
- Registrations of 2011-2018 are the larger half and weigh most in the full-sample estimates the claims were read from, so agreement in that half is weaker evidence than agreement in both halves.
- Registration-level segment regressions weight segments by registrations; the published segment regressions weight them by precision. They estimate different quantities.
- Holm (1979, Scandinavian Journal of Statistics 6:65-70) could not be found on Crossref (UNVERIFIED); the other method references are in review_robust.json under 'references', checked on Crossref.

## Reproduction of the published estimates

76 of 86 headline coefficients re-estimated under the published specifications match the published estimate and owner-clustered SE to within 0.005 points (largest differences 0.2045 in an estimate, 0.0058 in an SE). Not matching: stage_Reached registration|filed_z_level, stage_Reached registration|filed_z_lean, stage_Passed the five-year proof|registered_z_level, stage_Passed the five-year proof|registered_z_lean, stage_Renewed at year ten|passed the proof_z_level, stage_Renewed at year ten|passed the proof_z_lean, stage_Filed any Form D notice|registered_z_level, stage_Filed any Form D notice|registered_z_lean, stage_Listed after the round|funded_z_level, stage_Listed after the round|funded_z_lean.

## Headline coefficients: SE variants, single-class and class-count versions

Points of survival. Group: the level at which the regressor varies (see the table note in tab_review_robust_inference.tex). Two-way: owner and group, CGM (2011). Wild p: wild cluster restricted bootstrap, Webb weights, 999 draws.

| Estimate | Published (owner SE) | Group SE | Two-way SE | p owner | p two-way | Wild p | Single-class | Class-count controls |
|---|---|---|---|---|---|---|---|---|
| Atypicality, column 1 | +5.43 (0.24) | 0.56 | 0.60 | <0.001 | <0.001 | — | +4.30 (0.28) | +4.61 (0.24) |
| Lead, column 1 | -2.21 (0.21) | 0.42 | 0.45 | <0.001 | <0.001 | — | -1.96 (0.24) | -1.90 (0.21) |
| Atypicality x lead, column 1 | -0.37 (0.54) | 0.79 | 0.84 | 0.496 | 0.659 | — | -0.96 (0.62) | -1.12 (0.54) |
| Atypicality, column 2 (17 factors) | +4.61 (0.21) | 0.44 | 0.47 | <0.001 | <0.001 | — | +4.24 (0.24) | +4.29 (0.21) |
| Atypicality, column 3 (24 factors) | +4.48 (0.22) | 0.45 | 0.47 | <0.001 | <0.001 | — | +4.13 (0.24) | +4.12 (0.22) |
| Lead, column 2 (17 factors) | -1.15 (0.23) | 0.28 | 0.33 | <0.001 | <0.001 | — | -0.97 (0.27) | -0.89 (0.23) |
| Lead, column 3 (24 factors) | -1.18 (0.24) | 0.28 | 0.34 | <0.001 | <0.001 | — | -0.96 (0.28) | -0.93 (0.24) |
| Atypicality, renewal at year ten | +4.29 (0.26) | 0.56 | 0.58 | <0.001 | <0.001 | — | +3.44 (0.29) | +3.77 (0.26) |
| Lead, renewal at year ten | -0.91 (0.26) | 0.46 | 0.47 | <0.001 | 0.056 | — | -1.59 (0.29) | -0.88 (0.26) |
| Atypicality x lead, renewal at year ten | -1.44 (0.86) | 0.93 | 1.01 | 0.095 | 0.154 | — | -1.50 (0.97) | -1.93 (0.86) |
| Registered, of all filed: atypicality | -0.92 (0.03) | 0.15 | 0.15 | <0.001 | <0.001 | — | -1.32 (0.04) | -0.97 (0.03) |
| Registered, of all filed: lead | +0.51 (0.03) | 0.21 | 0.21 | <0.001 | 0.014 | — | +0.57 (0.03) | +0.50 (0.03) |
| Passed the five-year proof, of registered: atypicality | +1.27 (0.05) | 0.17 | 0.17 | <0.001 | <0.001 | — | +0.82 (0.06) | +0.96 (0.05) |
| Passed the five-year proof, of registered: lead | -0.95 (0.05) | 0.16 | 0.16 | <0.001 | <0.001 | — | -1.01 (0.06) | -0.90 (0.05) |
| Renewed at year ten, of those that passed: atypicality | +1.30 (0.11) | 0.17 | 0.17 | <0.001 | <0.001 | — | +0.69 (0.12) | +0.93 (0.11) |
| Renewed at year ten, of those that passed: lead | -0.34 (0.10) | 0.20 | 0.20 | <0.001 | 0.080 | — | -0.56 (0.11) | -0.34 (0.10) |
| Filed a private-offering notice, of registered: atypicality | -0.12 (0.02) | 0.04 | 0.04 | <0.001 | 0.003 | — | -0.16 (0.02) | -0.22 (0.02) |
| Filed a private-offering notice, of registered: lead | -0.39 (0.02) | 0.12 | 0.12 | <0.001 | 0.001 | — | -0.37 (0.02) | -0.36 (0.02) |
| Listed after the offering, of those that filed one: atypicality | +0.66 (0.13) | 0.25 | 0.25 | <0.001 | 0.007 | — | +0.70 (0.17) | +0.65 (0.14) |
| Listed after the offering, of those that filed one: lead | -0.61 (0.12) | 0.26 | 0.26 | <0.001 | 0.018 | — | -0.80 (0.15) | -0.61 (0.12) |
| Represented by counsel | +18.73 (0.18) | 0.66 | 0.68 | <0.001 | <0.001 | — | +18.03 (0.21) | +18.55 (0.18) |
| Owner has 25+ earlier filings | -12.45 (1.09) | 0.53 | 1.17 | <0.001 | <0.001 | — | -12.01 (1.30) | -12.42 (1.09) |
| Owner's first-ever filing | -5.09 (0.48) | 0.28 | 0.54 | <0.001 | <0.001 | — | -5.50 (0.56) | -5.06 (0.48) |
| Intent-to-use filing | -5.95 (0.12) | 0.14 | 0.17 | <0.001 | <0.001 | — | -5.79 (0.13) | -6.05 (0.12) |
| Emergent consumer-category vocabulary | -13.93 (0.92) | 1.62 | 1.71 | <0.001 | <0.001 | — | -15.49 (1.03) | -13.62 (0.91) |
| New-invention vocabulary | -7.82 (0.63) | 0.82 | 0.89 | <0.001 | <0.001 | — | -8.03 (0.81) | -8.04 (0.63) |
| Platform or network offering | -8.93 (0.41) | 0.71 | 0.77 | <0.001 | <0.001 | — | -10.29 (0.59) | -9.54 (0.42) |
| General-purpose-technology vocabulary | -5.40 (0.16) | 0.27 | 0.29 | <0.001 | <0.001 | — | -6.54 (0.19) | -6.14 (0.16) |
| Site-based offering | +1.97 (0.19) | 0.32 | 0.34 | <0.001 | <0.001 | — | +2.29 (0.24) | +1.47 (0.19) |
| Owner files patents | -3.03 (0.43) | 0.35 | 0.53 | <0.001 | <0.001 | — | -2.91 (0.49) | -2.92 (0.43) |
| Class filing-volume growth x atypicality | -1.53 (0.19) | 0.29 | 0.31 | <0.001 | <0.001 | — | -1.58 (0.20) | -1.35 (0.19) |
| Theme co-location x atypicality | -1.72 (0.23) | 0.34 | 0.36 | <0.001 | <0.001 | — | -1.68 (0.25) | -1.66 (0.23) |
| Theme has a hub x atypicality | +2.12 (0.52) | 0.64 | 0.72 | <0.001 | 0.003 | — | +0.99 (0.58) | +1.73 (0.52) |
| First-ever filing x atypicality | -1.68 (0.28) | 0.33 | 0.35 | <0.001 | <0.001 | — | -2.10 (0.31) | -1.64 (0.28) |
| Owner files patents x atypicality | +3.91 (0.89) | 0.53 | 0.94 | <0.001 | <0.001 | — | +4.92 (1.01) | +4.00 (0.89) |
| Site-based x atypicality | +2.74 (0.56) | 0.59 | 0.68 | <0.001 | <0.001 | — | +2.82 (0.64) | +2.73 (0.56) |
| GPT vocabulary x atypicality | +2.13 (0.48) | 0.56 | 0.63 | <0.001 | <0.001 | — | +0.74 (0.62) | +1.61 (0.48) |
| Owner in China x atypicality | +5.88 (0.79) | 0.93 | 1.00 | <0.001 | <0.001 | — | +6.14 (0.83) | +5.17 (0.79) |
| Platform x atypicality | -3.76 (1.29) | 1.24 | 1.50 | 0.003 | 0.012 | — | -6.63 (1.76) | -3.68 (1.30) |
| Counsel x atypicality | +0.25 (0.36) | 0.76 | 0.79 | 0.478 | 0.749 | — | -1.17 (0.40) | +0.07 (0.36) |
| Counsel x lead | +5.05 (0.37) | 1.05 | 1.08 | <0.001 | <0.001 | — | +6.83 (0.40) | +5.05 (0.37) |
| Platform x lead | -4.88 (1.09) | 1.32 | 1.46 | <0.001 | <0.001 | — | -4.64 (1.71) | -5.37 (1.09) |
| GPT vocabulary x lead | -2.12 (0.44) | 0.52 | 0.58 | <0.001 | <0.001 | — | -2.22 (0.59) | -1.86 (0.44) |
| Owner files patents x lead | +0.29 (0.73) | 0.56 | 0.81 | 0.693 | 0.720 | — | +0.52 (0.88) | +0.29 (0.73) |
| Class theme-mix turnover x lead | -0.77 (0.18) | 0.40 | 0.41 | <0.001 | 0.063 | — | -0.99 (0.20) | -0.75 (0.18) |
| Theme co-location x lead | -0.27 (0.19) | 0.36 | 0.36 | 0.170 | 0.464 | — | -0.04 (0.23) | -0.14 (0.19) |
| Filed in a boom x lead | +0.64 (0.47) | 0.69 | 0.71 | 0.173 | 0.361 | — | +0.87 (0.54) | +0.45 (0.47) |
| Filed in a bust x lead | +0.16 (0.42) | 0.78 | 0.77 | 0.705 | 0.837 | — | +0.70 (0.47) | +0.13 (0.42) |
| Theme co-location (main effect) | -1.30 (0.10) | 0.14 | 0.16 | <0.001 | <0.001 | — | -1.18 (0.10) | -1.26 (0.10) |
| Filer located in a hub (main effect) | +0.05 (0.52) | 0.48 | 0.58 | 0.930 | 0.937 | — | -0.10 (0.57) | +0.07 (0.53) |
| Primary theme imported (main effect) | +0.98 (0.57) | 0.62 | 0.63 | 0.083 | 0.122 | — | +1.38 (0.73) | +0.70 (0.56) |
| Counsel x lead, renewal | +2.19 (0.65) | 0.63 | 0.70 | <0.001 | 0.002 | — | +1.54 (0.70) | +2.15 (0.65) |
| Platform x lead, renewal | -8.46 (2.67) | 2.32 | 2.70 | 0.001 | 0.002 | — | -9.54 (3.78) | -8.68 (2.67) |
| GPT vocabulary x lead, renewal | -0.55 (0.71) | 0.84 | 0.89 | 0.438 | 0.534 | — | -2.29 (0.90) | -0.57 (0.71) |
| Lead, registered 2002-2007 | -0.08 (0.30) | 0.64 | 0.66 | 0.785 | 0.902 | — | -0.58 (0.33) | +0.02 (0.30) |
| Lead, registered 2008-2012 | -2.17 (0.36) | 0.67 | 0.72 | <0.001 | 0.002 | — | -2.22 (0.44) | -2.29 (0.36) |
| Lead, registered 2013-2018 | -2.03 (0.26) | 0.51 | 0.53 | <0.001 | <0.001 | — | -1.59 (0.30) | -1.70 (0.26) |
| Vocabulary in its arrival year or next | -12.78 (1.81) | 1.26 | 1.42 | <0.001 | <0.001 | — | -14.05 (3.34) | -14.19 (1.84) |
| Vocabulary 2-5 years after arrival | -11.83 (0.62) | 1.06 | 1.08 | <0.001 | <0.001 | — | -13.83 (0.91) | -13.02 (0.61) |
| Vocabulary 6+ years after arrival | -6.00 (0.15) | 0.23 | 0.25 | <0.001 | <0.001 | — | -6.73 (0.19) | -6.46 (0.15) |
| Arrival year or next minus 2-5 years | -0.95 (1.85) | 1.63 | 1.71 | 0.607 | 0.577 | — | -0.21 (3.35) | -1.17 (1.87) |
| Lead, calm class-years (trend held) | -0.96 (0.33) | 0.49 | 0.52 | 0.003 | 0.063 | — | -0.86 (0.39) | -1.17 (0.32) |
| Lead, technology leads class-years (trend held) | -0.78 (0.40) | 1.06 | 1.09 | 0.048 | 0.470 | — | -0.78 (0.46) | -0.74 (0.40) |
| Lead, market leads class-years (trend held) | -2.69 (0.30) | 0.51 | 0.53 | <0.001 | <0.001 | — | -2.29 (0.32) | -2.16 (0.30) |
| Lead, rough class-years (trend held) | -4.65 (0.31) | 1.02 | 1.03 | <0.001 | <0.001 | — | -4.28 (0.36) | -3.91 (0.31) |
|   Technology leads minus calm | +0.18 (0.44) | 1.15 | 1.16 | 0.682 | 0.877 | 0.907 | +0.09 (0.50) | +0.43 (0.43) |
|   Market leads minus calm | -1.72 (0.42) | 0.72 | 0.74 | <0.001 | 0.020 | 0.056 | -1.43 (0.48) | -0.99 (0.42) |
|   Rough minus calm | -3.69 (0.42) | 1.14 | 1.15 | <0.001 | 0.001 | 0.025 | -3.42 (0.50) | -2.75 (0.42) |
| Atypicality, classes where leading costs least | -2.93 (0.85) | 0.85 | 0.96 | <0.001 | 0.002 | — | -3.82 (0.89) | -3.60 (0.87) |
| Atypicality, classes where leading costs most | +0.67 (0.34) | 0.69 | 0.72 | 0.048 | 0.351 | — | +0.97 (0.37) | +0.38 (0.34) |
| Atypicality, middle classes | +5.79 (0.26) | 0.57 | 0.62 | <0.001 | <0.001 | — | +4.83 (0.31) | +5.23 (0.27) |
|   Least-cost classes minus middle | -8.72 (0.90) | 2.46 | 2.47 | <0.001 | <0.001 | 0.090 | -8.64 (0.95) | -8.83 (0.92) |
|   Most-cost classes minus middle | -5.12 (0.41) | 2.89 | 2.89 | <0.001 | 0.083 | 0.123 | -3.86 (0.47) | -4.85 (0.42) |
| Lead, Tobacco, vaping (34) | -11.29 (2.78) | 3.60 | 3.96 | <0.001 | 0.011 | 0.016 | -10.92 (2.79) | -11.04 (2.77) |
| Lead, Technology, science services (42) | -9.63 (0.60) | 2.09 | 2.10 | <0.001 | <0.001 | <0.001 | -9.71 (0.61) | -9.64 (0.60) |
| Lead, Beer, soft drinks (32) | +9.59 (1.30) | 1.81 | 1.85 | <0.001 | <0.001 | <0.001 | +8.33 (1.44) | +8.43 (1.35) |
| Lead, Construction, repair (37) | +3.98 (0.97) | 1.61 | 1.64 | <0.001 | 0.028 | 0.025 | +3.37 (1.08) | +4.22 (0.97) |
| Lead, Electronics, software (9) | -3.39 (0.46) | 1.13 | 1.17 | <0.001 | 0.010 | 0.010 | -4.24 (0.53) | -3.31 (0.45) |
| Lead, class 34, registered 2013-18 | -23.44 (3.49) | 4.81 | 5.09 | <0.001 | 0.006 | 0.015 | -22.19 (3.53) | -22.47 (3.49) |
| Vaping vs other class-34 registrations | -15.75 (2.50) | 3.66 | 3.95 | <0.001 | 0.001 | 0.020 | -16.29 (2.53) | -16.05 (2.48) |
| Beer vs other class-32 registrations | +7.48 (1.42) | 0.84 | 1.36 | <0.001 | <0.001 | <0.001 | +8.09 (1.55) | +7.34 (1.45) |
| Lead among beer registrations | +10.08 (2.02) | 1.68 | 1.81 | <0.001 | <0.001 | — | +10.45 (2.41) | +10.03 (2.09) |
| Segment lead effect on first-time-filer share | -0.95 (0.39) | — | — | 0.016 | — | 0.031 | -0.90 (0.40) | -0.89 (0.40) |
| Segment lead effect on incumbent share | +0.91 (0.39) | — | — | 0.021 | — | 0.029 | +0.80 (0.40) | +0.89 (0.40) |
| Segment survival on platform dependence | -1.81 (0.27) | — | — | <0.001 | — | 0.020 | -1.91 (0.19) | -1.89 (0.25) |
| Segment survival on owner growth | -1.57 (0.54) | — | — | 0.004 | — | 0.016 | -1.66 (0.53) | -1.60 (0.54) |
| Theme co-location (class x theme) | -1.30 (0.10) | 0.36 | 0.36 | <0.001 | <0.001 | — | -1.18 (0.10) | -1.26 (0.10) |
| Theme co-location x atypicality (class x theme) | -1.72 (0.23) | 0.83 | 0.83 | <0.001 | 0.039 | — | -1.68 (0.25) | -1.66 (0.23) |
| Theme co-location x lead (class x theme) | -0.27 (0.19) | 0.59 | 0.59 | 0.170 | 0.652 | — | -0.04 (0.23) | -0.14 (0.19) |
| Theme has a hub x atypicality (class x theme) | +2.12 (0.52) | 1.45 | 1.44 | <0.001 | 0.143 | — | +0.99 (0.58) | +1.73 (0.52) |
| Filer located in a hub (class x theme) | +0.05 (0.52) | 0.61 | 0.68 | 0.930 | 0.946 | — | -0.10 (0.57) | +0.07 (0.53) |
| Filing-volume growth x atypicality (class) | -1.53 (0.19) | 0.60 | 0.61 | <0.001 | 0.016 | 0.056 | -1.58 (0.20) | -1.35 (0.19) |
| Filing-volume growth x lead (class) | -0.34 (0.21) | 0.54 | 0.54 | 0.094 | 0.528 | 0.604 | -0.14 (0.23) | -0.22 (0.21) |
| Theme-mix turnover x atypicality (class) | +0.32 (0.18) | 0.41 | 0.42 | 0.070 | 0.445 | 0.489 | +0.33 (0.19) | +0.42 (0.18) |
| Theme-mix turnover x lead (class) | -0.77 (0.18) | 0.80 | 0.80 | <0.001 | 0.342 | 0.708 | -0.99 (0.20) | -0.75 (0.18) |
|   registration level: Lead x first-time-filer share (not in the paper) | -0.09 (0.24) | 0.61 | 0.62 | 0.695 | 0.879 | 0.890 | -0.37 (0.28) | -0.07 (0.24) |
|   registration level: Lead x incumbent share (not in the paper) | +0.34 (0.31) | 0.69 | 0.69 | 0.273 | 0.622 | 0.661 | +0.90 (0.36) | +0.41 (0.31) |
|   registration level: Platform dependence (not in the paper) | -2.82 (0.07) | 0.42 | 0.42 | <0.001 | <0.001 | <0.001 | -2.87 (0.08) | -2.86 (0.07) |
|   registration level: Owner growth (not in the paper) | -1.24 (0.06) | 0.55 | 0.54 | <0.001 | 0.026 | 0.064 | -1.22 (0.07) | -1.24 (0.06) |

Class-by-class estimates (tab_classes; classes with 2,000+ registrations in the sample), number of classes with p < 0.05:

| Estimate | Classes | Owner SE | Two-way SE (owner, reg. year) | Wild bootstrap over reg. years | Median two-way/owner SE |
|---|---|---|---|---|---|
| proof lead | 44 | 23 | 17 | 11 | 1.22 |
| proof atyp | 44 | 21 | 20 | 10 | 1.07 |
| renewal lead | 41 | 11 | 11 | 9 | 0.99 |
| renewal atyp | 41 | 18 | 18 | 9 | 1.03 |

## The family of heterogeneity tests

315 tests (composition: column-3 interactions 49, one-at-a-time interactions 48, moderators at renewal 6, period contrasts 2, pace contrasts 3, wave contrasts 2, class-group contrasts 8, class effects 170, segment regressions 16, product splits 11). At 0.05: 150 unadjusted, 81 after Holm, 126 after Benjamini-Hochberg (owner SEs); with two-way SEs 116, 37 and 87.

- Column-3 factors changing atypicality / lead, within panel (published): 8 (china, colocation, debut, gpt, has_hub, mkt_pace, patents, site) / 4 (counsel, gpt, platform, tech_pace)
- Column-3 factors changing atypicality / lead, Holm across the family: 8 (china, colocation, debut, gpt, has_hub, mkt_pace, patents, site) / 4 (counsel, gpt, platform, tech_pace)
- Column-3 factors changing atypicality / lead, BH across the family: 9 (china, colocation, debut, gpt, has_hub, mkt_pace, patents, platform, site) / 8 (contract, counsel, debut, gpt, itu, platform, site, tech_pace)
- Column-3 factors changing atypicality / lead, Holm across the family, two-way SEs: 6 (china, colocation, debut, mkt_pace, patents, site) / 1 (counsel)

## Holdout, claim by claim

Held-out halves: registered 2011-2018, and owner-hash half B (the half combined_model.py did not use to form the class groups). Holds: stated sign and p < 0.05 (owner SE), or p >= 0.05 for a null claim.

- Directional claims holding in 2011-2018: 58 of 76; in owner half B: 60 of 82 (two-way SEs: 50 of 76; 55 of 82).
- Named-class claims: 34 of 48 (2011-2018), 31 of 51 (half B); other claims 24 of 28 and 29 of 31.
- Null claims still null: 17 of 24 (2011-2018), 21 of 24 (half B).
- Stated directional claims surviving family-wide Holm: 46 of 85; Benjamini-Hochberg: 61 of 85.

| Claim | Kind | Published | Full (owner SE) | Holm family | BH family | 2002-10 | 2011-18 | holds | Half A | Half B | holds |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Patents raise the value of atypicality | dir | +3.91 | +3.91 (0.89) | 0.003 | <0.001 | +1.73 (1.00) | +5.82 (1.07) | yes | +2.98 (1.06) | +4.63 (1.21) | yes |
| First-time filers keep less of the atypicality advantage | dir | -1.68 | -1.68 (0.28) | <0.001 | <0.001 | -1.63 (0.41) | -1.62 (0.34) | yes | -2.07 (0.36) | -1.37 (0.39) | yes |
| Owners in China keep more of the atypicality advantage | dir | +5.88 | +5.88 (0.79) | <0.001 | <0.001 | -0.29 (2.37) | +5.62 (0.81) | yes | +6.37 (1.13) | +5.44 (1.09) | yes |
| Site-based businesses keep more of the atypicality advantage | dir | +2.74 | +2.74 (0.56) | <0.001 | <0.001 | +1.70 (0.86) | +3.42 (0.65) | yes | +2.45 (0.73) | +3.02 (0.83) | yes |
| GPT vocabulary raises the value of atypicality | dir | +2.13 | +2.13 (0.48) | 0.002 | <0.001 | +1.81 (0.89) | +2.44 (0.52) | yes | +1.35 (0.59) | +2.92 (0.74) | yes |
| Co-location erodes the atypicality advantage | dir | -1.72 | -1.72 (0.23) | <0.001 | <0.001 | -1.10 (0.31) | -2.34 (0.30) | yes | -1.91 (0.32) | -1.56 (0.32) | yes |
| A theme with a hub keeps more of the atypicality advantage | dir | +2.12 | +2.12 (0.52) | 0.011 | <0.001 | +1.02 (0.68) | +2.83 (0.67) | yes | +2.65 (0.72) | +1.64 (0.70) | yes |
| Filing-volume growth erodes the atypicality advantage | dir | -1.53 | -1.53 (0.19) | <0.001 | <0.001 | -2.14 (0.29) | +0.21 (0.33) | no | -1.45 (0.25) | -1.58 (0.28) | yes |
| Platforms keep less of the atypicality advantage | dir | -3.76 | -3.76 (1.29) | 0.750 | 0.011 | +2.26 (2.27) | -5.87 (1.49) | yes | -2.46 (1.65) | -5.08 (1.95) | yes |
| Counsel lowers the cost of leading | dir | +5.05 | +5.05 (0.37) | <0.001 | <0.001 | -0.73 (0.52) | +8.47 (0.51) | yes | +5.01 (0.51) | +5.08 (0.50) | yes |
| Platforms pay more for leading | dir | -4.88 | -4.88 (1.09) | 0.002 | <0.001 | -7.95 (1.98) | -4.24 (1.30) | yes | -4.42 (1.37) | -5.34 (1.70) | yes |
| GPT vocabulary pays more for leading | dir | -2.12 | -2.12 (0.44) | <0.001 | <0.001 | -2.07 (0.70) | -2.10 (0.54) | yes | -2.58 (0.56) | -1.64 (0.66) | yes |
| Theme-mix turnover raises the cost of leading | dir | -0.77 | -0.77 (0.18) | 0.005 | <0.001 | -1.34 (0.23) | -0.67 (0.39) | no | -1.13 (0.23) | -0.44 (0.25) | no |
| Atypicality and lead do not interact (column 1) | null | -0.37 | -0.37 (0.54) | — | — | -2.16 (0.80) | +1.15 (0.72) | yes | -0.31 (0.75) | -0.47 (0.80) | yes |
| A filing's own lead does not change the atypicality advantage (column 3) | null | -0.75 | -0.75 (0.59) | 1.000 | 0.317 | -2.82 (0.92) | +0.46 (0.76) | yes | -1.12 (0.82) | -0.45 (0.83) | yes |
| Patents do not change the cost of leading | null | +0.29 | +0.29 (0.73) | 1.000 | 0.782 | -1.32 (0.89) | +1.95 (0.92) | no | +0.14 (0.81) | +0.30 (1.03) | yes |
| Counsel does not change the value of atypicality | null | +0.25 | +0.25 (0.36) | 1.000 | 0.602 | +3.36 (0.55) | -1.55 (0.43) | no | +0.06 (0.49) | +0.43 (0.52) | yes |
| Co-location does not change the lead effect | null | -0.27 | -0.27 (0.19) | 1.000 | 0.269 | +0.22 (0.27) | -0.50 (0.25) | no | +0.01 (0.27) | -0.56 (0.27) | no |
| A filer in a hub fares no differently | null | +0.05 | +0.05 (0.52) | — | — | -0.29 (0.41) | +0.43 (0.91) | yes | +0.29 (0.45) | -0.14 (0.82) | yes |
| Being in a hub does not change the atypicality effect | null | +1.62 | +1.62 (1.65) | 1.000 | 0.444 | +0.32 (1.15) | +2.58 (2.84) | yes | +1.45 (1.24) | +1.47 (2.51) | yes |
| Being in a hub does not change the lead effect | null | +0.03 | +0.03 (0.77) | 1.000 | 0.987 | +0.61 (1.00) | -0.63 (1.38) | yes | -0.90 (0.92) | +0.77 (1.06) | yes |
| Booms do not change the lead effect (trend held) | null | +0.64 | +0.64 (0.47) | 1.000 | 0.272 | -0.37 (0.58) | +1.65 (1.94) | yes | +0.46 (0.61) | +0.74 (0.66) | yes |
| Busts do not change the lead effect (trend held) | null | +0.16 | +0.16 (0.42) | 1.000 | 0.788 | -0.93 (0.57) | +0.89 (1.03) | yes | -0.19 (0.57) | +0.49 (0.59) | yes |
| An imported primary theme adds nothing once atypicality is held | null | +0.98 | +0.98 (0.57) | — | — | +0.33 (0.81) | +1.26 (0.78) | yes | +1.39 (0.77) | +0.59 (0.83) | yes |
| Lead does not change the atypicality advantage at renewal | null | -1.44 | -1.44 (0.86) | — | — | -1.93 (1.00) | -0.04 (1.59) | yes | -1.79 (1.22) | -1.16 (1.21) | yes |
| Counsel lowers the cost of leading at renewal | dir | +2.19 | +2.19 (0.65) | 0.160 | 0.003 | +2.09 (0.76) | +2.11 (1.11) | no | +1.78 (0.91) | +2.59 (0.91) | yes |
| Platforms pay more for leading at renewal | dir | -8.46 | -8.46 (2.67) | 0.329 | 0.005 | -8.28 (3.62) | -7.04 (3.79) | no | -9.07 (3.74) | -8.08 (3.72) | yes |
| The extra cost for GPT vocabulary is not paid at renewal | null | -0.55 | -0.55 (0.71) | 1.000 | 0.556 | +0.38 (0.88) | -2.35 (1.16) | no | -1.04 (0.98) | -0.14 (1.03) | yes |
| The cost of leading grew: lead 2008-12 minus 2002-07 | dir | -2.09 | -2.09 (0.44) | <0.001 | <0.001 | — | — | — | -2.53 (0.55) | -1.69 (0.64) | yes |
| The cost of leading grew: lead 2013-18 minus 2002-07 | dir | -1.95 | -1.95 (0.38) | <0.001 | <0.001 | — | — | — | -2.51 (0.55) | -1.39 (0.51) | yes |
| Lead effect, rough minus calm class-years | dir | -3.69 | -3.69 (0.42) | <0.001 | <0.001 | -0.44 (0.72) | -6.63 (0.61) | yes | -3.73 (0.59) | -3.63 (0.58) | yes |
| Lead effect, market leads minus calm class-years | dir | -1.72 | -1.72 (0.42) | 0.010 | <0.001 | -2.41 (0.72) | -3.57 (0.58) | yes | -1.45 (0.56) | -1.95 (0.62) | yes |
| Lead effect, technology leads minus calm class-years | null | +0.18 | +0.18 (0.44) | 1.000 | 0.775 | +0.80 (0.59) | -0.70 (0.89) | yes | +0.24 (0.59) | +0.09 (0.62) | yes |
| Pioneers and early followers fail alike | null | -0.95 | -0.95 (1.85) | 1.000 | 0.710 | +3.45 (2.53) | -3.16 (2.51) | yes | -2.10 (2.35) | +0.29 (2.77) | yes |
| Early followers fail more than later entrants | dir | -5.83 | -5.83 (0.62) | <0.001 | <0.001 | -7.67 (1.01) | -4.78 (0.77) | yes | -6.36 (0.88) | -5.30 (0.88) | yes |
| Atypicality is worth less in the classes where leading costs least than in the middle classes | dir | -8.72 | -8.72 (0.90) | <0.001 | <0.001 | -9.49 (1.56) | -8.05 (1.05) | yes | -8.18 (1.22) | -9.32 (1.25) | yes |
| Lead effect, classes where leading costs least minus middle classes (the grouping itself) | dir | +6.40 | +6.40 (0.79) | <0.001 | <0.001 | +1.54 (1.38) | +9.08 (1.00) | yes | +8.08 (1.11) | +4.57 (1.10) | yes |
| Atypicality is worth less in the classes where leading costs most than in the middle classes | dir | -5.12 | -5.12 (0.41) | <0.001 | <0.001 | -4.80 (0.58) | -5.24 (0.50) | yes | -4.79 (0.56) | -5.45 (0.57) | yes |
| Lead effect, classes where leading costs most minus middle classes (the grouping itself) | dir | -5.70 | -5.70 (0.40) | <0.001 | <0.001 | -6.07 (0.57) | -5.39 (0.51) | yes | -6.10 (0.54) | -5.17 (0.55) | yes |
| Class 34: leading costs in 2013-18 (-23.4), not in 2002-07 (+4.1) or 2008-12 (+0.5); later minus earlier | dir | — | -25.03 (4.87) | <0.001 | <0.001 | — | — | — | -26.98 (6.05) | -23.39 (7.46) | yes |
| Class 34: vaping registrations survive less | dir | -15.75 | -15.75 (2.50) | <0.001 | <0.001 | +1.41 (11.95) | -17.37 (2.53) | yes | -13.71 (3.27) | -16.65 (3.42) | yes |
| Class 34: leading not penalized within e-cigarettes / vaping | null | +5.91 | +5.91 (6.18) | 1.000 | 0.451 | +0.98 (30.70) | +1.65 (6.67) | yes | +2.49 (8.70) | +8.20 (8.05) | yes |
| Class 34: leading not penalized within cigars | null | +6.56 | +6.56 (4.62) | 1.000 | 0.252 | +4.65 (5.07) | +1.26 (7.16) | yes | +3.73 (6.65) | +9.56 (6.07) | yes |
| Class 34: leading not penalized within cigarettes | null | +7.00 | +7.00 (3.97) | 1.000 | 0.150 | +5.25 (5.74) | +3.26 (5.33) | yes | +3.29 (5.11) | +8.00 (5.53) | yes |
| Class 34: leading not penalized within hookah / shisha | null | +25.16 | +25.16 (11.54) | 1.000 | 0.066 | +10.30 (26.96) | +26.08 (12.23) | no | -3.44 (14.09) | +36.65 (12.51) | no |
| Class 32: beer registrations survive more | dir | +7.48 | +7.48 (1.42) | <0.001 | <0.001 | +6.79 (2.41) | +7.54 (1.57) | yes | +6.98 (1.82) | +7.80 (1.79) | yes |
| Class 32: leading beer filings survive more | dir | +10.08 | +10.08 (2.02) | <0.001 | <0.001 | +15.01 (4.27) | +8.76 (2.40) | yes | +12.06 (2.76) | +6.95 (2.77) | yes |
| Class 1 (Chemicals): lead at the proof (penalty fades) | dir | -2.22 | -2.22 (1.03) | 1.000 | 0.069 | -1.30 (1.33) | -3.25 (1.52) | yes | -3.24 (1.50) | -1.05 (1.38) | no |
| Class 1 (Chemicals): no lead effect at renewal | null | -0.32 | -0.32 (1.41) | 1.000 | 0.871 | +0.58 (1.62) | -4.22 (2.79) | yes | -1.15 (1.96) | +0.70 (2.03) | yes |
| Class 2 (Paints): lead at the proof (benefit fades) | dir | +4.66 | +4.66 (2.03) | 1.000 | 0.052 | +8.25 (2.97) | +1.36 (2.79) | no | +9.80 (2.83) | -0.84 (2.79) | no |
| Class 3 (Cosmetics, cleaning): lead at the proof (penalty persists) | dir | -2.21 | -2.21 (0.90) | 1.000 | 0.037 | -2.28 (1.31) | -3.14 (1.19) | yes | -1.90 (1.35) | -2.59 (1.18) | yes |
| Class 3 (Cosmetics, cleaning): lead at the renewal (penalty persists) | dir | -2.01 | -2.01 (1.41) | 1.000 | 0.252 | -2.25 (1.62) | -2.00 (2.57) | no | -1.68 (1.85) | -2.59 (2.09) | no |
| Class 4 (Lubricants, fuels): lead at the renewal (penalty appears late) | dir | -5.75 | -5.75 (3.83) | 1.000 | 0.229 | -1.60 (4.49) | — | — | — | — | — |
| Class 5 (Pharmaceuticals): lead at the proof (penalty persists) | dir | -2.54 | -2.54 (1.42) | 1.000 | 0.143 | -1.90 (1.22) | -3.40 (1.65) | yes | -2.27 (2.09) | -2.80 (1.37) | yes |
| Class 5 (Pharmaceuticals): lead at the renewal (penalty persists) | dir | -3.99 | -3.99 (1.25) | 0.303 | 0.005 | -3.52 (1.42) | -5.53 (2.47) | yes | -3.58 (1.76) | -4.32 (1.76) | yes |
| Class 7 (Machinery): lead at the proof (penalty persists) | dir | -3.29 | -3.29 (0.95) | 0.129 | 0.002 | -4.88 (1.46) | -1.52 (1.20) | no | -2.71 (1.33) | -3.92 (1.34) | yes |
| Class 7 (Machinery): lead at the renewal (penalty persists) | dir | -2.03 | -2.03 (1.29) | 1.000 | 0.203 | -3.01 (1.52) | +0.72 (2.33) | no | -1.07 (1.84) | -3.13 (1.79) | no |
| Class 8 (Hand tools): lead at the proof (penalty persists) | dir | -5.42 | -5.42 (1.62) | 0.184 | 0.003 | -2.47 (2.36) | -7.11 (2.17) | yes | -4.19 (2.19) | -6.74 (2.37) | yes |
| Class 8 (Hand tools): lead at the renewal (penalty persists) | dir | -4.13 | -4.13 (2.56) | 1.000 | 0.192 | -4.26 (2.81) | — | — | -6.66 (3.31) | -1.81 (3.87) | no |
| Class 9 (Electronics, software): lead at the proof (penalty fades) | dir | -3.39 | -3.39 (0.46) | <0.001 | <0.001 | -2.62 (0.71) | -4.61 (0.57) | yes | -3.66 (0.58) | -3.11 (0.70) | yes |
| Class 9 (Electronics, software): no lead effect at renewal | null | +1.04 | +1.04 (0.71) | 1.000 | 0.238 | +1.68 (0.85) | -3.28 (1.55) | no | -0.63 (1.01) | +2.62 (0.99) | no |
| Class 10 (Medical devices): lead at the proof (penalty persists) | dir | -7.24 | -7.24 (1.04) | <0.001 | <0.001 | -5.56 (1.44) | -8.57 (1.43) | yes | -6.74 (1.38) | -7.79 (1.55) | yes |
| Class 10 (Medical devices): lead at the renewal (penalty persists) | dir | -4.85 | -4.85 (1.52) | 0.319 | 0.005 | -4.72 (1.78) | -5.77 (2.73) | yes | -6.65 (2.07) | -2.96 (2.21) | no |
| Class 11 (Lighting, heating): lead at the proof (penalty persists) | dir | -5.87 | -5.87 (1.11) | <0.001 | <0.001 | -3.55 (1.56) | -7.86 (1.48) | yes | -5.22 (1.64) | -6.44 (1.49) | yes |
| Class 11 (Lighting, heating): lead at the renewal (penalty persists) | dir | -6.07 | -6.07 (1.68) | 0.070 | 0.001 | -6.05 (1.96) | -6.87 (3.25) | yes | -4.60 (2.32) | -7.53 (2.40) | yes |
| Class 13 (Firearms): lead at the proof (benefit persists) | dir | +2.64 | +2.64 (2.64) | 1.000 | 0.441 | -0.85 (4.42) | +5.03 (3.15) | no | +3.52 (3.67) | +1.79 (3.50) | no |
| Class 13 (Firearms): lead at the renewal (benefit persists) | dir | +3.90 | +3.90 (4.21) | 1.000 | 0.465 | +4.51 (5.18) | — | — | — | — | — |
| Class 14 (Jewelry): lead at the renewal (penalty appears late) | dir | -4.56 | -4.56 (1.98) | 1.000 | 0.052 | -2.40 (2.45) | -8.43 (3.41) | yes | -7.60 (2.83) | -1.93 (2.75) | no |
| Class 21 (Housewares): lead at the renewal (penalty appears late) | dir | -4.02 | -4.02 (1.93) | 1.000 | 0.079 | -1.63 (2.31) | -10.38 (3.43) | yes | -0.89 (2.75) | -7.22 (2.70) | yes |
| Class 24 (Fabrics): lead at the proof (penalty persists) | dir | -3.98 | -3.98 (1.82) | 1.000 | 0.066 | -10.90 (2.61) | +2.73 (2.39) | no | -3.58 (2.49) | -4.54 (2.57) | no |
| Class 24 (Fabrics): lead at the renewal (penalty persists) | dir | -6.00 | -6.00 (2.93) | 1.000 | 0.085 | -7.27 (3.40) | — | — | -4.46 (4.27) | -6.74 (4.01) | no |
| Class 25 (Clothing): lead at the proof (penalty fades) | dir | -2.02 | -2.02 (0.50) | 0.013 | <0.001 | -0.34 (0.82) | -2.91 (0.61) | yes | -2.21 (0.72) | -1.81 (0.68) | yes |
| Class 25 (Clothing): no lead effect at renewal | null | +0.91 | +0.91 (0.93) | 1.000 | 0.444 | +0.30 (1.13) | +3.33 (1.70) | no | +1.69 (1.29) | +0.13 (1.32) | yes |
| Class 28 (Toys, sporting goods): lead at the proof (benefit persists) | dir | +3.74 | +3.74 (1.86) | 1.000 | 0.093 | +3.96 (1.63) | +4.48 (3.11) | no | +0.72 (1.53) | +4.22 (1.82) | yes |
| Class 28 (Toys, sporting goods): lead at the renewal (benefit persists) | dir | +2.36 | +2.36 (1.86) | 1.000 | 0.317 | +1.42 (1.95) | +5.83 (3.74) | no | -1.07 (2.53) | +5.47 (2.56) | yes |
| Class 29 (Meat, dairy, processed): lead at the proof (penalty persists) | dir | -6.53 | -6.53 (1.22) | <0.001 | <0.001 | -5.12 (1.82) | -7.90 (1.49) | yes | -5.73 (1.78) | -7.20 (1.65) | yes |
| Class 29 (Meat, dairy, processed): lead at the renewal (penalty persists) | dir | -4.91 | -4.91 (1.84) | 1.000 | 0.022 | -4.04 (2.15) | -6.49 (3.30) | yes | -3.31 (2.57) | -6.37 (2.58) | yes |
| Class 31 (Agricultural produce): lead at the proof (penalty persists) | dir | -3.81 | -3.81 (1.78) | 1.000 | 0.072 | -4.18 (2.47) | -3.65 (2.28) | no | -0.53 (2.54) | -6.86 (2.37) | yes |
| Class 31 (Agricultural produce): lead at the renewal (penalty persists) | dir | -3.04 | -3.04 (2.69) | 1.000 | 0.384 | -4.15 (3.17) | -0.15 (3.99) | no | +3.36 (3.65) | -9.29 (3.62) | yes |
| Class 32 (Beer, soft drinks): lead at the proof (benefit fades) | dir | +9.59 | +9.59 (1.30) | <0.001 | <0.001 | +8.05 (2.21) | +11.25 (1.71) | yes | +11.51 (1.78) | +7.16 (1.81) | yes |
| Class 34 (Tobacco, vaping): lead at the proof (penalty persists) | dir | -11.29 | -11.29 (2.78) | 0.011 | <0.001 | +3.75 (4.12) | -19.04 (3.45) | yes | -16.20 (3.86) | -5.81 (3.82) | no |
| Class 34 (Tobacco, vaping): lead at the renewal (penalty persists) | dir | -7.86 | -7.86 (4.53) | 1.000 | 0.158 | -2.75 (4.46) | — | — | — | — | — |
| Class 35 (Advertising, business): lead at the proof (penalty fades) | dir | -2.99 | -2.99 (0.40) | <0.001 | <0.001 | -0.68 (0.63) | -4.68 (0.50) | yes | -3.20 (0.55) | -2.79 (0.59) | yes |
| Class 35 (Advertising, business): no lead effect at renewal | null | +0.71 | +0.71 (0.65) | 1.000 | 0.404 | +1.82 (0.78) | -2.05 (1.14) | yes | +0.91 (0.91) | +0.51 (0.94) | yes |
| Class 37 (Construction, repair): lead at the proof (benefit persists) | dir | +3.98 | +3.98 (0.97) | 0.011 | <0.001 | +7.58 (1.51) | +0.74 (1.24) | no | +3.72 (1.43) | +4.23 (1.31) | yes |
| Class 37 (Construction, repair): lead at the renewal (benefit persists) | dir | +4.54 | +4.54 (1.58) | 0.847 | 0.012 | +5.89 (1.82) | +0.02 (3.38) | no | +4.03 (2.26) | +5.02 (2.19) | yes |
| Class 38 (Telecommunications): lead at the proof (penalty persists) | dir | -3.37 | -3.37 (1.29) | 1.000 | 0.025 | -1.30 (1.80) | -6.37 (1.89) | yes | -4.27 (1.75) | -2.42 (1.87) | no |
| Class 38 (Telecommunications): lead at the renewal (penalty persists) | dir | -3.04 | -3.04 (2.21) | 1.000 | 0.268 | +1.24 (2.59) | -13.23 (4.31) | yes | -8.77 (3.13) | +2.49 (3.03) | no |
| Class 39 (Transport, storage): lead at the proof (benefit persists) | dir | +4.46 | +4.46 (1.33) | 0.178 | 0.003 | +1.51 (1.94) | +7.47 (1.81) | yes | +5.60 (1.81) | +3.26 (1.92) | no |
| Class 39 (Transport, storage): lead at the renewal (benefit persists) | dir | +3.23 | +3.23 (2.08) | 1.000 | 0.210 | +3.29 (2.50) | +4.13 (3.81) | no | +3.27 (2.88) | +3.46 (3.00) | no |
| Class 40 (Treatment of materials): lead at the proof (benefit persists) | dir | +1.65 | +1.65 (1.45) | 1.000 | 0.384 | -1.14 (2.13) | +4.36 (1.99) | yes | +1.27 (2.06) | +2.08 (2.05) | no |
| Class 40 (Treatment of materials): lead at the renewal (benefit persists) | dir | +4.72 | +4.72 (2.47) | 1.000 | 0.114 | +3.10 (2.98) | — | — | +8.93 (3.57) | +0.50 (3.39) | no |
| Class 41 (Education, entertainment): lead at the renewal (penalty appears late) | dir | -3.59 | -3.59 (0.85) | 0.006 | <0.001 | -2.74 (0.99) | -5.90 (1.43) | yes | -5.15 (1.14) | -1.98 (1.25) | no |
| Class 42 (Technology, science services): lead at the proof (penalty persists) | dir | -9.63 | -9.63 (0.60) | <0.001 | <0.001 | -12.54 (0.90) | -7.34 (0.81) | yes | -9.62 (0.84) | -9.60 (0.86) | yes |
| Class 42 (Technology, science services): lead at the renewal (penalty persists) | dir | -7.90 | -7.90 (1.11) | <0.001 | <0.001 | -7.95 (1.26) | -8.96 (2.48) | yes | -9.85 (1.57) | -6.05 (1.58) | yes |
| Class 43 (Hotels, restaurants): lead at the proof (penalty fades) | dir | -3.55 | -3.55 (0.94) | 0.036 | <0.001 | +0.56 (1.40) | -6.56 (1.31) | yes | -3.53 (1.29) | -3.55 (1.36) | yes |
| Class 43 (Hotels, restaurants): no lead effect at renewal | null | +0.63 | +0.63 (1.57) | 1.000 | 0.780 | +1.12 (1.88) | -0.14 (2.67) | yes | +1.82 (2.26) | -0.58 (2.17) | yes |
| Class 45 (Legal, personal services): lead at the proof (benefit fades) | dir | +2.39 | +2.39 (1.12) | 1.000 | 0.072 | -9.98 (2.05) | +7.93 (1.29) | yes | +2.77 (1.57) | +1.96 (1.59) | no |
| Class 9 (Electronics, software): atypicality at the proof | dir | +15.82 | +15.82 (0.73) | <0.001 | <0.001 | +16.95 (0.73) | +13.97 (0.92) | yes | +15.81 (1.15) | +15.83 (0.89) | yes |
| Class 35 (Advertising, business): atypicality at the proof | dir | +12.64 | +12.64 (0.40) | <0.001 | <0.001 | +11.98 (0.62) | +13.06 (0.51) | yes | +12.66 (0.55) | +12.63 (0.59) | yes |
| Class 38 (Telecommunications): atypicality at the proof | dir | +10.04 | +10.04 (1.59) | <0.001 | <0.001 | +11.47 (2.11) | +8.11 (2.00) | yes | +10.81 (2.28) | +9.42 (2.14) | yes |
| Class 5 (Pharmaceuticals): atypicality at the proof | dir | +10.67 | +10.67 (1.21) | <0.001 | <0.001 | +11.44 (1.66) | +10.12 (1.39) | yes | +12.46 (1.67) | +8.83 (1.64) | yes |
| Class 7 (Machinery): atypicality at the proof | dir | -11.18 | -11.18 (0.97) | <0.001 | <0.001 | -10.70 (1.36) | -11.73 (1.18) | yes | -11.90 (1.36) | -10.39 (1.33) | yes |
| Class 45 (Legal, personal services): atypicality at the proof | dir | -7.23 | -7.23 (1.10) | <0.001 | <0.001 | -7.88 (1.96) | -7.94 (1.31) | yes | -6.43 (1.55) | -7.97 (1.54) | yes |
| Class 1 (Chemicals): atypicality at the proof | dir | -5.33 | -5.33 (1.01) | <0.001 | <0.001 | -4.40 (1.37) | -6.17 (1.37) | yes | -6.06 (1.44) | -4.58 (1.41) | yes |
| Class 2 (Paints): atypicality at the proof | dir | -4.76 | -4.76 (2.15) | 1.000 | 0.063 | -4.83 (3.04) | -2.92 (3.11) | no | -5.48 (3.06) | -3.05 (3.10) | no |
| Leading costs more in segments of first-time filers (brief) | dir | -0.95 | -0.95 (0.39) | 1.000 | 0.041 | -0.60 (0.40) | -1.23 (0.54) | yes | -1.12 (0.43) | -0.86 (0.46) | no |
| Segments dependent on platforms survive less (brief) | dir | -1.81 | -1.81 (0.27) | <0.001 | <0.001 | -1.93 (0.26) | -1.73 (0.31) | yes | -1.97 (0.25) | -1.67 (0.29) | yes |
| Segments with fast owner growth survive less (brief) | dir | -1.57 | -1.57 (0.54) | 0.766 | 0.011 | -0.98 (0.64) | -1.92 (0.46) | yes | -1.52 (0.59) | -1.59 (0.48) | yes |

Split-half correlation of the class effects:

- hA vs hB, proof, lead: r = 0.60 (44 classes)
- hA vs hB, proof, atyp: r = 0.83 (44 classes)
- hA vs hB, renewal, lead: r = 0.25 (37 classes)
- hA vs hB, renewal, atyp: r = 0.74 (37 classes)
- p1 vs p2, proof, lead: r = 0.03 (44 classes)
- p1 vs p2, proof, atyp: r = 0.84 (44 classes)
- p1 vs p2, renewal, lead: r = 0.36 (32 classes)
- p1 vs p2, renewal, atyp: r = 0.64 (32 classes)
- full sample, proof vs renewal, lead: r = 0.67 (41 classes)
- full sample, proof vs renewal, atyp: r = 0.74 (41 classes)
