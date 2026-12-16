"""LaTeX tables for the theme-growth, combination, exclusion, further-condition and first-use results of
"When Does It Pay to Be Early?". Reads paper/results/paperB_{growth_fifths,inter_tables,crowded_themes,exclusions,
extra_splits,extra_build,first_use,extra_checks,first_use_halves,inter_matrix}.json; writes paper/split/B_early/tab_*.tex.
"""
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES, OUT = REPO / "paper/results", REPO / "paper/split/B_early"
J = lambda n: json.loads((RES / f"{n}.json").read_text())  # noqa: E731
CLS = {"004": "4 Oils, fuels", "007": "7 Machines", "008": "8 Hand tools", "009": "9 Electronics, software", "010": "10 Medical devices",
       "016": "16 Paper, print", "020": "20 Furniture", "026": "26 Lace, hair goods", "028": "28 Toys, games", "034": "34 Tobacco",
       "035": "35 Business, retail", "036": "36 Finance", "037": "37 Construction", "038": "38 Telecommunications", "040": "40 Treatment of materials",
       "041": "41 Education, entertainment", "042": "42 Technology services", "045": "45 Legal, social services"}


def f(x, d=2, sign=True):
    s = f"{x:+.{d}f}" if sign else f"{x:.{d}f}"
    return "$" + s.replace("-", "-") + "$"


def se(x, d=2):
    return f"({x:.{d}f})"


def n(x):
    return f"{int(x):,}"


def growth():
    G = J("paperB_growth_cells")
    a = G["all"]
    name = ["Fell most", "Second", "Middle", "Fourth", "Grew most"]
    rows = []
    for k in range(1, 6):
        gap = [G[s][f"gap@{k}"] for s in ("all", "p1", "p2", "hA", "hB")]
        c = a["cells"].get(f"{k}3")
        rows.append(f"{k} {name[k - 1]} & {n(a['n_fifth'][k - 1])} & {a['raw'][k - 1]:.1f} & {f(gap[0][0])} & {se(gap[0][1])} & "
                    + " & ".join(f(x[0], 1) for x in gap[1:]) + " & "
                    + (f"{f(c[0])} & {se(c[1])}" if c else "\\multicolumn{2}{c}{0}") + " \\\\")
    d = [G[s]["gap5_minus_gap1"] for s in ("all", "p1", "p2", "hA", "hB")]
    rows.append(f"\\addlinespace 5 minus 1 & & & {f(d[0][0])} & {se(d[0][1])} & " + " & ".join(f(x[0], 1) for x in d[1:]) + " & & \\\\")
    t = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\caption{The lead penalty by how much the mark's theme grew in the following five years}\label{tab:growth}
\begin{tabular}{@{}lrrr@{\ }lrrrrr@{\ }l@{}}
\toprule
Fifth of & Marks & Survived & \multicolumn{6}{c}{Top minus bottom fifth of lead (points)} & \multicolumn{2}{c}{Survival vs.} \\
\cmidrule(lr){4-9}
theme growth & & (\%) & \multicolumn{2}{c}{All} & 2002--10 & 2011--18 & Half A & Half B & \multicolumn{2}{c}{middle fifth} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Theme growth is the log of the main theme's average share of the class's
applications in the five filing years after the mark's filing year over its share in the five years before. One model per sample with an
indicator for each fifth of theme growth crossed with each fifth of lead, atypicality within each fifth of theme growth, class $\times$
registration-year fixed effects and the controls of Table~\ref{tab:main}. The last column compares marks in the middle fifth of lead with
those of the middle fifth of theme growth. Standard errors clustered by applicant and by class-year or by class and theme, whichever is
larger. Half A and Half B are random halves of applicants.\end{minipage}
\end{table}
"""
    (OUT / "tab_growth.tex").write_text(t, encoding="utf-8")


def combo():
    R = J("paperB_inter_tables")
    o, o2 = R["lead_atyp_center"], R["lead_atyp"]
    c, g = o["cells"], o["lead_gap"]

    def cell(k):
        v = c[k]
        return (f"{f(v['b'], 1)} & {se(v['se'], 1)}" if "b" in v else "\\multicolumn{2}{c}{0}") + f" & {n(v['n'])}"
    rows = []
    for a, A in (("typ", "Typical (bottom fifth)"), ("atyp", "Atypical (top fifth)")):
        rows.append(f"\\multicolumn{{9}}{{l}}{{\\emph{{{A}}}}} \\\\")
        for p, P in (("away", "More than 50 miles from the center"), ("near", "Within 50 miles of the center")):
            gg = g[f"{a}|{p}"]
            rows.append(f"\\quad {P} & {cell(f'trail|{a}|{p}')} & {cell(f'lead|{a}|{p}')} & {f(gg['b'], 1)} & {se(gg['se'], 1)} \\\\")
        d = g[f"{a}|near_minus_away"]
        rows.append(f"\\quad Within minus beyond 50 miles & & & & & & & {f(d['b'], 1)} & {se(d['se'], 1)} \\\\")
    c2 = o2["cells"]

    def cell2(k):
        v = c2[k]
        return (f"{f(v['b'], 1)} & {se(v['se'], 1)}" if "b" in v else "\\multicolumn{2}{c}{0}") + f" & {n(v['n'])}"
    i = o2["interaction"]
    rows.append("\\addlinespace \\multicolumn{9}{l}{\\emph{All marks, with or without a location}} \\\\")
    for a, A in (("typ", "Typical (bottom fifth)"), ("atyp", "Atypical (top fifth)")):
        rows.append(f"\\quad {A} & {cell2(f'trail|{a}')} & {cell2(f'lead|{a}')} & & \\\\")
    rows.append(f"\\quad Atypical minus typical & & & & & & & {f(i['b'], 1)} & {se(i['se'], 1)} \\\\")
    t = r"""\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{4pt}
\caption{Leading, atypical and near an industry center: survival against lagging, typical marks away from a center}\label{tab:combo}
\begin{tabular}{@{}lr@{\ }lrr@{\ }lrr@{\ }l@{}}
\toprule
& \multicolumn{3}{c}{Lagging (bottom fifth)} & \multicolumn{3}{c}{Leading (top fifth)} & \multicolumn{2}{c}{Leading minus} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
& \multicolumn{2}{c}{Points} & Marks & \multicolumn{2}{c}{Points} & Marks & \multicolumn{2}{c}{lagging} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Marks in the top or bottom fifth of both lead and atypicality. Points are survival
against lagging, typical marks more than 50 miles from the center (""" + f"{o['ref_raw']:.1f}" + r""" percent survived; in the lower panel,
lagging typical marks, """ + f"{o2['ref_raw']:.1f}" + r""" percent), from one model per panel with class $\times$ registration-year fixed effects and
the controls of Table~\ref{tab:main}; standard errors clustered by applicant and by class-year. The industry center of a class in a
five-year filing period is the quarter-degree cell with the highest concentration of the class's distinct applicants relative to all
applicants, among cells holding at least 20 of the class's applicants and 1 percent of them. The upper panel uses the 78.5 percent of marks
whose applicant address could be placed.\end{minipage}
\end{table}
"""
    (OUT / "tab_combo.tex").write_text(t, encoding="utf-8")


def episodes(k=30):
    T = J("paperB_crowded_themes")["episodes"][:k]
    rows = []
    for e in T:
        w = ", ".join(e["words"][:4]).replace("&", "\\&")
        d = e["early_minus_late"]
        rows.append(f"{CLS.get(e['cls'], str(int(e['cls'])))} & {e['y']} & {w} & {100 * e['pre']:.1f} & {100 * e['post']:.1f} & {n(e['n'])} & "
                    f"{f(e['rel_all'], 1)} & {f(d[0], 1)} & {se(d[1], 1)} \\\\")
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3.5pt}
\caption{The 30 class themes whose share rose most}\label{tab:episodes}
\begin{tabular}{@{}llp{4.6cm}rrrrr@{\ }l@{}}
\toprule
Class & Peak & Theme (most relevant words) & \multicolumn{2}{c}{Share (\%)} & Marks & Survival vs. & \multicolumn{2}{c}{Filed by peak} \\
\cmidrule(lr){4-5}
& year & & before & after & & class-year & \multicolumn{2}{c}{minus after} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\scriptsize For each class and theme, the peak year is the filing year in 2002--2013 (2007--2013 for
classes 42--45, divided in January 2002) with the largest rise in the theme's average share of the class's applications from the five years
before to the five years after; listed by that rise, among rises of at least half. Marks are those whose main theme it is, filed from two
years before the peak year to five years after. Survival is in points against all marks of the same class and filing year. The last column
compares marks filed up to the peak year with marks filed in the five years after; standard errors ignore clustering.\end{minipage}
\end{table}
"""
    (OUT / "tab_episodes.tex").write_text(t, encoding="utf-8")


def excl():
    X = J("paperB_exclusions")
    lab = {"none": "None (all marks)", "25 most crowded theme episodes": "25 class themes whose share rose most",
           "blockchain vocabulary": "Blockchain and cryptocurrency vocabulary", "filed 1998-2001": "Filed 1998--2001",
           "classes 42-45 filed before 2007": "Classes 42--45 filed before 2007", "class 9": "Class 9",
           "internet vocabulary": "Internet vocabulary", "general-purpose-technology vocabularies": "General-purpose-technology vocabularies",
           "class 9 and those vocabularies": "Class 9 and those vocabularies"}
    rows = []
    for k, v in X.items():
        rows.append(f"{lab[k]} & {n(v['n'])} & {f(v['lead'][0])} & {se(v['lead'][1])} & {f(v['atyp'][0])} & {se(v['atyp'][1])} & "
                    + " & ".join(f"{f(v[c]['diff'][0])} & {se(v[c]['diff'][1])}" for c in ("patents:atyp", "debut:atyp", "volatility:atyp")) + " \\\\")
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Main estimates without particular industries, years and vocabularies}\label{tab:excl}
\begin{tabular}{@{}lrr@{\ }lr@{\ }lr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
Marks left out & Marks & \multicolumn{2}{c}{Leading vs.} & \multicolumn{2}{c}{Atypical vs.} & \multicolumn{6}{c}{Atypical vs.\ typical, with minus without (points)} \\
\cmidrule(l){7-12}
& & \multicolumn{2}{c}{lagging} & \multicolumn{2}{c}{typical} & \multicolumn{2}{c}{Patents} & \multicolumn{2}{c}{First application} & \multicolumn{2}{c}{Volatile theme} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\scriptsize Estimated as in Table~\mainref{tab:main} and Figures~\mainref{fig:leadcond} and~\mainref{fig:atypcond} of the paper
on the marks that remain. Volatility is compared one standard deviation above and below the mean. Class 9 covers
electronic apparatus and software; the general-purpose-technology vocabularies are internet, mobile applications, cloud computing, social
media, artificial intelligence and blockchain (Section~\ref{sec:vocab}).\end{minipage}
\end{table}
"""
    (OUT / "tab_excl.tex").write_text(t, encoding="utf-8")


def extra():
    R = J("paperB_extra_splits")
    a = R["all"]
    lab = {"crowd": "Theme growth ($\\pm$1 SD)", "surge500": "Filed into a surging theme", "copied2": "Description later copied by another applicant",
           "copier": "Description copies another applicant's", "center": "Within 25 miles of the industry center"}
    rows = []
    for e, E in (("lead", "Leading vs.\\ lagging"), ("atyp", "Atypical vs.\\ typical")):
        rows.append(f"\\multicolumn{{11}}{{l}}{{\\emph{{{E}}}}} \\\\")
        for k in ("crowd", "surge500", "copied2", "copier", "center"):
            v = a[k][e]
            share = "--" if k == "crowd" else f"{100 * a[k]['mean']:.1f}"
            rows.append(f"\\quad {lab[k]} & {share} & {f(a[k]['main'][0])} & {se(a[k]['main'][1])} & {f(v['with'][0], 1)} & {f(v['without'][0], 1)} & "
                        f"{f(v['diff'][0])} & {se(v['diff'][1])} & {v['holm52']:.3f} & " + " ".join(f(R[s][k][e]['diff'][0], 1) for s in ('p1', 'p2', 'hA', 'hB'))
                        + f" & {'yes' if v['holds'] else 'no'} \\\\")
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{3pt}
\caption{Five further conditions}\label{tab:extra}
\begin{tabular}{@{}lrr@{\ }lrrr@{\ }lrlc@{}}
\toprule
& Share & \multicolumn{2}{c}{Own} & With & Without & \multicolumn{2}{c}{Difference} & Holm & 2002--10, 2011--18, & Meets \\
& (\%) & \multicolumn{2}{c}{association} & & & & & ($p$) & halves A and B & rule \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\scriptsize Each condition is estimated as the 21 conditions are (Section~\mainref{sec:estimation} of the paper); the
Holm adjustment is over the 42 tests of the paper and these 10. Surging theme: among 500 finer themes, the first year a theme reached 1 percent
of its class's applications and twice its average share of the three years before, and the two years after (0.7 percent of marks). Copied:
the first filing of a normalized description that 2 to 99 applications in the class share, filed by another applicant within two years.
Copies: the description repeats an earlier application of another applicant in the class word for word. Industry center as in
Table~\mainref{tab:combo} of the paper, at 25 miles.\end{minipage}
\end{table}
"""
    (OUT / "tab_extra.tex").write_text(t, encoding="utf-8")


def firstuse():
    fit = J("paperB_first_use")["fit"]
    H = J("paperB_first_use_halves")

    def pc(o):   # standard errors clustered by applicant and by class and theme, as in the entry-order table
        c = o["coef"]
        return {k: [c[k]["b"], c[k]["se_2way_ct"]] for k in ("pioneer", "follower")}

    def row(lab, r, nn):
        return (f"{lab} & {n(nn)} & {f(r['pioneer'][0])} & {se(r['pioneer'][1])} & {f(r['follower'][0])} & {se(r['follower'][1])} \\\\")
    rows = [row("Filing dates, all marks with a tracked vocabulary", pc(fit["filing_dates_paper_rows"]), fit["filing_dates_paper_rows"]["n"]),
            row("Filing dates, marks with a first-use claim within five years", pc(fit["filing_dates_same_rows"]), fit["filing_dates_same_rows"]["n"]),
            row("First-use dates, the same marks", pc(fit["first_use_dates"]), fit["first_use_dates"]["n"]),
            row("\\quad holding years of use before filing", H["all"]["holding_prior_use"], H["all"]["holding_prior_use"]["n"]),
            row("\\quad marks filed in their first year of use or before use", H["all"]["no_prior_use"], H["all"]["no_prior_use"]["n"])]
    rows.append("\\addlinespace \\multicolumn{6}{l}{\\emph{Holding years of use before filing, by subsample}} \\\\")
    for s, S in (("p1", "Registered 2002--2010"), ("p2", "Registered 2011--2018"), ("hA", "Applicants, half A"), ("hB", "Applicants, half B")):
        rows.append(row(f"\\quad {S}", H[s]["holding_prior_use"], H[s]["holding_prior_use"]["n"]))
    t = r"""\begin{table}[htbp]\centering\scriptsize\setlength{\tabcolsep}{4pt}
\caption{Entry order dated by filing and by first use}\label{tab:firstuse}
\begin{tabular}{@{}lrr@{\ }lr@{\ }l@{}}
\toprule
& Marks & \multicolumn{2}{c}{Arrival year} & \multicolumn{2}{c}{Two to five} \\
& & \multicolumn{2}{c}{or the next} & \multicolumn{2}{c}{years after} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\scriptsize Survival in points against marks entering six or more years after the vocabulary arrived,
as in Table~\mainref{tab:order} of the paper. By first use, a vocabulary arrives in the first year at least five marks claim first use of it, counting claims
made within five years of filing; the year of first use is the claimed first use in commerce, or anywhere when that is missing. Years of
use before filing are indicators for 0, 1, 2, 3 and 4--5 years, with an indicator for filing before use.\end{minipage}
\end{table}
"""
    (OUT / "tab_firstuse.tex").write_text(t, encoding="utf-8")


if __name__ == "__main__":
    growth()
    combo()
    episodes()
    excl()
    extra()
    firstuse()
    print("tables written")
