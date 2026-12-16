"""Tables for "When Does It Pay to Be Early?" from the stored estimates. Output: paper/split/B_early/tab_*.tex

Every estimate is the difference in five-year survival, in points, between the most leading and the most lagging marks of a
class and year, or between the most atypical and the most typical. Standard errors are two-way clustered by applicant and by class-year (or by
the group in which a condition varies) unless a table says otherwise.
"""
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
from fig_paperB_early import CONT, GROUPS, LABEL, class_rule, part  # noqa: E402

RES, OUT = REPO / "paper/results", REPO / "paper/split/B_early"


def f(b, d=2):
    return f"${0:.{d}f}$" if abs(b) < 0.5 * 10 ** -d else f"${b:+.{d}f}$"


def c(v, se="se_2way_cell", d=2):
    return f"{f(v['b'], d)} & ({v[se]:.{d}f})"


def n(x):
    return f"{int(x):,}"


def write(name, s):
    (OUT / f"{name}.tex").write_text(s.strip() + "\n", encoding="utf-8")
    print("wrote", name)


def main_table():
    m, x = part("all", "main"), part("all", "extra")

    def row(lab, d, a="atyp", z="lead"):
        co = d["coef"]
        return f"{lab} & {c(co[z])} & {c(co[a])} & {d['mean_y']:.1f} & {n(d['info']['n'])} \\\\"

    def fe(lab, d, mean=None):
        return (f"{lab} & {f(d['lead']['b'])} & ({d['lead']['se']:.2f}) & {f(d['atyp']['b'])} & ({d['atyp']['se']:.2f}) & "
                f"{'' if mean is None else f'{mean:.1f}'} & {n(d['n'])} \\\\")
    pc = m["pc_class_themes"]
    ka = "atyp_pc" if "atyp_pc" in pc["coef"] else "atyp"
    kz = "lead_pc" if "lead_pc" in pc["coef"] else "lead"
    R = [r"\multicolumn{7}{l}{\emph{A. All marks}} \\",
         row("No controls", m["no_controls"]), row("Controls (main estimate)", m["base"]),
         row("Controls and 21 conditions", m["factors"]), row("Within the same main theme", x["within_theme"]),
         r"\addlinespace \multicolumn{7}{l}{\emph{B. Which marks}} \\",
         row("One class claimed", m["single_class"]), row("Two or more classes claimed", m["multi_class"]),
         row("Applicant's first application", m["first_filings"]), row("Applicant's later applications", m["later_filings"]),
         row("Applicant's only application ever", m["one_application"]),
         row("Goods (classes 1--34)", m["goods_classes"]), row("Services (classes 35--45)", m["service_classes"]),
         row("US-domiciled applicants", m["us_domiciled"]),
         row("Without classes 9 and 35", x["without_9_35"]),
         r"\addlinespace \multicolumn{7}{l}{\emph{C. The same applicant compared with itself}} \\",
         row("Applicants with two or more marks", m["applicants_2plus"]),
         fe("\\quad with applicant fixed effects", {**m["applicant_fe_2plus"], "n": m["applicants_2plus"]["info"]["n"]}, m["applicants_2plus"]["mean_y"]),
         r"\addlinespace \multicolumn{7}{l}{\emph{D. Per-class themes (marks that claim one class)}} \\",
         row("Global themes, same marks", m["pc_common_themes"]), row("Per-class themes", pc, ka, kz),
         r"\addlinespace \multicolumn{7}{l}{\emph{E. Year ten (marks registered 2002--2013)}} \\",
         row("Renewed, of those that survived year five", m["renewal"]), row("Still registered after ten years, of all", m["kept_ten_years"])]
    write("tab_main", r"""
\begin{table}[htbp]\centering\small\setlength{\tabcolsep}{4.5pt}
\caption{Leading marks survive less often and atypical marks more often}\label{tab:main}
\begin{tabular}{@{}lr@{\ }lr@{\ }lrr@{}}
\toprule
& \multicolumn{2}{c}{Leading vs.\ lagging} & \multicolumn{2}{c}{Atypical vs.\ typical} & Survived & Marks \\
& \multicolumn{2}{c}{(points)} & \multicolumn{2}{c}{(points)} & (\%) & \\
\midrule
""" + "\n".join(R) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Linear probability models; the outcome in panels A--D is survival at the five-year proof. Leading vs.\ lagging: how much more or less often, in percentage points, the most
leading marks of a class and registration year survive than the most lagging. Atypical vs.\ typical: the same for the most atypical and
the most typical. A minus sign means that leading, or atypical, marks survive less often. All models have class $\times$ registration-year fixed effects. Controls: log description length, log of one plus the
applicant's earlier applications, and foreign-registration and Madrid bases. Standard errors in parentheses are clustered
by applicant and by class-year, and by applicant in the fixed-effects row. Survived: share of all marks in the row, or share renewed in panel E. Panel B fits a separate model
to each group, so its figures differ slightly from those of Figure~\ref{fig:leadcond}, where the groups share one model.
The 21 conditions are listed in Table~S2. Class 9 is electronics and software; class 35 is advertising, retail
and business services.\end{minipage}
\end{table}""")


def pace_order():
    P = {s: part(s, "pace")["with trend"]["slopes"] for s in ("all", "p1", "p2")}
    lab = [("calm", "Both slow"), ("technology leads", "Language changes fast, filings grow slowly"),
           ("market leads", "Filings grow fast, language changes slowly"), ("rough", "Both fast")]
    sh = part("all", "pace")["shares"]
    rows = "\n".join(f"{t} & {100 * sh[k]:.0f}\\% & " + " & ".join(c(P[s][k], "se_2way_cfy") for s in P) + r" \\" for k, t in lab)
    write("tab_pace", r"""
\begin{table}[htbp]\centering\small
\caption{Five-year survival of leading minus lagging marks, by the pace of the industry (points)}\label{tab:pace}
\begin{tabular}{@{}lrr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
Class in the filing year & Share & \multicolumn{2}{c}{All years} & \multicolumn{2}{c}{2002--10} & \multicolumn{2}{c}{2011--18} \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Share: of marks. Class-years are divided at
the medians of two measures: growth in the class's applications (the five years after the filing year against the five
before) and the change in the class's mix of themes between the same two windows. The model lets the
difference drift with the filing year. Standard errors clustered by applicant and by class and filing year.\end{minipage}
\end{table}""")
    O = part("all", "order")
    e, a = O["entry_order"], O["against_no_vocabulary"]["coef"]
    g, i, u = O["entry_order_gpt"], O["entry_order_invention"], O["entry_order_consumer"]
    N, S = O["n_levels"], O["surv_levels"]

    def r(lab, k, j):
        cells = " & ".join(c(o["coef"][k], "se_2way_ct") if k else r"\multicolumn{2}{c}{--}" for o in (e, g, i, u))
        return f"{lab} & {n(N[j])} & {S[j]:.1f} & {cells} \\\\"
    write("tab_order", r"""
\begin{table}[htbp]\centering\footnotesize
\caption{Entry order in 19 dated product vocabularies}\label{tab:order}
\begin{tabular}{@{}lrrr@{\ }lr@{\ }lr@{\ }lr@{\ }l@{}}
\toprule
& & & \multicolumn{8}{c}{Survival compared with later entrants (points)} \\
\cmidrule(l){4-11}
Filed & Marks & Survived (\%) & \multicolumn{2}{c}{All 19} & \multicolumn{2}{c}{Gen.\ purpose} & \multicolumn{2}{c}{Inventions} & \multicolumn{2}{c}{Consumer} \\
\midrule
""" + r("Arrival year or the next", "pioneer", 0) + "\n" + r("Two to five years after", "follower", 1) + "\n"
          + r("Six or more years after", None, 2) + "\n" + r"\addlinespace No tracked vocabulary" + f" & {n(O['n_none'])} & {O['surv_none']:.1f}"
          + r""" & & & & & & & & \\
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize A vocabulary arrives in a class in the first year at least five of
the class's applications use it. Differences are from linear probability models among marks that use a vocabulary, with
an indicator for each vocabulary, class $\times$ registration-year fixed effects and the controls of Table~\ref{tab:main};
""" + f"{n(e['info']['n'])} marks" + r""". Standard errors clustered by applicant and by class and vocabulary. General-purpose: internet,
mobile applications, cloud computing, social media, artificial intelligence and blockchain. Inventions: 3D printing, drones,
virtual and augmented reality, electric vehicles, gene therapy and nanotechnology. Consumer: e-cigarettes, energy drinks, kombucha, cold brew,
plant-based milk, hard seltzer and CBD.\end{minipage}
\end{table}""")


def stages():
    s = json.loads((RES / "paperB_app_stages.json").read_text())
    L = [("registered", "Registered, of applications"), ("proof", "Survived the five-year proof, of registered"),
         ("renewed", "Renewed at year ten, of those that survived"), ("offering", "Filed a private-offering notice, of registered"),
         ("listed", "Listed on an exchange, of those that filed a notice")]
    R = "\n".join(f"{t} & {c(s[k]['all']['coef']['lead'])} & {c(s[k]['all']['coef']['atyp'])} & {s[k]['all']['mean_y']:.1f} & {n(s[k]['all']['info']['n'])} \\\\" for k, t in L)
    write("tab_stages", r"""
\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.3pt}
\caption{From application to listing: applicants' first applications}\label{tab:stages}
\begin{tabular}{@{}lr@{\ }lr@{\ }lrr@{}}
\toprule
Outcome & \multicolumn{2}{c}{Leading vs.\ lagging} & \multicolumn{2}{c}{Atypical vs.\ typical} & Mean (\%) & Applicants \\
\midrule
""" + R + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize How much more or less likely each outcome is for the most leading than for the most lagging applications of a class and filing year, and for the most
atypical than for the most typical, in points. One application per applicant, the first that could be scored; class $\times$ filing-year fixed effects and log description length. Standard
errors clustered by class and filing year. Applications of 1995--2018; registrations of 2002--2018 for the
five-year proof and of 2002--2013 for renewal; applications of 2009--2018 for private-offering notices (SEC Form D) and
listings (Form 8-A), matched on the applicant's name.\end{minipage}
\end{table}""")


def cms():
    r = json.loads((RES / "paperB_app_cms.json").read_text())
    M, P = r["cms"]["main"], {(p["id"], p["model"]): p for p in r["predictions"]}

    def line(lab, hi, lo, se, sign, p):
        return f"{lab} & {f(hi, 1)} & {f(lo, 1)} & {f(hi - lo, 1)} & ({se:.1f}) & {sign} & {'' if p is None else f'{p:.2f}'} \\\\"

    def simple(lab, m, z, e, pid):
        co = M[m]["coef"]
        b, d = co[e]["b"], co[f"{z}:{e}"]
        return line(lab, b + d["b"], b - d["b"], 2 * d["se_class"], "$+$", P[pid, m]["p_wcr"])
    A = [simple("Patents effective", "one_pat", "z_main_pat", "atyp", "a")]
    L = [simple("Patents effective", "one_pat", "z_main_pat", "lead", "b1"), simple("Lead time effective", "one_lt", "z_main_lt", "lead", "b2")]
    K = []
    for z, a in (("cs", "Complementary sales and service effective"), ("cmf", "Complementary manufacturing effective")):
        K.append(r"\addlinespace " + a + r" \\")
        for e, t in (("e_reg", "earlier registration"), ("e_035", "earlier retail registration")):
            m = f"three_{z}_{e}"
            co, lc = M[m]["coef"], M[m]["lincomb"]["lead_x_ca_established"]
            b, d, b1 = co["lead"]["b"], co[f"z_main_{z}:lead"]["b"], co["lead"]["b"] + co[f"{e}:lead"]["b"]
            x = co[f"z_main_{z}:{e}:lead"]
            K += [line(f"\\quad applicants with no {t}", b + d, b - d, 2 * co[f"z_main_{z}:lead"]["se_class"], "$-$", P["c2", m]["p_wcr"]),
                  line(f"\\quad applicants with an {t}", b1 + lc["b"], b1 - lc["b"], 2 * lc["se_class"], "", None),
                  f"\\quad\\quad the second group minus the first & & & {f(2 * x['b'], 1)} & ({2 * x['se_class']:.1f}) & $+$ & {P['c1', m]['p_wcr']:.2f} \\\\"]
    sm = r["cms"]["samples"]["main"]
    write("tab_cms", r"""
\begin{table}[htbp]\centering\small
\caption{Difference in five-year survival in industries where protection is more and less effective, goods classes}\label{tab:cms}
\begin{tabular}{@{}>{\raggedright\arraybackslash}p{7.4cm}rrr@{\ }lcr@{}}
\toprule
& \multicolumn{2}{c}{Industries where it is} & \multicolumn{2}{c}{More minus} & & \\
Survey measure & more & less & \multicolumn{2}{c}{less (SE)} & Predicted & $p$ \\
\midrule
\multicolumn{7}{@{}l}{\emph{Atypical compared with typical marks (points)}} \\
""" + "\n".join(A) + r"""
\addlinespace\multicolumn{7}{@{}l}{\emph{Leading compared with lagging marks (points)}} \\
""" + "\n".join(L + K) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize The first two columns show how much more or less often leading marks survive than lagging ones (in the first row, atypical
than typical ones) in classes one standard deviation above and below the mean on the survey measure, across """ + f"{sm['classes']} goods classes ({n(sm['rows'])} marks)" + r""". Survey measures are the mean
percentage of product innovations for which a mechanism is effective \citep[Table 1]{cohen2000protecting}, mapped from industries to classes.
Predicted: the sign expected for the column ``more minus less''. Standard errors clustered by class; $p$ from a wild cluster
bootstrap (999 draws). Differences are computed before rounding.\end{minipage}
\end{table}""")


DEF = {
    "debut": "No application by this applicant on an earlier day.", "established": "Twenty-five or more applications on earlier days.",
    "patents": "The applicant, matched by name, had been granted a US patent by the filing year (PatentsView).",
    "itu": "Filed on an intent to use the mark rather than on use in commerce.", "foreign": "Applicant domiciled outside the US and China.",
    "china": "Applicant domiciled in China.", "site": "Description names a store, restaurant, hotel, clinic, salon, gym or similar place.",
    "contract": "Description names a subscription, membership, account, insurance, banking or leasing.",
    "platform": "Description names a platform, marketplace, social network, online community or peer-to-peer service.",
    "gpt": "Internet, mobile-application, cloud, social-media, artificial-intelligence or blockchain vocabulary.",
    "invention": "3D-printing, drone, virtual-reality, electric-vehicle, gene-therapy or nanotechnology vocabulary.",
    "consumer": "E-cigarette, energy-drink, kombucha, cold-brew, plant-milk, hard-seltzer or CBD vocabulary.",
    "imported": "Main theme held under 1\\% of the class's language in the five earlier years and at least 5\\% of another class's.",
    "volatility": "Year-to-year variability of the main theme's share of the class, within five years of filing.",
    "new_demand": "Share of the theme's applications in the class over the next five years that are applicants' first.",
    "colocation": "How close together the US applicants of the same class, theme and two-year period are, net of all applicants in the class.",
    "tech_pace": "Change in the class's mix of themes between the five years before and after the filing year.",
    "mkt_pace": "Growth in the class's applications, the five years after the filing year against the five before.",
    "trend": "Filing year; one standard deviation is about five years.", "boom": "Filed in 1998--2000 or 2005--2007.",
    "bust": "Filed in 2001--2002 or 2008--2009."}


def conditions():
    s = json.loads((RES / "paperB_early_screen.json").read_text())
    R, M = s["rows"], s["means"]
    rows = []
    for g, ks in GROUPS:
        rows.append(r"\addlinespace\multicolumn{3}{@{}l}{\emph{" + g + r"}} \\")
        for k in ks:
            sh = r"$\pm$SD" if k in CONT else f"{100 * M[k]:.1f}\\%"
            rows.append(f"{LABEL[k]} & {sh} & {DEF[k]} \\\\")
    write("tab_defs", r"""
\begin{table}[htbp]\centering\small
\caption{The 21 conditions}\label{tab:defs}
\begin{tabular}{@{}lr>{\raggedright\arraybackslash}p{9.0cm}@{}}
\toprule
Condition & Share & Definition \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Share of the 3,104,534 marks that meet the condition. $\pm$SD: a continuous
measure; the comparisons use marks one standard deviation above and below the mean. Word lists are in Section~\ref{sec:vocab}.\end{minipage}
\end{table}""")
    S = json.loads((RES / "paperB_early_splits.json").read_text())
    star = lambda v, k=1: "--" if v is None else f(k * v["b"], 1) + ("$^{*}$" if v["p"] < 0.05 else "")  # noqa: E731
    hp = lambda x: "$<$0.001" if x < 0.001 else f"{x:.3f}"  # noqa: E731
    lab_ = lambda k: LABEL[k] + (r" ($\pm$SD)" if k in CONT else "")  # noqa: E731
    head = lambda g, w: r"\addlinespace\multicolumn{" + str(w) + r"}{@{}l}{\emph{" + g + r"}} \\"  # noqa: E731

    rows = []
    for g, ks in GROUPS:
        rows.append(head(g, 9))
        for k in ks:
            r, u = R[k], 2 if k in CONT else 1
            rows.append(f"{lab_(k)} & {f(u * r['b'], 1)} & ({u * r['se']:.1f}) & {hp(r['holm'])} & " + " & ".join(star(r[q], u) for q in ("p1", "p2", "hA", "hB"))
                        + f" & {'yes' if r['holds'] else ''} \\\\")
    write("tab_fmain", r"""
\begin{table}[htbp]\centering\footnotesize
\caption{Difference in five-year survival between marks that meet each condition and marks that do not}\label{tab:fmain}
\begin{tabular}{@{}lr@{\ }lrrrrrl@{}}
\toprule
& \multicolumn{2}{c}{All marks} & Holm & \multicolumn{2}{c}{Registered} & \multicolumn{2}{c}{Applicants} & \\
Condition & \multicolumn{2}{c}{points (SE)} & $p$ & 2002--10 & 2011--18 & half A & half B & Reliable \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize One model with all conditions, each entered alone and multiplied by
lead and by atypicality, class $\times$ registration-year fixed effects and the controls. $\pm$SD: marks one standard deviation above the mean against marks one standard deviation below.
Standard errors clustered by applicant and by the group in which the condition varies. Holm $p$: adjusted over the 21 conditions. $^{*}$: $p<0.05$ in that subsample, unadjusted. Reliable: Holm $p<0.05$ for all marks,
and the same sign with $p<0.05$ in both periods and both random halves of applicants.\end{minipage}
\end{table}""")

    for e, hi, lo, lab in (("lead", "leading", "lagging", "tab:flead"), ("atyp", "atypical", "typical", "tab:fatyp")):
        rows = []
        for g, ks in GROUPS:
            rows.append(head(g, 12))
            for k in ks:
                a = S["all"][k][e]
                q = lambda t: "--" if k not in S[t] else f(S[t][k][e]["diff"][0], 1) + ("$^{*}$" if S[t][k][e]["p"] < 0.05 else "")  # noqa: E731,B023
                rows.append(f"{lab_(k)} & {f(a['with'][0], 1)} & ({a['with'][1]:.1f}) & {f(a['without'][0], 1)} & ({a['without'][1]:.1f}) & {f(a['diff'][0], 1)} & ({a['diff'][1]:.1f}) & {hp(a['holm'])} & "
                            + " & ".join(q(t) for t in ("p1", "p2", "hA", "hB")) + r" \\")
                if a["holds"]:
                    rows[-1] = rows[-1].replace(lab_(k), r"\textbf{" + lab_(k) + "}", 1)
        write("tab_f" + e, r"""
\begin{table}[htbp]\centering\footnotesize\setlength{\tabcolsep}{3.3pt}
\caption{How much more or less often """ + hi + " marks survive than " + lo + r""" marks, with and without each condition (points)}\label{""" + lab + r"""}
\begin{tabular}{@{}lr@{\ }lr@{\ }lr@{\ }lrrrrr@{}}
\toprule
& & & & & \multicolumn{7}{c}{Difference: with minus without} \\
\cmidrule(l){6-12}
& \multicolumn{2}{c}{Condition} & \multicolumn{2}{c}{Condition} & \multicolumn{2}{c}{All} & Holm & \multicolumn{2}{c}{Registered} & \multicolumn{2}{c}{Applicants} \\
Condition & \multicolumn{2}{c}{holds} & \multicolumn{2}{c}{does not} & \multicolumn{2}{c}{marks} & $p$ & 2002--10 & 2011--18 & half A & half B \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize One model for each condition, with the condition, its products with lead and atypicality, class $\times$ registration-year fixed effects and the
controls. $\pm$SD: the two groups are marks one standard deviation above and below the mean. Standard errors in parentheses, clustered by applicant and by the group in which the condition varies. Differences are computed before rounding. Holm $p$: adjusted over the
42 differences in this table and the one for """ + ("atypical" if e == "lead" else "leading") + r""" marks. $^{*}$: $p<0.05$ in that subsample, unadjusted. """
              + ("No difference is reliable: none has Holm $p<0.05$ for all marks" if e == "lead" else "Bold: the difference is reliable, with Holm $p<0.05$ for all marks")
              + r""" and the same sign with $p<0.05$ in both periods and both random halves of applicants.\end{minipage}
\end{table}""")

    rows = []
    for g, ks in GROUPS:
        rows.append(head(g, 9))
        for k in ks:
            u, t = 2 if k in CONT else 1, []
            for e in ("lead", "atyp"):
                r = R[f"{k}:{e}"]
                t.append(f"{f(u * r['b'], 1)} & ({u * r['se']:.1f}) & {hp(r['holm'])} & {'yes' if r['holds'] else ''}")
            rows.append(f"{lab_(k)} & " + " & ".join(t) + r" \\")
    write("tab_fjoint", r"""
\begin{table}[htbp]\centering\footnotesize
\caption{The differences of Tables~\ref{tab:flead} and~\ref{tab:fatyp} with all 21 conditions in one model (points)}\label{tab:fjoint}
\begin{tabular}{@{}lr@{\ }lrlr@{\ }lrl@{}}
\toprule
& \multicolumn{4}{c}{Leading vs.\ lagging marks} & \multicolumn{4}{c}{Atypical vs.\ typical marks} \\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
& \multicolumn{2}{c}{With minus} & Holm & & \multicolumn{2}{c}{With minus} & Holm & \\
Condition & \multicolumn{2}{c}{without (SE)} & $p$ & Reliable & \multicolumn{2}{c}{without (SE)} & $p$ & Reliable \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Each entry is the last difference of Tables~\ref{tab:flead} and~\ref{tab:fatyp}, with minus without the condition, holding the other 20 conditions and their products with lead and
atypicality constant. $\pm$SD: one standard deviation above the mean against one below. Holm $p$: adjusted over the 42 differences in the table. Reliable: Holm $p<0.05$ for all marks, and the same sign with $p<0.05$ in both periods and both random
halves of applicants.\end{minipage}
\end{table}""")


def classes():
    from class_profiles import NAMES
    C = class_rule()
    rows = []
    for k, r in C.items():
        v = lambda e, s: f"{f(r[e][s][0], 1)} ({r[e][s][1]:.1f})"  # noqa: E731
        rn = lambda e: "--" if r["renew"] is None else f"{f(r['renew'][e][0], 1)} ({r['renew'][e][1]:.1f})"  # noqa: E731
        b = lambda e: r"$\dagger$" if r[e + "_holds"] else ""  # noqa: E731
        rows.append(f"{int(k)} & {NAMES.get(int(k), '').replace('&', chr(92) + '&')} & {r['n'] / 1000:.0f} & {v('lead', 'all')}{b('lead')} & {v('lead', 'p1')} & {v('lead', 'p2')} & {rn('lead')} & "
                    f"{v('atyp', 'all')}{b('atyp')} & {v('atyp', 'p1')} & {v('atyp', 'p2')} \\\\")
    write("tab_classes", r"""
\begin{landscape}
\begin{footnotesize}
\begin{longtable}{@{}rlrrrrrrrr@{}}
\caption{Difference in five-year survival in each Nice class (points, standard errors in parentheses)}\label{tab:classes}\\
\toprule
& & Marks & \multicolumn{4}{c}{Leading vs.\ lagging marks} & \multicolumn{3}{c}{Atypical vs.\ typical marks} \\
\cmidrule(lr){4-7}\cmidrule(l){8-10}
& Class & (000) & All & 2002--10 & 2011--18 & Year ten & All & 2002--10 & 2011--18 \\
\midrule\endfirsthead
\toprule
& & Marks & \multicolumn{4}{c}{Leading vs.\ lagging marks} & \multicolumn{3}{c}{Atypical vs.\ typical marks} \\
\cmidrule(lr){4-7}\cmidrule(l){8-10}
& Class & (000) & All & 2002--10 & 2011--18 & Year ten & All & 2002--10 & 2011--18 \\
\midrule\endhead
\bottomrule\endfoot
\bottomrule\endlastfoot
""" + "\n".join(rows) + r"""
\end{longtable}
\noindent Each class estimated alone with registration-year fixed effects and the controls. Standard errors clustered
by applicant and by registration year. Year ten: the difference in renewal, among marks registered in 2002--2013 that survived the five-year proof. $\dagger$: $p<0.05$ with the same sign in the full sample, in both
periods and in both random halves of applicants, using Student's $t$ with one fewer degree of freedom than registration years.
\end{footnotesize}
\end{landscape}""")


def years():
    Y = part("all", "years")["year"]
    m = {e: Y[e] for e in sorted(Y, key=int)}
    rows = "\n".join(f"{y} & {c(d['coef']['lead'])} & {c(d['coef']['atyp'])} & {d['mean_y']:.1f} & {n(d['info']['n'])} \\\\" for y, d in m.items())
    write("tab_years", r"""
\begin{table}[htbp]\centering\small
\caption{Difference in five-year survival by registration year}\label{tab:years}
\begin{tabular}{@{}lr@{\ }lr@{\ }lrr@{}}
\toprule
Registered & \multicolumn{2}{c}{Leading vs.\ lagging} & \multicolumn{2}{c}{Atypical vs.\ typical} & Survived (\%) & Marks \\
\midrule
""" + rows + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Points. Class fixed effects and the controls; standard errors
clustered by applicant and by class.\end{minipage}
\end{table}""")


def owners():
    r = json.loads((RES / "paperB_owner_vs_applicant.json").read_text())
    R = []
    for k, t in (("applicant", "Applicant as filed"), ("current_owner", "Current owner")):
        q = r[k]
        R.append(r"\multicolumn{6}{@{}l}{\emph{" + t + f", {n(q['clusters'])} in all" + r"}} \\")
        R.append(f"All marks & {c(q['base']['lead'])} & {c(q['base']['atyp'])} & {n(q['n'])} \\\\")
        for j, l in (("first", "First applications"), ("later", "Later applications")):
            R.append(f"{l} & {c(q[j]['coef']['lead'])} & {c(q[j]['coef']['atyp'])} & {n(q[j]['n'])} \\\\")
    write("tab_owners", r"""
\begin{table}[htbp]\centering\small
\caption{Difference in five-year survival with the applicant and with the current owner}\label{tab:owners}
\begin{tabular}{@{}lr@{\ }lr@{\ }lr@{}}
\toprule
& \multicolumn{2}{c}{Leading vs.\ lagging} & \multicolumn{2}{c}{Atypical vs.\ typical} & Marks \\
\midrule
""" + "\n".join(R) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize Points. Same marks, scores and model in both panels. The count of earlier filings, the definition
of a first application and the clusters follow the applicant or the current owner. Standard errors clustered by that party and by class-year.\end{minipage}
\end{table}""")


def cms_variants():
    r = json.loads((RES / "paperB_app_cms.json").read_text())
    lab = {"a": ("Patents effective", "Atypical"), "b1": ("Patents effective", "Leading"), "b2": ("Lead time effective", "Leading")}
    V = ["drop009", "hw009", "droplow", "primary", "process"]
    R = []
    for p in r["predictions"]:
        if p["id"] in lab:
            t = lab[p["id"]]
            R.append(f"{t[0]} & {t[1]} & {f(2 * p['b'])} & " + " & ".join(f(2 * p["sensitivity"][v]["b"]) for v in V) + r" \\")
            R.append(f"\\quad bootstrap $p$ & & {p['p_wcr']:.2f} & " + " & ".join(f"{p['sensitivity'][v]['p_wcr']:.2f}" for v in V) + r" \\")
    S = r["cms"]["samples"]
    R.append(r"\midrule Marks (000) & & " + " & ".join(f"{S[v]['rows'] / 1000:,.0f}" for v in ["main"] + V) + r" \\")
    R.append("Classes & & " + " & ".join(str(S[v]["classes"]) for v in ["main"] + V) + r" \\")
    write("tab_cmsvar", r"""
\begin{table}[htbp]\centering\small
\caption{Industry protection: the comparison of Table 5 under other mappings}\label{tab:cmsvar}
\begin{tabular}{@{}llrrrrrr@{}}
\toprule
& & & Without & Class 9, & Confident & Largest & Process \\
Survey measure & Marks & Main & class 9 & hardware & mappings & industry & innov. \\
\midrule
""" + "\n".join(R) + r"""
\bottomrule
\end{tabular}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize How much better leading marks fare against lagging ones (or atypical against typical ones) in goods classes one standard deviation above the mean on the survey measure than in classes one standard deviation below it, in points. Class 9,
hardware: only marks that mostly describe electronic or scientific apparatus. Confident mappings: the eight classes with the least certain mapping dropped. Largest industry: each class takes
the value of its largest industry. Process innov.: the survey's values for process innovations.\end{minipage}
\end{table}""")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    main_table(); pace_order(); stages(); cms(); conditions(); classes(); years(); owners(); cms_variants()
