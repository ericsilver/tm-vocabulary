"""Verify the references used in the October 2026 review of Paper B.

Each reference (first author, year, title) is matched against Crossref
(query.bibliographic, best of five by title similarity); a match is VERIFIED
when the title similarity is at least 0.85, the first author's surname appears
among the authors and the year is within one of the stated year (online-first
versus issue year). Abstracts for verified DOIs come from OpenAlex in batches
of up to 40 DOIs per request (anonymous budget is small). Books and working
papers that Crossref does not index are left UNVERIFIED unless matched.

Output: paper/results/review_refs.json, paper/results/review_refs.md
"""
from __future__ import annotations

import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "paper" / "results"
UA = {"User-Agent": "tm-vocabulary-review/0.1 (research script)"}

# (key, first-author surname, year, title)
REFS = [
    # text-based novelty and product-market position
    ("guzman2023founding", "Guzman", 2023, "Measuring founding strategy"),
    ("hoberg2016tnic", "Hoberg", 2016, "Text-based network industries and endogenous product differentiation"),
    ("hoberg2010synergies", "Hoberg", 2010, "Product market synergies and competition in mergers and acquisitions: a text-based analysis"),
    ("hoberg2014threats", "Hoberg", 2014, "Product market threats, payouts, and financial flexibility"),
    ("kelly2021measuring", "Kelly", 2021, "Measuring technological innovation over the long run"),
    ("arts2018text", "Arts", 2018, "Text matching to measure patent similarity"),
    ("kaplan2015double", "Kaplan", 2015, "The double-edged sword of recombination in breakthrough innovation"),
    ("semadeni2006minding", "Semadeni", 2006, "Minding your distance: how management consulting firms use service marks to position competitively"),
    ("fleming2001recombinant", "Fleming", 2001, "Recombinant uncertainty in technological search"),
    ("wang2017bias", "Wang", 2017, "Bias against novelty in science: a cautionary tale for users of bibliometric indicators"),
    ("funk2017dynamic", "Funk", 2017, "A dynamic network measure of technological change"),
    ("park2023papers", "Park", 2023, "Papers and patents are becoming less disruptive over time"),
    ("uzzi2013atypical", "Uzzi", 2013, "Atypical combinations and scientific impact"),
    # categories, distinctiveness, ecology
    ("zuckerman1999categorical", "Zuckerman", 1999, "The categorical imperative: securities analysts and the illegitimacy discount"),
    ("hsu2009multiple", "Hsu", 2009, "Multiple category memberships in markets: an integrative theory and two empirical tests"),
    ("deephouse1999different", "Deephouse", 1999, "To be different, or to be the same? It's a question (and theory) of strategic balance"),
    ("zhao2017optimal", "Zhao", 2017, "Optimal distinctiveness: broadening the interface between institutional theory and strategic management"),
    ("barlow2019optimal", "Barlow", 2019, "Optimal distinctiveness, strategic categorization, and product market entry on the Google Play app platform"),
    ("haans2019value", "Haans", 2019, "What's the value of being different when everyone is? The effects of distinctiveness on performance in homogeneous versus heterogeneous categories"),
    ("taeuscher2021gaining", "Taeuscher", 2021, "Gaining legitimacy by being different: optimal distinctiveness in crowdfunding platforms"),
    ("aldrich1994fools", "Aldrich", 1994, "Fools rush in? The institutional context of industry creation"),
    ("carroll1989density", "Carroll", 1989, "Density delay in the evolution of organizational populations: a model and five empirical tests"),
    ("freeman1983liability", "Freeman", 1983, "The liability of newness: age dependence in organizational death rates"),
    ("carroll2000microbrewery", "Carroll", 2000, "Why the microbrewery movement? Organizational dynamics of resource partitioning in the U.S. brewing industry"),
    ("hannan1977population", "Hannan", 1977, "The population ecology of organizations"),
    ("ruef2000emergence", "Ruef", 2000, "The emergence of organizational forms: a community ecology approach"),
    ("navis2010categories", "Navis", 2010, "How new market categories emerge: temporal dynamics of legitimacy, identity, and entrepreneurship in satellite radio, 1990-2005"),
    ("kennedy2008counted", "Kennedy", 2008, "Getting counted: markets, media, and reality"),
    ("kennedy2010currency", "Kennedy", 2010, "Category currency: the changing value of conformity as a function of ongoing meaning construction"),
    ("suarez2015perfect", "Suarez", 2015, "Perfect timing? Dominant category, dominant design, and the window of opportunity for firm entry"),
    ("grodal2015coevolution", "Grodal", 2015, "The coevolution of technologies and categories during industry emergence"),
    ("durand2013stretching", "Durand", 2013, "Category stretching: reorienting research on categories in strategy, entrepreneurship, and organization theory"),
    # entry timing, life cycle, complementary assets
    ("suarez1995dominant", "Suarez", 1995, "Dominant designs and the survival of firms"),
    ("christensen1998strategies", "Christensen", 1998, "Strategies for survival in fast-changing industries"),
    ("agarwal1996evolution", "Agarwal", 1996, "The evolution of markets and entry, exit and survival of firms"),
    ("agarwal2002conditioning", "Agarwal", 2002, "The conditioning effect of time on firm survival: an industry life cycle approach"),
    ("min2006pioneer", "Min", 2006, "Market pioneer and early follower survival risks: a contingency analysis of really new versus incrementally new product-markets"),
    ("srinivasan2004first", "Srinivasan", 2004, "First in, first out? The effects of network externalities on pioneer survival"),
    ("boulding2003sustainable", "Boulding", 2003, "Sustainable pioneering advantage? Profit implications of market entry order"),
    ("robinson2002first", "Robinson", 2002, "Is the first to market the first to fail? Empirical evidence for industrial goods businesses"),
    ("vanderwerf1997meta", "VanderWerf", 1997, "Meta-analysis of the impact of research methods on findings of first-mover advantage"),
    ("kalyanaram1995order", "Kalyanaram", 1995, "Order of market entry: established empirical generalizations, emerging empirical generalizations, and future research"),
    ("schilling2002technology", "Schilling", 2002, "Technology success and failure in winner-take-all markets: the impact of learning orientation, timing, and network externalities"),
    ("klepper2000dominance", "Klepper", 2000, "Dominance by birthright: entry of prior radio producers and competitive ramifications in the U.S. television receiver industry"),
    ("klepper1996entry", "Klepper", 1996, "Entry, exit, growth, and innovation over the product life cycle"),
    ("carroll1996fates", "Carroll", 1996, "The fates of de novo and de alio producers in the American automobile industry 1885-1981"),
    ("mitchell1991dual", "Mitchell", 1991, "Dual clocks: entry order influences on incumbent and newcomer market share and survival when specialized assets retain their value"),
    ("tripsas1997unraveling", "Tripsas", 1997, "Unraveling the process of creative destruction: complementary assets and incumbent survival in the typesetter industry"),
    ("gans2003product", "Gans", 2003, "The product market and the market for ideas: commercialization strategies for technology entrepreneurs"),
    ("gans2002startup", "Gans", 2002, "When does start-up innovation spur the gale of creative destruction?"),
    ("cohen2000protecting", "Cohen", 2000, "Protecting their intellectual assets: appropriability conditions and why U.S. manufacturing firms patent (or not)"),
    ("geroski1995entry", "Geroski", 1995, "What do we know about entry?"),
    ("geroski2010founding", "Geroski", 2010, "Founding conditions and the survival of new firms"),
    ("audretsch1995hazard", "Audretsch", 1995, "New firm survival: new results using a hazard function"),
    ("dunne1988patterns", "Dunne", 1988, "Patterns of firm entry and exit in U.S. manufacturing industries"),
    ("denrell2003vicarious", "Denrell", 2003, "Vicarious learning, undersampling of failure, and the myths of management"),
    ("zhu2012platform", "Zhu", 2012, "Entry into platform-based markets"),
    ("farremensa2020patent", "Farre-Mensa", 2020, "What is a patent worth? Evidence from the U.S. patent lottery"),
    ("nanda2013cycles", "Nanda", 2013, "Investment cycles and startup innovation"),
    ("goldfarb2007dotcom", "Goldfarb", 2007, "Was there too little entry during the Dot Com Era?"),
    ("argente2024lifecycle", "Argente", 2024, "The life cycle of products: evidence and implications"),
    ("schmalensee1982pioneering", "Schmalensee", 1982, "Product differentiation advantages of pioneering brands"),
    ("katz1985network", "Katz", 1985, "Network externalities, competition, and compatibility"),
    # startup quality, innovativeness, trademarks
    ("guzman2015silicon", "Guzman", 2015, "Where is Silicon Valley?"),
    ("guzman2020state", "Guzman", 2020, "The state of American entrepreneurship: new estimates of the quantity and quality of entrepreneurship for 32 US states, 1988-2014"),
    ("hurst2011small", "Hurst", 2011, "What do small businesses do?"),
    ("schoar2010divide", "Schoar", 2010, "The divide between subsistence and transformational entrepreneurship"),
    ("koellinger2008innovative", "Koellinger", 2008, "Why are some entrepreneurs more innovative than others?"),
    ("hyytinen2015innovativeness", "Hyytinen", 2015, "Does innovativeness reduce startup survival rates?"),
    ("cefis2006survivor", "Cefis", 2006, "Survivor: the role of innovation in firms' survival"),
    ("helmers2010innovation", "Helmers", 2010, "Innovation and the survival of new firms in the UK"),
    ("buddelmeyer2010innovation", "Buddelmeyer", 2010, "Innovation and the determinants of company survival"),
    ("mendonca2004trademarks", "Mendonca", 2004, "Trademarks as an indicator of innovation and industrial change"),
    ("millot2009trademarks", "Millot", 2009, "Trademarks as an indicator of product and marketing innovations"),
    ("flikkema2014trademark", "Flikkema", 2014, "Are trademark counts a valid indicator of innovation? Results of an in-depth study of new Benelux trademarks filed by SMEs"),
    ("castaldi2020why", "Castaldi", 2020, "Why and when do firms trademark? Bridging perspectives from industrial organisation, innovation and entrepreneurship"),
    ("graham2013casefiles", "Graham", 2013, "The USPTO trademark case files dataset: descriptions, lessons, and insights"),
    ("schautschick2016empirical", "Schautschick", 2016, "Empirical studies of trade marks - the existing economic literature"),
    ("dinlersoz2021anatomy", "Dinlersoz", 2021, "An anatomy of U.S. firms seeking trademark registration"),
    ("vongraevenitz2022distance", "von Graevenitz", 2022, "Distance (still) hampers diffusion of innovations"),
    ("block2014trademarks", "Block", 2014, "Trademarks and venture capital valuation"),
    ("dahlqvist2012market", "Dahlqvist", 2012, "Measuring the market newness of new ventures"),
    ("samuelsson2009venture", "Samuelsson", 2009, "Does venture opportunity variation matter? Investigating systematic process differences between innovative and imitative new ventures"),
    ("heath2020strategic", "Heath", 2020, "The strategic effects of trademark protection"),
    # business plans and evaluation
    ("delmar2003planning", "Delmar", 2003, "Does business planning facilitate the development of new ventures?"),
    ("brinckmann2010plan", "Brinckmann", 2010, "Should entrepreneurs plan or just storm the castle? A meta-analysis on contextual factors impacting the business planning-performance relationship in small firms"),
    ("honig2004institutional", "Honig", 2004, "Institutional forces and the written business plan"),
    ("kirsch2009form", "Kirsch", 2009, "Form or substance: the role of business plans in venture capital decision making"),
    ("kaplan2009jockey", "Kaplan", 2009, "Should investors bet on the jockey or the horse? Evidence from the evolution of firms from early business plans to public companies"),
    ("astebro2006heuristics", "Astebro", 2006, "The effectiveness of simple decision heuristics: forecasting commercial success for early-stage ventures"),
    ("scott2020uncertainty", "Scott", 2020, "Entrepreneurial uncertainty and expert evaluation: an empirical analysis"),
    ("mckenzie2019predicting", "McKenzie", 2019, "Predicting entrepreneurial success is hard: evidence from a business plan competition in Nigeria"),
    ("gompers2020vc", "Gompers", 2020, "How do venture capitalists make decisions?"),
    ("csaszar2024ai", "Csaszar", 2024, "Artificial intelligence and strategic decision-making: evidence from entrepreneurs and investors"),
    ("doshi2025genai", "Doshi", 2025, "Generative artificial intelligence and evaluating strategic decisions"),
    ("kirtley2023pivot", "Kirtley", 2023, "What is a pivot? Explaining when and how entrepreneurial firms decide to make strategic change and pivot"),
    ("gans2019foundations", "Gans", 2019, "Foundations of entrepreneurial strategy"),
    ("cooper2001rose", "Cooper", 2001, "A rose.com by any other name"),
    ("abrahamson1991fads", "Abrahamson", 1991, "Managerial fads and fashions: the diffusion and rejection of innovations"),
    ("gompers2008cycles", "Gompers", 2008, "Venture capital investment cycles: the impact of public markets"),
    ("ewens2018experimentation", "Ewens", 2018, "Cost of experimentation and the evolution of venture capital"),
    ("decker2014role", "Decker", 2014, "The role of entrepreneurship in US job creation and economic dynamism"),
    ("bayard2018early", "Bayard", 2018, "Early-stage business formation: an analysis of applications for employer identification numbers"),
    ("dinlersoz2021tale", "Dinlersoz", 2021, "Business formation: a tale of two recessions"),
    ("karahan2024demographic", "Karahan", 2024, "Demographic origins of the startup deficit"),
    ("akcigit2023dynamism", "Akcigit", 2023, "What happened to US business dynamism?"),
    # geography
    ("sorenson2000social", "Sorenson", 2000, "The social structure of entrepreneurial activity: geographic concentration of footwear production in the United States, 1940-1989"),
    ("stuart2003geography", "Stuart", 2003, "The geography of opportunity: spatial heterogeneity in founding rates and the performance of biotechnology firms"),
    ("shaver2000agglomeration", "Shaver", 2000, "Agglomeration economies, firm heterogeneity, and foreign direct investment in the United States"),
    ("delgado2010clusters", "Delgado", 2010, "Clusters and entrepreneurship"),
    ("delgado2014convergence", "Delgado", 2014, "Clusters, convergence, and economic performance"),
    ("folta2006cluster", "Folta", 2006, "Geographic cluster size and firm performance"),
    ("wennberg2010clusters", "Wennberg", 2010, "The effect of clusters on the survival and performance of new firms"),
    ("dahl2012home", "Dahl", 2012, "Home sweet home: entrepreneurs' location choices and the performance of their ventures"),
    ("guzman2024gowest", "Guzman", 2024, "Go west young firm: agglomeration and embeddedness in startup migrations to Silicon Valley"),
    ("conti2023israeli", "Conti", 2023, "What is the US comparative advantage in entrepreneurship? Evidence from Israeli migration to the United States"),
    ("stam2007butterflies", "Stam", 2007, "Why butterflies don't leave: locational behavior of entrepreneurial firms"),
    ("strausskahn2009headquarters", "Strauss-Kahn", 2009, "Why and where do headquarters move?"),
    ("chen2010buylocal", "Chen", 2010, "Buy local? The geography of venture capital"),
    ("sorenson2001syndication", "Sorenson", 2001, "Syndication networks and the spatial distribution of venture capital investments"),
    ("rosenthal2003geography", "Rosenthal", 2003, "Geography, industrial organization, and agglomeration"),
    ("arzaghi2008madison", "Arzaghi", 2008, "Networking off Madison Avenue"),
    ("combes2012productivity", "Combes", 2012, "The productivity advantages of large cities: distinguishing agglomeration from firm selection"),
    ("glaeser2009local", "Glaeser", 2009, "Local industrial conditions and entrepreneurship: how much of the spatial distribution can we explain?"),
    ("kerr2020tech", "Kerr", 2020, "Tech clusters"),
    ("bernstein2016monitoring", "Bernstein", 2016, "The impact of venture capital monitoring"),
    ("moretti2021clusters", "Moretti", 2021, "The effect of high-tech clusters on the productivity of top inventors"),
    ("bronnenberg2007local", "Bronnenberg", 2007, "Consumer packaged goods in the United States: national brands, local branding"),
    ("bronnenberg2009brand", "Bronnenberg", 2009, "Brand history, geography, and the persistence of brand shares"),
    ("giroud2019taxation", "Giroud", 2019, "State taxation and the reallocation of business activity: evidence from establishment-level data"),
    ("marx2009mobility", "Marx", 2009, "Mobility, skills, and the Michigan non-compete experiment"),
    ("renski2011external", "Renski", 2011, "External economies of localization, urbanization and industrial diversity and new firm survival"),
    ("acs2007determinants", "Acs", 2007, "The determinants of new-firm survival across regional economies"),
    ("ellison1997dartboard", "Ellison", 1997, "Geographic concentration in U.S. manufacturing industries: a dartboard approach"),
    ("kronenberg2013relocations", "Kronenberg", 2013, "Firm relocations in the Netherlands: why do firms move, and where do they go?"),
    # five forces, industry versus firm
    ("porter1979forces", "Porter", 1979, "How competitive forces shape strategy"),
    ("porter2008five", "Porter", 2008, "The five competitive forces that shape strategy"),
    ("schmalensee1985markets", "Schmalensee", 1985, "Do markets differ much?"),
    ("rumelt1991industry", "Rumelt", 1991, "How much does industry matter?"),
    ("mcgahan1997industry", "McGahan", 1997, "How much does industry matter, really?"),
    ("mcgahan2002variance", "McGahan", 2002, "What do we know about variance in accounting profitability?"),
    ("hawawini2003performance", "Hawawini", 2003, "Is performance driven by industry- or firm-specific factors? A new look at the evidence"),
    ("vanneste2017industry", "Vanneste", 2017, "How much do industry, corporation, and business matter, really? A meta-analysis"),
    ("capon1990determinants", "Capon", 1990, "Determinants of financial performance: a meta-analysis"),
    ("lustgarten1975buyer", "Lustgarten", 1975, "The impact of buyer concentration in manufacturing industries"),
    ("demsetz1973structure", "Demsetz", 1973, "Industry structure, market rivalry, and public policy"),
    ("brandenburger1996value", "Brandenburger", 1996, "Value-based business strategy"),
    ("song2008success", "Song", 2008, "Success factors in new ventures: a meta-analysis"),
    ("josefy2017living", "Josefy", 2017, "Living and dying: synthesizing the literature on firm survival and failure across stages of development"),
    ("sotosimeone2020survival", "Soto-Simeone", 2020, "New venture survival: a review and extension"),
    ("dess1984dimensions", "Dess", 1984, "Dimensions of organizational task environments"),
    ("rosenbusch2013task", "Rosenbusch", 2013, "The mediating role of entrepreneurial orientation in the task environment-performance relationship: a meta-analysis"),
    ("azen2003dominance", "Azen", 2003, "The dominance analysis approach for comparing predictors in multiple regression"),
    ("coff1999advantage", "Coff", 1999, "When competitive advantage doesn't lead to performance: the resource-based view and stakeholder bargaining power"),
    ("ceccagnoli2009appropriability", "Ceccagnoli", 2009, "Appropriability, preemption, and firm performance"),
    ("levin1987appropriating", "Levin", 1987, "Appropriating the returns from industrial research and development"),
]


def get(url: str, tries: int = 4) -> dict:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:  # noqa: BLE001
            if i == tries - 1:
                return {"_error": str(e)}
            time.sleep(2 + 3 * i)
    return {}


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", re.sub(r"<[^>]+>", "", s.lower())).strip()


def crossref(sur: str, year: int, title: str) -> dict:
    q = urllib.parse.urlencode({"query.bibliographic": f"{title} {year}", "query.author": sur, "rows": 5,
                                "select": "DOI,title,author,issued,container-title,volume,issue,page,type"})
    js = get(f"https://api.crossref.org/works?{q}")
    best = None
    for it in js.get("message", {}).get("items", []):
        t = (it.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, norm(t), norm(title)).ratio()
        surs = [norm(a.get("family", "")) for a in it.get("author", [])]
        yr = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        ok_s = any(norm(sur).split()[-1] in s for s in surs)
        score = sim + (0.1 if ok_s else 0) - (0.05 * abs((yr or year) - year) if yr else 0.2)
        if best is None or score > best["_score"]:
            best = {"_score": score, "sim": round(sim, 3), "surname_ok": ok_s, "year": yr, "title": t,
                    "journal": (it.get("container-title") or [""])[0], "volume": it.get("volume"),
                    "issue": it.get("issue"), "pages": it.get("page"), "doi": it.get("DOI"),
                    "type": it.get("type"),
                    "authors": "; ".join(f"{a.get('family', '')}, {a.get('given', '')}"
                                         for a in it.get("author", [])[:6])}
    return best or {"error": js.get("_error", "no items")}


def abstract(inv: dict | None) -> str:
    if not inv:
        return ""
    pos = sorted((p, w) for w, ps in inv.items() for p in ps)
    return " ".join(w for _, w in pos)


def main() -> int:
    out = {}
    for key, sur, yr, title in REFS:
        m = crossref(sur, yr, title)
        ok = bool(m.get("sim", 0) >= 0.85 and m.get("surname_ok") and m.get("year")
                  and abs(m["year"] - yr) <= 1)
        out[key] = {"surname": sur, "year": yr, "title": title, "status": "VERIFIED" if ok else "UNVERIFIED",
                    "crossref": m}
        print(f"{out[key]['status']:10s} {key:30s} sim={m.get('sim')} yr={m.get('year')} {m.get('doi')}",
              flush=True)
        time.sleep(0.3)
    dois = [v["crossref"]["doi"] for v in out.values() if v["status"] == "VERIFIED" and v["crossref"].get("doi")]
    absmap = {}
    for i in range(0, len(dois), 40):
        chunk = dois[i:i + 40]
        q = urllib.parse.urlencode({"filter": "doi:" + "|".join(chunk), "per_page": 50,
                                    "select": "doi,display_name,publication_year,cited_by_count,"
                                              "abstract_inverted_index"})
        js = get(f"https://api.openalex.org/works?{q}")
        for w in js.get("results", []):
            absmap[(w.get("doi") or "").lower().replace("https://doi.org/", "")] = {
                "cited_by": w.get("cited_by_count"), "abstract": abstract(w.get("abstract_inverted_index"))}
        print(f"[openalex] {i + len(chunk)}/{len(dois)}: {len(absmap)} records; {js.get('_error', '')}", flush=True)
        time.sleep(1)
    for v in out.values():
        d = (v["crossref"].get("doi") or "").lower()
        if d in absmap:
            v["openalex"] = absmap[d]
    (RES / "review_refs.json").write_text(json.dumps(out, indent=1))
    lines = ["# References for the October 2026 review of Paper B", "",
             "Crossref match (title similarity >= 0.85, surname, year +/- 1) = VERIFIED; abstracts from OpenAlex.", ""]
    for k, v in out.items():
        c = v["crossref"]
        lines.append(f"## {k} [{v['status']}]")
        lines.append(f"- stated: {v['surname']} ({v['year']}) {v['title']}")
        lines.append(f"- crossref: {c.get('authors')} ({c.get('year')}). {c.get('title')}. *{c.get('journal')}* "
                     f"{c.get('volume')}({c.get('issue')}), {c.get('pages')}. doi:{c.get('doi')} [sim {c.get('sim')}]")
        if v.get("openalex"):
            lines.append(f"- cited by {v['openalex']['cited_by']}; abstract: {v['openalex']['abstract'][:900]}")
        lines.append("")
    (RES / "review_refs.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"verified {sum(v['status'] == 'VERIFIED' for v in out.values())} of {len(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
