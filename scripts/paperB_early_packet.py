"""Build the submission folder for "When Does It Pay to Be Early?" from paper/split/B_early.

The manuscript and supplement are flattened to one .tex file each with no author details, compiled from that copy, and
searched for identifying strings. Text files written by hand (cover letter, form fields, checklist) are left alone.
"""
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = ROOT / "paper" / "split" / "B_early"
OUT = B / "submission_industry_and_innovation_v6"
SRC = OUT / "source_latex"
FIGS = ["bins", "spec", "years", "leadcond", "atypcond", "classes"]
SFIGS = ["matrix_both", "matrix_inter", "ngrams"]   # supplement


def flat(name: str) -> str:
    s = (B / f"{name}.tex").read_text(encoding="utf-8")
    while re.search(r"\\input\{([^}]+)\}", s):
        s = re.sub(r"\\input\{([^}]+)\}", lambda m: (B / f"{m.group(1)}.tex").read_text(encoding="utf-8").strip() + "\n", s)
    s = s.replace("\\newif\\ifblind \\blindtrue\n", "").replace("\\makeatletter\\def\\input@path{{./}}\\makeatother\n", "")
    s = re.sub(r"\\ifblind(.*?)\\else.*?\\fi", lambda m: m.group(1).strip(), s, flags=re.S)
    s = re.sub(r"(?m)^%.*\n", "", s).replace("\\graphicspath{{../../}}", "")
    for i, k in enumerate(FIGS, 1):
        s = s.replace(f"figures/fig_early_{k}.pdf", f"Figure_{i}.pdf")
    for i, k in enumerate(SFIGS, 1):
        s = s.replace(f"figures/fig_early_{k}.pdf", f"Figure_S{i}.pdf")
    return s


def main():
    for d in (SRC, OUT / "figures"):
        d.mkdir(parents=True, exist_ok=True)
    for i, k in enumerate(FIGS, 1):
        for e in ("pdf", "png"):
            shutil.copy2(ROOT / "paper" / "figures" / f"fig_early_{k}.{e}", OUT / "figures" / f"Figure_{i}.{e}")
        shutil.copy2(ROOT / "paper" / "figures" / f"fig_early_{k}.pdf", SRC / f"Figure_{i}.pdf")
    for i, k in enumerate(SFIGS, 1):
        for e in ("pdf", "png"):
            shutil.copy2(ROOT / "paper" / "figures" / f"fig_early_{k}.{e}", OUT / "figures" / f"Figure_S{i}.{e}")
        shutil.copy2(ROOT / "paper" / "figures" / f"fig_early_{k}.pdf", SRC / f"Figure_S{i}.pdf")
    jobs = {"main": "2_manuscript_anonymous", "supplement": "3_supplementary_material_anonymous"}
    for n, o in jobs.items():
        (SRC / f"{o[2:]}.tex").write_text(flat(n), encoding="utf-8")
    (SRC / "title_page.tex").write_text((B / "title_page.tex").read_text(encoding="utf-8").replace("\\input{preamble}", (B / "preamble.tex").read_text(encoding="utf-8")), encoding="utf-8")
    jobs["title_page"] = "1_title_page"
    for n, o in jobs.items():
        t = o[2:]
        for _ in range(3):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", f"{t}.tex"], cwd=SRC, capture_output=True)
        log = (SRC / f"{t}.log").read_text(encoding="latin-1")
        print(t, "errors:", len(re.findall(r"(?m)^!", log)), "undefined:", log.count("undefined"), re.findall(r"Output written.*", log.replace("\n", " "))[0][:90])
        shutil.move(SRC / f"{t}.pdf", OUT / f"{o}.pdf")
        for e in ("aux", "log", "out"):
            (SRC / f"{t}.{e}").unlink(missing_ok=True)
    for f in list(SRC.glob("*anonymous.tex")) + list(OUT.glob("*anonymous.pdf")):
        txt = f.read_text(encoding="utf-8") if f.suffix == ".tex" else subprocess.run(["pdftotext", str(f), "-"], capture_output=True).stdout.decode("utf-8", "ignore") + subprocess.run(["pdfinfo", str(f)], capture_output=True).stdout.decode("latin-1")
        hits = [w for w in ("Eric", "aporal", "aporia", "ericsilver", "zenodo", "Zenodo", "Pittsburgh", "0000-0003", "Claude", "QSS", "D:/", "D:\\") if w in txt]
        print(f.name, "identifying strings:", hits or "none")


if __name__ == "__main__":
    main()
