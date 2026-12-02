"""
pack_final.py - Bundle the five final-project documents into one zip for Overleaf.

Machine Learning - Final Project (Team 5: Multi-Agent Game Playing)

Usage
-----
    python scripts/pack_final.py

Output
------
    dist/group5_final_project_overleaf.zip with a flat layout:
        group5_final_project.tex            (combined report)
        group5_system_design.tex
        group5_experimental_results.tex
        group5_multiagent_analysis.tex
        group5_domain_integration.tex
        preamble.tex, refs.bib, sections/*.tex
        figures/*.png                        (from runs/final/figures/)
        generated/*.tex                      (from runs/final/generated/)

Locally the documents read the figures and the generated numbers from ``runs/final``; inside
the zip ``preamble.tex`` points to ``figures/`` and ``generated/`` instead. In Overleaf, set the
main document (Menu > Main document) to the one to compile; the compiler is pdfLaTeX + BibTeX.
"""

from __future__ import annotations

import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "reports" / "final_project"
FIGS = ROOT / "runs" / "final" / "figures"
GEN = ROOT / "runs" / "final" / "generated"
DIST = ROOT / "dist"
MAIN_DOCS = ["group5_final_project", "group5_system_design", "group5_experimental_results",
             "group5_multiagent_analysis", "group5_domain_integration"]


def overleaf_preamble(text: str) -> str:
    """Point the preamble at the flat Overleaf layout.

    Args:
        text (str): Local ``preamble.tex``.

    Returns:
        str: Preamble with ``figures/`` and ``generated/`` paths.
    """
    text = re.sub(r"\\graphicspath\{(?:\{[^{}]*\})+\}", lambda m: r"\graphicspath{{figures/}}", text)
    return text.replace(r"\providecommand{\gendir}{../../runs/final/generated/}", r"\providecommand{\gendir}{generated/}")


def used_figures() -> set:
    """Names of the figures referenced by the section files."""
    names = set()
    for f in (SRC / "sections").glob("*.tex"):
        names |= set(re.findall(r"\\fig[h]?\{[^}]*\}\{([^}]+)\}", f.read_text(encoding="utf-8")))
        names |= set(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+?)(?:\.png)?\}", f.read_text(encoding="utf-8")))
    return names


def pack() -> Path:
    """Write the zip.

    Returns:
        Path: The zip file.
    """
    DIST.mkdir(exist_ok=True)
    out = DIST / "group5_final_project_overleaf.zip"
    figs = used_figures()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for d in MAIN_DOCS:
            z.write(SRC / f"{d}.tex", f"{d}.tex")
        z.writestr("preamble.tex", overleaf_preamble((SRC / "preamble.tex").read_text(encoding="utf-8")))
        z.write(SRC / "refs.bib", "refs.bib")
        for f in sorted((SRC / "sections").glob("*.tex")):
            z.write(f, f"sections/{f.name}")
        missing = []
        for name in sorted(figs):
            p = FIGS / f"{name}.png"
            if p.exists():
                z.write(p, f"figures/{name}.png")
            else:
                missing.append(name)
        for f in sorted(GEN.glob("*.tex")):
            z.write(f, f"generated/{f.name}")
    print(f"wrote {out.relative_to(ROOT)} ({len(figs) - len(missing)} figures)")
    if missing:
        print("missing figures:", ", ".join(missing))
    return out


if __name__ == "__main__":
    pack()
