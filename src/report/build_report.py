"""Zostavenie správy z kapitol (krok 12).

    py -3.11 -m src.report.build_report            # plná verzia: report/sprava.md (+ .docx)
    py -3.11 -m src.report.build_report --kratka   # skrátená verzia na obhajobu (≤ 30 strán):
                                                   # report/kratka/sprava_kratka.md (+ .docx)

Kapitoly sa berú v poradí 00_uvod … 06_zdroje (skrátená verzia: report/kratka/00 … 07). Výstupy:

* `report/sprava.md` – kapitoly za sebou, rovnaké ako zdrojové súbory (dá sa čítať priamo na GitHube).
* `report/sprava.docx` – cez pandoc (`pip install pypandoc_binary`): obsah, popisy obrázkov a tabuliek
  ako skutočné popisy, každá kapitola na novej strane. Bez pandocu sa vytvorí iba .md.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

REPORT = Path(__file__).resolve().parents[2] / "report"
CHAPTERS = [
    "00_uvod.md",
    "01_data_a_casova_analyza.md",
    "02_priestorova_analyza_a_zavery.md",
    "03_tgcn_a_convlstm.md",
    "04_cnn_lstm_a_porovnanie.md",
    "05_zaver.md",
    "06_zdroje.md",
]
KRATKA = REPORT / "kratka"
CHAPTERS_KRATKA = [
    "00_uvod.md",
    "01_analyza.md",
    "02_uloha.md",
    "03_tgcn.md",
    "04_convlstm.md",
    "05_cnn_lstm.md",
    "06_zaver.md",
    "07_zdroje.md",
]
TITLE = "Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM"
SUBTITLE = "Predikcia hodinového meškania odletov na 6 letiskách západného pobrežia USA (2018)"
PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'


def read_chapters(base: Path, names: list[str]) -> list[str]:
    return [(base / c).read_text(encoding="utf8").strip() + "\n" for c in names]


def check(text: str, base: Path) -> None:
    """Čísla obrázkov a tabuliek idú v každej kapitole po sebe a každý obrázok existuje."""
    for kind in ("Obrázok", "Tabuľka"):
        seen: dict[str, list[int]] = {}
        for ch, n in re.findall(rf"^\s*\*{kind} (\d+)\.(\d+):", text, flags=re.M):
            seen.setdefault(ch, []).append(int(n))
        for ch, nums in seen.items():
            assert nums == list(range(1, len(nums) + 1)), f"{kind} v kapitole {ch}: {nums}"
    for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        assert (base / p).resolve().exists(), f"chýba obrázok {p}"


def _sub(m: re.Match, mark: str) -> str:
    return mark + m.group(1).replace(" ", "\\ ") + mark


def to_pandoc(chapters: list[str], subtitle: str, page_breaks: bool = True) -> str:
    """Úpravy iba pre docx: popisy ako pandoc popisy, <sub>/<sup> ako pandoc syntax, nové strany."""
    parts = []
    for i, s in enumerate(chapters):
        # obrázok + riadok s popisom -> jeden obrázok s popisom (pandoc z neho spraví figure)
        s = re.sub(r"!\[Obrázok [\d.]+\]\(([^)]+)\)\n\n\*(Obrázok [\d.]+: .+?)\*\n",
                   lambda m: f"![{m.group(2)}]({m.group(1)}){{width=100%}}\n", s)
        # popis tabuľky -> pandoc "Table:" popis nad tabuľkou
        s = re.sub(r"^(\s*)\*(Tabuľka [\d.]+: .+?)\*$", r"\1Table: \2", s, flags=re.M)
        s = re.sub(r"<sub>(.*?)</sub>", lambda m: _sub(m, "~"), s)
        s = re.sub(r"<sup>(.*?)</sup>", lambda m: _sub(m, "^"), s)
        parts.append(s if i == 0 or not page_breaks else PAGE_BREAK + "\n\n" + s)
    meta = f"---\ntitle: \"{TITLE}\"\nsubtitle: \"{subtitle}\"\nlang: sk-SK\ntoc-title: Obsah\n---\n\n"
    return meta + "\n\n".join(parts)


def main() -> None:
    kratka = "--kratka" in sys.argv[1:]
    base, names, stem = (KRATKA, CHAPTERS_KRATKA, "sprava_kratka") if kratka else (REPORT, CHAPTERS, "sprava")
    subtitle = SUBTITLE + (" – skrátená verzia na obhajobu" if kratka else "")
    chapters = read_chapters(base, names)
    md = "\n\n".join(chapters)
    check(md, base)
    out_md = base / f"{stem}.md"
    out_md.write_text(f"# {TITLE}\n\n*{subtitle}*\n\n" + md, encoding="utf8")
    print("->", out_md)
    try:
        import pypandoc
    except ImportError:
        print("pandoc nie je nainštalovaný (pip install pypandoc_binary) – sprava.docx sa nevytvorí", file=sys.stderr)
        return
    pypandoc.convert_text(
        to_pandoc(chapters, subtitle, page_breaks=not kratka), "docx", format="markdown+pipe_tables+subscript+superscript+raw_attribute",
        outputfile=str(base / f"{stem}.docx"),
        extra_args=["--toc", "--toc-depth=2", f"--resource-path={base}"],
        cworkdir=str(base),
    )
    print("->", base / f"{stem}.docx")


if __name__ == "__main__":
    main()
