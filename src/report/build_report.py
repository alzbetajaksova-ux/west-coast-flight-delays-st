"""Zostavenie celej správy z kapitol v report/ (krok 12).

    py -3.11 -m src.report.build_report          # report/sprava.md (+ report/sprava.docx, ak je pandoc)

Kapitoly sa berú v poradí 00_uvod … 06_zdroje. Výstupy:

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
TITLE = "Počasie vs. meškanie letov – TGCN vs. ConvLSTM vs. CNN-LSTM"
SUBTITLE = "Predikcia hodinového meškania odletov na 6 letiskách západného pobrežia USA (2018)"
PAGE_BREAK = '```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```'


def read_chapters() -> list[str]:
    return [(REPORT / c).read_text(encoding="utf8").strip() + "\n" for c in CHAPTERS]


def check(text: str) -> None:
    """Čísla obrázkov a tabuliek idú v každej kapitole po sebe a každý obrázok existuje."""
    for kind in ("Obrázok", "Tabuľka"):
        seen: dict[str, list[int]] = {}
        for ch, n in re.findall(rf"^\s*\*{kind} (\d+)\.(\d+):", text, flags=re.M):
            seen.setdefault(ch, []).append(int(n))
        for ch, nums in seen.items():
            assert nums == list(range(1, len(nums) + 1)), f"{kind} v kapitole {ch}: {nums}"
    for p in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text):
        assert (REPORT / p).resolve().exists(), f"chýba obrázok {p}"


def _sub(m: re.Match, mark: str) -> str:
    return mark + m.group(1).replace(" ", "\\ ") + mark


def to_pandoc(chapters: list[str]) -> str:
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
        parts.append(s if i == 0 else PAGE_BREAK + "\n\n" + s)
    meta = f"---\ntitle: \"{TITLE}\"\nsubtitle: \"{SUBTITLE}\"\nlang: sk-SK\ntoc-title: Obsah\n---\n\n"
    return meta + "\n\n".join(parts)


def main() -> None:
    chapters = read_chapters()
    md = "\n\n".join(chapters)
    check(md)
    (REPORT / "sprava.md").write_text(f"# {TITLE}\n\n*{SUBTITLE}*\n\n" + md, encoding="utf8")
    print("->", REPORT / "sprava.md")
    try:
        import pypandoc
    except ImportError:
        print("pandoc nie je nainštalovaný (pip install pypandoc_binary) – sprava.docx sa nevytvorí", file=sys.stderr)
        return
    pypandoc.convert_text(
        to_pandoc(chapters), "docx", format="markdown+pipe_tables+subscript+superscript+raw_attribute",
        outputfile=str(REPORT / "sprava.docx"),
        extra_args=["--toc", "--toc-depth=2", f"--resource-path={REPORT}"],
        cworkdir=str(REPORT),
    )
    print("->", REPORT / "sprava.docx")


if __name__ == "__main__":
    main()
