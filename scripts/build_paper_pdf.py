"""Compile docs/research/REPORT_DRAFT.md into a KIIT 2-column academic PDF.

Uses local HTML/CSS rendered via Headless Chrome and stamps running headers,
page numbers, and Page-1 affiliation footnote via PyMuPDF (fitz) so the
output faithfully reproduces the KIIT conference paper two-column format.
"""
from __future__ import annotations

import argparse
import html
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageChops
import pymupdf


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "docs" / "research" / "REPORT_DRAFT.md"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "research" / "RoadCls_Paper.pdf"
CHROME_CANDIDATES = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]
FONT_DIR = Path(r"C:\Windows\Fonts")


def find_browser() -> Path:
    for p in CHROME_CANDIDATES:
        if p.exists():
            return p
    raise FileNotFoundError("Chrome or Edge executable not found.")


def optimize_figure_image(src_path: Path, out_dir: Path, max_width: int = 1900) -> Path:
    """Trim excess white outer padding and save crisp JPEG for compact PDFs."""
    im = Image.open(src_path)
    if im.mode in ("RGBA", "LA", "P"):
        bg = Image.new("RGB", im.size, (255, 255, 255))
        im_rgba = im.convert("RGBA")
        bg.paste(im_rgba, mask=im_rgba.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")

    # Trim outer white whitespace while keeping a clean 14px margin
    white = Image.new("RGB", im.size, (255, 255, 255))
    diff = ImageChops.difference(im, white)
    bbox = diff.getbbox()
    if bbox:
        pad = 14
        x0 = max(0, bbox[0] - pad)
        y0 = max(0, bbox[1] - pad)
        x1 = min(im.width, bbox[2] + pad)
        y1 = min(im.height, bbox[3] + pad)
        im = im.crop((x0, y0, x1, y1))

    if im.width > max_width:
        new_h = int(round(im.height * (max_width / im.width)))
        im = im.resize((max_width, new_h), Image.Resampling.LANCZOS)

    dest = out_dir / f"{src_path.stem}.jpg"
    im.save(dest, format="JPEG", quality=92, optimize=True, subsampling=0)
    return dest


def format_inline_math(expr: str) -> str:
    """Convert simple LaTeX math expressions to crisp Times New Roman HTML."""
    s = expr.strip()
    s = s.replace(r"_{\text{ft}}", "<sub>ft</sub>")
    s = s.replace(r"_{\text{orig}}", "<sub>orig</sub>")
    s = s.replace(r"\text{softmax}", "<span class='op'>softmax</span>")
    s = s.replace(r"\max_v", "<span class='op'>max</span><sub><i>v</i></sub>")
    s = re.sub(r"\\text\{([^}]+)\}", r"<span class='op'>\1</span>", s)
    s = s.replace(r"\varepsilon", "&varepsilon;")
    s = s.replace(r"\alpha", "&alpha;")
    s = s.replace(r"\theta", "&theta;")
    s = s.replace(r"\cdot", "&middot;")
    s = s.replace(r"\in", "&isin;")
    s = re.sub(r"_\{([^}]+)\}", lambda m: f"<sub>{m.group(1)}</sub>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", lambda m: f"<sub>{m.group(1)}</sub>", s)

    # Italicize standalone single Latin variables outside HTML tags/entities
    parts = re.split(r"(<[^>]+>|&[a-z]+;)", s)
    out = []
    in_sub = False
    for part in parts:
        if part == "<sub>":
            in_sub = True
            out.append(part)
        elif part == "</sub>":
            in_sub = False
            out.append(part)
        elif part.startswith("<") or part.startswith("&"):
            out.append(part)
        else:
            if not in_sub:
                part = re.sub(r"\b([A-Za-z])\b", r"<i>\1</i>", part)
            out.append(part)
    return f"<span class='math'>{''.join(out)}</span>"


def format_inline(text: str) -> str:
    """Convert Markdown inline markup (bold, italic, code, math) to HTML."""
    math_tokens: list[str] = []

    def _stash_math(m: re.Match[str]) -> str:
        math_tokens.append(format_inline_math(m.group(1)))
        return f"\x00MATH{len(math_tokens) - 1}\x00"

    text = re.sub(r"\$([^$]+)\$", _stash_math, text)

    code_tokens: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _stash_code, text)

    text = html.escape(text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)

    for idx, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", tok)
    for idx, tok in enumerate(math_tokens):
        text = text.replace(f"\x00MATH{idx}\x00", tok)
    return text


def parse_paper_markdown(md_text: str, md_dir: Path, img_cache_dir: Path) -> dict:
    """Parse REPORT_DRAFT.md into structured header/abstract/body/references."""
    lines = md_text.splitlines()
    if lines and lines[0].lstrip().startswith("<!--"):
        lines = lines[1:]

    title_ko = ""
    author_ko = ""
    title_en = ""
    author_en = ""
    abstract_ko_lines: list[str] = []
    abstract_en_lines: list[str] = []
    keywords_lines: list[str] = []
    affiliation = ""

    body_start_idx = 0
    section = "header"
    for i, raw in enumerate(lines):
        s = raw.strip()
        if s.startswith("## Ⅰ.") or s.startswith("## I."):
            body_start_idx = i
            break
        if s.startswith("# ") and not title_ko:
            title_ko = s[2:].strip()
            continue
        if s in ('<div align="center">', "</div>", "---", ""):
            continue
        if s == "### 요 약":
            section = "abs_ko"
            continue
        if s == "### Abstract":
            section = "abs_en"
            continue
        if s == "### Key words":
            section = "keywords"
            continue
        if s.startswith(r"\* ") or s.startswith("* "):
            affiliation = s.replace(r"\*", "*").strip()
            continue

        if section == "header":
            # Strip outer **bold** first, then unescape \*
            clean = re.sub(r"^\*\*|\*\*$", "", s).replace(r"\*", "*").strip()
            if not author_ko:
                author_ko = clean
            elif not title_en:
                title_en = clean
            elif not author_en:
                author_en = clean
        elif section == "abs_ko":
            abstract_ko_lines.append(s)
        elif section == "abs_en":
            abstract_en_lines.append(s)
        elif section == "keywords":
            keywords_lines.append(s)

    body_lines = lines[body_start_idx:]
    blocks = parse_body_blocks(body_lines, md_dir, img_cache_dir)

    return {
        "title_ko": title_ko,
        "author_ko": author_ko,
        "title_en": title_en,
        "author_en": author_en,
        "abstract_ko": " ".join(abstract_ko_lines),
        "abstract_en": " ".join(abstract_en_lines),
        "keywords": " ".join(keywords_lines),
        "affiliation": affiliation,
        "blocks": blocks,
    }


def parse_table_rows(table_lines: list[str]) -> tuple[list[str], list[str], list[list[str]]]:
    def split_row(line: str) -> list[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    headers = split_row(table_lines[0])
    align_cells = split_row(table_lines[1])
    aligns = []
    for a in align_cells:
        if a.startswith(":") and a.endswith(":"):
            aligns.append("center")
        elif a.endswith(":"):
            aligns.append("right")
        else:
            aligns.append("left")
    rows = [split_row(ln) for ln in table_lines[2:]]
    return headers, aligns, rows


def parse_body_blocks(lines: list[str], md_dir: Path, img_cache_dir: Path) -> list[dict]:
    blocks: list[dict] = []
    i = 0
    n = len(lines)
    in_refs = False

    while i < n:
        line = lines[i].strip()
        if not line or line == "---":
            i += 1
            continue

        if line.startswith("## "):
            title = line[3:].strip()
            if "참 고 문 헌" in title or "참고문헌" in title:
                in_refs = True
                blocks.append({"type": "refs_heading", "text": title})
            else:
                blocks.append({"type": "h2", "text": title})
            i += 1
            continue

        if line.startswith("### "):
            blocks.append({"type": "h3", "text": line[4:].strip()})
            i += 1
            continue

        if in_refs and re.match(r"^\[\d+\]\s+", line):
            m = re.match(r"^(\[\d+\])\s+(.*)$", line)
            blocks.append({"type": "ref", "num": m.group(1), "text": m.group(2)})
            i += 1
            continue

        if line.startswith("**표 ") and i + 2 < n and lines[i + 1].strip().startswith("**Table "):
            cap_ko = re.sub(r"^\*\*|\*\*$", "", line.strip().rstrip("\\").strip())
            cap_en = re.sub(r"^\*\*|\*\*$", "", lines[i + 1].strip())
            j = i + 2
            while j < n and not lines[j].strip():
                j += 1
            tbl_lines = []
            while j < n and lines[j].strip().startswith("|"):
                tbl_lines.append(lines[j].strip())
                j += 1
            headers, aligns, rows = parse_table_rows(tbl_lines)
            blocks.append({
                "type": "table",
                "cap_ko": cap_ko,
                "cap_en": cap_en,
                "headers": headers,
                "aligns": aligns,
                "rows": rows,
            })
            i = j
            continue

        fig_m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)", line)
        if fig_m:
            alt = fig_m.group(1)
            rel_path = fig_m.group(2)
            raw_img = (md_dir / rel_path).resolve()
            opt_img = optimize_figure_image(raw_img, img_cache_dir)
            cap_ko = ""
            cap_en = ""
            j = i + 1
            if j < n and lines[j].strip().startswith("**그림 "):
                cap_ko = re.sub(r"^\*\*|\*\*$", "", lines[j].strip())
                j += 1
            if j < n and lines[j].strip().startswith("**Fig."):
                cap_en = re.sub(r"^\*\*|\*\*$", "", lines[j].strip())
                j += 1
            blocks.append({
                "type": "figure",
                "alt": alt,
                "src": opt_img.as_uri(),
                "rel": rel_path,
                "cap_ko": cap_ko,
                "cap_en": cap_en,
            })
            i = j
            continue

        if re.match(r"^\d+\.\s+", line):
            items = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_text = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(item_text)
                i += 1
            blocks.append({"type": "ol", "items": items})
            continue

        para_lines = [line]
        i += 1
        while i < n:
            nxt = lines[i].strip()
            if (
                not nxt
                or nxt == "---"
                or nxt.startswith("#")
                or nxt.startswith("**표 ")
                or nxt.startswith("![")
                or re.match(r"^\d+\.\s+", nxt)
            ):
                break
            para_lines.append(nxt)
            i += 1
        blocks.append({"type": "p", "text": " ".join(para_lines)})

    return blocks


def render_table_html(blk: dict) -> str:
    ncols = len(blk["headers"])
    if ncols >= 11:
        density = "tbl-ultra"
    elif ncols >= 8:
        density = "tbl-wide"
    elif ncols >= 6:
        density = "tbl-med"
    else:
        density = "tbl-compact"

    ths = []
    for h, a in zip(blk["headers"], blk["aligns"]):
        ths.append(f"<th class='al-{a}'>{format_inline(h)}</th>")

    trs = []
    for row in blk["rows"]:
        tds = []
        for c_idx, (cell, a) in enumerate(zip(row, blk["aligns"])):
            cls = f"al-{a}"
            if a in ("right", "center") and len(cell) <= 22:
                cls += " nowrap"
            tds.append(f"<td class='{cls}'>{format_inline(cell)}</td>")
        is_sum = ("합계" in row[0]) or ("All-3 Ensemble" in row[0])
        row_cls = "row-summary" if is_sum else ""
        trs.append(f"<tr class='{row_cls}'>{''.join(tds)}</tr>")

    return f"""
<div class="table-wrap span-all {density}">
  <div class="table-caption">
    <div class="cap-ko">{html.escape(blk['cap_ko'])}</div>
    <div class="cap-en">{html.escape(blk['cap_en'])}</div>
  </div>
  <table class="acad-table">
    <thead><tr>{''.join(ths)}</tr></thead>
    <tbody>
      {''.join(trs)}
    </tbody>
  </table>
</div>
"""


def render_figure_html(blk: dict) -> str:
    rel = blk["rel"]
    extra_cls = "fig-tall" if ("fig08" in rel or "fig11" in rel or "fig12" in rel) else "fig-std"
    return f"""
<figure class="figure-wrap span-all {extra_cls}">
  <img src="{blk['src']}" alt="{html.escape(blk['alt'])}" />
  <figcaption>
    <div class="cap-ko">{html.escape(blk['cap_ko'])}</div>
    <div class="cap-en">{html.escape(blk['cap_en'])}</div>
  </figcaption>
</figure>
"""


def build_html(doc: dict) -> str:
    fonts_uri = FONT_DIR.as_uri()

    title_ko_html = html.escape(doc["title_ko"])
    if "다중 백본 비교 및 " in title_ko_html:
        title_ko_html = title_ko_html.replace("다중 백본 비교 및 ", "다중 백본 비교 및<br/>")
    title_en_html = html.escape(doc["title_en"])
    if "Generalization for " in title_en_html:
        title_en_html = title_en_html.replace("Generalization for ", "Generalization for<br/>")

    body_html_parts: list[str] = []
    for blk in doc["blocks"]:
        t = blk["type"]
        if t == "h2":
            body_html_parts.append(f"<h2 class='sec-h2'>{html.escape(blk['text'])}</h2>")
        elif t == "refs_heading":
            body_html_parts.append(f"<h2 class='sec-h2 refs-h2'>{html.escape(blk['text'])}</h2>")
        elif t == "h3":
            body_html_parts.append(f"<h3 class='sec-h3'>{html.escape(blk['text'])}</h3>")
        elif t == "p":
            body_html_parts.append(f"<p class='body-p'>{format_inline(blk['text'])}</p>")
        elif t == "ol":
            lis = "".join(f"<li>{format_inline(it)}</li>" for it in blk["items"])
            body_html_parts.append(f"<ol class='body-ol'>{lis}</ol>")
        elif t == "table":
            body_html_parts.append(render_table_html(blk))
        elif t == "figure":
            body_html_parts.append(render_figure_html(blk))
        elif t == "ref":
            body_html_parts.append(
                f"<div class='ref-item'><span class='ref-num'>{html.escape(blk['num'])}</span>"
                f"<span class='ref-body'>{format_inline(blk['text'])}</span></div>"
            )

    return f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8" />
<title>{html.escape(doc['title_ko'])}</title>
<style>
  @font-face {{
    font-family: 'PaperSerif';
    src: url('{fonts_uri}/times.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
    unicode-range: U+0000-00FF, U+2000-206F, U+2190-21FF, U+2200-22FF, U+0370-03FF;
  }}
  @font-face {{
    font-family: 'PaperSerif';
    src: url('{fonts_uri}/timesbd.ttf') format('truetype');
    font-weight: 700;
    font-style: normal;
    unicode-range: U+0000-00FF, U+2000-206F, U+2190-21FF, U+2200-22FF, U+0370-03FF;
  }}
  @font-face {{
    font-family: 'PaperSerif';
    src: url('{fonts_uri}/timesi.ttf') format('truetype');
    font-weight: 400;
    font-style: italic;
    unicode-range: U+0000-00FF, U+2000-206F, U+2190-21FF, U+2200-22FF, U+0370-03FF;
  }}
  @font-face {{
    font-family: 'PaperSerif';
    src: url('{fonts_uri}/HANBatang.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'PaperSerif';
    src: url('{fonts_uri}/HANBatangB.ttf') format('truetype');
    font-weight: 700;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'PaperSans';
    src: url('{fonts_uri}/KoPubDotumMedium.ttf') format('truetype');
    font-weight: 400;
    font-style: normal;
  }}
  @font-face {{
    font-family: 'PaperSans';
    src: url('{fonts_uri}/KoPubDotumBold.ttf') format('truetype');
    font-weight: 700;
    font-style: normal;
  }}

  @page {{
    size: A4 portrait;
    margin: 21mm 17mm 20mm 17mm;
  }}
  @page :first {{
    margin: 21mm 17mm 27.5mm 17mm;
  }}

  * {{
    box-sizing: border-box;
  }}
  body {{
    margin: 0;
    padding: 0;
    font-family: 'PaperSerif', 'HANBatang', serif;
    font-size: 9.1pt;
    line-height: 1.52;
    color: #111;
    -webkit-print-color-adjust: exact;
    print-color-adjust: exact;
  }}

  /* ---- Title & Abstract Header (Single Column, KIIT Style) ---- */
  .paper-header {{
    text-align: center;
    margin-bottom: 5mm;
  }}
  .title-ko {{
    font-family: 'PaperSans', sans-serif;
    font-size: 16.2pt;
    font-weight: 700;
    line-height: 1.38;
    letter-spacing: -0.2pt;
    margin: 0.5mm 0 4.2mm 0;
    color: #000;
  }}
  .author-ko {{
    font-family: 'PaperSans', sans-serif;
    font-size: 10.5pt;
    font-weight: 400;
    margin: 0 0 4.8mm 0;
    letter-spacing: 0.4pt;
  }}
  .title-en {{
    font-family: 'Times New Roman', serif;
    font-size: 13.2pt;
    font-weight: 700;
    line-height: 1.26;
    margin: 0 0 3.2mm 0;
    color: #000;
  }}
  .author-en {{
    font-family: 'Times New Roman', serif;
    font-size: 10.2pt;
    font-weight: 400;
    margin: 0 0 5mm 0;
  }}

  .abstract-block {{
    text-align: left;
    margin: 0 2mm 3.8mm 2mm;
  }}
  .abs-heading {{
    font-family: 'PaperSans', sans-serif;
    font-size: 9.5pt;
    font-weight: 400;
    text-align: center;
    margin: 0 0 2mm 0;
    letter-spacing: 2pt;
  }}
  .abs-heading.en {{
    font-family: 'Times New Roman', serif;
    letter-spacing: 0;
    font-size: 9.7pt;
  }}
  .abs-text {{
    font-size: 8.5pt;
    line-height: 1.46;
    text-align: justify;
    text-indent: 1em;
    margin: 0;
    word-break: keep-all;
    overflow-wrap: break-word;
  }}
  .abs-text.en {{
    font-family: 'Times New Roman', serif;
    word-break: normal;
    hyphens: auto;
  }}
  .keywords-block {{
    text-align: center;
    margin: 3.2mm 0 5mm 0;
  }}
  .kw-title {{
    font-family: 'Times New Roman', serif;
    font-size: 8.9pt;
    font-weight: 700;
    margin-bottom: 0.8mm;
  }}
  .kw-list {{
    font-family: 'Times New Roman', serif;
    font-size: 8.5pt;
    color: #111;
  }}

  /* ---- Two-Column Academic Body ---- */
  .two-col {{
    column-count: 2;
    column-gap: 7.5mm;
    column-fill: balance;
  }}
  .span-all {{
    column-span: all;
  }}

  h2.sec-h2 {{
    font-family: 'PaperSans', sans-serif;
    font-size: 10.5pt;
    font-weight: 700;
    text-align: center;
    margin: 5mm 0 2.5mm 0;
    padding: 0;
    letter-spacing: 0.8pt;
    break-after: avoid;
    page-break-after: avoid;
    color: #000;
  }}
  .two-col > h2.sec-h2:first-child {{
    margin-top: 0.5mm;
  }}
  h3.sec-h3 {{
    font-family: 'PaperSans', sans-serif;
    font-size: 9.3pt;
    font-weight: 700;
    text-align: left;
    margin: 3.4mm 0 1.6mm 0;
    break-after: avoid;
    page-break-after: avoid;
    color: #111;
  }}

  p.body-p {{
    margin: 0 0 1.8mm 0;
    text-align: justify;
    text-indent: 1em;
    word-break: keep-all;
    overflow-wrap: break-word;
    orphans: 2;
    widows: 2;
  }}

  ol.body-ol {{
    margin: 0.8mm 0 2mm 0;
    padding-left: 4.5mm;
  }}
  ol.body-ol li {{
    margin-bottom: 1.5mm;
    text-align: justify;
    word-break: keep-all;
    overflow-wrap: break-word;
  }}

  code {{
    font-family: 'Times New Roman', 'PaperSerif', serif;
    font-size: 8.9pt;
    font-style: normal;
    background: none;
    padding: 0;
  }}
  .math {{
    font-family: 'Times New Roman', serif;
    font-size: 9.1pt;
    white-space: nowrap;
  }}
  .math .op {{
    font-style: normal;
  }}

  /* ---- Academic Tables (KIIT Style) ---- */
  .table-wrap {{
    margin: 3.4mm 0 3.8mm 0;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .table-caption {{
    text-align: center;
    margin-bottom: 1.5mm;
  }}
  .table-caption .cap-ko {{
    font-family: 'PaperSans', sans-serif;
    font-size: 8.3pt;
    font-weight: 700;
    line-height: 1.3;
    color: #111;
  }}
  .table-caption .cap-en {{
    font-family: 'Times New Roman', serif;
    font-size: 8.0pt;
    line-height: 1.26;
    color: #222;
  }}

  table.acad-table {{
    width: 100%;
    border-collapse: collapse;
    border-top: 1.3pt solid #2b4567;
    border-bottom: 1.3pt solid #2b4567;
    font-family: 'PaperSerif', serif;
    word-break: keep-all;
  }}
  table.acad-table th {{
    background-color: #dce4ef;
    color: #111;
    font-family: 'PaperSans', sans-serif;
    font-weight: 700;
    border-bottom: 0.8pt solid #2b4567;
    border-left: 0.4pt solid #b8c6d8;
    border-right: 0.4pt solid #b8c6d8;
    padding: 3pt 3.5pt;
    line-height: 1.25;
    vertical-align: middle;
    word-break: keep-all;
  }}
  table.acad-table td {{
    border-bottom: 0.4pt solid #ccd5e0;
    border-left: 0.4pt solid #d8dfe8;
    border-right: 0.4pt solid #d8dfe8;
    padding: 2.5pt 3.5pt;
    line-height: 1.28;
    vertical-align: middle;
  }}
  table.acad-table th:first-child,
  table.acad-table td:first-child {{
    border-left: none;
  }}
  table.acad-table th:last-child,
  table.acad-table td:last-child {{
    border-right: none;
  }}
  table.acad-table tbody tr:nth-child(even) {{
    background-color: #f8fafc;
  }}
  table.acad-table tbody tr.row-summary {{
    background-color: #eef3f9;
    font-weight: 700;
    border-top: 0.7pt solid #7d93b0;
  }}
  .al-left {{ text-align: left; }}
  .al-center {{ text-align: center; }}
  .al-right {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .nowrap {{ white-space: nowrap; }}

  .tbl-compact table.acad-table {{ font-size: 8.1pt; }}
  .tbl-med table.acad-table {{ font-size: 7.7pt; }}
  .tbl-wide table.acad-table {{ font-size: 7.2pt; }}
  .tbl-wide table.acad-table th,
  .tbl-wide table.acad-table td {{ padding: 2.2pt 2.8pt; }}
  .tbl-ultra table.acad-table {{ font-size: 6.65pt; }}
  .tbl-ultra table.acad-table th,
  .tbl-ultra table.acad-table td {{ padding: 2pt 2.4pt; }}

  /* ---- Figures ---- */
  .figure-wrap {{
    margin: 3.2mm 0 3.6mm 0;
    text-align: center;
    break-inside: avoid;
    page-break-inside: avoid;
  }}
  .figure-wrap img {{
    display: block;
    margin: 0 auto 1.5mm auto;
    max-width: 100%;
    height: auto;
    border: 0.35pt solid #d5dbe3;
  }}
  .fig-std img {{
    max-height: 78mm;
  }}
  .fig-tall img {{
    max-height: 94mm;
  }}
  .figure-wrap figcaption .cap-ko {{
    font-family: 'PaperSans', sans-serif;
    font-size: 8.2pt;
    font-weight: 700;
    line-height: 1.3;
    color: #111;
  }}
  .figure-wrap figcaption .cap-en {{
    font-family: 'Times New Roman', serif;
    font-size: 7.9pt;
    line-height: 1.26;
    color: #222;
  }}

  /* ---- References ---- */
  h2.refs-h2 {{
    margin-top: 4.5mm;
    margin-bottom: 2.2mm;
  }}
  .ref-item {{
    display: flex;
    align-items: flex-start;
    font-size: 7.55pt;
    line-height: 1.34;
    margin-bottom: 1.05mm;
    text-align: justify;
    word-break: break-word;
    break-inside: avoid;
  }}
  .ref-num {{
    flex: 0 0 6.6mm;
    font-family: 'Times New Roman', serif;
  }}
  .ref-body {{
    flex: 1;
    font-family: 'Times New Roman', 'PaperSerif', serif;
  }}
</style>
</head>
<body>
  <header class="paper-header">
    <div class="title-ko">{title_ko_html}</div>
    <div class="author-ko">{html.escape(doc['author_ko'])}</div>
    <div class="title-en">{title_en_html}</div>
    <div class="author-en">{html.escape(doc['author_en'])}</div>

    <div class="abstract-block">
      <div class="abs-heading">요 약</div>
      <p class="abs-text">{format_inline(doc['abstract_ko'])}</p>
    </div>

    <div class="abstract-block">
      <div class="abs-heading en">Abstract</div>
      <p class="abs-text en">{format_inline(doc['abstract_en'])}</p>
    </div>

    <div class="keywords-block">
      <div class="kw-title">Key words</div>
      <div class="kw-list">{html.escape(doc['keywords'])}</div>
    </div>
  </header>

  <main class="two-col">
    {''.join(body_html_parts)}
  </main>
</body>
</html>
"""


def stamp_headers_footers(pdf_path: Path, affiliation: str) -> int:
    """Add KIIT-style running header, page numbers, and Page-1 affiliation footnote."""
    header_text = "- 도로 노면 포트홀 이진 분류를 위한 다중 백본 비교 및 실환경 외부분포 일반화 연구 -"
    font_sans = str(FONT_DIR / "KoPubDotumMedium.ttf")
    font_serif = str(FONT_DIR / "HANBatang.ttf")

    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    for idx, page in enumerate(doc):
        w, h = page.rect.width, page.rect.height
        hdr_rect = pymupdf.Rect(36, 22, w - 36, 42)
        page.insert_textbox(
            hdr_rect,
            header_text,
            fontname="kopub",
            fontfile=font_sans,
            fontsize=8.1,
            color=(0.25, 0.25, 0.25),
            align=pymupdf.TEXT_ALIGN_CENTER,
        )

        if idx == 0 and affiliation:
            margin_x = 17.0 * 72.0 / 25.4
            y_line = h - 65
            page.draw_line(
                pymupdf.Point(margin_x, y_line),
                pymupdf.Point(margin_x + 185, y_line),
                color=(0.35, 0.35, 0.35),
                width=0.6,
            )
            fn_rect = pymupdf.Rect(margin_x, y_line + 3, w - margin_x, h - 41)
            page.insert_textbox(
                fn_rect,
                affiliation,
                fontname="hanbatang",
                fontfile=font_serif,
                fontsize=7.8,
                color=(0.1, 0.1, 0.1),
                align=pymupdf.TEXT_ALIGN_LEFT,
            )

        ftr_rect = pymupdf.Rect(36, h - 37, w - 36, h - 17)
        page.insert_textbox(
            ftr_rect,
            f"- {idx + 1} -",
            fontname="hanbatang",
            fontfile=font_serif,
            fontsize=8.8,
            color=(0.15, 0.15, 0.15),
            align=pymupdf.TEXT_ALIGN_CENTER,
        )

    tmp_out = pdf_path.with_suffix(".stamped.pdf")
    doc.subset_fonts()
    doc.save(str(tmp_out), garbage=4, deflate=True)
    doc.close()
    tmp_out.replace(pdf_path)
    return n_pages


def main() -> int:
    parser = argparse.ArgumentParser(description="Build 2-column KIIT academic PDF from REPORT_DRAFT.md")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--keep-html", type=Path, default=None, help="Optional path to save generated HTML")
    args = parser.parse_args()

    browser = find_browser()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        img_cache_dir = td_path / "imgs"
        img_cache_dir.mkdir(parents=True, exist_ok=True)

        md_text = args.input.read_text(encoding="utf-8")
        parsed = parse_paper_markdown(md_text, args.input.parent, img_cache_dir)
        html_str = build_html(parsed)

        html_path = args.keep_html if args.keep_html else (td_path / "paper.html")
        html_path.write_text(html_str, encoding="utf-8")

        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--allow-file-access-from-files",
            "--no-pdf-header-footer",
            f"--print-to-pdf={args.output.resolve()}",
            html_path.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0 or not args.output.exists():
            print("STDOUT:", res.stdout)
            print("STDERR:", res.stderr)
            raise RuntimeError(f"Browser PDF export failed (exit={res.returncode})")

    n_pages = stamp_headers_footers(args.output, parsed["affiliation"])
    print(f"OK: generated {args.output} ({n_pages} pages, {args.output.stat().st_size / 1024:.1f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
