#!/usr/bin/env python3
"""Read-only alignment of a text-layer IEEE two-column PDF and its main.tex.

python -I -B -X utf8 layout_report.py PAPER.pdf --tex main.tex [--all]
No TeX execution, auxiliary inputs, or file output. Coordinates are PDF pt
(72 pt/in), from the top-left; bounding boxes are font metrics, not ink boxes.
"""
from __future__ import annotations

import argparse
import re
import statistics as st
import sys
import unicodedata as ud
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

try:
    import pymupdf as fitz
except ImportError:
    sys.exit("需要现有 Python 环境中的 PyMuPDF（pymupdf）。")

WORD = re.compile(r"[a-z0-9]+")
CITE = re.compile(r"\[\s*\d+(?:[\s,;–-]+\d+)*\s*\]")
FIG_REF = re.compile(r"\b(fig(?:ure)?s?|tables?|sec(?:tion)?s?)\.?\s+(?:[ivxlcdm]+(?:[-–][a-z0-9]+)?|\d+(?:\.\d+)*[a-z]?)(?=\s*[,.;:)]|\s|$)", re.I)
ONE = re.compile(r"[('‘“\"]*[A-Za-z][A-Za-z0-9]*(?:[-–'’][A-Za-z0-9]+)*(?:\+\+)?[\s)'’”\",.;:!?]*")
TABLE = re.compile(r"^\s*table\s+(iv|iii|ii|i|[1-9]\d*|[vx][ivx]*)\b\s*(?:[.:–—-]|$)", re.I)
EQ_NUMBER = re.compile(r"\(\s*\d+[a-z]?\s*\)$", re.I)
DISPLAY = {'equation', 'align', 'alignat', 'gather', 'multline', 'flalign', 'displaymath', 'eqnarray'}
SKIP = {'table', 'figure', 'tablehere', 'figurehere', 'algorithm', 'algorithmic', 'tabular', 'tabularx', 'IEEEkeywords', 'keywords', 'verbatim', 'lstlisting', 'titlingpage', 'titlepage'}
LISTS = {'enumerate', 'itemize', 'description', 'IEEEenumerate', 'IEEEitemize', 'IEEEdescription'}
EVENT = re.compile(r"\n[ \t]*\n(?:[ \t]*\n)*|\\(begin|end)\s*\{([\w*]+)\}|\\(section|subsection|subsubsection|paragraph|subparagraph|item|par|bibliography|printbibliography)\b\*?|\\\[|(?<!\\)\$\$")
INLINE = re.compile(r"(?<!\\)\$(?:\\.|[^$\\])*\$|\\\(.*?\\\)", re.S)
MACRO = re.compile(r"\\([a-zA-Z]+)\*?|\\(.)", re.S)
DIMEN = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*(?:filll|fill|fil|pt|bp|in|mm|cm|em|ex|sp)?"
LAYOUT_ASSIGN = re.compile(r"\\(?:parfillskip|parskip|parindent|baselineskip|leftskip|rightskip|spaceskip|xspaceskip|looseness|(?:pre)?tolerance|emergencystretch|clubpenalty|widowpenalty)\b\s*=?\s*" + DIMEN + r"(?:\s*(?:plus|minus)\s*" + DIMEN + r")*\s*(?:\\relax\b)?")
REMOVE_ARG = {'label', 'footnote', 'footnotetext', 'thanks', 'index', 'setlength', 'addtolength', 'vspace', 'hspace', 'enlargethispage', 'input', 'include', 'includegraphics', 'bibliographystyle', 'title', 'author', 'IEEEpubid', 'IEEEoverridecommandlockouts', 'texorpdfstring'}
MATH_FONT = re.compile(r"^(?:CM(?:MI|SY|R|BX|EX)|MS[AB][AM]|LM(?:Math|Roman)|STIX|LatinModernMath|XITS|Math)", re.I)


def norm(text):
    return ''.join(c for c in ud.normalize('NFKD', text).casefold() if not ud.combining(c))


def words(text):
    return WORD.findall(norm(text))


def latex_group(text, start, left, right):
    """Return group contents and next offset; leave the input unchanged if missing."""
    i = start
    while i < len(text) and text[i].isspace():
        i += 1
    if i == len(text) or text[i] != left:
        return '', start
    lo, depth = i + 1, 1
    i += 1
    while i < len(text):
        if text[i] == '\\':
            i += 2
            continue
        if text[i] == left:
            depth += 1
        elif text[i] == right:
            depth -= 1
            if not depth:
                return text[lo:i], i + 1
        i += 1
    return '', start


def prose(tex):
    # Control characters mark omitted display/inline math without introducing words.
    tex = LAYOUT_ASSIGN.sub(' ', INLINE.sub(' \x02 ', tex))
    out, pos = [], 0
    for m in MACRO.finditer(tex):
        if m.start() < pos:
            continue
        out.append(tex[pos:m.start()])
        pos = m.end()
        cmd, symbol = m.groups()
        if cmd in REMOVE_ARG or cmd in {'href', 'textcolor', 'colorbox'} or cmd and (
            cmd.lower().startswith('cite') or cmd in {'ref', 'autoref', 'eqref', 'cref', 'Cref', 'pageref', 'nameref'}
        ):
            while (end := latex_group(tex, pos, '[', ']')[1]) > pos:
                pos = end
            pos = latex_group(tex, pos, '{', '}')[1]
            if cmd in {'setlength', 'addtolength'}:
                pos = latex_group(tex, pos, '{', '}')[1]
            out.append(' ')
        elif cmd in {'LaTeX', 'TeX', 'ss', 'ae', 'oe', 'i', 'j'}:
            out.append(cmd)
        elif cmd in {'noindent', 'indent', 'maketitle', 'normalfont', 'small', 'footnotesize', 'centering', 'textbf', 'textit', 'emph', 'texttt', 'textsc', 'mbox', 'url'}:
            pass
        elif symbol in ("'", '`', '"', '^', '~', '-', '=', '.'):
            pass
        else:
            out.append(symbol if symbol in ('&', '%', '+', '#', '_') else ' ')
    out.append(tex[pos:])
    return ''.join(out).translate(str.maketrans({'{': '', '}': '', '~': ' ', '\x03': ' '}))


@dataclass
class Paragraph:
    line: int
    kind: str
    tokens: list[str]
    display_end: bool
    inline_end: bool


def tex_paragraphs(text):
    # A comment-only line does not terminate a TeX paragraph; preserve line numbers.
    text = re.sub(r"(?m)(?<!\\)%[^\n]*", '\x03', text)
    start = re.search(r"\\begin\s*\{document\}", text)
    warnings = []
    if not start:
        warnings.append('未找到 document 起点，按 TeX 片段尝试。')
    elif re.search(r"\\(?:input|include)\b", text[start.end():]):
        warnings.append('检测到分文件命令；不会读取子文件。')
    pos = start.end() if start else 0
    paras, headings, buf = [], set(), []
    area, stack, contributions = '正文', [], False

    def push(offset, chunk):
        if chunk.strip(' \t\n\r\x03'):
            leading = len(chunk) - len(chunk.lstrip(' \t\n\r\x03'))
            buf.append((offset + leading, chunk))

    def flush():
        nonlocal contributions
        if not buf:
            return
        raw = ' '.join(s for _, s in buf)
        source_line = text.count('\n', 0, buf[0][0]) + 1
        buf.clear()
        plain = prose(raw)
        tokens = words(plain)
        if not tokens:
            return
        if (area != '摘要' and not stack and len(tokens) <= 8
                and re.fullmatch(r"\s*(?:\\noindent\s*)?\\textbf\s*\{[^{}]+\}\s*[.:]?\s*", raw)):
            headings.add(' '.join(tokens))
            contributions = 'contributions' in tokens or 'contribution' in tokens
            return
        terminal = plain.rstrip(' \t\n\r.,:;!?)”’]')
        paras.append(Paragraph(source_line, stack[-1] if stack else area, tokens,
                               terminal.endswith('\x01'), terminal.endswith('\x02')))

    while (event := EVENT.search(text, pos)):
        push(pos, text[pos:event.start()])
        pos = event.end()
        action, env, cmd = event.groups()
        if env:
            name = env.rstrip('*')
            if action == 'begin' and name in DISPLAY | SKIP:
                end = re.compile(r"\\end\s*\{" + re.escape(env) + r"\}").search(text, pos)
                if not end:
                    warnings.append(f'未找到环境 {env} 的终止。')
                    break
                if name in DISPLAY:
                    push(event.start(), ' \x01 ')
                pos = end.end()
                continue
            if name in {'thebibliography', 'document'} and (name != 'document' or action == 'end'):
                flush()
                break
            if name == 'abstract' or name in LISTS:
                flush()
                if name == 'abstract':
                    area = '摘要' if action == 'begin' else '正文'
                elif action == 'begin':
                    stack.append('贡献' if contributions else '列表项')
                elif stack:
                    stack.pop()
                    contributions = False
        elif cmd in {'bibliography', 'printbibliography'}:
            flush()
            break
        elif cmd:
            flush()
            if cmd != 'par':
                pos = latex_group(text, pos, '[', ']')[1]
            if cmd not in {'par', 'item'}:
                heading, pos = latex_group(text, pos, '{', '}')
                hs = words(prose(heading))
                headings.add(' '.join(hs))
                if cmd == 'section':
                    area = '致谢' if any(x.startswith('acknowledg') for x in hs) else '正文'
        elif event[0].startswith(('$', '\\')):
            closer = r'\]' if event[0] == r'\[' else '$$'
            end = text.find(closer, pos)
            if end < 0:
                warnings.append('发现未闭合的显示公式。')
                break
            push(event.start(), ' \x01 ')
            pos = end + len(closer)
        else:
            flush()
    else:
        push(pos, text[pos:])
    flush()
    return paras, headings, warnings


@lru_cache(maxsize=64)
def family(font):
    font = font.split('+')[-1].casefold()
    return re.sub(r"[-,]?(?:regular|regu|roman|medi|medium|bold|italic|ital|oblique|psmt|mt)+$", '', font)


@dataclass
class Span:
    text: str
    font: str
    size: float
    y: float
    box: tuple

    @property
    def x0(self):
        return self.box[0]

    @property
    def x1(self):
        return self.box[2]


@dataclass
class Row:
    page: int
    col: int
    y: float
    spans: list[Span]
    prose: str = ''
    words: list[str] = field(default_factory=list)
    prose_right: float = 0.0
    fragment: bool = False

    @property
    def x0(self):
        return min(s.x0 for s in self.spans)

    @property
    def x1(self):
        return max(s.x1 for s in self.spans)

    @property
    def y1(self):
        return max(s.box[3] for s in self.spans)

    @property
    def key(self):
        return self.page, self.col, self.y

    @property
    def text(self):
        return joined(self.spans)


def joined(spans):
    out, previous = [], None
    for s in sorted(spans, key=lambda s: s.x0):
        if previous is not None and not (previous.text[-1:].isspace() or s.text[:1].isspace()):
            if s.x0 - previous.x1 > max(0.85, 0.13 * s.size):
                out.append(' ')
        out.append(s.text)
        previous = s
    return ''.join(out).strip()


def loc(row):
    return f'第{row.page}页{"左右"[row.col]}栏 y={row.y:.2f}'


def mode(values):
    if not values:
        raise ValueError('缺少足够的文字行，无法标定双栏。')
    key, count = Counter(round(v * 2) / 2 for v in values).most_common(1)[0]
    if count < 3:
        raise ValueError('找不到重复的正文栏边，无法标定双栏。')
    return st.median(v for v in values if abs(v - key) <= 0.6)


def pdf_rows(doc):
    raw, weights = [], Counter()
    tables = defaultdict(list)
    for page in doc:
        if page.rotation or abs(page.rect.width - doc[0].rect.width) > 1 or abs(page.rect.height - doc[0].rect.height) > 1:
            raise ValueError('仅支持等尺寸、无旋转的双栏页面。')
        lines = []
        for b in page.get_text('dict', flags=fitz.TEXTFLAGS_DICT & ~fitz.TEXT_PRESERVE_IMAGES)['blocks']:
            for ln in b.get('lines', []):
                if ln['dir'][0] < 0.99:
                    continue
                spans = [Span(s['text'], s['font'], s['size'], s['origin'][1], s['bbox'])
                         for s in ln['spans'] if s['text']]
                if not spans or not any(s.text.strip() for s in spans):
                    continue
                lines.append(spans)
                text = ''.join(s.text for s in spans).strip()
                if (mt := TABLE.match(text)) and max(s.size for s in spans) <= 9.3:
                    tables[page.number + 1].append((mt[1].upper(), spans))
                for s in spans:
                    if 9.3 <= s.size <= 11.1:
                        weights[family(s.font), round(s.size, 1)] += sum(c.isascii() and c.isalpha() for c in s.text)
        raw.append(lines)
    if not weights or weights.most_common(1)[0][1] < 120:
        raise ValueError('没有足够的 IEEE 正文文字层；不做 OCR 或猜测。')
    fam, size = weights.most_common(1)[0][0]
    mid = doc[0].rect.width / 2

    def primary(s):
        return family(s.font) == fam and abs(s.size - size) <= 0.42

    bounds = []
    for col in range(2):
        pairs = [(ss[0].x0, max(s.x1 for s in ss)) for page in raw for ss in page
                 if (ss[0].x0 >= mid) == bool(col) and any(primary(s) for s in ss)]
        pairs = [(a, b) for a, b in pairs if 0.25 * mid < b - a < 0.97 * mid]
        bounds.append((mode([a for a, _ in pairs]), mode([b for _, b in pairs])))
    if not (bounds[0][0] < bounds[0][1] < bounds[1][0] < bounds[1][1]) or any(b - a < mid * 0.6 for a, b in bounds):
        raise ValueError('正文位置不符合两条可识别的 IEEE 栏。')

    rows = []
    for page, lines in enumerate(raw, 1):
        in_column = [[], []]
        for spans in lines:
            for s in spans:
                col = int(s.x0 >= mid)
                a, b = bounds[col]
                if a - 3 <= s.x0 < b + 8 and s.x1 <= b + 16:
                    in_column[col].append(s)
        for col, spans in enumerate(in_column):
            grouped = []
            for s in sorted(spans, key=lambda s: s.y):
                if grouped and s.y - grouped[-1].y <= 0.55:
                    grouped[-1].spans.append(s)
                else:
                    grouped.append(Row(page, col, s.y, [s]))
            for row in grouped:
                row.y = st.median(s.y for s in row.spans if primary(s)) if any(primary(s) for s in row.spans) else st.median(s.y for s in row.spans)
            rows.extend(grouped)
    return rows, bounds, primary, fam, size, tables


def pdf_body(rows, bounds, primary, fam, size, headings):
    refs = next((row for row in rows if words(row.text) in (['references'], ['bibliography'])), None)
    abstract = next((row for row in rows if row.page == 1 and re.match(r"abstract\s*[:–—-]", row.text, re.I)), None)
    in_abstract = False
    body, equations = [], []
    for row in rows:
        if refs and row.key >= refs.key:
            break
        if row.page == 1 and abstract and row.y < abstract.y - 1.0:
            continue
        text = row.text
        if row is abstract:
            in_abstract = True
        if (in_abstract and (row.col != abstract.col or row.page != abstract.page or
                re.match(r"(?:index terms|keywords)\b", text, re.I))):
            in_abstract = False
        lead = re.sub(r"^\s*(?:[IVXLCDM]+|[A-Z]|\d+)\.\s+", '', text)
        if ' '.join(words(lead)) in headings:
            in_abstract = False
            continue
        if TABLE.match(text) or re.match(r"^fig\.\s*\d+\s*[.:]", text, re.I):
            continue
        if re.match(r"^\s*(?:[IVX]+\.\s+)?[A-Z][A-Z\s-]{4,}$", text) and len(words(text)) <= 9:
            continue
        ss = [s for s in row.spans if primary(s) or (
            in_abstract and family(s.font) == fam and abs(s.size - (size - 1.0)) < 0.3)]
        raw = joined(ss)
        raw = re.sub(r"^\s*(?:abstract\s*[:–—-]|\d+[.)]\s+|[•▪]\s*)", '', raw, flags=re.I)
        raw = FIG_REF.sub(r'\1', CITE.sub(' ', raw))
        raw = re.sub(r"\(\s*\d+[a-z]?\s*\)", ' ', raw)
        row.prose, row.words = raw, words(raw)
        row.prose_right = max((s.x1 for s in ss if any(c.isalnum() for c in s.text)), default=0)
        edge = bounds[row.col][1]
        right_label = joined(s for s in row.spans if s.x0 >= edge - 26)
        if (EQ_NUMBER.search(text) and row.x1 >= edge - 3 and (
                not any(any(c.isalpha() for c in s.text) for s in ss)
                or (EQ_NUMBER.fullmatch(right_label) and row.x0 > bounds[row.col][0] + 12
                    and any(MATH_FONT.match(s.font) and family(s.font) != fam for s in row.spans)))):
            equations.append(row)
            continue
        if row.words and any(c.isalpha() for c in raw):
            body.append(row)
    # A single printed inline formula can put super/subscripts in separate PDF rows.
    nearby = defaultdict(list)
    for row in rows:
        nearby[row.page, row.col].append(row)
    for row in body:
        ext = [s for peer in nearby[row.page, row.col] if peer is not row and 0.55 < abs(peer.y - row.y) <= 4
               for s in peer.spans if s.size < size - 1.2 and family(s.font) != fam and MATH_FONT.match(s.font)]
        row.spans.extend(ext)
    return body, equations, refs


@dataclass
class Match:
    paragraph: Paragraph
    row: Row | None
    covered_rows: list[int]
    quality: float
    note: str = ''
    equation: Row | None = None


def align(paras, body, equations):
    source, cuts = [], [0]
    for p in paras:
        source.extend(p.tokens)
        cuts.append(len(source))
    vocab = set(source)
    pdf, owner = [], []
    for rid, row in enumerate(body):
        ts = row.words[:]
        if rid and ts and pdf and re.search(r"[-\xad]\s*$", body[rid - 1].prose):
            merged = pdf[-1] + ts[0]
            if merged in vocab and len(merged) >= 5:
                pdf.pop()
                owner.pop()
                ts[0] = merged
                row.fragment = True
        pdf.extend(ts)
        owner.extend([rid] * len(ts))
    hit = {}
    for a, b, n in SequenceMatcher(None, source, pdf, autojunk=False).get_matching_blocks():
        hit.update((a + i, b + i) for i in range(n))
    source_at = {j: i for i, j in hit.items()}
    matches = []
    for p, a, b in zip(paras, cuts, cuts[1:]):
        found = [hit[i] for i in range(a, b) if i in hit]
        quality = len(found) / (b - a)
        rids = sorted(set(owner[k] for k in found))
        terminal = hit.get(b - 1)
        tail_size = min(7, b - a)
        tail_hits = sum(i in hit for i in range(b - tail_size, b))
        row = body[rids[-1]] if rids else None
        eqs = [e for e in equations if row and e.key[:2] == row.key[:2] and abs(e.y - row.y) <= 33]
        eq = min(eqs, key=lambda e: abs(e.y - row.y), default=None)
        if p.display_end:
            following = [e for e in eqs if e.y > row.y]
            eq = min(following, key=lambda e: e.y, default=None)
        reason = ''
        if terminal is None or quality < 0.63 or tail_hits < max(1, tail_size - 2):
            reason = '段尾未可靠对齐'
        elif any(any(c.isalpha() for c in t) for t in pdf[terminal + 1:bisect_right(owner, owner[terminal])]):
            reason = '同一末行还有未解释的文字'
        elif terminal + 1 < len(owner) and row and owner[terminal + 1] != owner[terminal]:
            next_row = body[owner[terminal + 1]]
            if (source_at.get(terminal + 1, -1) < b and next_row.key[:2] == row.key[:2]
                    and next_row.y - row.y < 14 and not p.display_end):
                reason = '下一行仍有未对齐文字'
        if not reason and p.inline_end and row and not any(
            MATH_FONT.match(s.font) and s.x1 > row.prose_right + 0.4 for s in row.spans
        ):
            reason = '尾随行内数学，末行需复核'
        matches.append(Match(p, row, rids, quality, reason, eq))
    return matches


def bottom_baseline(body, height, last_page):
    deepest = {}
    for r in body:
        if r.page != last_page and 0.85 * height <= r.y <= 0.95 * height:
            deepest[r.page, r.col] = r
    clusters = []
    for r in deepest.values():
        cluster = [s for s in deepest.values() if abs(r.y - s.y) <= 0.8]
        if len(cluster) >= 2 and len({s.page for s in cluster}) >= 2:
            clusters.append(cluster)
    if not clusters:
        return None, None, []
    group = max(clusters, key=lambda rs: (len(rs), st.median(r.y for r in rs)))
    return st.median(r.y for r in group), st.median(r.y1 for r in group), group


def table_report(doc, tables, bounds, aligned, body):
    entries = [(page, spans) for page, ls in tables.items() for num, spans in ls if num in ('I', '1')]
    if not entries:
        print('表 I：未识别到可靠表号。')
    if len(entries) > 1:
        print('表 I：发现多个表号候选，逐个列出。')
    for page, ss in entries:
        y = st.median(s.y for s in ss)
        mid = doc[page - 1].rect.width / 2
        center = (min(s.x0 for s in ss) + max(s.x1 for s in ss)) / 2
        wide = abs(center - mid) < 0.14 * (bounds[0][1] - bounds[0][0])
        cols = {0, 1} if wide else {int(center >= mid)}
        known = [body[i] for i in sorted(aligned) if body[i].page == page and body[i].col in cols and body[i].y > y]
        first_body = min((r.y for r in known), default=doc[page - 1].rect.height)
        next_caption = min((st.median(s.y for s in spans) for _, spans in tables[page]
                            if min(s.y for s in spans) > y + 4 and (wide or int(spans[0].x0 >= mid) in cols)),
                           default=doc[page - 1].rect.height)
        limit = min(first_body, next_caption)
        left, right = bounds[min(cols)][0], bounds[max(cols)][1]
        rules = []
        for path in doc[page - 1].get_drawings():
            rect = path['rect']
            if y < rect.y0 < limit and rect.height <= 1.4 and rect.width >= 0.72 * (right - left) and rect.x0 >= left - 4 and rect.x1 <= right + 4:
                rules.append((rect.y0 + rect.y1) / 2)
        bottom = max(rules) if len(rules) >= 2 and max(rules) - min(rules) >= 5 else None
        print(f'表 I：第{page}页{"跨双栏" if wide else "单栏"}，表号 y={y:.2f}' +
              (f'，末道长横线 y={bottom:.2f}。' if bottom is not None else '，未确认表底横线。'))
        if bottom is not None:
            under = [r for r in known if r.y - 0.35 * (r.y1 - r.y) > bottom]
            if under:
                print('  同页表下：有正文，' + '；'.join(loc(next(r for r in under if r.col == c)) for c in sorted({r.col for r in under})) + '。')
            elif any(r.page == page and r.col in cols and r.y > bottom for r in body):
                print('  同页表下：有未对齐的疑似文字，不能确认是否正文。')
            else:
                print('  同页表下：未发现正文行。')
        else:
            print('  同页表后：无法可靠判定。')
        later = sorted({body[i].page for i in aligned if body[i].page > page})
        print('  后续页已对齐的正文：' + ('、'.join(map(str, later)) + '页。' if later else '未检出（不含致谢和文献）。'))


def reference_report(rows, refs, fam, target, pages, base, bottom):
    if target > pages:
        print(f'第{target}页文献：PDF 仅 {pages} 页。')
        return
    entries, entry = [], None
    for row in rows:
        if refs is None or row.key <= refs.key:
            continue
        text = row.text
        if not re.search(r"[a-zA-Z]", text) and not re.search(r"\d{2,}[^\d\s]\d+", text):
            continue
        if not any(family(s.font) == fam and s.text.strip() for s in row.spans):
            continue
        if (m := re.match(r"^\s*\[\s*(\d+)\s*\]", text)):
            entry = int(m[1])
        if row.page == target and entry is not None:
            entries.append((row, entry))
    if not entries:
        print(f'第{target}页文献：未识别到可靠的文献行（需 REFERENCES 与编号）。')
        return
    last = entries[-1]
    lowest = max(entries, key=lambda e: e[0].y1)
    items = [('阅读序末行', last), ('视觉最低行', lowest)] if lowest != last else [('阅读序末行也是视觉最低行', last)]
    for label, (r, number) in items:
        gap = '' if bottom is None else f'，距参照底边 {bottom - r.y1:+.2f} pt（{(bottom-r.y1)*25.4/72:+.2f} mm）'
        baseline_gap = '' if base is None else f'，与满栏基线差 {0.0 if abs(base-r.y)<0.005 else base-r.y:+.2f} pt'
        print(f'第{target}页文献 {label} [{number}]：{loc(r)}，字框下缘 {r.y1:.2f} pt{gap}{baseline_gap}。')


def spacing_report(doc, body, matches, fam, size):
    """Measure inter-word gaps between neighboring, same-baseline prose glyphs."""
    source = {rid: m.paragraph.line for m in matches if not m.note for rid in m.covered_rows}
    ends = {rid for m in matches if not m.note and not m.paragraph.display_end for rid in m.covered_rows[-1:]}
    indexes = defaultdict(list)
    for rid in sorted(source):
        r = body[rid]
        indexes[r.page, r.col].append(rid)
    coords = {key: [body[i].y for i in group] for key, group in indexes.items()}
    glyphs = defaultdict(list)
    for page in doc:
        mid = page.rect.width / 2
        layer = page.get_text('rawdict', flags=fitz.TEXTFLAGS_RAWDICT & ~fitz.TEXT_PRESERVE_IMAGES)
        for block in layer['blocks']:
            for raw in block.get('lines', []):
                if raw['dir'][0] < 0.99:
                    continue
                for s in raw['spans']:
                    eligible = family(s['font']) == fam and size - 1.42 <= s['size'] <= size + 0.42
                    for ch in s['chars']:
                        c = ch['c']
                        if c.isspace():
                            continue
                        x0, _, x1, _ = ch['bbox']
                        y = ch['origin'][1]
                        key = (page.number + 1, int(x0 >= mid))
                        ys = coords.get(key, ())
                        j = bisect_left(ys, y - 0.55)
                        if j < len(ys) and abs(y - ys[j]) <= 0.55:
                            rid = indexes[key][j]
                            if body[rid].x0 - 0.6 <= x0 and x1 <= body[rid].x1 + 0.6:
                                glyphs[rid].append((x0, x1, c, eligible))
    measured = []
    for rid, chars in glyphs.items():
        chars = sorted(set(chars))
        list_head = re.match(r"^\s*\d+[.)]\s+", body[rid].text) is not None
        gaps = []
        for j, (a, b) in enumerate(zip(chars, chars[1:])):
            if not a[3] or not b[3] or (list_head and j <= 3):
                continue
            if not (a[2].isalnum() or a[2] in ',.;:!?)]\u2019\u201d') or not (b[2].isalnum() or b[2] in '(\u2018\u201c'):
                continue
            if (gap := b[0] - a[1]) >= 1.1:
                gaps.append(gap)
        if len(gaps) >= 4:
            measured.append((rid, st.median(gaps), max(gaps), gaps))
    if not measured:
        print('词距：无足够的可测正文行。')
        return
    typical = st.median(g for _, _, _, gaps in measured for g in gaps)
    med_lim, max_lim = max(4.1, typical * 1.65), max(6.5, typical * 2.5)
    outliers = [x for x in measured if x[1] >= med_lim or x[2] >= max_lim]
    outliers.sort(key=lambda x: max(x[1] / med_lim, x[2] / max_lim), reverse=True)
    print(f'词距：测 {len(measured)} 行，常见词隙中位数 {typical:.2f} pt；明显候选 {len(outliers)} 行（该行中位数 ≥{med_lim:.2f} 或最大 ≥{max_lim:.2f} pt，至多列 10 行）。')
    for rid, median, peak, gaps in outliers[:10]:
        tip = '｜段尾' if rid in ends else ''
        print(f'  TeX:{source[rid]}｜{loc(body[rid])}{tip}｜{len(gaps)}处词隙，中位数 {median:.2f} / 最大 {peak:.2f} pt')


def report(doc, paras, headings, warnings, args):
    rows, bounds, primary, fam, size, tables = pdf_rows(doc)
    body, eqs, refs = pdf_body(rows, bounds, primary, fam, size, headings)
    matches = align(paras, body, eqs)
    base, empirical, supporting = bottom_baseline(body, doc[0].rect.height, len(doc))
    bottom = args.bottom_y if args.bottom_y is not None else empirical
    print(f'{len(doc)}页｜正文主字号约 {size:.1f} pt｜栏边 x=' + ' / '.join(f'{a:.2f}–{b:.2f}' for a, b in bounds) + ' pt')
    print('坐标从页顶/页左起算；右差=栏右界−字框右缘，底差=参照底边−字框下缘，正值是剩余距离。')
    if args.bottom_y is not None:
        print(f'版心底边：使用指定 PDF y={bottom:.2f} pt。')
    if base is not None:
        print(f'普通满栏实测（{len(supporting)}栏）：末基线 {base:.2f} pt，末行字框底 {empirical:.2f} pt；默认仅作底边参照，不等同模板标称线。')
    elif bottom is None:
        print('无法从多页校准普通满栏底边；可用 --bottom-y 指定模板底边。')
    for warning in warnings:
        print(f'注意：{warning}')
    needed = [m for m in matches if m.note]
    verified = [m for m in matches if not m.note and not m.paragraph.display_end]
    display_ends = [m for m in matches if m.paragraph.display_end]
    confirm = Counter(m.paragraph.kind for m in verified)
    census = '、'.join(f'{k} {v}' for k, v in confirm.items())
    print(f'TeX 段落 {len(paras)}：对齐文字末行 {len(verified)}（{census or "无"}），以显示公式终止 {len(display_ends)}，需复核 {len(needed)}（可能与公式项重叠）。')
    trusted = {i for m in matches if not m.note and m.paragraph.kind != '致谢' for i in m.covered_rows}
    table_report(doc, tables, bounds, trusted, body)
    reference_report(rows, refs, fam, args.ref_page, len(doc), base, bottom)
    print('段尾：TeX 行号是段落起点；单词须独占该物理行，不把断词残段、数字或带引用的一词行算作完整单词独行。')
    counts = Counter()
    for m in matches:
        p, r = m.paragraph, m.row
        label = f'TeX:{p.line} {p.kind}'
        where = loc(r) if r else '无 PDF 锚点'
        if m.note:
            print(f'  {label}｜{where}｜{m.note}（词对齐 {m.quality:.0%}）')
        if p.display_end:
            eq = loc(m.equation) if m.equation else '未定位显示行'
            print(f'  {label}｜以显示公式终止，不计文字末行｜{eq}')
            continue
        if m.note or r is None:
            continue
        text = ud.normalize('NFKC', r.text).replace('\xad', '')
        n = len(re.findall(r"[A-Za-z0-9]+(?:[-–'’][A-Za-z0-9]+)*", CITE.sub('', text)))
        a, b = bounds[r.col]
        right = b - r.x1
        used = (r.x1 - r.x0) / (b - a)
        one = ONE.fullmatch(text) is not None
        if one and r.fragment:
            flag = '断词余段'
        elif one and len(m.covered_rows) > 1:
            flag = '单词末行'
        elif one:
            flag = '单词整段'
        elif n <= args.short_words or used <= args.short_width:
            flag = '短行'
        else:
            flag = '正文尾'
        counts[flag] += 1
        if not args.all and flag == '正文尾':
            continue
        if args.ones and flag not in {'单词末行', '断词余段', '单词整段'}:
            continue
        gap = '未知' if bottom is None else f'{bottom - r.y1:+.2f}'
        near = '｜近公式' if m.equation else ('｜尾随行内数学' if p.inline_end else '')
        snippet = text if len(text) <= 85 else '…' + text[-84:]
        print(f'  {label}｜{where}｜{flag}，右差 {right:+.2f} / 底差 {gap} pt{near}｜{snippet}')
    explained = {i for m in matches for i in m.covered_rows if not m.note}
    unresolved = [r for i, r in enumerate(body) if i not in explained]
    if unresolved:
        print(f'未可靠归段的疑似正文 {len(unresolved)} 行（非结论）：')
        for r in unresolved[:len(unresolved) if args.all else 8]:
            tag = '｜单词候选' if ONE.fullmatch(ud.normalize('NFKC', r.text)) else ''
            print(f'  {loc(r)}{tag}｜{r.text[:80]}')
    print(f'已对齐：单词末行 {counts["单词末行"]}，断词余段 {counts["断词余段"]}，单词整段 {counts["单词整段"]}，其余短行 {counts["短行"]}。仅为排版诊断。')
    if args.spacing:
        spacing_report(doc, body, matches, fam, size)


def main():
    ap = argparse.ArgumentParser(description='只读核对 IEEE 双栏 PDF 的段尾、表 I 与指定页文献底边。')
    ap.add_argument('pdf', type=Path)
    ap.add_argument('--tex', required=True, type=Path, help='对应版本的 main.tex；不会执行或展开子文件。')
    modes = ap.add_mutually_exclusive_group()
    modes.add_argument('--all', action='store_true', help='列出全部段尾，包括公式终止；默认只列短行和需复核项。')
    modes.add_argument('--ones', action='store_true', help='只详列单词行、断词余段、公式终止和需复核项。')
    modes.add_argument('--short', action='store_true', help='列出短行、公式终止和需复核项（默认）。')
    ap.add_argument('--spacing', action='store_true', help='另外测量视觉词距，列出明显拉伸的正文行。')
    ap.add_argument('--short-words', type=int, default=3, help='短行阈值之一，默认不超过 3 个词。')
    ap.add_argument('--short-width', type=float, default=0.25, help='短行阈值之一，默认不超过栏宽的 0.25。')
    ap.add_argument('--bottom-y', type=float, help='用已知的模板版心底边（距页顶的 PDF pt）替代实测字框参照。')
    ap.add_argument('--ref-page', type=int, default=6, help='文献位置目标页，默认第 6 页。')
    args = ap.parse_args()
    if args.ref_page < 1 or args.short_words < 1 or not 0 < args.short_width <= 1:
        ap.error('页码、短行阈值必须为正，宽度比例须在 (0, 1]。')
    sys.stdout.reconfigure(errors='backslashreplace')
    try:
        paragraphs, headings, warnings = tex_paragraphs(args.tex.read_text(encoding='utf-8-sig'))
        if not paragraphs:
            raise ValueError('未识别到源码正文段落。')
        with fitz.open(args.pdf) as doc:
            if not doc.is_pdf or doc.needs_pass or not len(doc):
                raise ValueError('需要未加密、有页面的有效 PDF。')
            if args.bottom_y is not None and not 0 < args.bottom_y <= doc[0].rect.height:
                raise ValueError('--bottom-y 超出页面坐标范围。')
            report(doc, paragraphs, headings, warnings, args)
    except (ValueError, OSError, RuntimeError) as e:
        ap.exit(2, f'诊断失败：{e}\n')


if __name__ == '__main__':
    main()
