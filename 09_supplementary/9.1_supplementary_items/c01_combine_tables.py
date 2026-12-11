"""Combine Tables S1–S14 into the files for submission, as three-line tables (top rule, rule under the header, bottom rule;
no vertical or inner lines):

  tables/Supplementary_Tables.docx   one table per page, A4 landscape, Times New Roman, title above and note below
  tables/Supplementary_Tables.xlsx   a Contents sheet and one sheet per table ('Table S1' ... 'Table S14')

Table contents come from tables/Table_S{n}.csv (written by t01–t05, t07, t08). Titles and notes are parsed from the
'## Supplementary Tables' section of Supplementary_Information.md, so the legends have a single source.
Supplementary Table n in the manuscript and the SI is Table S{n} here.
"""
import re

from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter
from sstyle import *

FONT = 'Times New Roman'

# ---------------- titles and notes from the SI
si = (SUP / 'Supplementary_Information.md').read_text()
sec = si[si.index('## Supplementary Tables'):si.index('## Supplementary Data')]
blocks = re.split(r'^### Supplementary Table (\d+) \| (.+)$', sec, flags=re.M)[1:]
LEG = {}
for k in range(0, len(blocks), 3):
    n, title, body = int(blocks[k]), blocks[k + 1].strip(), blocks[k + 2]
    lines = [ln.strip() for ln in body.split('\n') if ln.strip() and ln.strip() != '---']
    lines = [re.sub(r'\*\*|`', '', ln) for ln in lines]
    LEG[n] = (title, [('bullet', ln[2:]) if ln.startswith('- ') else ('para', ln) for ln in lines])
NT = len(LEG)
assert sorted(LEG) == list(range(1, NT + 1)) and NT == 14, sorted(LEG)
assert all((TAB / f'Table_S{n}.csv').exists() for n in LEG)


def nice(v):
    v = str(v)
    if v in ('True', 'False'):
        return 'Yes' if v == 'True' else 'No'
    return re.sub(r'(^|[\s(])-(?=\d|\.\d)', r'\1−', v)       # typographic minus for negative numbers


def load(n):
    d = pd.read_csv(TAB / f'Table_S{n}.csv', dtype=str, keep_default_na=False)
    return d, d.apply(lambda c: c.map(nice))


# ---------------- Word
doc = Document()
st = doc.styles['Normal']
st.font.name = FONT; st.font.size = Pt(9)
st.element.rPr.rFonts.set(qn('w:eastAsia'), FONT)
st.paragraph_format.space_after = Pt(0)
s0 = doc.sections[0]
s0.orientation = WD_ORIENT.LANDSCAPE; s0.page_width, s0.page_height = Mm(297), Mm(210)
for m in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
    setattr(s0, m, Mm(15))
TEXT_W = 297 - 30


def rule(sz):
    return {'val': 'single', 'sz': str(sz), 'space': '0', 'color': '000000'}


def set_borders(el, tag, spec):
    """spec: {'top': rule|None, ...}; None = no line."""
    b = OxmlElement(tag)
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        if side not in spec and tag == 'w:tcBorders' and side.startswith('inside'):
            continue
        e = OxmlElement(f'w:{side}')
        r = spec.get(side)
        if r is None:
            e.set(qn('w:val'), 'nil')
        else:
            for k, v in r.items():
                e.set(qn(f'w:{k}'), v)
        b.append(e)
    el.append(b)


def run(p, text, bold=False, size=None, italic=False):
    """Add text; '10^-6' is written as 10 with a superscript exponent."""
    for k, part in enumerate(re.split(r'10\^([-−]?\d+)', text)):
        if k % 2:
            r = p.add_run('10'); r.bold = bold
            if size:
                r.font.size = Pt(size)
            part = part.replace('-', '−')
        r = p.add_run(part); r.bold = bold; r.italic = italic
        r.font.superscript = bool(k % 2)
        if size:
            r.font.size = Pt(size)


for n in range(1, NT + 1):
    title, notes = LEG[n]
    raw, d = load(n)
    p = doc.add_paragraph(); p.paragraph_format.space_after = Pt(4)
    run(p, f'Table S{n}. ', bold=True, size=10); run(p, title, size=10)

    t = doc.add_table(rows=1 + len(d), cols=d.shape[1])
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tblPr = t._tbl.tblPr
    set_borders(tblPr, 'w:tblBorders', {'top': rule(12), 'bottom': rule(12)})   # 1.5-pt top and bottom rules
    mar = OxmlElement('w:tblCellMar')
    for side, w in (('left', 57), ('right', 57), ('top', 20), ('bottom', 20)):
        e = OxmlElement(f'w:{side}'); e.set(qn('w:w'), str(w)); e.set(qn('w:type'), 'dxa'); mar.append(e)
    tblPr.append(mar)

    # column widths proportional to content length (header words count less), within the text width
    L = np.array([max([len(w) for w in str(c).split()] + [len(str(c)) * 0.45] + d[c].str.len().tolist()) for c in d.columns], float)
    L = np.clip(L, 6, 60)
    W = L / L.sum() * min(TEXT_W, max(90, L.sum() * 2.0))
    left = [j == 0 or d[c].str.len().median() > 22 for j, c in enumerate(d.columns)]
    for j, gc in enumerate(t._tbl.tblGrid.findall(qn('w:gridCol'))):   # fixed layout reads the grid widths
        gc.set(qn('w:w'), str(int(Mm(W[j]).twips)))

    for i in range(1 + len(d)):
        row = t.rows[i]
        if i == 0:                                     # header row repeats on each page
            trPr = row._tr.get_or_add_trPr(); h = OxmlElement('w:tblHeader'); h.set(qn('w:val'), 'true'); trPr.append(h)
        for j in range(d.shape[1]):
            cell = row.cells[j]; cell.width = Mm(W[j])
            txt = d.columns[j] if i == 0 else d.iat[i - 1, j]
            cp = cell.paragraphs[0]
            cp.alignment = WD_ALIGN_PARAGRAPH.LEFT if left[j] else WD_ALIGN_PARAGRAPH.CENTER
            run(cp, txt, bold=(i == 0), size=8)
            if i == 0:                                 # 0.75-pt rule under the header
                set_borders(cell._tc.get_or_add_tcPr(), 'w:tcBorders', {'top': rule(12), 'bottom': rule(6)})

    for kind, txt in notes:
        q = doc.add_paragraph(); q.paragraph_format.space_before = Pt(2)
        run(q, ('• ' if kind == 'bullet' else '') + txt, size=8)
        if kind == 'bullet':
            q.paragraph_format.left_indent = Mm(4)
    if n < NT:
        doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

out_d = TAB / 'Supplementary_Tables.docx'
doc.save(out_d)

# ---------------- Excel
TOP, MID = Side(style='medium'), Side(style='thin')
out_x = TAB / 'Supplementary_Tables.xlsx'
with pd.ExcelWriter(out_x, engine='openpyxl') as xw:
    pd.DataFrame({'Table': [f'Table S{n}' for n in LEG], 'Title': [LEG[n][0] for n in LEG]}).to_excel(xw, sheet_name='Contents', index=False)
    for n in range(1, NT + 1):
        title, notes = LEG[n]
        _, d = load(n)
        sh = f'Table S{n}'
        SUP_ = str.maketrans('-−0123456789', '⁻⁻⁰¹²³⁴⁵⁶⁷⁸⁹')
        d = d.apply(lambda c: c.map(lambda v: re.sub(r'10\^([-−]?\d+)', lambda m: '10' + m.group(1).translate(SUP_), v)))
        d.to_excel(xw, sheet_name=sh, index=False, startrow=2)
        ws = xw.sheets[sh]; ws.sheet_view.showGridLines = False
        ws.cell(row=1, column=1, value=f'Table S{n}. {title}').font = Font(name=FONT, bold=True, size=11)
        last = 3 + len(d)
        for r in range(3, last + 1):
            for j in range(1, d.shape[1] + 1):
                c = ws.cell(row=r, column=j)
                c.font = Font(name=FONT, size=10, bold=(r == 3))
                c.alignment = Alignment(wrap_text=True, vertical='top', horizontal='left' if j == 1 else 'center')
                c.border = Border(top=TOP if r == 3 else None, bottom=MID if r == 3 else (TOP if r == last else None))
        for k, (kind, txt) in enumerate(notes):
            c = ws.cell(row=last + 2 + k, column=1, value=('• ' if kind == 'bullet' else '') + txt)
            c.font = Font(name=FONT, size=9)
        for j, col in enumerate(d.columns, start=1):
            w = max([len(str(col)) * 0.6] + [len(v) for v in d[col]]) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(max(w, 10), 60)
    ws = xw.sheets['Contents']; ws.column_dimensions['A'].width = 11; ws.column_dimensions['B'].width = 110
    for r in ws.iter_rows():
        for c in r:
            c.font = Font(name=FONT, size=10, bold=(c.row == 1)); c.border = Border()
    for j in (1, 2):
        ws.cell(row=1, column=j).border = Border(top=TOP, bottom=MID)
        ws.cell(row=NT + 1, column=j).border = Border(bottom=TOP)
print('wrote', out_d, out_x)
