"""Revise the supplied editable PAMF diagram and its existing vector PDF.

Usage: python revise_pamf_figure.py INPUT.svg INPUT.pdf OUTPUT.svg OUTPUT.pdf
The input PDF is edited in place geometrically, preserving the original vector
artwork and gradients; text objects at the four named labels are replaced.
"""
from pathlib import Path
import re
import sys

import fitz

if len(sys.argv) != 5:
    raise SystemExit(__doc__)
svg_in, pdf_in, svg_out, pdf_out = map(Path, sys.argv[1:])
assert svg_in.resolve() != svg_out.resolve()
assert pdf_in.resolve() != pdf_out.resolve()

svg = svg_in.read_text(encoding='utf-8')

def edit_group(group_id, edit):
    global svg
    pattern = r'<g id="' + re.escape(group_id) + r'"(?: [^>]*)?>.*?</g>'
    matches = list(re.finditer(pattern, svg, flags=re.DOTALL))
    assert len(matches) == 1, (group_id, len(matches))
    match = matches[0]
    replacement = edit(match.group())
    svg = svg[:match.start()] + replacement + svg[match.end():]

def replace_once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new, 1)

def joint(group):
    return replace_once(group, '>joint160</text>',
                        '>z ∈ ℝ<tspan baseline-shift="super" font-size="10">160</tspan></text>')

edit_group('joint160', joint)
for group_id, before, after, title in (
    ('gain-sig', 'sig', 'S', 'Per-coordinate gate g_S = 0.2 tanh(a_S)'),
    ('gain-pa', 'pa', 'PA', 'Per-coordinate gate g_PA = tanh(a_PA)'),
    ('gain-ref', 'ref', 'R', 'Per-coordinate gate g_R = tanh(a_R)'),
):
    def rename(group, before=before, after=after, title=title):
        group = replace_once(group, '>' + before + '</tspan>', '>' + after + '</tspan>')
        group, count = re.subn(r'<title>.*?</title>', '<title>' + title + '</title>', group, count=1)
        assert count == 1
        return group
    edit_group(group_id, rename)
assert 'I/Q circularity ρ' in svg
svg_out.write_text(svg, encoding='utf-8')

doc = fitz.open(pdf_in)
assert len(doc) == 1
page = doc[0]
words = page.get_text('words')
labels = {}
for old in ('joint160', 'gsig', 'gpa', 'gref'):
    hits = [w for w in words if w[4] == old]
    assert len(hits) == 1, (old, hits)
    labels[old] = fitz.Rect(hits[0][:4])
    page.add_redact_annot(labels[old] + (-0.2, -0.2, 0.2, 0.2), fill=(1, 1, 1), cross_out=False)
page.apply_redactions(images=0, graphics=0, text=0)
color = (32 / 255, 55 / 255, 78 / 255)

for old, subscript in (('gsig', 'S'), ('gpa', 'PA'), ('gref', 'R')):
    box = labels[old]
    size, sub_size = 10.0, 6.9
    base_width = fitz.get_text_length('g', fontname='heit', fontsize=size)
    sub_width = fitz.get_text_length(subscript, fontname='helv', fontsize=sub_size)
    x = (box.x0 + box.x1 - base_width - sub_width) / 2
    baseline = box.y1 - 2.5
    page.insert_text((x, baseline), 'g', fontname='heit', fontsize=size, color=color)
    page.insert_text((x + base_width, baseline + 1.8), subscript, fontname='helv', fontsize=sub_size, color=color)

box = labels['joint160']
font_file = 'C:/Windows/Fonts/cambria.ttc'
font = fitz.Font(fontfile=font_file)
assert all(font.has_glyph(ord(c)) for c in 'z ∈ ℝ160')
base, superscript = 'z ∈ ℝ', '160'
base_size, super_size = 10.5, 6.6
base_width = font.text_length(base, fontsize=base_size)
super_width = font.text_length(superscript, fontsize=super_size)
x = (box.x0 + box.x1 - base_width - super_width) / 2
baseline = box.y1 - 2.2
page.insert_text((x, baseline), base, fontname='pamfmath', fontfile=font_file,
                 fontsize=base_size, color=color)
page.insert_text((x + base_width, baseline - 4.0), superscript, fontname='pamfmath',
                 fontfile=font_file, fontsize=super_size, color=color)
doc.save(pdf_out, garbage=4, deflate=True)
doc.close()

result = fitz.open(pdf_out)
extracted = result[0].get_text()
assert all(old not in extracted for old in ('joint160', 'gsig', 'gpa', 'gref'))
assert 'circularity' in extracted
assert len(result[0].get_images()) == 0
print('Updated SVG and vector PDF:', svg_out, pdf_out)
