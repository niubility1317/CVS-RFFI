"""Remove decorative figure headings and translate the original comparison plot.

The supplied plot is embedded unchanged; white masks replace only text outside the
plotting region. Data markers, error bars, axis ticks and their colors remain intact.
"""
from pathlib import Path
import os
import re

import fitz

ROOT = Path(__file__).resolve().parent / 'figures'

# Rectangles in the existing PDF coordinate system. No data elements are covered.
overlays = {
    'ground_to_space_overview': ((0, 0, 990, 30), (229/255, 239/255, 247/255)),
    'pamf_network_selected': ((16, 15, 70, 40), (1, 1, 1)),
    'dura_network_selected': ((14, 12, 96, 37), (1, 1, 1)),
}
for stem, (box, color) in overlays.items():
    path = ROOT / (stem + '.pdf')
    doc = fitz.open(path)
    doc[0].draw_rect(fitz.Rect(box), fill=color, color=color, overlay=True)
    temporary = path.with_suffix('.tmp.pdf')
    doc.save(temporary, garbage=4, deflate=True)
    doc.close()
    os.replace(temporary, path)
    preview = ROOT / (stem + '.png')
    if preview.exists():
        old_preview = fitz.Pixmap(str(preview))
        current = fitz.open(path)
        page = current[0]
        pix = page.get_pixmap(matrix=fitz.Matrix(old_preview.width / page.rect.width,
                                                  old_preview.height / page.rect.height), alpha=False)
        pix.save(str(preview))
        current.close()

# Update the editable SVG counterparts to match the rendered figures.
svg_changes = {
    'ground_to_space_overview': (
        [('50.5', '30.4', 'PAMF'), ('96', '31', 'Ground-to-space RF fingerprinting'),
         ('1299', '31', 'Receiver domain generalization')], ('19', '13', '63', '25')),
    'pamf_network_selected': ([('56.5', '43', 'PAMF')], ('23', '22', '67', '30')),
    'dura_network_selected': ([('72.5', '38', 'DURA')], ('21', '18', '103', '29')),
}
for stem, (labels, rect) in svg_changes.items():
    path = ROOT / (stem + '.svg')
    svg = path.read_text(encoding='utf-8')
    for x, y, label in labels:
        pattern = r'<text\b(?=[^>]*\bx="' + re.escape(x) + r'")(?=[^>]*\by="' + re.escape(y) + r'")[^>]*>' + re.escape(label) + r'</text>'
        svg, count = re.subn(pattern, '', svg)
        assert count <= 1, (stem, label, count)
    x, y, width, height = rect
    pattern = (r'<rect\b(?=[^>]*\bx="' + re.escape(x) + r'")(?=[^>]*\by="' + re.escape(y)
               + r'")(?=[^>]*\bwidth="' + re.escape(width) + r'")(?=[^>]*\bheight="' + re.escape(height) + r'")[^>]*/>')
    svg, count = re.subn(pattern, '', svg)
    assert count <= 1, (stem, 'badge', count)
    path.write_text(svg, encoding='utf-8')

# Use the original report image as a lossless background and replace only text.
doc = fitz.open()
page = doc.new_page(width=2392, height=1326)
page.insert_image(page.rect, filename=str(ROOT / 'report_architecture_comparison.png'))
white = (1, 1, 1)
for box in ((0, 0, 2392, 157), (0, 158, 664, 1181), (720, 1260, 2330, 1325)):
    page.draw_rect(fitz.Rect(box), fill=white, color=white, overlay=True)

labels = [
    'PAMF-CE (three-view)', 'Complex ResNet-18', 'ResNet-50', 'ResNet-34',
    'DenseNet-121', 'ResNet-18', 'VGG-16-BN', 'BiLSTM (3 layers)',
    'ConvNeXt-Tiny', 'ResNet-18-2D', 'ResNet-50-2D',
    'Complex ResNet-18-2D', 'Transformer (6 layers)',
]
font_size = 33
for i, label in enumerate(labels):
    y = 205 + i * 78.4
    width = fitz.get_text_length(label, fontname='helv', fontsize=font_size)
    page.insert_text((655 - width, y + 10), label, fontname='helv', fontsize=font_size, color=(0, 0, 0))
for center, label in ((1060, 'Accuracy (%)'), (1955, 'Macro-F1 (%)')):
    width = fitz.get_text_length(label, fontname='helv', fontsize=34)
    page.insert_text((center - width / 2, 1294), label, fontname='helv', fontsize=34, color=(0, 0, 0))
page.set_cropbox(fitz.Rect(0, 145, 2392, 1326))
doc.save(ROOT / 'report_architecture_comparison_en.pdf', garbage=4, deflate=True)
doc.close()
print('Updated figure headings and English comparison labels.')
