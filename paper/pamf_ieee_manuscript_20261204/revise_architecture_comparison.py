"""Update Fig. 8 labels while preserving the report's plotted data and error bars.

Usage: python revise_architecture_comparison.py OUTPUT.pdf
The original report image remains the background. Label bands, two numerical
annotations and four visibility-enhanced mean±SD error bars are overlaid.
"""
from pathlib import Path
import csv
import sys

import fitz

if len(sys.argv) != 2:
    raise SystemExit(__doc__)
root = Path(__file__).resolve().parent
output = Path(sys.argv[1]).resolve()
source = root / 'figures/report_architecture_comparison.png'
assert output != source.resolve()

with (root / 'data/report_architecture_crossrx.csv').open(encoding='utf-8-sig', newline='') as stream:
    rows = list(csv.DictReader(stream))

def measurement(panel, category):
    matches = [r for r in rows if r['panel'] == panel and r['test'] == 'cross_rx' and r['category'] == category]
    assert len(matches) == 1, (panel, category, len(matches))
    row = matches[0]
    assert int(row['seed_n']) == 8 and int(row['n']) == 126000
    return float(row['estimate']), float(row['sd'])

pamf = measurement('a', 'PAMF-CE (Three-view)')[0]
resnet = measurement('a', 'ResNet-50-1D')[0]
assert f'{pamf:.2f}' == '82.05' and f'{resnet:.2f}' == '75.05'

doc = fitz.open()
page = doc.new_page(width=2392, height=1326)
page.insert_image(page.rect, filename=str(source))
# Embed the same outlines used for the base fonts, including the two percentages.
for alias, face in [('FigureRegular', 'helv'), ('FigureBold', 'hebo')]:
    page.insert_font(fontname=alias, fontbuffer=fitz.Font(face).buffer, set_simple=True)
white = (1, 1, 1)
for box in ((0, 0, 2392, 157), (0, 158, 664, 1181), (720, 1260, 2330, 1325)):
    page.draw_rect(fitz.Rect(box), fill=white, color=white, overlay=True)

labels = [
    'PAMF-CE (three-view)', 'Complex ResNet-18-1D', 'ResNet-50-1D', 'ResNet-34-1D',
    'DenseNet-121-1D', 'ResNet-18-1D', 'VGG-16-BN-1D', 'BiLSTM (3 layers)',
    'ConvNeXt-Tiny-1D', 'ResNet-18-2D', 'ResNet-50-2D',
    'Complex ResNet-18-2D', 'Transformer (6 layers)',
]
font_size = 33
for i, label in enumerate(labels):
    y = 205 + i * 78.4
    width = fitz.get_text_length(label, fontname='helv', fontsize=font_size)
    page.insert_text((655 - width, y + 10), label, fontname='FigureRegular', fontsize=font_size, color=(0, 0, 0))
for center, label in ((1060, 'Accuracy (%)'), (1955, 'Macro-F1 (%)')):
    width = fitz.get_text_length(label, fontname='helv', fontsize=34)
    page.insert_text((center - width / 2, 1294), label, fontname='FigureRegular', fontsize=34, color=(0, 0, 0))

# The source image uses a 0–100% span of approximately 779 px in each panel;
# marker centers are measured from its pixels. The underlying error bars remain
# intact. Repeating the same mean ± sample SD in high contrast on top of the
# marker makes short error bars visible without changing their numerical range.
axis = {'a': (670.0, 779.0 / 100.0), 'b': (1565.0, 779.0 / 100.0)}
markers = (
    ('a', 'PAMF-CE (Three-view)', 1308.5, 205.0),
    ('a', 'ResNet-50-1D', 1253.5, 362.0),
    ('b', 'PAMF-CE (Three-view)', 2201.5, 205.0),
    ('b', 'ResNet-50-1D', 2148.5, 362.0),
)
for panel, category, center, y in markers:
    mean, sd = measurement(panel, category)
    origin, pixels_per_pp = axis[panel]
    assert abs((center - origin) / pixels_per_pp - mean) < 0.16, (panel, category)
    left, right = center - sd * pixels_per_pp, center + sd * pixels_per_pp
    for color, width in (((0.16, 0.16, 0.16), 3.4), ((1, 1, 1), 1.6)):
        page.draw_line((left, y), (right, y), color=color, width=width, overlay=True)
        page.draw_line((left, y - 5.5), (left, y + 5.5), color=color, width=width, overlay=True)
        page.draw_line((right, y - 5.5), (right, y + 5.5), color=color, width=width, overlay=True)

# Approximate 0/100% coordinates are x=670/1450. Text begins beyond each
# marker and its 1.1–1.2 pp error bar; the image and plotted data stay intact.
for x, y, value, color in (
    (1332, 214, pamf, (0.60, 0.12, 0.24)),
    (1278, 371, resnet, (0.25, 0.37, 0.18)),
):
    page.insert_text((x, y), f'{value:.2f}%', fontname='FigureBold', fontsize=28, color=color)

page.set_cropbox(fitz.Rect(0, 145, 2392, 1326))
doc.save(output, garbage=4, deflate=True)
doc.close()

check = fitz.open(output)
text = check[0].get_text()
assert all(s in text for s in ('82.05%', '75.05%', 'ResNet-50-1D', 'Complex ResNet-18-1D'))
assert len(check[0].get_images()) == 1
assert all(check.extract_font(f[0])[-1] for f in check[0].get_fonts())
print('Updated Fig. 8:', output)
