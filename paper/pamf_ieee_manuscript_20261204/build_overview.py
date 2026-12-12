"""Export the self-contained, editable Fig. 1 SVG for the IEEE manuscript."""
from pathlib import Path

import fitz
from PyQt6.QtCore import QMarginsF, QRectF
from PyQt6.QtGui import QGuiApplication, QPageSize, QPainter, QPdfWriter
from PyQt6.QtSvg import QSvgRenderer

base = Path(__file__).resolve().parent / 'figures' / 'ground_to_space_overview'
app = QGuiApplication([])
scene = QSvgRenderer(str(base.with_suffix('.svg')))
if not scene.isValid():
    raise ValueError('Cannot load the editable Fig. 1 SVG')

writer = QPdfWriter(str(base.with_suffix('.pdf')))
writer.setCreator('PAMF')
writer.setTitle('Ground-to-space reception and source-only training')
writer.setResolution(288)
writer.setPageSize(QPageSize(scene.defaultSize().toSizeF() * .75, QPageSize.Unit.Point))
writer.setPageMargins(QMarginsF(0, 0, 0, 0))
painter = QPainter(writer)
painter.setRenderHint(QPainter.RenderHint.LosslessImageRendering)
scene.render(painter, QRectF(0, 0, writer.width(), writer.height()))
painter.end()
del writer

with fitz.open(base.with_suffix('.pdf')) as document:
    page = document[0]
    labels = ' '.join(page.get_text().split())
    for label in ('Unseen satellite receiver', 'Ground receivers', 'Enrolled transmitters',
                  'Pseudo-labels', 'Cross-Rx pairs', 'Clean target', 'PAMF', 'DURA'):
        if label not in labels:
            raise ValueError(f'Export missing {label}')
    if len(page.get_images()) != 1:
        raise ValueError('The scene must be the only raster layer')
    page.get_pixmap(matrix=fitz.Matrix(4, 4)).save(base.with_suffix('.png'))
    print('Exported the scene, editable labels, and vector training flows.')
