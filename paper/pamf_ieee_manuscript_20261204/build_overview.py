"""Draw the editable, single-column deployment scene (Python, PyQt6, PyMuPDF)."""
from pathlib import Path
from xml.sax.saxutils import escape

import fitz
from PyQt6.QtCore import QMarginsF, QRectF, Qt
from PyQt6.QtGui import QGuiApplication, QPageSize, QPainter, QPdfWriter
from PyQt6.QtSvg import QSvgRenderer

folder = Path(__file__).resolve().parent / 'figures'
base = folder / 'ground_to_space_overview'
W, H = 960, 560
ink, rx, tx = '#122f48', '#075c65', '#9e4614'
svg = [f'''<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">
<title>Semi-supervised cross-receiver generalization for RF fingerprinting</title>
<desc>One enrolled transmitter illustrates two reception paths. Ground receivers
provide labeled and unlabeled IQ for training. A previously unseen satellite
receiver uses the frozen identifier. The beam depicts coverage.</desc>
<defs>
 <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#dceaf7"/><stop offset="0.64" stop-color="#f5fbff"/><stop offset="1" stop-color="#d5ebf5"/>
 </linearGradient>
 <linearGradient id="beam" x1="0" y1="0" x2="0.05" y2="1">
  <stop offset="0" stop-color="#a1bfdf"/><stop offset="1" stop-color="#d4e7f5"/>
 </linearGradient>
 <linearGradient id="sea" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#aed5e8"/><stop offset="1" stop-color="#739bbd"/>
 </linearGradient>
 <linearGradient id="land" x1="0" y1="0" x2=".1" y2="1">
  <stop offset="0" stop-color="#a7c7b0"/><stop offset="0.35" stop-color="#c5ddc6"/><stop offset="1" stop-color="#e3edda"/>
 </linearGradient>
 <linearGradient id="foil" x1="0" y1="0" x2="1" y2="0.8">
  <stop offset="0" stop-color="#fff0ab"/><stop offset="0.55" stop-color="#efb74e"/><stop offset="1" stop-color="#b87824"/>
 </linearGradient>
 <linearGradient id="metal" x1="0" y1="0" x2="0.8" y2="1">
  <stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#88a0b6"/>
 </linearGradient>
</defs>''']
add = svg.append


def path(d, fill='none', stroke='none', width=1, attrs=''):
    add(f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{width}" stroke-linejoin="round" stroke-linecap="round" {attrs}/>')


def dot(x, y, r, color):
    add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')


def label(x, y, s, size, color=ink, bold=False, center=False):
    anchor = 'middle' if center else 'start'
    weight = 'bold' if bold else 'normal'
    add(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial" font-weight="{weight}" font-size="{size}px" fill="{color}">{escape(s)}</text>')


def satellite():
    add('<g id="satellite" transform="translate(697 96) rotate(-14)">')
    path('M-77 -5H77V6H-77Z', '#687e94', ink, 2)
    for flip in [-1, 1]:
        add(f'<g transform="scale({flip} 1)">')
        for x in (63, 124):
            path(f'M{x} -32h57v61h-57Z', '#224e7f', '#193957', 3)
            for i in (1, 2, 3):
                path(f'M{x+14.25*i} -31v59 M{x} {-32+15*i}h57', 'none', '#92bedb', 1.5)
            path(f'M{x+2} -30h53', 'none', '#e4f4ff', 2)
        add('</g>')
    path('M-44 -33L-23 -48H45L28 -33Z', '#ffe6a1', ink, 2.5)
    path('M28 -33L45 -48V23L28 36Z', '#ad782f', ink, 2.5)
    path('M-44 -33H28V36H-44Z', 'url(#foil)', ink, 2.5)
    path('M-36 -25H20V6H-36Z', '#314b5c', ink, 2)
    for x in [-30, -20, -10, 0, 10]:
        path(f'M{x} -21v23', 'none', '#91a9ba', 3)
    path('M-29 12H14V35H-29Z', 'url(#metal)', '#334d61', 2)
    path('M-16 34V49H1V34Z', '#617b90', ink, 2)
    add('<g transform="rotate(22 -8 46)">')
    path('M-40 58Q-9 27 26 58Z', 'url(#metal)', ink, 2.5)
    path('M-40 58Q-8 73 26 58Q-6 46 -40 58Z', '#566f87', ink, 2)
    path('M-36 59L-7 80L21 60', 'none', ink, 2.5)
    dot(-7, 80, 4.5, ink)
    add('</g></g>')


def receiver(x, y, scale):
    add(f'<g transform="translate({x} {y}) scale({scale})">')
    add('<ellipse cx="3" cy="0" rx="57" ry="8" fill="#628f85" opacity=".34"/>')
    path('M-38 -2L-13 -56H4L29 -2Z', '#ddeced', rx, 4)
    path('M-17 -4L-5 -35L10 -4Z', '#64929c', rx, 3)
    path('M-44 -8H34V0H-44Z', '#296574', rx, 3)
    path('M-57 -107Q-55 -15 43 -64Z', '#76afbd', rx, 4)
    path('M-57 -107Q-13 -63 43 -64Q2 -103 -57 -107Z', '#f3ffff', rx, 3.5)
    path('M-42 -100L18 -129L32 -71 M-5 -85L18 -129', 'none', rx, 3.4)
    dot(18, -129, 7, rx)
    add('</g>')


def transmitter(x, y, scale):
    add(f'<g transform="translate({x} {y}) scale({scale})">')
    add('<ellipse cx="0" cy="1" rx="36" ry="6" fill="#6b8776" opacity=".3"/>')
    path('M-26 0L-5 -96H5L26 0M-17 -36H17M-11 -64H11M-30 0H30', 'none', '#943e14', 5)
    path('M-23 -2L17 -36L-11 -64L5 -91 M23 -2L-17 -36L11 -64L-5 -91', 'none', '#c06126', 4)
    path('M0 -94V-117', 'none', tx, 5)
    dot(0, -119, 9, '#d0601e')
    for sign in (-1, 1):
        for a, b, c in [(17, 17, 32), (30, 29, 54)]:
            path(f'M{sign*a} {-119-b} Q{sign*c} -119 {sign*a} {-119+b}', 'none', '#cb5917', 5)
    add('</g>')


def building(x, y, w, h):
    add(f'<g transform="translate({x} {y})">')
    path(f'M0 0v-{h}h{w}V0Z', '#b0c7ce')
    path(f'M{w} 0v-{h}l11 5V0Z', '#89a6b3')
    path(f'M0 -{h}l10 -4h{w}l-10 4Z', '#ddecf3')
    for r in range(11, h-2, 13):
        path(f'M6 -{r}h{w-12}', 'none', '#e6f0f3', 4)
    add('</g>')


add('<g id="sky-and-footprint">')
path('M0 0H960V560H0Z', 'url(#sky)')
path('M467 167Q733 73 960 43', 'none', '#96b3cc', 2.2, 'stroke-dasharray="10 9"')
path('M700 165L247 390Q653 459 993 447Z', 'url(#beam)')
add('</g>')
add('<g id="earth">')
path('M0 398Q432 286 960 397V560H0Z', 'url(#sea)')
path('M0 398Q432 286 960 397', 'none', '#fafdff', 8)
path('M0 401Q241 340 461 346L507 349L487 358L605 369L652 357Q833 371 960 401V495Q801 536 670 517L596 525L481 518L396 531L261 508L178 521L0 511Z', 'url(#land)')
path('M0 419Q140 373 247 374L315 382L404 363L427 369L367 387L321 403L156 389L83 409L0 434Z', '#9bbdaa')
path('M360 430Q456 404 495 364Q489 388 467 405Q447 418 360 430Z', '#9ac9dc')
path('M455 425Q590 380 716 399L787 384L906 397L960 417V443L828 429L728 434L604 421Z', '#accbb6')
path('M0 503Q218 490 407 504T784 504L916 497L960 482V502L902 519L807 523L765 535L681 531L647 540L596 538L562 528L505 527L421 546L322 532L270 535L173 521L79 534L0 527Z', '#d7e5cf')
add('</g>')
add('<g id="settlements">')
for building_spec in [(8,407,26,38),(40,400,32,59),(164,390,32,34),(219,383,35,49),
                      (370,379,29,40),(410,378,24,61),(447,379,34,35),(591,381,28,48),
                      (627,382,37,75),(677,388,31,51),(737,401,37,64),(778,402,29,87),
                      (894,414,36,49),(933,421,28,76)]:
    building(*building_spec)
add('</g>')
add('<g id="reception-paths">')
path('M577 238L673 186', 'none', '#295986', 4.7)
path('M683 181L658 182L669 202Z', '#295986')
path('M473 258Q402 235 334 275', 'none', rx, 4.6)
path('M324 281L348 279L338 260Z', rx)
add('</g>')
satellite()
add('<g id="source-receivers">')
receiver(117, 439, 1.02)
receiver(291, 405, .87)
add('</g>')
add('<g id="enrolled-transmitters">')
transmitter(528, 384, 1.00)
transmitter(693, 416, .83)
transmitter(854, 433, .99)
add('</g>')
add('<g id="labels">')
label(35, 64, 'Unseen satellite receiver', 35, bold=True)
label(35, 104, 'Frozen PAMF inference', 30, '#234d70')
label(35, 178, 'Semi-supervised training', 33, rx, True)
label(35, 216, 'Labeled and unlabeled IQ', 29, rx)
label(199, 485, 'Ground receivers', 34, rx, True, True)
label(691, 485, 'Enrolled transmitters', 34, '#77340f', True, True)
add('</g></svg>')
base.with_suffix('.svg').write_text('\n'.join(svg), encoding='utf-8')

app = QGuiApplication([])
scene = QSvgRenderer(str(base.with_suffix('.svg')))
assert scene.isValid()
writer = QPdfWriter(str(base.with_suffix('.pdf')))
writer.setCreator('PAMF')
writer.setTitle('Ground training and inference on an unseen receiver')
writer.setResolution(288)
writer.setPageSize(QPageSize(scene.defaultSize().toSizeF() * .75, QPageSize.Unit.Point))
writer.setPageMargins(QMarginsF(0, 0, 0, 0))
painter = QPainter(writer)
scene.render(painter, QRectF(0, 0, writer.width(), writer.height()))
painter.end()
del writer
with fitz.open(base.with_suffix('.pdf')) as result:
    page = result[0]
    assert not page.get_images()
    assert 'Ground receivers' in page.get_text()
    page.get_pixmap(matrix=fitz.Matrix(3, 3)).save(base.with_suffix('.png'))
    print('Vector scene:', page.rect, 'Editable labels:', len(page.get_text().splitlines()))
