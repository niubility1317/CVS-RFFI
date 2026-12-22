"""Four standalone manuscript sketches of one satellite at alternative elevations.

Regenerate with build_onboard.py OUTPUT_DIRECTORY [--preview].  The traces
are schematic, not experimental samples.  All graphic elements remain vector.
"""
from math import atan2, cos, degrees, hypot, pi, radians, sin, tan
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile
import sys

import build_components as sh
from build_ground_scenes import ellipse, line
from refine_ground import device, label, link

G, box, dot = sh.group, sh.rect, sh.circ
W, H = 1120, 684
INK, BLUE, RUST, PALE = '#233D51', '#17638A', '#B2592B', '#708C9D'
MUTED = ('#384F62', '#8DAABA', '#DFE9EF', '#93AEBE')
ACCENT = ('#294457', '#76A0B5', '#E0EBF1', '#CA7846')
NAMES = ['S1-link-waveforms', 'S2-propagation', 'S3-restoration', 'S4-received-IQ']
HEADINGS = ['链路上的波形畸变', '遮挡与多径', '星上波形恢复', '同一发射源的三种观测']


def xy(a):
    return f'{a[0]:.2f} {a[1]:.2f}'


def walk(a, b, dist):
    dx, dy = b[0]-a[0], b[1]-a[1]
    f = dist/hypot(dx, dy)
    return a[0]+dx*f, a[1]+dy*f


def sat(x, y, tilt, theme, i):
    obj = sh.satellite('B').split('>', 1)[1].rsplit('</g>', 1)[0]
    for source, target in zip(('#1D3449', '#477A9C', '#D7E6EF', '#CB6937'), theme):
        obj = obj.replace(source, target)
    return G(f'satellite-{i}', obj,
             f'translate({x} {y:.2f}) rotate({tilt}) scale(1.12) translate(-64 -82)')


def coast(mirror):
    start = (560+544*cos(radians(-70)), 513+80*sin(radians(-70)))
    end = (560+544*cos(radians(80)), 513+80*sin(radians(80)))
    land = ellipse(560, 513, 544, 80, '#EFF1F2', '#B7C6CF', 1.7)
    sea = (f'M{xy(start)} A544 80 0 0 1 {xy(end)} '
           'C690 557 775 552 736 518 C695 484 806 474 765 453Z')
    land += sh.path(sea, '#DFECF2', '#ABC3CE', 1.6)
    return G('land-and-sea', land, 'translate(1120 0) scale(-1 1)' if mirror else '')


def trace(x, y, span, height, color, kind, rotation=0):
    # A common pulse envelope and phase changes distinguish the illustrative IQ traces.
    p = []
    for i in range(151):
        t = i/150
        phi = 2*pi*(4*t+.19*sin(2*pi*t))
        envelope = (sin(pi*t)**.62)*(.83+.17*sin(4*pi*t))
        s = sin(phi)
        if kind in (1, 2, 3):
            s = (.73*sin(phi+.74*sin(11*t+kind)+kind*t*2.8)
                 +.24*sin(79*t+kind)+.19*sin(143*t+2*kind)+.12*sin(211*t))
        if kind == 4:
            s = .96*sin(phi+.09*sin(17*t))+.065*sin(79*t+1)
        p.append(f'{span*(t-.5):.2f},{-height*envelope*s:.2f}')
    return (f'<polyline points="{" ".join(p)}" fill="none" stroke="{color}" '
            f'stroke-width="2.6" transform="translate({x:.2f} {y:.2f}) rotate({rotation:.2f})"/>')


def reference_ray(a, b, n, variant):
    start = walk(a, b, 34 if n==1 else 47)
    end = walk(b, a, 9)
    if variant != 1:
        return link(start, end, BLUE, 3.1, 15)
    d = 118 if n==1 else 135
    center = walk(b, a, d)
    rot = degrees(atan2(b[1]-a[1], b[0]-a[0]))
    return (line(f'M{xy(start)}L{xy(walk(center,a,64))}', BLUE, 3)
            + trace(*center, 128, 21, RUST, n, rot)
            + link(walk(center, b, 64), end, BLUE, 3.1, 15))


def urban(a, high):
    reflect = (207, 464)
    s = line('M174 464H236', PALE, 3)
    s += line(f'M{xy(walk(a,reflect,44))}L{xy(reflect)}', RUST, 2.7, '8 6')
    s += link(reflect, (high[0]-8, high[1]+10), RUST, 2.7, 13, '8 6')
    s += dot(*reflect, 4.2, RUST)
    s += label(126, 388, 'Multipath', 26, RUST)
    for x, y, w in [(479, 392, 36), (515, 332, 45), (560, 375, 32)]:
        s += box(x, y, w, 469-y, '#E5E9EB', '#8295A2', 2)
        for row in range(y+12, 457, 17):
            for col in (x+8, x+w-15):
                s += box(col, row, 7, 8, '#AABBC5', 'none', 0)
    s += line('M468 469H602', PALE, 2)
    s += line(f'M515 {a[1]-175*tan(radians(15))}L560 {a[1]-220*tan(radians(15))}',
              RUST, 3.1, '5 5')
    s += label(651, 397, 'Blockage', 26, RUST)
    s += line('M592 388L548 362', RUST, 1.8)
    s += label(447, 207, 'Additive noise', 26, RUST)
    s += trace(448, 239, 103, 17, RUST, 2)
    s += link((475, 258), (509, 295), RUST, 2.4, 11)
    return G('propagation-effects', s)


def onboard(v):
    if v==3:
        s = label(111, 650, 'Onboard inference', 26)
        s += line('M228 611V675', '#B4C4CC', 1.8)
        s += trace(331, 626, 148, 23, RUST, 1)+label(331, 672, 'Received IQ', 24, RUST)
        s += link((416, 640), (462, 640), BLUE, 2.6, 12)
        s += label(516, 649, 'DURA', 28, BLUE)
        s += link((570, 640), (613, 640), BLUE, 2.6, 12)
        s += trace(701, 626, 148, 23, BLUE, 4)+label(701, 672, 'Restored IQ', 24, BLUE)
        s += link((789, 640), (833, 640), BLUE, 2.6, 12)
        s += label(889, 649, 'PAMF', 28)
        s += link((942, 640), (987, 640), BLUE, 2.6, 12)
        s += label(1049, 649, 'Tx ID', 28)
    else:
        s = label(166, 650, 'Onboard inference', 29)
        s += line('M302 616V666', '#B4C4CC', 1.8)
        if v==1:
            s += trace(376, 641, 100, 21, RUST, 2)
            s += label(514, 650, 'Impaired IQ', 28, RUST)
        else:
            s += label(463, 650, 'Received IQ', 29, RUST)
        for x, text in [(706, 'DURA'), (878, 'PAMF'), (1040, 'Tx ID')]:
            s += link((x-114, 641), (x-62, 641), BLUE, 2.8, 13)
            s += label(x, 650, text, 29, BLUE if text=='DURA' else INK)
    if v in (3, 4):
        s += line('M18 688H1102', '#A8BDCA', 1.6)
        return G('onboard-inference', s, 'translate(0 -605)')
    return G('onboard-inference', s)


def scene(v):
    flip = v==4
    theme = MUTED if v in (1, 4) else ACCENT
    def x(u):
        return W-u if flip else u
    tx = (x(340), 416)
    angles = [70, 35, 15]
    dishes = [(x(u), 416-abs(u-340)*tan(radians(a)))
              for u, a in zip([239, 650, 988], angles)]
    high, mid, low = dishes
    parts = []
    if v==3:
        parts.append(G('wide-area-reception', sh.solid(
            f'M{xy(mid)}L43 489Q550 655 1078 489Z', '#F0F6F9')))
    parts.append(coast(flip))
    if v==3:
        parts.append(ellipse(560, 513, 535, 75, 'none', '#90B5C8', 1.8, '10 8'))
    parts.append(G('other-uplinks',
                   link((x(120), 255), (x(225), high[1]+5), PALE, 2.4, 12, '7 7')
                   +link((x(908 if flip else 827), 450), (x(993), low[1]+13), PALE, 2.4, 12, '7 7')
                   +link((x(1001), 464), (x(999), low[1]+13), PALE, 2.4, 12, '7 7')))
    if v!=2:
        horizon = line(f'M{x(383)} 416H{x(613)}', '#96AAB6', 1.9, '7 6')
        for rad, deg in [(172, 15), (91, 35)]:
            horizon += line(f'M{x(340+rad)} 416A{rad} {rad} 0 0 {int(flip)} '
                            f'{x(340+rad*cos(radians(deg))):.2f} {416-rad*sin(radians(deg)):.2f}',
                            PALE, 1.8)
        horizon += line(f'M{x(296)} 416H{x(214)}', '#96AAB6', 1.9, '7 6')
        horizon += line(f'M{x(269)} 416A71 71 0 0 {int(not flip)} '
                        f'{xy(walk(tx,high,71))}', PALE, 1.8)
        parts.append(G('local-horizontal-and-elevation', horizon))
    for i, b in enumerate(dishes, 1):
        parts.append(G(f'reference-uplink-{i}', reference_ray(tx, b, i, v)))
    if v==2:
        parts.append(urban(tx, high))
    for i, (b, ang, name, tilt) in enumerate(zip(
            dishes, angles, ['High', 'Mid', 'Low'], [-13, 8, 15]), 1):
        parts.append(sat(*b, -tilt if flip else tilt, theme, i))
        parts.append(label(b[0]+(-1 if flip else 1)*[0, 6, -6][i-1],
                           round(b[1]-99), f'{name} elevation ({ang}°)', 27))
    if v==4:
        for i, (u, y) in enumerate([(365, 102), (517, 156), (852, 207)], 1):
            parts.append(G(f'observed-sample-{i}', trace(x(u), y, 117, 23, RUST, i)))
        parts.append(trace(940, 358, 130, 21, BLUE, 0))
        parts.append(label(940, 399, 'Transmitted IQ', 25, BLUE))
    devices = [('plane', 98, 285, 1.06), ('dish', 120, 505, .98),
               ('tower', 340, 416+24*1.18, 1.18), ('ship', 864, 501, 1.16),
               ('buoy', 1001, 500, .87)]
    if v==2:
        devices += [('car', 494, 532, .97), ('field', 640, 508, .92)]
    else:
        devices += [('car', 498, 518, .99), ('field', 646, 491, .95)]
    for k, u, y, scale in devices:
        if flip and k=='plane':
            parts.append(G('inbound-aircraft', device(k, u, y, scale, theme, 'tx-'+k),
                           'translate(1120 0) scale(-1 1)'))
        else:
            parts.append(device(k, x(u), y, scale, theme, 'tx-'+k))
    parts.append(label(x(336), 532, 'Reference Tx', 25, INK))
    if v in (3, 4):
        return onboard(v)+G('reception-scene', ''.join(parts), 'translate(0 85)')
    return ''.join(parts)+onboard(v)


def save(out, preview):
    out.mkdir(exist_ok=True, parents=True)
    files = []
    sheet = box(0, 0, 2320, 1572, '#FFFFFF', 'none', 0)
    for v, name in enumerate(NAMES, 1):
        body = scene(v)
        desc = ('<desc>One passive satellite shown at three alternative elevation angles '
                'relative to the reference transmitter. Arrows denote reception aboard '
                'the satellite. DURA is an optional front end to PAMF. All traces '
                'are schematic.</desc>')
        file = out/(name+'.svg')
        file.write_text(sh.wrap(W, H, desc+body, 'Onboard inference at three elevations'), encoding='utf-8')
        tree = ET.parse(file)
        ids = [el.get('id') for el in tree.iter() if el.get('id')]
        assert len(ids)==len(set(ids))
        assert len([k for k in ids if k.startswith('satellite-')])==3
        assert not any(el.tag.endswith('}image') for el in tree.iter())
        files.append(file)
        u, w = (v-1)%2*1160+20, (v-1)//2*786
        sheet += label(u+560, w+51, f'S{v}   {HEADINGS[v-1]}', 35, INK, face='Microsoft YaHei')
        sheet += G(f'variant-{v}', body.replace('id="', f'id="s{v}-'), f'translate({u} {w+71})')
    sheet += line('M1160 24V1548M30 786H2290', '#D7E1E7', 1.6)
    overview = out/'Onboard-comparison.svg'
    overview.write_text(sh.wrap(2320, 1572, sheet, '星上推理场景对比'), encoding='utf-8')
    files.append(overview)
    with ZipFile(out/'Onboard-SVG.zip', 'w', ZIP_DEFLATED) as z:
        for f in files:
            z.write(f, f.name)
    if preview:
        from PyQt6.QtGui import QGuiApplication, QPainter, QImage
        from PyQt6.QtSvg import QSvgRenderer
        from PyQt6.QtCore import Qt, QSize
        app = QGuiApplication([])
        for f in files:
            r = QSvgRenderer(str(f))
            assert r.isValid(), f
            size = QSize(1624, 1100) if f==overview else r.defaultSize()
            im = QImage(size, QImage.Format.Format_ARGB32)
            im.fill(Qt.GlobalColor.white)
            painter = QPainter(im)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            r.render(painter)
            painter.end()
            assert im.save(str(f.with_suffix('.png')))
    print('Saved four editable onboard scenes, comparison and archive in', out)


if __name__=='__main__':
    save(Path(sys.argv[1]), '--preview' in sys.argv)
