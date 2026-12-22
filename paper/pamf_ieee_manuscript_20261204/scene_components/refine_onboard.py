"""Publication sketches with scaled satellite geometry and enlarged local objects."""
from math import atan2, degrees, hypot, radians, sin, cos, sqrt, tan
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree as ET
import sys

import build_components as sh
from build_ground_scenes import line
from refine_ground import device, label, link
from build_onboard import xy, walk

G, dot, box = sh.group, sh.circ, sh.rect
W, H = 1280, 796
R, ALT, SCALE = 6371, 600, .54
X, Y = TX = (292, 567)
C = Y+SCALE*R
NAVY, BLUE, GREY = '#213E54', '#17648C', '#678294'
RED, AMBER, EDGE = '#AC3C2A', '#B56529', '#8BA3B0'
TONE = ('#284459', '#7DA1B5', '#E3EDF2', '#CA7949')
SOFT = ('#395366', '#8DAABA', '#DFE9EF', '#9CB3BF')
NAMES = ['S2a-slant-range', 'S2b-wall-reflection', 'S2c-sea-reflection']
TITLES = ['斜距与建筑遮挡', '街区反射与非视距接收', '直达波与海面反射']


def pos(elevation, sign=1):
    a = radians(elevation)
    d = sqrt((R+ALT)**2-(R*cos(a))**2)-R*sin(a)
    return X+sign*SCALE*d*cos(a), Y-SCALE*d*sin(a)


def height(x, radius):
    return C-sqrt(radius**2-(x-X)**2)


def ground(x):
    # Land, towers and the atmosphere are schematic near the reference antenna.
    return height(x, R*SCALE)+72


def arc(x1, x2, r, dy=0):
    return f'M{x1} {height(x1,r)+dy:.2f}A{r} {r} 0 0 1 {x2} {height(x2,r)+dy:.2f}'


def terrain(coast):
    base = arc(11, 1269, R*SCALE, 72)+'L1269 795H11Z'
    s = sh.solid(base, '#F0F2F3')
    sea = arc(coast, 1269, R*SCALE, 72)+f'L1269 795H{coast-70}Q{coast+16} 742 {coast-2} 720T{coast} {ground(coast):.2f}Z'
    s += sh.solid(sea, '#DFEDF3')
    s += line(arc(11, coast, R*SCALE, 72), '#82969F', 2.6)
    s += line(arc(coast, 1269, R*SCALE, 72), '#6491A9', 2.6)
    for u in range(coast+36, 1230, 105):
        if 990 < u < 1175:
            continue
        s += line(f'M{u} {ground(u)+23:.1f}q10 -5 20 0t20 0', '#91B6C6', 1.8)
    return G('earth-profile', s)


def craft(p, n, theme):
    x, y = p
    tilt = degrees(atan2(x-X, C-y))
    body = sh.satellite('B').split('>', 1)[1].rsplit('</g>', 1)[0]
    for src, dst in zip(('#1D3449', '#477A9C', '#D7E6EF', '#CB6937'), theme):
        body = body.replace(src, dst)
    return G(f'satellite-{n}', body,
             f'translate({xy(p)}) rotate({tilt:.2f}) scale(1.1) translate(-64 -82)')


def uplink(a, p, color, width=2.7, dash='', margin=12, side=0):
    # Use the antenna phase center for each scaled slant range.
    return link(walk(a, p, margin), (p[0]+side, p[1]+7), color, width, 13, dash)


def skyline(left, roof, width, face='#D9E2E7'):
    bottom = ground(left+width*.5)+2
    s = box(left, roof, width, bottom-roof, face, '#718995', 2)
    s += box(left+5, roof-6, width-10, 6, '#A7BBC5', '#718995', 1.5)
    for y in range(int(roof)+13, int(bottom)-9, 20):
        s += box(left+9, y, width-18, 6, '#A4B9C4', 'none', 0)
    return s


def obstruction(low):
    wall = 502
    y = Y-(wall-X)*tan(radians(15))
    s = skyline(549, 540, 52, '#E1E7EA') + skyline(wall, 487, 49)
    s += line(f'M{xy(walk(TX,low,43))}L{wall} {y:.2f}', RED, 3.5)
    s += line(f'M555 {Y-(555-X)*tan(radians(15)):.2f}L{xy(walk(low,TX,34))}',
              '#9DAAB1', 2.4, '9 8')
    s += line(f'M{wall-8} {y-8:.2f}l16 16m-16 0l16 -16', 'white', 8)
    s += line(f'M{wall-8} {y-8:.2f}l16 16m-16 0l16 -16', RED, 4)
    s += label(418, 579, 'Blockage', 26, RED)
    s += line(f'M454 556L492 {y+12:.2f}', RED, 1.7)
    return G('blocked-line-of-sight', s)


def inference():
    s = label(165, 44, 'Onboard inference', 31)
    s += line('M307 15V54', '#ABBFC9', 1.8)
    for x, name, ink in [(443,'Received IQ',NAVY), (694,'DURA',BLUE),
                         (907,'PAMF',BLUE), (1141,'Transmitter ID',NAVY)]:
        s += label(x, 44, name, 29, ink)
    for a,b in [(544,623), (760,837), (969,1031)]:
        s += link((a,35),(b,35),BLUE,2.8,13)
    s += line('M18 69H1262', '#B6C7D0', 1.6)
    return G('onboard-inference', s)


def orbit(points, v, theme):
    r = (R+ALT)*SCALE+46.2
    s = ''
    last = 12
    for i, (p, ang, name) in enumerate(zip(points, [70,35,15], ['High','Mid','Low']),1):
        u,y = walk(p,(X,C),-46.2)
        s += line(arc(last, u-73, r), '#8CA4B4', 2.25, '12 7')
        last = u+73
        s += craft(p, i, theme)
        d = round(hypot(p[0]-X,p[1]-Y)/SCALE)
        s += label(round(u), round(y-75), f'{name} ({ang}°)', 28)
        s += label(round(u), round(y-45), f'Slant range {d:,} km', 25, BLUE)
    s += line(arc(last,1267,r), '#8CA4B4', 2.25, '12 7')
    x = 151 if v==2 else 427
    s += label(x, round(height(x,r)-15), '600 km orbit', 25, GREY)
    return G('orbital-positions', s)


def reflection(low):
    # Mirror the transmitter in the facade and intersect the image ray with it.
    wall = 147
    mirror = 2*wall-X
    y = Y+(low[1]-Y)*(wall-mirror)/(low[0]-mirror)
    b = (wall, y)
    s = skyline(49, 551, 47) + skyline(95, 474, 52)
    s += line(f'M{xy(walk(TX,b,43))}L{xy(b)}', AMBER, 3.4)
    s += line(f'M{xy(b)}L{xy(walk(low,b,25))}', 'white', 8)
    s += link(b, walk(low,b,10), AMBER, 3.4, 15)
    s += dot(*b, 5.6, AMBER, 'white', 1.6)
    s += label(834, 368, 'Reflected path', 26, AMBER)
    s += line('M823 376L800 407', AMBER, 1.7)
    return G('facade-reflection', s)


def sea_bounce(a, low):
    # Shortest two-segment path along the sketched curved sea surface.
    lo, hi = a[0], low[0]
    def length(u):
        return hypot(a[0]-u,a[1]-ground(u))+hypot(low[0]-u,low[1]-ground(u))
    for _ in range(45):
        x1, x2 = (2*lo+hi)/3, (2*hi+lo)/3
        if length(x1)<length(x2):
            hi = x2
        else:
            lo = x1
    p = (lo, ground(lo))
    s = line(f'M{xy(walk(a,p,42))}L{xy(p)}', AMBER, 3.1, '10 6')
    s += link(p, walk(low,p,13), AMBER, 3.1, 14, '10 6')
    s += dot(*p, 5, AMBER)
    s += label(693, 611, 'Sea reflection', 25, AMBER)
    s += line(f'M759 614L{lo-4:.1f} {ground(lo)-9:.1f}', AMBER, 1.8)
    return G('sea-reflection', s)


def scene(v):
    theme = SOFT if v==1 else TONE
    high, mid, low = pts = (pos(70, 1 if v==2 else -1), pos(35), pos(15))
    plane = (101, 371) if v==2 else (756, 523)
    ship = (1105, ground(1105)-35)
    dish = (701 if v==2 else 86, 0)
    dish = (dish[0], ground(dish[0])-38)
    s = inference()+terrain(817 if v==2 else 783)
    s += orbit(pts, v, theme)
    s += G('reference-links', link(walk(TX,high,34),walk(high,TX,12),BLUE,3.4,15)
           +link(walk(TX,mid,41),walk(mid,TX,10),BLUE,3.4,15))
    s += obstruction(low)
    if v==2:
        s += reflection(low)
    if v==3:
        s += sea_bounce(plane, low)
    s += G('airborne-uplink', uplink(plane,high if v==2 else low,
                                    GREY,2.6,'',67,-17))
    s += G('maritime-uplink',uplink((ship[0]-35,ship[1]-47),low,GREY,2.4,'',9,7))
    s += G('dish-uplink',uplink((dish[0]+23,dish[1]-35),low if v==2 else high,GREY,2.4,'',10,-8))
    for kind, p, size in [('plane',plane,1.14), ('ship',ship,1.16),
                          ('dish',dish,1.03), ('tower',(X,Y+28.3),1.18)]:
        obj = device(kind,*p,size,theme,'tx-'+kind)
        s += G('vessel',obj,f'rotate(12 {xy(p)})') if kind=='ship' else obj
    s += label(X,677,'Reference Tx',26)
    if v==1:
        s += label(480, 383, 'Direct path', 26, BLUE)
        s += line('M496 391L519 409', BLUE, 1.7)
    if v==3:
        s += label(898,526,'Direct path',25,NAVY)
    s += G('key', link((37,747),(99,747),BLUE,3,14)
           +label(111,755,'Reference link',24,NAVY,'start')
           +link((290,747),(349,747),GREY,2.5,13)
           +label(362,755,'Other links',24,NAVY,'start')
           +line('M518 747H578','#8B9FA9',2.6,'9 8')
           +label(590,755,'Blocked LOS',24,NAVY,'start'))
    return s


def build(out, preview):
    out.mkdir(exist_ok=True,parents=True)
    all_files = []
    overview = ''
    for v,name in enumerate(NAMES,1):
        body = scene(v)
        note = ('<desc>One passive satellite at three alternative positions on a 600 km orbit. '
                'Slant ranges refer to the reference transmitter on a spherical Earth of radius '
                '6371 km. Icons, terrain details and local paths are schematic. '
                'The dashed line behind the obstruction is a geometric extension only.</desc>')
        target = out/(name+'.svg')
        target.write_text(sh.wrap(W,H,note+body,'Onboard identification and propagation'),
                          encoding='utf-8')
        all_files.append(target)
        ids = [e.get('id') for e in ET.parse(target).iter() if e.get('id')]
        assert len(ids)==len(set(ids))
        assert sorted(k for k in ids if k.startswith('tx-'))==['tx-dish','tx-plane','tx-ship','tx-tower']
        assert sum(k.startswith('satellite-') for k in ids)==3
        y = (v-1)*881
        overview += label(640,y+46,'S2'+chr(96+v)+'    '+TITLES[v-1],34,NAVY,face='Microsoft YaHei')
        overview += G('version-'+str(v),body.replace('id="',f'id="v{v}-'),f'translate(0 {y+62})')
    sheet = out/'S2-comparison.svg'
    sheet.write_text(sh.wrap(1280,2643,overview,'星地斜距与传播路径'),encoding='utf-8')
    all_files.append(sheet)
    with ZipFile(out/'S2-SVG.zip','w',ZIP_DEFLATED) as z:
        for f in all_files:
            z.write(f,f.name)
    if preview:
        from PyQt6.QtGui import QGuiApplication, QImage, QPainter
        from PyQt6.QtCore import Qt, QSize
        from PyQt6.QtSvg import QSvgRenderer
        app = QGuiApplication([])
        for f in all_files:
            r = QSvgRenderer(str(f))
            assert r.isValid()
            size = QSize(896,1850) if f==sheet else r.defaultSize()
            im = QImage(size,QImage.Format.Format_ARGB32)
            im.fill(Qt.GlobalColor.white)
            p = QPainter(im)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r.render(p)
            p.end()
            assert im.save(str(f.with_suffix('.png')))
    print('Saved',out)


if __name__=='__main__':
    build(Path(sys.argv[1]),'--preview' in sys.argv)
