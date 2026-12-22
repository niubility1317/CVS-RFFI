"""Draw six original, editable flat spacecraft studies on the selected S2b-1 plate."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED
import sys

import build_components as svg
from build_ground_scenes import line
from refine_ground import label
import single_leo as scene

G, solid, dot = svg.group, svg.solid, svg.circ
I, W, L, M, B, D, A = '#29475D', '#FFFFFF', '#E3EDF1', '#9FBDCC', '#628FA9', '#335D78', '#CB874E'


def path(d, fill, w=1.7):
    return svg.path(d, fill, I, w)


def rect(x,y,w,h,fill,rad=0,sw=1.7):
    return svg.rect(x,y,w,h,fill,I,sw,rad)


def pane(w,h,n,m,color=B,weight=1.55):
    s = rect(0,0,w,h,color,1,weight)
    s += line(' '.join([f'M{w*j/n:.2f} 1V{h-1}' for j in range(1,n)]+
                       [f'M1 {h*j/m:.2f}H{w-1}' for j in range(1,m)]),'#E6F0F3',1.15)
    return s


def slim():
    # A slender, interrupted solar array and an edge-on parabolic antenna.
    s = rect(-47,-2.5,94,5,M)
    for side in (-1,1):
        cells = rect(28,-5,5,10,I,1)
        for j in range(3):
            cells += G(f'cell-{side}-{j}',pane(28,34,2,2,B),f'translate({38+j*31} -17)')
        s += G('wing-'+str(side),cells,f'scale({side} 1)')
    s += rect(-12,-29,24,8,M,2)
    s += rect(-23,-23,46,47,W,3)
    s += rect(-23,-15,46,8,A,0,1.4)
    s += line('M-13 2H13M-13 8H13M-13 14H13',I,1.45)
    s += path('M-11 24H11L8 33H-8Z',M)
    s += path('M-37 51Q0 9 37 51Z',L)
    s += line('M-29 51L0 70L29 51M0 51V70',I,1.9)
    s += dot(0,70,4.3,A,I,1.6)
    return G('slim-bus',s,'rotate(22) translate(0 -70)')


def single_wing():
    # A long one-sided deployable wing, a low-profile platform and a flat RF aperture.
    s = path('M50 -52L60 -59H91V-47H50Z',M)
    s += rect(71,-62,8,21,I,1)
    cells = ''
    for j in range(3):
        cells += G('panel-'+str(j),pane(46,63,3,4,D),f'translate({j*50} 0)')
    s += G('solar-blanket',cells,'matrix(1 0 .26 1 78 -87)')
    s += path('M-20 -60L-2 -78H55L68 -64V-12L49 3H-20Z',M)
    s += path('M-20 -60L-2 -78H55L38 -60Z',W)
    s += path('M38 -60L55 -78L68 -64L51 -46Z',L)
    s += path('M-20 -60H38L51 -46V3H-20Z',W)
    s += rect(-20,-46,71,8,A,0,1.25)
    s += rect(-13,-31,57,27,L,1.5)
    s += line('M1 -29V-6 M15.5 -29V-6 M30 -29V-6 M-11 -17H42',B,1.25)
    s += path('M-5 -78L1 -84H35L29 -78Z',M)
    s += line('M12 -84V-99M21 -84V-93',I,1.8)
    return G('planar-receiver',s,'translate(10 -6) rotate(-12)')


def drum():
    # A cylindrical bus in profile. The reflector opens down and to the left.
    s = rect(39,-46,8,97,M)
    for i in [-1,1]:
        s += G('bank-'+str(i),pane(49,70,3,4,B),f'scale(1 {i}) translate(19 37)')
    s += path('M12 -25H85Q102 0 85 25H12Z',L)
    s += path('M76 -25H87Q105 0 87 25H76Q91 0 76 -25Z',M)
    s += path('M24 -25H34Q50 0 34 25H24Q40 0 24 -25Z',A,1.4)
    s += path('M12 -25C30 -25 30 25 12 25C-4 25 -4 -25 12 -25Z',W)
    s += line('M49 -12H70M51 -5H72',I,1.4)
    s += rect(-4,-6,17,12,M,1)
    s += path('M-23 -43C14 -35 14 35 -23 43Z',M)
    s += path('M-23 -43C-48 -43 -48 43 -23 43C2 43 2 -43 -23 -43Z',W)
    s += line('M-27 -33L-56 0L-27 33M-23 0H-56',I,1.8)
    s += dot(-56,0,4.3,A,I,1.7)
    return G('cylindrical-bus',s,'rotate(-30) scale(.93) translate(56 0)')


def oblique():
    # Parallel projection. Wing chords and the upper deck share the same two axes.
    s = path('M-57 -76L131 -118L134 -113L-54 -71Z',M)
    for i,x,y in [(0,-116,-81),(1,89,-127)]:
        wing = pane(80,40,4,2,'#759CB1')
        wing += line('M39.9 0V40',I,1.55)
        s += G('tilted-wing-'+str(i),wing,f'matrix(1 -.225 .53 .86 {x} {y})')
    s += path('M-1 -102L59 -116L90 -88L30 -74Z',W)
    s += path('M30 -74L90 -88V-43L30 -29Z',M)
    s += path('M-1 -102L30 -74V-29L-1 -57Z',L)
    s += path('M-1 -91L30 -63L90 -77V-67L30 -53L-1 -81Z',A,1.4)
    s += line('M30 -74V-30 M41 -44L80 -53 M41 -39L80 -48',I,1.4)
    s += path('M17 -99L53 -107L69 -93L33 -85Z',L,1.4)
    s += path('M11 -38L23 -54L40 -41L28 -24Z',I)
    dish = path('M-38 -23C-27 -61 28 -61 38 -23Z',M)
    dish += path('M-38 -23C-38 -42 38 -42 38 -23C38 -4 -38 -4 -38 -23Z',W)
    dish += line('M-32 -23L0 -1L32 -23M0 -24V-1',I,1.65)
    dish += dot(0,0,4.3,A,I,1.5)
    return s+G('pointed-aperture',dish,'rotate(35)')


def solid_mark():
    # Negative space separates the bus, feed and photovoltaic sections.
    c = '#315C76'
    s = solid('M-22 -25H22V24H-22Z M-12 -15H12V-11H-12Z',c)
    s += solid('M-13 -34H13V-28H-13Z M-9 27H9V33H-9Z',c)
    for i in (-1,1):
        wing = solid('M23 -3H39V3H23Z',c)
        for x in (39,63,87,111):
            wing += svg.rect(x,-19,21,38,c,'none',0,1.8)
        s += G('ink-wing-'+str(i),wing,f'scale({i} 1)')
    s += solid('M-33 53Q0 13 33 53Z',c)
    s += line('M-23 56L0 71L23 56',c,2.2)
    s += dot(0,71,4.6,c)
    return G('single-ink',s,'rotate(13) translate(0 -71)')


def cube():
    # CubeSat with crossed tape antennas and tiled, body-mounted solar cells.
    s = line('M-20 -79L-65 -125 M39 -102L84 -144 M21 -25L89 -4 M-6 -37L-57 -17',I,2)
    s += path('M-41 -81L30 -117L77 -95L6 -59Z',L)
    s += path('M-41 -81L6 -59V-7L-41 -29Z',W)
    s += path('M6 -59L77 -95V-43L6 -7Z',M)
    s += G('deck',pane(64,36,4,2,D),'matrix(1 -.5 1 .46 -32 -81)')
    s += G('side',pane(61,39,4,2,B),'matrix(1 -.51 0 1 11 -55)')
    s += path('M-41 -70L6 -48V-39L-41 -61Z',A,1.4)
    s += G('patch',rect(-13,-12,26,24,L,2)+rect(-8,-7,16,14,W,1,1.3),'translate(-17 -36) skewY(25)')
    s += dot(-3,-13,3.8,A,I,1.4)
    return G('nanosatellite',s,'translate(10 1) rotate(9)')


DESIGNS = [
    ('V1','细长双翼',slim, (812,52)),
    ('V2','单翼平板',single_wing, (887,80)),
    ('V3','圆筒机身',drum, (911,65)),
    ('V4','斜视双翼',oblique, (798,75)),
    ('V5','单色剪影',solid_mark, (795,54)),
    ('V6','立方星',cube, (862,74)),
]


def in_scene(art,leader):
    body = scene.draw(False)
    x,y = leader
    body = body.replace('M285 32H769L822 57', f'M285 32H769L{x} {y}')
    return body.replace(scene.spacecraft(True),G('leo-receiver',art,'translate(920 162)'))


def check(file):
    root = ET.parse(file)
    ids = [e.get('id') for e in root.iter() if e.get('id')]
    assert len(ids)==len(set(ids))
    assert not any(e.tag.endswith('}image') for e in root.iter())
    if 'S2b-1-' in file.name:
        assert ids.count('leo-receiver')==1
        assert sum(k.startswith('tx-') for k in ids)==4


def export(out):
    from PyQt6.QtGui import QGuiApplication, QPainter, QImage
    from PyQt6.QtCore import QByteArray, Qt, QSize
    from PyQt6.QtSvg import QSvgRenderer
    app = QGuiApplication([])
    def render(f,w,h):
        r = QSvgRenderer(str(f))
        assert r.isValid()
        im = QImage(QSize(w,h),QImage.Format.Format_ARGB32)
        im.fill(Qt.GlobalColor.white)
        p = QPainter(im)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r.render(p)
        p.end()
        assert im.save(str(f.with_suffix('.png')))

    out.mkdir(exist_ok=True,parents=True)
    files = []
    def save(name,width,height,body,title):
        f = out/(name+'.svg')
        f.write_text(svg.wrap(width,height,body,title),encoding='utf-8',newline='\n')
        check(f)
        files.append(f)
        return f

    def caption(code,title):
        return label(0,0,code,24,D,'start','Arial')+label(47,0,title,21,I,'start','Microsoft YaHei')

    gallery = ''
    full = ''
    for i,(code,title,fn,leader) in enumerate(DESIGNS):
        art = fn()
        temp = svg.wrap(400,300,G('glyph',art),'Dimensions')
        r = QSvgRenderer(QByteArray(temp.encode()))
        b = r.boundsOnElement('glyph')
        assert r.isValid() and b.width()>30
        print(code, b)
        # Normalize the previews without changing the shared attachment point in the scene.
        scale = min(306/b.width(),172/b.height())
        tx = 177-b.center().x()*scale
        ty = 100-b.center().y()*scale
        centered = G('receiver',art,f'translate({tx:.3f} {ty:.3f}) scale({scale:.4f})')
        icon = save('LEO-'+code,354,200,centered,'LEO '+code)
        render(icon,708,400)
        plate = in_scene(art,leader)
        variant = save('S2b-1-'+code,scene.W,scene.H,plate,'Onboard inference '+code)
        render(variant,scene.W,scene.H)
        col,row = i%2,i//2
        x,y = 408*col,264*row
        heading = G('name-'+code,caption(code,title),'translate(34 237)')
        gallery += G('icon-'+code,G('graphic-'+code,centered.replace('id="',f'id="{code}-'),
                                      'translate(27 5)')+heading,f'translate({x} {y})')
        x,y = 1240*col,714*row
        heading = G('name-'+code,caption(code,title),'translate(36 43) scale(1.5)')
        full += G('plate-'+code,heading+G('figure-'+code,plate.replace('id="',f'id="{code}-'),
                                            'translate(20 66)'),f'translate({x} {y})')
    gallery += line('M408 18V774 M25 263H791 M25 527H791','#DEE7EC',1.1)
    full += line('M1240 32V2110 M28 714H2452 M28 1428H2452','#D5E1E8',1.8)
    icons = save('LEO-options',816,792,gallery,'卫星造型对比')
    scenes = save('S2b-options',2480,2142,full,'S2b-1 单星场景对比')
    render(icons,1224,1188)
    render(scenes,1488,1285)
    with ZipFile(out/'LEO-SVG.zip','w',ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)


if __name__=='__main__':
    export(Path(sys.argv[1]))
