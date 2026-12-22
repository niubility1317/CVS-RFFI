"""Single-LEO version of S2b. Rebuild with single_leo.py DIRECTORY [--preview]."""
from pathlib import Path
import sys
from xml.etree import ElementTree as ET
from zipfile import ZIP_DEFLATED, ZipFile

import build_components as sh
from build_ground_scenes import line
from build_onboard import walk, xy
from refine_ground import (DATA_BLUE, FINE_PALETTE, RF_OCHRE, device,
                           fine_ink, label, link)
from refine_onboard import TONE, NAVY, BLUE, RED

G, dot, box = sh.group, sh.circ, sh.rect
W, H = 1200, 625
TX, RX = (312, 449), (920, 162)
LEFT, RIGHT = 134, 507
AMBER, AUX, STEEL = '#AD5926', '#8199A8', '#506F82'
NAMES = ['S2b-single-LEO', 'S2b-single-LEO-multipath']


def earth():
    s = sh.solid('M10 542Q393 509 785 542Q999 551 1190 579V624H10Z', '#EEF1F2')
    s += sh.solid('M785 542Q999 551 1190 579V624H712Q740 600 779 591T785 542Z', '#E1EEF3')
    s += line('M10 542Q393 509 785 542', '#889EAB', 2.3)
    s += line('M785 542Q999 551 1190 579', '#86AABC', 2.3)
    for x,y in [(817,576),(885,602),(1117,605)]:
        s += line(f'M{x} {y}q10 -4 20 0t20 0t20 0', '#94B7C7', 2)
    return G('coast', s)


def building(x, top, w, bottom, shade='#E2E8EB'):
    s = box(x,top,w,bottom-top,shade,'#78909C',2)
    s += box(x+5,top-5,w-10,5,'#B0C2CA','#78909C',1.6)
    for y in range(top+15, bottom-16, 24):
        s += box(x+10,y,w-20,8,'#A8BBC5','none',0)
    return s


def satellite_art():
    """Flat LEO bus and articulated antenna. The feed is the local origin."""
    ink, _, light, copper = FINE_PALETTE
    white = '#FAFCFD'
    # Each two-section wing has an exposed hinge and a common array yoke.
    wings = box(-48,-3,96,6,light,ink,1.6)
    for side in (-1,1):
        g = box(34,-6,6,12,ink,ink,1.2,1)
        g += box(44,-20,93,40,white,ink,1.7,1.5)
        for x in (46,92):
            g += box(x,-18,43,36,'#628CA7','none',0)
            g += line(f'M{x} -6h43 M{x} 6h43 M{x+14.3} -18v36 M{x+28.7} -18v36',
                      '#DBEAF1',1.05)
        g += line('M90.5 -20V20',ink,1.6)
        wings += G('west-array' if side<0 else 'east-array',g,f'scale({side} 1)')
    bus = sh.path('M-14 -29L-11 -36H11L14 -29Z',light,ink,1.6)
    bus += sh.path('M-27 -20L-17 -29H17L27 -20V19L17 29H-17L-27 19Z',white,ink,1.8)
    bus += sh.path('M-27 -20L-17 -29V29L-27 19Z M17 -29L27 -20V19L17 29Z',light,ink,1.4)
    bus += box(-17,-24,34,9,'#CD905C',ink,1.4)
    bus += box(-11,-9,22,19,'#6C8EA2',ink,1.4,1)
    bus += line('M-6 -6V7 M0 -6V7 M6 -6V7',white,1.15)
    bus += box(-17,17,34,7,'#CD905C',ink,1.4)
    chassis = G('solar-wings',wings)+G('spacecraft-bus',bus)
    bracket = sh.path('M17 -39L37 -60L52 -53L32 -31Z',light,ink,1.65)
    assembly = G('antenna-mount',bracket)+G('spacecraft-platform',chassis,'translate(48 -75) rotate(12)')
    # The aperture is canted toward the transmitter. Its rim and feed remain
    # separate paths so the angle can be changed without moving any uplink.
    dish = dot(4,-53.5,5.6,white,ink,1.6)+dot(4,-53.5,2.25,ink)
    dish += sh.path('M-34 -23C-27 -56 27 -56 34 -23Z',light,ink,1.8)
    dish += sh.path('M-34 -23C-32 -34 32 -34 34 -23C32 -12 -32 -12 -34 -23Z',white,ink,1.6)
    dish += line('M-28 -22L0 -2L28 -22 M0 -23V-2',ink,1.6)
    dish += box(-4.5,-6,9,8,copper,ink,1.6,1.6)
    return assembly+G('receive-reflector',dish,'rotate(33)')


def spacecraft(fine):
    if fine:
        return G('leo-receiver',satellite_art(),f'translate({xy(RX)})')
    body = sh.satellite('B').split('>',1)[1].rsplit('</g>',1)[0]
    for a,b in zip(('#1D3449','#477A9C','#D7E6EF','#CB6937'), TONE):
        body = body.replace(a,b)
    return G('leo-receiver',body,f'translate({xy(RX)}) rotate(15) scale(1.76) translate(-64 -82)')


def processing(show_device_labels):
    s = label(32,41,'Onboard inference',31,NAVY,'start')
    s += line('M285 32H769L831 61' if show_device_labels else 'M285 32H769L822 57', '#9AB1BD', 1.9)
    for x,t,c in [(118,'Received IQ',NAVY),(348,'DURA',BLUE),(541,'PAMF',BLUE),(732,'Tx ID',NAVY)]:
        s += label(x,99,t,30,c)
    for a,b in [(217,278),(412,473),(607,665)]:
        s += link((a,89),(b,89),BLUE,2.8,13 if show_device_labels else 11)
    if show_device_labels:
        s += label(1062,201,'LEO satellite',27,NAVY)
    if not show_device_labels:
        s = fine_ink(s,.70).replace(BLUE,DATA_BLUE)
    return G('onboard-inference', s)


def background_links(fine):
    s = ''
    for a,b in [((215,187),(883,157)),((750,447),(913,180)),((1017,481),(928,181))]:
        s += link(a,b,AUX,1.65 if fine else 2.4,10 if fine else 12)
    return G('other-uplinks',s)


def structures():
    s = building(23,413,48,540,'#EDF1F3') + building(71,294,63,535)
    s += building(570,415,64,115+415,'#EDF1F3')+building(RIGHT,327,63,527)
    return G('urban-obstacles',s)


def obstruction():
    slope = (RX[1]-TX[1])/(RX[0]-TX[0])
    def los(x):
        return x, TX[1]+slope*(x-TX[0])
    b = los(RIGHT)
    s = line(f'M{xy(walk(TX,b,45))}L{xy(b)}',RED,3.8)
    s += line(f'M{xy(los(581))}L{xy(walk(RX,TX,58))}', '#96A7B1',2.6,'9 8')
    for c,w in [('white',9),(RED,4.6)]:
        s += line(f'M{RIGHT-9} {b[1]-9:.2f}l18 18m-18 0l18 -18',c,w)
    s += label(427,451,'Blockage',27,RED)
    s += line(f'M448 424L{RIGHT-8} {b[1]+16:.1f}', RED,1.8)
    return G('blocked-direct-ray',s)


def mirror_path(fine):
    image_x = 2*LEFT-TX[0]
    y = TX[1]+(RX[1]-TX[1])*(LEFT-image_x)/(RX[0]-image_x)
    p = LEFT,y
    s = link(walk(TX,p,45),walk(p,TX,21),AMBER,3.7,12 if fine else 15)
    s += line(f'M{xy(walk(p,TX,22))}L{xy(p)}',AMBER,3.7)
    s += link(p,walk(RX,p,20),AMBER,3.7,12 if fine else 16)
    s += dot(*p,4.6 if fine else 6.3,AMBER,'white',1.8)
    s += G('reflection-caption',label(0,-12,'Wall reflection',27,AMBER),
           'translate(375 325) rotate(-16.55)')
    if fine:
        s = fine_ink(s,.61).replace(AMBER,RF_OCHRE)
    return G('wall-reflected-ray',s)


def scattering():
    p = (LEFT,294)
    s = line(f'M{xy(walk(TX,p,44))}L{xy(p)}','white',8)
    s += link(walk(TX,p,44),walk(p,TX,11),BLUE,3,14,'9 6')
    s += link(p,walk(RX,p,49),BLUE,3,14,'9 6')
    s += dot(*p,5.5,BLUE,'white',1.7)
    s += G('scatter-caption',label(0,-11,'Scattered path',26,BLUE),
           'translate(336 260) rotate(-9.55)')
    return G('scattered-ray',s)


def draw(multi):
    fine = not multi
    s = fine_ink(earth(),.62) if fine else earth()
    s += processing(show_device_labels=multi)+spacecraft(fine)+background_links(fine)
    s += fine_ink(structures()+obstruction(),.62) if fine else structures()+obstruction()
    s += mirror_path(fine)
    if multi:
        s += scattering()
    for name,x,y,k in [('plane',139,181,1.22),('ship',1068,522,1.26),
                       ('dish',720,495,1.10),('tower',312,479.24,1.26)]:
        obj = device(name,x,y,k,FINE_PALETTE if fine else TONE,'tx-'+name,
                     panel_width=W if fine else None)
        s += G('ship-heading',obj,'rotate(6 1068 522)') if name=='ship' else obj
    if multi:
        s += label(312,565,'Reference Tx',27)
        s += label(709,575,'Earth station',25,STEEL)
    return s


def build(out,preview):
    out.mkdir(parents=True,exist_ok=True)
    icon = out/'LEO-satellite.svg'
    icon.write_text(sh.wrap(300,160,G('satellite',satellite_art(),'translate(102 139)'),
                            'LEO satellite with receive antenna'),encoding='utf-8')
    files = []
    overview = ''
    for i, name in enumerate(NAMES):
        body = draw(i==1)
        desc = ('<desc>A terrestrial transmitter is observed by a single passive LEO receiver. '
                'The gray broken line is only the geometric continuation of the blocked '
                'line of sight. The orange ray reflects off the left wall. '
                +('A blue dashed ray illustrates an additional scattered component. ' if i else '')
                +'Thin gray arrows denote signals from other transmitters. '
                'Geometry is schematic. DURA precedes PAMF when restoration is enabled.</desc>')
        f = out/(name+'.svg')
        f.write_text(sh.wrap(W,H,desc+body,'Single-satellite RF fingerprint identification'),
                     encoding='utf-8')
        files.append(f)
        y = 701*i
        overview += label(600,y+42,['S2b-1   遮挡与反射','S2b-2   遮挡、反射与散射'][i],
                          32,NAVY,face='Microsoft YaHei')
        overview += G('scene-'+str(i+1),body.replace('id="',f'id="p{i}-'),
                      f'translate(0 {y+58})')
    sheet = out/'S2b-comparison.svg'
    sheet.write_text(sh.wrap(W,1402,overview,'单星接收方案对比'),encoding='utf-8')
    files.append(sheet)
    with ZipFile(out/'S2b-single-LEO.zip','w',ZIP_DEFLATED) as z:
        for f in files+[icon]:
            root = ET.parse(f)
            ids = [el.get('id') for el in root.iter() if el.get('id')]
            assert len(ids)==len(set(ids))
            if f in files and f!=sheet:
                assert ids.count('leo-receiver')==1
                assert sorted(k for k in ids if k.startswith('tx-'))==['tx-dish','tx-plane','tx-ship','tx-tower']
            z.write(f,f.name)
    if preview:
        from PyQt6.QtGui import QGuiApplication, QImage, QPainter
        from PyQt6.QtCore import Qt, QSize
        from PyQt6.QtSvg import QSvgRenderer
        app = QGuiApplication([])
        for f in files+[icon]:
            r = QSvgRenderer(str(f))
            assert r.isValid()
            size = QSize(960,1122) if f==sheet else QSize(900,480) if f==icon else r.defaultSize()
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
