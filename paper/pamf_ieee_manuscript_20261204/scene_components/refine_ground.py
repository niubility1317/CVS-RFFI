"""Editable, flat alternatives for the five-domain ground data collection scene."""
from math import cos, hypot, radians, sin
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import re
import sys

import build_components as shape
from build_ground_scenes import ellipse, head, line

G, box, dot, path = shape.group, shape.rect, shape.circ, shape.path
W,H = 1040,620
INK = '#223C50'
WHITE = '#FFFFFF'
BACK = '#EEF0F1'
FONTS = 'Times New Roman'
C = (520,288)
# Stroke targets are specified for a plate 1040 units wide. Keep glyphs
# equally fine when the same equipment is enlarged in the inference panel.
FINE_PALETTE = ('#304D62','#88A9BB','#E2ECF1','#C17B4B')
DATA_BLUE, RF_OCHRE = '#216589', '#AE6239'


def fine_ink(svg, factor):
    def stroke(m):
        width = float(m[1])
        return f'stroke-width="{width*factor:.3f}"' if width else m[0]
    return re.sub(r'stroke-width="([\d.]+)"', stroke, svg)


def fine_glyph(svg, scale, panel_width):
    # 1.38 units for an ordinary outline, with thinner internal details.
    return fine_ink(svg, 1.38/2.5 * panel_width/(W*scale))


def label(x,y,t,size=26,c=INK,anchor='middle',face=FONTS):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
            f'font-family="{face}" fill="{c}">{t}</text>')


def number(x,y,n,style):
    if style==3:
        return label(x,y,'Rx'+str(n),21,'#194E60',face='Arial')
    s=(f'<tspan font-style="italic">R</tspan>'
       f'<tspan font-size="18" dy="5">{n}</tspan>')
    return label(x,y,s,26,INK)


def link(a,b,c,w,tip,dash='',bend=0):
    x,y=a
    u,v=b
    dx,dy=u-x,v-y
    dist=hypot(dx,dy)
    q=((x+u)/2-dy*bend/dist,(y+v)/2+dx*bend/dist)
    ll=hypot(u-q[0],v-q[1])
    xx,yy=u-(u-q[0])*tip*.67/ll,v-(v-q[1])*tip*.67/ll
    run=f'M{x:.1f} {y:.1f}Q{q[0]:.1f} {q[1]:.1f} {xx:.1f} {yy:.1f}'
    return line(run,c,w,dash)+head(q,b,c,tip)


def device(k,x,y,scale,theme,key,*,panel_width=None):
    fn={'dish':shape.dish,'ship':shape.ship,'tower':shape.tower,
        'field':shape.field_station,'car':shape.vehicle,'buoy':shape.buoy,
        'plane':shape.aircraft}[k]
    artwork=fn('B')
    artwork=re.sub(' id="[^"]+"','',artwork)
    for src,dst in zip(('#1D3449','#477A9C','#D7E6EF','#CB6937'),theme):
        artwork=artwork.replace(src,dst)
    if panel_width:
        artwork=fine_glyph(artwork,scale,panel_width)
    else:
        artwork=re.sub(r'stroke-width="([\d.]+)"',lambda m:f'stroke-width="{float(m[1])*1.18:.2f}"',artwork)
    return G(key,artwork,f'translate({x} {y}) scale({scale}) translate(-64 -46)')


def radio(x,y,n,style,color,tag):
    # One antenna and one RF front end per reception domain.
    if style==4:
        s=line('M0 12V-10L-15 -27 M0 -10L15 -27 M-15 12H15',color,4)
        s+=box(-8,3,16,9,color,'none',0,0)
    elif style==1:
        s=line('M0 -5V-16L-12 -29 M0 -16L12 -29',INK,3.1)
        s+=box(-24,-5,48,18,WHITE,INK,2.6,1)
        s+=line('M-17 4H0',INK,2.4)+dot(10,4,2.1,color)+dot(17,4,2.1,color)
        s+=line('M-18 16H-12M12 16H18',INK,2.6)
    elif style==2:
        s=line('M-13 -10V-29M-18 -29H-8',INK,2.8)
        s+=box(-26,-9,52,24,WHITE,INK,2.4,2)
        s+=box(-21,-4,28,14,color,'none',0,1)
        s+=line('M-18 3h4l3 -4 5 8 4 -6 3 2h3',WHITE,1.7)
        s+=dot(16,3,4.2,WHITE,INK,2.1)+line('M16 3L18 1',INK,1.5)
    else:
        s=line('M0 -3V-19L-12 -31 M0 -19L12 -31',color,3.6)
        s+=box(-24,-4,48,19,color,'none',0,2)
        s+=line('M-17 5H-3',WHITE,2.3)+dot(10,5,2.1,WHITE)+dot(17,5,2.1,WHITE)
    a,b=tag
    s+=number(a,b,n,style)
    return G('Rx'+str(n),s,f'translate({x} {y})')


def hub(style,x,y):
    # A compact row of server racks replaces an architectural facade.
    s=''
    if style==4:
        for a,h in [(-50,43),(18,43),(-16,64)]:
            s+=box(a,24-h,32,h,'#FFFFFF',INK,2.6,1)
            for j in range(2 if h==43 else 3):
                row=31-h+16*j
                s+=box(a+5,row,22,10,'#385E78','none',0,1)
                s+=dot(a+21,row+5,1.7,'#FFFFFF')
        s+=line('M-60 25H60',INK,2.7)
    elif style==1:
        for a in [-43,2]:
            s+=box(a,-42,41,69,WHITE,INK,2.45,1.2)
            for b in (-35,-18,-1):
                s+=box(a+5,b,31,12,'#D5E3EE',INK,1.8,1)
                s+=line(f'M{a+10} {b+6}h9',INK,1.65)+dot(a+30,b+6,1.95,'#255C8C')
            s+=line(f'M{a+6} 19h29',INK,1.9)
        s+=line('M-51 28H51',INK,2.6)
    elif style==2:
        for a in (-57,26):
            s+=box(a,-20,31,46,'#D2E0E8',INK,2.5,1)
            for b in (-12,-1,10):
                s+=line(f'M{a+7} {b}h17','#67899A',3.6)
        s+=box(-26,-43,52,69,WHITE,INK,2.6,1)
        for b in (-36,-17,2):
            s+=box(-20,b,40,14,'#2B586F','none',0,1)
            s+=line(f'M-14 {b+7}h10',WHITE,2)+dot(13,b+7,2.1,'#D0EBE5')
        s+=line('M-63 27H63',INK,2.6)
    else:
        for b in (-45,-20,5):
            s+=box(-42,b,84,21,'#214961','none',0,2.5)
            for j in (-33,-28,-23,-18):
                s+=line(f'M{j} {b+8}v5','#B6D0D9',2)
            s+=dot(23,b+10.5,2.5,WHITE)+dot(32,b+10.5,2.5,'#91C6C9')
    s+=label(0,57,'Training center',26 if style!=3 else 22,INK,face='Arial' if style==3 else FONTS)
    return G('training-center',s,f'translate({x} {y})')


def terrain(style):
    s=ellipse(520,288,508,276,BACK,'#BEC9D0',1.55)
    if style==1:
        for i,(x,y,rx,ry) in enumerate([(331,144,146,86),(709,144,146,86),
                                         (872,322,134,89),(520,465,193,77),(168,322,134,89)],1):
            s+=ellipse(x,y,rx,ry,'#FFFFFF','#CAD4DA',1.7)
    if style==2:
        # A single quiet shoreline separates the maritime sources from the land receiver.
        def at(angle):
            return f'{520+508*cos(radians(angle)):.3f} {288+276*sin(radians(angle)):.3f}'
        rim=(f'M{at(-6)} C972 294 944 333 890 326 C821 318 802 288 764 318 '
             'C791 346 768 367 770 391 C778 418 735 427 695 433 '
             'C665 436 654 449 633 465 C609 483 580 470 553 504 '
             f'C536 526 498 518 {at(96)} A508 276 0 0 0 {at(-6)}Z')
        s+=path(rim,'#DCE9EF','#AABFCA',1.6)
        s+=ellipse(520,288,508,276,'none','#BBC7CE',1.55)
        for d in ('M312 48 Q347 127 399 167T433 206','M732 47 Q710 109 655 144T609 194',
                  'M994 261Q943 314 830 292T630 300','M463 549Q487 521 487 475T504 372',
                  'M48 381Q103 356 168 354T385 302'):
            s+=line(d,'#AFBFC6',1.65,'5 6')
    if style==3:
        for x,y,a,b in [(520,104,176,76),(244,212,159,84),(796,212,159,84),
                        (747,409,173,95),(293,409,173,95)]:
            s+=ellipse(x,y,a,b,'#FFFFFF','none',0)
    return G('ground-domains',s)


def legend(style,color,rf):
    face='Arial' if style==3 else FONTS
    f=23 if style==3 else 25
    return G('link-key',link((279,595),(342,595),rf,2.45,11,'6 6')+
             label(357,603,'RF signals',f,INK,'start',face)+
             link((565,595),(628,595),color,3.5,14)+
             label(644,603,'IQ samples',f,INK,'start',face))


# Each record locates a receiver, its label, the uplink endpoints, and the
# two local RF paths. Coordinates are deliberately set for the physical glyphs.
SITES={
1:[
 ((392,159),(0,42),(424,175),(475,239),[
   ('dish',245,157,.73,(277,159),(359,162)), ('tower',310,104,.68,(331,125),(367,147))]),
 ((648,159),(0,42),(616,175),(565,239),[
   ('car',795,160,.71,(750,158),(680,162)), ('field',733,105,.65,(703,132),(673,149))]),
 ((820,325),(0,42),(784,322),(574,289),[
   ('tower',927,284,.70,(903,294),(849,319)),('car',915,364,.69,(878,355),(849,337))]),
 ((520,455),(0,44),(520,418),(520,360),[
   ('ship',397,475,.74,(446,468),(488,458)),('buoy',643,472,.72,(601,465),(552,457))]),
 ((220,325),(0,42),(256,322),(466,289),[
   ('tower',117,283,.70,(141,295),(190,318)),('dish',126,361,.68,(158,351),(190,336))])
],
2:[
 ((511,141),(43,14),(514,167),(516,235),[
   ('dish',410,74,.80,(442,95),(480,125)),('tower',637,73,.78,(610,91),(542,125))]),
 ((762,216),(0,43),(728,222),(589,274),[
   ('car',817,111,.77,(807,143),(778,198)),('field',934,220,.82,(890,223),(796,220))]),
 ((688,383),(-44,17),(654,367),(591,304),[
   ('ship',857,398,.88,(798,394),(722,386)),('buoy',741,473,.78,(720,451),(702,406))]),
 ((338,395),(-20,45),(371,378),(451,304),[
   ('field',398,492,.79,(376,454),(355,416)),('car',172,401,.80,(226,401),(304,398))]),
 ((253,232),(0,43),(285,239),(451,273),[
   ('dish',110,258,.84,(149,245),(219,237)),('tower',222,118,.74,(226,153),(238,196))])
],
3:[
 ((520,118),(50,31),(520,143),(520,234),[
   ('plane',409,92,.72,(457,100),(490,118)),('tower',630,92,.72,(603,99),(550,118))]),
 ((730,224),(0,41),(696,225),(567,267),[
   ('car',879,227,.72,(832,228),(760,227)),('field',816,166,.64,(781,191),(750,210))]),
 ((674,398),(0,42),(652,373),(580,289),[
   ('buoy',798,444,.70,(757,433),(704,406)),('ship',837,366,.79,(784,371),(702,393))]),
 ((366,398),(0,42),(388,373),(460,289),[
   ('car',218,371,.73,(268,379),(336,393)),('field',261,447,.70,(300,430),(336,408))]),
 ((310,224),(0,41),(344,225),(473,267),[
   ('dish',164,225,.79,(199,226),(280,227)),('tower',231,168,.66,(254,188),(289,210))])
],
4:[
 ((318,174),(0,43),(343,188),(471,251),[
   ('dish',202,183,.86,(241,181),(291,174)),('tower',340,82,.75,(338,117),(326,139))]),
 ((722,174),(0,43),(697,188),(569,251),[
   ('car',842,181,.81,(793,181),(748,174)),('field',700,80,.83,(705,120),(714,139))]),
 ((775,352),(0,43),(747,347),(588,295),[
   ('tower',931,305,.82,(902,319),(801,348)),('car',875,407,.75,(829,392),(795,366))]),
 ((520,456),(0,43),(520,419),(520,360),[
   ('ship',360,479,.89,(418,480),(493,457)),('buoy',680,478,.84,(632,477),(546,457))]),
 ((265,352),(0,43),(293,347),(452,295),[
   ('dish',109,305,.86,(149,318),(239,348)),('field',165,403,.77,(201,391),(244,366))])
]}


def scene(style):
    primary,rf,theme={
        1:(DATA_BLUE, RF_OCHRE, FINE_PALETTE),
        2:('#166B70','#916443',('#354F61','#6D93A8','#DFE9EF','#C08250')),
        3:(DATA_BLUE, RF_OCHRE, FINE_PALETTE),
        4:('#195882','#606E78',('#354E61','#86A4B5','#D7E4EB','#BB764F'))
    }[style]
    fine=style in (1,3)
    content=fine_ink(terrain(style),.72) if fine else terrain(style)
    for n,(pos,tag,origin,dest,txs) in enumerate(SITES[style],1):
        lines=''
        devices=''
        for m,(kind,x,y,k,a,b) in enumerate(txs,1):
            lines+=G(f'rf-{n}-{m}',link(a,b,rf,1.45 if fine else 2.6,9 if fine else 11,'5.8 5.5'))
            devices+=device(kind,x,y,k,theme,f'tx-{n}-{m}-{kind}',panel_width=W if fine else None)
        bend=(0,3,-4,0,-3,4)[n] if style==2 else 0
        data=G('samples-'+str(n),link(origin,dest,primary,1.95 if fine else 3.6,11 if fine else 14,bend=bend))
        if fine:
            receiver=fine_ink(radio(*pos,n,1,primary,tag),.58)
        else:
            receiver=radio(*pos,n,style,primary,tag)
        content+=G(f'region-{n}',lines+data+devices+receiver)
    if fine:
        content+=fine_ink(hub(1,*C),.63)
        content+=G('link-key',link((279,595),(342,595),rf,1.45,9,'5.8 5.5')+
                   label(357,603,'RF signals',25,INK,'start')+
                   link((565,595),(628,595),primary,1.95,11)+
                   label(644,603,'IQ samples',25,INK,'start'))
    else:
        content+=hub(style,*C)+legend(style,primary,rf)
    return shape.wrap(W,H,content,'Source data collection for ground training')


def export(folder,preview):
    folder.mkdir(exist_ok=True,parents=True)
    names=['B1-contours','B2-coast','B3-grouped','B4-minimal']
    files=[]
    for i,name in enumerate(names,1):
        f=folder/(name+'.svg')
        f.write_text(scene(i),encoding='utf-8',newline='\n')
        files.append(f)
    panels=box(0,0,2180,1460,WHITE,'none',0,0)
    for i,(f,title) in enumerate(zip(files,['细线分区','陆海分布','留白分组','极简天线'])):
        ox,oy=25+(i%2)*1090,20+(i//2)*726
        inner=f.read_text(encoding='utf-8').split('</title>',1)[1].split('</svg>',1)[0]
        inner=inner.replace('id="',f'id="b{i+1}-')
        heading=label(520,43,'B'+str(i+1)+'    '+title,36,INK,face='Microsoft YaHei')
        panels+=G(f'option-{i+1}',heading+f'<g transform="translate(0 64)">{inner}</g>',f'translate({ox} {oy})')
    overview=folder/'Ground-comparison.svg'
    overview.write_text(shape.wrap(2180,1460,panels,'PAMF 地面样本采集方案对比'),encoding='utf-8')
    if preview:
        from PyQt6.QtSvg import QSvgRenderer
        from PyQt6.QtGui import QGuiApplication, QPainter, QImage
        from PyQt6.QtCore import Qt
        app=QGuiApplication([])
        for f in files+[overview]:
            r=QSvgRenderer(str(f))
            assert r.isValid()
            im=QImage(r.defaultSize(),QImage.Format.Format_ARGB32)
            im.fill(Qt.GlobalColor.white)
            p=QPainter(im)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            r.render(p)
            p.end()
            assert im.save(str(f.with_suffix('.png')))
    with ZipFile(folder/'PAMF-ground-refinements.zip','w',ZIP_DEFLATED) as z:
        for f in files+[overview]:
            z.write(f,f.name)
    print('Exported',*[p.name for p in files])


if __name__=='__main__':
    export(Path(sys.argv[1]),'--preview' in sys.argv)
