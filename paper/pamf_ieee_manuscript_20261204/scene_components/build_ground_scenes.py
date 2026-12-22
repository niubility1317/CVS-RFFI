"""Ground collection plates. Run beside build_components.py. No embedded bitmaps."""
from pathlib import Path
from math import hypot, cos, sin, radians
from zipfile import ZipFile, ZIP_DEFLATED
import sys
import re
import build_components as icons

W, H = 1104, 692
X, Y = 552, 314
BG = '#F0F2F3'
INK = '#203B50'
RF = '#B65A2C'
IQ = '#205D91'
TEAL = '#106863'
EDGE = '#B4C1C9'
WHITE = '#FFFFFF'
G = icons.group

def box(x,y,w,h,color,outline=INK,sw=2.6,r=3):
    return icons.rect(x,y,w,h,color,outline,sw,r)

def line(d,color=INK,w=2.5,dash=''):
    extra=f' stroke-dasharray="{dash}"' if dash else ''
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{w}"{extra}/>'

def text(x,y,s,px=24,color=INK,bold=False,anchor='middle'):
    return (f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-family="Arial, Helvetica, sans-serif" '
            f'font-size="{px}" font-weight="{700 if bold else 400}" fill="{color}">{s}</text>')

def ellipse(x,y,rx,ry,color,border,sw=1.8,dash=''):
    extra=f' stroke-dasharray="{dash}"' if dash else ''
    return f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" fill="{color}" stroke="{border}" stroke-width="{sw}"{extra}/>'

def head(start,end,c,size):
    ex,ey=end
    dx,dy=ex-start[0],ey-start[1]
    norm=hypot(dx,dy)
    dx,dy=dx/norm,dy/norm
    a,b=ex-size*dx,ey-size*dy
    k=size*.45
    return icons.solid(f'M{ex:.2f} {ey:.2f}L{a-k*dy:.2f} {b+k*dx:.2f}L{a+k*dy:.2f} {b-k*dx:.2f}Z',c)

def arrow(start,end,radio=False,elbow=None):
    x,y=start
    ex,ey=end
    px,py=elbow if elbow else start
    span=hypot(ex-px,ey-py)
    ux,uy=(ex-px)/span,(ey-py)/span
    tip=12 if radio else 15
    lead=tip*.68
    shaft=f'M{x:.1f} {y:.1f}'
    if elbow:
        d=hypot(px-x,py-y)
        r=min(d*.4,span*.3,15)
        shaft+=f'L{px-r*(px-x)/d:.2f} {py-r*(py-y)/d:.2f} Q{px} {py} {px+r*ux:.2f} {py+r*uy:.2f}'
    shaft+=f'L{ex-lead*ux:.2f} {ey-lead*uy:.2f}'
    color=RF if radio else IQ
    return line(shaft,color,2.9 if radio else 3.8,'7.5 6' if radio else '')+head((px,py),end,color,tip)

def rx(n,x,y,flip=False):
    # Center at the face of the receiver. Its aerial extends above the body.
    pole=line('M-28 -17L-37 -43 M-31 -18H-24',TEAL,3.5)+icons.circ(-37,-43,2.9,TEAL)
    z=G(f'aerial-{n}',pole,'scale(-1 1)' if flip else '')
    z+=box(-44,-19,88,39,'#D5E9E5',TEAL,2.9,4)
    z+=box(-38,-13,56,27,WHITE,TEAL,1.5,2)
    z+=text(-10,7.6,'Rx'+str(n),20.5,TEAL,True)
    z+=icons.circ(30,-1,7.1,WHITE,TEAL,2.5)+line('M30 -1l3 -4',TEAL,1.9)
    z+=line('M-34 23h12M21 23h12',TEAL,3.4)
    return G(f'Rx{n}',z,f'translate({x} {y})')

def building():
    a=box(-76,-29,152,57,'#D2E3EE',INK,3,1)
    a+=box(-71,-36,142,7,'#86AFC8',INK,2.7,1)
    for x in (-67,42):
        for y in (-21,-6,9):
            a+=box(x,y,25,7,'#5D8FB0','none',0,1)
            a+=line(f'M{x+12.5} {y}v7','#D2E3EE',2.7)
    a+=box(-33,-60,66,90,'#F9FCFD',INK,3,2)
    a+=box(-37,-65,74,8,'#6796B5',INK,2.6,1)
    for y in (-48,-30,-12):
        a+=box(-23,y,46,12,INK,INK,1,2)
        a+=line(f'M-15 {y+6}H1',WHITE,1.9)
        a+=icons.circ(15,y+6,2.3,'#86D5C2')
    a+=box(-13,9,26,20,'#96B8CB',INK,2,0)
    a+=line('M0 9V28 M-85 30H85',INK,3.4)
    a+=text(0,63,'Training center',24,INK,True)
    return G('training-center',a,f'translate({X} {Y})')

def packet(x,y):
    s=box(-24,-14,48,28,WHITE,IQ,2.1,3)
    s+=line('M-18 0H-14Q-10 -16 -5 0T4 0T13 0H18',IQ,2.35)
    return G(f'packet-{x}-{y}',s,f'translate({x} {y})')

def source(kind,x,y,k,identity):
    fn,rad = {
        'dish': (icons.dish,(37,42)), 'truck': (icons.vehicle,(54,37)),
        'tower':(icons.tower,(32,45)), 'ship': (icons.ship,(58,32)),
        'buoy':(icons.buoy,(44,38)), 'sensor':(icons.field_station,(47,47)),
        'jet':(icons.aircraft,(59,29))
    }[kind]
    obj=fn('B')
    # Keep the selected geometry. Desaturate fills and make line weights consistent.
    for a,b in [('#1D3449',INK),('#477A9C','#6493B3'),('#D7E6EF','#DCEAF2'),('#CB6937','#D77B46')]:
        obj=obj.replace(a,b)
    obj=re.sub(r' id="[^"]+"','',obj)
    obj=re.sub(r'stroke-width="([0-9.]+)"',lambda m:f'stroke-width="{float(m[1])*1.1:.2f}"',obj)
    return G(identity,obj,f'translate({x} {y}) scale({k}) translate(-64 -46)'),rad

def connect(tx,ty,rx,ry,bounds,k,flip):
    dx,dy=rx-tx,ry-ty
    l=hypot(dx,dy)
    a,b=dx/l,dy/l
    if abs(a)<.15:
        f=bounds[1]*k+6
    else:
        f=k/hypot(a/bounds[0],b/bounds[1])+8
    # Stop outside the receiver body, leaving room for the aerial.
    pad=min(45/max(.001,abs(a)),22/max(.001,abs(b)))+6
    if dx*(-1 if flip else 1)>0 and dy>0 and .48<dy/abs(dx)<1.9:
        pad=max(pad,61)
    return arrow((tx+f*a,ty+f*b),(rx-pad*a,ry-pad*b),True)

def legend(packets=False):
    a=arrow((267,657),(335,657),True)+text(350,665,'RF signals',24,INK,False,'start')
    a+=arrow((569,657),(649,657))+text(666,665,'IQ samples',24,INK,False,'start')
    if packets:a+=packet(601,657)
    return G('legend',a)

# Receiver face, nearby radio emitters, and endpoint at the central facility.
SECTORS=[
    ((552,156),[('dish',398,75,.92),('tower',691,77,.88)],(552,239)),
    ((849,249),[('truck',845,128,.81),('sensor',990,267,.84)],(636,294)),
    ((736,450),[('ship',929,422,.85),('buoy',708,548,.8)],(646,330)),
    ((368,450),[('tower',396,548,.8),('truck',175,422,.85)],(458,330)),
    ((255,249),[('dish',114,267,.86),('sensor',259,128,.84)],(468,294))
]
CLUSTERS=[
    ((410,192),[('dish',245,163,.78),('tower',322,106,.71)],(480,266)),
    ((694,192),[('truck',859,163,.74),('sensor',782,106,.71)],(624,266)),
    ((859,351),[('tower',989,317,.74),('truck',981,394,.66)],(635,320)),
    ((552,481),[('ship',425,518,.74),('buoy',679,518,.78)],(552,393)),
    ((245,351),[('dish',115,317,.74),('sensor',123,394,.71)],(469,320))
]
LANES=[
    ((552,143),[('jet',416,71,.79),('tower',687,70,.82)],(552,239)),
    ((804,211),[('sensor',849,106,.82),('truck',978,206,.75)],(620,268)),
    ((804,419),[('ship',975,409,.82),('buoy',839,515,.79)],(648,327)),
    ((300,419),[('dish',129,409,.8),('sensor',265,515,.81)],(456,327)),
    ((300,211),[('tower',255,106,.83),('truck',126,206,.77)],(484,268))
]

def figure(variant,sites):
    layers=[ellipse(X,Y,541,303,BG,'#C3CDD3',1.9)]
    if variant=='A':
        # Radii are measured relative to the same ellipse to keep the five sectors equal.
        dividers=''
        for angle in (-120,-60,12,90,168):
            x=541*cos(radians(angle))
            y=303*sin(radians(angle))
            s=1/hypot(x/121,y/96)
            dividers+=line(f'M{X+s*x:.2f} {Y+s*y:.2f}L{X+.984*x:.2f} {Y+.984*y:.2f}',EDGE,1.95,'6 7')
        layers.append(G('local-boundaries',dividers))
    if variant=='B':
        for n,region in enumerate([(340,161,162,98),(764,161,162,98),(928,352,134,98),
                                    (552,510,202,87),(176,352,134,98)],1):
            layers.append(G(f'domain-{n}',ellipse(*region,'#FCFDFD','#AEBFC8',1.85,'7 6')))
    for n,((x,y),sources,target) in enumerate(sites,1):
        flip=n in ({'A':(1,3),'B':(1,3,4),'C':(1,3,5)}[variant])
        symbols=''
        signals=''
        for i,(kind,tx,ty,k) in enumerate(sources,1):
            obj,bounds=source(kind,tx,ty,k,f'area-{n}-{kind}-{i}')
            symbols+=obj
            signals+=G(f'rf-{n}-{i}',connect(tx,ty,x,y,bounds,k,flip))
        if variant=='C':
            elbow=[None,(620,211),(668,419),(436,419),(484,211)][n-1]
            start=[(552,174),(751,211),(751,419),(353,419),(353,211)][n-1]
            # The lower pair routes diagonally from the elbow into the center.
            marks=[(552,201),(689,211),(714,419),(390,419),(415,211)]
            samples=arrow(start,target,False,elbow)+packet(*marks[n-1])
        else:
            ex,ey=target
            dx,dy=ex-x,ey-y
            k=min(53/max(abs(dx),.1),31/max(abs(dy),.1))
            if dx<0 and dy<0 and not flip and .5<dy/dx<1.4:
                k=max(k,61/hypot(dx,dy))
            samples=arrow((x+dx*k,y+dy*k),target)
        layers.append(G(f'collection-{n}',signals+G(f'iq-{n}',samples)+symbols+rx(n,x,y,flip)))
    layers.extend((building(),legend(variant=='C')))
    return icons.wrap(W,H,'\n'.join(layers),'Ground training — five source receivers and a shared training center')

def export(folder):
    folder.mkdir(exist_ok=True,parents=True)
    names=['A-sectors','B-local-areas','C-sample-flow']
    files=[]
    for name,sites in zip(names,[SECTORS,CLUSTERS,LANES]):
        f=folder/(name+'.svg')
        f.write_text(figure(name[0],sites),encoding='utf-8',newline='\n')
        files.append(f)
    with ZipFile(folder/'PAMF-ground-training-SVG.zip','w',ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.name)
    return files


if __name__=='__main__':
    files=export(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('ground'))
    if '--preview' in sys.argv:
        from PyQt6.QtSvg import QSvgRenderer
        from PyQt6.QtGui import QGuiApplication,QPainter,QImage
        from PyQt6.QtCore import Qt
        app=QGuiApplication([])
        for f in files:
            renderer=QSvgRenderer(str(f))
            if not renderer.isValid():
                raise ValueError(f)
            image=QImage(W,H,QImage.Format.Format_ARGB32)
            image.fill(Qt.GlobalColor.white)
            painter=QPainter(image)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            renderer.render(painter)
            painter.end()
            if not image.save(str(f.with_suffix('.png'))):
                raise OSError(f)
    print('Exported:',*[f.name for f in files])
