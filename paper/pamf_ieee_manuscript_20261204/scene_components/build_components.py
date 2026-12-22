"""Build the editable flat SVG library for choosing the next PAMF scene artwork."""
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile, ZIP_DEFLATED
import sys

INK = '#1D3449'
BLUE = '#477A9C'
PALE = '#D7E6EF'
WARM = '#CB6937'
PAPER = '#FFFFFF'
NS = 'http://www.w3.org/2000/svg'
STYLES = [('A', '轮廓线稿'), ('B', '平面配色'), ('C', '单色剪影')]


def path(d, fill='none', stroke=INK, w=2.5):
    return (f'<path d="{d}" fill="{fill}" stroke="{stroke}" stroke-width="{w}" '
            'fill-rule="evenodd"/>')


def solid(d, c=INK):
    return path(d, c, 'none', 0)


def rect(x, y, w, h, fill='none', stroke=INK, sw=2.5, r=0):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>')


def circ(x, y, r, fill=INK, stroke='none', w=0):
    return f'<circle cx="{x}" cy="{y}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{w}"/>'


def group(key, body, transform=''):
    transform = f' transform="{transform}"' if transform else ''
    return f'<g id="{key}"{transform}>\n{body}\n</g>'


def palette(style):
    return (PAPER, PAPER, PAPER, INK) if style == 'A' else (PALE, BLUE, WARM, WARM)


def satellite(style):
    light, blue, warm, accent = palette(style)
    if style == 'C':
        parts = solid('M43 29H85V58H43Z M48 34H80V38H48Z')
        parts += solid('M34 40H44V47H34Z M84 40H94V47H84Z')
        for x in (6, 23, 90, 107):
            parts += rect(x, 29, 15, 29, INK, 'none', 0, 1)
        parts += solid('M52 26V21H76V26Z M59 60H69V64H59Z M47 76Q64 54 81 76Z')
        parts += path('M64 75V81', w=3)
        parts += circ(64,82,2.8)
        return group('spacecraft', parts, 'rotate(-14 64 46) translate(0 -4)')
    parts = path('M36 38H92V44H36Z',light)
    for x in (6,87):
        parts += rect(x,26,35,30,blue,INK,2.4,1)
        for k in range(1,4):
            parts += path(f'M{x+8.75*k} 27V55',stroke=INK if style=='A' else PAPER,w=1.45)
        parts += path(f'M{x+1} 41h33',stroke=INK if style=='A' else PAPER,w=1.5)
    parts += path('M59 55V66H69V55Z M55 24V17H73V24Z',light)
    parts += rect(47,23,34,35,warm,INK,2.6,2)
    parts += rect(53,29,22,10,light,INK,2,1)
    parts += path('M54 46H66 M54 51H66',w=1.8)
    parts += circ(74,49,2.5)
    parts += path('M47 74Q64 53 81 74Z',light)
    parts += path('M49 74L64 82L79 74',w=1.8)
    parts += circ(64,82,2.6)
    return group('spacecraft', parts, 'rotate(-18 64 44) translate(0 -2)' if style=='A' else 'rotate(-9 64 44) translate(0 -2)')


def dish(style):
    light, blue, warm, accent = palette(style)
    # Dish axis points skyward to the right; the pedestal is anchored at the focus support.
    if style=='C':
        return (solid('M29 12Q17 84 93 58Z M25 80H81V86H25Z')
                + solid('M44 54L34 80H72L62 57H55L62 74H44L51 54Z')
                + path('M31 13L83 10L92 55 M61 33L83 10',w=3.4)+circ(83,10,4.8))
    s=path('M44 51L33 79H73L61 54Z',light)
    s+=path('M51 60L44 73H62L56 60Z',PAPER,w=2)
    s+=rect(25,79,56,6,blue,INK,2.3,1)
    s+=path('M29 13Q18 84 95 58Z',blue)
    s+=path('M29 13Q54 47 95 58Q58 36 29 13Z',light,w=2.1)
    s+=path('M32 15L83 10L93 55 M58 35L83 10',w=2.2)
    s+=path('M77 9L83 4L91 11L85 17Z',warm,w=2.1)
    return group('uplink-dish',s)


def ship(style):
    light, blue, warm, accent = palette(style)
    if style=='C':
        s=solid('M6 55H78L92 50H122L107 73H19Z M24 61H41V65H24Z M99 57H109V61H99Z')
        s+=solid('M16 52V36H13V29H40V36H37V52Z M19 33H24V36H19Z M28 33H34V36H28Z')
        s+=path('M26 29V15 M20 21H32 M106 49V36',w=3)
        s+=''.join(rect(x,y,15,52-y,INK,'none',0,1) for x,y in [(42,32),(60,32),(78,41)])
    else:
        s=path('M25 30V14 M19 21H31 M107 49V36',w=2.4)+circ(25,14,2)
        s+=path('M16 56V36H37V56Z',light)+rect(13,29,27,9,PAPER,INK,2.2,1)
        s+=path('M19 33.5H23M29 33.5H34M21 44H25 M30 44H33',w=2)
        for x,y in [(42,33),(60,33),(42,44),(60,44),(78,44)]:
            s+=rect(x,y,17,11,warm if (x==42 and y==33) or x==78 else light,INK,1.9,.6)
        s+=path('M6 55H78L92 50H122L107 73H19Z',blue)
        s+=path('M13 65H112',stroke=INK if style=='A' else PAPER,w=2)
        s+=circ(102,57,2.45,INK if style=='A' else PAPER)
    s+=path('M11 80Q18 76 25 80T39 80T53 80T67 80T81 80T95 80T109 80',w=2.6)
    return group('container-vessel',s)


def tower(style):
    light, blue, warm, accent=palette(style)
    if style=='C':
        s=solid('M60 27H68L84 80H44Z M64 39L59 54H69Z M58 59L64 65L70 59Z M54 74H74L64 67Z')
        s+=rect(40,80,48,5,INK,'none',0,1)+circ(64,22,6.5)
    else:
        s=path('M45 82L61 32H67L83 82Z',light)
        s+=path('M47 80L74 56H54L81 80 M55 56L69 42H59L73 56 M64 30V22',w=2.25)
        s+=path('M40 83H88',w=3)
        s+=circ(64,22,5.4,warm,INK,2.4)
    for direction in (1,-1):
        s+=path(f'M{64+direction*13} 12q{direction*9} 10 0 20 M{64+direction*21} 6q{direction*15} 16 0 32',
                stroke=accent if style!='C' else INK,w=3.5 if style=='C' else 2.7)
    return group('terrestrial-tower',s)


def aircraft(style):
    light, blue, warm, accent=palette(style)
    outline=('M6 51L18 47L9 26H20L39 46L91 45Q100 44 109 50L118 54Q125 59 113 62'
             'L86 63H45Q29 63 17 57L6 54Z')
    front='M53 58L33 79H48L82 58'
    far='M53 46L37 22H50L82 45Z'
    if style=='C':
        return group('aircraft',solid(outline)+solid(front+'Z')+solid(far))
    s=path(far,light)+path(outline,PAPER)
    s+=path('M12 27H20L38 45H25Z',warm if style=='B' else PAPER,w=2)
    s+=path(front+'Z',blue,w=2.25)
    s+=path('M98 50L104 54H110',stroke=INK,w=2.5)
    for x in range(43,94,8):
        s+=circ(x,52.5,1.55)
    return group('aircraft',s)


def vehicle(style):
    light, blue, warm, accent=palette(style)
    body='M11 65V37Q11 32 16 32H75Q80 32 85 38L99 52L113 55Q117 56 117 61V70H11Z'
    if style=='C':
        s=solid(body+' M76 38H81L94 52H76Z M20 40H56V46H20Z')
        s+=path('M28 33L20 10M45 33V18',w=3.4)
    else:
        s=path('M28 33L20 10M45 33V18',w=2.5)+circ(20,10,2.1)+circ(45,18,2)
        s+=path(body,light)
        s+=path('M74 38H81L94 52H74Z',blue,w=2.15)
        s+=path('M65 33V69 M75 58H81 M107 60H115',w=2)
        s+=rect(18,39,39,14,PAPER,INK,1.9,1.3)
        s+=path('M22 46H29L33 42L37 50L41 45H53',stroke=accent,w=1.95)
        s+=path('M13 61H63',stroke=accent,w=3.3)
    for x in (32,94):
        s+=circ(x,70,10.5,INK,INK,1)+circ(x,70,4.4,PAPER)
    return group('mobile-radio',s)


def buoy(style):
    light, blue, warm, accent=palette(style)
    s=path('M64 32V9 M54 30H74 M55 50L60 29H68L73 50',w=3 if style=='C' else 2.4)
    s+=circ(64,9,4,INK if style=='C' else warm,INK,2)
    if style=='C':
        s+=solid('M48 52H80L90 63H38Z M33 66H95L84 77H44Z M61 28L63 49H65L67 28Z')
    else:
        s+=path('M61 30L71 48 M67 30L57 48',w=1.9)
        s+=rect(59,19,10,9,warm,INK,2,1)
        s+=path('M48 51H80L90 64H38Z',warm)
        s+=path('M33 64H95L84 76H44Z',light)
        s+=path('M53 57H75',stroke=INK if style=='A' else PAPER,w=2)
    s+=path('M14 79Q21 75 28 79T42 79T56 79T70 79T84 79T98 79T112 79',w=2.6)
    return group('ocean-buoy',s)


def field_station(style):
    light, blue, warm, accent=palette(style)
    s=path('M42 80V62M34 80H50M85 81V12M78 81H94',w=3.6 if style=='C' else 2.5)
    s+=path('M67 26H100M66 22V30M100 22V30',w=2.5)
    s+=circ(85,10,3.6,INK if style=='C' else warm,INK,2)
    if style=='C':
        s+=solid('M24 38H65L71 65H15Z M43 42L40 61H44L47 42Z M24 50V53H38V50Z M49 50V53H63V50Z')
        s+=rect(75,39,21,24,INK,'none',0,2)
    else:
        s+=path('M24 38H65L71 65H15Z',blue)
        s+=path('M34 40L29 63 M44 40L43 63 M55 40L57 63 M21 51H66',stroke=INK if style=='A' else PAPER,w=1.65)
        s+=rect(75,39,21,24,light,INK,2.35,1.6)
        s+=path('M80 46H91 M80 51H91',w=1.8)
        s+=circ(90,57,1.75,accent)
    s+=path('M18 82H109',w=2.4)
    return group('remote-station',s)


def receiver():
    s=path('M29 36L21 8 M26 37H33',w=3)+circ(21,8,2.5)
    s+=rect(15,36,98,37,'#EFF4F7',INK,2.7,4)
    s+=rect(23,44,51,21,PAPER,INK,2,1.5)
    s+=path('M28 55H35L40 51L45 59L50 48L55 61L60 55H69',stroke=INK,w=2.05)
    s+=circ(96,54,8,PAPER,INK,2.5)+path('M96 54L99 49',w=2.1)
    s+=path('M24 76H36 M91 76H103',w=3.1)
    return group('ground-receiver',s)

DEVICES=[
  ('S','卫星','satellite',satellite),
  ('T1','地面上行天线','uplink-dish',dish),
  ('T2','远洋货轮','cargo-ship',ship),
  ('T3','通信塔','radio-tower',tower),
  ('T4','飞机','aircraft',aircraft),
  ('T5','通信车','radio-vehicle',vehicle),
  ('T6','海上浮标','ocean-buoy',buoy),
  ('T7','野外遥测站','remote-station',field_station)
]


def wrap(w,h,content,title):
    return (f'<svg xmlns="{NS}" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
            'stroke-linecap="round" stroke-linejoin="round">\n'
            f'<title>{title}</title>\n{content}\n</svg>\n')


def label(x,y,s,size=22,weight=400,fill=INK,anchor='start'):
    return (f'<text x="{x}" y="{y}" font-family="Microsoft YaHei" '
            f'text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{fill}">{s}</text>')


def comparison():
    w,h=1030,1166
    xs=[339,612,885]
    parts=[rect(0,0,w,h,PAPER,'none',0)]
    parts.append(label(29,45,'设备',21,600))
    for x,(style,name) in zip(xs, STYLES):
        parts.append(label(x,45,style+'   '+name,22,600,INK,'middle'))
    parts.append(path('M26 68H1004',stroke=INK,w=1.8))
    for i,(code,name,slug,fn) in enumerate(DEVICES):
        y=68+120*i
        parts.append(label(29,y+68,code,18,600,'#597489'))
        parts.append(label(79,y+68,name,20,500))
        for x,(style,_) in zip(xs,STYLES):
            icon=fn(style).replace('id="',f'id="{style}-{code}-')
            scale=1.18 if code=='S' else 1.095
            parts.append(group(f'{style}-{code}',icon,f'translate({x} {y+60}) scale({scale}) translate(-64 -46)'))
        parts.append(path(f'M26 {y+120}H1004',stroke=INK if i==7 else '#D6E0E6',w=1.6 if i==7 else 1))
    parts.append(label(29,1103,'RX',18,600,'#597489'))
    parts.append(label(79,1103,'地面接收机',20,500))
    parts.append(group('RX',receiver(),'translate(339 1096) scale(1.1) translate(-64 -46)'))
    parts.append(label(491,1103,'三种风格共用这一款接收机',19,400,'#52697C'))
    return wrap(w,h,'\n'.join(parts),'PAMF 场景图组件选型')


def write(folder):
    folder.mkdir(parents=True,exist_ok=True)
    files=[]
    def save(name, data):
        p=folder/name
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_text(data,encoding='utf-8',newline='\n')
        files.append(p)
    for code,name,slug,fn in DEVICES:
        for style,design in STYLES:
            save(f'{style}/{style}-{code}-{slug}.svg',wrap(128,92,fn(style),name+' · '+design))
    save('RX-ground-receiver.svg',wrap(128,92,receiver(),'地面接收机'))
    save('PAMF-components.svg',comparison())
    for f in files:
        tree=ET.parse(f)
        assert not tree.findall('.//{*}image')
        ids=[n.get('id') for n in tree.iter() if n.get('id')]
        assert len(set(ids))==len(ids)
    with ZipFile(folder/'PAMF-flat-components.zip','w',ZIP_DEFLATED) as z:
        for f in files:
            z.write(f,f.relative_to(folder))
    print(f'Created {len(files)-1} individual SVGs and one sheet in {folder}')


if __name__=='__main__':
    write(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).with_name('exports'))
