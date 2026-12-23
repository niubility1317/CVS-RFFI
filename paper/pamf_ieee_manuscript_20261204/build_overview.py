"""Compose the selected B1 / single-LEO (V3) drawings and the PAMF system flow."""
from pathlib import Path
from html import escape
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
fig = root / "figures"
navy, blue, accent, teal = "#19384D", "#225F82", "#A65B22", "#197673"


def text(x, y, label, size=21, color=navy, weight="normal", anchor="middle"):
    return (f'<text x="{x}" y="{y}" font-family="Times New Roman" font-size="{size}" '
            f'fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{escape(label)}</text>')


def save(name, w, h, title, body):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
           f'viewBox="0 0 {w} {h}" stroke-linecap="round" stroke-linejoin="round">\n'
           f'<title>{title}</title>\n{body}\n</svg>\n')
    ET.fromstring(svg)
    (fig / (name + ".svg")).write_text(svg, encoding="utf8")


def content(path):
    svg = (root / "scene_components" / path).read_text(encoding="utf8")
    return svg[svg.index(">")+1:svg.rindex("</svg>")]


def scene():
    ground = content("ground-refinements/B1-contours.svg")
    satellite = content("single-leo/S2b-single-LEO.svg")
    satellite = satellite.replace("DURA precedes", "PAGR-Net precedes")
    # Give the longer name clear space between its two arrows.
    satellite = satellite.replace('x="348" y="99"', 'x="345" y="99"')
    satellite = satellite.replace('>DURA</text>', '>PAGR-Net</text>')
    satellite = satellite.replace('217.0 89.0Q247.5 89.0 270.6 89.0', '208 89H258')
    satellite = satellite.replace('M278.00 89.00L267.00 93.95L267.00 84.05Z',
                                  'M264 89L253 94L253 84Z')
    satellite = satellite.replace('412.0 89.0Q442.5 89.0 465.6 89.0', '426 89H466')
    assert "PAGR-Net" in satellite and "DURA" not in satellite
    body = (f'<g transform="translate(0 6)">{ground}</g>'
            '<path d="M1066 25V606" stroke="#B9C9D1" stroke-width="1.6"/>'
            f'<g transform="translate(1092 0)">{satellite}</g>')
    body += text(520, 669, "(a) Ground training across source receivers", 34)
    body += text(1692, 669, "(b) Inference at an unseen receiver", 34)
    save("ground_to_space_overview", 2300, 683, "Source collection and proposed onboard operation", body)


def flow():
    canvas = []
    add = canvas.append
    def arrow(points, color=blue, dashed=False):
        fmt = " ".join(f"{x},{y}" for x,y in points)
        dash = ' stroke-dasharray="7 5"' if dashed else ''
        x,y = points[-1]
        dx,dy = x-points[-2][0],y-points[-2][1]
        angle = (0 if dx>0 else 180) if dx else (90 if dy>0 else -90)
        add(f'<polyline points="{fmt}" fill="none" stroke="{color}" stroke-width="2.2"{dash}/>')
        add(f'<path d="M0 0L-10 -4.5V4.5Z" transform="translate({x} {y}) rotate({angle})" fill="{color}"/>')
    def rect(x,y,w,h,line,fill,r=8):
        add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" stroke="{line}" fill="{fill}" stroke-width="1.5"/>')
    def node(x,y,w,h,top,lower="",c=blue,fill="#F1F6F9"):
        rect(x,y,w,h,c,fill)
        add(text(x+w/2,y+h/2+(-4 if lower else 7),top,21,c,"bold"))
        if lower:
            add(text(x+w/2,y+h/2+20,lower,19,navy))
    def label(x,y,title):
        add(text(x,y,title,23,navy,'bold','start'))
    def chain(boxes,y):
        for a,b in zip(boxes,boxes[1:]):
            arrow([(a[0]+a[1],y),(b[0]-2,y)])
    # Top lane shows training roles, not test-time learning.
    label(10,26,"(a) Ground training")
    node(10,54,154,100,"Source IQ","Known RX")
    node(206,40,173,56,"Labeled","Known TX")
    node(206,112,173,56,"Unlabeled","Hidden TX")
    node(419,40,261,56,"Identity supervision","CE and same-TX contrast")
    node(419,112,261,56,"Cross-RX pairing","Confident pseudo-labels")
    node(721,54,219,100,"PAMF update","Gradient projection",teal,"#ECF6F3")
    node(982,54,200,100,"Frozen PAMF","Encoder and head",teal,"#ECF6F3")
    for y in (68,140):
        arrow([(164,104),(184,104),(184,y),(204,y)])
        arrow([(379,y),(417,y)])
        arrow([(680,y),(699,y),(699,104),(719,104)])
    arrow([(940,104),(980,104)],teal)
    add('<path d="M10 188H1182" stroke="#B9CCD6" stroke-width="1.5"/>')
    label(10,217,"(b) Inference on an unseen receiver")
    node(10,268,156,72,"Received IQ","One packet")
    node(260,268,210,72,"Input preparation","1 or 6 IQ blocks")
    node(511,268,213,72,"PAMF encoder","Shared over blocks",teal,"#ECF6F3")
    node(765,268,194,72,"Feature mean","160 dimensions",teal,"#ECF6F3")
    node(1000,268,182,72,"Cosine head","TX identity",teal,"#ECF6F3")
    chain([(10,156),(260,210),(511,213),(765,194),(1000,182)],304)
    add(text(211,289,"Direct",19,blue))
    # The alternative IQ path enters the same packet preparation, before segmentation.
    rect(8,398,1175,117,"#D7AF8A","#FFFAF5",10)
    add(text(205,425,"Optional PAGR-Net",21,accent,"bold","start"))
    add(text(968,425,"One frozen restorer per dataset",19,accent,"normal","end"))
    for x,w,top,lower in [(25,210,"Initial estimate","Timing and filtering"),
                            (273,224,"Observation update","Residual correction"),
                            (535,287,"Backbone and two edits","Four correction directions"),
                            (860,304,"Packet-adaptive readout","Restored IQ at native length")]:
        node(x,440,w,62,top,lower,accent,"#FFF3E7")
    for a,b in [(235,271),(497,533),(822,858)]:
        arrow([(a,471),(b,471)],accent)
    arrow([(88,340),(88,372),(130,372),(130,438)],accent,True)
    arrow([(1012,440),(1012,369),(365,369),(365,342)],accent,True)
    add(text(669,363,"Restored path",18,accent))
    save("pamf_system",1192,522,"PAMF training and frozen identification with optional PAGR-Net","\n".join(canvas))


if __name__ == "__main__":
    scene()
    flow()
