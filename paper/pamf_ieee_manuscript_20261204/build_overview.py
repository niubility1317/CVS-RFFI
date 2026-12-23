"""Compose the selected B1 / single-LEO (V3) drawings into the ground-to-space scene."""
from pathlib import Path
from html import escape
import xml.etree.ElementTree as ET

root = Path(__file__).resolve().parent
fig = root / "figures"
navy = "#19384D"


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
    ground += ('<g id="shared-transmission"><path d="M336 90 Q497 4 626 147" '
               'fill="none" stroke="#CB6128" stroke-width="2.4" stroke-dasharray="8 7"/>'
               '<path d="M634 154L618 147L629 138Z" fill="#CB6128"/>'
               + text(499, 43, "Shared TX", 25, "#A84618") + '</g>')
    satellite = satellite.replace("DURA precedes", "Optional PAGR-Net precedes")
    start = satellite.index('<g id="onboard-inference">')
    end = satellite.index('<g id="leo-receiver"')
    infer = ('<g id="onboard-inference">'
             + text(32, 40, "Onboard inference", 31, anchor="start")
             + '<path d="M285 31H769L911 65" fill="none" stroke="#9AB1BD" stroke-width="1.33"/>'
             + text(110, 92, "Received IQ", 30) + text(438, 92, "Blocks", 30)
             + text(632, 92, "PAMF", 30) + text(812, 92, "Tx ID", 30))
    for x1, x2 in [(205,377),(498,567),(696,756)]:
        infer += (f'<path d="M{x1} 83H{x2}" fill="none" stroke="#216589" stroke-width="2.6"/>'
                  f'<path d="M{x2} 83l-13 -6v12Z" fill="#216589"/>')
    infer += ('<path d="M227 83V129H246M499 129H518V114L467 103" fill="none" '
              'stroke="#45687D" stroke-width="2.1" stroke-dasharray="6 5"/>'
              '<path d="M466 103l10 8 4 -11Z" fill="#45687D"/>'
              + text(372,137,"Optional PAGR-Net",27,"#245F7D") + '</g>')
    satellite = satellite[:start] + infer + satellite[end:]
    body = (f'<g transform="translate(0 6)">{ground}</g>'
            '<path d="M1066 25V606" stroke="#B9C9D1" stroke-width="1.6"/>'
            f'<g transform="translate(1092 0)">{satellite}</g>')
    body += text(520, 669, "(a) Ground training across source receivers", 34)
    body += text(1692, 669, "(b) Inference at an unseen receiver", 34)
    save("ground_to_space_overview", 2300, 683, "Source collection and proposed onboard operation", body)


if __name__ == "__main__":
    scene()
