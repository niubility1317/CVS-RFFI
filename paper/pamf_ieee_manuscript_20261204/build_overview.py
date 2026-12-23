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


if __name__ == "__main__":
    scene()
