"""Export the self-contained scene and network SVGs with their editable math labels."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import fitz

figures = Path(__file__).resolve().parent / 'figures'
browser = (sys.argv[1] if len(sys.argv) > 1 else shutil.which('chrome')
           or shutil.which('chromium') or 'C:/Program Files/Google/Chrome/Application/chrome.exe')


def export(name):
    source = figures / (name + '.svg')
    _, _, width, height = map(int, ET.parse(source).getroot().get('viewBox').split())
    with TemporaryDirectory(prefix='pamf-fig-', dir=figures.parent) as directory:
        folder = Path(directory)
        html = folder / 'figure.html'
        pdf = folder / 'figure.pdf'
        html.write_text(
            f'<!doctype html><meta charset="utf-8"><style>@page{{size:{width}px {height}px;margin:0}}'
            'html,body{margin:0;padding:0}img{display:block}</style>'
            f'<img width="{width}" height="{height}" src="{source.as_uri()}">',
            encoding='utf-8')
        subprocess.run([browser, '--headless', '--disable-gpu', '--disable-extensions',
                        '--no-pdf-header-footer', '--disable-background-networking',
                        '--user-data-dir=' + str(folder / 'profile'),
                        '--print-to-pdf=' + str(pdf), html.as_uri()],
                       check=True, timeout=45, capture_output=True)
        with fitz.open(pdf) as doc:
            if len(doc) != 1 or doc[0].get_images() or not doc[0].get_text().strip():
                raise ValueError(f'Check the vector export of {source.name}')
            doc[0].get_pixmap(matrix=fitz.Matrix(2, 2)).save(folder / 'figure.png')
        pdf.replace(source.with_suffix('.pdf'))
        (folder / 'figure.png').replace(source.with_suffix('.png'))
        print('Exported', source.stem)


if __name__ == '__main__':
    for network in (sys.argv[2:] or ('ground_to_space_overview', 'pamf_network_selected', 'pagr_network')):
        export(network)
