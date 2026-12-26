"""Export the NumPy-only membership verifier without physical enrollment records."""
from pathlib import Path
import sys
import zipfile


def build(output):
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ('frames.py', 'frame_margin.py'):
            archive.write(root/'experiments/osr'/name, 'osr_frames/'+name)
        archive.writestr('osr_frames/__init__.py',
                         'from .frame_margin import ARMS, PRIMARY, VERSION, State, register\n')
        archive.write(root/'docs/OSR_FRAME_QUICKSTART.md', 'README.md')


if __name__=='__main__':
    build(Path(sys.argv[1]))
