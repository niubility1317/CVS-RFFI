"""Export the optional frozen WiSig mean vector and the standalone NumPy bank."""
from argparse import ArgumentParser
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def export(aggregate, output):
    from io import BytesIO
    # Re-serialize only the public statistics, never copy the upstream parameter archive.
    with np.load(aggregate, allow_pickle=False) as f:
        if set(f.files) != {'seed', 'space', 'origin'}:
            raise ValueError('Expected the aggregate-only export')
        if (f['space'].shape != () or str(f['space']) != 'pamf-f0-c8-r69-native-wisig-v1'
                or f['seed'].shape != () or int(f['seed']) != 2026092701
                or f['origin'].shape != (4288,) or f['origin'].dtype != np.float32
                or not np.isfinite(f['origin']).all()):
            raise ValueError('Wrong aggregate space or payload')
        clean = BytesIO()
        np.savez(clean, origin=f['origin'], space=str(f['space']), seed=int(f['seed']))
    with ZipFile(output, 'x', compression=ZIP_DEFLATED) as kit:
        kit.write(ROOT / 'experiments/osr/compact_bank.py', 'compact_bank.py')
        kit.write(ROOT / 'docs/OSR_WISIG_COMPACT.md', 'README.md')
        kit.writestr('aggregate.npz', clean.getvalue())


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('aggregate', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    export(args.aggregate, args.output)
    print(args.output, args.output.stat().st_size)
