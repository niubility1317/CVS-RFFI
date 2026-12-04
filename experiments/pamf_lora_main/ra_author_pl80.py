"""Source-selected ordinary PL threshold for the LoRa author architecture."""
import argparse
from pathlib import Path

from . import ra_author_pl as base

RUN = '20261204-phase1-lora-authorra-pl-m3-r04'
PL_THRESHOLD = 0.8
VARIANTS = ('pl',)


def main():
    base.RUN = RUN
    base.PL_THRESHOLD = PL_THRESHOLD
    base.VARIANTS = VARIANTS
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('dispatch', 'smoke', 'train', 'predict'))
    parser.add_argument('runtime', type=Path)
    args = parser.parse_args()
    {'dispatch': base.dispatch, 'smoke': base.smoke, 'train': base.train,
     'predict': base.predict}[args.kind](base._read(args.runtime))


if __name__ == '__main__':
    main()
