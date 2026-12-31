"""Repeat the frozen R62 source evaluation for all six R63 mechanisms."""
import sys

from . import fresh_gallery as panel

ROWS = panel.ROWS


def validate(cfg):
    panel.validate(cfg, panel.PROTECTED)


if __name__ == '__main__':
    (panel.score if sys.argv[2:] == ['score'] else panel.predict)(sys.argv[1], panel.PROTECTED)
