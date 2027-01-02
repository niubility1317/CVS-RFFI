"""Independent ground panels for the five-prefix training rows. No query data."""
import sys

from . import ground_challenge
from .ground_challenge import ROWS
from .stage_export import PARENTS
from .source import require


def validate(cfg):
    ground_challenge.validate(cfg, PARENTS)


if __name__=='__main__':
    require(sys.argv[1] in ROWS, 'Unregistered five-prefix validation')
    run = ground_challenge.score if sys.argv[2:]==['score'] else ground_challenge.predict
    run(sys.argv[1], PARENTS)
