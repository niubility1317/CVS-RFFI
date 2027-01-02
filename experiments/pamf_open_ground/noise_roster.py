"""Apply the unchanged R105 held-receiver scorer to frozen ground students."""
import sys
from . import same_receiver
from .same_receiver import ROWS
from .source import require

from .noise_export import PARENTS


def validate(cfg):
    same_receiver.validate(cfg,ROWS,PARENTS)


if __name__=='__main__':
    require(sys.argv[1] in ROWS,'Unknown source-only roster')
    run=same_receiver.score if sys.argv[2:]==['score'] else same_receiver.predict
    run(sys.argv[1],PARENTS)
