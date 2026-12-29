"""Predict held views from the identity posterior of the other views in the initial gallery."""
import sys
from . import aligned_oscillator as raw, cross_view_verifier as core
from .aligned_oscillator import unbound,prev,CONTROL,BASES,SOURCE

SPACE="aligned-cross-view-v1"
RAW=tuple("crossview_"+k for k in core.METHODS)
RULES=tuple(a+"_crossview_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_crossview_transfer"

def fuse(control,measurement):
    return core.fuse(control,measurement,CONTROL,BASES)


if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_cross_view",space=SPACE,arms=ARMS,adapter=core.encode,fusion=fuse)
