"""Contrast the original classifier subspace with the remaining received representation."""
import sys
from . import aligned_oscillator as raw, old_space_verifier as core
from .aligned_oscillator import unbound,prev,CONTROL,BASES,SOURCE

SPACE="aligned-old-space-v1"
RAW=tuple("oldspace_"+k for k in core.METHODS)
RULES=tuple(a+"_oldspace_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_oldspace_ratio"

def fuse(control,measurement):
    return core.fuse(control,measurement,CONTROL,BASES)


if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_old_space",space=SPACE,arms=ARMS,adapter=core.encode,fusion=fuse)
