"""Use the fixed six-class head only to audit acceptance of original names."""
import sys
from . import aligned_oscillator as raw, initial_head_verifier as core
from .aligned_oscillator import unbound,prev,CONTROL,BASES,SOURCE

SPACE="aligned-initial-head-v1"
RAW=tuple("firsthead_"+k for k in core.METHODS)
RULES=tuple(a+"_firsthead_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_firsthead_consensus"

def fuse(control,measurement):
    return core.fuse(control,measurement,CONTROL,BASES)


if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_initial_head",space=SPACE,arms=ARMS,adapter=core.encode,fusion=fuse)
