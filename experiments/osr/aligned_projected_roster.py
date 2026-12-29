"""Integrate out common location and scale of the same packet's full enrollment score vector."""
import sys
from . import aligned_oscillator as raw, projected_roster_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-projected-roster-v1"
RAW=tuple("projectedset_"+k for k in core.METHODS)
RULES=tuple(a+"_projectedset_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_projectedset_direction"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_projected_roster",space=SPACE,arms=ARMS,adapter=core.encode)
