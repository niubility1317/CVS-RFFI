"""Freeze the old population and compare new-group mass against old or external identities."""
import sys
from . import aligned_oscillator as raw, prior_arrival_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-prior-arrival-v1"
RAW=tuple("arrivalp_"+k for k in core.METHODS)
RULES=tuple(a+"_arrivalp_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_arrivalp_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_prior_arrival",space=SPACE,arms=ARMS,adapter=core.encode)
