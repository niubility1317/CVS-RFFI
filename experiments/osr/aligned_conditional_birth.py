"""Estimate conditional evidence on actual arrivals rather than under a permutation model."""
import sys
from . import aligned_oscillator as raw, conditional_birth_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-conditional-birth-v1"
RAW=tuple("newlr_"+k for k in core.METHODS)
RULES=tuple(a+"_newlr_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_newlr_schur"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_conditional_birth",space=SPACE,arms=ARMS,enrollment=nominate,adapter=core.encode)
