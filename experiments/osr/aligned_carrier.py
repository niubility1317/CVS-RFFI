"""Damp common carrier matches using the active gallery, without modifying nominations."""
import sys
from . import aligned_oscillator as raw, carrier_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-carrier-competition-v1"
RAW=tuple("frequency_"+k for k in core.METHODS)
RULES=tuple(a+"_frequency_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_frequency_bounded"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_carrier",space=SPACE,arms=ARMS)
