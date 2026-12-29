"""Infer the differential response of two WiSig pilot fields under a common uncertain channel."""
import sys
from . import aligned_oscillator as raw, pilot_ratio_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-pilot-ratio-v1"
RAW=tuple("pilot_"+k for k in core.METHODS)
RULES=tuple(a+"_pilot_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_pilot_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_pilot_ratio",space=SPACE,arms=ARMS)
