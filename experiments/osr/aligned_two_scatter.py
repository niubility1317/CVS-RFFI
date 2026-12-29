"""Registered device likelihood with separate shrinkage of noise and center spectra."""
import sys
from . import aligned_oscillator as raw, two_scatter_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-two-scatter-v1"
RAW=tuple("twosc_"+k for k in core.METHODS)
RULES=tuple(a+"_twosc_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_twosc_full"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_two_scatter",space=SPACE,arms=ARMS,adapter=core.encode)
