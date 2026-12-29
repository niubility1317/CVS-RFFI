"""Measure shift-invariant third-order coupling on frozen PAMF responses."""
import sys
from . import aligned_oscillator as raw, bispectrum_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-c8-bispectrum-v1"
RAW=tuple("c8_"+k for k in core.METHODS)
RULES=tuple(a+"_c8_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_c8_coupled"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_bispectrum",space=SPACE,arms=ARMS,adapter=core.encode)
