"""Integrate cyclic shifts across five enrollments and one frozen PAMF orbit."""
import sys
from . import aligned_oscillator as raw, phase_integral_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-pamf-c8-orbit-integral-v1"
RAW=tuple("haar_"+k for k in core.METHODS)
RULES=tuple(a+"_haar_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_haar_posterior"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_phase_integral",space=SPACE,arms=ARMS,adapter=core.encode)
