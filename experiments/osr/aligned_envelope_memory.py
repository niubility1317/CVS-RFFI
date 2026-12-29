"""Verify generalized memory polynomial components of the known two-field input."""
import sys
from . import aligned_oscillator as raw, envelope_memory_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-envelope-memory-v1"
RAW=tuple("gmp_"+k for k in core.METHODS)
RULES=tuple(a+"_gmp_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_gmp_lag"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_envelope_memory",space=SPACE,arms=ARMS)
