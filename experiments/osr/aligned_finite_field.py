"""Resolve the STF to LTF transition and finite input tail in the differential pilot response."""
import sys
from . import aligned_oscillator as raw, finite_field_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-finite-field-v1"
RAW=tuple("finite_"+k for k in core.METHODS)
RULES=tuple(a+"_finite_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_finite_full"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_finite_field",space=SPACE,arms=ARMS)
