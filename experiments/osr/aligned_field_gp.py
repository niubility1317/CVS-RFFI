"""Predict a long training field with shared and identity-specific complex Gaussian processes."""
import sys
from . import aligned_oscillator as raw, field_gp_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-field-gp-v1"
RAW=tuple("fieldgp_"+k for k in core.METHODS)
RULES=tuple(a+"_fieldgp_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_fieldgp_hierarchy"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_field_gp",space=SPACE,arms=ARMS)
