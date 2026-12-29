"""Compare common-axis removal with physical directional likelihood at enrollment."""
import sys
from . import aligned_oscillator as raw, tangent_identity_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-tangent-identity-v1"
RAW=tuple("tangent_"+k for k in core.METHODS)
RULES=tuple(a+"_tangent_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_tangent_tangent"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_tangent_identity",space=SPACE,arms=ARMS,adapter=core.encode)
