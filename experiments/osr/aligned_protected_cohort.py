"""Control each enrolled identity's acceptance expansion as new devices enter."""
import sys
from . import aligned_oscillator as raw, protected_cohort_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-protected-cohort-v1"
RAW=tuple("protect_"+k for k in core.METHODS)
RULES=tuple(a+"_protect_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_protect_guarded"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_protected_cohort",space=SPACE,arms=ARMS,adapter=core.encode)
