"""Compare selected foreign names against genuine matches using past registrations."""
import sys
from . import aligned_oscillator as raw, tilt_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-tilt-competition-v1"
RAW=tuple("tilt_"+k for k in core.METHODS)
RULES=tuple(a+"_tilt_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_tilt_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_tilt",space=SPACE,arms=ARMS,enrollment=nominate)
