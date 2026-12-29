"""Test whether the direction of a named prediction explains the error of the common model."""
import sys
from . import aligned_oscillator as raw, innovation_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-innovation-v1"
RAW=tuple("innov_"+k for k in core.METHODS)
RULES=tuple(a+"_innov_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_innov_selected"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_innovation",space=SPACE,arms=ARMS,enrollment=nominate)
