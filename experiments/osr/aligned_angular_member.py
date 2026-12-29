"""Learn the direction of score differences directly on known versus held-out galleries."""
import sys
from . import aligned_oscillator as raw, angular_member_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-angular-member-v1"
RAW=tuple("angmem_"+k for k in core.METHODS)
RULES=tuple(a+"_angmem_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_angmem_joint"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_angular_member",space=SPACE,arms=ARMS,adapter=core.encode)
