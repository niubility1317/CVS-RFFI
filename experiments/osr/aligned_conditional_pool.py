"""Learn the residual cue separating true matches from old-gallery nominations."""
import sys
from . import aligned_oscillator as raw, conditional_pool_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-pool-selection-v1"
RAW=tuple("pool_"+k for k in core.METHODS)
RULES=tuple(a+"_pool_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_pool_selected"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_conditional_pool",space=SPACE,arms=ARMS,enrollment=nominate)
