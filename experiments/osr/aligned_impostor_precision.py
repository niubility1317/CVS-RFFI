"""Compare each name against its conditional distribution among other registered devices."""
import sys
from . import aligned_oscillator as raw, impostor_precision_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-impostor-precision-v1"
RAW=tuple("ipr_"+k for k in core.METHODS)
RULES=tuple(a+"_ipr_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_ipr_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_impostor_precision",space=SPACE,arms=ARMS,adapter=core.encode)
