"""Train on actual errors of the frozen previous OSR and real incoming nominations."""
import sys
from . import enrollment_errors as raw, arrival_errors_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-arrival-errors-v1"
RAW=tuple("exposure_"+k for k in core.METHODS)
RULES=tuple(a+"_exposure_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_exposure_robust"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_arrival_errors",space=SPACE,arms=ARMS,fuse=fuse)
