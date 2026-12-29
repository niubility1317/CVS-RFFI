"""Match the support count and gallery for genuine and selected-name calibration."""
import sys
from . import aligned_oscillator as raw, matched_trials_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-matched-trials-v1"
RAW=tuple("matched_"+k for k in core.METHODS)
RULES=tuple(a+"_matched_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_matched_balanced"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_matched_trials",space=SPACE,arms=ARMS,adapter=core.encode,enrollment=nominate)
