"""Match the selection of witness names in old and arriving samples on the same four-shot trials."""
import sys
from . import aligned_oscillator as raw, matched_selection_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-matched-selection-v1"
RAW=tuple("matchedsel_"+k for k in core.METHODS)
RULES=tuple(a+"_matchedsel_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_matchedsel_conditioned"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_matched_selection",space=SPACE,arms=ARMS,adapter=core.encode)
