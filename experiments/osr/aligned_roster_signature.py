"""Test full per-device response patterns against one-coordinate shifts in a correlated roster."""
import sys
from . import aligned_oscillator as raw, roster_signature_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-roster-signature-v1"
RAW=tuple("pattern_"+k for k in core.METHODS)
RULES=tuple(a+"_pattern_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_pattern_pattern"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_roster_signature",space=SPACE,arms=ARMS,adapter=core.encode)
