"""Separate packet-level frequency and clock uncertainty in conditional within-device agreement."""
import sys
from . import aligned_oscillator as raw, within_clock_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-within-clock-v1"
RAW=tuple("within_"+k for k in core.METHODS)
RULES=tuple(a+"_within_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_within_alignment"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_within_clock",space=SPACE,arms=ARMS,adapter=core.encode)
