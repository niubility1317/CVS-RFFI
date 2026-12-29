"""Conditional permutation contrasts of clock and native affinity without same-packet support products."""
import sys
from . import aligned_oscillator as raw, association_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-association-v1"
RAW=tuple("assoc_"+k for k in core.METHODS)
RULES=tuple(a+"_assoc_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_assoc_matched"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_association",space=SPACE,arms=ARMS,adapter=core.encode)
