"""Test leave-packet inter-view alignment after projecting out the clock within each registered device."""
import sys
from . import aligned_oscillator as raw, conditional_alignment_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-conditional-alignment-v1"
RAW=tuple("withinpair_"+k for k in core.METHODS)
RULES=tuple(a+"_withinpair_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_withinpair_residual"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_conditional_alignment",space=SPACE,arms=ARMS,adapter=core.encode)
