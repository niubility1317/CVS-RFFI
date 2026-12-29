"""Assess common phase fluctuations beyond linear oscillator offset."""
import sys
from . import aligned_oscillator as raw, coherence_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-short-field-coherence-v1"
RAW=tuple("coherence_"+k for k in core.METHODS)
RULES=tuple(a+"_coherence_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_coherence_phase"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_coherence",space=SPACE,arms=ARMS)
