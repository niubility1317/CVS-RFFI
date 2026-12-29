"""Measure WiSig short-symbol cubic phase coherence in spectral guard bins."""
import sys
from . import aligned_oscillator as raw, edge_coupling_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-edge-coupling-v1"
RAW=tuple("spur_"+k for k in core.METHODS)
RULES=tuple(a+"_spur_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_spur_cubic"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_edge_coupling",space=SPACE,arms=ARMS,adapter=core.encode)
