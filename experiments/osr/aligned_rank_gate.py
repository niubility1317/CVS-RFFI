"""Restrict new names with a frozen pooled rank of held enrollment packets."""
import sys
from . import aligned_oscillator as raw, rank_gate_verifier as core
from .aligned_oscillator import unbound,prev,CONTROL,BASES,SOURCE

SPACE="aligned-rank-gate-v1"
RAW=tuple("qgate_"+k for k in core.METHODS)
RULES=tuple(a+"_qgate_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_qgate_birth"

def fuse(control,measurement):
    return core.fuse(control,measurement,CONTROL,BASES)


if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_rank_gate",space=SPACE,arms=ARMS,adapter=core.encode,fusion=fuse)
