"""Predict from internal noise energy using a common per-packet Gamma precision."""
import sys
from . import aligned_oscillator as raw, packet_precision_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-packet-precision-v1"
RAW=tuple("ppr_"+k for k in core.METHODS)
RULES=tuple(a+"_ppr_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_ppr_null"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_packet_precision",space=SPACE,arms=ARMS,adapter=core.encode)
