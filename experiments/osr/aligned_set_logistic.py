"""Optimize set membership through a log-mean-exp of per-device comparisons."""
import sys
from . import aligned_oscillator as raw, set_logistic_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-set-logistic-v1"
RAW=tuple("setlog_"+k for k in core.METHODS)
RULES=tuple(a+"_setlog_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_setlog_set"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_set_logistic",space=SPACE,arms=ARMS,adapter=core.encode)
