"""Protect the joint within-stage evidence for each name from its enrollment onward."""
import sys
from . import aligned_oscillator as raw, joint_history_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-joint-history-v1"
RAW=tuple("history_"+k for k in core.METHODS)
RULES=tuple(a+"_history_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_history_paired"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_joint_history",space=SPACE,arms=ARMS,adapter=core.encode)
