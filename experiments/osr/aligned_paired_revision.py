"""Reopen earlier margins only for increases that survive paired changes of the support gallery."""
import sys
from . import aligned_oscillator as raw, paired_revision_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-paired-revision-v1"
RAW=tuple("revision_"+k for k in core.METHODS)
RULES=tuple(a+"_revision_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_revision_stable"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_paired_revision",space=SPACE,arms=ARMS,adapter=core.encode)
