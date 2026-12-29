"""Cross-fitted multi-view density ratios for membership and named verification."""
import sys
from . import aligned_oscillator as raw, relation_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-relation-v1"
RAW=tuple("relation_"+k for k in core.METHODS)
RULES=tuple(a+"_relation_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_relation_member"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_relation",space=SPACE,arms=ARMS,adapter=core.encode)
