"""Test whether adding the nominated cohort explains an enrollment-time change relative to the old gallery."""
import sys
from . import aligned_oscillator as raw, entry_cohort_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-entry-cohort-v1"
RAW=tuple("entry_"+k for k in core.METHODS)
RULES=tuple(a+"_entry_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_entry_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_entry_cohort",space=SPACE,arms=ARMS,adapter=core.encode)
