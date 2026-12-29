"""Freeze name-specific conditional evidence at enrollment and guard subsequent library-only changes."""
import sys
from . import aligned_oscillator as raw, birth_witness_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-birth-witness-v1"
RAW=tuple("birthx_"+k for k in core.METHODS)
RULES=tuple(a+"_birthx_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_birthx_conditional"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_birth_witness",space=SPACE,arms=ARMS,enrollment=nominate,adapter=core.encode)
