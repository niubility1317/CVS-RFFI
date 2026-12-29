"""Contrast absolute agreement and competition in leave-one-device galleries at each admission."""
import sys
from . import aligned_oscillator as raw, deletion_likelihood_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-deletion-likelihood-v1"
RAW=tuple("delete_"+k for k in core.METHODS)
RULES=tuple(a+"_delete_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_delete_mixture"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_deletion_likelihood",space=SPACE,arms=ARMS,adapter=core.encode)
