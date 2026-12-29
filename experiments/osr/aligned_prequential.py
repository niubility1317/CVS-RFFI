"""Calibrate full library membership on complete incoming devices and matched old packets."""
import sys
from . import aligned_oscillator as raw, prequential_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-prequential-v1"
RAW=tuple("episode_"+k for k in core.METHODS)
RULES=tuple(a+"_episode_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_episode_matched"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_prequential",space=SPACE,arms=ARMS,adapter=core.encode)
