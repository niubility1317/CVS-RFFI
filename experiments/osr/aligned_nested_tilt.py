"""Normalize entire-response odds on out-of-fold transmitters after nested slot and device omissions."""
import sys
from . import aligned_oscillator as raw, nested_tilt_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-nested-tilt-v1"
RAW=tuple("ntilt_"+k for k in core.METHODS)
RULES=tuple(a+"_ntilt_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_ntilt_tilted"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_nested_tilt",space=SPACE,arms=ARMS,adapter=core.encode)
