"""Forecast entire arriving devices and calibrate experts before admitting new names."""
import sys
from . import aligned_oscillator as raw, prequential_mix_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-prequential-mix-v1"
RAW=tuple("premix_"+k for k in core.METHODS)
RULES=tuple(a+"_premix_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_premix_balanced"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_prequential_mix",space=SPACE,arms=ARMS,adapter=core.encode)
