"""Balance impostor column mass on support only and transport the biases to one packet."""
import sys
from . import aligned_oscillator as raw, balanced_gallery_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-balanced-gallery-v1"
RAW=tuple("bgal_"+k for k in core.METHODS)
RULES=tuple(a+"_bgal_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_bgal_sink"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_balanced_gallery",space=SPACE,arms=ARMS,adapter=core.encode)
