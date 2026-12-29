"""Measure raw PAMF norm response over one fixed C8 orbit before the usual length normalization."""
import sys
from . import aligned_oscillator as raw, orbit_radius_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-orbit-radius-v1"
RAW=tuple("radius_"+k for k in core.METHODS)
RULES=tuple(a+"_radius_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_radius_initial"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_orbit_radius",space=SPACE,arms=ARMS,adapter=core.encode)
