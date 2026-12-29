"""Test equivariant whitening and actual old-gallery selection on C8 response orbits."""
import sys
from . import aligned_oscillator as raw, orbit_covariance_verifier as core
from .r88_enrollment import nominate
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-orbit-covariance-v1"
RAW=tuple("orbitcov_"+k for k in core.METHODS)
RULES=tuple(a+"_orbitcov_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_orbitcov_selected"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_orbit_covariance",space=SPACE,arms=ARMS,adapter=core.encode,enrollment=nominate)
