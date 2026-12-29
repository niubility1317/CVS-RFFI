"""Compare a latent direction with a Gaussian random effect on the same packet and enrollment."""
import sys
from . import aligned_oscillator as raw, spherical_identity_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-spherical-identity-v1"
RAW=tuple("sphere_"+k for k in core.METHODS)
RULES=tuple(a+"_sphere_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_sphere_mixture"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_spherical_identity",space=SPACE,arms=ARMS,adapter=core.encode)
