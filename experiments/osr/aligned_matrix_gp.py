"""Test a complex matrix-normal model that learns temporal covariance from support."""
import sys
from . import aligned_oscillator as raw, matrix_gp_verifier as core
from .aligned_oscillator import unbound,fuse,prev,CONTROL,BASES,SOURCE

SPACE="aligned-matrix-gp-v1"
RAW=tuple("matrixgp_"+k for k in core.METHODS)
RULES=tuple(a+"_matrixgp_"+k for a in ("locked","review","transient") for k in core.METHODS)
COLUMNS=CONTROL+RAW+RULES
ARMS=COLUMNS+tuple("dura_"+k for k in COLUMNS)
PRIMARY="locked_matrixgp_student"

if __name__=="__main__":
    raw.run(*sys.argv[1:],method=core,verifier="aligned_matrix_gp",space=SPACE,arms=ARMS)
