"""Use shared calibrated inference with a separate frozen family."""
import sys
from calibration_run import main
from fit import policy
from local_grid import ARMS, RUN, make


if __name__=="__main__":
    policy()
    main(*sys.argv[1:],run=RUN,arms=ARMS,factory=make)
