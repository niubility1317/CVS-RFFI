"""Read a single side's aligned training role. No V or query in prior estimation."""
import os
import sys
from types import SimpleNamespace

import numpy as np

from common import CYCLE, BASE, BANK, PROJECT, RUN, SIDE, N, BATCHES, source, validate_bank, check


def next_cycle():
    os.nice(12)
    release = PROJECT/"releases"/(BANK+"-release")
    sys.path[:0] = [str(PROJECT/"releases"/(RUN+"-release")),str(release),str(release/"code")]
    from experiments import pagr_teacher_precompute as pc
    args = SimpleNamespace(project=PROJECT, seed=2026122809, cycle=CYCLE+1,
                           tail_dir=PROJECT/"releases/20261228-phase1-wisig-crop24-cde-m3-r01-release",
                           workers=12 if SIDE=="wisig" else 40)
    (BASE/f"cycle{CYCLE+1}").mkdir()
    pc.prepare(SIDE,args,BASE/f"cycle{CYCLE+1}"/SIDE)
