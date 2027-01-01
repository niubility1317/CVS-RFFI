"""Matched ground controls. L-only deployment checks and separate V-only diagnostics."""
import sys

from . import changing_roster as audit, frozen_packet as packet
from .source import SEED, require

BUNDLE=f'reader_s{SEED}'
DIAGNOSTIC='control_roster'
ROWS=[BUNDLE,DIAGNOSTIC]
PARENTS={"repl":"20261229-phase1-pamf-e75-long-open-wisig-m8-r44/repl_e75","brepel":"20261229-phase1-pamf-e75-long-open-wisig-m8-r44/brepel_e75","mix0":"20261230-phase1-pamf-wisig-negative-volume-m8-r50/mix0_e75","ex432":"20261230-phase1-pamf-wisig-negative-volume-m8-r50/ex432_e75"}
MODELS=['E50',*PARENTS]


def validate(cfg):
    audit.validate(cfg,ROWS,PARENTS)
    require(cfg['devices']==list(packet.DEVICES) and cfg['readout']=='native' and
            cfg['roles']=={BUNDLE:'L_s',DIAGNOSTIC:'V'} and cfg['seeds']=={k:SEED for k in ROWS},
            'Only native export from L_s and an independent source V diagnostic are allowed')


if __name__=='__main__':
    name=sys.argv[1]
    require(name in ROWS, 'Unexpected source control row')
    if sys.argv[2:]==['score']:
        (packet if name==BUNDLE else audit).score(name,MODELS)
    elif name==BUNDLE:
        packet.predict(name,MODELS,PARENTS,native_only=True)
    else:
        audit.predict(name,PARENTS,native_only=True)
