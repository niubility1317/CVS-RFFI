"""Fixed R76 source validation for mixed support continuations."""
import sys

from . import changing_roster as audit

ROWS=['channel_roster']
PARENTS={"joint54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint54_e75","sOnly":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sOnly_e75","pVirtual":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/pVirtual_e75","pPair":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/pPair_e75","sPair":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sPair_e75","pDual":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/pDual_e75","sDual":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sDual_e75","pBoth":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/pBoth_e75","sBoth":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sBoth_e75"}
MODELS=['E50',*PARENTS]


def validate(c):
    audit.validate(c,ROWS,PARENTS)


if __name__=='__main__':
    name=sys.argv[1]
    audit.require(name in ROWS,'Wrong diagnostic row')
    if sys.argv[2:]==['score']:
        audit.score(name,MODELS)
    else:
        audit.predict(name,PARENTS)
