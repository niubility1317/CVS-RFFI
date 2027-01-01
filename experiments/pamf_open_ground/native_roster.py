"""Fixed R76 source validation for native-rejection continuations."""
import sys

from . import changing_roster as audit

ROWS=['native_roster']
PARENTS={"fullRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRandG_e75","pool18":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/pool18_e75","pool54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/pool54_e75","pool162":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/pool162_e75","upper18":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/upper18_e75","upper54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/upper54_e75","rank54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/rank54_e75","joint54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint54_e75","joint162":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint162_e75"}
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
