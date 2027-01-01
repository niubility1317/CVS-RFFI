"""Fixed R76 source validation for measured E50 reference continuations."""
import sys

from . import changing_roster as audit

ROWS=['geometry_roster']
PARENTS={"sOnly":"20270101-phase1-pamf-registered-channels-wisig-m8-r90/sOnly_e75","space18":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/space18_e75","space54":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/space54_e75","space162":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/space162_e75","axis18":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis18_e75","axis54":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis54_e75","axis162":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/axis162_e75","both18":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/both18_e75","both54":"20270101-phase1-pamf-parent-geometry-wisig-m8-r95/both54_e75"}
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
