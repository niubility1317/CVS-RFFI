"""Apply the unchanged R105 held-receiver scorer to frozen ground students."""
import sys
from . import same_receiver
from .same_receiver import ROWS
from .source import require

PARENTS={
    "toneManyRaw": "20270102-phase1-pamf-many-radio-wisig-m8-r184/toneManyRaw_e75",
    "toneManyDelta": "20270102-phase1-pamf-many-radio-wisig-m8-r184/toneManyDelta_e75",
    "fieldManyRaw": "20270102-phase1-pamf-many-radio-wisig-m8-r184/fieldManyRaw_e75",
    "fieldManyDelta": "20270102-phase1-pamf-many-radio-wisig-m8-r184/fieldManyDelta_e75",
    "toneMixManyRaw": "20270102-phase1-pamf-many-radio-wisig-m8-r184/toneMixManyRaw_e75",
    "toneMixManyDelta": "20270102-phase1-pamf-many-radio-wisig-m8-r184/toneMixManyDelta_e75",
    "fieldMixManyRaw": "20270102-phase1-pamf-many-radio-wisig-m8-r184/fieldMixManyRaw_e75",
    "fieldMixManyDelta": "20270102-phase1-pamf-many-radio-wisig-m8-r184/fieldMixManyDelta_e75",
    "toneChanFixed": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/toneChanFixed_e75",
    "tonePackFixed": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/tonePackFixed_e75",
    "fieldChanFixed": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/fieldChanFixed_e75",
    "fieldPackFixed": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/fieldPackFixed_e75",
    "toneChanCycle": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/toneChanCycle_e75",
    "tonePackCycle": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/tonePackCycle_e75",
    "fieldChanCycle": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/fieldChanCycle_e75",
    "fieldPackCycle": "20270102-phase1-pamf-repeat-views-wisig-m8-r196/fieldPackCycle_e75",
    "toneHPool": "20270102-phase1-pamf-harmonic-wisig-m8-r208/toneHPool_e75",
    "toneHRole": "20270102-phase1-pamf-harmonic-wisig-m8-r208/toneHRole_e75",
    "fieldHPool": "20270102-phase1-pamf-harmonic-wisig-m8-r208/fieldHPool_e75",
    "fieldHRole": "20270102-phase1-pamf-harmonic-wisig-m8-r208/fieldHRole_e75",
    "toneHViewPool": "20270102-phase1-pamf-harmonic-wisig-m8-r208/toneHViewPool_e75",
    "toneHViewRole": "20270102-phase1-pamf-harmonic-wisig-m8-r208/toneHViewRole_e75",
    "fieldHViewPool": "20270102-phase1-pamf-harmonic-wisig-m8-r208/fieldHViewPool_e75",
    "fieldHViewRole": "20270102-phase1-pamf-harmonic-wisig-m8-r208/fieldHViewRole_e75",
    "toneCross20Lite": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/toneCross20Lite_e75",
    "toneCross20Full": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/toneCross20Full_e75",
    "fieldCross20Lite": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/fieldCross20Lite_e75",
    "fieldCross20Full": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/fieldCross20Full_e75",
    "toneDay20Lite": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/toneDay20Lite_e75",
    "toneDay20Full": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/toneDay20Full_e75",
    "fieldDay20Lite": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/fieldDay20Lite_e75",
    "fieldDay20Full": "20270102-phase1-pamf-twenty-ground-wisig-m8-r220/fieldDay20Full_e75",
    "tonePath20Lite": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/tonePath20Lite_e75",
    "tonePath20Full": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/tonePath20Full_e75",
    "fieldPath20Lite": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/fieldPath20Lite_e75",
    "fieldPath20Full": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/fieldPath20Full_e75",
    "toneStay20Lite": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/toneStay20Lite_e75",
    "toneStay20Full": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/toneStay20Full_e75",
    "fieldStay20Lite": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/fieldStay20Lite_e75",
    "fieldStay20Full": "20270102-phase1-pamf-stage-harmonic-wisig-m8-r232/fieldStay20Full_e75"
}


def validate(cfg):
    same_receiver.validate(cfg,ROWS,PARENTS)


if __name__=='__main__':
    require(sys.argv[1] in ROWS,'Unknown source-only roster')
    run=same_receiver.score if sys.argv[2:]==['score'] else same_receiver.predict
    run(sys.argv[1],PARENTS)
