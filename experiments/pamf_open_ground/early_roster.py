"""Apply the unchanged R105 held-receiver scorer to frozen ground students."""
import sys
from . import same_receiver
from .same_receiver import ROWS
from .source import require

PARENTS={
    "toneFlip16": "20270102-phase1-pamf-joint-screen-wisig-m8-r152/toneFlip16_e75",
    "fieldFlip16": "20270102-phase1-pamf-joint-screen-wisig-m8-r152/fieldFlip16_e75",
    "toneColPair": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColPair_e75",
    "toneColTail": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColTail_e75",
    "fieldColPair": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColPair_e75",
    "fieldColTail": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColTail_e75",
    "toneColPairGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColPairGuard_e75",
    "toneColTailGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/toneColTailGuard_e75",
    "fieldColPairGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColPairGuard_e75",
    "fieldColTailGuard": "20270102-phase1-pamf-conditional-rank-wisig-m8-r162/fieldColTailGuard_e75",
    "tonePoolRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/tonePoolRank_e75",
    "tonePoolBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/tonePoolBoth_e75",
    "fieldPoolRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldPoolRank_e75",
    "fieldPoolBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldPoolBoth_e75",
    "toneSceneRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/toneSceneRank_e75",
    "toneSceneBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/toneSceneBoth_e75",
    "fieldSceneRank": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldSceneRank_e75",
    "fieldSceneBoth": "20270102-phase1-pamf-matched-switch-wisig-m8-r172/fieldSceneBoth_e75"
}


def validate(cfg):
    same_receiver.validate(cfg,ROWS,PARENTS)


if __name__=='__main__':
    require(sys.argv[1] in ROWS,'Unknown source-only roster')
    run=same_receiver.score if sys.argv[2:]==['score'] else same_receiver.predict
    run(sys.argv[1],PARENTS)
