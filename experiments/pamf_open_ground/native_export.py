"""Source-only export of the two prespecified engineering arms for downstream tests."""
import sys

from . import frozen_packet as packet
from .source import SEED, SOURCE_RUN, require

ROWS = [f'reader_s{SEED}']
PARENTS = {"fullRandG":"20261231-phase1-pamf-virtual-nearest-wisig-m8-r75/fullRandG_e75","joint54":"20270101-phase1-pamf-native-rejection-wisig-m8-r77/joint54_e75"}
MODELS = ['E50', *PARENTS]


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='L_s'
            and c['rows']==ROWS and c['seeds']=={ROWS[0]:SEED} and c['model_seed']==SEED
            and c['methods']==MODELS and c['parents']=={ROWS[0]:PARENTS}
            and c['devices']==list(packet.DEVICES) and c['epochs']==c['steps']==0,
            'Expected frozen first-seed readers from R75 and R77')


if __name__=='__main__':
    name = sys.argv[1]
    require(name in ROWS, 'Unmatched export seed')
    if sys.argv[2:]==['score']:
        packet.score(name,MODELS)
    else:
        packet.predict(name,MODELS,PARENTS)
