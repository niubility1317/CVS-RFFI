"""Package all native readers from the five enrollment prefixes experiment."""
import sys

from . import frozen_packet as packet
from .source import SEED, SOURCE_RUN, require

ROWS = [f'reader_s{SEED}']
TRAINING = '20270102-phase1-pamf-stage-harmonic-wisig-m8-r232'
NAMES = ['tonePath20Lite', 'tonePath20Full', 'fieldPath20Lite', 'fieldPath20Full', 'toneStay20Lite', 'toneStay20Full', 'fieldStay20Lite', 'fieldStay20Full']
PARENTS = {name: f'{TRAINING}/{name}_e75' for name in NAMES}
MODELS = ['E50', *PARENTS]


def validate(c):
    require(c['source_run']==SOURCE_RUN and c['role']=='L_s'
            and c['rows']==ROWS and c['seeds']=={ROWS[0]:SEED} and c['model_seed']==SEED
            and c['methods']==MODELS and c['parents']=={ROWS[0]:PARENTS}
            and c['readout']=='native' and c['devices']==list(packet.DEVICES) and c['epochs']==c['steps']==0,
            'Expected the entire R232 matrix and E50')


if __name__=='__main__':
    name = sys.argv[1]
    require(name in ROWS, 'Unmatched export seed')
    if sys.argv[2:]==['score']:
        packet.score(name,MODELS)
    else:
        packet.predict(name,MODELS,PARENTS,native_only=True)
