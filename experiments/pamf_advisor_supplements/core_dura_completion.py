"""Complete only the three source-contract-matched budget restorers."""
import argparse
from pathlib import Path

from . import contract_dura_completion as dura
from . import full_cohort as base

RUN='20261205-phase1-core-budget-dura-g3-r01'
MODULE='experiments.pamf_advisor_supplements.core_dura_completion'
OLD_G='20261205-phase1-advisor-contract-dura-f3-r01'
OLD_F='20261205-phase1-pamf-star-b-advisor-m144-r03'
OLD_F2='20261205-phase1-pamf-star-b-advisor-m144-r02'
CORE_F='20261205-phase1-core-budget-f4-r01'
BUDGETS=('budget630','budget3150','budget6300')
_ALL_SETTINGS=dura.settings


def settings():
    result=[r for r in _ALL_SETTINGS() if r['setting'] in BUDGETS]
    if len(result)!=3:
        raise ValueError('Exactly three core budget contracts are required')
    return result


def prepare(runtime, root):
    project=Path(runtime['project'])
    original=project/'runs'/OLD_G
    core_f=project/'runs'/CORE_F
    stages={}
    for row in settings():
        setting=row['setting']
        old_train=base._read(original/'configs'/f'train_g__{setting}.json')
        old_restore=base._read(original/'configs'/f'restore__{setting}.json')
        contract=project/'runs'/dura.ADVISOR/'data'/setting/'source_contract.json'
        if (old_train['cache']['roles']!='LU' or old_train['cache']['source_contract']!=str(contract)
                or old_train['model_seed']!=dura.G_SEED or not Path(old_train['cache']['selector']).is_file()):
            raise ValueError('Saved G source selector and contract differ')
        old_source=original/'G'/setting/'source'
        if (old_source/'complete.json').is_file():
            done=base._read(old_source/'complete.json')
            if (done['status']!='SOURCE_FROZEN' or done['allowed_roles']!='LU'
                    or done['source_contract']!=str(contract) or any(done[k]!=0 for k in ('TX_labels_read','F_reads','target_reads'))):
                raise ValueError('Saved G source permissions differ')
            g=dict(old_restore['g'],checkpoint=done['checkpoint'])
            stages[setting]='restore'
        else:
            source=root/'G'/setting/'source'
            train=dict(old_train,run_id=RUN,output_root=str(source),code_commit=runtime['code_commit'])
            base.reject_truth(train)
            base._write(root/'configs'/f'train_g__{setting}.json',train)
            g=dict(old_restore['g'],checkpoint=str(source/'r69'/'final.pt'))
            stages[setting]='train_g'
        restore=dict(old_restore,run_id=RUN,g=g,output_root=str(root/'G'/setting/'restored'))
        base.reject_truth(restore)
        base._write(root/'configs'/f'restore__{setting}.json',restore)
        for seed in dura.F_SEEDS:
            name=f'{setting}-ssl-s{seed}'
            prediction=base._read(original/'configs'/f'predict__{name}.json')
            destination=root/'readouts'/name
            prediction.update(run_id=RUN,current_root=str(core_f),
                allowed_raw_runs=[OLD_F2,OLD_F,CORE_F],restored=restore['output_root'],
                output_root=str(destination/'predictions'))
            base.reject_truth(prediction)
            score=base._read(original/'configs'/f'score__{name}.json')
            score.update(run_id=RUN,prediction_output=prediction['output_root'],output_root=str(destination/'scores'))
            base._write(root/'configs'/f'predict__{name}.json',prediction)
            base._write(root/'configs'/f'score__{name}.json',score)
    probe=base._read(original/'configs'/'smoke.json')
    probe['smoke_output']=str(root/'smoke.json')
    base._write(root/'configs'/'smoke.json',probe)
    return stages


def activate():
    dura.RUN=RUN
    dura.MODULE=MODULE
    dura.PARENT_RUN=CORE_F
    dura.settings=settings
    dura.prepare=prepare


def dispatch(config):
    activate()
    return dura.dispatch(config)


def smoke(config):
    activate()
    return dura.smoke(config)


def train_g(config):
    activate()
    return dura.train_g(config)


def restore(config):
    activate()
    return dura.restore(config)


def predict(config):
    activate()
    return dura.predict(config)


def score(config):
    return dura.score(config)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('dispatch','smoke','train_g','restore','predict','score'))
    parser.add_argument('--config',required=True)
    args=parser.parse_args()
    globals()[args.action](base._read(args.config))
