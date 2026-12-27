import numpy as np
import pytest

from experiments.osr.clean_pair import before_channel, paired_counts
from experiments.osr.predict import check, take


def test_clean_keeps_order_iq_and_scale():
    iq = np.vstack([np.arange(256),np.arange(255,-1,-1)]).astype('f')
    target = iq/np.sqrt(np.square(iq.astype(float)).sum(0).mean())
    np.testing.assert_allclose(before_channel(iq),target,rtol=1e-7)
    for invalid in (iq.T,iq[:,:255],iq*np.nan,iq*0):
        with pytest.raises(ValueError):
            before_channel(invalid)


def test_observation_and_role_isolation():
    cfg = dict(capsule='test',splits=['a'],receiver='1-20',shots=5,paired_clean=True)
    m = dict(protocol_schema='p2_min_v1',phase2_data_status='VALIDATED_ONCE',capsule_id='test',
             split_ids=['a'],receiver='1-20',k=5,single_leo_observation=False,input_view='paired_clean',
             clean_source_runtime_access=False,query_fit_access=False,
             query_decision_policy='per_sample_all_registered_classes')
    check(m,cfg)
    with pytest.raises(ValueError):
        check(m,dict(cfg,paired_clean=False))
    for invalid in (dict(query_fit_access=True),dict(single_leo_observation=True),
                    dict(capsule_id='practical'),dict(split_ids=['b']),dict(truth='forbidden')):
        with pytest.raises(ValueError):
            check(dict(m,**invalid),cfg)
    batch = dict(ids=np.arange(5),iq=np.ones((5,2,256)),names=np.array(['TX']),y=np.zeros(5),
                 capsule_id='test',split_id='a')
    with pytest.raises(ValueError):
        take(batch,cfg,'a',0,1,[4])
    with pytest.raises(ValueError):
        take(dict(batch,query_ids=[]),cfg,'a',0,1,[])


def test_pairing_separates_acceptance_from_correct_acceptance():
    y = np.array([0,1,1,2,3])
    practical = np.array([0,1,0,1,1]),np.array([1,-1,0,-1,1])
    clean = np.array([1,1,1,1,0]),np.array([1,0,-1,1,-1])
    c = paired_counts(y,2,practical,clean)
    assert c['A']==c['C']==dict(gain=1,loss=1,total=3)
    assert c['R']==dict(gain=1,loss=1,total=2)
    assert c['B']==dict(gain=1,loss=1,total=3)
