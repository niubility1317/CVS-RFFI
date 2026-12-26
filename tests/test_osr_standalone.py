import numpy as np
import pytest

from experiments.osr.portable import Membership,SPACE,ARMS
from experiments.osr.r17_adapter import R17B
from experiments.osr.join_outputs import join
from tests.test_milkr_adaptive_residual import example,fixed
from tests.test_scalr_incremental import take


def test_removing_changing_and_reordering_candidates_keeps_gate(tmp_path):
    rng = np.random.default_rng(43)
    x = rng.normal(size=(11,5,43,320)).astype('f')
    params = dict(table=.002*rng.normal(size=(5,142)))
    names = [str(i) for i in range(11)]
    ids = ['id'+str(i) for i in range(55)]
    first = Membership.register(names[:6],ids[:30],x[:6],params=params,space=SPACE)
    state = Membership.register(names[6:],ids[30:],x[6:],first,space=SPACE)
    state.save(tmp_path/'m.npz')
    gate = Membership.load(tmp_path/'m.npz')
    q = rng.normal(size=(4,43,320)).astype('f')
    v = gate.verify_one(q[0],space=SPACE)
    assert 'candidate' not in v
    for name in names:
        d = gate.attach(v,name)
        assert (d['accepted'],d['margin'])==(v['accepted'],v['margin'])
    s = gate.scores(q,space=SPACE)[0]
    g = dict(ids=np.arange(4),names=np.array(names),score=s,split='c',arms=ARMS)
    for order in [names,names[::-1]]:
        z = rng.normal(size=(4,11))
        f = dict(ids=g['ids'],names=np.array(order),split='c',logits=z,y=z.argmax(1))
        p,score = join(g,f,'c')
        np.testing.assert_array_equal(g['names'][p],f['names'][f['y']])
        np.testing.assert_array_equal(score,s)
        with pytest.raises((RuntimeError,ValueError)):
            join(g,dict(f,ids=g['ids'][::-1]),'c')
    with pytest.raises(ValueError):
        gate.verify_one(q[0],space='changed')
    with pytest.raises(ValueError):
        Membership.register(names[6:],ids[:25],x[6:],first,space=SPACE)


def test_r17b_support_only_replay_and_group_scores(tmp_path):
    f,q = example(116,55),example(175,9)
    y,ids = np.repeat(np.arange(11),5),np.array([f'p{i}' for i in range(55)])
    current = None
    for a,b in [(0,6),(6,11)]:
        rows = slice(a*5,b*5)
        current = R17B.register(list(map(str,range(a,b))),ids[rows],take(f,rows),y[rows],
                                dict(fixed(),ridge=.001),'raw',current)
        current.save(tmp_path/f'stage-{b}.npz')
        back = R17B.load(tmp_path/f'stage-{b}.npz')
        z,h,valid = back.predict(q)
        official = current.states[-1].evaluate(q,q['z_id'],q['teacher_probs'])
        np.testing.assert_allclose(z,official['full' if a else 'B_R'],atol=1e-9)
        assert (valid is None)==(a==0)
        if a:
            assert (z[:,6:].max(1)==0).all()
            assert np.any(h[:,6:].max(1)!=0)
