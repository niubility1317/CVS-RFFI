import json
import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_admission as m
from experiments.pamf_phase2_practical.scalr_registration import Registration
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_causal_rebuild_and_separate_history(tmp_path):
    f = example(1911,80)
    names = tuple(map(str,range(16)))
    labels = np.repeat(np.arange(16),5)
    ids = np.array([f'r{i}' for i in range(len(labels))])
    rule = json.loads(json.dumps(dict(fixed(),ridge=.001)))
    heads, pol = [], []
    q = example(498,7)
    for start,end in [(0,30),(30,55),(55,80)]:
        part = take(f,slice(start,end))
        h = m.loc.Step.register(names[:end//5],part,labels[start:end],ids[start:end],'S0Q0',str(end),rule,heads)
        item = m.Committee.fit(h)
        n = end//5-6
        h.save(tmp_path/f'local-{n}.npz')
        item.save(tmp_path/(f'resample-{n}.npz' if n else 'admission-0.npz'))
        heads.append(h)
        pol.append(item)
        full = m.infer(heads,pol,q)[0]
        assert set(full)==set(m.NAMES)
        state = Registration.load(tmp_path,readout='admission',n=n,policy_dir=tmp_path,initial_dir=tmp_path)
        result = state.predict_one(take(q,slice(0,1)))
        np.testing.assert_allclose(result['scores'],full['admission'][0],atol=1e-8)
        if not n:
            np.testing.assert_allclose(full['odds'],h.anchor.evaluate(q,q['z_id'],q['teacher_probs'])['B_R'])
            before = result['scores'].copy()
        else:
            assert result['cohort_stability'] is not None
    with pytest.raises(ValueError):
        Registration.load(tmp_path,readout='admission',n=20,policy_dir=tmp_path)
    np.testing.assert_allclose(before,m.infer(heads[:1],pol[:1],q)[0]['admission'][0])
