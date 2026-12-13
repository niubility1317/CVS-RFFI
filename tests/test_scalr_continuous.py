import numpy as np
from experiments.pamf_phase2_practical.milkr import scalr_continuous as m
from experiments.pamf_phase2_practical import scalr_stability_pilot as runner
from tests.test_milkr_adaptive_residual import example, fixed
from tests.test_scalr_incremental import take


def test_subthreshold_adverse_moves_and_mask():
    gap = np.array([.6,.7,-.8,-.7])
    change = np.array([-.4,.1,.15,.3])
    old = gap>0
    valid = np.array([True,True,True,False])
    def risk():
        return m.reserve(gap,change,change,np.ones(4),old,valid,5)
    costs = risk()
    assert np.all((gap+change>0)==old)
    assert costs['rms'][0]>costs['rms'][1]>0
    assert np.all(costs['mean']<=costs['rms'])
    change[-1] = 10.
    np.testing.assert_allclose(risk()['rms'],costs['rms'])
    change[:]=np.sign(gap)
    np.testing.assert_array_equal(risk()['rms'],0.)


def test_full_increment_and_paired_controls():
    cfg=runner.read(runner.CONTINUOUS)
    jobs=[runner.suite.expected(runner.local(cfg,p),rx) for p,rx in runner.units(cfg)]
    assert len(set.union(*jobs))==603 and cfg['mix']=='MIX03' and cfg['input_path']=='S0Q0'
    f,q=example(116,130),example(175,187)
    y,ids=np.repeat(np.arange(26),5),np.array([f'p{j}'for j in range(130)])
    a=b=a0=b0=None
    for lo,hi in ((0,6),(6,11),(11,16),(16,26)):
        s=slice(lo*5,hi*5)
        args=take(f,s),None,f['teacher_probs'][s],y[s],ids[s],dict(fixed(),ridge=.001)
        a=m.dual.fit(*args,a,a0)
        b=m.fit(*args,b,b0)
        if not lo:
            a0,b0=a,b
            continue
        ref,p=a.decisions(q)
        values,pb=b.decisions(q)
        np.testing.assert_allclose(p,pb)
        assert set(values)==set(m.arms(5,hi-6))
        for key,v in ref.items():
            np.testing.assert_allclose(v,values['r17a' if key=='full' else key])
        small,_=b.decisions(take(q,[4]))
        for key,v in values.items():
            np.testing.assert_allclose(small[key][0],v[4],atol=1e-10)
            for region in (slice(0,6),slice(6,None)):
                np.testing.assert_array_equal(v[:,region].argmax(1),ref['parallel'][:,region].argmax(1))
        changes=lambda key:values[key].argmax(1)!=ref['parallel'].argmax(1)
        assert not (changes('full')&~changes('r17a')).any()
