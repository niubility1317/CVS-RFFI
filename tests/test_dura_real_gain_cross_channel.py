from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_lora_main.dura_real_gain_cross_channel import CASES, PROFILES, WIDTH, reflect, render_native


@pytest.mark.parametrize('dataset', ('lora','wisig'))
def test_each_registered_cross_channel_condition_preserves_native_recording(monkeypatch,dataset):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/'code'))
    rng = np.random.default_rng(16)
    t = np.linspace(0,1,WIDTH[dataset],endpoint=False)
    clean = (np.exp(2j*np.pi*(t*13 + t*t*25)) + .03*rng.normal(size=len(t))).astype(np.complex64)
    args = dict(key=12,session='source-rx2:day1',namespace='channel-test-fixture')
    assert len(PROFILES)==10 and len(CASES)==27
    expected = clean.copy()
    for case in CASES:
        observed = render_native(clean,dataset,case,**args)
        assert observed.shape==clean.shape and observed.dtype==np.complex64
        assert np.isfinite(observed).all()
        if case=='clean':
            np.testing.assert_array_equal(observed,clean)
        else:
            assert not np.array_equal(observed,clean)
    for case in ('practical/practical_low_urban','weak_leo/leo_clear_weak','fractional_clock/stress','narrowband/stress'):
        once = render_native(clean,dataset,case,**args)
        np.testing.assert_array_equal(render_native(clean,dataset,case,**args),once)
        assert not np.array_equal(render_native(clean,dataset,case,**dict(args,key=17)),once)
    np.testing.assert_array_equal(clean,expected)


def test_native_width_and_registered_case_are_enforced():
    args = dict(key=2,session='rx',namespace='test')
    with pytest.raises(ValueError,match='native'):
        render_native(np.zeros(256,np.complex64),'lora','narrowband/nominal',**args)
    with pytest.raises(ValueError,match='registered'):
        render_native(np.zeros(256,np.complex64),'wisig','narrowband/unregistered',**args)
    np.testing.assert_array_equal(reflect(np.array([-2,-1,0,7,8,9,16]),8),[2,1,0,7,6,5,2])


def test_cross_channel_mean_keeps_clean_separate_and_pairs_same_physical_record():
    from experiments.pamf_lora_main.dura_real_gain_cross_channel_score import summarize, screen

    truth = np.array([0,1],dtype=np.int16)
    baseline = np.tile(truth,(len(screen.VIEWS),1))
    candidate = baseline.copy()
    candidate[0] = truth[::-1]
    candidate[1,1] = 0
    result = summarize({'candidate':candidate,'direct':baseline,'dura':baseline,'real_gain':baseline},
                       truth,np.array(['day0','day1']),seed=4)
    assert result['accuracy_percent']['candidate']['clean']==0.
    assert result['disturbed_aggregate']['candidate']['mean_percent']==95.
    pairs = result['paired']['dura']
    assert pairs['ten_family_mean']['net']==-1 and pairs['clean']['net']==-2
    assert pairs['ten_family_mean']['groups']['day']['day1']['net']==-1
