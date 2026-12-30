import numpy as np
import pytest
from experiments.osr import budget_onboard as m


def test_approve_exact_device_major_k20_and_preserve_old_prefix():
    before=m.timeline.Snapshot((),(),())
    names=['tx'+str(k) for k in range(6)]
    ids=['id'+str(i) for i in range(120)]
    data=np.zeros((120,2,256),dtype='f')
    six=m.validate_delta(before,names,ids,data,names)
    assert not before.ids and len(six.ids)==120
    extra=['new'+str(i) for i in range(40)]
    eight=m.validate_delta(six,['a','b'],extra,data[:40],names)
    assert eight.ids[:120]==six.ids and len(eight.names)==8
    for tx,samples,x in ((['a','a'],extra,data[:40]),(['tx0','b'],extra,data[:40]),
                         (['a','b'],ids[:40],data[:40]),(['a','b'],extra,data[:39]),
                         (['a','b'],extra,data[:40].astype(float))):
        with pytest.raises(ValueError):
            m.validate_delta(six,tx,samples,x,names)
    with pytest.raises(ValueError):
        m.validate_delta(before,names[::-1],ids,data,names)


def test_honest_calibration_selects_other_three_blocks_only():
    items=[]
    for b in range(4):
        ix=np.flatnonzero(np.arange(120)%20//5!=b)
        items.append((None,ix,np.full((len(ix),6,2),b,dtype=float)))
    data=m.collect(items,6)
    assert data.shape==(120,6,3,2)
    for j in range(120):
        np.testing.assert_array_equal(data[j,0,:,0],np.delete(np.arange(4),j%20//5))
    with pytest.raises(ValueError):
        m.collect(items[::-1],6)
