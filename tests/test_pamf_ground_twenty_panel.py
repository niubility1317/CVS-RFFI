"""K20 and K5 are paired on V, using only different-day groupings."""
import numpy as np
import pytest

from tools.pamf_ground_twenty_panel import packet_schedule,predictions,paired,measure


def test_k20_layout_and_condition_counts():
    views,probes,radio=packet_schedule()
    assert all(np.isin((views==i).sum(-1),[3,4]).all()for i in range(1,7))
    assert np.all(np.diff(np.sort(probes.reshape(15,6,18),axis=-1),axis=-1)>0)
    assert np.all(np.sort(radio,axis=-1)==np.arange(6))
    # Distinct cell, TX and position keys survive scene indexing.
    real=np.broadcast_to(np.arange(15*6*20).reshape(1,15,6,20,1),(7,15,6,20,160))
    virt=np.broadcast_to(np.arange(15*90*6).reshape(1,15,90,6,1),(7,15,90,6,160))
    refs,q,u=predictions(real,virt)
    assert np.array_equal(refs[:,:,:,0],real[0,:,:,:,0])
    assert np.all(q[2,1,4,:,0]==(2*6+np.arange(6))*20+probes[2,:,1,4])
    assert np.all(u[7,2,3,:,0]==(7*90+np.arange(60,90))*6+radio[7,60:,3])
    assert paired(refs,q,u,20,True)[0].shape==(30,3,6,6,6)
    assert paired(refs,q,u,5,False)[0].shape==(120,3,6,6,6)


def test_k20_h_counts_only_correct_acceptance_and_handles_ties():
    y=np.eye(6)[None]
    z=np.zeros((1,30,6))
    assert measure(y,z,.5)['H']==100
    wrong=measure(np.roll(y,1,axis=-1),z,.5)
    assert wrong['C']==100 and wrong['A']==wrong['H']==0 and wrong['W']==100
    tied=measure(np.ones_like(y),np.ones_like(z),1.)
    assert tied['R']==0 and tied['H']==0 and tied['AUROC']==50
    assert abs(tied['A']-100/6)<1.e-8
    with pytest.raises(ValueError):
        measure(y,z[:,:24],.5)
