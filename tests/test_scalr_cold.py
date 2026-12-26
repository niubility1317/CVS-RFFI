import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr.scalr_cold import Cold, MODES
from experiments.pamf_phase2_practical.scalr_cold_run import increment
from tests.test_scalr_shared import sample


def test_old_support_never_selected():
    for prev,n in [(0,5),(5,10),(10,20)]:
        positions = list(range((6+n)*5))
        spec = dict(k=5,new_count=n,support_indices=positions)
        assert list(increment(spec,prev))==positions[30+5*prev:]
        spec['support_indices'][:30]=[None]*30
        assert min(increment(spec,prev))>=30


@pytest.mark.parametrize('mode',MODES)
def test_arrival_isolation_reload_and_independent_decisions(tmp_path,mode):
    x,p,y,ids = sample()
    new = y+6
    names = tuple('tx'+str(i) for i in range(17))
    a = Cold.append(names[:11],x[:25],new[:25],ids[:25],mode,'S0Q0','first')
    b = Cold.append(names,x[25:],new[25:],ids[25:],mode,'S0Q0','second',a)
    b.save(tmp_path/'cold.npz')
    h = Cold.load(tmp_path/'cold.npz')
    many = b.predict(x[:3],p[:3])[0]
    np.testing.assert_allclose(h.predict(x[:1],p[:1])[0],many[:1],atol=1e-8)
    np.testing.assert_array_equal(many[:,:6].argmax(1),p[:3].argmax(1))
    assert len(h.ids)==55 and len(h.names)==17
    with pytest.raises(ValueError):
        Cold.append(names[:11],x[:25],y[:25],ids[:25],mode,'S0Q0','first')
    with pytest.raises(ValueError):
        Cold.append(names,x[25:],new[25:],ids[:30],mode,'S0Q0','second',a)
    with pytest.raises(ValueError):
        Cold.append(names,x[25:],new[25:],ids[25:],mode,'S1Q1','second',a)
