import itertools

import numpy as np
import pytest

from tools.osr_temporal_ceiling import conflict_counts,matrices,solve


def test_pre_registration_exposure_can_skip_a_stage():
    p=np.array([[2,7,2,8],[4,4,4,4],[2,2,2,2],[1,4,1,3]])
    y=np.array([11,23,29,1])
    assert conflict_counts(y,p)=={"U.K./1":1,"UUUK/1":1}


@pytest.mark.parametrize("patterns",[
    {},{"U.K./3":2,"..UK/2":1},{".UKK/4":2,".U.K/5":1,"UUUK/3":2,"UK../1":1}
])
def test_small_weighted_integer_problem_matches_exhaustive_search(patterns):
    stage=[dict(known_devices=k,unknown_devices=36-k) for k in (6,11,16,26)]
    panel=dict(patterns=patterns,stages=stage)
    size,pos,neg,_=matrices(panel)
    results=[]
    for choices in itertools.product(*(range(v+1) for v in size)):
        miss=np.zeros(4)
        fa=np.zeros(4)
        for i,(key,total) in enumerate(patterns.items()):
            count=int(key.split("/")[1])
            for t,(symbol,n) in enumerate(zip(key[:4],(6,11,16,26),strict=True)):
                if symbol=="K":
                    miss[t]+=(total-choices[i])/count/n
                if symbol=="U":
                    fa[t]+=choices[i]/count/(36-n)
        results.append((1.-max(miss.max(),fa.max()),float((neg@np.array(choices)).sum())))
    actual=solve(panel)
    assert actual["ceiling"]==pytest.approx(max(z[0] for z in results))
    for level,k in ((.9,"p90"),(.95,"p95")):
        feasible=[v for rate,v in results if rate>=level-1.e-10]
        assert (min(feasible) if feasible else None)==(actual[k]["false_events"] if actual[k] else None)
