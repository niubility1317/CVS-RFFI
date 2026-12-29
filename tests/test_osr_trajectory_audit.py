import numpy as np
from tools.osr_trajectory_audit import fixed,registration


def test_persistent_first_vs_returned_and_final_nomination_are_distinct():
    y=np.array([[1,0,1,1],[0,1,1,0],[1,1,1,1],[0,0,0,0]],dtype=bool)
    p=np.array([[1,1,12,20],[0,9,9,10],[1,1,1,1],[2,7,8,10]])
    t=fixed(y,p)
    assert t["ever"]==3 and t["returned"]==1 and t["all_four"]==1 and t["never"]==1
    assert [q["survived"] for q in t["steps"]]==[1,0,1,0]
    assert [q["to_last"] for q in t["steps"]]==[2,0,0,0]
    assert [q["final_name"] for q in t["steps"]]==[1,0,0,1]


def test_previous_rejection_and_always_rejected_before_birth_differ():
    y=np.array([11,12,13,14])
    p=np.array([[1,3,11,11],[1,9,12,1],[2,0,13,13],[1,1,14,14]])
    a=np.array([[1,0,1,1],[0,0,1,1],[0,0,0,1],[0,0,1,1]],dtype=bool)
    z=registration(a,p,y,2)
    assert (z["adjacent"],z["clean_birth"],z["clean_stable"])==(3,2,1)
    assert z["stable_possible"]==3 and z["lost"]==z["recovered"]==1
    assert z["paths"]==dict(FRCC=1,RRCW=1,RRKC=1,RRCC=1)
