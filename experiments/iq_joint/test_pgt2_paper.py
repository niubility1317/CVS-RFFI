"""Protocol negatives and paired, sample-level bookkeeping for the PGT2 run."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0,str(Path(__file__).parent))
import pgt2_paper as plan
import pagr_ablate_score as sc


def test_matrix_has_no_lora_ablation_or_student_fit():
    jobs=plan.tasks()
    assert [j[2] for j in jobs if j[1]=="fit"]==[["fit","wisig","gain"]]
    assert [j[2] for j in jobs if j[1]=="predict" and j[2][1]=="lora"]==[["predict","lora","main"]]
    assert all(j[3]==[j[0].replace("-score-","-predict-")] for j in jobs
               if j[1]=="score" and j[2][1]!="summary")
    with pytest.raises(ValueError):
        plan.calibrate("lora")


def test_frozen_source_and_seed_contract(tmp_path):
    meta=dict(run=plan.RUN,side="wisig",group="main",truth_read=False,views=plan.b.VIEWS,
              seeds=plan.SEEDS,outputs=["PGT2"],reference=plan.BASELINES["wisig"].name)
    for change in (dict(run=plan.old.RUN),dict(seeds=plan.SEEDS[::-1]),
                   dict(views=plan.b.VIEWS[:-1]),dict(truth_read=True),dict(outputs=["BAG42"])):
        case=tmp_path/next(iter(change))
        case.mkdir()
        plan.b.save(case/"complete.json",dict(meta,**change))
        with pytest.raises(ValueError,match="Wrong run"):
            sc.frozen(case,"wisig","main",{"cross_rx":5},plan)


def test_gain_controls_share_one_output_and_shift():
    torch.set_num_threads(2)
    torch.manual_seed(71)
    net=plan.deployment.q.EditBalance("PGT2",256).eval()
    y=torch.randn(4,256,dtype=torch.complex64)
    with torch.no_grad():
        net.adjust.weight.normal_(std=.05)
        stage,_=plan.expand(net,"stage",y,{})
        fixed,_=plan.expand(net,"fixed",y,{})
        edits,_=plan.expand(net,"edit",y,{})
        main,shift=plan.expand(net,"main",y,{})
        torch.testing.assert_close(main["PGT2"],net(y))
        torch.testing.assert_close((main["PGT2"]+edits["Swap"])/2,edits["Equal"])
        torch.testing.assert_close(2*main["PGT2"]-edits["M50"],fixed["A6"])
        torch.testing.assert_close(fixed["TC"]+fixed["Last"]-fixed["A5"],fixed["A6"])
        torch.testing.assert_close(stage["A4"]+stage["A4b"]-stage["A3"],fixed["A5"])
        assert shift.shape==(4,4)


@pytest.mark.parametrize("side",["wisig","lora"])
def test_full_paired_summary_and_contrasts(tmp_path,monkeypatch,side):
    root=tmp_path/side
    root.mkdir()
    monkeypatch.setattr(plan,"ROOT",tmp_path)
    rng=np.random.default_rng(27)
    k=plan.b.CLASSES[side]
    ref=rng.integers(0,k,(7,48,3,2),dtype=np.uint8)
    def checked(side,group,plan):
        pred=rng.integers(0,k,(7,48,3,len(plan.modes(group))),dtype=np.uint8)
        strata={"rx":np.tile(["a","b"],24)}
        if side=="wisig":
            strata["split"]=np.repeat(["cross_rx","cross_both"],24)
        return np.concatenate([ref,pred],3),rng.normal(size=(7,48,4)),np.arange(48)%k,strata
    monkeypatch.setattr(sc,"checked_rows",checked)
    for group in plan.GROUPS[side]:
        d=root/group
        d.mkdir()
        if group=="main":
            plan.b.save(d/"cost.json",dict(parameters=559019,state_bytes=4,module_MACs=3,gpu="test",
                        peak_MiB=1,g_ms=[1,2],gf_ms=[2,3]))
        sc.evaluate(side,group,plan)
    sc.finish(side,plan)
    rows=sc.read_csv(root/"summary.csv")
    assert len(rows)==(21*8*2 if side=="wisig" else 3*8)
    for pair in sc.read_csv(root/"contrasts.csv"):
        val={r["output"]:float(r["acc"]) for r in rows if r["population"]==pair["population"]
             and r["view"]==pair["view"]}
        assert float(pair["delta_pp"])==pytest.approx(val[pair["left"]]-val[pair["right"]],abs=1.e-8)
