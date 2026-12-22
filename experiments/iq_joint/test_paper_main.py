from pathlib import Path
import sys
import pytest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import paper_main as main


def test_identity_and_population():
    row=dict(arm=main.name(main.SEEDS[0]), seed=main.SEEDS[0], side="wisig", panel=None,
             restorer=main.BAG, run=main.RUN, truth_read=False)
    main.check_freeze(row,"wisig",main.SEEDS[0])
    for change in (dict(side="lora"),dict(panel="20pct"),dict(seed=main.SEEDS[1]),dict(truth_read=True)):
        with pytest.raises(ValueError):
            main.check_freeze({**row,**change},"wisig",main.SEEDS[0])


def test_seven_views_per_seed_before_truth(tmp_path):
    import score
    import json
    arm=main.name(main.SEEDS[2])
    cfg=dict(arm=arm,side="lora",panel=None,truth_read=False,
             views=score.VIEWS,modes=["raw","restored"])
    (tmp_path/"complete.json").write_text(json.dumps(cfg))
    arrays={"rx__"+v:np.zeros((3,3),np.float32) for v in score.VIEWS}
    path=tmp_path/"predictions.npz"
    np.savez(path,**arrays)
    assert score.validate(tmp_path,"lora",arm,{"rx":3})[0].shape==(7,3,3)
    with pytest.raises(ValueError):
        score.validate(tmp_path,"lora",arm,{"rx":4})
    arrays.pop("rx__"+score.VIEWS[-1])
    np.savez(path,**arrays)
    with pytest.raises(KeyError):
        score.validate(tmp_path,"lora",arm,{"rx":3})


def test_queue_only_uses_free_memory_and_does_not_share_cards(monkeypatch, tmp_path):
    from types import SimpleNamespace
    monkeypatch.setattr(main, "ROOT",tmp_path/"out")
    monkeypatch.setattr(main.subprocess, "check_output",lambda *a,**k:"0, 6720\n1, 3900\n2, 1000\n3, 9810\n4, 5000\n")
    jobs=[]
    def start(cmd,**kwargs):
        jobs.append((cmd,kwargs["env"]["CUDA_VISIBLE_DEVICES"]))
        return SimpleNamespace(pid=42,poll=lambda:0)
    monkeypatch.setattr(main.subprocess, "Popen",start)
    monkeypatch.setattr(main.time,"sleep",lambda *a:None)
    main.dispatch()
    assert [gpu for _,gpu in jobs]==["3","0","4","1","",""]
    assert [p[-2] for p,_ in jobs[:2]]==main.STARS
    assert all(p[-2]=="score" for p,_ in jobs[-2:])
