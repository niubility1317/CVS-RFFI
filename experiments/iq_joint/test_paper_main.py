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


def test_wisig_all_three_readers_string_config_paths(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import json
    import bindings as b
    root=tmp_path/b.WISIG_RUN
    (root/"configs").mkdir(parents=True)
    source=tmp_path/"source_contract.json"
    source.write_text('{"role":"source"}', encoding="utf8")
    monkeypatch.setattr(b,"F0",tmp_path)
    monkeypatch.setattr(b,"RUNS",tmp_path)
    monkeypatch.setattr(b,"get_reader",lambda side:(object(),None,None))
    meta={}
    for seed in main.SEEDS[1:]:
        row=f"main_split-repl-shuffled_time-3view-s{seed}"
        folder=str(root/"F"/row/"source")
        meta[folder]=dict(run_id=b.WISIG_RUN,row_id=row,model_seed=seed)
        cfg=dict(**meta[folder],source_output=folder,source_contract=str(source))
        (root/"configs"/f"predict__{row}.json").write_text(json.dumps(cfg),encoding="utf8")
    def load(folder,contract,device):
        assert contract=={"role":"source"}
        import torch
        return torch.nn.Identity(), meta[folder]
    src=SimpleNamespace(tri=SimpleNamespace(load_reader=load))
    monkeypatch.setitem(sys.modules,"experiments.pamf_unrolled_restore",SimpleNamespace(wisig_anchored_window_source=src))
    assert [seed for seed,_,_ in main.readers("wisig")]==list(main.SEEDS)


def test_manuscript_route_rejects_full_cache(monkeypatch):
    from types import SimpleNamespace
    import bindings as b
    key=next(iter(b.SPLITS))
    root=b.RUNS/"20261023-phase1-practical-residual-full2x2-m600-r01"/"data"/"views"/("F0-"+key)
    monkeypatch.setattr(b,"wisig_config",lambda kind:dict(classes=[],tests={key:dict(views_root=str(root))}))
    wrong=lambda source,classes:({"channel":"full/post_sync/noeq"},np.arange(b.SPLITS[key]),None)
    monkeypatch.setitem(sys.modules,"experiments.cric_dura_comparison.evaluation",SimpleNamespace(handle=wrong))
    with pytest.raises(ValueError,match="residual"):
        next(main.paper_windows())
