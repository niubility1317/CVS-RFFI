import json
import numpy as np
import pytest
import torch
from experiments.pamf_lora_main import star_sg100 as sg
from experiments.pamf_lora_main import star_sgfix_score as scoring
from experiments.pamf_lora_main import star_b_iq8192_e200_report as report


@pytest.mark.parametrize("rid,mode", sg.RUNS.items())
def test_branch_and_epoch_contract(rid, mode, monkeypatch):
    train, star, runner = sg.train, sg.star, sg.compact.runner
    for obj, names in [(sg.compact.warm, ("SEED",)), (sg.compact.warm.original, ("SEED",)),
                       (runner, ("SEED", "RUN", "METHOD", "job_config", "smoke")),
                       (train.common, ("_star_sampler",)), (train, ("iq_tensor", "predict")),
                       (train.models, ("build", "input_for")),
                       (star, ("RECIPE", "encode_iq", "encode_sg", "encode_view", "objective"))]:
        for name in names:
            monkeypatch.setattr(obj, name, getattr(obj, name))
    sg.configure(rid)
    seed = int(rid.split("-s20260927")[1][:2]) + 2026092700
    assert runner.SEED == sg.fix.declaration(rid)["seed"] == seed
    rt = {k: k for k in ("run_root", "code_commit", "source_root", "satellite_root",
                          "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")}
    rt["run_id"] = rid
    for kind in ("smoke", "train", "predict"):
        c = runner.job_config(rt, kind)
        assert ("target_root" in c) == (kind == "predict")
        assert c["seed"] == seed and c["star_sg100"] == mode
        assert bool(c["star_sg_noise_db"]) == (mode == "noise")
        assert c.get("star_fresh_probability") == {"fresh50": .50, "fresh85": .85, "echo85": .85, "plmatch": .5, "plequal": .5}.get(mode)
    suffix = "" if seed == 2026092702 else f"-s{seed % 100:02d}"
    if rid == sg.fix.HOST_RETRY:
        suffix += "-host"
        assert c["star_host_iq_cache"]
    assert runner.RUN == report.ROWS[f"sg100-{mode}{suffix}-fast"][0] == rid
    assert train.predict.keywords == dict(run_id=rid, epochs=100)
    cfg = star.RECIPE
    assert (cfg.epochs, cfg.frozen_teacher_epoch, cfg.labeled_ce_ramp_end,
            cfg.average_from, cfg.smooth_lr_end) == (100, 40, 55, 76, 100)
    assert cfg.pseudo_threshold == .95 and cfg.cross_rx_both_views == (mode != "anchor")
    ratio = {"plmatch": .68, "plequal": 1.}.get(mode, .45)
    assert cfg.pseudo_sg_weight == ratio
    assert cfg.pseudo_weight * (1 + ratio) == pytest.approx(9 * 1.45)
    x = torch.randn(8, 2, 8192)
    torch.testing.assert_close(star.encode_bank(x, "clean"), sg.compact.encode(x, aligned=True))
    torch.testing.assert_close(star.encode_bank(x, "sg"),
                               sg.compact.encode(x, aligned=True, taper_time=mode not in ("anchor", "joint")))
    packets = (x[:, 0] + 1j*x[:, 1]).numpy()
    idx = np.array([3, 1, 5, 0])
    table = sg.cache_iq(packets, "cpu")
    torch.testing.assert_close(train.sample_iq(table, idx, "star_b", "cpu"),
                               train.sample_iq(packets, idx, "star_b", "cpu"), atol=0, rtol=0)


def test_100_epoch_score_and_run_boundary(tmp_path):
    rid = next(iter(sg.RUNS))
    source = dict(status="SOURCE_FROZEN", seed=2026092702, epoch=100)
    target = dict(status="SCORED_COMPLETE", run_id=rid, seed=2026092702,
                  truth_last=True, n=30000, six=.5, views=dict.fromkeys(sg.fix.VIEWS))
    rows = [dict(epoch=i, U_seen=5600, U_accepted=int(i > 40)) for i in range(1, 101)]
    assert report.check_results(source, target, rows, rid)["active_pl_accepted"] == 60
    with pytest.raises(ValueError):
        report.check_results(source, target, rows[:-1], rid)
    (tmp_path / "complete.json").write_text(json.dumps(sg.fix.declaration()))
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.frozen_matrix(tmp_path, rid)


@pytest.mark.parametrize("rid", sg.fix.E_SEEDS)
def test_fresh50_rejects_original_seed_predictions(tmp_path, rid):
    wrong = dict(sg.fix.declaration(rid), seed=2026092702)
    (tmp_path / "complete.json").write_text(json.dumps(wrong))
    with pytest.raises(ValueError, match="Incomplete"):
        scoring.frozen_matrix(tmp_path, rid)
    with pytest.raises(ValueError, match="source-only"):
        report.check_results(dict(status="SOURCE_FROZEN", seed=2026092702, epoch=100), {}, [], rid)


def test_noise_is_independent_and_preserves_scale():
    x = torch.ones(32, 2, 8192) / 2**.5
    rng = torch.Generator().manual_seed(88)
    state = torch.random.get_rng_state()
    z = sg.noise_view(x, rng)
    changed = (z != x).any(2).any(1)
    assert changed.any() and not changed.all()
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(z.square().sum(1).mean(1), torch.ones(32))

@pytest.mark.parametrize("mode,ratio", [("plmatch", .68), ("plequal", 1.)])
@pytest.mark.parametrize("accepted", [0, 2, 8])
def test_view_balance_preserves_acceptance_and_total_budget(mode, ratio, accepted):
    ref = sg.star.Recipe(pseudo_threshold=.95)
    cfg = sg.balance_pl(ref, mode)
    assert cfg.pseudo_sg_weight == ratio
    assert cfg.pseudo_budget == ref.pseudo_budget
    assert cfg.pseudo_weight * (1 + ratio) == pytest.approx(9 * 1.45)
    assert sg.balance_pl(ref, "fresh50") is ref
    # Equal logits isolate whether the cap or total PL mass has changed.
    x = torch.zeros(8, 10)
    x[:, 0] = 6
    teacher = torch.full_like(x, .1)
    teacher[:accepted] = x[:accepted].softmax(1)
    original, n0 = sg.star.pseudo_loss(x, x, teacher, ref)
    same, n = sg.star.pseudo_loss(x, x, teacher, cfg)
    assert int(n0) == int(n) == accepted
    torch.testing.assert_close(cfg.pseudo_weight * same, ref.pseudo_weight * original)
    clean, sat = x.clone().requires_grad_(), x.clone().requires_grad_()
    loss, _ = sg.star.pseudo_loss(clean, sat, teacher, cfg)
    loss.backward()
    torch.testing.assert_close(sat.grad, clean.grad * ratio)


def test_host_iq_cache_reduces_allocation_and_preserves_inputs(monkeypatch):
    # Two full 25,200 x 2 x 8192 FP32 U tensors do not fit in the failed
    # job's 1.09 GiB remaining space. Simulate that boundary without CUDA.
    from experiments.pamf_lora_main.native_iq_full8192_adapter import iq_tensor
    monkeypatch.setattr(sg.train,"iq_tensor",iq_tensor)
    packets = np.random.default_rng(821).normal(size=(270, 8192)).astype(np.complex64)
    cached = sg.cache_iq(packets, "cpu")
    allocate = torch.empty
    def limited(shape, *args, **kwargs):
        if kwargs.get("device") == "cuda:0" and np.prod(shape) * 4 > 1.09 * 1024**3:
            raise torch.cuda.OutOfMemoryError("full source tensor")
        return allocate(shape,*args,**kwargs)
    monkeypatch.setattr(torch, "empty", limited)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        sg.cache_iq(range(25200), "cuda:0")
    host = sg.cache_iq(packets, "cpu", host=True)
    for idx in [np.asarray([269,0,13,13]),slice(248,270)]:
        torch.testing.assert_close(sg.train.sample_iq(host,idx,"star_b","cpu"),
                                   sg.train.sample_iq(cached,idx,"star_b","cpu"),atol=0,rtol=0)
