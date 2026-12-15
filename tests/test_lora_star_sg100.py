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
    for obj, names in [(runner, ("RUN", "METHOD", "job_config", "smoke")),
                       (train.common, ("_star_sampler",)), (train, ("iq_tensor", "predict")),
                       (train.models, ("build", "input_for")),
                       (star, ("RECIPE", "encode_iq", "encode_sg", "encode_view", "objective"))]:
        for name in names:
            monkeypatch.setattr(obj, name, getattr(obj, name))
    sg.configure(rid)
    rt = {k: k for k in ("run_root", "code_commit", "source_root", "satellite_root",
                          "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")}
    rt["run_id"] = rid
    for kind in ("smoke", "train", "predict"):
        c = runner.job_config(rt, kind)
        assert ("target_root" in c) == (kind == "predict")
        assert c["seed"] == 2026092702 and c["star_sg100"] == mode
        assert bool(c["star_sg_noise_db"]) == (mode == "noise")
        assert c.get("star_fresh_probability") == {"fresh50": .50, "fresh85": .85, "echo85": .85}.get(mode)
    assert runner.RUN == report.ROWS[f"sg100-{mode}-fast"][0] == rid
    assert train.predict.keywords == dict(run_id=rid, epochs=100)
    cfg = star.RECIPE
    assert (cfg.epochs, cfg.frozen_teacher_epoch, cfg.labeled_ce_ramp_end,
            cfg.average_from, cfg.smooth_lr_end) == (100, 40, 55, 76, 100)
    assert cfg.pseudo_threshold == .95 and cfg.cross_rx_both_views == (mode != "anchor")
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


def test_noise_is_independent_and_preserves_scale():
    x = torch.ones(32, 2, 8192) / 2**.5
    rng = torch.Generator().manual_seed(88)
    state = torch.random.get_rng_state()
    z = sg.noise_view(x, rng)
    changed = (z != x).any(2).any(1)
    assert changed.any() and not changed.all()
    assert torch.equal(state, torch.random.get_rng_state())
    torch.testing.assert_close(z.square().sum(1).mean(1), torch.ones(32))
