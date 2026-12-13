import json
import numpy as np
import pytest
import torch
from experiments.pamf_lora_main import star_sgfix as fix, star_sgfix_score as score
from experiments.pamf_lora_main import star_b_iq8192_e200_delivery as delivery


def test_filter_only_changes_time_and_has_no_batch_dependency():
    x = torch.randn(3, 2, 8192)
    a = fix.compact.encode(x, aligned=True)
    b = fix.compact.encode(x, aligned=True, taper_time=True)
    assert b.shape == (3, 2, 9216)
    torch.testing.assert_close(a[..., 8192:], b[..., 8192:], rtol=0, atol=0)
    torch.testing.assert_close(b[0], fix.compact.encode(x[:1], aligned=True, taper_time=True)[0])
    assert b[..., :8192].square().mean() < .3 * a[..., :8192].square().mean()


def test_seven_views_required_before_truth(tmp_path):
    (tmp_path / "complete.json").write_text(json.dumps(fix.declaration()))
    for v in fix.VIEWS:
        for r in fix.TARGET:
            path = tmp_path / f"{r}__{v}__direct.npy"
            np.save(path, np.zeros(fix.LIMIT, dtype=np.int16))
    assert score.frozen_matrix(tmp_path).shape == (7, 15, 2000)
    np.save(path, np.full(fix.LIMIT, 10))
    with pytest.raises(ValueError, match="Malformed"):
        score.frozen_matrix(tmp_path)
    path.unlink()
    with pytest.raises(FileNotFoundError):
        score.frozen_matrix(tmp_path)
    (tmp_path / "complete.json").write_text(json.dumps(dict(fix.declaration(), target_truth_read=True)))
    with pytest.raises(ValueError, match="Incomplete"):
        score.frozen_matrix(tmp_path)


def test_fit_and_predict_paths(monkeypatch):
    runner, train, star = fix.compact.runner, fix.train, fix.star
    for obj, names in [(runner, ("RUN", "METHOD", "job_config", "smoke")),
                       (train.common, ("_star_sampler",)), (train, ("iq_tensor", "predict")),
                       (train.models, ("build", "input_for")),
                       (star, ("RECIPE", "encode_iq", "encode_view", "objective"))]:
        for name in names:
            monkeypatch.setattr(obj, name, getattr(obj, name))
    fix.configure()
    rt = {k: k for k in ("run_root", "code_commit", "source_root", "satellite_root",
                          "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")}
    rt["run_id"] = fix.RUN
    assert runner.RUN == delivery.ROWS["sgfix-fast"][0]
    for kind in ("smoke", "train", "predict"):
        job = runner.job_config(rt, kind)
        assert ("target_root" in job) == (kind == "predict")
        assert job["star_sg_always_active"] and job["star_sg_both_draws"]
        assert job["seed"] == fix.SEED
    assert train.predict is fix.predict
    assert star.RECIPE.cross_rx_both_views and star.RECIPE.pseudo_threshold == .95
    assert star.RECIPE.epochs == 200 and star.RECIPE.lr_model == .0005


def test_dual_view_contrast_pairs_and_gradients(monkeypatch):
    from dataclasses import replace
    star = fix.star
    clean, sg = [torch.randn(4, 256, requires_grad=True) for _ in range(2)]
    y, rx = torch.tensor([1, 1, 2, 2]), torch.tensor([0, 1, 0, 1])
    monkeypatch.setattr(star, "encode_view", lambda enc, z, bank: z)
    monkeypatch.setattr(star, "encode_iq", lambda z: z)
    model = type("Fake", (), {"encoder": None, "classifier": staticmethod(
        lambda z, stochastic: z[:, :10] * 0)})()
    cfg = replace(star.RECIPE, cross_rx_both_views=True, cross_rx_identity_weight=.2)
    loss, _ = star.objective(model, torch.nn.Linear(128, 5), (clean, sg, y),
                             (clean.detach(), sg.detach(), rx), None, 1, 1, cfg, labeled_receivers=rx)
    loss.backward()
    for z in (clean, sg):
        assert torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0
