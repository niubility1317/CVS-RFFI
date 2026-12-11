"""Focused tests for the 200-epoch full-packet STAR B variants."""
from copy import deepcopy
from contextlib import ExitStack
from unittest.mock import patch

import pytest
import torch
from torch import nn

from experiments.pamf_lora_main import star_b_iq8192_e200 as candidate
from experiments.pamf_lora_main import native_iq_full8192_adapter as adapter
from experiments.pamf_lora_main import native_iq_train as train
from experiments.pamf_lora_main.native_iq_full8192_star_b_pl095_lowmem import segmented_encode_view
from experiments.star_pamf_practical import training as star
from experiments.star_pamf_practical.model import Extractor
from experiments.star_pamf_practical.view_bn import encode_view


@pytest.mark.parametrize("run_id,bins", [(candidate.RUN, None), (candidate.POOL_RUN, 128)])
def test_200_epoch_configuration_preserves_star_and_source_boundary(run_id, bins):
    keys = ("run_id", "run_root", "code_commit", "source_root", "satellite_root",
            "u_satellite_root", "ibrff_model_root", "sdg_model_root", "target_root")
    runtime = {k: k for k in keys}
    originals = [(candidate.runner, n) for n in ("RUN", "METHOD", "job_config", "smoke")]
    originals += [(candidate.models, n) for n in ("build", "input_for")]
    originals += [(train, "iq_tensor")]
    originals += [(star, n) for n in ("RECIPE", "encode_iq", "encode_view", "objective")]
    with ExitStack() as stack:
        for obj, name in originals:
            stack.enter_context(patch.object(obj, name, getattr(obj, name)))
        candidate.configure(run_id, bins)
        cfg = candidate.runner.job_config(runtime, "train")
        pred = candidate.runner.job_config(runtime, "predict")
        assert candidate.runner.RUN == run_id
        assert "target_root" not in cfg and pred["target_root"] == runtime["target_root"]
        assert cfg["input_samples"] == 8192 and cfg["star_encoding_samples"] == 65536
        assert cfg["star_feature_pool_bins"] == bins
        assert cfg["star_model_weight_decay"] == 1e-4
        assert star.RECIPE.epochs == 200
        assert star.RECIPE.frozen_teacher_epoch == 80
        assert star.RECIPE.labeled_ce_ramp_end == 110
        assert star.RECIPE.smooth_lr_end == 200 and star.RECIPE.average_from == 151
        assert star.RECIPE.pseudo_threshold == 0.95 and star.RECIPE.pseudo_weight == 9.0
        assert star.RECIPE.pseudo_sg_weight == 0.45
        model = candidate.models.build("star_b", cfg)
        feature = torch.randn(2, 128, 253)
        flat = model.encoder.flatten(feature)
        assert flat.shape == (2, 128 * (128 if bins else 253))
        model.encoder.linear1(flat)
        assert model.encoder.linear1.weight.shape == (512, flat.shape[1])


def test_full_input_encoding_keeps_last_iq_sample():
    iq = torch.zeros(1, 2, 8192)
    iq[0, 0, -1] = 1.0
    encoded = adapter.star_encode_iq(iq)
    assert encoded.shape == (1, 2, 65536)
    assert encoded[0, 0, 8191] == 1.0
    assert torch.count_nonzero(encoded[0, :, 32768:49152]) > 0


def test_pooled_segmented_forward_matches_regular_encoder():
    torch.set_num_threads(2)
    torch.manual_seed(2702)
    inputs = torch.randn(2, 2, 2048)
    model = Extractor().eval()
    model.flatten = nn.Sequential(nn.AdaptiveAvgPool1d(4), nn.Flatten())
    with torch.no_grad():
        model(inputs)
    reference, segmented = deepcopy(model).train(), deepcopy(model).train()
    out_ref = encode_view(reference, inputs, "clean")
    out_seg = segmented_encode_view(segmented, inputs, "clean")
    torch.testing.assert_close(out_ref, out_seg, rtol=0, atol=0)
    out_ref.square().mean().backward()
    out_seg.square().mean().backward()
    for (name, a), (other, b) in zip(reference.named_parameters(), segmented.named_parameters()):
        assert name == other
        torch.testing.assert_close(a.grad, b.grad, rtol=2e-4, atol=2e-6)


def test_delivery_gpu_candidates_do_not_overlap():
    from experiments.pamf_lora_main.star_b_iq8192_e200_delivery import ROWS

    dense, pooled = set(ROWS["dense"][2]), set(ROWS["pool128"][2])
    assert dense and pooled and dense.isdisjoint(pooled)

def test_result_archive_requires_complete_same_row():
    from experiments.pamf_lora_main.star_b_iq8192_e200_report import check_results
    source = {"status": "SOURCE_FROZEN", "seed": 2026092702, "epoch": 200,
              "target_reads": 0, "U_truth_reads": 0}
    score = {"status": "SCORED_COMPLETE", "run_id": candidate.RUN,
             "seed": 2026092702, "truth_last": True, "n": 30000}
    epochs = [{"epoch": i, "U_seen": 32, "U_accepted": 2} for i in range(1, 201)]
    assert check_results(source, score, epochs, candidate.RUN) == {
        "active_pl_accepted": 240, "active_pl_exposed": 3840}
    with pytest.raises(ValueError):
        check_results(source, score, epochs[:-1], candidate.RUN)
    with pytest.raises(ValueError):
        check_results(source, dict(score, run_id=candidate.POOL_RUN), epochs, candidate.RUN)
    with pytest.raises(ValueError):
        check_results(dict(source, U_truth_reads=1), score, epochs, candidate.RUN)
