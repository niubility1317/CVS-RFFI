import torch

from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain
from experiments.pamf_lora_main import shared_scratch_train as base
from experiments.pamf_lora_main import shared_scratch_relaxed_train as candidate
from experiments.pamf_lora_main import shared_scratch_relaxed_formal as formal


def test_relaxed_physical_path_has_finite_training_gradient():
    torch.manual_seed(23)
    torch.set_num_threads(2)
    model = ScratchRelaxedDuraRealGain()
    clean = torch.randn(2, 256, dtype=torch.complex64)
    observed = clean + .2*torch.randn_like(clean)
    output = model(observed)
    loss = (output-clean).abs().square().mean()
    loss.backward()
    assert output.shape == clean.shape
    assert torch.isfinite(output).all() and torch.isfinite(loss)
    assert model.relax[-1].weight.grad.norm() > 0
    assert model.gain[-1].weight.grad.norm() > 0
    assert model.estimator.global_head.weight.grad.norm() > 0


def test_relaxed_scopes_select_candidate_and_restore_original():
    old_run, old_model, old_seed = base.RUN, base.ScratchDuraRealGain, base.SEED
    with candidate.scope():
        assert base.RUN == candidate.RUN
        assert base.SEED == candidate.SEED
        assert base.ScratchDuraRealGain is ScratchRelaxedDuraRealGain
    assert (base.RUN, base.ScratchDuraRealGain, base.SEED) == (old_run, old_model, old_seed)
    with formal.scope():
        assert formal.base.RUN == formal.RUN
        assert formal.base.ScratchDuraRealGain is ScratchRelaxedDuraRealGain
        assert formal.base.source_run.RUN == candidate.RUN
    assert (base.RUN, base.ScratchDuraRealGain, base.SEED) == (old_run, old_model, old_seed)


def test_relaxed_lora_forward_uses_full_packet():
    torch.set_num_threads(2)
    model = ScratchRelaxedDuraRealGain().eval()
    packet = torch.randn(1, 8192, dtype=torch.complex64)
    with torch.no_grad():
        result = model(packet)
    assert result.shape == packet.shape
    assert torch.isfinite(result).all()
