import pytest
import torch

from experiments.pamf_lora_main.r168_observation_denoiser import (
    ObservationHead, apply_pulse, apply_tone, ideal_dose, pulse_candidates, tone_candidates,
)


@pytest.mark.parametrize("length",(256,8192))
def test_zero_edit_and_native_power_gradients(length):
    torch.manual_seed(15)
    y=torch.randn(2,length,dtype=torch.complex64)
    model=ObservationHead()
    tone, st=model.tone(y)
    pulse, sp=model.pulse(y)
    t, tm=apply_tone(y,tone,st,float("inf"))
    p, pm=apply_pulse(y,pulse,sp,float("inf"))
    assert torch.equal(y,y-t-p) and not (tm|pm).any()
    v,log=model.power(y,t+p)
    assert v.shape==(2,1) and torch.isfinite(v).all() and (v>=0).all()
    (log.square().mean()+st.mean()+sp.mean()).backward()
    assert all(w.grad is not None and w.grad.isfinite().all() for w in model.parameters())


@pytest.mark.parametrize("length",(256,8192))
def test_directional_target_and_tone_extrapolation(length):
    t=torch.arange(length)
    freq=(length//7+.14)/length
    wave=(.7+.2j)*torch.exp(2j*torch.pi*freq*t)[None]
    estimate, _=tone_candidates(wave)
    dominant=estimate[:,0]
    squared_error=(dominant-wave).abs().square().mean()/wave.abs().square().mean()
    assert squared_error<.03
    torch.testing.assert_close(ideal_dose(wave,.25*wave,(-1,)),torch.tensor([.25]))
    assert ideal_dose(wave,-wave,(-1,)).item()==0.


def test_impulse_candidate_and_no_boundary_edits():
    signal=torch.ones(1,256,dtype=torch.complex64)
    signal[:,100]+=4j
    candidate,_=pulse_candidates(signal)
    pulse=torch.zeros_like(signal.real)
    pulse[:,100]=1.
    changed, active=apply_pulse(signal,candidate,pulse,.5)
    assert active.item() and torch.count_nonzero(changed)==1
    torch.testing.assert_close((signal-changed)[0,100],torch.tensor(1.+0j))
