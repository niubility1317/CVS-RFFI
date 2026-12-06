import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain_clean_source import HARD_TIMING_RUN, OVERLAP_NOISE_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_train import overlap_noise_error


def test_overlap_noise_error_has_correct_normalization_and_gradients():
    torch.manual_seed(4)
    signal=torch.randn(3,256,dtype=torch.complex64)
    noise=torch.randn(3,256,dtype=torch.complex64)
    torch.testing.assert_close(overlap_noise_error(noise,noise,signal),torch.tensor(0.))
    estimate=torch.zeros_like(noise,requires_grad=True)
    loss=overlap_noise_error(estimate,noise,signal)
    torch.testing.assert_close(loss,torch.tensor(1.))
    loss.backward()
    assert estimate.grad is not None and torch.isfinite(estimate.grad).all() and estimate.grad.abs().sum()>0
    torch.testing.assert_close(overlap_noise_error(estimate.detach()*3,noise*3,signal*3),loss.detach())


def test_overlap_variants_use_identical_model_and_preserve_training_rule():
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    baseline=recipe_for(cfg,TRIALS[HARD_TIMING_RUN]['hard05'])
    for name,weight in [('overlap025',.25),('overlap100',1.)]:
        trial=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN][name])
        assert trial['model']==baseline['model'] and trial['optimizer']==baseline['optimizer']
        assert {k:v for k,v in trial['loss'].items() if k!='noise_overlap'}==baseline['loss']
        assert trial['loss']['noise_overlap']==weight


def test_overlap_objective_adds_only_declared_loss_for_native_lengths():
    from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
    from experiments.pamf_lora_main.observation_gain_train import objective
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base=recipe_for(cfg,TRIALS[HARD_TIMING_RUN]['hard05'])
    candidate=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap025'])
    model=ObservationGainRestorer(base['model']).eval()
    for length in (256,8192):
        clean=torch.randn(2,length,dtype=torch.complex64)
        noise=.05*torch.randn(2,2,length,dtype=torch.complex64)
        batch=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,
                   noise=noise,causal=torch.tensor([False,True]))
        with torch.no_grad():
            original,_=objective(model,batch,base['loss'])
            enhanced,costs=objective(model,batch,candidate['loss'])
        assert torch.isfinite(costs['noise_overlap'])
        torch.testing.assert_close(enhanced-original,.25*costs['noise_overlap'],atol=1e-5,rtol=1e-5)


def test_overlap_streamed_update_if_gpu_available():
    if not torch.cuda.is_available():
        return
    from experiments.pamf_lora_main.observation_gain_train import fit
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    recipe=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    recipe['optimizer'].update(steps=1,effective_batch=2)
    for length in (256,8192):
        clean=torch.randn(4,length,dtype=torch.complex64)
        noise=.05*torch.randn(4,2,length,dtype=torch.complex64)
        data=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,
                  noise=noise,causal=torch.tensor([False,True,False,True]))
        _,evidence=fit('observation',recipe,data,1,1,17)
        assert evidence['stream_source'] and evidence['steps']==1


def test_loss_prioritizes_signal_occupied_frequency():
    length=256
    t=torch.arange(length,dtype=torch.float32)
    occupied=torch.polar(torch.ones(length),2*torch.pi*7*t/length)[None,:]
    unoccupied=torch.polar(torch.ones(length),2*torch.pi*47*t/length)[None,:]
    noise=torch.zeros(1,length,dtype=torch.complex64);noise[:,0]=1.
    within=overlap_noise_error(noise+occupied/length**.5,noise,occupied)
    outside=overlap_noise_error(noise+unoccupied/length**.5,noise,occupied)
    assert within > 1000*outside
