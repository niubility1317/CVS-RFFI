import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain_clean_source import OUTSIDE_NOISE_RUN, OVERLAP_NOISE_RUN, TRIALS, recipe_for
from experiments.pamf_lora_main.observation_gain_train import overlap_noise_error


def test_complement_focuses_outside_signal_bands_and_normalizes_noise():
    length=256;t=torch.arange(length,dtype=torch.float32)
    inside=torch.polar(torch.ones(length),2*torch.pi*7*t/length)[None,:]
    outside=torch.polar(torch.ones(length),2*torch.pi*47*t/length)[None,:]
    noise=torch.zeros(1,length,dtype=torch.complex64);noise[:,0]=1.
    within=overlap_noise_error(noise+inside/length**.5,noise,inside,complement=True)
    without=overlap_noise_error(noise+outside/length**.5,noise,inside,complement=True)
    torch.testing.assert_close(without/within, torch.tensor(float(length+1)), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(overlap_noise_error(torch.zeros_like(noise),noise,inside,complement=True),torch.tensor(1.))


def test_two_versions_match_overlap_parent_except_outside_penalty():
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    for arm,weight in [('outside025',.25),('outside100',1.)]:
        trial=recipe_for(cfg,TRIALS[OUTSIDE_NOISE_RUN][arm])
        assert trial['model']==base['model'] and trial['optimizer']==base['optimizer']
        assert {k:v for k,v in trial['loss'].items() if k!='noise_outside'}==base['loss']
        assert trial['loss']['noise_outside']==weight


def test_outside_loss_adds_declared_objective_term_both_lengths():
    from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
    from experiments.pamf_lora_main.observation_gain_train import objective
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    candidate=recipe_for(cfg,TRIALS[OUTSIDE_NOISE_RUN]['outside025'])
    model=ObservationGainRestorer(base['model']).eval()
    for length in (256,8192):
        clean=torch.randn(2,length,dtype=torch.complex64)
        noise=.05*torch.randn(2,2,length,dtype=torch.complex64)
        batch=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,noise=noise,
                   causal=torch.tensor([False,True]))
        with torch.no_grad():
            old,_=objective(model,batch,base['loss'])
            new,cost=objective(model,batch,candidate['loss'])
        assert torch.isfinite(cost['noise_outside'])
        torch.testing.assert_close(new-old,.25*cost['noise_outside'],atol=1e-5,rtol=1e-5)


def test_outside_loss_gpu_streaming_step_if_available():
    if not torch.cuda.is_available():
        return
    from experiments.pamf_lora_main.observation_gain_train import fit
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    recipe=recipe_for(cfg,TRIALS[OUTSIDE_NOISE_RUN]['outside100'])
    recipe['optimizer'].update(steps=1,effective_batch=2)
    for length in (256,8192):
        clean=torch.randn(4,length,dtype=torch.complex64)
        noise=.05*torch.randn(4,2,length,dtype=torch.complex64)
        data=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,
                  noise=noise,causal=torch.tensor([False,True,False,True]))
        _,evidence=fit('observation',recipe,data,1,1,17)
        assert evidence['stream_source'] and evidence['steps']==1
