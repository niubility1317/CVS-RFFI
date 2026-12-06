import json
from pathlib import Path
import torch
from experiments.pamf_lora_main.observation_gain_clean_source import TEMPORAL_STRUCTURE_RUN,OVERLAP_NOISE_RUN,TRIALS,recipe_for
from experiments.pamf_lora_main.observation_gain_train import temporal_bilinear_error


def test_relative_lag_products_preserve_global_phase_and_react_to_local_changes():
    torch.manual_seed(33)
    ref=torch.randn(3,256,dtype=torch.complex64)
    rotated=ref*torch.polar(torch.ones(3,1),torch.tensor([[.3],[1.2],[-2.]]))
    torch.testing.assert_close(temporal_bilinear_error(rotated,ref),torch.tensor(0.),atol=1e-11,rtol=0.)
    phase=torch.polar(torch.ones(256),torch.arange(256,dtype=torch.float32)*.01)
    edited=(ref*phase).detach().requires_grad_(True)
    loss=temporal_bilinear_error(edited,ref);assert loss>0
    loss.backward();assert edited.grad is not None and edited.grad.isfinite().all() and edited.grad.abs().sum()>0
    torch.testing.assert_close(temporal_bilinear_error(edited.detach()*3,ref*3),loss.detach(),atol=1e-7,rtol=1e-5)


def test_two_versions_match_same_parent_except_temporal_loss_weight():
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    for arm,weight in [('temporal025',.25),('temporal100',1.)]:
        trial=recipe_for(cfg,TRIALS[TEMPORAL_STRUCTURE_RUN][arm])
        assert trial['model']==base['model'] and trial['optimizer']==base['optimizer']
        assert {k:v for k,v in trial['loss'].items() if k!='temporal_bilinear'}==base['loss']
        assert trial['loss']['temporal_bilinear']==weight


def test_objective_includes_temporal_loss_on_noisy_and_clean_branches():
    from experiments.pamf_lora_main.observation_gain import ObservationGainRestorer
    from experiments.pamf_lora_main.observation_gain_train import objective, restoration_target
    torch.set_num_threads(2)
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    base=recipe_for(cfg,TRIALS[OVERLAP_NOISE_RUN]['overlap100'])
    trial=recipe_for(cfg,TRIALS[TEMPORAL_STRUCTURE_RUN]['temporal025'])
    model=ObservationGainRestorer(base['model']).eval()
    for length in (256,8192):
        clean=torch.randn(2,length,dtype=torch.complex64); noise=.05*torch.randn(2,2,length,dtype=torch.complex64)
        causal=torch.tensor([False,True]);batch=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,noise=noise,causal=causal)
        with torch.no_grad():
            old,_=objective(model,batch,base['loss']);new,costs=objective(model,batch,trial['loss'])
            output=model._restore(batch['observed'].flatten(0,1)); identity=model._restore(clean)
            target=restoration_target(clean.repeat_interleave(2,0),causal.repeat_interleave(2),True)
            expected=temporal_bilinear_error(output.restored,target)+temporal_bilinear_error(identity.restored,clean)
        torch.testing.assert_close(costs['temporal_bilinear'],expected)
        torch.testing.assert_close(new-old,.25*expected,atol=1e-5,rtol=1e-5)


def test_temporal_loss_gpu_streamed_step_if_available():
    if not torch.cuda.is_available():
        return
    from experiments.pamf_lora_main.observation_gain_train import fit
    cfg=json.loads((Path(__file__).parents[1]/'experiments/pamf_lora_main/observation_gain_recipe.json').read_text())
    recipe=recipe_for(cfg,TRIALS[TEMPORAL_STRUCTURE_RUN]['temporal100']);recipe['optimizer'].update(steps=1,effective_batch=2)
    for length in (256,8192):
        clean=torch.randn(4,length,dtype=torch.complex64);noise=.05*torch.randn(4,2,length,dtype=torch.complex64)
        data=dict(clean=clean,reference=clean,signal=clean,observed=clean[:,None]+noise,noise=noise,causal=torch.tensor([False,True,False,True]))
        _,evidence=fit('observation',recipe,data,1,1,17)
        assert evidence['stream_source'] and evidence['steps']==1
