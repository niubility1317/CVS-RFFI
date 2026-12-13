import numpy as np
import pytest

from experiments.cric_dura_comparison.io import write
from experiments.pamf_lora_main import wisig_w24 as run, wisig_w24_input as dsp
from experiments.pamf_lora_main.wisig_w24_delivery import paired
from experiments.pamf_lora_main.tri_clean95_delivery import frozen_predictions
from experiments.pamf_lora_main.data import TARGET


@pytest.mark.parametrize('mode', dsp.MODES+dsp.DETAIL)
def test_packet_independent_with_fixed_source_calibration(mode):
    rng = np.random.default_rng(721)
    a = rng.normal(size=(5,8,2,432)).astype(np.float32)
    z = dsp.encode(a,mode)
    norm = dsp.calibration(z[:3])
    out = dsp.normalize(z,norm)
    tiles = 1 if mode in dsp.MODES else 6 if mode in ('full','highpass') else 8
    assert out.shape == (5,tiles,2,256)
    np.testing.assert_allclose(dsp.normalize(dsp.encode(a[3:4],mode),norm),out[3:4],atol=1e-5)
    np.testing.assert_allclose((out**2).sum(2).mean(-1),1.,atol=2e-6)
    changed = a.copy()
    changed[3,0,:,384:] += 1
    assert not np.array_equal(dsp.encode(changed,mode)[3],z[3])


def test_detail_plan_and_original_plan_stay_separate():
    assert set(run.matrix({'run_root':run.DETAIL_RUN})) == set(dsp.DETAIL)
    assert set(run.matrix({'run_root':run.RUN})).isdisjoint(dsp.DETAIL)


def test_lora_default_and_supplement_preserve_the_selected_recipe():
    from pathlib import Path
    from experiments.cric_dura_comparison.io import read
    repo = Path(__file__).resolve().parents[1]
    registry = read(repo/'configs/lora_comparison_methods_current.json')
    cfg = read(repo/registry['versions']['PAMF'])
    rows = run.matrix({'run_root':run.SUPPLEMENT_RUN})
    assert cfg['variant'] == run.LORA_PAMF == 'full_lr_strong'
    assert cfg['row'] == run.TUNE_ROWS[run.LORA_PAMF]
    assert all(row == cfg['row'] for row in rows.values())
    assert {run.row_seed(n) for n in rows} == {2026092701,2026092703}
    assert run.row_seed('full_lr_strong') == 2026092702
    assert run.BACKBONE_SEEDS[2026092702] == 2026092701
    assert set(run.BACKBONE_SEEDS.values()) == set(registry['model_seeds_by_method']['PAMF'])


def test_refuse_cross_seed_predictions(tmp_path):
    name = next(iter(run.SUPPLEMENT_ROWS))
    write(tmp_path/'predictions'/name/'complete.json',
          dict(method=name,seed=run.SEED,status='PREDICTIONS_FROZEN',target_truth_read=False,
               receivers=list(TARGET),per_receiver=2000,views=['clean']))
    with pytest.raises(ValueError,match='declaration'):
        frozen_predictions(tmp_path,[name],qualified_rows=run.SUPPLEMENT_ROWS,expected_seed=run.row_seed(name))


def test_supervised_jitter_uses_separate_rng_and_preserves_cached_input():
    import torch
    x = torch.zeros(8,6,2,256)
    g = torch.Generator().manual_seed(45)
    state = torch.random.get_rng_state()
    assert run.warm_input(x,run.TUNE_ROWS['full_lr'],g) is x
    out = run.warm_input(x,run.TUNE_ROWS['full_lr_jitter'],g)
    assert not x.any() and .058 < out.std().item() < .062
    assert torch.equal(torch.random.get_rng_state(),state)


def test_missing_edges_and_invalid_packets_fail():
    with pytest.raises(ValueError,match='W24'):
        dsp.encode(np.zeros((1,8,2,384)),'phase')
    with pytest.raises(ValueError,match='chirp'):
        dsp.encode(np.zeros((1,8,2,432)),'phase')


def test_role_guards(tmp_path):
    with pytest.raises(ValueError,match='target paths'):
        run.train({'native_target_root':'unused'},'coherent')
    np.savez(tmp_path/'U_s_metadata.npz',ids=[1],rx_i=[1],y=[1])
    with pytest.raises(ValueError,match='TX access'):
        run.labels(tmp_path,{'role_ids':{'U_s':[1]}},'U_s')
    write(tmp_path/'F/joint/complete.json',dict(status='TRAINING'))
    with pytest.raises(ValueError,match='source-frozen'):
        run.predict({'run_root':str(tmp_path)},'joint')


def test_incomplete_row_does_not_reach_truth(tmp_path):
    write(tmp_path/'predictions/phase/complete.json',
          dict(method='phase',seed=run.SEED,status='PREDICTIONS_FROZEN',target_truth_read=False,
               receivers=list(TARGET),per_receiver=2000,views=['clean']))
    np.save(tmp_path/'predictions/phase'/f'{TARGET[0]}__clean__direct.npy',np.zeros(1999,dtype=np.int16))
    with pytest.raises(ValueError,match='Incomplete clean prediction'):
        frozen_predictions(tmp_path,['phase'],qualified_rows=run.ROWS)


def test_paired_counts_use_same_physical_order():
    truth = np.tile(np.arange(10),3000)
    a,b = truth.copy(),truth.copy()
    a[[0,1,2500]] += 1
    b[[1,2]] += 1
    result = paired(truth,a,b)
    assert (result['repairs'],result['harms'],result['net']) == (2,1,1)
    assert result['by_rx'][TARGET[1]]['net']==1
    assert result['by_tx']['31']['repairs']==2
