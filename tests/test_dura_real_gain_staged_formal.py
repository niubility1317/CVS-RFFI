import pytest
from concurrent.futures import ProcessPoolExecutor

from experiments.pamf_lora_main import dura_real_gain_staged_formal as staged
from experiments.pamf_lora_main.dura_real_gain_staged_formal import validate_staged_proof


def test_lora_channel_workers_start_fresh_and_execute():
    context = staged.lora_channel_context()
    assert context.get_start_method() == 'spawn'
    with ProcessPoolExecutor(max_workers=1, mp_context=context) as pool:
        assert pool.submit(abs, -7).result(timeout=30) == 7


@pytest.mark.parametrize(('dataset', 'seed'), [('lora', 2026114833), ('wisig', 2026114841)])
def test_staged_formal_requires_all_three_source_only_phases(dataset, seed):
    p = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, updates=9000,
             phase_steps=3000, V_reads=0, target_reads=0)
    if dataset == 'lora':
        p.update(U_truth_reads=0, exact_action_reads=0, F_frozen=True)
    else:
        p.update(F_reads=0, TX_reads=0, pseudo_labels=0)
    validate_staged_proof(p, dataset)
    for key in ('updates', 'phase_steps', 'seed', 'target_reads', 'V_reads'):
        invalid = dict(p, **{key: -1})
        with pytest.raises(ValueError):
            validate_staged_proof(invalid, dataset)
