import pytest


@pytest.mark.parametrize(('dataset', 'seed'), [('lora', 2026114913), ('wisig', 2026114961)])
def test_formal_accepts_only_complete_authorized_new_training(dataset, seed):
    from experiments.pamf_lora_main import dura_real_gain_multiview_formal as formal
    proof = dict(status='SOURCE_FROZEN', dataset=dataset, seed=seed, updates=18000,
                 phase_steps=6000, V_reads=0, target_reads=0, joint_branch_teacher_weight=.5)
    if dataset == 'lora':
        proof.update(U_truth_reads=0, exact_action_reads=0, F_frozen=True)
    else:
        proof.update(F_reads=0, TX_reads=0, pseudo_labels=0,
                     source_views=list(formal.SOURCE_SCENES), teacher_policy='source_preselected_r17')
    formal.validate_staged_proof(proof, dataset)
    for key in ('updates', 'phase_steps', 'seed', 'target_reads', 'V_reads'):
        with pytest.raises(ValueError):
            formal.validate_staged_proof(dict(proof, **{key: -1}), dataset)
    if dataset == 'wisig':
        with pytest.raises(ValueError):
            formal.validate_staged_proof(dict(proof, source_views=['practical_low_urban']), dataset)
        with pytest.raises(ValueError):
            formal.validate_staged_proof(dict(proof, teacher_policy='historically_designated_dura'), dataset)
