from pathlib import Path

import pytest

from experiments.pamf_lora_main import shared_distilled_train as previous
from experiments.pamf_lora_main import shared_r17_replacement_train as replacement


@pytest.mark.parametrize('variant,steps,architecture', [
    ('extended', 36000, 'ScratchRelaxedDuraRealGain'),
    ('innovation', 10000, 'SharedInnovationDura'),
])
def test_replacement_scope_uses_r17_and_restores_prior_state(variant, steps, architecture):
    old = (previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain,
           previous.load_expert, previous.restoration_teacher_name, previous.base.BATCH)
    with replacement.training_settings(variant):
        assert previous.RUN == replacement.VARIANTS[variant][0]
        assert previous.SEED == replacement.SEED and previous.STEPS == steps
        assert previous.ScratchRelaxedDuraRealGain.__name__ == architecture
        assert previous.load_expert is replacement.r17_teacher
        assert previous.restoration_teacher_name('wisig') == 'WiSig source-selected R17'
        assert previous.base.BATCH['wisig'] == 16
    assert (previous.RUN, previous.SEED, previous.STEPS, previous.ScratchRelaxedDuraRealGain,
            previous.load_expert, previous.restoration_teacher_name, previous.base.BATCH) == old


def test_r17_teacher_uses_only_wisig_and_final_recovered_iq(monkeypatch):
    calls = []
    monkeypatch.setattr(replacement, 'wisig_models',
                        lambda project, sources: (calls.append((project, sources)) or 'source', [0],
                                                  lambda y: ('recovered', 'action')))
    runtime = {'project': '/project', 'frozen_sources': {'F': '/source'}}
    assert replacement.r17_teacher(runtime, 'wisig')('received') == 'recovered'
    assert calls == [(Path('/project'), runtime['frozen_sources'])]
    with pytest.raises(ValueError, match='WiSig only'):
        replacement.r17_teacher(runtime, 'lora')
