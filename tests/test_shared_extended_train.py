from experiments.pamf_lora_main import shared_distilled_train as initial
from experiments.pamf_lora_main import shared_extended_train as extended
from experiments.pamf_lora_main import shared_scratch_train as source


def test_extended_settings_restore_existing_training_contract():
    before = initial.RUN, initial.SEED, initial.STEPS, source.BATCH
    with extended.training_settings():
        assert (initial.RUN, initial.SEED, initial.STEPS) == (extended.RUN, extended.SEED, 36000)
        assert source.BATCH == {'lora': 4, 'wisig': 16}
    assert (initial.RUN, initial.SEED, initial.STEPS, source.BATCH) == before
