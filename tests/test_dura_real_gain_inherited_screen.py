import numpy as np
import pytest

from experiments.pamf_lora_main.dura_real_gain_inherited_score import finish, frozen
from experiments.pamf_lora_main.dura_real_gain_inherited_screen import COUNT, SELECTION_SEEDS, VIEWS


def test_screen_promotion_uses_both_halves_and_clean_guard():
    labels=np.zeros(COUNT,dtype=np.int16)
    permutation=np.random.default_rng(SELECTION_SEEDS['lora']+3).permutation(COUNT)
    mistakes=np.r_[permutation[:8],permutation[500:508]]
    reference=np.zeros(COUNT,dtype=np.int16);reference[mistakes]=1
    candidate=np.zeros(COUNT,dtype=np.int16)
    predictions={name:{view:reference.copy() for view in VIEWS} for name in ('direct','dura','real_gain')}
    predictions['candidate']={view:candidate.copy() for view in VIEWS}
    assert finish('lora',predictions,labels)['promote']
    predictions['candidate']['clean'][:4]=1
    predictions['real_gain']['clean'][:]=0
    assert not finish('lora',predictions,labels)['promote']


def test_missing_predictions_never_opens_truth(tmp_path):
    with pytest.raises(FileNotFoundError):frozen(tmp_path,'lora')
