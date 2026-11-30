from pathlib import Path

import numpy as np
import pytest

from experiments.pamf_lora_main import shared_balanced_matched_diagnostic as diagnostic


def panels():
    panels = []
    for panel in (diagnostic.PREDICT_PANEL,diagnostic.balanced.PANEL):
        data = {}
        for dataset in diagnostic.base.ROWS:
            count, _, _ = diagnostic.base.row_shape(dataset,panel)
            modes = diagnostic.base.modes(dataset,panel)
            matrix = np.zeros((len(modes),count),dtype=np.int16)
            matrix[-1] = 1 if panel==diagnostic.PREDICT_PANEL else 2
            data[dataset] = (np.arange(count),{v:matrix.copy() for v in diagnostic.base.VIEWS},{})
        panels.append(data)
    return panels


def test_combines_only_the_two_unchanged_candidate_rows(monkeypatch):
    old, new = panels()
    monkeypatch.setattr(diagnostic.scorer,'frozen_pair',lambda root,panel: old if root==Path('old') else new)
    result = diagnostic.combine(Path('old'),Path('new'))
    assert list(result)==list(diagnostic.base.ROWS)
    for _, rows in result.values():
        for values in rows.values():
            assert (values[:4]==0).all()
            assert (values[-2]==1).all() and (values[-1]==2).all()


@pytest.mark.parametrize('mismatch', ('ids','baseline'))
def test_refuses_to_join_nonmatching_physical_ids_or_controls(monkeypatch,mismatch):
    old, new = panels()
    if mismatch=='ids':
        new['wisig'][0][0] += 7200
    else:
        new['wisig'][1]['clean'][0,0] = 1
    monkeypatch.setattr(diagnostic.scorer,'frozen_pair',lambda root,panel: old if root==Path('old') else new)
    with pytest.raises(ValueError,match='identical ordered physical IDs|control rows differ'):
        diagnostic.combine(Path('old'),Path('new'))
