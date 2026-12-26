from experiments.osr.score import development_p0, P0_SUBSETS


def test_joint_scope_excludes_dates_and_prevents_arm_or_stage_substitution():
    stages = [6, 11, 16, 26]
    paths = ['raw', 'dura']
    rows = [dict(arm='a', path=p, n=n, subset=s, C=.9, R=.9, loss=.02)
            for s in P0_SUBSETS for n in stages for p in paths]
    assert len(rows) == 56
    rows.append(dict(rows[0], subset='2021_03_15', R=.6))
    assert development_p0(rows, 'a', paths, stages)
    rows.append(dict(rows[-2], arm='b'))
    for v in ({'C':.89}, {'R':None}, {'R':.89999}, {'loss':.021}, {'n':11}):
        changed = rows.copy()
        changed[-3] = dict(rows[-3], **v)
        assert not development_p0(changed, 'a', paths, stages)
    assert not development_p0(rows[1:], 'a', paths, stages)
    assert not development_p0(rows+[rows[2]], 'a', paths, stages)
    assert not development_p0([], 'a', paths, stages)
