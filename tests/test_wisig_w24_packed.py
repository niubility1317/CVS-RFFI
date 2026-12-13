import pytest
import torch

from experiments.pamf_ssl_research.u_gradprotect_objective import projected_gradients
from experiments.pamf_wisig_w24.fast import grouped_projection
from experiments.pamf_wisig_w24.plan import FAST_RUN, RUN, validate, row_id


def test_grouped_projection_keeps_missing_and_conflicting_gradients():
    torch.manual_seed(71)
    named = [(name, torch.randn(2, 5)) for name in
             ('m.t2.a', 'm.t2.b', 'm.cls_head.w', 'w24.cls_head.bias', 'w24.native', 'ext.f', 'idle')]
    gl = [torch.randn_like(p) for _, p in named]
    gu = [-2*g + torch.randn_like(g) for g in gl]
    gl[1] = gu[4] = gl[6] = gu[6] = None
    eager, old = projected_gradients(named, gl, gu)
    packed, new = grouped_projection(named, gl, gu, max_u_ratio=1.)
    assert eager[-1] is packed[-1] is None
    torch.testing.assert_close(eager, packed)
    for k in old:
        assert old[k]['conflict'] == new[k]['conflict']
        assert old[k]['capped'] == new[k]['capped']


def test_refuse_another_arm_or_another_stage():
    row = row_id('hybrid')
    cfg = dict(row_id=row, run_id=FAST_RUN, w24_packed=True, w24_input='hybrid',
               repl_row=dict(row_id=row), output_root=f'root/{FAST_RUN}/F/{row}/source')
    for name, end in ((row_id('packet'), 20), (row, 30)):
        with pytest.raises(ValueError, match='own original E20'):
            validate(dict(cfg, shared_prefix=f'root/{RUN}/F/{name}/source/segment{end}'))
