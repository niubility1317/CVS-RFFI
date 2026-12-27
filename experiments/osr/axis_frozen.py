"""Load only the WiSig C8 encoder parameters and the frozen r47 comparison table."""
import json
from pathlib import Path
import numpy as np

from experiments.pamf_phase2_practical.milkr.crossrx_residual import CrossRXResidualCCA
from experiments.pamf_phase2_practical.milkr.source_bridge import BLOCKS
from .axis_transfer import Membership, SPACE, VERSION, extract

SEED = 2026092701
CCA = tuple(tuple(f'C8_{name}_{field}' for field in
                  ('mean_raw', 'mean_restored', 'raw_projection', 'restored_projection'))
            for name in BLOCKS)
NET = tuple(tuple(tuple(f'C8_network_{i}_{j}_{field}' for field in ('w1', 'b1', 'w2', 'b2'))
                  for j in range(8)) for i in range(2))
KEYS = tuple(k for group in CCA for k in group) + tuple(k for path in NET for group in path for k in group)


def encoder(arrays):
    params = [tuple(arrays[k] for k in group) for group in CCA]
    neural = [[tuple(arrays[k] for k in group) for group in path] for path in NET]
    if any(a.dtype != np.float64 for p in params for a in p):
        raise ValueError('Expected original FP64 C8 means and projections')
    return CrossRXResidualCCA(params, neural)


def check_table(table):
    if table.shape != (4, 139) or table.dtype != np.float64 or not np.isfinite(table).all():
        raise ValueError('Expected the frozen r47 matcher')


def export(c8_path, basis_path, output):
    """Read pre-existing model arrays only. No enrollment or training record is exported."""
    meta = json.loads(Path(basis_path).with_name('frozen.json').read_text(encoding='utf8'))
    if (meta['model'] != 'axis_transfer' or meta['path'] != 'paired'
            or meta['parent'] != '20261101-phase2-r42-mix16-mgpu-m4-r07'
            or meta['query_reads'] or meta['target_reads'] or meta['OE_rows']):
        raise ValueError('Wrong frozen comparison model or data role')
    with np.load(c8_path, allow_pickle=False) as c8, np.load(basis_path, allow_pickle=False) as basis:
        if set(basis.files) != {'table'}:
            raise ValueError('Unexpected fields in the matcher')
        table = basis['table']
        check_table(table)
        payload = {k: c8[k] for k in KEYS}
        encoder(payload)
        with Path(output).open('xb') as f:
            np.savez_compressed(f, version=VERSION, space=SPACE, seed=SEED, table=table, **payload)


class Frozen:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as f:
            if (set(f.files) != set(KEYS) | {'version', 'space', 'seed', 'table'}
                    or str(f['version']) != VERSION or str(f['space']) != SPACE or int(f['seed']) != SEED):
                raise ValueError('Wrong WiSig verifier or feature space')
            self.bridge = encoder(f)
            self.table = f['table']
            check_table(self.table)
            self.table.flags.writeable = False

    def features(self, raw, restored, raw_c8, restored_c8):
        """One batch of target packets and their two PAMF C8 outputs, with no logits."""
        def encode(iq, recovered):
            z = restored_c8 if recovered else raw_c8
            native = {k: z[k] for k in (*BLOCKS[:5], 'sig_views')}
            if len(native['z_id']) != len(iq):
                raise ValueError('Unpaired C8 feature rows')
            return self.bridge.transform(native, restored=recovered), native
        return extract(raw, restored, encode)

    def register(self, names, ids, features, previous=None):
        if previous is not None and (not isinstance(previous, Membership)
                                     or not np.array_equal(previous.gate.params['table'], self.table)):
            raise ValueError('Wrong prior membership model')
        return Membership.register(names, ids, features, previous=previous, space=SPACE,
                                   params={'table': self.table} if previous is None else None)
