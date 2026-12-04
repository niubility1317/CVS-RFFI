import unittest
import json
from pathlib import Path
import tempfile

import numpy as np

from experiments.pamf_advisor_supplements import f0_dura_replicas as r


class ReplicaPlanTest(unittest.TestCase):
    def setUp(self):
        self.cache = {'roles':'LU', 'selector':'F0-LU.npz', 'source_contract':'F0.json'}

    def test_independent_restorer_seeds_do_not_share_output(self):
        one = r.training_config(self.cache, 2026092702, '/run', 'abc')
        two = r.training_config(self.cache, 2026092703, '/run', 'abc')
        self.assertNotEqual(one['output_root'], two['output_root'])
        self.assertEqual(one['model_seed'], 2026092702)
        self.assertEqual(two['model_seed'], 2026092703)
        self.assertEqual(one['cache']['roles'], 'LU')
        self.assertFalse({'truth','target_inputs','F_checkpoint','checkpoint','resume'} & set(one))

    def test_graph_requires_training_then_cache_then_prediction_then_score(self):
        jobs = r.make_jobs('/run')
        by = {j['id']:j for j in jobs}
        self.assertEqual(len(jobs), 16)
        for g in r.G_SEEDS:
            self.assertEqual(by[f'cache-{g}']['depends'], [f'train-{g}'])
            for f in r.F_SEEDS:
                self.assertEqual(by[f'predict-{g}-{f}']['depends'], [f'cache-{g}'])
                self.assertEqual(by[f'score-{g}-{f}']['depends'], [f'predict-{g}-{f}'])

    def test_rejects_unknown_seed_or_non_lu_source(self):
        with self.assertRaises(ValueError):
            r.training_config(self.cache, 42, '/run', 'abc')
        with self.assertRaises(ValueError):
            r.training_config(dict(self.cache, roles='L'), 2026092702, '/run', 'abc')

    def test_f0_source_cache_never_opens_unselected_other_iq(self):
        from experiments.cric_dura_comparison.g_cache import CacheView
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old = root / 'old'
            (old / 'train').mkdir(parents=True)
            ids = np.asarray(['source-L'])
            np.save(old / 'train' / 'physical_ids.npy', ids)
            np.save(old / 'train' / 'clean.npy', np.zeros((1, 2, 256), np.float32))
            np.savez(root / 'selector.npz', ids=ids, kind=np.asarray([0]),
                     position=np.asarray([0]), is_L=np.asarray([True]))
            (root / 'source.json').write_text(json.dumps({'role_ids':{'L_s':['source-L'],'U_s':[]}}), encoding='utf-8')
            view = CacheView({'roles':'LU', 'selector':str(root/'selector.npz'),
                'source_contract':str(root/'source.json'), 'old_action':str(old),
                'old_coarse':str(root/'old-coarse'), 'new_cache':str(root/'never-open')})
            self.assertTrue(view.ready())
            self.assertEqual(len(view), 1)
            view.clean[0]._mmap.close()


if __name__ == '__main__':
    unittest.main()
