import unittest
import tempfile
from pathlib import Path

from experiments.pamf_advisor_supplements import contract_dura_completion as run


class ContractDuraTest(unittest.TestCase):
    def test_one_restorer_for_each_of_24_settings(self):
        settings = run.settings()
        self.assertEqual(len(settings), 24)
        self.assertEqual(len({r['setting'] for r in settings}), 24)
        self.assertEqual(run.G_SEED, 2026092701)

    def test_selector_contains_only_allowed_source_roles(self):
        contract = {'counts': {'L_s': 2, 'U_s': 2, 'V': 1},
                    'role_ids': {'L_s': ['a', 'd'], 'U_s': ['b', 'c'], 'V': ['z']}}
        result = run.selector(contract, ['a', 'b', 'z'], ['c', 'd', 'other'])
        self.assertEqual(result['ids'].tolist(), ['a', 'b', 'c', 'd'])
        self.assertEqual(result['kind'].tolist(), [0, 0, 1, 1])
        self.assertEqual(result['position'].tolist(), [0, 1, 0, 1])
        self.assertEqual(result['is_L'].tolist(), [True, False, False, True])

    def test_selector_rejects_missing_source_data(self):
        contract = {'counts': {'L_s': 1, 'U_s': 1, 'V': 0},
                    'role_ids': {'L_s': ['a'], 'U_s': ['b'], 'V': []}}
        with self.assertRaises(ValueError):
            run.selector(contract, ['a'], [])

    def test_frozen_g_equivalence_requires_same_physical_roles(self):
        a = {'classes': [1, 2], 'source_rxs': [1], 'source_days': [1],
             'counts': {'L_s': 2, 'U_s': 1, 'V': 0},
             'role_ids': {'L_s': ['a', 'b'], 'U_s': ['c'], 'V': []}}
        b = dict(a, role_ids={'L_s': ['b', 'a'], 'U_s': ['c'], 'V': []})
        self.assertTrue(run.same_roles(a, b))
        b['role_ids']['U_s'] = ['x']
        self.assertFalse(run.same_roles(a, b))

    def test_held_date_may_be_absent_from_one_test_population(self):
        self.assertEqual(run.select_scored([], {'endpoint': 1}, 'cross_both', 'raw', ['D0', 'D1']), [])
        with self.assertRaises(ValueError):
            run.select_scored([], {'endpoint': None}, 'cross_both', 'raw', ['D0', 'D1'])

    def test_new_core_source_and_prediction_are_used_when_complete(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            current=root/'core-run'
            parent=root/'previous-run'
            older=root/'older-run'
            row='budget6300-ssl-s2026092702'
            for folder in (current/'F'/row/'source', current/'readouts'/row/'predictions'):
                folder.mkdir(parents=True)
                (folder/'complete.json').write_text('{}',encoding='utf-8')
            config=dict(row_id=row,model_seed=2026092702,current_root=str(current),
                        parent_root=str(parent),previous_root=str(older),original_root=str(root/'original'))
            pred,source,owner=run.ready_predict(config)
            self.assertEqual(pred,current/'readouts'/row/'predictions')
            self.assertEqual(source,current/'F'/row/'source')
            self.assertEqual(owner,'core-run')

    def test_narrow_scope_retains_only_budget_core(self):
        from experiments.pamf_advisor_supplements import core_f_completion, core_dura_completion
        rows=core_f_completion.rows()
        self.assertEqual(len(rows),4)
        self.assertEqual({(r['setting'],r['method'],r['model_seed']) for r in rows},
                         {('budget6300',m,s) for m in ('ssl','star_b') for s in (2026092702,2026092703)})
        self.assertEqual({r['setting'] for r in core_dura_completion.settings()},
                         {'budget630','budget3150','budget6300'})

    def test_missing_parent_state_waits_without_failing(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(run.parent_status(Path(tmp)/'missing.json'))


if __name__ == '__main__':
    unittest.main()
