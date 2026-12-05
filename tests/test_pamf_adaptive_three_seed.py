import unittest
import inspect

from experiments.pamf_advisor_supplements import adaptive_three_seed as run


class AdaptiveThreeSeedProtocolTest(unittest.TestCase):
    def test_only_distinct_adaptive_profiles_need_new_training(self):
        rows = run.rows()
        self.assertEqual(len(rows), 18)
        self.assertEqual(len({r['setting'] for r in rows}), 9)
        for setting in {r['setting'] for r in rows}:
            self.assertEqual({r['model_seed'] for r in rows if r['setting'] == setting},
                             {2026092702, 2026092703})
        self.assertTrue(all(not r['reuse'] for r in rows))

    def test_existing_adaptive_models_are_included_for_weak_views(self):
        self.assertEqual(len(run.existing_rows()), 9)
        self.assertTrue(all(r['model_seed'] == 2026092701 for r in run.existing_rows()))

    def test_original_adaptive_hook_contract_is_available(self):
        from experiments.pamf_paper_completion.model import installed
        self.assertTrue({'objective_factory', 'validate'} <= set(inspect.signature(installed).parameters))

    def test_adaptive_positive_distribution_and_partner_contract(self):
        import torch
        from experiments.cric_dura_comparison.f_model import contrast
        from experiments.pamf_ssl_research.u_mixstyle_objective import partner_eligibility
        labels = torch.tensor([0, 0, 0, 1, 1, 1])
        receivers = torch.tensor([1, 2, 3, 1, 2, 3])
        eligible = partner_eligibility(labels, torch.ones(6, dtype=torch.bool), receivers)
        target = eligible.float() / eligible.sum(1, keepdim=True)
        features = {'fusion': torch.arange(48, dtype=torch.float32).reshape(6, 8)}
        normal, _ = contrast(features, labels, receivers)
        balanced, _ = contrast(features, labels, receivers, positive_distribution=target)
        torch.testing.assert_close(normal, balanced)
        with self.assertRaises(ValueError):
            contrast(features, labels, receivers, positive_distribution=target[:2])

    def test_adaptive_custom_gradient_groups_are_supported(self):
        import torch
        from experiments.pamf_ssl_research.u_gradprotect_objective import protected_loss
        a, b = torch.nn.Parameter(torch.tensor([1.])), torch.nn.Parameter(torch.tensor([2.]))
        named = [('a', a), ('b', b)]
        loss, details, _ = protected_loss(a.square().sum() + b.square().sum(), a.sum() - b.sum(), named,
                                          group_fn=lambda name: name, groups=('a', 'b'))
        loss.backward()
        self.assertEqual(set(details), {'a', 'b'})
        self.assertTrue(torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all())


if __name__ == '__main__':
    unittest.main()
