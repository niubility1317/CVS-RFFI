import numpy as np
from tools import osr_identity_competition as audit


def test_fast_pair_credit_matches_exhaustive_ties_missing_names_and_unequal_counts(monkeypatch):
    g=np.random.default_rng(81)
    for count in (np.full(36,48),np.full(36,24),g.integers(0,8,36)):
        y=g.permutation(np.repeat(np.arange(36),count))
        for score in (g.normal(size=len(y)),g.integers(-3,4,len(y)).astype(float),np.ones(len(y))):
            for n in (6,11,16,26):
                monkeypatch.setattr(audit,"PAIRED_DRAWS",False)
                original=audit.panel_auc(y,n,score)
                monkeypatch.setattr(audit,"PAIRED_DRAWS",True)
                np.testing.assert_array_equal(original,audit.panel_auc(y,n,score))


def test_shared_draws_are_independent_between_sides_and_consistent_under_reversal(monkeypatch):
    monkeypatch.setattr(audit,"PAIRED_DRAWS",True)
    x,y=[audit.resampling_weights(6,j) for j in range(2)]
    assert not x.flags.writeable and x.shape==y.shape==(5000,6) and not np.array_equal(x,y)
    np.testing.assert_allclose(x.sum(1),1.,atol=1.e-12)
    diff=np.random.default_rng(19).normal(size=(6,6))
    a=audit.bootstrap(diff,None)
    b=audit.bootstrap(-diff,None)
    np.testing.assert_allclose([a["lo"],a["hi"]],[-b["hi"],-b["lo"]],atol=1.e-12)
    np.testing.assert_allclose([a["lo"],a["hi"]],np.quantile(((x@diff)*y).sum(1),[.025,.975]))
