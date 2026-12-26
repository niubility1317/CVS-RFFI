import numpy as np
import pytest

from experiments.osr import support_transfer as m


def test_unpaired_dictionary_changes_only_transfer():
    rng = np.random.default_rng(39)
    bank = rng.normal(size=(6, 5, 57, 320)).astype('f')
    q = rng.normal(size=(7, 57, 320)).astype('f')
    original = m.evidence(q, bank)[0]
    # Swap only complex long fields across the five supports, leaving marginals intact.
    alt = bank.copy()
    for start in (24, 72):
        alt[:, :, -2:, start:start+24] = bank[:, ::-1, -2:, start:start+24]
    wrong = m.evidence(q, alt)[0]
    np.testing.assert_allclose(original[..., :12], wrong[..., :12], atol=1e-10)
    assert np.abs(original[..., 12:]-wrong[..., 12:]).mean() > .01
    np.testing.assert_allclose(m.evidence(q[:1], bank[:, ::-1])[0], original[:1], atol=1e-10)


def test_phase_repetition_and_degenerate_subspaces():
    rng = np.random.default_rng(39)
    q = rng.normal(size=(4, 20))+1j*rng.normal(size=(4, 20))
    a = rng.normal(size=(6, 5, 20))+1j*rng.normal(size=(6, 5, 20))
    b = rng.normal(size=(6, 5, 24))+1j*rng.normal(size=(6, 5, 24))
    target = b[0, :4]
    def errors(a, b):
        return m.compare(target, b, m.weights(q, a))
    phase = np.exp(1j*rng.normal(size=(6, 5, 1)))
    ref = errors(a, b)
    np.testing.assert_allclose(errors(a*phase, b*phase), ref, atol=1e-9)
    np.testing.assert_allclose(errors(np.tile(a, (1, 2, 1)), np.tile(b, (1, 2, 1))), ref, atol=1e-9)
    assert np.isfinite(errors(np.repeat(a[:, :1], 4, axis=1), b[:, :4])).all()
    with pytest.raises(ValueError):
        m.weights(q, np.zeros_like(a))


def test_shared_weights_recognize_consistent_fields():
    x = np.eye(5, 20, dtype=complex)
    y = np.eye(5, 24, dtype=complex)
    z = np.stack((y, np.roll(y, 1, axis=0)))
    coeff = m.weights(x, np.stack((x, x)))
    gap = m.compare(y, z, coeff)
    assert (gap[:, 0, 0] < gap[:, 1, 0]).all()
    assert (gap[:, 0, 1] < gap[:, 1, 1]).all()
    # Identical spans for both identities. Separate reconstruction fails to separate.
    both = m.compare(y, z, m.weights(y, z))
    np.testing.assert_allclose(both[:, 0], both[:, 1])


def test_same_feature_space_cannot_extend_another_matcher():
    rng = np.random.default_rng(39)
    x = rng.normal(size=(6, 5, m.DEPTH, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*1e-6)
    for first, second in ((m, m.crossfield), (m.crossfield, m)):
        initial = first.Membership.register(range(6), range(30), x, params=params, space=m.SPACE)
        with pytest.raises(ValueError, match='Mismatched enrollment'):
            second.Membership.register([6, 7], range(30, 40), x[:2], initial, space=m.SPACE)
