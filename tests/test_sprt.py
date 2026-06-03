import pytest

from core.sprt import SPRT


def test_sprt_promotes_when_likelihood_crosses_upper_boundary():
    sprt = SPRT(theta=0.80, delta=0.10, alpha=0.05, beta=0.05)
    result = sprt.decide_stream([1] * 100)

    assert result.decision == "promote"
    assert result.n_used < 100
    assert result.correct == result.n_used
    assert result.llr >= sprt.A
    assert result.method == "sprt"


def test_sprt_holds_when_likelihood_crosses_lower_boundary():
    sprt = SPRT(theta=0.80, delta=0.10, alpha=0.05, beta=0.05)
    result = sprt.decide_stream([0] * 100)

    assert result.decision == "hold"
    assert result.n_used < 100
    assert result.correct == 0
    assert result.llr <= sprt.B


def test_sprt_abstains_when_stream_does_not_cross_boundary():
    sprt = SPRT(theta=0.50, delta=0.02, alpha=0.05, beta=0.05)
    result = sprt.decide_stream([1, 0] * 5)

    assert result.decision == "abstain"
    assert result.n_used == 10
    assert result.correct == 5


def test_sprt_respects_max_n():
    sprt = SPRT(theta=0.80, delta=0.10, alpha=0.05, beta=0.05)
    result = sprt.decide_stream([1] * 100, max_n=3)

    assert result.decision == "abstain"
    assert result.n_used == 3
    assert result.correct == 3


def test_sprt_clips_hypotheses_near_unit_interval_boundaries():
    low = SPRT(theta=0.01, delta=0.02)
    high = SPRT(theta=0.99, delta=0.02)

    assert low.p0 == pytest.approx(1e-6)
    assert low.p1 == pytest.approx(0.03)
    assert high.p0 == pytest.approx(0.97)
    assert high.p1 == pytest.approx(1 - 1e-6)


def test_sprt_rejects_invalid_hypothesis_ordering():
    with pytest.raises(ValueError, match="Require p1 > p0"):
        SPRT(theta=1.0, delta=0.0)
