import pytest
from scipy import stats

from core.fixed_binomial import FixedBudgetBinomial


def test_fixed_binomial_promotes_when_exact_one_sided_pvalue_is_below_alpha():
    test = FixedBudgetBinomial(theta=0.80, alpha=0.05)
    result = test.decide(k=95, n=100)

    assert result.decision == "promote"
    assert result.n_used == 100
    assert result.correct == 95
    assert result.pvalue == pytest.approx(stats.binom.sf(94, 100, 0.80))
    assert result.pvalue < 0.05
    assert result.method == "fixed-binomial"


def test_fixed_binomial_holds_when_pvalue_is_not_below_alpha():
    test = FixedBudgetBinomial(theta=0.80, alpha=0.05)
    result = test.decide(k=85, n=100)

    assert result.decision == "hold"
    assert result.pvalue == pytest.approx(stats.binom.sf(84, 100, 0.80))
    assert result.pvalue >= 0.05


def test_fixed_binomial_uses_strict_alpha_boundary():
    test = FixedBudgetBinomial(theta=0.5, alpha=0.5)
    result = test.decide(k=1, n=1)

    assert result.pvalue == 0.5
    assert result.decision == "hold"


def test_fixed_binomial_decide_stream_uses_requested_prefix():
    test = FixedBudgetBinomial(theta=0.5, alpha=0.2)
    result = test.decide_stream([1, 1, 0, 0, 0], n=3)

    assert result.n_used == 3
    assert result.correct == 2
    assert result.pvalue == pytest.approx(stats.binom.sf(1, 3, 0.5))


def test_fixed_binomial_decide_stream_caps_n_at_available_examples():
    test = FixedBudgetBinomial(theta=0.5, alpha=0.05)
    result = test.decide_stream([1, 0, 1], n=10)

    assert result.n_used == 3
    assert result.correct == 2
