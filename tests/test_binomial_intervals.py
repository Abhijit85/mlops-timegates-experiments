import math

from core.binomial_intervals import agresti_coull, clopper_pearson, wilson


def test_wilson_headline_sst2_calibration_example():
    iv = wilson(35, 36)
    assert iv.point == 35 / 36
    assert iv.n == 36
    assert iv.method == "wilson"
    assert iv.fmt() == "0.972 [0.858, 0.995]"


def test_clopper_pearson_headline_sst2_calibration_example():
    iv = clopper_pearson(35, 36)
    assert iv.point == 35 / 36
    assert iv.n == 36
    assert iv.method == "clopper-pearson"
    assert iv.fmt() == "0.972 [0.855, 0.999]"


def test_agresti_coull_headline_sst2_calibration_example():
    iv = agresti_coull(35, 36)
    assert iv.point == 35 / 36
    assert iv.n == 36
    assert iv.method == "agresti-coull"
    assert iv.fmt() == "0.972 [0.846, 1.000]"


def test_zero_trials_returns_uninformative_interval():
    for fn in (wilson, clopper_pearson, agresti_coull):
        iv = fn(0, 0)
        assert math.isnan(iv.point)
        assert iv.lo == 0.0
        assert iv.hi == 1.0
        assert iv.n == 0


def test_boundary_counts_are_clipped_to_unit_interval():
    assert wilson(0, 12).lo == 0.0
    assert wilson(12, 12).hi == 1.0
    assert clopper_pearson(0, 12).lo == 0.0
    assert clopper_pearson(12, 12).hi == 1.0
    assert agresti_coull(0, 12).lo == 0.0
    assert agresti_coull(12, 12).hi == 1.0
