import numpy as np
import pandas as pd

import config as C
import features as F
import ingest
from evaluate import dm_test
from newsletter import validate

FACTS = {"forecasts": {"h3": {"point": 181.6, "low": 162.5, "high": 207.6}},
         "stress": {"probability_pct": 30.0}, "origin_month": "2022-06"}


def test_validator_passes_grounded_text():
    t = "1. Sales are forecast at 181.6 in 2022-09 [N1], a 3-month view with a 30% stress chance."
    assert validate(t, FACTS, [{"id": "N1"}]) == {"bad_numbers": [], "bad_citations": []}


def test_validator_flags_invented_numbers_and_citations():
    v = validate("Sales will hit 250.3 [N9].", FACTS, [{"id": "N1"}])
    assert "250.3" in v["bad_numbers"] and v["bad_citations"] == ["N9"]


def test_features_respect_release_lag():
    raw = ingest.make_synthetic(end="2012-12-01")
    X = F.build_features(raw)
    # at origin t the newest chip_sales value used must be that of month t-2 (target lag)
    t = 60
    assert np.isclose(X["chip_sales__lag1"].iloc[t],
                      np.log(raw[C.TARGET]).diff().iloc[t - C.TARGET_LAG - 1])


def test_features_do_not_use_future():
    raw = ingest.make_synthetic(end="2014-12-01")
    full = F.build_features(raw)
    cut = F.build_features(raw.iloc[:100])
    pd.testing.assert_frame_equal(full.iloc[:100], cut, check_exact=False, atol=1e-9)


def test_targets_and_stress_label():
    raw = ingest.make_synthetic(end="2014-12-01")
    Y = F.build_targets(raw)
    assert np.isclose(Y["y3"].iloc[10], np.log(raw[C.TARGET].iloc[13]))
    g = raw[C.GSCPI]
    i = 50
    assert Y["stress3"].iloc[i] == float((g.iloc[i + 1:i + 4] > C.STRESS_SD).all())


def test_dm_detects_better_model():
    rng = np.random.default_rng(0)
    e_bad, e_good = rng.normal(0, 1, 300), rng.normal(0, 0.5, 300)
    stat, p = dm_test(e_good, e_bad, 1)
    assert stat < 0 and p < 0.01
