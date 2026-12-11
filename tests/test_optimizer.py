import pandas as pd
import pytest

from marketiq.optimizer import optimize_budget


@pytest.fixture
def inputs():
    summary = pd.DataFrame({
        "campaign_name": ["good", "bad"],
        "spend": [100.0, 100.0],
        "revenue": [400.0, 100.0],     # good earns 4x, bad earns 1x
    })
    curves = pd.DataFrame({"campaign_name": ["good", "bad"], "b": [0.9, 0.9]})
    return summary, curves


def test_moves_budget_to_the_better_campaign(inputs):
    result = optimize_budget(*inputs)
    alloc = result.allocation.set_index("campaign_name")
    assert alloc.loc["good", "new_spend"] > 100.0
    assert alloc.loc["bad", "new_spend"] < 100.0
    assert result.uplift_pct > 0


def test_total_budget_is_unchanged(inputs):
    result = optimize_budget(*inputs)
    assert result.allocation["new_spend"].sum() == pytest.approx(result.total_budget)


def test_respects_bounds(inputs):
    result = optimize_budget(*inputs, min_factor=0.8, max_factor=1.2)
    alloc = result.allocation.set_index("campaign_name")
    assert alloc.loc["good", "new_spend"] == pytest.approx(120.0, rel=1e-4)
    assert alloc.loc["bad", "new_spend"] == pytest.approx(80.0, rel=1e-4)


def test_no_change_when_limits_are_one(inputs):
    result = optimize_budget(*inputs, min_factor=1.0, max_factor=1.0)
    assert result.uplift_pct == pytest.approx(0.0, abs=1e-6)


def test_invalid_factors_raise(inputs):
    with pytest.raises(ValueError):
        optimize_budget(*inputs, min_factor=1.2, max_factor=1.5)
    with pytest.raises(ValueError):
        optimize_budget(*inputs, min_factor=0.5, max_factor=0.9)
