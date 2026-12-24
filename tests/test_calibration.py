import numpy as np
import pandas as pd
import pytest

from elfantasy.models.calibration import (
    MIN_ROWS,
    RELIABILITY_FLOOR,
    PriceBlend,
    in_season_predictions,
    minutes_reliability,
)


def _rows(n=2000, a=1.0, b=0.7, c=0.3, seed=0):
    rng = np.random.default_rng(seed)
    model = rng.uniform(0, 25, n)
    price = rng.uniform(4, 20, n)
    y = a + b * model + c * price + rng.normal(0, 1.0, n)
    return pd.DataFrame({"pred_model": model, "price": price, "y_fantasy_pts": y,
                         "round": rng.integers(1, 15, n)})


def test_blend_recovers_coefficients():
    bl = PriceBlend.fit(_rows())
    assert bl.active
    a, b, c = bl.coef
    assert a == pytest.approx(1.0, abs=0.15) and b == pytest.approx(0.7, abs=0.02) and c == pytest.approx(0.3, abs=0.02)
    assert bl.rounds == (1, 14)
    assert "x price" in bl.describe()


def test_blend_needs_enough_rows_and_falls_back_to_model():
    bl = PriceBlend.fit(_rows(n=MIN_ROWS - 1))
    assert not bl.active
    model = np.array([3.0, 12.0])
    assert np.allclose(bl.predict(model, [10.0, 10.0]), model)
    assert "off" in bl.describe()


def test_negative_price_coefficient_is_dropped():
    bl = PriceBlend.fit(_rows(c=-0.3))
    assert bl.active and bl.coef[2] == 0.0


def test_degenerate_model_coefficient_disables_blend():
    r = _rows()
    r["y_fantasy_pts"] = 0.4 * r["price"] + np.random.default_rng(1).normal(0, 1, len(r))   # model useless
    assert not PriceBlend.fit(r).active


def test_predict_handles_missing_price_and_clips_at_zero():
    bl = PriceBlend((-5.0, 1.0, 0.1), n=1000)
    out = bl.predict([2.0, 10.0, 10.0], [10.0, np.nan, 20.0])
    assert out[0] == 0.0                     # -5 + 2 + 1 = -2 -> clipped
    assert out[1] == 10.0                    # no price: raw model
    assert out[2] == pytest.approx(7.0)


def test_minutes_reliability_ramp():
    f = minutes_reliability([10, 16, 20, 22, 30, np.nan, 2], [20, 20, 20, 20, 20, 20, 1])
    assert f[0] == RELIABILITY_FLOOR                       # minutes halved
    assert RELIABILITY_FLOOR < f[1] < f[2] < 1.0           # 0.8 and 1.0 of the 10-game average
    assert f[2] == pytest.approx(0.75 + 0.25 * 0.25 / 0.35)
    assert f[3] == 1.0 and f[4] == 1.0                     # rising minutes: no bonus, no cut
    assert f[5] == 1.0                                     # no history
    assert f[6] == pytest.approx(RELIABILITY_FLOOR)        # 2 / max(1, 5) = 0.4


class _MaxRoundModel:
    """Fake model: predicts the latest in-season round it was trained on (0 if none)."""
    season = 2026

    def fit(self, tr):
        cur = tr[tr["season"] == self.season]
        self.v = float(cur["round"].max()) if len(cur) else 0.0
        return self

    def predict(self, X):
        return np.full(len(X), self.v)


def test_in_season_predictions_are_out_of_sample():
    train = pd.DataFrame({"season": [2025] * 5 + [2026] * 19, "phase": "RS",
                          "round": list(range(1, 6)) + list(range(1, 20))})
    rows = pd.DataFrame({"season": 2026, "round": list(range(1, 20)) + [20]})
    pred = in_season_predictions(train, rows, 2026, upto_round=20, block=5, model_factory=_MaxRoundModel)
    assert len(pred) == 19                                  # round 20 is not before upto_round
    blocks = rows.loc[pred.index, "round"]
    # every prediction comes from a model trained only on rounds before its block
    assert (pred < blocks).all()
    assert pred[blocks == 1].eq(0).all() and pred[blocks == 7].eq(5).all() and pred[blocks == 19].eq(15).all()
