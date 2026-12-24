"""Forecast calibration for the live season (see docs/live_review_r14_r19.md).

PriceBlend
    E[FP | plays] = a + b * model + c * price, fitted on this season's earlier rounds using
    out-of-sample model predictions (walk-forward, one model per block of rounds, as in the
    backtest). The app's price carries information the model lacks: in 2026-27 the optimizer's
    picks, which are the players the model rates above their price, under-delivered by about
    2 points each until the price was used.

minutes_reliability
    Haircut by minutes trend, r = last-3-games minutes / last-10 average: factor 1.0 at
    r >= 1.10 (rising), about 0.93 at r = 1.0 (steady), 0.75 at r <= 0.75 (falling), linear in
    between. In the 2023-2026 backtest, picked bench players delivered 77% of their forecast
    with r in 0.75-0.9, 94% with r in 0.9-1.1 and 106% above 1.1 (starters: 83%, 99%, 111%).
    The ramp reproduces the bench averages.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from elfantasy.models.player_points import PlayerPointsModel

MIN_ROWS = 600          # player-games needed before the blend is trusted (about 3 rounds)
MIN_MODEL_COEF = 0.2    # below this the fit is degenerate: keep the raw model
BLOCK = 5               # rounds per walk-forward block (same as the backtest)

RELIABILITY_FLOOR = 0.75
RELIABILITY_RAMP = (0.75, 1.10)   # min_l3 / min_l10 at or below 0.75 -> floor; at or above 1.10 -> 1.0
MIN_L10_FLOOR = 5.0               # avoids huge ratios for players with almost no minutes


@dataclass(frozen=True)
class PriceBlend:
    coef: tuple[float, float, float] | None   # (a, b, c); None = not enough data, use the model
    n: int = 0
    rounds: tuple[int, int] | None = None

    @classmethod
    def fit(cls, rows: pd.DataFrame, model_col: str = "pred_model", price_col: str = "price",
            y_col: str = "y_fantasy_pts", min_rows: int = MIN_ROWS) -> "PriceBlend":
        """`rows`: games the player played, with an out-of-sample model prediction and the price."""
        r = rows.dropna(subset=[model_col, price_col, y_col])
        rounds = (int(r["round"].min()), int(r["round"].max())) if "round" in r and len(r) else None
        if len(r) < min_rows:
            return cls(None, len(r), rounds)
        y = r[y_col].to_numpy(float)
        m = r[model_col].to_numpy(float)
        p = r[price_col].to_numpy(float)
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(r)), m, p]), y, rcond=None)
        if coef[2] < 0:   # price adds nothing: calibrate on the model alone
            ab, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(r)), m]), y, rcond=None)
            coef = np.array([ab[0], ab[1], 0.0])
        if coef[1] < MIN_MODEL_COEF:
            return cls(None, len(r), rounds)
        return cls(tuple(float(x) for x in coef), len(r), rounds)

    @property
    def active(self) -> bool:
        return self.coef is not None

    def predict(self, model, price) -> np.ndarray:
        model = np.asarray(model, dtype=float)
        if not self.active:
            return model
        a, b, c = self.coef
        price = np.asarray(price, dtype=float)
        out = np.where(np.isnan(price), model, a + b * model + c * np.nan_to_num(price))
        return np.clip(out, 0.0, None)

    def describe(self) -> str:
        span = f"rounds {self.rounds[0]}-{self.rounds[1]}" if self.rounds else "no rounds"
        if not self.active:
            return f"price blend off: {self.n} player-games ({span}), need {MIN_ROWS}"
        a, b, c = self.coef
        return (f"points if he plays = {a:+.2f} + {b:.2f} x model + {c:.2f} x price "
                f"(fitted on {self.n} player-games, {span})")


def in_season_predictions(train: pd.DataFrame, rows: pd.DataFrame, season: int, upto_round: int,
                          block: int = BLOCK,
                          model_factory: Callable[[], PlayerPointsModel] = PlayerPointsModel) -> pd.Series:
    """Out-of-sample predictions for `rows` of `season` with round < `upto_round`: one model per
    block of `block` rounds, trained on all seasons before plus this season's regular-season
    rounds before the block. `rows` needs the model's features plus season and round."""
    rows = rows[(rows["season"] == season) & (rows["round"] < upto_round)]
    out = pd.Series(np.nan, index=rows.index, dtype=float)
    if rows.empty:
        return out
    start = int(rows["round"].min())
    for b in range(start, upto_round, block):
        m = (rows["round"] >= b) & (rows["round"] < b + block)
        if not m.any():
            continue
        tr = train[(train["season"] < season)
                   | ((train["season"] == season) & (train["phase"] == "RS") & (train["round"] < b))]
        out[m] = model_factory().fit(tr).predict(rows[m])
    return out


def minutes_reliability(min_l3, min_l10) -> np.ndarray:
    """1.0 for rising minutes (r >= 1.10), about 0.93 for steady ones, down to RELIABILITY_FLOOR.
    Missing history -> 1.0 (availability already handles players without games)."""
    r = np.asarray(min_l3, dtype=float) / np.clip(np.asarray(min_l10, dtype=float), MIN_L10_FLOOR, None)
    lo, hi = RELIABILITY_RAMP
    f = RELIABILITY_FLOOR + (1.0 - RELIABILITY_FLOOR) * (r - lo) / (hi - lo)
    f = np.clip(f, RELIABILITY_FLOOR, 1.0)
    return np.where(np.isnan(f), 1.0, f)
