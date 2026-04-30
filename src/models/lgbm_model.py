"""LightGBM demand forecaster with recursive multi-step prediction."""
import logging
from typing import List, Optional

import numpy as np
import pandas as pd

from ..data.features import LGBM_FEATURE_COLS, add_calendar_features, encode_abc_xyz
from .base import BaseForecaster

logger = logging.getLogger(__name__)


class LGBMForecaster(BaseForecaster):
    name = "lgbm"

    def __init__(
        self,
        upc: str,
        cedis: str,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
        num_leaves: int = 31,
    ) -> None:
        self.upc = upc
        self.cedis = cedis
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.num_leaves = num_leaves
        self._model = None
        self._feats: List[str] = []
        self._tail: Optional[pd.DataFrame] = None   # last 56 days kept for rolling/lag context
        self._residual_std: float = 0.0

    def _available_feats(self, df: pd.DataFrame) -> List[str]:
        return [c for c in LGBM_FEATURE_COLS if c in df.columns]

    def fit(self, train: pd.DataFrame) -> None:
        import lightgbm as lgb

        self._feats = self._available_feats(train)
        X = train[self._feats].copy()
        y = train["sell_out_pzs"].values
        mask = X.notna().all(axis=1)
        X, y = X[mask], y[mask]

        self._model = lgb.LGBMRegressor(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            objective="tweedie",
            tweedie_variance_power=1.5,
            n_jobs=-1,
            random_state=42,
            verbose=-1,
        )
        self._model.fit(X, y)

        # Keep last 56 rows for lag/rolling context during prediction
        self._tail = train.tail(56).copy()
        y_pred_in = self._model.predict(X)
        self._residual_std = float(np.std(y - y_pred_in)) if len(y) > 1 else float(y.std())

    def predict(self, horizon_dates: pd.DatetimeIndex) -> pd.DataFrame:
        tail = self._tail.copy()
        results = []

        for future_date in horizon_dates:
            # Build a single future row with catalog pass-through fields
            row = {
                "date": future_date,
                "upc": self.upc,
                "cedis": self.cedis,
                "sell_out_pzs": 0.0,
                "promo_flag": 0,
                "final_price": float(tail["final_price"].iloc[-1]),
            }
            for col in ["abc_class", "xyz_class", "abc_enc", "xyz_enc"]:
                if col in tail.columns:
                    row[col] = tail[col].iloc[-1]

            combined = pd.concat(
                [tail, pd.DataFrame([row])], ignore_index=True
            )
            combined = add_calendar_features(combined)
            combined = encode_abc_xyz(combined)

            # Recompute lag features from expanded tail
            for lag in [7, 14, 28]:
                combined[f"lag_{lag}"] = combined["sell_out_pzs"].shift(lag)

            combined["roll_7_mean"] = combined["sell_out_pzs"].shift(1).rolling(7, min_periods=1).mean()
            combined["roll_28_mean"] = combined["sell_out_pzs"].shift(1).rolling(28, min_periods=7).mean()
            combined["roll_7_std"] = combined["sell_out_pzs"].shift(1).rolling(7, min_periods=2).std().fillna(0)
            combined["roll_28_std"] = combined["sell_out_pzs"].shift(1).rolling(28, min_periods=7).std().fillna(0)

            last_row = combined.tail(1)
            available = [c for c in self._feats if c in last_row.columns]
            X_pred = last_row[available].fillna(0)

            yhat = float(max(0.0, self._model.predict(X_pred)[0]))
            std = self._residual_std
            results.append(
                {
                    "date": future_date,
                    "yhat": yhat,
                    "yhat_lower": max(0.0, yhat - 1.28 * std),
                    "yhat_upper": yhat + 1.28 * std,
                }
            )

            # Feed prediction back as actual for next step's lags
            row["sell_out_pzs"] = yhat
            combined.iloc[-1, combined.columns.get_loc("sell_out_pzs")] = yhat
            tail = combined.tail(56).copy()

        return pd.DataFrame(results)
