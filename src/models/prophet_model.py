"""Prophet-based demand forecaster with Mexican holidays and promo regressors."""
import logging
from typing import Optional

import pandas as pd

from .base import BaseForecaster

logger = logging.getLogger(__name__)


class ProphetForecaster(BaseForecaster):
    name = "prophet"

    def __init__(
        self,
        upc: str,
        cedis: str,
        seasonality_mode: str = "multiplicative",
        changepoint_prior_scale: float = 0.05,
        country_holidays: str = "MX",
        interval_width: float = 0.80,
    ) -> None:
        self.upc = upc
        self.cedis = cedis
        self.seasonality_mode = seasonality_mode
        self.changepoint_prior_scale = changepoint_prior_scale
        self.country_holidays = country_holidays
        self.interval_width = interval_width
        self._model = None
        self._last_price: Optional[float] = None

    def fit(self, train: pd.DataFrame) -> None:
        from prophet import Prophet  # lazy import keeps startup fast

        df = (
            train[["date", "sell_out_pzs", "promo_flag", "final_price"]]
            .rename(columns={"date": "ds", "sell_out_pzs": "y"})
            .copy()
        )
        df = df[df["y"] >= 0]
        df["final_price"] = df["final_price"].ffill().bfill().fillna(df["final_price"].median())
        self._last_price = float(df["final_price"].iloc[-1])

        m = Prophet(
            seasonality_mode=self.seasonality_mode,
            changepoint_prior_scale=self.changepoint_prior_scale,
            weekly_seasonality=True,
            yearly_seasonality=True,
            daily_seasonality=False,
            interval_width=self.interval_width,
        )
        m.add_country_holidays(country_name=self.country_holidays)
        m.add_regressor("promo_flag", standardize=False)
        m.add_regressor("final_price", standardize=True)
        m.fit(df)

        self._model = m

    def predict(
        self,
        horizon_dates: pd.DatetimeIndex,
        promo_schedule: Optional[pd.Series] = None,
    ) -> pd.DataFrame:
        future = pd.DataFrame({"ds": horizon_dates})
        future["promo_flag"] = 0
        if promo_schedule is not None:
            future["promo_flag"] = (
                future["ds"].map(promo_schedule).fillna(0).astype(int)
            )
        future["final_price"] = self._last_price

        raw = self._model.predict(future)
        return pd.DataFrame(
            {
                "date": raw["ds"].values,
                "yhat": raw["yhat"].clip(lower=0).values,
                "yhat_lower": raw["yhat_lower"].clip(lower=0).values,
                "yhat_upper": raw["yhat_upper"].clip(lower=0).values,
            }
        )
