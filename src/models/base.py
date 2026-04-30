from abc import ABC, abstractmethod

import pandas as pd


class BaseForecaster(ABC):
    name: str = "base"

    @abstractmethod
    def fit(self, train: pd.DataFrame) -> None: ...

    @abstractmethod
    def predict(self, horizon_dates: pd.DatetimeIndex) -> pd.DataFrame:
        """Return DataFrame with columns: date, yhat, yhat_lower, yhat_upper."""
        ...
