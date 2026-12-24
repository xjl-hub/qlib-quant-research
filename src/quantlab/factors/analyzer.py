"""Adapt QuantLab research panels to Qlib's native signal evaluation functions."""

import pandas as pd

from . import metrics


def _panel(data, name):
    if isinstance(data, pd.Series):
        data = data.to_frame(name if data.name is None else data.name)
    if not isinstance(data, pd.DataFrame) or list(data.index.names) != ["datetime", "instrument"]:
        raise ValueError(f"{name}: expected (datetime, instrument) index")
    if data.empty or not data.index.is_unique or not data.columns.is_unique or data.columns.nlevels != 1:
        raise ValueError(f"{name}: expected nonempty data, unique keys and flat columns")
    return data


class FactorAnalyzer:
    """Select a signal and raw horizon without filling labels or flipping signs."""

    def __init__(self, factors, returns):
        self.factors = _panel(factors, "score")
        self.returns = _panel(returns, "label")
        if not self.factors.index.isin(self.returns.index).any():
            raise ValueError("Features and returns have no common keys")

    @classmethod
    def from_handler(cls, handler, data_key="infer"):
        """Use the selected feature view and always fetch unprocessed returns."""
        if handler.drop_raw:
            raise ValueError("Raw labels unavailable: provide factors and returns directly")
        columns = handler.get_cols(col_set=handler.CS_RAW, data_key=handler.DK_R)
        if not any(col[0] == "label" for col in columns):
            raise ValueError("Provide labels to FactorDataHandler")
        return cls(
            handler.fetch(col_set="feature", data_key=data_key), handler.fetch(col_set="label", data_key=handler.DK_R)
        )

    def pred_label(self, factor, label):
        """Align one return series to all rows of the selected factor."""
        score = self.factors[factor]
        return pd.DataFrame({"score": score, "label": self.returns[label].reindex(score.index)})

    def ic(self, factor, label):
        df = self.pred_label(factor, label)
        ic, rank = metrics.calc_ic(df.score, df.label)
        return pd.DataFrame({"ic": ic, "rank_ic": rank})

    def all_ic(self, label, n_jobs=1):
        """Return Qlib's nested mapping: factor -> ic / ric -> Series."""
        return metrics.calc_all_ic(
            dict(self.factors.items()), self.returns[label].reindex(self.factors.index), n_jobs=n_jobs
        )

    def long_short_returns(self, factor, label, quantile=0.2, dropna=False):
        """Qlib half-spread and cross-sectional mean, by signal date."""
        df = self.pred_label(factor, label)
        spread, average = metrics.calc_long_short_return(df.score, df.label, quantile=quantile, dropna=dropna)
        return pd.DataFrame({"long_short": spread, "universe_mean": average})

    def precision(self, factor, label, quantile=0.2, dropna=True, is_alpha=False):
        df = self.pred_label(factor, label)
        long, short = metrics.calc_long_short_prec(
            df.score, df.label, quantile=quantile, is_alpha=is_alpha, dropna=dropna
        )
        return pd.DataFrame({"long_precision": long, "short_precision": short})

    def autocorr(self, factor, lag=1):
        return metrics.pred_autocorr(self.factors[factor], lag=lag)

    def all_autocorr(self, lag=1, n_jobs=1):
        return metrics.pred_autocorr_all(dict(self.factors.items()), lag=lag, n_jobs=n_jobs)

    # TODO: coverage、describe、ic_summary、rolling_ic、periodic_ic、ic_decay
    # TODO: group_returns、turnover、industry_exposure、style_exposure
    # TODO: correlation、summary、compare 和候选因子筛选
