"""Qlib's public evaluation functions, unchanged."""

from qlib.contrib.eva.alpha import (
    calc_all_ic,
    calc_ic,
    calc_long_short_prec,
    calc_long_short_return,
    pred_autocorr,
    pred_autocorr_all,
)

__all__ = [
    "calc_ic",
    "calc_all_ic",
    "calc_long_short_prec",
    "calc_long_short_return",
    "pred_autocorr",
    "pred_autocorr_all",
]

# TODO: 数据质量 calc_factor_coverage、calc_factor_stats
# TODO: 稳定性 summarize_ic、calc_rolling_ic、calc_periodic_ic、calc_ic_significance (HAC)
# TODO: 分层 assign_quantiles、calc_group_returns、calc_group_nav（非重叠）、calc_monotonicity
# TODO: 衰减与换手 calc_ic_decay、calc_group_turnover、calc_weight_turnover
# TODO: 风险 calc_industry_exposure、calc_style_correlation、calc_style_exposure
# TODO: 冗余 calc_factor_correlation、calc_ic_correlation、find_high_corr_pairs
