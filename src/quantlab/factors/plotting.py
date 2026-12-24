"""Qlib native Plotly figures. Install the reports extra before importing."""

from qlib.contrib.report.analysis_model import model_performance_graph
from qlib.contrib.report.analysis_position import score_ic_graph

__all__ = ["score_ic_graph", "model_performance_graph"]

# TODO: plot_factor_distribution、plot_factor_coverage
# TODO: plot_cumulative_ic、plot_rolling_ic、plot_ic_heatmap、plot_ic_decay
# TODO: plot_group_nav、plot_style_exposure、plot_industry_exposure、plot_factor_correlation
