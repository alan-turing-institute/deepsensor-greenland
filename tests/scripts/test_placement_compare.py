import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection

import ds_greenland.scripts.placement_compare as pc

SUFFIX = "10-iter_sseasonal_e50_sr9"


def _write_curves(folder, acq_fn, seed, weights="weights-ep95", start=1.0):
    """Write a 3-step metric-curve CSV as placement_eval.py names it."""
    name = f"NewPlace_{acq_fn}_seed{seed}_{SUFFIX}_{weights}_metrics.csv"
    pd.DataFrame(
        {
            "rmse": [start, start - 0.1, start - 0.2],
            "mae": [0.5, 0.4, 0.3],
            "avgstd": [0.2, 0.2, 0.2],
            "nll": [0.3, 0.2, 0.1],
        }
    ).to_csv(folder / name)
    return str(folder / name)


@pytest.fixture
def metric_dir(tmp_path):
    for seed, start in ((42, 1.0), (43, 1.2)):
        _write_curves(tmp_path, "Random", seed, start=start)
    _write_curves(tmp_path, "OracleRMSE", 42)
    _write_curves(tmp_path, "ContextDist", 42)
    return tmp_path


class TestFindMetricFiles:
    def test_finds_every_curve(self, metric_dir):
        assert len(pc.find_metric_files(str(metric_dir))) == 4

    def test_mixed_checkpoints_need_a_weights_filter(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, weights="weights-ep74")

        with pytest.raises(ValueError, match="weights-ep74"):
            pc.find_metric_files(str(metric_dir))
        files = pc.find_metric_files(str(metric_dir), weights="weights-ep74")
        assert len(files) == 1

    def test_no_curves_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            pc.find_metric_files(str(tmp_path))


class TestLoadMetricCurves:
    def test_one_row_per_file_and_step_with_run_fields(self, metric_dir):
        curves = pc.load_metric_curves(pc.find_metric_files(str(metric_dir)))

        assert len(curves) == 4 * 3
        assert list(curves["n_added"].unique()) == [0, 1, 2]
        random = curves[curves["acq_fn"] == "Random"]
        assert sorted(random["seed"].unique()) == [42, 43]
        assert set(random["method_type"]) == {"heuristic"}
        assert curves.loc[curves["acq_fn"] == "OracleRMSE", "oracle"].all()


class TestFindPlacementMaps:
    def test_one_existing_map_per_method(self, metric_dir, caplog):
        curves = pc.load_metric_curves(pc.find_metric_files(str(metric_dir)))
        figures = metric_dir / "placement" / "figures"
        figures.mkdir(parents=True)
        for name in ("Random_seed42", "Random_seed43", "ContextDist_seed42"):
            (figures / f"newplacements_{name}_{SUFFIX}_weights-ep95.jpg").touch()

        maps = pc.find_placement_maps(curves, str(metric_dir / "placement"))

        # Random: its first seed's map only; OracleRMSE: no map, so a warning.
        assert {k: v.split("/")[-1] for k, v in maps.items()} == {
            "ContextDist": f"newplacements_ContextDist_seed42_{SUFFIX}_weights-ep95.jpg",
            "Random": f"newplacements_Random_seed42_{SUFFIX}_weights-ep95.jpg",
        }
        assert "No placement map for OracleRMSE" in caplog.text


class TestComparisonPlot:
    @pytest.fixture
    def fig(self, metric_dir):
        curves = pc.load_metric_curves(pc.find_metric_files(str(metric_dir)))
        fig = pc.comparison_plot(curves, ["rmse", "mae", "nll"])
        yield fig
        plt.close(fig)

    def test_one_panel_per_metric_and_one_line_per_method(self, fig):
        panels = fig.axes
        assert [ax.get_ylabel() for ax in panels] == ["RMSE", "MAE", "NLL"]
        assert all(len(ax.lines) == 3 for ax in panels)

    def test_legend_in_style_order_with_method_type(self, fig):
        (legend,) = fig.legends
        assert [t.get_text() for t in legend.get_texts()] == [
            "Random (heuristic)",
            "Context Distance (heuristic)",
            "Oracle RMSE (model-based)",
        ]

    def test_seeds_are_averaged_with_a_min_max_band(self, fig):
        rmse = fig.axes[0]
        random_line = next(
            line for line in rmse.lines if line.get_label() == "Random (heuristic)"
        )
        assert list(random_line.get_ydata()) == pytest.approx([1.1, 1.0, 0.9])
        # Only Random has several seeds, so only it gets a band.
        assert len([c for c in rmse.collections if isinstance(c, PolyCollection)]) == 1

    def test_unknown_oracle_is_dashed_under_its_own_name(self, tmp_path):
        _write_curves(tmp_path, "OracleMAE", 42)
        curves = pc.load_metric_curves(pc.find_metric_files(str(tmp_path)))

        fig = pc.comparison_plot(curves, ["rmse"])

        (line,) = fig.axes[0].lines
        assert line.get_label() == "OracleMAE (model-based)"
        assert line.get_linestyle() == "--"
        plt.close(fig)
