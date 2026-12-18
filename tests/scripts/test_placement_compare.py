import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.collections import PolyCollection
from matplotlib.colors import same_color

import ds_greenland.scripts.placement_compare as pc

SUFFIX = "10-iter_sseasonal_e50_sr9"  # the default run parameters, bar checkpoint


def _write_curves(
    folder, acq_fn, seed, weights="weights-ep95", start=1.0, n_new=10, sr=9
):
    """Write a 3-step metric-curve CSV as placement_eval.py names it."""
    params = f"{n_new}-iter_sseasonal_e50_sr{sr}_{weights}"
    name = f"NewPlace_{acq_fn}_seed{seed}_{params}_metrics.csv"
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
    @pytest.mark.parametrize(
        ("split_by", "expected"),
        [
            ([], "10-iter_sseasonal_e50_sr9_weights-ep95"),
            (["search_resolution"], "10-iter_sseasonal_e50_weights-ep95"),
            (["n_new", "weights"], "sseasonal_e50_sr9"),
        ],
    )
    def test_shared_run_parameters_leave_out_split_by(
        self, tmp_path, split_by, expected
    ):
        path = _write_curves(tmp_path, "Random", 42)

        assert pc.shared_run_parameters(path, split_by) == expected

    def test_finds_every_curve(self, metric_dir):
        assert len(pc.find_metric_files(str(metric_dir))) == 4

    def test_mixed_checkpoints_need_a_weights_filter(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, weights="weights-ep74")

        with pytest.raises(ValueError, match="weights-ep74"):
            pc.find_metric_files(str(metric_dir))
        files = pc.find_metric_files(str(metric_dir), weights="weights-ep74")
        assert len(files) == 1

    def test_mixed_search_resolutions_need_a_filter(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, sr=18)

        with pytest.raises(ValueError, match="sr18"):
            pc.find_metric_files(str(metric_dir))
        assert len(pc.find_metric_files(str(metric_dir), search_resolution=18)) == 1
        assert len(pc.find_metric_files(str(metric_dir), search_resolution=9)) == 4

    def test_mixed_iterations_need_a_filter(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, n_new=20)

        with pytest.raises(ValueError, match="20-iter"):
            pc.find_metric_files(str(metric_dir))
        assert len(pc.find_metric_files(str(metric_dir), n_new=20)) == 1
        assert len(pc.find_metric_files(str(metric_dir), n_new=10)) == 4

    def test_filters_combine(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, sr=18)
        _write_curves(metric_dir, "Random", 42, sr=18, weights="weights-ep74")

        files = pc.find_metric_files(
            str(metric_dir), weights="weights-ep74", search_resolution=18
        )

        assert [pc.shared_run_parameters(f) for f in files] == [
            "10-iter_sseasonal_e50_sr18_weights-ep74"
        ]

    def test_split_by_parameters_may_differ(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, sr=18)

        files = pc.find_metric_files(str(metric_dir), split_by=["search_resolution"])

        assert len(files) == 5

    def test_parameters_outside_split_by_must_still_match(self, metric_dir):
        _write_curves(metric_dir, "Random", 42, sr=18, weights="weights-ep74")

        with pytest.raises(ValueError, match="weights-ep74"):
            pc.find_metric_files(str(metric_dir), split_by=["search_resolution"])

    def test_unknown_split_by_raises(self, metric_dir):
        with pytest.raises(ValueError, match="Can't split by"):
            pc.find_metric_files(str(metric_dir), split_by=["seed"])

    def test_filter_matching_nothing_raises(self, metric_dir):
        with pytest.raises(FileNotFoundError, match="No matching"):
            pc.find_metric_files(str(metric_dir), search_resolution=18)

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
        assert set(curves["n_new"]) == {10}
        assert set(curves["search_resolution"]) == {9}
        assert set(curves["weights"]) == {"weights-ep95"}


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

    def test_one_map_per_method_and_split_value(self, metric_dir, caplog):
        _write_curves(metric_dir, "ContextDist", 42, sr=18)
        files = pc.find_metric_files(str(metric_dir), split_by=["search_resolution"])
        curves = pc.load_metric_curves(files)
        figures = metric_dir / "placement" / "figures"
        figures.mkdir(parents=True)
        for sr in (9, 18):
            name = f"ContextDist_seed42_10-iter_sseasonal_e50_sr{sr}_weights-ep95"
            (figures / f"newplacements_{name}.jpg").touch()

        maps = pc.find_placement_maps(
            curves, str(metric_dir / "placement"), ["search_resolution"]
        )

        assert {k: v.split("/")[-1] for k, v in maps.items()} == {
            "ContextDist_sr9": "newplacements_ContextDist_seed42_"
            "10-iter_sseasonal_e50_sr9_weights-ep95.jpg",
            "ContextDist_sr18": "newplacements_ContextDist_seed42_"
            "10-iter_sseasonal_e50_sr18_weights-ep95.jpg",
        }
        assert "No placement map for Random_sr9" in caplog.text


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


class TestSplitComparisonPlot:
    @pytest.fixture
    def curves(self, metric_dir):
        """metric_dir's curves, plus the same methods searched at sr18."""
        for seed, start in ((42, 1.3), (43, 1.5)):
            _write_curves(metric_dir, "Random", seed, start=start, sr=18)
        _write_curves(metric_dir, "OracleRMSE", 42, sr=18)
        _write_curves(metric_dir, "ContextDist", 42, sr=18)
        files = pc.find_metric_files(str(metric_dir), split_by=["search_resolution"])
        return pc.load_metric_curves(files)

    def test_rows_layout_has_a_titled_row_per_value(self, curves):
        fig = pc.comparison_plot(curves, ["rmse", "nll"], ["search_resolution"])

        assert len(fig.axes) == 2 * 2
        assert [fig.axes[i].get_title(loc="left") for i in (0, 2)] == ["sr9", "sr18"]
        assert all(len(ax.lines) == 3 for ax in fig.axes)
        (legend,) = fig.legends
        assert [t.get_text() for t in legend.get_texts()] == [
            "Random (heuristic)",
            "Context Distance (heuristic)",
            "Oracle RMSE (model-based)",
        ]
        # Each row averages only its own value's seeds.
        random_sr18 = next(
            line for line in fig.axes[2].lines if line.get_label().startswith("Random")
        )
        assert list(random_sr18.get_ydata()) == pytest.approx([1.4, 1.3, 1.2])
        plt.close(fig)

    def test_overlay_layout_marks_each_value_on_one_row(self, curves):
        fig = pc.comparison_plot(
            curves, ["rmse", "nll"], ["search_resolution"], layout="overlay"
        )

        assert len(fig.axes) == 2
        assert all(len(ax.lines) == 3 * 2 for ax in fig.axes)
        lines = {line.get_label(): line for line in fig.axes[0].lines}
        sr9, sr18 = lines["Random (heuristic, sr9)"], lines["Random (heuristic, sr18)"]
        assert (sr9.get_marker(), sr18.get_marker()) == ("o", "s")
        assert same_color(sr9.get_color(), "#d62728")
        assert not same_color(sr18.get_color(), "#d62728")  # a lighter shade
        plt.close(fig)

    def test_overlaying_many_values_warns(self, tmp_path, caplog):
        for sr in range(1, pc.MAX_OVERLAY_VALUES + 2):
            _write_curves(tmp_path, "ContextDist", 42, sr=sr)
        files = pc.find_metric_files(str(tmp_path), split_by=["search_resolution"])
        curves = pc.load_metric_curves(files)

        fig = pc.comparison_plot(
            curves, ["rmse"], ["search_resolution"], layout="overlay"
        )

        assert "hard to tell apart" in caplog.text
        assert len(fig.axes[0].lines) == pc.MAX_OVERLAY_VALUES + 1
        plt.close(fig)

    def test_unknown_layout_raises(self, curves):
        with pytest.raises(ValueError, match="Unknown layout"):
            pc.comparison_plot(curves, ["rmse"], ["search_resolution"], layout="grid")
