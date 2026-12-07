import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr

import ds_greenland.scripts.inference as inf


class TestSnapMapDates:
    @pytest.fixture
    def dates(self):
        # Predicted at 12:00 every 10 days, as with `every: 10` for HIRHAM5.
        return pd.date_range("2016-06-01T12", "2016-08-31T12", freq="10D")

    def test_snaps_to_nearest_date_in_requested_order(self, dates):
        snapped = inf.snap_map_dates(["2016-07-15", "2016-06-05"], dates)

        assert snapped == [
            pd.Timestamp("2016-07-11T12"),
            pd.Timestamp("2016-06-01T12"),
        ]

    def test_date_matches_the_same_day_at_midday_not_the_day_before(self):
        # Daily HIRHAM5 dates are at 12:00, so "2016-07-15" (midnight) is
        # exactly 12 h from both 07-14T12 and 07-15T12.
        daily = pd.date_range("2016-07-14T12", periods=3, freq="D")

        snapped = inf.snap_map_dates(["2016-07-15"], daily)

        assert snapped == [pd.Timestamp("2016-07-15T12")]

    def test_drops_duplicates(self, dates):
        snapped = inf.snap_map_dates(["2016-06-01", "2016-06-02"], dates)

        assert snapped == [pd.Timestamp("2016-06-01T12")]

    def test_warns_only_when_more_than_max_offset_away(self, dates, caplog):
        with caplog.at_level(logging.WARNING, logger=inf.logger.name):
            inf.snap_map_dates(["2016-06-03"], dates)  # 1.5 days away
            assert caplog.records == []
            inf.snap_map_dates(["2016-06-06"], dates)  # 4.5 days away
        assert "2016-06-06" in caplog.text


def _loader_grid(x, y):
    """Build data as the loaders give it: projected x/y dims named lon/lat."""
    return xr.DataArray(
        np.zeros((len(y), len(x))), coords={"lat": y, "lon": x}, dims=("lat", "lon")
    )


class TestToGeographicGrid:
    def test_hirham5_converts_epsg3413_metres(self):
        da = _loader_grid(x=[0.0, 1e5], y=[-2e6, 0.0])

        geo = inf.to_geographic_grid(da, "hirham5")

        assert geo.dims == ("y", "x")
        # The projection origin is the North Pole, and the negative y-axis
        # runs along its central meridian, -45.
        assert float(geo.lat.sel(x=0.0, y=0.0)) == pytest.approx(90.0)
        assert float(geo.lon.sel(x=0.0, y=-2e6)) == pytest.approx(-45.0)
        assert float(geo.lat.sel(x=0.0, y=-2e6)) < 90.0

    def test_hirham5zarr_reads_coords_only_zarr(self, tmp_path):
        # x/y left unlabelled, as in the real coords_only.zarr.
        lon2d, lat2d = np.meshgrid([-50.0, -45.0, -40.0], [60.0, 65.0])
        xr.Dataset(
            coords={"lon": (("y", "x"), lon2d), "lat": (("y", "x"), lat2d)}
        ).to_zarr(tmp_path / "coords_only.zarr", zarr_format=2)
        da = _loader_grid(x=[1, 2], y=[0, 1])  # a subset of the x indices

        geo = inf.to_geographic_grid(da, "hirham5zarr", str(tmp_path))

        np.testing.assert_array_equal(geo.lon, [[-45.0, -40.0], [-45.0, -40.0]])
        np.testing.assert_array_equal(geo.lat, [[60.0, 60.0], [65.0, 65.0]])

    def test_unknown_source_raises(self):
        with pytest.raises(ValueError, match="carra2"):
            inf.to_geographic_grid(_loader_grid([0.0, 1.0], [0.0, 1.0]), "carra2")


def _param_grid(value):
    """Build a (time, lat, lon) prediction field, NaN at one point (no prediction)."""
    data = np.full((2, 2, 3), value, dtype=float)
    data[0, 0, 0] = np.nan
    return xr.DataArray(
        data,
        coords={"time": [0, 1], "lat": [0, 1], "lon": [0, 1, 2]},
        dims=("time", "lat", "lon"),
    )


class TestPredictiveDraws:
    def test_bernoulli_gamma_draws_on_the_prediction_grid(self):
        pred = xr.Dataset(
            {
                "mixture_probs_0": _param_grid(0.0),  # never zero
                "k": _param_grid(2.0),
                "scale": _param_grid(1.0),
            }
        )

        draws = inf.predictive_draws(pred, "bernoulli-gamma")

        assert draws is not None
        assert draws.dims == ("time", "lat", "lon")
        assert np.isnan(draws[0, 0, 0])  # no prediction there
        values = draws.values[~np.isnan(draws.values)]
        assert values.size == 11
        assert np.all(values > 0)

    def test_mdn_zigamma_uses_every_component(self):
        pred = xr.Dataset(
            {
                "mixture_probs_0": _param_grid(1.0),  # always zero
                **{
                    f"slab_{p}_{i}": _param_grid(v)
                    for i in range(2)
                    for p, v in (("probs", 0.5), ("k", 2.0), ("scale", 1.0))
                },
            }
        )

        draws = inf.predictive_draws(pred, "mdn-zigamma", n_slab_components=2)

        assert draws is not None
        np.testing.assert_array_equal(draws.values[~np.isnan(draws.values)], 0.0)

    def test_mdn_zigamma_needs_the_number_of_components(self):
        with pytest.raises(ValueError, match="n_slab_components"):
            inf.predictive_draws(xr.Dataset(), "mdn-zigamma")

    def test_other_likelihoods_give_none(self):
        assert inf.predictive_draws(xr.Dataset(), "het") is None


class TestMeltEvaluationFigures:
    @pytest.fixture
    def fields(self):
        times = pd.date_range("2016-07-14T12", periods=3, freq="D")
        lon2d, lat2d = np.meshgrid(np.linspace(-50, -25, 6), np.linspace(60, 80, 5))
        truth = xr.DataArray(
            np.ones((3, 5, 6)),
            coords={
                "time": times,
                "lon": (("y", "x"), lon2d),
                "lat": (("y", "x"), lat2d),
            },
            dims=("time", "y", "x"),
        )
        truth[:, 0, 0] = np.nan  # e.g. outside the ice mask
        return truth + 1, xr.full_like(truth, 0.5), truth

    def test_figures_and_totals(self, fields):
        mean, std, truth = fields

        figures, totals = inf.melt_evaluation_figures(
            mean, std, truth, ["2016-07-15", "2016-08-25"]
        )

        assert list(figures) == [
            "metric_maps",
            "map_2016-07-15",
            "map_2016-07-16",  # nearest predicted date to 2016-08-25
            "map_total",
            "hexbin",
        ]
        # Predicted melt is twice the truth everywhere the truth is defined.
        assert totals["total_gt_true"] > 0
        assert totals["total_gt_pred"] == pytest.approx(2 * totals["total_gt_true"])
        plt.close("all")

    def test_qq_plot_only_with_draws(self, fields):
        mean, std, truth = fields

        figures, _ = inf.melt_evaluation_figures(
            mean, std, truth, ["2016-07-15"], draws=mean
        )

        assert list(figures)[-1] == "qq"
        plt.close("all")
