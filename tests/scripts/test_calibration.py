import numpy as np
import pandas as pd
import pytest
import scipy as sp

import ds_greenland.scripts.calibration as cal
from ds_greenland.utils.data import sample_dates_by_year_chunks, seasonal_doy_weights

TD = np.timedelta64(12, "h")


class TestCandidateSplitDates:
    def test_regular_strides_and_offsets(self):
        dates = cal.candidate_split_dates(
            "2014-01-01", "2014-12-31", "regular", TD, frequency="D", every=200
        )
        assert dates == [
            np.datetime64("2014-01-01T12:00", "ns"),
            np.datetime64("2014-07-20T12:00", "ns"),
        ]

    def test_seasonal_count_and_order(self):
        dates = cal.candidate_split_dates(
            "2014-01-01", "2015-12-31", "seasonal", TD, samples_per_year=50
        )
        assert len(dates) == 2 * 50
        assert dates == sorted(dates)
        assert all(np.asarray(dates).astype("datetime64[h]").astype(int) % 24 == 12)

    def test_seasonal_reproduces_training_dates(self):
        # interpolation.py seeds np.random with 42 before sampling each split.
        np.random.seed(42)
        expected = sample_dates_by_year_chunks(
            seasonal_doy_weights(), "2014-01-01", "2014-12-31", 150
        )
        dates = cal.candidate_split_dates(
            "2014-01-01", "2014-12-31", "seasonal", TD, samples_per_year=150, seed=42
        )
        assert dates == list(
            np.sort(np.asarray(expected) + TD).astype("datetime64[ns]")
        )

    def test_seasonal_favours_melt_season(self):
        dates = cal.candidate_split_dates(
            "2000-01-01", "2009-12-31", "seasonal", TD, samples_per_year=150
        )
        months = pd.DatetimeIndex(dates).month
        assert np.isin(months, [6, 7, 8]).mean() > 0.4
        assert np.isin(months, [12, 1, 2]).mean() < 0.1

    def test_seasonal_needs_samples_per_year(self):
        with pytest.raises(ValueError, match="samples_per_year"):
            cal.candidate_split_dates("2014-01-01", "2014-12-31", "seasonal", TD)

    def test_unknown_method(self):
        with pytest.raises(ValueError, match="Unknown date sampling"):
            cal.candidate_split_dates("2014-01-01", "2014-12-31", "monthly", TD)


class TestSeasonalSamplesPerYear:
    def test_configured_value_wins(self):
        dataloader = {
            "temporal_sampling_method": "seasonal",
            "temporal_sampling_every": 150,
        }
        assert cal.seasonal_samples_per_year(20, dataloader) == 20

    def test_falls_back_to_training_value(self):
        dataloader = {
            "temporal_sampling_method": "seasonal",
            "temporal_sampling_every": 150,
        }
        assert cal.seasonal_samples_per_year(None, dataloader) == 150

    def test_requires_value_when_training_was_regular(self):
        dataloader = {
            "temporal_sampling_method": "regular",
            "temporal_sampling_every": 1,
        }
        with pytest.raises(ValueError, match="seasonal_samples_per_year"):
            cal.seasonal_samples_per_year(None, dataloader)


def test_seasonal_doy_weights():
    weights = seasonal_doy_weights()
    assert weights.shape == (366,)
    assert weights.sum() == pytest.approx(1.0)
    assert weights.argmax() == 205 - 1


class TestEnsembleCoverage:
    def test_matches_autocast_quantile_interval(self):
        samples = np.arange(101, dtype=float)[None, :].repeat(3, axis=0)
        # 0.5 coverage -> [25, 75] quantiles of 0..100.
        covered = cal.ensemble_coverage(samples, np.array([25.0, 50.0, 75.5]), 0.5)
        np.testing.assert_array_equal(covered, [1.0, 1.0, 0.0])

    def test_invalid_level(self):
        with pytest.raises(ValueError, match="coverage_level"):
            cal.ensemble_coverage(np.zeros((1, 5)), np.zeros(1), 1.0)


def test_sample_marginal_ensemble_shape_and_zero_fraction():
    rng = np.random.default_rng(0)
    n = 2000
    samples = cal.sample_marginal_ensemble(
        np.full(n, 0.3),
        np.ones((1, n)),
        np.full((1, n), 2.0),
        np.full((1, n), 1.5),
        100,
        rng,
    )
    assert samples.shape == (n, 100)
    assert (samples > 0).mean() == pytest.approx(0.3, abs=0.01)
    assert samples[samples > 0].mean() == pytest.approx(3.0, rel=0.02)


def test_coverage_table_calibrated_when_truth_from_model():
    rng = np.random.default_rng(1)
    n = 20_000
    shape, scale = rng.uniform(1, 3, n), rng.uniform(0.5, 2, n)
    y = rng.gamma(shape, scale)  # always melt, drawn from the predictive
    diag = pd.DataFrame(
        {
            "split": "val",
            "melt_prob_any": 1.0,
            "melt_prob": 1.0,
            "melt_threshold_norm": 0.0,
            "gamma_weight_0": 1.0,
            "gamma_shape_0": shape,
            "gamma_scale_norm_0": scale,
            "y_true_norm": y,
            "observed_melt": 1.0,
        }
    )
    table = cal.coverage_table(diag, n_samples=100, seed=0, chunk_size=7000)
    assert list(table["coverage_level"]) == cal.default_coverage_levels()
    assert table["observed_coverage_no_melt"].isna().all()
    # Sample quantiles from 100 members widen intervals slightly.
    assert table["abs_error"].max() < 0.03
    error = cal.coverage_calibration_error(table)
    assert error.loc["val", "coverage_calibration_error"] < 0.02
    assert error.loc["val", "coverage_calibration_error_randomized"] < 0.02


def test_randomized_coverage_calibrated_with_zero_inflation():
    rng = np.random.default_rng(2)
    n = 20_000
    melt_prob = rng.uniform(0.0, 0.3, n)
    shape, scale = rng.uniform(1, 3, n), rng.uniform(0.5, 2, n)
    melt = rng.uniform(size=n) < melt_prob
    y = np.where(melt, rng.gamma(shape, scale), 0.0)
    diag = pd.DataFrame(
        {
            "split": "val",
            "melt_prob_any": melt_prob,
            "melt_prob": melt_prob,
            "melt_threshold_norm": 0.0,
            "gamma_weight_0": 1.0,
            "gamma_shape_0": shape,
            "gamma_scale_norm_0": scale,
            "y_true_norm": y,
            "observed_melt": melt.astype(float),
        }
    )
    table = cal.coverage_table(diag, n_samples=100, seed=0)
    # Ties at zero make autocast's coverage ~1 at every level ...
    assert table["observed_coverage"].min() > 0.8
    # ... while random tie-breaking recovers the nominal level.
    assert table["abs_error_randomized"].max() < 0.02


def test_sample_marginal_ensemble_mixture():
    rng = np.random.default_rng(0)
    n = 4000
    weights = np.stack([np.full(n, 0.25), np.full(n, 0.75)])
    shapes = np.stack([np.full(n, 2.0), np.full(n, 50.0)])
    scales = np.stack([np.full(n, 0.5), np.full(n, 0.2)])
    samples = cal.sample_marginal_ensemble(
        np.full(n, 1.0), weights, shapes, scales, 100, rng
    )
    # Component 0 has mean 1, component 1 mean 10 (tight): split at 5.
    assert (samples < 5).mean() == pytest.approx(0.25, abs=0.01)
    assert samples.mean() == pytest.approx(0.25 * 1 + 0.75 * 10, rel=0.01)


def test_randomized_ensemble_pit_ties_uniform():
    rng = np.random.default_rng(3)
    samples = np.zeros((50_000, 100))
    pit = cal.randomized_ensemble_pit(samples, np.zeros(50_000), rng)
    assert pit.min() >= 0
    assert pit.max() <= 1
    np.testing.assert_allclose(
        np.histogram(pit, bins=10, range=(0, 1))[0] / len(pit), 0.1, atol=0.01
    )


class FakeDataProcessor:
    """Scale-only normalisation (``y_norm = y / SCALE``), like DeepSensor's."""

    SCALE = 5.0

    def __init__(self, var_ID: str) -> None:
        self.config = {var_ID: {"method": "positive_semidefinite"}}

    def map_array(self, data, var_ID, method=None, unnorm=False, add_offset=True):
        data = np.asarray(data, dtype=float)
        return data * self.SCALE if unnorm else data / self.SCALE


def model_frame(n: int, seed: int) -> pd.DataFrame:
    """Predictions plus truth drawn from them (raw units), i.e. a calibrated model."""
    rng = np.random.default_rng(seed)
    melt_prob = rng.uniform(0.05, 0.6, n)
    shape, scale = rng.uniform(1, 4, n), rng.uniform(0.2, 1.5, n)
    melt = rng.uniform(size=n) < melt_prob
    y_norm = np.where(melt, rng.gamma(shape, scale), 0.0)
    return pd.DataFrame(
        {
            "split": "test",
            "y_true": y_norm * FakeDataProcessor.SCALE,
            "mixture_probs_1": melt_prob,
            "k": shape,
            "scale": scale,
            "mean": 0.0,
            "std": 1.0,
        }
    )


def diagnose(frame: pd.DataFrame, threshold: float) -> pd.DataFrame:
    enriched = cal.enrich_prediction_columns(
        frame, FakeDataProcessor("snmel"), "snmel", threshold
    )
    return cal.add_pit_columns(enriched, seed=0)


def assert_uniform(values: np.ndarray, atol: float = 0.01) -> None:
    values = values[np.isfinite(values)]
    hist = np.histogram(values, bins=10, range=(0, 1))[0] / len(values)
    np.testing.assert_allclose(hist, 0.1, atol=atol)


class TestMeltThreshold:
    def test_zero_threshold_is_uncensored_mixture(self):
        diag = diagnose(model_frame(2000, 0), 0.0)
        np.testing.assert_allclose(diag["melt_prob"], diag["melt_prob_any"])
        assert (diag["gamma_sf_threshold"] == 1.0).all()
        melt = diag["observed_melt"] == 1
        expected = sp.stats.gamma.cdf(
            diag.loc[melt, "y_true_norm"],
            a=diag.loc[melt, "gamma_shape_0"],
            scale=diag.loc[melt, "gamma_scale_norm_0"],
        )
        np.testing.assert_allclose(diag.loc[melt, "gamma_pit"], expected, atol=1e-10)
        np.testing.assert_allclose(
            diag.loc[~melt, "nll"], -np.log1p(-diag.loc[~melt, "melt_prob_any"])
        )

    def test_censored_probability_and_nll(self):
        frame = pd.DataFrame(
            {
                "y_true": [0.0, 1.0, 10.0],
                "mixture_probs_1": 0.8,
                "k": 2.0,
                "scale": 1.0,
                "mean": 0.0,
                "std": 1.0,
            }
        )
        threshold = 2.5  # 0.5 normalised
        diag = cal.enrich_prediction_columns(
            frame, FakeDataProcessor("snmel"), "snmel", threshold
        )
        sf = sp.stats.gamma.sf(0.5, a=2.0)
        np.testing.assert_allclose(diag["melt_threshold_norm"], 0.5)
        np.testing.assert_allclose(diag["melt_prob"], 0.8 * sf)
        # 0 and 1.0 (0.2 normalised) are both "no melt": same censored NLL.
        np.testing.assert_array_equal(diag["observed_melt"], [0.0, 0.0, 1.0])
        np.testing.assert_allclose(diag["nll"][:2], -np.log(1 - 0.8 * sf))
        np.testing.assert_allclose(
            diag["nll"][2], -np.log(0.8) - sp.stats.gamma.logpdf(2.0, a=2.0)
        )

    @pytest.mark.parametrize("threshold", [0.0, 1.0, 3.0])
    def test_calibrated_model_scores_calibrated(self, threshold):
        diag = diagnose(model_frame(40_000, 1), threshold)
        assert diag["observed_melt"].mean() == pytest.approx(
            diag["melt_prob"].mean(), abs=0.01
        )
        assert_uniform(diag["pit"].to_numpy())
        assert_uniform(diag["gamma_pit"].to_numpy(), atol=0.015)
        coverage = cal.coverage_table(diag, n_samples=100, seed=0)
        assert coverage["abs_error_randomized"].max() < 0.02

    def test_uncensored_gamma_pit_is_biased_by_threshold(self):
        # Sanity check of why censoring matters: the plain Gamma CDF of melt
        # observations above t > 0 has no mass below CDF(t).
        diag = diagnose(model_frame(40_000, 2), 3.0)
        melt = diag["observed_melt"] == 1
        plain = sp.stats.gamma.cdf(
            diag.loc[melt, "y_true_norm"],
            a=diag.loc[melt, "gamma_shape_0"],
            scale=diag.loc[melt, "gamma_scale_norm_0"],
        )
        assert np.mean(plain < 0.1) < 0.05

    def test_threshold_beyond_gamma_support(self):
        frame = pd.DataFrame(
            {
                "y_true": [500.0],
                "mixture_probs_1": 0.5,
                "k": 2.0,
                "scale": 0.01,
                "mean": 0.0,
                "std": 1.0,
            }
        )
        diag = diagnose(frame, 400.0)
        assert diag["gamma_sf_threshold"].iloc[0] == 0.0
        assert diag["gamma_pit"].iloc[0] == 1.0
        assert diag["melt_prob"].iloc[0] == pytest.approx(1e-7)


class TestCoverageByPredictedMelt:
    @staticmethod
    def frame(seed: int, truth_shape_factor: float = 1.0) -> pd.DataFrame:
        """Points split evenly over the three groups; truth Gamma shape scaled.

        ``truth_shape_factor > 1`` draws the truth from a narrower Gamma with the
        same mean, i.e. the predicted Gamma is overdispersed.
        """
        rng = np.random.default_rng(seed)
        n = 60_000
        melt_prob = np.repeat([0.01, 0.5, 0.99], n // 3)
        shape, scale = np.full(n, 2.0), np.full(n, 1.0)
        melt = rng.uniform(size=n) < melt_prob
        truth_shape = shape * truth_shape_factor
        y_norm = np.where(melt, rng.gamma(truth_shape, scale / truth_shape_factor), 0)
        return pd.DataFrame(
            {
                "split": "test",
                "y_true": y_norm * FakeDataProcessor.SCALE,
                "mixture_probs_1": melt_prob,
                "k": shape,
                "scale": scale,
                "mean": 0.0,
                "std": 1.0,
            }
        )

    def test_calibrated_model_nominal_in_every_group(self):
        diag = diagnose(self.frame(0), 0.0)
        table = cal.coverage_table(diag, n_samples=100, seed=0)
        for name in cal.PREDICTED_MELT_GROUPS:
            assert (table[f"n_{name}"] == 20_000).all()
            assert table[f"abs_error_randomized_{name}"].max() < 0.025
        error = cal.coverage_calibration_error(table)
        assert {
            f"coverage_calibration_error_randomized_{name}"
            for name in cal.PREDICTED_MELT_GROUPS
        } <= set(error.columns)

    def test_outcome_conditioned_coverage_is_biased_even_when_calibrated(self):
        diag = diagnose(self.frame(1), 0.0)
        table = cal.coverage_table(diag, n_samples=100, seed=0)
        half = table[table["coverage_level"] == 0.5].iloc[0]
        # Dry observations' PIT sits below P(no melt): far from the nominal 0.5 ...
        assert abs(half["observed_coverage_no_melt"] - 0.5) > 0.2
        # ... while conditioning on the prediction stays nominal.
        assert half["observed_coverage_randomized_pred_uncertain"] == pytest.approx(
            0.5, abs=0.02
        )

    def test_overdispersed_gamma_shows_where_melt_is_likely(self):
        diag = diagnose(self.frame(2, truth_shape_factor=4.0), 0.0)
        table = cal.coverage_table(diag, n_samples=100, seed=0)
        half = table[table["coverage_level"] == 0.5].iloc[0]
        assert half["observed_coverage_randomized_pred_melt"] > 0.6
        assert half["observed_coverage_randomized_pred_dry"] == pytest.approx(
            0.5, abs=0.02
        )

    def test_plot(self):
        diag = diagnose(self.frame(3), 0.0)
        table = cal.coverage_table(diag, n_samples=20, seed=0)
        fig = cal.plot_coverage_by_predicted_melt(table)
        assert len(fig.axes[0].lines) == 2 + len(cal.PREDICTED_MELT_GROUPS)


class TestPredictionParams:
    def test_bernoulli_gamma(self):
        assert cal.prediction_params("bernoulli-gamma") == [
            "mean",
            "std",
            "mixture_probs",
            "k",
            "scale",
        ]

    def test_mdn_zigamma(self):
        params = cal.prediction_params("mdn-zigamma", 2)
        assert params[:3] == ["mean", "std", "mixture_probs"]
        assert params[3:] == [
            "slab_probs_0",
            "slab_k_0",
            "slab_scale_0",
            "slab_probs_1",
            "slab_k_1",
            "slab_scale_1",
        ]

    def test_mdn_zigamma_needs_components(self):
        with pytest.raises(ValueError, match="n_components"):
            cal.prediction_params("mdn-zigamma")

    def test_unsupported(self):
        with pytest.raises(ValueError, match="likelihood"):
            cal.prediction_params("het")


def test_raw_gamma_columns():
    assert cal.raw_gamma_columns(["k", "scale", "mean"]) == [(None, "k", "scale")]
    columns = [f"slab_{p}_{i}" for i in range(3) for p in ("probs", "k", "scale")]
    assert cal.raw_gamma_columns(columns) == [
        (f"slab_probs_{i}", f"slab_k_{i}", f"slab_scale_{i}") for i in range(3)
    ]
    with pytest.raises(ValueError, match="Gamma parameters"):
        cal.raw_gamma_columns(["mean", "std"])


def mdn_model_frame(n: int, seed: int) -> pd.DataFrame:
    """mdn-zigamma predictions (2 components) plus truth drawn from them."""
    rng = np.random.default_rng(seed)
    melt_prob = rng.uniform(0.05, 0.6, n)
    w0 = rng.uniform(0.1, 0.9, n)
    weights = np.stack([w0, 1 - w0])
    shapes = np.stack([rng.uniform(0.5, 2, n), rng.uniform(5, 20, n)])
    scales = np.stack([rng.uniform(0.1, 0.5, n), rng.uniform(0.2, 1.0, n)])
    component = (rng.uniform(size=n) > w0).astype(int)
    points = np.arange(n)
    melt = rng.uniform(size=n) < melt_prob
    y_norm = np.where(
        melt, rng.gamma(shapes[component, points], scales[component, points]), 0.0
    )
    frame = pd.DataFrame(
        {
            "split": "test",
            "y_true": y_norm * FakeDataProcessor.SCALE,
            "mixture_probs_1": melt_prob,
            "mean": 0.0,
            "std": 1.0,
        }
    )
    for i in range(2):
        frame[f"slab_probs_{i}"] = weights[i]
        frame[f"slab_k_{i}"] = shapes[i]
        frame[f"slab_scale_{i}"] = scales[i]
    return frame


class TestMDNZIGamma:
    def test_single_component_matches_bernoulli_gamma(self):
        frame = model_frame(2000, 4)
        mdn = frame.rename(columns={"k": "slab_k_0", "scale": "slab_scale_0"}).assign(
            slab_probs_0=1.0
        )
        expected, diag = diagnose(frame, 1.0), diagnose(mdn, 1.0)
        for col in [
            "melt_prob",
            "nll",
            "pit",
            "gamma_pit",
            "gamma_shape",
            "gamma_rate",
            "gamma_mean",
            "gamma_std",
        ]:
            np.testing.assert_allclose(diag[col], expected[col], rtol=1e-10)

    def test_mixture_moments_and_nll(self):
        frame = pd.DataFrame(
            {
                "y_true": [0.0, 10.0],
                "mixture_probs_1": 0.8,
                "slab_probs_0": 0.3,
                "slab_k_0": 2.0,
                "slab_scale_0": 1.0,
                "slab_probs_1": 0.7,
                "slab_k_1": 4.0,
                "slab_scale_1": 0.5,
                "mean": 0.0,
                "std": 1.0,
            }
        )
        diag = cal.enrich_prediction_columns(
            frame, FakeDataProcessor("snmel"), "snmel", 0.0
        )
        mean = 0.3 * 2.0 + 0.7 * 2.0
        var = 0.3 * (2.0 + 4.0) + 0.7 * (1.0 + 4.0) - mean**2
        np.testing.assert_allclose(diag["gamma_mean_norm"], mean)
        np.testing.assert_allclose(diag["gamma_std_norm"], np.sqrt(var))
        np.testing.assert_allclose(diag["gamma_shape"], mean**2 / var)
        pdf = 0.3 * sp.stats.gamma.pdf(2.0, a=2.0) + 0.7 * sp.stats.gamma.pdf(
            2.0, a=4.0, scale=0.5
        )
        np.testing.assert_allclose(diag["nll"], [-np.log(0.2), -np.log(0.8 * pdf)])

    @pytest.mark.parametrize("threshold", [0.0, 1.0])
    def test_calibrated_model_scores_calibrated(self, threshold):
        diag = diagnose(mdn_model_frame(40_000, 5), threshold)
        assert diag["observed_melt"].mean() == pytest.approx(
            diag["melt_prob"].mean(), abs=0.01
        )
        assert_uniform(diag["pit"].to_numpy())
        assert_uniform(diag["gamma_pit"].to_numpy(), atol=0.015)
        coverage = cal.coverage_table(diag, n_samples=100, seed=0)
        assert coverage["abs_error_randomized"].max() < 0.02

    def test_prediction_frame(self):
        xr = pytest.importorskip("xarray")
        coords = {"time": pd.to_datetime(["2014-07-01"]), "x": [0, 1, 2]}
        dims = ("time", "x")
        pred = xr.Dataset(
            {
                name: (dims, np.array([[0.5, np.nan, 0.5]]))
                for name in [
                    "mixture_probs_1",
                    "std",
                    "slab_probs_0",
                    "slab_k_0",
                    "slab_scale_0",
                ]
            },
            coords=coords,
        )
        pred["slab_k_0"][0, 2] = np.nan
        truth = xr.DataArray(np.ones((1, 3)), coords=coords, dims=dims)
        frame = cal.prediction_frame(pred, truth)
        assert list(frame["x"]) == [0]


class TestBuildTasks:
    class FakeTaskLoader:
        """Record the context sampling instead of building tasks."""

        def __call__(self, dates, context_sampling, target_sampling, **kwargs):
            return {"dates": dates, "context_sampling": context_sampling}

    def test_station_context(self):
        locs = np.zeros((2, 3))
        tasks = cal.build_tasks(
            self.FakeTaskLoader(), ["d"], "station", [2, 1], None, None, 0, 0, locs
        )
        sampling = tasks["context_sampling"]
        assert sampling[0] is locs
        assert sampling[1] is locs
        assert sampling[2:] == ["all", "all"]

    def test_station_needs_locations(self):
        with pytest.raises(ValueError, match="station_locs"):
            cal.build_tasks(
                self.FakeTaskLoader(), ["d"], "station", [1], None, None, 0, 0
            )

    @pytest.mark.parametrize("val_set", ["mixed-obs", "mixed_obs"])
    def test_mixed_obs_context(self, val_set):
        xr = pytest.importorskip("xarray")

        class FakeDataProcessor:
            def map_coord_array(self, locs):
                return locs

        lsm = xr.DataArray(
            np.ones((4, 5)),
            coords={"lat": np.arange(4.0), "lon": np.arange(10.0, 15.0)},
            dims=("lat", "lon"),
        )
        stations = pd.DataFrame({"lat": [100.0, 101.0, 102.0], "lon": [200.0] * 3})
        tasks = cal.build_tasks(
            self.FakeTaskLoader(),
            ["d1", "d2"],
            val_set,
            [2, 1],
            FakeDataProcessor(),
            lsm,
            10,
            0,
            raw_station_locs=stations,
            frac_stn=0.2,
        )
        assert len(tasks) == 2
        for task in tasks:
            sampling = task["context_sampling"]
            locs = sampling[0]
            assert sampling[1] is locs
            assert sampling[2:] == ["all", "all"]
            assert locs.shape == (2, 10)
            # 2 stations first, then 8 land points
            assert set(locs[0, :2]) <= {100.0, 101.0, 102.0}
            assert np.all(locs[0, 2:] < 4)
        # each date gets its own draw
        assert not np.array_equal(
            tasks[0]["context_sampling"][0], tasks[1]["context_sampling"][0]
        )

    def test_mixed_obs_min_max_obs(self):
        xr = pytest.importorskip("xarray")

        class FakeDataProcessor:
            def map_coord_array(self, locs):
                return locs

        lsm = xr.DataArray(
            np.ones((4, 5)),
            coords={"lat": np.arange(4.0), "lon": np.arange(10.0, 15.0)},
            dims=("lat", "lon"),
        )
        stations = pd.DataFrame({"lat": np.arange(10.0), "lon": np.zeros(10)})
        kwargs = {
            "raw_station_locs": stations,
            "frac_stn": 0.1,
            "min_obs": 20,
            "max_obs": 60,
        }
        args = (["d"] * 30, "mixed-obs", [1], FakeDataProcessor(), lsm, 0, 7)
        tasks = cal.build_tasks(self.FakeTaskLoader(), *args, **kwargs)
        sizes = [t["context_sampling"][0].shape[1] for t in tasks]
        assert min(sizes) >= 20
        assert max(sizes) < 60
        assert len(set(sizes)) > 1
        rng = np.random.default_rng(7)
        assert sizes == [int(rng.integers(20, 60)) for _ in range(30)]
        again = cal.build_tasks(self.FakeTaskLoader(), *args, **kwargs)
        assert [t["context_sampling"][0].shape[1] for t in again] == sizes

    @pytest.mark.parametrize(
        ("min_obs", "max_obs", "match"),
        [(10, None, "both"), (None, 10, "both"), (10, 10, "less than")],
    )
    def test_mixed_obs_bad_min_max(self, min_obs, max_obs, match):
        stations = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
        with pytest.raises(ValueError, match=match):
            cal.build_tasks(
                self.FakeTaskLoader(),
                ["d"],
                "mixed-obs",
                [1],
                None,
                None,
                0,
                0,
                raw_station_locs=stations,
                min_obs=min_obs,
                max_obs=max_obs,
            )

    def test_n_obs_optional_with_min_max(self):
        stations = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
        with pytest.raises(ValueError, match="needs `n_obs`"):
            cal.build_tasks(
                self.FakeTaskLoader(),
                ["d"],
                "mixed-obs",
                [1],
                None,
                None,
                None,
                0,
                raw_station_locs=stations,
            )
        with pytest.raises(ValueError, match="needs `n_obs`"):
            cal.build_tasks(
                self.FakeTaskLoader(), ["d"], "random-land", [1], None, None, None, 0
            )

    def test_mixed_obs_needs_stations(self):
        with pytest.raises(ValueError, match="raw_station_locs"):
            cal.build_tasks(
                self.FakeTaskLoader(), ["d"], "mixed-obs", [1], None, None, 10, 0
            )

    def test_mixed_obs_too_few_stations(self):
        stations = pd.DataFrame({"lat": [0.0], "lon": [0.0]})
        with pytest.raises(ValueError, match="only 1 are available"):
            cal.build_tasks(
                self.FakeTaskLoader(),
                ["d"],
                "mixed-obs",
                [1],
                None,
                None,
                30,
                0,
                raw_station_locs=stations,
            )

    def test_unknown_val_set(self):
        with pytest.raises(NotImplementedError, match="station"):
            cal.build_tasks(self.FakeTaskLoader(), ["d"], "grid", [1], None, None, 0, 0)
