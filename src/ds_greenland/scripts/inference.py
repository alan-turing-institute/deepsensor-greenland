"""Main script for inference using a trained ConvNP model."""

import logging
import os
from collections.abc import Sequence
from typing import cast

import cartopy.crs as ccrs
import deepsensor.torch  # noqa: F401
import geopandas as gpd
import hydra
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
import xarray as xr
from deepsensor.data.processor import DataProcessor
from deepsensor.model.pred import Prediction
from matplotlib.figure import Figure
from omegaconf import DictConfig

import ds_greenland.utils.data as du
import ds_greenland.utils.plots as myplt
from ds_greenland.data import CARRA2DataLoader, HIRHAM5DataLoader, HIRHAM5ZarrDataLoader
from ds_greenland.utils.config import to_plain
from ds_greenland.utils.data import context_sampling_with_delta
from ds_greenland.utils.metrics import (
    compute_grid_metric_maps,
    compute_grid_metrics,
    grid_cell_areas,
    sample_zigamma_mixture,
    total_mass_gt,
)
from ds_greenland.utils.wandb_utils import (
    DATA_PROCESSOR_CONFIG_FILE,
    MODEL_CONFIG_FILE,
    fetch_run_files,
    init_eval_run,
    link_eval_run_to_source,
    load_wandb_model,
)

logger = logging.getLogger(__name__)


def export_zarr(
    target_var: str,
    pred_ds: Prediction,
    truth_ds: xr.Dataset,
    files_path: str,
    fname: str,
    source: str,
    chunk_size: int,
    data_path: str | None = None,
) -> None:
    """Align predictions with ground truth and write the result to a Zarr store.

    Parameters
    ----------
    target_var : str
        Name of the target variable to export.
    pred_ds : Prediction
        Model predictions keyed by target variable, as returned by
        ``ConvNP.predict``. Must contain ``"mean"`` and ``"std"`` entries
        for `target_var`.
    truth_ds : xr.Dataset
        Ground-truth dataset containing `target_var`, used to align
        predictions onto observed grid points and to store the true
        values alongside the predictions.
    files_path : str
        Directory the resulting ``<fname>.zarr`` store is written into.
    fname : str
        Base filename (without extension) for the output Zarr store.
    source : str
        Data source identifier (e.g. ``"hirham5zarr"``, ``"hirham5"``,
        ``"carra2"``). When ``"hirham5zarr"``, the output is reindexed
        onto the reference x/y grid read from ``coords_only.zarr`` under
        `data_path`; otherwise it keeps its native lat/lon grid.
    chunk_size : int
        Chunk size along the ``time`` dimension of the output store.
        Spatial dimensions are stored as single chunks.
    data_path : str | None, optional
        Directory containing ``coords_only.zarr``. Required when `source`
        is ``"hirham5zarr"``. Default is None.

    """
    pred_ds, truth_da = xr.align(
        pred_ds[target_var], truth_ds[target_var], join="inner"
    )

    pred_final = xr.concat(
        [truth_da, pred_ds["mean"], pred_ds["std"]], dim="variable"
    ).assign_coords(
        variable=[f"{target_var}_true", f"{target_var}_pred", f"{target_var}_std"]
    )
    pred_final = pred_final.to_dataset(dim="variable")

    if source == "hirham5zarr":
        # `data_path` is required (and always a str) for this source; the
        # `str | None` annotation only reflects the function's default value.
        coords_file = os.path.sep.join([cast(str, data_path), "coords_only.zarr"])
        coords_ref = xr.open_zarr(coords_file, chunks="auto")
        xy_coords_ref = (coords_ref["x"], coords_ref["y"])
        lonlat_coords_ref = (coords_ref["lon"], coords_ref["lat"])

        rename_map = {"lon": "x", "lat": "y"}
        pred_final = pred_final.rename(rename_map)

        ds_xr = pred_final.reindex({"x": xy_coords_ref[0], "y": xy_coords_ref[1]})
        ds_xr = ds_xr.assign_coords(lon=lonlat_coords_ref[0], lat=lonlat_coords_ref[1])
        chunk_dims = {"time": chunk_size, "x": -1, "y": -1}
    else:
        ds_xr = pred_final
        chunk_dims = {"time": chunk_size, "lat": -1, "lon": -1}

    ds_xr = ds_xr.chunk(chunk_dims)

    ds_xr.to_zarr(
        store=os.path.join(files_path, f"{fname}.zarr"),
        mode="w",
        compute=True,
        consolidated=True,
        encoding={
            var: {"chunks": ds_xr[var].data.chunksize, "compressor": None}
            for var in ds_xr.data_vars
        },
    )


# Native projection of the (non-zarr) HIRHAM5 grid's x/y coordinates, in metres.
EPSG_3413 = ccrs.Stereographic(
    central_latitude=90, central_longitude=-45, true_scale_latitude=70
)


def snap_map_dates(
    map_dates: Sequence[str],
    dates: Sequence[np.datetime64] | pd.DatetimeIndex,
    max_offset_days: float = 3,
) -> list[pd.Timestamp]:
    """Snap each requested map date to the nearest predicted date.

    Parameters
    ----------
    map_dates : Sequence[str]
        Requested dates (anything `pandas.Timestamp` parses, e.g.
        ``"2016-07-15"``).
    dates : Sequence[numpy.datetime64] or pandas.DatetimeIndex
        Dates that were predicted.
    max_offset_days : float, default 3
        A warning is logged for any requested date more than this many days
        from its nearest predicted date (e.g. when predicting every n-th
        day).

    Returns
    -------
    list[pandas.Timestamp]
        The nearest predicted date to each requested date, in the requested
        order, without duplicates.

    """
    available = pd.DatetimeIndex(dates)
    snapped: list[pd.Timestamp] = []
    for map_date in map_dates:
        requested = pd.Timestamp(map_date)
        # Compare calendar days, so "2016-07-15" matches 2016-07-15T12:00
        # rather than tying with 2016-07-14T12:00.
        nearest = available[
            np.abs(available.normalize() - requested.normalize()).argmin()
        ]
        if abs(nearest - requested) > pd.Timedelta(days=max_offset_days):
            logger.warning(
                "Map date %s: nearest predicted date is %s",
                requested.date(),
                nearest,
            )
        if nearest not in snapped:
            snapped.append(nearest)
    return snapped


def to_geographic_grid(
    da: xr.DataArray, source: str, data_path: str | None = None
) -> xr.DataArray:
    """Give gridded HIRHAM5 data its x/y dims back, plus 2D geographic lon/lat.

    The data loaders rename the grids' projected ``x``/``y`` dims to
    ``lon``/``lat``; this renames them back and attaches the cells' real
    longitudes/latitudes as 2D ``lon``/``lat`` coordinates, for map plots and
    cell areas.

    Parameters
    ----------
    da : xarray.DataArray
        Data on the loader's grid, with ``lon``/``lat`` dims that are really
        x/y.
    source : {"hirham5zarr", "hirham5"}
        Data source. For ``"hirham5zarr"``, x/y are grid indices and the
        lon/lat come from ``coords_only.zarr`` under `data_path`; for
        ``"hirham5"``, x/y are EPSG:3413 metres, converted to lon/lat.
    data_path : str or None, default None
        Directory containing ``coords_only.zarr``; required for
        ``"hirham5zarr"``.

    Returns
    -------
    xarray.DataArray
        `da` with dims ``x``/``y`` and 2D ``lon``/``lat`` coordinates.

    Raises
    ------
    ValueError
        If `source` is not ``"hirham5zarr"`` or ``"hirham5"``.

    """
    da = da.rename({"lon": "x", "lat": "y"})
    if source == "hirham5zarr":
        coords_ref = xr.open_zarr(
            os.path.join(cast(str, data_path), "coords_only.zarr")
        )
        # x/y are unlabelled dims in coords_only.zarr; label them with the same
        # 0-based indices the loader's grid uses (as in placement.py).
        coords_ref = coords_ref.assign_coords(
            x=np.arange(coords_ref.sizes["x"]), y=np.arange(coords_ref.sizes["y"])
        ).sel(x=da.x, y=da.y)
        return da.assign_coords(
            lon=coords_ref["lon"].compute(), lat=coords_ref["lat"].compute()
        )
    if source == "hirham5":
        x2d, y2d = np.meshgrid(da.x, da.y)
        pts = ccrs.PlateCarree().transform_points(EPSG_3413, x2d, y2d)
        return da.assign_coords(
            lon=(("y", "x"), pts[..., 0]), lat=(("y", "x"), pts[..., 1])
        )
    raise ValueError(f"No geographic grid for source {source!r}")


def predictive_draws(
    pred: xr.Dataset,
    likelihood: str,
    n_slab_components: int | None = None,
    seed: int | None = 42,
) -> xr.DataArray | None:
    """Draw one value per point from the model's predicted distribution.

    Only for the zero-inflated Gamma likelihoods, whose parameters
    ``inference.py`` requests when plotting (as for the PIT histogram); see
    :func:`ds_greenland.utils.metrics.sample_zigamma_mixture`.

    Parameters
    ----------
    pred : xarray.Dataset
        Predictions for one target variable, holding ``"mixture_probs_0"``
        and either ``"k"``/``"scale"`` (``"bernoulli-gamma"``) or
        ``"slab_probs_{i}"``/``"slab_k_{i}"``/``"slab_scale_{i}"`` for each
        component ``i`` (``"mdn-zigamma"``).
    likelihood : str
        The model's likelihood.
    n_slab_components : int or None, default None
        Number of Gamma components; required for ``"mdn-zigamma"``.
    seed : int or None, default 42
        Seed for the random number generator.

    Returns
    -------
    xarray.DataArray or None
        The draws, on the grid of `pred` (NaN where it has no prediction),
        or None if `likelihood` is not a zero-inflated Gamma.

    Raises
    ------
    ValueError
        If `likelihood` is ``"mdn-zigamma"`` and `n_slab_components` is None.

    """
    if likelihood == "bernoulli-gamma":
        p_zero = pred["mixture_probs_0"]
        slabs = [(xr.ones_like(p_zero), pred["k"], pred["scale"])]
    elif likelihood == "mdn-zigamma":
        if n_slab_components is None:
            raise ValueError("mdn-zigamma draws need `n_slab_components`.")
        p_zero = pred["mixture_probs_0"]
        slabs = [
            (pred[f"slab_probs_{i}"], pred[f"slab_k_{i}"], pred[f"slab_scale_{i}"])
            for i in range(n_slab_components)
        ]
    else:
        return None

    valid = np.isfinite(p_zero.values).ravel()

    def stacked(j: int) -> np.ndarray:
        """Stack parameter `j` of every component, at the valid points."""
        return np.stack([slab[j].values.ravel()[valid] for slab in slabs])

    draws = np.full(valid.size, np.nan)
    draws[valid] = sample_zigamma_mixture(
        p_zero.values.ravel()[valid], stacked(0), stacked(1), stacked(2), seed=seed
    )
    return p_zero.copy(data=draws.reshape(p_zero.shape)).rename("draws")


def melt_evaluation_figures(
    mean: xr.DataArray,
    std: xr.DataArray,
    truth: xr.DataArray,
    map_dates: Sequence[str],
    units: str = "mm w.e. day$^{-1}$",
    draws: xr.DataArray | None = None,
) -> tuple[dict[str, Figure], dict[str, float]]:
    """Map and parity figures of predicted melt against the gridded truth.

    Parameters
    ----------
    mean, std, truth : xarray.DataArray
        Predicted mean and std and ground truth (daily melt, mm w.e.),
        aligned, with a ``time`` dimension and 2D geographic ``lon``/``lat``
        coordinates (see `to_geographic_grid`).
    map_dates : Sequence[str]
        Dates to map, each snapped to the nearest predicted date (see
        `snap_map_dates`).
    units : str, default "mm w.e. day$^{-1}$"
        Units of the daily values.
    draws : xarray.DataArray or None, default None
        One draw per point from the predicted distribution (see
        `predictive_draws`), on the same grid as `truth`. If given, a Q-Q
        plot of the draws against the truth is added.

    Returns
    -------
    figures : dict[str, matplotlib.figure.Figure]
        ``"metric_maps"`` (per-cell RMSE/MAE/average std), ``"map_<date>"``
        (true/predicted/residual/std for each snapped date), ``"map_total"``
        (the same, totalled over all dates), ``"hexbin"`` (parity plot over
        every date and cell) and, if `draws` is given, ``"qq"`` (Q-Q plot of
        the draws against the truth, where the truth is defined).
    totals : dict[str, float]
        ``"total_gt_true"`` and ``"total_gt_pred"``: melt summed over all
        dates and cells where the truth is defined, in Gt.

    """
    cell_area = grid_cell_areas(truth.lon, truth.lat)
    totals = {
        "total_gt_true": total_mass_gt(truth, cell_area),
        "total_gt_pred": total_mass_gt(mean.where(truth.notnull()), cell_area),
    }
    times = pd.DatetimeIndex(truth.time.values)
    period = f"{times[0]:%Y-%m-%d} to {times[-1]:%Y-%m-%d} ({len(times)} dates)"

    figures = {
        "metric_maps": myplt.grid_metric_maps_plot(
            compute_grid_metric_maps(mean, std, truth), units=units
        )
    }
    for date in snap_map_dates(map_dates, times):
        label = f"{date:%Y-%m-%d}"
        figures[f"map_{label}"] = myplt.comparison_map_plot(
            truth.sel(time=date),
            mean.sel(time=date),
            std.sel(time=date),
            title=f"Surface melt {label}",
            units=units,
            cell_area=cell_area,
        )
    figures["map_total"] = myplt.comparison_map_plot(
        truth,
        mean,
        std,
        title=f"Surface melt total, {period}",
        units=units,
        cell_area=cell_area,
    )
    figures["hexbin"], _ = myplt.hexbin_parity_plot(
        truth.values,
        mean.values,
        units=units,
        totals_gt=(totals["total_gt_true"], totals["total_gt_pred"]),
        title=f"Surface melt, {period}",
    )
    if draws is not None:
        figures["qq"], _ = myplt.qq_plot(
            truth.values,
            draws.where(truth.notnull()).values,
            units=units,
            title=f"Surface melt, {period}",
            pred_label="Predictive draw",
        )
    return figures, totals


@hydra.main(version_base=None, config_path="../configs", config_name="inference")
def main(config: DictConfig) -> None:
    """Run inference with a trained ConvNP model and export predictions.

    Loads the run's configuration and trained model (downloading checkpoint
    files from Weights & Biases if they are not already cached locally),
    builds validation tasks for the requested sampling strategy, generates
    predictions on the full grid, writes them to a Zarr store, and
    optionally saves diagnostic plots.

    Parameters
    ----------
    config : DictConfig
        Hydra-composed run configuration (see ``src/ds_greenland/configs/``).
        ``config.inference`` holds the run-specific parameters:

        val_set : {"station", "random-land", "no-obs"}
            Task-generation strategy: real station locations, randomly
            sampled land locations, or no context observations at all.
        n_obs : int
            Number of context observations to sample per task when
            `val_set` is ``"random-land"``.
        run_ref : str
            W&B run reference (``"entity/project/run_id"``) the model and
            data processor were logged under.
        weights_filename : str
            Filename of the model weights checkpoint within the run's files.
        date_split : str
            Config key prefix (e.g. ``"test"``) used to look up
            ``{date_split}_start``/``{date_split}_end`` date-range bounds.
        every : int
            Stride used to subsample the date range (keep every `every`-th
            date).
        seed : int
            Random seed used for reproducible sampling of random-land
            locations and, when plotting, of PIT histogram dates.
        plot : bool
            If set, additionally saves an averaged-prediction plot and a PIT
            histogram plot and, for ``"hirham5"``/``"hirham5zarr"``, the
            melt figures of `melt_evaluation_figures` (per-cell metric maps,
            true/predicted/residual/std maps for each of `map_dates` and for
            the whole period, a hexbin parity plot and, for zero-inflated
            Gamma likelihoods, a Q-Q plot of predictive draws against the
            truth) and the true and predicted melt totals in Gt.
        map_dates : list[str]
            Dates for the melt maps, each snapped to the nearest predicted
            date (see `snap_map_dates`).
        log_wandb : bool
            If set, logs this inference as a W&B run in `wandb_project`,
            linked to the training run `run_ref` in both directions (see
            `~ds_greenland.utils.wandb_utils.init_eval_run` and
            `~ds_greenland.utils.wandb_utils.link_eval_run_to_source`): the
            inference settings, RMSE/MAE/mean-std summary metrics, output
            Zarr path and, if `plot` is set, the plots and melt totals.
        wandb_project : str
            W&B project for the inference run.
        wandb_entity : str | None
            W&B entity for the inference run; None uses the training run's.
        wandb_name : str | None
            Display name of the inference run; None lets W&B generate one.

    Returns
    -------
    None

    Raises
    ------
    ValueError
        If the configured data `source` is not one of ``"carra2"``,
        ``"hirham5"`` or ``"hirham5zarr"``; if no station locations
        remain after filtering to the model domain/land mask; or if
        `val_set` is not one of ``"station"``, ``"random-land"`` or
        ``"no-obs"``.

    """
    inference_config = config.inference
    run_ref = inference_config.run_ref
    weights_fn = inference_config.weights_filename
    n_obs = inference_config.n_obs
    val_set = inference_config.val_set
    date_split = inference_config.date_split
    every = inference_config.every
    seed = inference_config.seed
    plot = inference_config.plot
    map_dates = list(inference_config.map_dates)
    log_wandb = inference_config.log_wandb
    output_dir = inference_config.output_dir

    # Set up output folders
    run_id = run_ref.split("/")[-1]
    output_path = os.path.join(output_dir, run_id)
    savefolder = os.path.join(output_path, "test_results")
    figfolder = os.path.join(savefolder, "figures")
    if not os.path.exists(savefolder):
        os.makedirs(savefolder)
    if not os.path.exists(figfolder):
        os.makedirs(figfolder)

    source = config["data"]["source"]
    chunk_size = 100
    target_var = config["data"]["target_var_IDs"]
    context_delta_t = config["dataloader"]["context_delta_t"]

    # Initialize data loader
    data_loader: CARRA2DataLoader | HIRHAM5DataLoader | HIRHAM5ZarrDataLoader
    if source == "carra2":
        data_loader = CARRA2DataLoader(config)
        td = np.timedelta64(0, "ms")
    elif source == "hirham5":
        data_loader = HIRHAM5DataLoader(config)
        td = np.timedelta64(12, "h")  # offset 12hours
    elif source == "hirham5zarr":
        data_loader = HIRHAM5ZarrDataLoader(config)
        td = np.timedelta64(12, "h")
    else:
        raise ValueError(f"Unknown source: {source}")

    dates_start = config["data"][f"{date_split}_start"]
    dates_end = config["data"][f"{date_split}_end"]
    frequency = config["dataloader"]["frequency"]

    dates = pd.date_range(start=dates_start, end=dates_end, freq=frequency)[::every]
    dates = list(np.sort(dates + td).astype("datetime64[ns]"))

    # Locate data
    files_path = fetch_run_files(
        run_ref, [MODEL_CONFIG_FILE, DATA_PROCESSOR_CONFIG_FILE, weights_fn]
    )

    data_processor = DataProcessor(files_path)
    raw_ds, data_processor, task_loader = data_loader.get_dataproc_taskload(
        dates=dates, data_processor=data_processor
    )
    lsm = data_loader.load_aux_ds(resolution="bedmachine")

    model_config_file = os.path.join(files_path, MODEL_CONFIG_FILE)
    weights_file = os.path.join(files_path, weights_fn)

    model = load_wandb_model(
        data_processor, task_loader, model_config_file, weights_file
    )
    likelihood = model.config["likelihood"]

    eval_run = None
    if log_wandb:
        eval_run = init_eval_run(
            run_ref,
            job_type="inference",
            project=inference_config.wandb_project,
            entity=inference_config.wandb_entity,
            name=inference_config.wandb_name,
            run_config={
                "inference": to_plain(inference_config),
                "data": to_plain(config["data"]),
                "dataloader": to_plain(config["dataloader"]),
                "likelihood": likelihood,
            },
        )

    # Bernoulli-Gamma/mdn-zigamma predictions are zero-inflated (non-continuous): PIT
    # needs the zero-mass probability and Gamma (mixture) parameters, not just mean/std.
    # Must be a list: deepsensor's Model.predict mutates pred_params in place
    # (list.remove/.append) when "mixture_probs" is requested.
    pred_params = ["mean", "std"]
    if plot and likelihood == "bernoulli-gamma":
        pred_params += ["mixture_probs", "k", "scale"]
    elif plot and likelihood == "mdn-zigamma":
        n_slab_components = model.config["mixture_components"]
        pred_params += ["mixture_probs"]
        for component in range(n_slab_components):
            pred_params += [
                f"slab_probs_{component}",
                f"slab_k_{component}",
                f"slab_scale_{component}",
            ]

    # Determine delta_factor_context for context_sampling_with_delta
    if context_delta_t is None:
        delta_factor_context = [1] * len(config["data"]["context_var_IDs"])
    else:
        delta_factor_context = [len(group) for group in context_delta_t]

    weights_fn = weights_fn.split(".")[0]
    if val_set == "no-obs":
        val_tasks = task_loader(
            dates,
            context_sampling=context_sampling_with_delta(0, delta_factor_context),
            target_sampling="all",
        )

        # Predict
        logger.info("Starting prediction of %d tasks", len(val_tasks))
        val_pred = model.predict(
            val_tasks, X_t=raw_ds, X_t_mask=lsm, pred_params=pred_params
        )
        logger.info("Done")

        fname = f"{target_var}_{date_split}_{val_set}_e{every}_{weights_fn}_predictions"
        export_zarr(
            target_var,
            val_pred,
            raw_ds,
            savefolder,
            fname,
            source,
            chunk_size,
            config["data"]["data_path"],
        )
        logger.info("Saved")

    elif val_set == "random-land":
        logger.info("Starting task generation (%d)", len(dates))
        val_tasks = [
            task_loader(
                date,
                context_sampling=context_sampling_with_delta(
                    data_processor.map_coord_array(
                        du.sample_land_locations(
                            n_obs=n_obs,
                            lsm=lsm,
                            seed=(seed, i),
                        )
                    ),
                    delta_factor_context,
                ),
                target_sampling="all",
                datewise_deterministic=True,
            )
            for i, date in enumerate(dates)
        ]
        logger.info("Finished task generation")

        # Predict
        logger.info("Starting prediction of %d tasks", len(val_tasks))
        val_pred = model.predict(
            val_tasks, X_t=raw_ds, X_t_mask=lsm, pred_params=pred_params
        )
        logger.info("Done")

        fname = f"{target_var}_{date_split}_{val_set}_seed{seed}_e{every}_{weights_fn}_predictions"
        export_zarr(
            target_var,
            val_pred,
            raw_ds,
            savefolder,
            fname,
            source,
            chunk_size,
            config["data"]["data_path"],
        )
        logger.info("Saved")

    elif val_set == "station":
        # All station locations ever
        stn_file = config["data"]["station_locations_file"]
        stn_locs_df = pd.read_csv(stn_file)[
            ["latitude_last_valid", "longitude_last_valid"]
        ]  # get lat/lon only

        if source == "hirham5zarr":
            coords_file = os.path.sep.join(
                [config["data"]["data_path"], "coords_only.zarr"]
            )
            coords_ref = xr.open_zarr(coords_file, chunks="auto")
            xy_coords_ref = (coords_ref["x"], coords_ref["y"])
            lonlat_coords_ref = (coords_ref["lon"], coords_ref["lat"])

            rename_map = {"lon": "x", "lat": "y"}

            # subset based on lsm mask
            mask_reference = lsm.rename(rename_map)
            mask_reference = mask_reference.reindex(
                {"x": xy_coords_ref[0], "y": xy_coords_ref[1]}
            )
            mask_reference = mask_reference.assign_coords(
                lon=lonlat_coords_ref[0], lat=lonlat_coords_ref[1]
            )

            gdf_points = gpd.GeoDataFrame(
                stn_locs_df,
                crs="epsg:4326",
                geometry=gpd.points_from_xy(
                    stn_locs_df["longitude_last_valid"],
                    stn_locs_df["latitude_last_valid"],
                ),
            )

            # Drop stations outside the model domain before snapping to nearest grid cell.
            lon_min = float(lonlat_coords_ref[0].min().values)
            lon_max = float(lonlat_coords_ref[0].max().values)
            lat_min = float(lonlat_coords_ref[1].min().values)
            lat_max = float(lonlat_coords_ref[1].max().values)
            gdf_points = gdf_points.cx[lon_min:lon_max, lat_min:lat_max]

            # mask_reference is a DataArray; find_xy_for_points only uses
            # coords/dims present on both Dataset and DataArray, but its
            # signature currently only declares xr.Dataset.
            gdf_points = du.find_xy_for_points(mask_reference, gdf_points)

            gdf_points["mask_val"] = mask_reference.sel(
                x=xr.DataArray(gdf_points["x"].values, dims="points"),
                y=xr.DataArray(gdf_points["y"].values, dims="points"),
                method="nearest",
            ).values

            stn_locs_df_subset = gdf_points[gdf_points["mask_val"] == 1]
            if stn_locs_df_subset.empty:
                raise ValueError(
                    "No station locations remain after applying the land mask/domain filter."
                )

            raw_stn_locs = pd.DataFrame(
                {"lat": stn_locs_df_subset.y, "lon": stn_locs_df_subset.x}
            )
        else:
            # Non-zarr sources (hirham5, carra2): raw_ds has projected x/y coords renamed to lon/lat
            gdf_points = gpd.GeoDataFrame(
                stn_locs_df,
                crs="epsg:4326",
                geometry=gpd.points_from_xy(
                    stn_locs_df["longitude_last_valid"],
                    stn_locs_df["latitude_last_valid"],
                ),
            ).to_crs("epsg:3413")
            lon_min = float(raw_ds.lon.min().values)
            lon_max = float(raw_ds.lon.max().values)
            lat_min = float(raw_ds.lat.min().values)
            lat_max = float(raw_ds.lat.max().values)
            stn_locs_df_subset = gdf_points.cx[lon_min:lon_max, lat_min:lat_max]
            if stn_locs_df_subset.empty:
                raise ValueError(
                    "No station locations remain after filtering to the model domain."
                )
            raw_stn_locs = pd.DataFrame(
                {
                    "lat": stn_locs_df_subset.geometry.y,
                    "lon": stn_locs_df_subset.geometry.x,
                }
            )

        stn_locs = data_processor.map_coord_array(raw_stn_locs.to_numpy().transpose())

        # Create set of stnval tasks
        logger.info("Starting task generation (%d)", len(dates))
        val_tasks = task_loader(
            dates,
            context_sampling=context_sampling_with_delta(
                stn_locs, delta_factor_context
            ),
            target_sampling="all",
        )
        logger.info("Finished task generation")

        # Predict
        logger.info("Starting prediction of %d tasks", len(val_tasks))
        val_pred = model.predict(
            val_tasks, X_t=raw_ds, X_t_mask=lsm, pred_params=pred_params
        )
        logger.info("Done")

        fname = f"{target_var}_{date_split}_{val_set}_e{every}_{weights_fn}_predictions"
        export_zarr(
            target_var,
            val_pred,
            raw_ds,
            savefolder,
            fname,
            source,
            chunk_size,
            config["data"]["data_path"],
        )
        logger.info("Saved")

    else:
        raise ValueError(
            "Unknown val_set, should be one of [station, random-land, no-obs]"
        )

    # Skill metrics against the gridded truth
    pred_aligned, truth_aligned = xr.align(
        val_pred[target_var], raw_ds[target_var], join="inner"
    )
    metrics = compute_grid_metrics(
        pred_aligned["mean"], pred_aligned["std"], truth_aligned
    )
    logger.info("Metrics: %s", metrics)
    if eval_run is not None:
        eval_run.summary.update(
            {f"{date_split}/{k}/{target_var}": v for k, v in metrics.items()}
        )
        eval_run.config.update(
            {"output_zarr": os.path.join(savefolder, f"{fname}.zarr")}
        )

    # Averaged prediction plots
    if plot:
        date = pd.Timestamp(dates[0])
        task = next(t for t in val_tasks if t["time"] == date)
        _mean_da, raw_da = xr.align(
            val_pred[target_var]["mean"], raw_ds[target_var], join="inner"
        )
        fig, _ax = myplt.averaged_prediction_plot(
            raw_da,
            val_pred[target_var]["mean"],
            val_pred[target_var]["std"],
            cmap="viridis",
            task=task,
            dataproc=data_processor,
            highlight_negatives=True,
            plot_xc=True,
            crs=None,
        )
        fig.savefig(os.path.join(figfolder, f"{fname}_avgpred.png"))
        plt.close(fig) 
        if eval_run is not None:
            eval_run.log({"predictions/avgpred": wandb.Image(fig)})

        # PIT
        # Randomly select dates
        test_dates = [val_tasks[i]["time"] for i in range(len(val_tasks))]
        n_dates = min(len(test_dates), 30)
        np.random.seed(42)
        dates_plt = np.random.choice(test_dates, n_dates, replace=False)

        # Subselect and flatten datasets
        true_plt = raw_ds[target_var].sel(time=dates_plt).values.flatten()
        val_pred_plt = val_pred[target_var].sel(time=dates_plt)

        fig, _ = myplt.PIT_histogram(
            true_plt,
            val_pred_plt,
            likelihood=likelihood,
            n_slab_components=(
                model.config["mixture_components"]
                if likelihood == "mdn-zigamma"
                else None
            ),
        )

        fig.savefig(os.path.join(figfolder, f"{fname}_pit_histogram.png"))
        plt.close(fig)
        if eval_run is not None:
            eval_run.log({"predictions/pit_histogram": wandb.Image(fig)})

        # Melt maps, parity plot and Gt totals (HIRHAM5 grids only: they need
        # each cell's geographic lon/lat).
        if source in ("hirham5", "hirham5zarr"):
            data_path = config["data"]["data_path"]
            mean_geo, std_geo, truth_geo = (
                to_geographic_grid(da, source, data_path)
                for da in (
                    pred_aligned["mean"],
                    pred_aligned["std"],
                    truth_aligned,
                )
            )
            # Predictive draws for the Q-Q plot (zero-inflated Gamma models only).
            draws = predictive_draws(
                pred_aligned,
                likelihood,
                (
                    model.config["mixture_components"]
                    if likelihood == "mdn-zigamma"
                    else None
                ),
                seed=seed,
            )
            figures, totals = melt_evaluation_figures(
                mean_geo,
                std_geo,
                truth_geo,
                map_dates,
                draws=(
                    None
                    if draws is None
                    else to_geographic_grid(draws, source, data_path)
                ),
            )
            logger.info("Melt totals (Gt): %s", totals)
            for name, fig in figures.items():
                fig.savefig(os.path.join(figfolder, f"{fname}_{name}.png"))
                if eval_run is not None:
                    eval_run.log({f"predictions/{name}": wandb.Image(fig)})
                plt.close(fig)
            if eval_run is not None:
                eval_run.summary.update(
                    {f"{date_split}/{k}/{target_var}": v for k, v in totals.items()}
                )

    if eval_run is not None:
        link_eval_run_to_source(run_ref, eval_run, job_type="inference")
        eval_run.finish()


if __name__ == "__main__":
    main()
