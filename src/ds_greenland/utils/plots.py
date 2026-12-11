"""Plotting utilities for DeepSensor predictions and placement diagnostics.

Includes plots for comparing predicted vs. true fields (with uncertainty
and error), probability-integral-transform (PIT) and hexbin parity
diagnostics, and maps of acquisition-function values with new/existing
sensor placements over Greenland.
"""

from typing import Any, Literal, cast

import cartopy.crs as ccrs
import cartopy.feature as cf
import colorcet as cc
import deepsensor.plot as dsplt
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import xarray as xr
from cartopy.feature import ShapelyFeature
from cartopy.mpl.geoaxes import GeoAxes
from deepsensor.data.processor import DataProcessor
from deepsensor.data.task import Task
from matplotlib import colormaps
from matplotlib.axes import Axes
from matplotlib.collections import QuadMesh
from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator
from matplotlib.transforms import ScaledTranslation
from numpy.typing import ArrayLike, NDArray

from ds_greenland.utils.data import (
    find_lon_lat,
    load_greenland_shape,
    normalize_lons,
    points_in_polygons,
)
from ds_greenland.utils.metrics import (
    compute_pit_bernoulli_gamma,
    compute_pit_zigamma_mixture,
    melt_extent_km2,
)


def averaged_prediction_plot(
    truth_da: xr.DataArray,
    mean_da: xr.DataArray,
    std_da: xr.DataArray,
    cmap: str = "seismic",
    crs: ccrs.CRS | None = None,
    highlight_negatives: bool = False,
    task: Task | None = None,
    dataproc: DataProcessor | None = None,
    plot_xc: bool = False,
) -> tuple[Figure, NDArray[Any]]:
    """Plot time-averaged truth, prediction, uncertainty and error fields.

    Produces a 2x2 grid: ground truth, predicted mean, predicted uncertainty
    (std), and prediction error (mean - truth), each averaged over the
    ``time`` dimension. `mean_da` and `truth_da` are aligned (inner join)
    before computing the error.

    Parameters
    ----------
    truth_da : xarray.DataArray
        Ground truth field with a ``time`` dimension.
    mean_da : xarray.DataArray
        Predicted mean field with a ``time`` dimension.
    std_da : xarray.DataArray
        Predicted standard deviation field with a ``time`` dimension.
    cmap : str, default "seismic"
        Colormap used for the truth and (non-highlighted) mean plots.
    crs : cartopy.crs.CRS or None, default None
        If provided, subplots use this as their map projection and
        coastlines are drawn on every axis.
    highlight_negatives : bool, default False
        If True, the predicted mean is plotted with the ``"viridis"``
        colormap using the same color limits as the ground truth colorbar,
        which makes negative/out-of-range values easier to spot. If False,
        the mean is plotted with `cmap` using symmetric limits derived from
        both fields.
    task : deepsensor.data.task.Task or None, default None
        Task whose off-grid context locations are overlaid on the ground
        truth axis. Only used if `plot_xc` is True.
    dataproc : deepsensor.data.processor.DataProcessor or None, default None
        Data processor used to un-normalise context locations when plotting
        them. Only used if `plot_xc` is True.
    plot_xc : bool, default False
        If True, overlay `task`'s off-grid context locations on the ground
        truth axis.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and a flattened array of its 4 :class:`~matplotlib.axes.Axes`
        (or ``GeoAxes`` if `crs` is given), in the order
        ``[truth, mean, std, error]``.

    """
    mean_da, truth_da = xr.align(mean_da, truth_da, join="inner")
    # Calculate prediction errors
    err_da = mean_da - truth_da

    # Set up subplots
    if crs is None:
        fig, axes = plt.subplots(
            nrows=2, ncols=2, figsize=(10, 5), layout="constrained"
        )
    else:
        fig, axes = plt.subplots(
            subplot_kw={"projection": crs},
            nrows=2,
            ncols=2,
            figsize=(10, 5),
            layout="constrained",
        )
    axes = axes.flatten()
    # Title
    date_min = pd.Timestamp(truth_da.time.values.min()).strftime("%Y-%m-%d")
    date_max = pd.Timestamp(truth_da.time.values.max()).strftime("%Y-%m-%d")
    fig.suptitle(f"{truth_da.name} predictions ({date_min} - {date_max} average)")

    vmin = min(
        mean_da.mean(dim="time").min().compute(),
        truth_da.mean(dim="time").min().compute(),
    )
    vmax = max(
        mean_da.mean(dim="time").max().compute(),
        truth_da.mean(dim="time").max().compute(),
    )

    maxabs = np.max(np.abs([vmin, vmax]))
    var_clim = (-maxabs, maxabs)

    # Plot ground truth
    im_ratio = truth_da.shape[1] / truth_da.shape[2]
    img_truth = truth_da.mean(dim="time").plot(  # type: ignore[call-arg]
        ax=axes[0],
        cmap=cmap,
        vmin=var_clim[0],
        vmax=var_clim[1],
        cbar_kwargs={"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None},
    )
    axes[0].set_title(f"{truth_da.name}")

    # Plot predicted mean
    if not highlight_negatives:
        mean_da.mean(dim="time").plot(  # type: ignore[call-arg]
            ax=axes[1],
            cmap=cmap,
            vmin=var_clim[0],
            vmax=var_clim[1],
            cbar_kwargs={"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None},
        )
    else:
        # DataArray.plot()'s `cmap` also accepts a Colormap instance (not just
        # a name); use a separate variable since `cmap` is typed as `str`.
        highlight_cmap = plt.get_cmap("viridis").copy()
        # highlight_cmap.set_under('orange')
        norm = plt.Normalize(img_truth.colorbar.vmin, img_truth.colorbar.vmax)
        mean_da.mean(dim="time").plot(  # type: ignore[call-arg]
            ax=axes[1],
            vmin=img_truth.colorbar.vmin,
            vmax=img_truth.colorbar.vmax,
            cmap=highlight_cmap,
            norm=norm,
            cbar_kwargs={"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None},
        )
    axes[1].set_title("ConvNP mean")

    # Plot predicted uncertainty
    std_da.mean(dim="time").plot(  # type: ignore[call-arg]
        ax=axes[2],
        #    vmin=0.,
        cmap="Greys",
        cbar_kwargs={"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None},
    )
    axes[2].set_title("ConvNP uncertainty (std)")

    # Plot prediction error
    err_da.mean(dim="time").plot(  # type: ignore[call-arg]
        ax=axes[3],
        cmap="seismic",  # "RdBu_r"
        cbar_kwargs={"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None},
    )
    axes[3].set_title("ConvNP error")

    # Plot context locations on ground truth plot
    if plot_xc:
        dsplt.offgrid_context(
            axes[0],
            task,
            dataproc,
            s=3,
            markers="x",
            linewidths=0.5,
            colors="green",
            add_legend=False,
        )

    if crs is not None:
        for ax in axes:
            ax.coastlines(linewidth=0.5)

    return fig, axes


def uncertainty_decomposition_plot(
    epistemic_std_da: xr.DataArray,
    aleatoric_std_da: xr.DataArray,
    cmap: str = "Greys",
    crs: ccrs.CRS | None = None,
) -> tuple[Figure, NDArray[Any]]:
    """Plot time-averaged epistemic and aleatoric predictive-uncertainty maps.

    Companion to :func:`averaged_prediction_plot`, for models exposing an
    epistemic/aleatoric variance decomposition (e.g.
    :class:`ds_greenland.models.mdn.MDNZIGammaConvNP`). Both panels share the same color
    scale so their magnitudes are directly comparable.

    Parameters
    ----------
    epistemic_std_da : xarray.DataArray
        Epistemic component of the predictive standard deviation, with a ``time``
        dimension (e.g. ``ds_greenland.utils.model.add_uncertainty_decomposition``'s
        ``"epistemic_std"`` output).
    aleatoric_std_da : xarray.DataArray
        Aleatoric component of the predictive standard deviation, same shape as
        `epistemic_std_da`.
    cmap : str, default "Greys"
        Colormap used for both panels.
    crs : cartopy.crs.CRS or None, default None
        If provided, subplots use this as their map projection and coastlines are
        drawn on every axis.

    Returns
    -------
    tuple[matplotlib.figure.Figure, numpy.ndarray]
        The figure and a flattened array of its 2 :class:`~matplotlib.axes.Axes`
        (or ``GeoAxes`` if `crs` is given), in the order ``[epistemic, aleatoric]``.

    """
    subplot_kw = {"projection": crs} if crs is not None else None
    fig, axes = plt.subplots(
        nrows=1, ncols=2, figsize=(10, 4), layout="constrained", subplot_kw=subplot_kw
    )

    ep_max = float(epistemic_std_da.mean(dim="time").max().compute().values)
    al_max = float(aleatoric_std_da.mean(dim="time").max().compute().values)
    vmax = max(ep_max, al_max)
    im_ratio = epistemic_std_da.shape[-2] / epistemic_std_da.shape[-1]
    cbar_kwargs = {"fraction": 0.046 * im_ratio, "pad": 0.04, "label": None}

    epistemic_std_da.mean(dim="time").plot(  # type: ignore[call-arg]
        ax=axes[0], cmap=cmap, vmin=0.0, vmax=vmax, cbar_kwargs=cbar_kwargs
    )
    axes[0].set_title("Epistemic uncertainty (std)")

    aleatoric_std_da.mean(dim="time").plot(  # type: ignore[call-arg]
        ax=axes[1], cmap=cmap, vmin=0.0, vmax=vmax, cbar_kwargs=cbar_kwargs
    )
    axes[1].set_title("Aleatoric uncertainty (std)")

    if crs is not None:
        for ax in axes:
            ax.coastlines(linewidth=0.5)

    return fig, axes


def PIT_histogram(
    truth: NDArray[np.floating],
    val_pred: xr.Dataset,
    likelihood: str,
    n_slab_components: int | None = None,
    **kwargs: Any,
) -> tuple[Figure, Axes]:
    """Plot a probability integral transform (PIT) histogram.

    Computes PIT values for the (flattened, NaN-masked) predictions and
    plots their histogram against the uniform density expected for a
    well-calibrated model.

    Parameters
    ----------
    truth : NDArray[np.floating]
        True values, broadcastable/indexable in the same flattened order as
        `val_pred`'s data variables.
    val_pred : xarray.Dataset
        Predictive distribution parameters. Must contain a ``"mean"`` and
        ``"std"`` variable; if `likelihood` is ``"bernoulli-gamma"`` it must
        also contain ``"mixture_probs_0"``, ``"k"`` and ``"scale"``; if
        `likelihood` is ``"mdn-zigamma"`` it must also contain
        ``"mixture_probs_0"`` and, for each ``i`` in ``range(n_slab_components)``,
        ``"slab_probs_{i}"``, ``"slab_k_{i}"`` and ``"slab_scale_{i}"`` (see
        :func:`ds_greenland.models.mdn.install_mdn_zigamma_likelihood`, which attaches
        the ``pred_params`` accessors these come from).
    likelihood : str
        Predictive likelihood family. If ``"bernoulli-gamma"``, PIT values are
        computed with :func:`~ds_greenland.utils.metrics.compute_pit_bernoulli_gamma`
        to account for the point mass at zero. If ``"mdn-zigamma"``, PIT values
        are computed with
        :func:`~ds_greenland.utils.metrics.compute_pit_zigamma_mixture`, the
        ``K``-component-mixture generalisation of the same construction.
        Otherwise a Normal CDF (``scipy.stats.norm.cdf``) is used with
        `val_pred`'s mean/std.
    n_slab_components : int or None, default=None
        Number of Gamma mixture components ``K`` (the model's
        ``mixture_components`` config value). Required if `likelihood` is
        ``"mdn-zigamma"``; ignored otherwise.
    **kwargs : Any
        Accepted for interface compatibility but currently unused.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and axis containing the PIT histogram.

    Raises
    ------
    ValueError
        If `likelihood` is ``"mdn-zigamma"`` and `n_slab_components` is ``None``.

    """
    pred_mean_plt_all = val_pred["mean"].values.flatten()
    pred_std_plt = val_pred["std"].values.flatten()
    valid = ~np.isnan(pred_mean_plt_all)
    pred_mean_plt = pred_mean_plt_all[valid]
    pred_std_plt = pred_std_plt[valid]
    true_plt = truth[valid]

    # PIT histogram (area weighted)
    # Compute PIT values
    if likelihood == "bernoulli-gamma":
        # Zero-inflated (non-continuous) predictive distribution: PIT must
        # account for the point mass at zero, not just mean/std.
        p_zero_plt = val_pred["mixture_probs_0"].values.flatten()[valid]
        k_plt = val_pred["k"].values.flatten()[valid]
        scale_plt = val_pred["scale"].values.flatten()[valid]
        pit_values = compute_pit_bernoulli_gamma(true_plt, p_zero_plt, k_plt, scale_plt)
    elif likelihood == "mdn-zigamma":
        # Also zero-inflated, but with a K-component Gamma "slab" (rather than a
        # single Gamma) -- account for both the point mass at zero and the mixture.
        if n_slab_components is None:
            raise ValueError(
                "PIT_histogram requires `n_slab_components` (the model's "
                "`mixture_components` K) when likelihood='mdn-zigamma'."
            )
        p_zero_plt = val_pred["mixture_probs_0"].values.flatten()[valid]
        pi_plt = np.stack(
            [
                val_pred[f"slab_probs_{i}"].values.flatten()[valid]
                for i in range(n_slab_components)
            ]
        )
        k_plt = np.stack(
            [
                val_pred[f"slab_k_{i}"].values.flatten()[valid]
                for i in range(n_slab_components)
            ]
        )
        scale_plt = np.stack(
            [
                val_pred[f"slab_scale_{i}"].values.flatten()[valid]
                for i in range(n_slab_components)
            ]
        )
        pit_values = compute_pit_zigamma_mixture(
            true_plt, p_zero_plt, pi_plt, k_plt, scale_plt
        )
    else:
        pit_values = sp.stats.norm.cdf(true_plt, loc=pred_mean_plt, scale=pred_std_plt)
    # Plot
    fig, ax = plt.subplots()
    ax.hist(pit_values, bins=100, range=(0, 1), density=True, label="ConvNP model")
    ax.set_xlabel("Probability integral transform")
    ax.set_ylabel("Density")
    ax.set_title("PIT histogram")
    ax.grid()
    # Plot uniform line
    ax.axhline(1.0, color="k", linestyle="--")

    return fig, ax


def hexbin_parity_plot(
    x: ArrayLike,
    y: ArrayLike,
    color_threshold: float = 1e5,
    units: str | None = None,
    totals_gt: tuple[float, float] | None = None,
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot a hexbin parity (predicted vs. true) diagram with a 1:1 line.

    Follows MeltEmulation's ``plot_pred_vs_target_density``
    (https://github.com/eschlager/MeltEmulation/): bins holding more than
    `color_threshold` points (e.g. the many zero-melt points) are drawn in
    black and left out of the colour scale, so it resolves the rest, and the
    RMSE and MAE are written in the lower-right corner. The RMSE is pooled
    over all points, not per grid cell as in
    :func:`ds_greenland.utils.metrics.compute_grid_metrics`.

    Parameters
    ----------
    x : array-like
        True values, plotted on the x-axis. Flattened; pairs where `x` or `y`
        is NaN are skipped.
    y : array-like
        Predicted values, plotted on the y-axis, same size as `x`.
    color_threshold : float, default 1e5
        Bin count above which bins are drawn in black.
    units : str or None, default None
        Units of the values, added to the axis labels.
    totals_gt : tuple[float, float] or None, default None
        ``(true, predicted)`` totals in Gt, written in the upper-left corner.
    title : str or None, default None
        Title of the plot.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and axis containing the hexbin plot, with equal aspect
        ratio and a black bisecting (1:1) line.

    """
    true_vals = np.asarray(x, dtype=float).ravel()
    pred_vals = np.asarray(y, dtype=float).ravel()
    valid = ~(np.isnan(true_vals) | np.isnan(pred_vals))
    true_vals, pred_vals = true_vals[valid], pred_vals[valid]

    fig, ax = plt.subplots()
    hb = ax.hexbin(
        true_vals,
        pred_vals,
        gridsize=50,
        bins="log",
        cmap=colormaps["RdYlBu_r"].with_extremes(over="black"),
        linewidths=(0,),  # type: ignore[arg-type]
        mincnt=1,
        vmin=1,
    )
    # Scale the colours to the bins up to the threshold; those above are
    # drawn in the colormap's "over" colour (black).
    counts = np.asarray(hb.get_array())
    above = counts > color_threshold
    if above.any():
        below = counts[~above]
        hb.set_clim(vmin=1, vmax=below.max() if below.size else color_threshold)
    fig.colorbar(
        hb,
        ax=ax,
        extend="max" if above.any() else "neither",
        label=f"bin count (≤ {int(color_threshold)})",
    )
    suffix = f" ({units})" if units else ""
    ax.set_xlabel(f"True{suffix}")
    ax.set_ylabel(f"Pred.{suffix}")
    if title:
        ax.set_title(title)

    err = pred_vals - true_vals
    _corner_text(
        ax,
        [
            f"RMSE (pooled): {np.sqrt(np.mean(err**2)):.2f}",
            f"MAE: {np.mean(np.abs(err)):.2f}",
        ],
    )
    if totals_gt is not None:
        ax.text(
            0.02,
            0.98,
            f"True: {totals_gt[0]:,.0f} Gt\nPred.: {totals_gt[1]:,.0f} Gt",
            transform=ax.transAxes,
            ha="left",
            va="top",
        )

    # Manage limits and aspect ratio
    lims = [
        np.min([ax.get_xlim(), ax.get_ylim()]),  # min of both axes
        np.max([ax.get_xlim(), ax.get_ylim()]),  # maxes of both axes
    ]
    # Plot bisecting 1:1 line
    ax.plot(lims, lims, "k-", alpha=0.4, zorder=0)
    ax.set_aspect("equal")
    ax.set_xlim(lims)  # type: ignore[arg-type]
    ax.set_ylim(lims)  # type: ignore[arg-type]

    return fig, ax


def qq_plot(
    true: ArrayLike,
    pred: ArrayLike,
    units: str | None = None,
    title: str | None = None,
    pred_label: str = "Pred.",
) -> tuple[Figure, Axes]:
    """Plot a quantile-quantile (Q-Q) diagram of predicted vs. true values.

    Compares the two distributions, not paired values: each point is the
    same quantile of `true` (x) and of `pred` (y), so points below the 1:1
    line at the top mean the predictions' upper tail is too low. Quantiles
    run from 0 to 99% in 1% steps, then in denser steps up to 99.999%, to
    resolve the upper tail; the 99% and 99.9% points are labelled.

    Parameters
    ----------
    true : array-like
        True values. Flattened; NaNs are skipped.
    pred : array-like
        Predicted values (e.g. draws from the predictive distribution).
        Flattened; NaNs are skipped. Need not be the same size as `true`.
    units : str or None, default None
        Units of the values, added to the axis labels.
    title : str or None, default None
        Title of the plot.
    pred_label : str, default "Pred."
        Name of the predicted values in the y-axis label.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and axis, with equal aspect ratio and a 1:1 line.

    """
    true_vals = np.asarray(true, dtype=float).ravel()
    pred_vals = np.asarray(pred, dtype=float).ravel()
    true_vals = true_vals[~np.isnan(true_vals)]
    pred_vals = pred_vals[~np.isnan(pred_vals)]

    probs = np.concatenate([np.linspace(0, 0.99, 100), 1 - np.logspace(-2, -5, 31)[1:]])
    true_q = np.quantile(true_vals, probs)
    pred_q = np.quantile(pred_vals, probs)

    fig, ax = plt.subplots()
    ax.plot(true_q, pred_q, "o", markersize=3)
    for p in (0.99, 0.999):
        i = int(np.argmin(np.abs(probs - p)))
        ax.annotate(
            f"{p:.1%}",
            (true_q[i], pred_q[i]),
            xytext=(5, -10),
            textcoords="offset points",
            fontsize=8,
        )
    lims = [min(true_q[0], pred_q[0]), max(true_q[-1], pred_q[-1])]
    ax.plot(lims, lims, "k-", alpha=0.4, zorder=0)
    ax.set_aspect("equal")
    ax.set_xlim(lims)  # type: ignore[arg-type]
    ax.set_ylim(lims)  # type: ignore[arg-type]

    suffix = f" ({units})" if units else ""
    ax.set_xlabel(f"True quantiles{suffix}")
    ax.set_ylabel(f"{pred_label} quantiles{suffix}")
    if title:
        ax.set_title(title)
    return fig, ax


def new_placements_plot_xy(
    acqfn_da: xr.DataArray,
    newplace_df: pd.DataFrame,
    Xc_df: pd.DataFrame,
    cmap: str = "Greys",
    title: str | None = None,
) -> tuple[Figure, Axes]:
    """Plot the acquisition function (in x/y index space) with placements.

    Plots the first iteration's acquisition function values (averaged over
    ``time``) as an image, without geographic coordinates or axes ticks, and
    overlays new and existing placement locations.

    Parameters
    ----------
    acqfn_da : xarray.DataArray
        Acquisition function values with ``iteration`` and ``time``
        dimensions. Only ``iteration == 0`` is plotted.
    newplace_df : pandas.DataFrame
        New placement coordinates, with 2 columns (e.g. y, x), plotted as
        green ``"+"`` markers.
    Xc_df : pandas.DataFrame
        Existing placement coordinates, with 2 columns, plotted as black
        ``"x"`` markers.
    cmap : str, default "Greys"
        Colormap for the acquisition function image.
    title : str or None, default None
        Title placed above the plot.

    Returns
    -------
    tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]
        The figure and axis containing the plot.

    """
    fig, ax = plt.subplots(layout="constrained")

    plot_da = acqfn_da.sel(iteration=0).mean(dim="time")
    vmax = float(plot_da.max().compute())
    vmin = float(plot_da.min().compute())
    plot_da.plot(  # type: ignore[call-arg]
        ax=ax,
        cmap=cmap,
        vmax=vmax,
        vmin=vmin,
        add_colorbar=True,
        center=False,
        cbar_kwargs={"label": "Acquisition function value"},
    )
    ax.set_title(title, pad=10)  # type: ignore[arg-type]

    ax.scatter(  # type: ignore[misc]
        *newplace_df.values.T[::-1], marker="+", s=20**2, c="g", label="New placements"
    )
    ax.scatter(  # type: ignore[misc]
        *Xc_df.values.T[::-1], marker="x", s=10**2, c="k", label="Existing placements"
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.05), ncol=2)

    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)

    return fig, ax


def plot_greenland_only(
    gris_data: xr.DataArray,
    newplace_df: pd.DataFrame | None = None,
    existing_df: pd.DataFrame | None = None,
    ax: GeoAxes | None = None,
    masked: bool = True,
    ocean_color: str | None = "white",
    gridlines: bool = False,
    pcolormesh_kwargs: dict[str, Any] | None = None,
    newplace_kwargs: dict[str, Any] | None = None,
) -> tuple[GeoAxes, QuadMesh]:
    """Plot a 2D field over Greenland only, on a north-polar stereographic map.

    Modified from: https://github.com/eschlager/MeltEmulation/

    Masks `gris_data` to the Greenland land polygon (from Natural Earth),
    draws the Greenland outline and (optionally) the ocean, and overlays new
    and existing placement locations annotated with their (1-indexed) row
    number.

    Parameters
    ----------
    gris_data : xarray.DataArray
        2D field (e.g. ``lat``/``lon`` or ``y``/``x``) to plot.
    newplace_df : pandas.DataFrame or None, default None
        New placement locations, indexed as ``(lat, lon)`` pairs (row order
        matches ``.values``), plotted as red ``"+"`` markers (unless
        restyled via `newplace_kwargs`) and annotated with ``index + 1``.
        If None, no new placements are drawn.
    existing_df : pandas.DataFrame or None, default None
        Existing placement locations, indexed as ``(lat, lon)`` pairs,
        plotted as black ``"x"`` markers. If None, none are drawn.
    ax : cartopy.mpl.geoaxes.GeoAxes or None, default None
        Axis to plot on. If None, a new figure and
        :class:`~cartopy.crs.NorthPolarStereo` axis are created.
    masked : bool, default True
        If True, mask out data outside the Greenland polygon before
        plotting.
    ocean_color : str or None, default "white"
        Facecolor for the ocean feature. If None, the ocean is left
        transparent.
    gridlines : bool, default False
        If True, draw latitude/longitude gridlines.
    pcolormesh_kwargs : dict[str, Any] or None, default None
        Extra keyword arguments forwarded to ``ax.pcolormesh`` (e.g.
        ``cmap``, ``vmin``, ``vmax``). None uses matplotlib's defaults.
    newplace_kwargs : dict[str, Any] or None, default None
        Extra keyword arguments forwarded to the new-placements
        ``ax.scatter`` call (e.g. ``marker``, ``c``, ``s``, ``edgecolors``),
        overriding the default red ``"+"`` style. None keeps the default.

    Returns
    -------
    tuple[cartopy.mpl.geoaxes.GeoAxes, matplotlib.collections.QuadMesh]
        The axis plotted on, and the ``pcolormesh`` mappable (useful for
        building a shared colorbar).

    Raises
    ------
    ValueError
        If `gris_data` is not 2D, or if its lon/lat coordinate shapes do not
        match its data shape.

    """
    # Modified from: https://github.com/eschlager/MeltEmulation/
    ds = gris_data

    if ds.ndim != 2:
        raise ValueError("Expected a 2D field (lat,lon or y,x).")

    lon, lat = find_lon_lat(ds)

    # If lon/lat are 1D, make meshgrid
    Lon: NDArray[np.floating] | xr.DataArray
    if lon.ndim == 1 and lat.ndim == 1:
        Lon, Lat = np.meshgrid(lon, lat)
    elif lon.shape == ds.shape and lat.shape == ds.shape:
        Lon, Lat = lon, np.array(lat)
    else:
        raise ValueError(
            f"lon/lat shapes {lon.shape},{lat.shape} do not match data shape {ds.shape}"
        )

    # Normalize longitudes to -180..180 to match Natural Earth polygons
    Lon = normalize_lons(Lon)
    # load Greenland shapely geometry
    greenland_geom = load_greenland_shape(resolution="50m")

    # Create mask of points inside Greenland polygons (using cell centers)
    inside_mask = points_in_polygons(Lon, Lat, greenland_geom)

    # Mask the data outside Greenland
    data = ds.values
    if masked:
        data = np.ma.array(data, mask=~inside_mask)

    # Plot
    display_crs = ccrs.NorthPolarStereo(central_longitude=-40)
    data_crs = ccrs.PlateCarree()

    if ax is None:
        fig = plt.figure(figsize=(8, 10), frameon=False)
        ax = fig.add_subplot(1, 1, 1, projection=display_crs)
        plt.axis("off")

    # Make ocean white if not None, otherwise default is transparent!
    if ocean_color is not None:
        ax.add_feature(cf.OCEAN.with_scale("50m"), facecolor=ocean_color, zorder=0)
    # Fill Greenland with light gray (use ShapelyFeature for correct reprojection)
    greenland_feature = ShapelyFeature(
        [greenland_geom],
        crs=ccrs.PlateCarree(),
        facecolor="lightgray",
        edgecolor="black",
        linewidth=0.5,
        zorder=3,
    )
    ax.add_feature(greenland_feature)

    # Set a Greenland-focused extent in lon/lat
    ax.set_extent((-55, -25, 58, 85), crs=ccrs.PlateCarree())

    # Latitude gridlines visible
    if gridlines:
        ax.gridlines(
            crs=ccrs.PlateCarree(),
            draw_labels=False,
            linewidth=1,
            color="gray",
            alpha=0.7,
            linestyle="--",
        )

    if newplace_df is not None:
        ax.scatter(
            *newplace_df.values.T[::-1],
            transform=data_crs,
            **{
                "marker": "+",
                "s": 3**2,
                "c": "r",
                "zorder": 5,
                "label": "New placements",
                **(newplace_kwargs or {}),
            },
        )
        # annotate new placements with their row index
        for row_idx, (lat_val, lon_val) in zip(
            newplace_df.index, newplace_df.values, strict=True
        ):
            ax.text(
                lon_val,
                lat_val,
                str(row_idx + 1),
                transform=data_crs,
                color="r",
                fontsize=6,
                fontweight="bold",
                zorder=6,
                ha="left",
                va="bottom",
            )
    if existing_df is not None:
        ax.scatter(
            *existing_df.values.T[::-1],
            transform=data_crs,
            marker="x",
            s=3**2,
            c="k",
            zorder=5,
            label="Existing placements",
        )

    pcm = ax.pcolormesh(
        Lon,
        Lat,
        data,
        transform=data_crs,
        shading="auto",
        rasterized=True,
        zorder=4,
        **(pcolormesh_kwargs or {}),
    )

    return ax, pcm


def grid_metric_maps_plot(
    maps: xr.Dataset,
    units: str = "mm w.e. day$^{-1}$",
    value_lims: dict[str, tuple[float | None, float | None]] | None = None,
) -> Figure:
    """Plot per-grid-cell RMSE, MAE and average predictive std side by side.

    Each panel is a Greenland map (see `plot_greenland_only`) with its own
    colour bar and its spatial mean in the title. By default each colour
    scale runs from 0 to the map's maximum; fixed limits can be set per
    metric via `value_lims`, with an arrow on the colour bar where the data
    goes beyond them.

    Parameters
    ----------
    maps : xarray.Dataset
        ``"rmse"``, ``"mae"`` and ``"avgstd"`` maps, as returned by
        :func:`ds_greenland.utils.metrics.compute_grid_metric_maps`, with 2D
        geographic ``lon``/``lat`` coordinates.
    units : str, default "mm w.e. day$^{-1}$"
        Units of the maps, shown in the colour bar labels.
    value_lims : dict[str, tuple[float or None, float or None]] or None, default None
        Fixed ``(min, max)`` colour limits keyed by metric name (e.g.
        ``{"rmse": (0, 5)}``); either end may be None to keep the default
        there. Metrics not listed use the default (0 to the maximum).

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the three maps.

    """
    panels = {
        "rmse": ("RMSE", "viridis"),
        "mae": ("MAE", "viridis"),
        "avgstd": ("Average std", "Blues"),
    }
    fig, axes = plt.subplots(
        1,
        len(panels),
        figsize=(15, 7),
        subplot_kw={"projection": ccrs.NorthPolarStereo(central_longitude=-40)},
        layout="constrained",
    )
    for ax, (name, (label, cmap)) in zip(axes, panels.items(), strict=True):
        da = maps[name]
        vmin, vmax, extend = _get_value_limits(
            0.0, float(da.max()), (value_lims or {}).get(name)
        )
        ax, pcm = plot_greenland_only(
            da, ax=ax, pcolormesh_kwargs={"cmap": cmap, "vmin": vmin, "vmax": vmax}
        )
        fig.colorbar(
            pcm,
            ax=ax,
            orientation="horizontal",
            extend=extend,
            label=f"{label} ({units})",
        )
        ax.set_title(f"{label} (mean {float(da.mean()):.2f})")
        ax.set_axis_off()
    return fig


def _corner_text(ax: Axes, lines: list[str]) -> None:
    """Write `lines` in the lower-right corner of `ax`, first line on top."""
    if lines:
        ax.text(
            1.0,
            0.0,
            "\n".join(lines),
            transform=ax.transAxes,
            ha="right",
            va="bottom",
            zorder=7,
        )


def comparison_map_plot(
    true: xr.DataArray,
    pred: xr.DataArray,
    std: xr.DataArray,
    title: str = "",
    units: str = "mm w.e. day$^{-1}$",
    total_units: str = "mm w.e.",
    cell_area: xr.DataArray | None = None,
    melt_threshold: float = 1.0,
    value_lim: tuple[float | None, float | None] | None = None,
    residual_max: float | None = None,
    std_max: float | None = None,
    join_colorbar: bool = True,
) -> Figure:
    """Plot true | predicted | residual | std maps for one date or a period.

    Ported from MeltEmulation's ``plot_map``
    (https://github.com/eschlager/MeltEmulation/), with an extra panel for
    the predictive std.

    - True and predicted share a colormap. By default they also share one
      colour scale and colour bar, over both maps' combined min to max; with
      ``join_colorbar=False`` each has its own colour bar, over its own
      map's min to max. `value_lim` fixes the scale(s).
    - The residual (predicted - true) is on a ``seismic`` scale symmetric
      about 0, up to the largest absolute residual (or `residual_max`). Blue
      and red markers above its colour bar show the residual's min and max.
    - Text in the lower-right corners: median and IQR of the values above
      `melt_threshold` (if more than 100 of them) and the melt extent (if
      `cell_area` is given) on the true and predicted maps; RMSE, MAE and
      MBE on the residual map.

    If the inputs have a ``time`` dimension, the true, predicted and
    residual maps show totals over time (in `total_units`) and the std map
    its mean over time; the corner statistics are always computed from the
    daily values (RMSE etc. pooled over every date and grid cell), as in
    ``plot_map``.

    Parameters
    ----------
    true, pred, std : xarray.DataArray
        Ground truth, predicted mean and predicted std, on the same grid
        with 2D geographic ``lon``/``lat`` coordinates, either 2D (one
        date) or with a ``time`` dimension. `std` is masked to where `true`
        is defined.
    title : str, default ""
        Figure title (e.g. the date).
    units : str, default "mm w.e. day$^{-1}$"
        Units of the daily values.
    total_units : str, default "mm w.e."
        Units of the totals over time, used when the inputs have a ``time``
        dimension.
    cell_area : xarray.DataArray or None, default None
        Cell areas in m² (see :func:`ds_greenland.utils.metrics.grid_cell_areas`),
        used for the melt extent. If None, no melt extent is shown.
    melt_threshold : float, default 1.0
        Value above which a cell counts as melting, for the median, IQR and
        melt extent.
    value_lim : tuple[float or None, float or None] or None, default None
        Fixed ``(min, max)`` colour limits for the true and predicted maps;
        either end may be None to keep the data's own there.
    residual_max : float or None, default None
        Fixed maximum absolute value of the residual colour scale.
    std_max : float or None, default None
        Fixed maximum of the std colour scale (otherwise its max; it always
        starts at 0).
    join_colorbar : bool, default True
        If True, the true and predicted maps share one colour scale and one
        colour bar; if False, each has its own scale and colour bar.

    Returns
    -------
    matplotlib.figure.Figure
        The figure with the four maps.

    """
    std = std.where(true.notnull())
    daily_true, daily_pred = true, pred
    if "time" in true.dims:
        true = true.sum(dim="time", skipna=False)
        pred = pred.sum(dim="time", skipna=False)
        std = std.mean(dim="time")
        map_units, std_label = total_units, "Average std"
    else:
        map_units, std_label = units, "Std"

    fig, axes = plt.subplots(
        1,
        4,
        figsize=(16, 6),
        subplot_kw={"projection": ccrs.NorthPolarStereo(central_longitude=-40)},
        layout="constrained",
    )
    ax_true, ax_pred, ax_res, ax_std = axes
    for ax in axes:
        ax.set_axis_off()

    # True and predicted
    cmap = ListedColormap(cc.linear_kryw_5_100_c67[::-1])
    ranges = [
        (float(true.min()), float(true.max())),
        (float(pred.min()), float(pred.max())),
    ]
    if join_colorbar:
        joint = (min(r[0] for r in ranges), max(r[1] for r in ranges))
        ranges = [joint, joint]
    meshes = []
    for ax, da, label, (lo, hi) in zip(
        (ax_true, ax_pred), (true, pred), ("True", "Predicted"), ranges, strict=True
    ):
        vmin, vmax, extend = _get_value_limits(lo, hi, value_lim)
        _, pcm = plot_greenland_only(
            da, ax=ax, pcolormesh_kwargs={"cmap": cmap, "vmin": vmin, "vmax": vmax}
        )
        ax.set_title(label)
        meshes.append((pcm, extend))
    if join_colorbar:
        pcm, extend = meshes[0]
        fig.colorbar(
            pcm,
            ax=[ax_true, ax_pred],
            orientation="horizontal",
            extend=extend,
            label=map_units,
            # Spanning two maps, half the length keeps it the same size as
            # the single-map colour bars, centred under both maps.
            shrink=0.5,
        )
    else:
        for ax, (pcm, extend) in zip((ax_true, ax_pred), meshes, strict=True):
            fig.colorbar(
                pcm, ax=ax, orientation="horizontal", extend=extend, label=map_units
            )

    # Residual
    residual = pred - true
    res_min, res_max = float(residual.min()), float(residual.max())
    absdiff = (
        max(abs(res_min), abs(res_max), 0.1) if residual_max is None else residual_max
    )
    margin = 0.02 * 2 * absdiff
    norm = TwoSlopeNorm(vmin=-absdiff - margin, vcenter=0, vmax=absdiff + margin)
    _, pcm = plot_greenland_only(
        residual, ax=ax_res, pcolormesh_kwargs={"cmap": "seismic", "norm": norm}
    )
    ax_res.set_title("Residual (pred. - true)")
    _, _, extend = _get_value_limits(res_min, res_max, (-absdiff, absdiff))
    cbar = fig.colorbar(
        pcm, ax=ax_res, orientation="horizontal", extend=extend, label=map_units
    )
    cbar.locator = MaxNLocator(nbins=5)
    cbar.update_ticks()
    # Mark the residual's min (largest under-prediction, blue) and max
    # (largest over-prediction, red) just above the colour bar.
    above_bar = cbar.ax.get_xaxis_transform() + ScaledTranslation(
        0, 5 / 72, fig.dpi_scale_trans
    )
    for value, color in ((res_min, "blue"), (res_max, "red")):
        (marker,) = cbar.ax.plot(
            np.clip(value, norm.vmin, norm.vmax),
            1.0,
            marker="v",
            markersize=8,
            color=color,
            transform=above_bar,
            clip_on=False,
        )
        # Leave the markers out of the layout, so this colour bar sits at the
        # same height as the others.
        marker.set_in_layout(False)

    # Std
    vmin, vmax, extend = _get_value_limits(0.0, float(std.max()), (None, std_max))
    _, pcm = plot_greenland_only(
        std, ax=ax_std, pcolormesh_kwargs={"cmap": "Blues", "vmin": vmin, "vmax": vmax}
    )
    ax_std.set_title(std_label)
    fig.colorbar(pcm, ax=ax_std, orientation="horizontal", extend=extend, label=units)

    # Corner statistics, from the daily values
    for ax, daily in ((ax_true, daily_true), (ax_pred, daily_pred)):
        values = np.asarray(daily).ravel()
        melting = values[values > melt_threshold]  # NaNs compare False
        lines = []
        if melting.size > 100:
            lines += [
                f"med: {np.median(melting):.2f}",
                f"IQR: {sp.stats.iqr(melting):.2f}",
            ]
        if cell_area is not None:
            extent = melt_extent_km2(daily, cell_area, melt_threshold)
            lines.append(f"ME: {extent:,.0f} km$^2$")
        _corner_text(ax, lines)
    t, p = np.asarray(daily_true).ravel(), np.asarray(daily_pred).ravel()
    err = (p - t)[~(np.isnan(t) | np.isnan(p))]
    _corner_text(
        ax_res,
        [
            f"RMSE (pooled): {np.sqrt(np.mean(err**2)):.2f}",
            f"MAE: {np.mean(np.abs(err)):.2f}",
            f"MBE: {np.mean(err):.2f}",
        ],
    )

    if title:
        fig.suptitle(title)
    return fig


def _get_value_limits(
    minval: float,
    maxval: float,
    value_lim: tuple[float | None, float | None] | None,
) -> tuple[float, float, Literal["neither", "min", "max", "both"]]:
    """Determine effective value limits and colorbar extension.

    Source: https://github.com/eschlager/MeltEmulation/

    Parameters
    ----------
    minval : float
        Actual minimum value of the data.
    maxval : float
        Actual maximum value of the data.
    value_lim : tuple[float or None, float or None] or None
        Desired ``(value_min, value_max)`` limits. Either element may be
        None to fall back to `minval`/`maxval` respectively. If the whole
        tuple is None, no clipping is applied.

    Returns
    -------
    tuple[float, float, {"neither", "min", "max", "both"}]
        The effective ``(minval, maxval, extend_colorbar)``, where
        `extend_colorbar` indicates whether the data range exceeds the
        requested limits on the low end (``"min"``), high end (``"max"``),
        both (``"both"``), or neither (``"neither"``).

    """
    # Source: https://github.com/eschlager/MeltEmulation/
    extend_colorbar: Literal["neither", "min", "max", "both"]
    if value_lim is not None:
        value_min, value_max = value_lim
        if value_max is None:
            value_max = maxval
        if value_min is None:
            value_min = minval

        if maxval > value_max:
            extend_colorbar = "both" if minval < value_min else "max"
        elif minval < value_min:
            extend_colorbar = "min"
        else:
            extend_colorbar = "neither"
        maxval = value_max
        minval = value_min
    else:
        extend_colorbar = "neither"

    return minval, maxval, extend_colorbar


def new_placements_plot_xy_hirham5native(
    ds: xr.DataArray,
    newplace_df: pd.DataFrame,
    existing_df: pd.DataFrame,
    cmap: str = "Grays",
    title: str | None = None,
) -> GeoAxes:
    """Plot acquisition maps for iterations 1, 5 and 10 with a shared colorbar.

    Modified from: https://github.com/eschlager/MeltEmulation/

    Draws three side-by-side :func:`plot_greenland_only` panels (for
    ``iteration`` indices 0, 4 and 9), sharing a single colorbar with value
    limits and extension computed from all three panels combined.

    Parameters
    ----------
    ds : xarray.DataArray
        Acquisition function values with ``iteration`` and ``time``
        dimensions, passed to :func:`plot_greenland_only` (averaged over
        ``time``) for each selected iteration.
    newplace_df : pandas.DataFrame
        New placement locations. For panel ``i`` (0-indexed among
        ``[0, 4, 9]``), only ``newplace_df.iloc[:idx + 1]`` is shown, i.e.
        placements accumulate across panels.
    existing_df : pandas.DataFrame
        Existing placement locations, shown on every panel.
    cmap : str, default "Grays"
        Colormap for the acquisition function panels.
    title : str or None, default None
        Currently unused (accepted for interface compatibility).

    Returns
    -------
    cartopy.mpl.geoaxes.GeoAxes
        The first (leftmost) panel's axis.

    """
    # Modified from: https://github.com/eschlager/MeltEmulation/
    fig = plt.figure(figsize=(9, 3))
    axs: list[GeoAxes | None] = [None] * 3
    display_crs = ccrs.NorthPolarStereo(central_longitude=-40)

    # gap between each subplot
    gs = gridspec.GridSpec(1, 5, width_ratios=[1, 0.1, 1, 0.1, 1], wspace=0)
    axs[0] = fig.add_subplot(gs[0, 0], projection=display_crs)
    axs[1] = fig.add_subplot(gs[0, 2], projection=display_crs)
    axs[2] = fig.add_subplot(gs[0, 4], projection=display_crs)

    value_lim = None

    cbar_label = "Acquisition function value"

    iterations = [0, 4, 9]
    data_by_idx = {idx: ds.isel(iteration=idx).mean(dim="time") for idx in iterations}

    # shared value limits across all subplots
    min_x = np.nanmin([np.nanmin(xx.values.flatten()) for xx in data_by_idx.values()])
    max_x = np.nanmax([np.nanmax(xx.values.flatten()) for xx in data_by_idx.values()])
    minval_x, maxval_x, extend_colorbar_x = _get_value_limits(min_x, max_x, value_lim)

    # plot true
    for i, idx in enumerate(iterations):
        xx = data_by_idx[idx]

        axs[i], p0 = plot_greenland_only(
            xx,
            newplace_df.iloc[: idx + 1],
            existing_df,
            ax=axs[i],
            pcolormesh_kwargs={"cmap": cmap, "vmin": minval_x, "vmax": maxval_x},
        )
        cast(GeoAxes, axs[i]).set_title(f"Iteration {idx + 1}")
        cast(GeoAxes, axs[i]).set_axis_off()

    # single shared colorbar spanning all subplots
    extra_gap = (
        0.02  # horizontal gap (figure fraction) between axes right edge and colorbar
    )
    cbar_width = 0.03  # thickness of the colorbar (figure fraction)
    bbox_last = cast(GeoAxes, axs[-1]).get_position()

    x0 = bbox_last.x1 + extra_gap
    y0 = min(cast(GeoAxes, ax).get_position().y0 for ax in axs)
    y1 = max(cast(GeoAxes, ax).get_position().y1 for ax in axs)
    height = y1 - y0
    cax = fig.add_axes((x0, y0, cbar_width, height))
    cbar = fig.colorbar(p0, cax=cax, orientation="vertical", extend=extend_colorbar_x)
    cbar.set_label(cbar_label)

    # plt.suptitle(title)
    return cast(GeoAxes, axs[0])
