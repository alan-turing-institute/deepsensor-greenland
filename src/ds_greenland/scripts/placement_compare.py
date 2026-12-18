"""Compare ``placement_eval.py``'s metric curves across acquisition functions."""

import glob
import itertools
import logging
import os
from collections.abc import Sequence

import hydra
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import pandas as pd
import wandb
from matplotlib.artist import Artist
from matplotlib.figure import Figure
from omegaconf import DictConfig

from ds_greenland.utils.config import to_plain
from ds_greenland.utils.placement_files import (
    RUN_PARAMETER_TOKENS,
    placement_map_file,
    placement_run_fields,
    placement_run_parameters,
)
from ds_greenland.utils.wandb_utils import init_eval_run, link_eval_run_to_source

logger = logging.getLogger(__name__)

# Display name, colour and line style per acquisition function, in legend order
# (as in the demo's acquisition-comparison figure). Others are shown by their
# class name, in the next default colour, dashed if they're oracles.
METHOD_STYLES: dict[str, tuple[str, str, str]] = {
    "Random": ("Random", "#d62728", "-"),
    "ContextDist": ("Context Distance", "#1f77b4", "-"),
    "MeanVariance": ("Mean Variance", "#7f7f7f", "-"),
    "ExpectedOccurrenceEntropyReduction": (
        "Expected Occurrence Entropy",
        "#0b6b5a",
        "-",
    ),
    "OracleRMSE": ("Oracle RMSE", "#333333", ":"),
    "OracleOccurrenceEntropyReduction": ("Oracle Occurrence Entropy", "#0b6b5a", "--"),
}
METRIC_LABELS = {"rmse": "RMSE", "mae": "MAE", "avgstd": "Mean std", "nll": "NLL"}
SPLIT_LAYOUTS = ("rows", "overlay")  # see `comparison_plot`
OVERLAY_MARKERS = ("o", "s", "^", "D")
MAX_OVERLAY_VALUES = len(OVERLAY_MARKERS)  # more than this logs a warning


def _newplace_file(metric_file: str) -> str:
    """Name of the ``NewPlace_<suffix>.csv`` a metric-curve CSV evaluated."""
    return os.path.basename(metric_file).removesuffix("_metrics.csv") + ".csv"


def shared_run_parameters(metric_file: str, split_by: Sequence[str] = ()) -> str:
    """Get the run parameters a curve must share with the others it's compared to.

    Parameters
    ----------
    metric_file : str
        A ``placement_eval.py`` metric-curve CSV.
    split_by : Sequence[str], default ()
        Run parameters (keys of `RUN_PARAMETER_TOKENS`) shown separately rather
        than required to match, so left out.

    Returns
    -------
    str
        Its run's parameters
        (`~ds_greenland.utils.placement_files.placement_run_parameters`, e.g.
        ``"10-iter_sseasonal_e50_sr9_weights-ep95"``) without the tokens of
        those in `split_by`.

    """
    newplace_file = _newplace_file(metric_file)
    fields = placement_run_fields(newplace_file)
    dropped = {RUN_PARAMETER_TOKENS[name].format(fields[name]) for name in split_by}
    params = placement_run_parameters(newplace_file).split("_")
    return "_".join(t for t in params if t not in dropped)


def _check_split_by(split_by: Sequence[str]) -> None:
    unknown = set(split_by) - set(RUN_PARAMETER_TOKENS)
    if unknown:
        raise ValueError(
            f"Can't split by {sorted(unknown)}; choose from {list(RUN_PARAMETER_TOKENS)}"
        )


def find_metric_files(
    metric_dir: str,
    weights: str | None = None,
    search_resolution: int | None = None,
    n_new: int | None = None,
    split_by: Sequence[str] = (),
) -> list[str]:
    """Find ``placement_eval.py``'s metric-curve CSVs in a folder.

    The curves found must all share one set of run parameters
    (`shared_run_parameters`), so that they differ only in acquisition function and
    seed, bar those in `split_by`; narrow them down with the filters if they
    don't.

    Parameters
    ----------
    metric_dir : str
        ``placement_eval.py``'s metrics folder,
        ``<output_dir>/<run_id>/placement/metrics/<method>_e<every>/``.
    weights : str or None, default None
        Only use curves from this checkpoint (the last ``_``-separated token
        of the file names, e.g. ``"weights-ep74"``).
    search_resolution : int or None, default None
        Only use curves searched at this resolution (the ``sr<n>`` token).
    n_new : int or None, default None
        Only use curves from searches for this many new placements (the
        ``<n>-iter`` token).
    split_by : Sequence[str], default ()
        Run parameters (keys of `RUN_PARAMETER_TOKENS`) the curves may differ in,
        to be shown separately by `comparison_plot`.

    Returns
    -------
    list[str]
        The CSV paths, sorted.

    Raises
    ------
    FileNotFoundError
        If no (matching) CSVs are found.
    ValueError
        If `split_by` names an unknown parameter, or the matching CSVs don't
        all share one set of run parameters outside `split_by`.

    """
    _check_split_by(split_by)
    filters = {
        "n_new": n_new,
        "search_resolution": search_resolution,
        "weights": weights,
    }

    def matches(metric_file: str) -> bool:
        fields = placement_run_fields(_newplace_file(metric_file))
        return all(v is None or fields[k] == v for k, v in filters.items())

    files = sorted(glob.glob(os.path.join(metric_dir, "NewPlace_*_metrics.csv")))
    files = [f for f in files if matches(f)]
    if not files:
        raise FileNotFoundError(
            f"No matching NewPlace_*_metrics.csv files in {metric_dir}"
        )
    params = {shared_run_parameters(f, split_by) for f in files}
    if len(params) > 1:
        raise ValueError(
            f"Curves from runs with different parameters {sorted(params)} in "
            f"{metric_dir}; choose one with placement_compare.n_new, "
            "placement_compare.search_resolution and/or placement_compare.weights, "
            "or show them separately with placement_compare.split_by"
        )
    return files


def load_metric_curves(files: Sequence[str]) -> pd.DataFrame:
    """Combine metric-curve CSVs into one long table.

    Parameters
    ----------
    files : Sequence[str]
        ``placement_eval.py`` metric-curve CSVs (one row per number of added
        stations, one column per metric).

    Returns
    -------
    pandas.DataFrame
        One row per file and number of added stations: ``n_added``, the
        metric columns, the fields of
        `~ds_greenland.utils.placement_files.placement_run_fields`
        (``acq_fn``, ``seed``, ``method_type``, ``oracle``, ``n_new``,
        ``search_resolution``, ``weights``) and ``file``.

    """
    frames = [
        pd.read_csv(f, index_col=0)
        .rename_axis("n_added")
        .reset_index()
        .assign(**placement_run_fields(_newplace_file(f)), file=os.path.basename(f))
        for f in files
    ]
    return pd.concat(frames, ignore_index=True)


def find_placement_maps(
    curves: pd.DataFrame, placement_dir: str, split_by: Sequence[str] = ()
) -> dict[str, str]:
    """Find ``placement.py``'s map figure for each acquisition function.

    Parameters
    ----------
    curves : pandas.DataFrame
        Curves as returned by `load_metric_curves`.
    placement_dir : str
        ``placement.py``'s output folder, ``<output_dir>/<run_id>/placement/``.
    split_by : Sequence[str], default ()
        Run parameters (keys of `RUN_PARAMETER_TOKENS`) shown separately, each
        value of which gets its own map.

    Returns
    -------
    dict[str, str]
        Map image path per acquisition function (and split value, e.g.
        ``"Random_sr9"``), from its first file, e.g. Random's first seed.
        Missing maps are left out, with a warning.

    """
    maps = {}
    for keys, group in curves.groupby(["acq_fn", *split_by]):
        acq_fn, *values = keys if isinstance(keys, tuple) else (keys,)
        name = str(acq_fn)
        if split_by:
            name += "_" + _split_label(split_by, values, "_")
        first = _newplace_file(sorted(group["file"])[0])
        path = placement_map_file(os.path.join(placement_dir, str(acq_fn), first))
        if os.path.exists(path):
            maps[name] = path
        else:
            logger.warning("No placement map for %s at %s", name, path)
    return maps


def _split_label(
    split_by: Sequence[str], values: Sequence[object], sep: str = ", "
) -> str:
    """Label one combination of run-parameter values as in the file names, e.g. "sr9"."""
    return sep.join(
        RUN_PARAMETER_TOKENS[name].format(value)
        for name, value in zip(split_by, values, strict=True)
    )


def _lighten(colour: str, amount: float) -> tuple[float, ...]:
    """Mix `colour` with white: `amount` 0 leaves it as it is, 1 makes it white."""
    return tuple(c + (1 - c) * amount for c in mcolors.to_rgb(colour))


def comparison_plot(
    curves: pd.DataFrame,
    metrics: Sequence[str],
    split_by: Sequence[str] = (),
    layout: str = "rows",
) -> Figure:
    """Plot each metric against placement iteration, one line per method.

    Methods evaluated more than once (e.g. Random, over several seeds) are
    drawn as their mean, with a band from their minimum to their maximum.
    With `split_by`, each combination of those run parameters' values gets
    its own lines, laid out as `layout` says.

    Parameters
    ----------
    curves : pandas.DataFrame
        Curves as returned by `load_metric_curves`.
    metrics : Sequence[str]
        Metric columns to plot, one panel each.
    split_by : Sequence[str], default ()
        Run parameters (keys of `RUN_PARAMETER_TOKENS`) to show separately.
    layout : str, default "rows"
        How to show them (`SPLIT_LAYOUTS`): ``"rows"``, a row of panels per
        combination (titled with it, y axes shared down each column); or
        ``"overlay"``, one row, each combination in its own marker
        (`OVERLAY_MARKERS`) and a lighter shade of the method's colour, named
        in the legend. Overlaying more than `MAX_OVERLAY_VALUES` logs a
        warning, as they get hard to tell apart.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with one legend below the panels.

    Raises
    ------
    ValueError
        If `split_by` names an unknown parameter or `layout` is unknown.

    """
    _check_split_by(split_by)
    if layout not in SPLIT_LAYOUTS:
        raise ValueError(f"Unknown layout {layout!r}; choose from {SPLIT_LAYOUTS}")
    splits: list[tuple[object, ...]] = (
        sorted(
            curves[list(split_by)].drop_duplicates().itertuples(index=False, name=None)
        )
        if split_by
        else [()]
    )
    overlay = layout == "overlay" and len(splits) > 1
    if overlay and len(splits) > MAX_OVERLAY_VALUES:
        logger.warning(
            "Overlaying %d combinations of %s; more than %d are hard to tell "
            "apart (try placement_compare.split_layout=rows)",
            len(splits),
            list(split_by),
            MAX_OVERLAY_VALUES,
        )
    nrows = 1 if layout == "overlay" else len(splits)
    fig, axes = plt.subplots(
        nrows,
        len(metrics),
        figsize=(5 * len(metrics), 4.5 * nrows),
        layout="constrained",
        sharey="col",
        squeeze=False,
    )

    # One style per method, the same in every row and for every split value.
    default_colours = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    known = list(METHOD_STYLES)
    acq_fns = sorted(
        curves["acq_fn"].unique(),
        key=lambda a: (known.index(a) if a in known else len(known), a),
    )
    styles: dict[str, tuple[str, str, str, str]] = {}
    for acq_fn in acq_fns:
        first = curves[curves["acq_fn"] == acq_fn].iloc[0]
        name, colour, style = METHOD_STYLES.get(
            acq_fn, (acq_fn, next(default_colours), "--" if first["oracle"] else "-")
        )
        styles[acq_fn] = (name, str(first["method_type"]), colour, style)

    for i, values in enumerate(splits):
        in_split = pd.Series(True, index=curves.index)
        for param, value in zip(split_by, values, strict=True):
            in_split &= curves[param] == value
        row = axes[0] if layout == "overlay" else axes[i]
        if split_by and layout == "rows":
            row[0].set_title(
                _split_label(split_by, values), loc="left", fontweight="bold"
            )
        for acq_fn in acq_fns:
            group = curves[in_split & (curves["acq_fn"] == acq_fn)]
            if group.empty:
                continue
            name, method_type, colour, style = styles[acq_fn]
            line_colour: str | tuple[float, ...] = colour
            marker = "o"
            details = method_type
            if overlay:
                line_colour = _lighten(colour, 0.6 * i / (len(splits) - 1))
                marker = OVERLAY_MARKERS[i % len(OVERLAY_MARKERS)]
                details = f"{method_type}, {_split_label(split_by, values)}"
            by_step = group.groupby("n_added")
            for ax, metric in zip(row, metrics, strict=True):
                mean = by_step[metric].mean()
                ax.plot(
                    mean.index,
                    mean.values,
                    linestyle=style,
                    linewidth=2.5,
                    marker=marker,
                    markersize=5,
                    color=line_colour,
                    label=f"{name} ({details})",
                )
                if group["file"].nunique() > 1:
                    ax.fill_between(
                        mean.index,
                        by_step[metric].min(),
                        by_step[metric].max(),
                        color=line_colour,
                        alpha=0.2,
                        linewidth=0,
                    )
    for row in axes:
        for ax, metric in zip(row, metrics, strict=True):
            ax.set_xlabel("Placement iteration")
            ax.set_ylabel(METRIC_LABELS.get(metric, metric))
            ax.spines[["top", "right"]].set_visible(False)
    # Every row's lines, in case a method is missing from some of them.
    legend_entries: dict[str, Artist] = {}
    for ax in axes[:, 0]:
        for handle, label in zip(*ax.get_legend_handles_labels(), strict=True):
            legend_entries.setdefault(label, handle)
    labels = list(legend_entries)
    handles = list(legend_entries.values())
    # The legend fills column by column; reorder so it reads across the rows.
    ncol = min(4, len(labels))
    order = [i for col in range(ncol) for i in range(col, len(labels), ncol)]
    fig.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="outside lower center",
        ncol=ncol,
        frameon=False,
    )
    return fig


@hydra.main(
    version_base=None, config_path="../configs", config_name="placement_compare"
)
def main(config: DictConfig) -> None:
    """Compare placement methods' metric curves from ``placement_eval.py``.

    Reads every metric-curve CSV that ``placement_eval.py`` wrote for one
    training run and date sampling, plots each metric against placement
    iteration with one line per acquisition function (`comparison_plot`),
    and saves the figure and the combined curves. No model is loaded.

    Parameters
    ----------
    config : DictConfig
        Hydra-composed run configuration (see ``src/ds_greenland/configs/``).
        ``config.placement_compare`` holds the run-specific parameters:

        run_ref : str
            W&B run reference (``"entity/project/run_id"``) of the training
            run the placements were evaluated for.
        output_dir : str
            Root directory of ``placement_eval.py``'s outputs.
        temporal_subsampling_method : str
            ``placement_eval.py``'s ``temporal_subsampling_method``, which
            names its metrics folder.
        temporal_subsampling_every : int
            ``placement_eval.py``'s ``temporal_subsampling_every``, likewise.
        weights : str or None
            Only use curves from this checkpoint (see `find_metric_files`).
        search_resolution : int or None
            Only use curves searched at this resolution (likewise).
        n_new : int or None
            Only use curves from searches for this many placements (likewise).
        split_by : list[str] | str
            Run parameters (``n_new``, ``search_resolution``, ``weights``) to
            show separately instead of requiring them to match (see
            `find_metric_files` and `comparison_plot`); a single name for
            one, empty for none.
        split_layout : str
            How to show them: ``"rows"`` or ``"overlay"`` (see
            `comparison_plot`).
        metrics : list[str]
            Metrics to plot, one panel each (columns of the CSVs: ``rmse``,
            ``mae``, ``avgstd``, ``nll``).
        log_wandb : bool
            If set, logs the figure, the combined curves and each method's
            ``placement.py`` map (`find_placement_maps`; one per method and
            `split_by` value) to a W&B run in
            `wandb_project`, linked to the training run `run_ref` in both
            directions (see `~ds_greenland.utils.wandb_utils.init_eval_run`
            and `~ds_greenland.utils.wandb_utils.link_eval_run_to_source`).
        wandb_project : str
            W&B project for the comparison run.
        wandb_entity : str | None
            W&B entity for the comparison run; None uses the training run's.
        wandb_name : str | None
            Display name of the comparison run; None lets W&B generate one.

    Returns
    -------
    None
        Writes the figure and the combined curves to ``placement_eval.py``'s
        metrics folder as ``comparison<suffix>.png``/``.csv``, the suffix
        naming any filters and `split_by` set (e.g.
        ``comparison_sr9_by-weights``).

    """
    compare_config = config.placement_compare
    run_ref = compare_config.run_ref
    weights = compare_config.weights
    search_resolution = compare_config.search_resolution
    n_new = compare_config.n_new
    split_by = compare_config.split_by
    split_by = [split_by] if isinstance(split_by, str) else list(split_by)
    split_layout = compare_config.split_layout
    run_id = run_ref.split("/")[-1]
    metric_dir = os.path.join(
        compare_config.output_dir,
        run_id,
        "placement",
        "metrics",
        f"{compare_config.temporal_subsampling_method}"
        f"_e{compare_config.temporal_subsampling_every}",
    )

    files = find_metric_files(metric_dir, weights, search_resolution, n_new, split_by)
    curves = load_metric_curves(files)
    acq_fns = sorted(curves["acq_fn"].unique())
    logger.info("Comparing %d curves from %s: %s", len(files), metric_dir, acq_fns)

    fig = comparison_plot(
        curves, list(compare_config.metrics), split_by, layout=split_layout
    )
    filters = {
        "n_new": n_new,
        "search_resolution": search_resolution,
        "weights": weights,
    }
    filtered = [p for p, v in filters.items() if v is not None]
    name_parts = ["comparison"]
    if filtered:
        name_parts.append(_split_label(filtered, [filters[p] for p in filtered], "_"))
    if split_by:
        name_parts.append("by-" + "-".join(split_by))
        if split_layout == "overlay":
            name_parts.append("overlay")
    stem = os.path.join(metric_dir, "_".join(name_parts))
    fig.savefig(f"{stem}.png", dpi=300, bbox_inches="tight")
    curves.to_csv(f"{stem}.csv", index=False)

    if compare_config.log_wandb:
        eval_run = init_eval_run(
            run_ref,
            job_type="placement_compare",
            project=compare_config.wandb_project,
            entity=compare_config.wandb_entity,
            name=compare_config.wandb_name,
            run_config={
                "placement_compare": to_plain(compare_config),
                "acq_fns": acq_fns,
                "n_curves": len(files),
            },
        )
        placement_maps = find_placement_maps(
            curves,
            os.path.join(compare_config.output_dir, run_id, "placement"),
            split_by,
        )
        eval_run.log(
            {
                "comparison_plot": wandb.Image(fig),
                "curves_table": wandb.Table(dataframe=curves),
            }
            | {
                f"placement_map/{name}": wandb.Image(path, caption=name)
                for name, path in placement_maps.items()
            }
        )
        link_eval_run_to_source(run_ref, eval_run, job_type="placement_compare")
        eval_run.finish()
    plt.close(fig)


if __name__ == "__main__":
    main()
