"""Compare ``placement_eval.py``'s metric curves across acquisition functions."""

import glob
import itertools
import logging
import os
from collections.abc import Sequence

import hydra
import matplotlib.pyplot as plt
import pandas as pd
import wandb
from matplotlib.figure import Figure
from omegaconf import DictConfig

from ds_greenland.scripts.placement_eval import (
    placement_map_file,
    placement_run_fields,
)
from ds_greenland.utils.config import to_plain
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


def find_metric_files(metric_dir: str, weights: str | None = None) -> list[str]:
    """Find ``placement_eval.py``'s metric-curve CSVs in a folder.

    Parameters
    ----------
    metric_dir : str
        ``placement_eval.py``'s metrics folder,
        ``<output_dir>/<run_id>/placement/metrics/<method>_e<every>/``.
    weights : str or None, default None
        Only use curves from this checkpoint (the last ``_``-separated token
        of the file names, e.g. ``"weights-ep74"``). If None, all the curves
        found must come from one checkpoint.

    Returns
    -------
    list[str]
        The CSV paths, sorted.

    Raises
    ------
    FileNotFoundError
        If no (matching) CSVs are found.
    ValueError
        If `weights` is None and the CSVs come from several checkpoints.

    """
    files = sorted(glob.glob(os.path.join(metric_dir, "NewPlace_*_metrics.csv")))
    if weights is not None:
        files = [f for f in files if f.endswith(f"_{weights}_metrics.csv")]
    if not files:
        raise FileNotFoundError(f"No NewPlace_*_metrics.csv files in {metric_dir}")
    checkpoints = {
        os.path.basename(f).removesuffix("_metrics.csv").split("_")[-1] for f in files
    }
    if len(checkpoints) > 1:
        raise ValueError(
            f"Curves from several checkpoints {sorted(checkpoints)} in "
            f"{metric_dir}; choose one with placement_compare.weights"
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
        `~ds_greenland.scripts.placement_eval.placement_run_fields`
        (``acq_fn``, ``seed``, ``method_type``, ``oracle``) and ``file``.

    """
    frames = [
        pd.read_csv(f, index_col=0)
        .rename_axis("n_added")
        .reset_index()
        .assign(**placement_run_fields(f), file=os.path.basename(f))
        for f in files
    ]
    return pd.concat(frames, ignore_index=True)


def find_placement_maps(curves: pd.DataFrame, placement_dir: str) -> dict[str, str]:
    """Find ``placement.py``'s map figure for each acquisition function.

    Parameters
    ----------
    curves : pandas.DataFrame
        Curves as returned by `load_metric_curves`.
    placement_dir : str
        ``placement.py``'s output folder, ``<output_dir>/<run_id>/placement/``.

    Returns
    -------
    dict[str, str]
        Map image path per acquisition function, for those whose image
        exists (a warning is logged for the rest). For one evaluated several
        times (e.g. Random, over several seeds), the first file's map.

    """
    maps = {}
    for acq_fn, group in curves.groupby("acq_fn"):
        first = sorted(group["file"])[0].removesuffix("_metrics.csv")
        path = placement_map_file(
            os.path.join(placement_dir, str(acq_fn), f"{first}.csv")
        )
        if os.path.exists(path):
            maps[str(acq_fn)] = path
        else:
            logger.warning("No placement map for %s at %s", acq_fn, path)
    return maps


def comparison_plot(curves: pd.DataFrame, metrics: Sequence[str]) -> Figure:
    """Plot each metric against placement iteration, one line per method.

    Methods evaluated more than once (e.g. Random, over several seeds) are
    drawn as their mean, with a band from their minimum to their maximum.

    Parameters
    ----------
    curves : pandas.DataFrame
        Curves as returned by `load_metric_curves`.
    metrics : Sequence[str]
        Metric columns to plot, one panel each.

    Returns
    -------
    matplotlib.figure.Figure
        The figure, with one legend below the panels.

    """
    fig, axes = plt.subplots(
        1,
        len(metrics),
        figsize=(5 * len(metrics), 4.5),
        layout="constrained",
        squeeze=False,
    )
    default_colours = itertools.cycle(plt.rcParams["axes.prop_cycle"].by_key()["color"])
    known = list(METHOD_STYLES)
    acq_fns = sorted(
        curves["acq_fn"].unique(),
        key=lambda a: (known.index(a) if a in known else len(known), a),
    )
    for acq_fn in acq_fns:
        group = curves[curves["acq_fn"] == acq_fn]
        first = group.iloc[0]
        name, colour, style = METHOD_STYLES.get(
            acq_fn, (acq_fn, next(default_colours), "--" if first["oracle"] else "-")
        )
        label = f"{name} ({first['method_type']})"
        by_step = group.groupby("n_added")
        for ax, metric in zip(axes[0], metrics, strict=True):
            mean = by_step[metric].mean()
            ax.plot(
                mean.index,
                mean.values,
                linestyle=style,
                linewidth=2.5,
                marker="o",
                markersize=5,
                color=colour,
                label=label,
            )
            if group["file"].nunique() > 1:
                ax.fill_between(
                    mean.index,
                    by_step[metric].min(),
                    by_step[metric].max(),
                    color=colour,
                    alpha=0.2,
                    linewidth=0,
                )
    for ax, metric in zip(axes[0], metrics, strict=True):
        ax.set_xlabel("Placement iteration")
        ax.set_ylabel(METRIC_LABELS.get(metric, metric))
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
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
        metrics : list[str]
            Metrics to plot, one panel each (columns of the CSVs: ``rmse``,
            ``mae``, ``avgstd``, ``nll``).
        log_wandb : bool
            If set, logs the figure, the combined curves and each method's
            ``placement.py`` map (`find_placement_maps`) to a W&B run in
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
        Written to ``placement_eval.py``'s metrics folder:
        ``comparison[_<weights>].png`` (the figure) and
        ``comparison[_<weights>].csv`` (the combined curves).

    """
    compare_config = config.placement_compare
    run_ref = compare_config.run_ref
    weights = compare_config.weights
    run_id = run_ref.split("/")[-1]
    metric_dir = os.path.join(
        compare_config.output_dir,
        run_id,
        "placement",
        "metrics",
        f"{compare_config.temporal_subsampling_method}"
        f"_e{compare_config.temporal_subsampling_every}",
    )

    files = find_metric_files(metric_dir, weights)
    curves = load_metric_curves(files)
    acq_fns = sorted(curves["acq_fn"].unique())
    logger.info("Comparing %d curves from %s: %s", len(files), metric_dir, acq_fns)

    fig = comparison_plot(curves, list(compare_config.metrics))
    stem = os.path.join(metric_dir, "comparison" + (f"_{weights}" if weights else ""))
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
            curves, os.path.join(compare_config.output_dir, run_id, "placement")
        )
        eval_run.log(
            {
                "comparison_plot": wandb.Image(fig),
                "curves_table": wandb.Table(dataframe=curves),
            }
            | {
                f"placement_map/{acq_fn}": wandb.Image(path, caption=acq_fn)
                for acq_fn, path in placement_maps.items()
            }
        )
        link_eval_run_to_source(run_ref, eval_run, job_type="placement_compare")
        eval_run.finish()
    plt.close(fig)


if __name__ == "__main__":
    main()
