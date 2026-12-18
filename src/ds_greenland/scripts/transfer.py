"""Transfer learning: fine-tune a pretrained DeepSensor model on a new dataset.

Loads a model trained by ``interpolation.py`` from its W&B run, rebuilds it with
exactly the pretrained architecture, and keeps training it on the dataset of the
selected ``experiment``, either fine-tuning all of its parameters (optionally
keeping some layers frozen) or only FiLM layers added to its UNet
(``transfer.method``). The run is saved to W&B in the same format as
``interpolation.py``'s (FiLM layers are folded into the weights they modulate),
so ``inference.py``/``placement.py`` (and this script, to chain transfers) can
load the fine-tuned model from its new run.
"""

import glob
import json
import logging
import os
from collections.abc import Mapping, Sequence
from typing import Any

import deepsensor.torch  # noqa: F401
import hydra
import numpy as np
import torch
import wandb
from deepsensor.data import DataProcessor, Task, TaskLoader
from deepsensor.model import ConvNP
from deepsensor.model.defaults import compute_greatest_data_density
from deepsensor.train import set_gpu_default_device
from omegaconf import DictConfig, OmegaConf, open_dict

from ds_greenland.models import DeepSensorModel
from ds_greenland.models.film import add_film_layers
from ds_greenland.scripts.interpolation import prepare_training_data
from ds_greenland.training import Trainer
from ds_greenland.utils.config import to_plain
from ds_greenland.utils.wandb_utils import download_wandb_file

logger = logging.getLogger(__name__)

MODEL_CONFIG_FILE = "model_config.json"
DATA_PROCESSOR_CONFIG_FILE = "data_processor_config.json"
RUN_CONFIG_FILE = "run_config.yaml"
TRANSFER_METHODS = ("full", "film")


def fetch_pretrained_files(run_ref: str, weights_filename: str) -> str:
    """Return a local directory holding a W&B run's model config, data processor and weights.

    Reuses the newest local ``wandb/run*<run_id>/files`` directory if it already
    holds all three files; otherwise downloads them into
    ``wandb/run-<run_id>/files``.

    Parameters
    ----------
    run_ref : str
        Fully qualified W&B run reference, e.g. ``"entity/project/run_id"``.
    weights_filename : str
        Name of the weights checkpoint within the run's files (e.g.
        ``"best-weights.pt"``).

    Returns
    -------
    str
        Directory containing ``model_config.json``,
        ``data_processor_config.json`` and `weights_filename`.

    """
    run_id = run_ref.split("/")[-1]
    target_files = [MODEL_CONFIG_FILE, DATA_PROCESSOR_CONFIG_FILE, weights_filename]

    cached = sorted(glob.glob(os.path.join("wandb", f"run*{run_id}", "files")))
    if cached and all(
        os.path.exists(os.path.join(cached[-1], f)) for f in target_files
    ):
        return cached[-1]

    root_path = os.path.join("wandb", f"run-{run_id}")
    os.makedirs(root_path, exist_ok=True)
    for f in target_files:
        download_wandb_file(run_ref, root_path, f)
    return os.path.join(root_path, "files")


def load_pretrained_model_config(path: str) -> dict[str, Any]:
    """Read a pretrained run's ``model_config.json``.

    Parameters
    ----------
    path : str
        Path to the ``model_config.json`` saved by `Trainer` for the run. It
        holds every argument the ``ConvNP`` was built with (including the
        data-derived ``dim_yc``/``dim_yt``/``internal_density``/scales), so
        passing it back to ``ConvNP`` rebuilds exactly the same architecture.

    Returns
    -------
    dict[str, Any]
        The model config.

    """
    with open(path) as f:
        config: dict[str, Any] = json.load(f)
    return config


def check_task_loader_compatible(
    model_config: dict[str, Any], task_loader: TaskLoader
) -> None:
    """Check the new dataset has the context/target structure the pretrained model expects.

    Parameters
    ----------
    model_config : dict[str, Any]
        The pretrained model's config (see `load_pretrained_model_config`).
    task_loader : deepsensor.data.TaskLoader
        Task loader built from the new dataset.

    Raises
    ------
    ValueError
        If the number of context sets, the number of variables in any of them,
        the target dimension or the auxiliary-at-target dimension differs from
        the pretrained model's.

    """
    expected = {
        "dim_yc": list(model_config["dim_yc"]),
        "dim_yt": model_config["dim_yt"],
        "dim_aux_t": model_config["dim_aux_t"],
    }
    actual = {
        "dim_yc": list(task_loader.context_dims),
        "dim_yt": sum(task_loader.target_dims),
        "dim_aux_t": task_loader.aux_at_target_dims,
    }
    mismatches = [
        f"{key}: pretrained {expected[key]}, new dataset {actual[key]}"
        for key in expected
        if expected[key] != actual[key]
    ]
    if mismatches:
        raise ValueError(
            "The new dataset doesn't match the pretrained model's inputs/outputs ("
            + "; ".join(mismatches)
            + "). Its experiment's data.context_var_IDs, data.target_var_IDs and "
            "dataloader.context_delta_t must have the same structure (number of "
            "context sets, variables per set, time offsets) as the pretrained run's."
        )


def fetch_pretrained_run_config(run_ref: str, files_path: str) -> str | None:
    """Return the local path of a W&B run's ``run_config.yaml``, if it has one.

    Uses the copy in `files_path` if there is one; otherwise downloads it next
    to the run's other files. Runs saved before `Trainer` uploaded its full
    config have none.

    Parameters
    ----------
    run_ref : str
        Fully qualified W&B run reference, e.g. ``"entity/project/run_id"``.
    files_path : str
        The run's local files directory (from `fetch_pretrained_files`).

    Returns
    -------
    str | None
        Path to ``run_config.yaml``, or ``None`` if it couldn't be fetched.

    """
    path = os.path.join(files_path, RUN_CONFIG_FILE)
    if not os.path.exists(path):
        try:
            download_wandb_file(run_ref, os.path.dirname(files_path), RUN_CONFIG_FILE)
        # Only used for a sanity check, so any failure (no such file, no access,
        # offline) just skips it.
        except Exception as err:
            logger.warning(
                "Couldn't fetch %s for %s: %s", RUN_CONFIG_FILE, run_ref, err
            )
            return None
    return path if os.path.exists(path) else None


def _variable_sets(var_IDs: Any) -> list[list[str]]:
    """Normalise ``context_var_IDs``/``target_var_IDs`` to a list of variable sets.

    A single name is one set of one variable, a list of names is one set, and
    a list of lists (or of names and lists mixed) is one set per item.

    Parameters
    ----------
    var_IDs : Any
        A ``data.context_var_IDs`` or ``data.target_var_IDs`` config value: a
        variable name, a list of names, or a list of names and/or lists of
        names (plain or OmegaConf containers).

    Returns
    -------
    list[list[str]]
        The variable names, one list per set.

    """
    if isinstance(var_IDs, str):
        return [[var_IDs]]
    var_IDs = list(var_IDs)
    if all(isinstance(v, str) for v in var_IDs):
        return [var_IDs]
    return [[v] if isinstance(v, str) else list(v) for v in var_IDs]


def check_variable_order(
    pretrained_data: Mapping[str, Any], new_data: Mapping[str, Any]
) -> list[str]:
    """Log how the pretrained run's variables pair with the new experiment's.

    The model only sees channel positions, so each pretrained variable is
    replaced by the new variable in the same position. Names may differ (the
    same quantity is named differently across sources, e.g. ``2t_abs`` and
    ``tas_abs``), so differences aren't an error; but a pretrained variable
    that the new experiment also has, in a different position, almost
    certainly means its variables are listed in the wrong order, so that is
    warned about. Differences in the number of sets or variables are left to
    `check_task_loader_compatible`.

    Parameters
    ----------
    pretrained_data : Mapping[str, Any]
        The pretrained run's ``data`` config section (from its
        ``run_config.yaml``).
    new_data : Mapping[str, Any]
        The new experiment's ``data`` config section.

    Returns
    -------
    list[str]
        One message per variable that looks out of order (also logged as
        warnings); empty if none do.

    """
    misordered = []
    for key, role in (("context_var_IDs", "context"), ("target_var_IDs", "target")):
        pretrained_sets = _variable_sets(pretrained_data[key])
        new_sets = _variable_sets(new_data[key])
        positions = {
            name: (i, j)
            for i, names in enumerate(new_sets)
            for j, name in enumerate(names)
        }
        for i, (pretrained_names, new_names) in enumerate(
            zip(pretrained_sets, new_sets, strict=False)
        ):
            logger.info(
                "%s set %d: %s",
                role,
                i,
                ", ".join(
                    name if name == new else f"{name} -> {new}"
                    for name, new in zip(pretrained_names, new_names, strict=False)
                ),
            )
            for j, (name, new) in enumerate(
                zip(pretrained_names, new_names, strict=False)
            ):
                if name != new and name in positions:
                    misordered.append(
                        f"pretrained {role} variable {name!r} (set {i}, position {j}) "
                        f"is at set {positions[name][0]}, position "
                        f"{positions[name][1]} in the new experiment, so it's "
                        f"paired with {new!r} instead"
                    )
    for message in misordered:
        logger.warning(
            "%s: the new experiment's data.context_var_IDs/target_var_IDs are "
            "probably not in the pretrained run's order",
            message,
        )
    return misordered


def check_context_delta_t(
    pretrained_dataloader: Mapping[str, Any], new_dataloader: Mapping[str, Any]
) -> None:
    """Check the new experiment uses the pretrained run's context time offsets.

    Each offset in ``context_delta_t`` is a separate input to the model, which
    learns what that offset's day means. `check_task_loader_compatible` only
    sees how many offsets there are (through ``dim_yc``), so offsets with the
    same count but different values (e.g. every second day instead of every
    day) would pass it, and each input would get data from a different day than
    the model was trained on.

    Parameters
    ----------
    pretrained_dataloader : Mapping[str, Any]
        The pretrained run's ``dataloader`` config section (from its
        ``run_config.yaml``).
    new_dataloader : Mapping[str, Any]
        The new experiment's ``dataloader`` config section.

    Raises
    ------
    ValueError
        If the two ``context_delta_t`` differ.

    """
    pretrained = to_plain(pretrained_dataloader.get("context_delta_t"))
    new = to_plain(new_dataloader.get("context_delta_t"))
    if pretrained != new:
        raise ValueError(
            f"The new experiment's dataloader.context_delta_t ({new}) differs from "
            f"the pretrained run's ({pretrained}). Each offset is a separate input "
            "the model was trained on, so they must match."
        )


def freeze_parameters(module: torch.nn.Module, prefixes: Sequence[str]) -> list[str]:
    """Stop the parameters under the given name prefixes from being trained.

    A prefix matches a parameter whose dotted name equals it or starts with it
    followed by ``"."``, so ``"decoder.links.0.before_turn_layers.1"`` doesn't
    also match ``"...before_turn_layers.10"``.

    Parameters
    ----------
    module : torch.nn.Module
        The model's torch module (``ConvNP.model``).
    prefixes : Sequence[str]
        Dotted parameter-name prefixes to freeze, e.g.
        ``"decoder.links.0.before_turn_layers"`` for the UNet's downsampling
        path.

    Returns
    -------
    list[str]
        Names of the parameters that were frozen.

    Raises
    ------
    ValueError
        If any prefix matches no parameter (most likely a typo).

    """

    def matches(name: str, prefix: str) -> bool:
        return name == prefix or name.startswith(f"{prefix}.")

    names = [name for name, _ in module.named_parameters()]
    unmatched = [p for p in prefixes if not any(matches(n, p) for n in names)]
    if unmatched:
        raise ValueError(
            f"No model parameters match the freeze prefix(es) {unmatched}. "
            f"Parameter names are: {names}"
        )

    frozen = []
    for name, param in module.named_parameters():
        if any(matches(name, p) for p in prefixes):
            param.requires_grad_(False)
            frozen.append(name)
    return frozen


def check_transfer_method(method: str, freeze: Sequence[str]) -> None:
    """Check the fine-tuning method and its options are valid together.

    Parameters
    ----------
    method : str
        Fine-tuning method, one of `TRANSFER_METHODS` (see
        `prepare_for_fine_tuning`).
    freeze : Sequence[str]
        Parameter-name prefixes to freeze (see `freeze_parameters`).

    Raises
    ------
    ValueError
        If `method` is unknown, or `freeze` is given with ``"film"`` (which
        already freezes every pretrained parameter).

    """
    if method not in TRANSFER_METHODS:
        raise ValueError(
            f"Unknown transfer method {method!r}; expected one of {TRANSFER_METHODS}"
        )
    if method == "film" and freeze:
        raise ValueError(
            "transfer.freeze only applies to method 'full': method 'film' already "
            f"freezes every pretrained parameter (got freeze={list(freeze)})"
        )


def prepare_for_fine_tuning(
    module: torch.nn.Module, method: str, freeze: Sequence[str]
) -> None:
    """Choose which parameters fine-tuning trains.

    Parameters
    ----------
    module : torch.nn.Module
        The pretrained model's torch module (``ConvNP.model``), with its
        weights already loaded.
    method : str
        ``"full"`` trains every parameter except those under `freeze`.
        ``"film"`` freezes every pretrained parameter and adds identity FiLM
        layers after the UNet's convolutions (see
        `ds_greenland.models.film.add_film_layers`), so only those train.
    freeze : Sequence[str]
        Parameter-name prefixes to freeze with ``"full"`` (see
        `freeze_parameters`). Must be empty with ``"film"``.

    Raises
    ------
    ValueError
        For the reasons `check_transfer_method`, `freeze_parameters` and
        `add_film_layers` raise.

    """
    check_transfer_method(method, freeze)
    if method == "film":
        module.requires_grad_(False)
        film_convs = add_film_layers(module)
        logger.info(
            "Froze every pretrained parameter and added FiLM layers after %d UNet "
            "convolutions: %s",
            len(film_convs),
            film_convs,
        )
    elif freeze:
        frozen = freeze_parameters(module, freeze)
        logger.info("Froze %d parameter tensors under %s", len(frozen), list(freeze))


def mean_task_loss(model: ConvNP, tasks: Sequence[Task]) -> float:
    """Mean normalised loss over `tasks`, as `Trainer` computes its validation loss.

    Parameters
    ----------
    model : deepsensor.model.ConvNP
        Model to evaluate.
    tasks : Sequence[deepsensor.data.Task]
        Tasks to evaluate it on.

    Returns
    -------
    float
        Mean of ``model.loss_fn(task, normalise=True)`` over `tasks`.

    """
    with torch.no_grad():
        losses = [
            model.loss_fn(task, normalise=True).detach().cpu().numpy() for task in tasks
        ]
    return float(np.mean(losses))


@hydra.main(version_base=None, config_path="../configs", config_name="transfer")
def main(config: DictConfig) -> None:
    """Fine-tune a pretrained DeepSensor model on the experiment's dataset.

    Fetches the pretrained run's model config, data processor and weights
    from W&B, and logs how its variables pair with the experiment's (see
    `check_variable_order`); builds the training/validation tasks for the selected
    experiment's dataset, normalised with the pretrained data processor; then
    rebuilds the pretrained model, loads its weights, sets which parameters
    to train (all but some frozen layers, or only added FiLM layers) and logs
    its zero-shot validation loss, and fine-tunes it with `Trainer.train`.

    Parameters
    ----------
    config : DictConfig
        Hydra-composed run configuration (see ``src/ds_greenland/configs/``).
        Its ``model`` section is replaced with the pretrained run's
        architecture. ``config.transfer`` holds the run-specific parameters:

        run_ref : str
            W&B run reference (``"entity/project/run_id"``) of the pretrained
            model.
        weights_filename : str
            Weights checkpoint within that run's files to start from.
        refit_normalisation : bool
            If false, normalise the new dataset with the pretrained run's
            variable statistics. If true, fit them on the new dataset instead
            (the coordinate normalisation is always the pretrained run's).
        method : str
            ``"full"`` (fine-tune every parameter not under `freeze`) or
            ``"film"`` (train only FiLM layers added to the UNet); see
            `prepare_for_fine_tuning`.
        freeze : list[str]
            Parameter-name prefixes to freeze with ``method: full`` (see
            `freeze_parameters`).
        zero_shot_eval : bool
            If set, log the pretrained model's loss on the new validation
            tasks before fine-tuning and use it as the baseline: the
            pretrained weights are saved as the best checkpoint(s) (epoch 0),
            and fine-tuning only replaces them by beating that loss (see
            `Trainer.set_baseline`).

    Returns
    -------
    None
        Training progress and results are logged and checkpointed as a
        side effect (see `Trainer.train`); nothing is returned.

    Raises
    ------
    ValueError
        If the new dataset's structure doesn't match the pretrained model's
        (see `check_task_loader_compatible`), if its ``dataloader.context_delta_t``
        differs from the pretrained run's (see `check_context_delta_t`), for any
        of the reasons `prepare_for_fine_tuning` raises (e.g. an unknown method,
        or a freeze prefix matching no parameters), or for any of the reasons
        `prepare_training_data` raises.

    """
    transfer_config = config["transfer"]
    run_ref = transfer_config["run_ref"]
    weights_fn = transfer_config["weights_filename"]
    # Defaulted so standalone configs written before `method` existed keep working.
    method = transfer_config.get("method", "full")
    freeze = list(transfer_config["freeze"])
    resume = config["training"].get("resume", False)
    # Fail on a bad method before spending time on W&B and data loading.
    check_transfer_method(method, freeze)

    # Fetch the pretrained run first: its architecture replaces the experiment's
    # `model` section, which W&B records below and `Trainer` reads.
    files_path = fetch_pretrained_files(run_ref, weights_fn)
    logger.info("Loading pretrained run %s from: %s", run_ref, files_path)
    pretrained_model_config = load_pretrained_model_config(
        os.path.join(files_path, MODEL_CONFIG_FILE)
    )
    run_config_path = fetch_pretrained_run_config(run_ref, files_path)
    if run_config_path is None:
        logger.warning(
            "The pretrained run has no %s, so the new experiment's variable order "
            "and dataloader.context_delta_t can't be checked against its",
            RUN_CONFIG_FILE,
        )
    else:
        pretrained_run_config = OmegaConf.load(run_config_path)
        assert isinstance(pretrained_run_config, DictConfig)
        check_variable_order(pretrained_run_config["data"], config["data"])
        check_context_delta_t(pretrained_run_config["dataloader"], config["dataloader"])
    with open_dict(config):
        config["model"] = pretrained_model_config
    logger.info(
        "Using the pretrained model's architecture; the experiment's `model` "
        "section is ignored"
    )

    # Initialize W&B early to track the full run (data loading, model build, training)
    wandb_run = None
    use_wandb = config["logging"].get("wandb", {}).get("enabled", False)
    if use_wandb and not resume:
        wandb_cfg = config["logging"]["wandb"]
        wandb_run = wandb.init(
            project=wandb_cfg.get("project", "deepsensor-spatial-interpolation"),
            entity=wandb_cfg.get("entity"),
            name=wandb_cfg.get("name"),
            tags=[*wandb_cfg.get("tags", []), "transfer-learning"],
            notes=wandb_cfg.get("notes", ""),
            config={
                "model": to_plain(config["model"]),
                "training": to_plain(config["training"]),
                "data": to_plain(config["data"]),
                "transfer": to_plain(transfer_config),
            },
        )
        logger.info("Initialized W&B run: %s", wandb_run.name)
        logger.info("W&B URL: %s", wandb_run.url)

    logger.info(
        "Active devices before updating default: %s", torch.get_default_device()
    )
    if torch.cuda.is_available():
        set_gpu_default_device()

    logger.info("Active devices after updating default: %s", torch.get_default_device())
    logger.info("Configuration:\n%s", OmegaConf.to_yaml(config))

    # Normalise the new data the way the pretrained model saw its training data.
    data_processor = DataProcessor(files_path)
    pretrained_vars = set(data_processor.config) - {"coords"}
    if transfer_config["refit_normalisation"]:
        for var_ID in pretrained_vars:
            del data_processor.config[var_ID]
        logger.info(
            "Fitting variable normalisation on the new dataset (keeping the "
            "pretrained coordinate normalisation)"
        )

    data = prepare_training_data(config, data_processor=data_processor)

    if not transfer_config["refit_normalisation"]:
        fitted_vars = sorted(
            set(data.data_processor.config) - {"coords"} - pretrained_vars
        )
        if fitted_vars:
            logger.warning(
                "No pretrained normalisation statistics for %s; fitted them on "
                "the new dataset",
                fitted_vars,
            )

    check_task_loader_compatible(pretrained_model_config, data.task_loader)
    new_density = compute_greatest_data_density(data.task_loader)
    if new_density != pretrained_model_config["internal_density"]:
        logger.warning(
            "The new dataset's grid density (%d points per unit) differs from the "
            "pretrained model's internal_density (%d); keeping the pretrained value "
            "so its convolutions keep the spatial scale they were trained at",
            new_density,
            pretrained_model_config["internal_density"],
        )

    # Build the pretrained model
    logger.info("Building model...")
    model_wrapper = DeepSensorModel(config)
    model = model_wrapper.build_model(data.data_processor, data.task_loader)
    model_wrapper.load_model(os.path.join(files_path, weights_fn))

    prepare_for_fine_tuning(model.model, method, freeze)
    logger.info("Trainable model parameters: %d", model_wrapper.count_parameters())

    trainer = Trainer(model_wrapper, config, wandb_run=wandb_run)

    # When resuming, `Trainer` has already replaced these weights with the run's
    # last checkpoint and restored its best losses.
    if transfer_config["zero_shot_eval"] and not resume:
        logger.info("Computing zero-shot loss of the pretrained model...")
        zero_shot = {"zero_shot/val_loss": mean_task_loss(model, data.val_tasks)}
        if config["logging"]["log_stnval"]:
            zero_shot["zero_shot/stnval_loss"] = mean_task_loss(
                model, data.stnval_tasks
            )
        for key, value in zero_shot.items():
            logger.info("%s: %.6f", key, value)
        if wandb_run is not None:
            wandb_run.summary.update(zero_shot)
        # Fine-tuning must beat the pretrained model to replace it as the
        # run's best checkpoint (saved as epoch 0).
        trainer.set_baseline(
            zero_shot["zero_shot/val_loss"], zero_shot.get("zero_shot/stnval_loss")
        )

    logger.info("Starting fine-tuning...")
    trainer.train(
        data.truth_ds,
        data.task_stream_tr,
        data.val_tasks,
        mask=data.lsm,
        stnval_tasks=data.stnval_tasks,
    )

    logger.info("Fine-tuning complete!")
    logger.info("Best validation loss: %.6f", trainer.best_val_loss)


if __name__ == "__main__":
    main()
