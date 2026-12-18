"""Tests for ``ds_greenland.training.trainer.Trainer``: best-checkpoint tracking and W&B setup."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import ds_greenland.training.trainer as trainer_module
import ds_greenland.utils.wandb_utils as wu
from ds_greenland.models import DeepSensorModel
from ds_greenland.training import Trainer


@pytest.fixture
def trainer(tmp_path, monkeypatch, tiny_model_config, tiny_dp_and_task_loader):
    """Build a `Trainer` without W&B around a tiny model, checkpointing under `tmp_path`."""
    monkeypatch.chdir(tmp_path)
    data_processor, task_loader, _ = tiny_dp_and_task_loader
    config = OmegaConf.merge(
        tiny_model_config,
        {
            "training": {"optimizer": "adam", "learning_rate": 1e-3, "resume": False},
            "logging": {"wandb": {"enabled": False}},
            "visualization": {
                "plot_dates": None,
                "res_factor_maps": 1,
                "crs": "north_polar",
                "cmap": "viridis",
                "fig_size": 3,
            },
        },
    )
    wrapper = DeepSensorModel(config)
    wrapper.build_model(data_processor, task_loader)
    return Trainer(wrapper, config)


def _weights(path: str) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True)


class TestSetBaseline:
    def test_starts_tracking_from_the_baseline_and_saves_current_weights(self, trainer):
        trainer.epochs_without_improvement = 3

        trainer.set_baseline(0.5, 0.7)

        assert trainer.best_val_loss == 0.5
        assert trainer.best_stnval_loss == 0.7
        assert trainer.epochs_without_improvement == 0
        state = trainer.model.model.model.state_dict()
        for filename in ("best-weights.pt", "best-weights-stnval.pt"):
            saved = _weights(os.path.join(trainer.local_save_dir, filename))
            assert saved.keys() == state.keys()
            assert all(torch.equal(saved[k].cpu(), state[k].cpu()) for k in state)

    def test_without_stnval_loss_leaves_stnval_tracking_alone(self, trainer):
        trainer.set_baseline(0.5)

        assert trainer.best_stnval_loss == np.inf
        assert os.path.exists(os.path.join(trainer.local_save_dir, "best-weights.pt"))
        assert not os.path.exists(
            os.path.join(trainer.local_save_dir, "best-weights-stnval.pt")
        )

    def test_respects_save_best_only(self, trainer):
        trainer.train_config["save_best_only"] = False

        trainer.set_baseline(0.5)

        assert trainer.best_val_loss == 0.5
        assert not os.path.exists(
            os.path.join(trainer.local_save_dir, "best-weights.pt")
        )

    def test_records_epoch_zero_in_the_wandb_summary(self, trainer, monkeypatch):
        summary: dict[str, float] = {}
        saved: list[str] = []
        fake_wandb = SimpleNamespace(
            run=SimpleNamespace(summary=summary),
            save=lambda path, base_path: saved.append(os.path.basename(path)),
        )
        monkeypatch.setattr(trainer_module, "wandb", fake_wandb)
        trainer.use_wandb = True
        trainer.wandb_run = SimpleNamespace(dir=os.getcwd())

        trainer.set_baseline(0.5, 0.7)

        assert summary == {
            "best_val_loss": 0.5,
            "best_val_loss_epoch": 0,
            "best_stnval_loss": 0.7,
            "best_stnval_loss_epoch": 0,
        }
        assert saved == ["best-weights.pt", "best-weights-stnval.pt"]


@pytest.fixture
def trainer_config():
    return OmegaConf.create(
        {
            "model": {"unet_channels": [4, 4], "likelihood": "cnp"},
            "training": {"optimizer": "adam", "learning_rate": 1e-3, "resume": False},
            "data": {"target_var_IDs": "var"},
            "logging": {"wandb": {"enabled": True, "watch_model": False}},
            "visualization": {
                "plot_dates": None,
                "res_factor_maps": 1,
                "crs": "plate_carree",
                "cmap": "viridis",
                "fig_size": 3.0,
            },
        }
    )


@pytest.fixture
def built_model(trainer_config, tiny_dp_and_task_loader):
    data_processor, task_loader, _ = tiny_dp_and_task_loader
    model = DeepSensorModel(trainer_config)
    model.build_model(data_processor, task_loader)
    return model


@pytest.fixture
def fake_wandb(monkeypatch, tmp_path):
    """Replace W&B calls with fakes; returns the run and the list of saved paths."""
    run_config: dict = {}
    run = SimpleNamespace(
        dir=str(tmp_path),
        name="run",
        url="url",
        config=SimpleNamespace(update=run_config.update, values=run_config),
    )
    saved: list[str] = []

    monkeypatch.setattr(wu.wandb, "init", lambda **kwargs: run)
    monkeypatch.setattr(
        trainer_module.wandb, "save", lambda path, **kw: saved.append(path)
    )
    return run, saved


class TestTrainerWandbSetup:
    @pytest.mark.parametrize("pass_run", [False, True], ids=["new_run", "existing_run"])
    def test_saves_files_needed_to_reload_model(
        self, trainer_config, built_model, fake_wandb, tmp_path, pass_run
    ):
        run, saved = fake_wandb

        Trainer(built_model, trainer_config, wandb_run=run if pass_run else None)

        files_dir = tmp_path / "files"
        for name in [wu.MODEL_CONFIG_FILE, wu.DATA_PROCESSOR_CONFIG_FILE]:
            assert (files_dir / name).exists()
            assert os.path.join(str(files_dir), name) in saved
        with open(files_dir / wu.MODEL_CONFIG_FILE) as f:
            saved_likelihood = json.load(f)["likelihood"]
        assert saved_likelihood == built_model.model.config["likelihood"]
        assert run.config.values["model_parameters"] == built_model.count_parameters()
