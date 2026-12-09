"""Tests for ``ds_greenland.training.trainer.Trainer``'s best-checkpoint tracking."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import ds_greenland.training.trainer as trainer_module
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
