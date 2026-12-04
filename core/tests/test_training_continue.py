"""Continuing a run: a new learning rate wins, and a snapshot loads back as the adapter it was."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")

from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import trainer  # noqa: E402


class _Accelerator:
    is_main_process = True

    def unwrap_model(self, model: Any) -> Any:
        return model


class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.to_q = torch.nn.Linear(8, 8)
        self.to_k = torch.nn.Linear(8, 8)

    def forward(self, x: Any) -> Any:
        return self.to_k(self.to_q(x))


def _arch(export: Any = None) -> archs.TrainingArch:
    base = archs.get("z-image")
    return archs.TrainingArch(
        key=base.key, target_modules=base.target_modules, sigma=base.sigma,
        timestep=base.timestep, target=base.target, forward=base.forward, export_keys=export,
    )


def _lora(modules: list[str]) -> Any:
    config = peft.LoraConfig(r=4, lora_alpha=4, target_modules=modules, init_lora_weights=False)
    return peft.get_peft_model(_Tiny(), config)


def _lora_weights(model: Any) -> dict[str, Any]:
    return {k: v.clone() for k, v in peft.get_peft_model_state_dict(model).items()}


def test_the_new_learning_rate_replaces_the_loaded_one() -> None:
    optimizer = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(2))], lr=1e-4)
    optimizer.load_state_dict(optimizer.state_dict())
    trainer.set_learning_rate(optimizer, 5e-5)
    assert all(group["lr"] == 5e-5 for group in optimizer.param_groups)


def test_only_an_arch_written_in_its_own_keys_can_warm_start() -> None:
    assert trainer.warm_startable(_arch())
    assert not trainer.warm_startable(_arch(export=lambda state: state))


def test_a_snapshot_loads_back_as_the_adapter_that_wrote_it(tmp_path: Path) -> None:
    source = _lora(["to_q", "to_k"])
    path = tmp_path / "step-000500.safetensors"
    trainer._save_lora(source, str(path), alpha=4, arch=_arch())

    target = _lora(["to_q", "to_k"])
    trainer._load_init_lora(_Accelerator(), target, path, _arch())

    want, got = _lora_weights(source), _lora_weights(target)
    assert want.keys() == got.keys()
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_a_snapshot_from_another_lora_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "other.safetensors"
    trainer._save_lora(_lora(["to_q", "to_k"]), str(path), alpha=4, arch=_arch())
    with pytest.raises(ValueError, match="does not match"):
        trainer._load_init_lora(_Accelerator(), _lora(["to_q"]), path, _arch())


def test_an_exported_arch_refuses_a_warm_start(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="last checkpoint"):
        trainer._load_init_lora(
            _Accelerator(), _lora(["to_q"]), tmp_path / "x.safetensors", _arch(lambda s: s)
        )


def test_an_optimizer_state_loads_without_unpickling_code(tmp_path: Path) -> None:
    param = torch.nn.Parameter(torch.ones(3))
    optimizer = torch.optim.AdamW([param], lr=1e-4)
    param.grad = torch.ones(3)
    optimizer.step()
    torch.save(optimizer.state_dict(), tmp_path / "optimizer.pt")
    loaded = torch.load(tmp_path / "optimizer.pt", weights_only=True)
    assert loaded["state"][0]["step"] == 1
