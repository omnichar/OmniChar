"""An Ideogram 4.6 LoRA trained here loads in ComfyUI, back into our fuser, and as a warm start."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from inline_core.training import arch as archs
from inline_core.training import trainer

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
safetensors = pytest.importorskip("safetensors")

ARCH = archs.ARCHS[archs.IDEOGRAM46]
TARGETS = ["attention.qkv", "attention.o", "feed_forward.w1", "feed_forward.w2", "feed_forward.w3"]


class _Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.qkv = torch.nn.Linear(8, 24, bias=False)
        self.o = torch.nn.Linear(8, 8, bias=False)


class _FeedForward(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.w1 = torch.nn.Linear(8, 16, bias=False)
        self.w2 = torch.nn.Linear(16, 8, bias=False)
        self.w3 = torch.nn.Linear(8, 16, bias=False)


class _Block(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attention = _Attention()
        self.feed_forward = _FeedForward()


class _Tiny(torch.nn.Module):
    """Ideogram's module names at toy width."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Block()])


def _trained(seed: int = 0) -> Any:
    torch.manual_seed(seed)
    config = peft.LoraConfig(r=4, lora_alpha=4, target_modules=TARGETS, init_lora_weights=False)
    return peft.inject_adapter_in_model(config, _Tiny())


def _saved(tmp_path: Path) -> Path:
    path = tmp_path / "lin.safetensors"
    trainer._save_lora(_trained(), str(path), alpha=4, arch=ARCH)
    return path


def _keys(path: Path) -> list[str]:
    with safetensors.safe_open(str(path), framework="pt") as f:
        return list(f.keys())


def test_every_key_carries_comfys_prefix(tmp_path: Path) -> None:
    keys = _keys(_saved(tmp_path))
    assert keys and all(k.startswith("diffusion_model.layers.0.") for k in keys)
    assert "diffusion_model.layers.0.attention.qkv.lora_A.weight" in keys


def test_comfys_generic_format_matches_the_published_checkpoint(tmp_path: Path) -> None:
    """Mirrors comfy/lora.py model_lora_keys_unet: ``diffusion_model.<key without .weight>``."""
    models = Path(os.environ.get("INLINE_MODELS_DIR", Path(__file__).parents[1] / "models"))
    checkpoint = models / "diffusion_models" / "ideogram_4.6_bf16.safetensors"
    if not checkpoint.is_file():
        pytest.skip("the Ideogram 4.6 Comfy checkpoint is not on disk")
    with safetensors.safe_open(str(checkpoint), framework="pt") as f:
        comfy = {f"diffusion_model.{k.removesuffix('.weight')}" for k in f.keys()}
    stems = {k.removesuffix(".weight").rsplit(".", 1)[0] for k in _keys(_saved(tmp_path))}
    assert stems <= comfy


def test_our_fuser_still_loads_it(tmp_path: Path) -> None:
    from inline_core.graph.loader_runners import LoraRef
    from inline_core.models.lora import plan_loras

    plan = plan_loras(_Tiny(), (LoraRef(file=str(_saved(tmp_path)), strength=1.0),))
    assert len(plan) == len(TARGETS)


def test_a_snapshot_warm_starts_through_the_prefix(tmp_path: Path) -> None:
    path = _saved(tmp_path)
    fresh = _trained(seed=1)
    trainer._load_init_lora(SimpleNamespace(unwrap_model=lambda m: m), fresh, path, ARCH)
    want = peft.get_peft_model_state_dict(_trained())
    got = peft.get_peft_model_state_dict(fresh)
    assert all(torch.equal(want[k], got[k]) for k in want)


def test_the_trigger_travels_in_the_metadata() -> None:
    assert trainer._trigger({"triggerWord": " lin "}) == {"modelspec.trigger_phrase": "lin"}
    assert trainer._trigger({"triggerWord": ""}) == {}
