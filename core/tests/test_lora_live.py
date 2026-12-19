"""Live LoRA adapters: same output as fusing, detachable, and a strength change never re-reads."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from inline_core.graph.loader_runners import LoraRef

torch = pytest.importorskip("torch")

from inline_core.models import lora, lora_live  # noqa: E402


class _Tiny(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.a = torch.nn.Linear(8, 16)
        self.b = torch.nn.Linear(16, 8)

    def forward(self, x: Any) -> Any:
        return self.b(torch.relu(self.a(x)))


def _lora(root: Path, name: str, rank: int = 2, *, seed: int, alpha: float | None = None) -> str:
    from safetensors.torch import save_file

    gen = torch.Generator().manual_seed(seed)
    state: dict[str, Any] = {
        "a.lora_down.weight": torch.randn(rank, 8, generator=gen),
        "a.lora_up.weight": torch.randn(16, rank, generator=gen),
        "diffusion_model.b.lora_A.weight": torch.randn(rank, 16, generator=gen),
        "diffusion_model.b.lora_B.weight": torch.randn(8, rank, generator=gen),
    }
    if alpha is not None:
        state["a.alpha"] = torch.tensor(alpha)
    path = root / name
    save_file(state, str(path))
    return str(path)


def _model(dtype: Any = None) -> Any:
    torch.manual_seed(0)
    model = _Tiny()
    return model.to(dtype) if dtype is not None else model


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("strength", [0.5, 1.0])
def test_live_matches_fused(tmp_path: Path, count: int, strength: float) -> None:
    files = [
        _lora(tmp_path, "one.safetensors", seed=1, alpha=1.0),
        _lora(tmp_path, "two.safetensors", seed=2),
    ]
    stack = tuple(LoraRef(f, strength) for f in files[:count])
    x = torch.randn(3, 8)
    fused, live = _model(), _model()

    lora.fuse_loras(fused, stack)
    assert lora_live.attach(live, stack) == []

    torch.testing.assert_close(live(x), fused(x), rtol=1e-5, atol=1e-5)


def test_detach_restores_the_base_exactly(tmp_path: Path) -> None:
    model, base = _model(), _model()
    x = torch.randn(3, 8)
    lora_live.attach(model, (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),))
    assert not torch.equal(model(x), base(x))

    lora_live.detach(model)

    assert torch.equal(model(x), base(x))
    assert not model.a._forward_hooks and not list(model.a.buffers())
    assert set(model.state_dict()) == set(base.state_dict())


def test_attach_is_idempotent_and_stays_out_of_the_state_dict(tmp_path: Path) -> None:
    model = _model()
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),)
    lora_live.attach(model, stack)
    once = model(torch.ones(1, 8))

    lora_live.attach(model, stack)

    assert len(model.a._forward_hooks) == 1
    assert torch.equal(model(torch.ones(1, 8)), once)
    assert set(model.state_dict()) == set(_model().state_dict())


def test_a_strength_change_rescales_without_reading_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import safetensors.torch

    path = _lora(tmp_path, "l.safetensors", seed=1)
    model, fused = _model(), _model()
    lora_live.attach(model, (LoraRef(path, 1.0),))

    def refuse(*_a: object, **_k: object) -> None:
        raise AssertionError("a rescale must not re-read the LoRA")

    monkeypatch.setattr(safetensors.torch, "load_file", refuse)
    assert lora_live.attach(model, (LoraRef(path, 0.25),)) == []
    monkeypatch.undo()

    lora.fuse_loras(fused, (LoraRef(path, 0.25),))
    x = torch.randn(2, 8)
    torch.testing.assert_close(model(x), fused(x), rtol=1e-5, atol=1e-5)


def test_a_rewritten_file_at_the_same_path_is_read_again(tmp_path: Path) -> None:
    import os

    path = _lora(tmp_path, "l.safetensors", seed=1)
    model, fused = _model(), _model()
    lora_live.attach(model, (LoraRef(path, 1.0),))
    _lora(tmp_path, "l.safetensors", seed=7, rank=3)
    os.utime(path, ns=(1, 1))

    lora_live.attach(model, (LoraRef(path, 1.0),))

    lora.fuse_loras(fused, (LoraRef(path, 1.0),))
    x = torch.randn(2, 8)
    torch.testing.assert_close(model(x), fused(x), rtol=1e-5, atol=1e-5)


def test_a_different_stack_replaces_the_previous_one(tmp_path: Path) -> None:
    one = _lora(tmp_path, "one.safetensors", seed=1)
    two = _lora(tmp_path, "two.safetensors", seed=2)
    model, fused = _model(), _model()
    lora_live.attach(model, (LoraRef(one, 1.0),))

    lora_live.attach(model, (LoraRef(two, 0.5),))

    lora.fuse_loras(fused, (LoraRef(two, 0.5),))
    x = torch.randn(2, 8)
    torch.testing.assert_close(model(x), fused(x), rtol=1e-5, atol=1e-5)
    assert len(model.a._forward_hooks) == 1


@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_half_precision_bases_keep_the_adapter_in_their_dtype(tmp_path: Path, dtype: str) -> None:
    half = getattr(torch, dtype)
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 0.5),)
    model, reference = _model(half), _model()
    lora.fuse_loras(reference, stack)

    lora_live.attach(model, stack)

    assert model.a.get_buffer("_inline_lora_down_0").dtype is half
    x = torch.randn(2, 8)
    torch.testing.assert_close(model(x.to(half)).float(), reference(x), rtol=0.05, atol=0.05)


def test_rides_on_a_comfy_int8_layer_like_its_own_adapter(tmp_path: Path) -> None:
    from inline_core.models.comfy_int8 import Int8Spec
    from inline_core.models.int8_linear import quantize_linears

    path = _lora(tmp_path, "l.safetensors", seed=1)
    live, own = _model(), _model()
    spec = Int8Spec(groupsize=0, full_precision=False)
    for model in (live, own):
        quantize_linears(model, ["a", "b"], spec)
    lora.fuse_loras(own, (LoraRef(path, 0.5),))  # takes ComfyInt8Linear.add_adapter

    assert lora_live.attach(live, (LoraRef(path, 0.5),)) == []

    x = torch.randn(4, 8)
    torch.testing.assert_close(live(x), own(x), rtol=1e-5, atol=1e-5)


def test_rides_on_a_torchao_int8_layer(tmp_path: Path) -> None:
    quantization = pytest.importorskip("torchao.quantization")
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),)
    model = _model(torch.bfloat16)
    quantization.quantize_(model, quantization.Int8WeightOnlyConfig(version=2))
    base = copy.deepcopy(model)
    x = torch.randn(2, 8, dtype=torch.bfloat16)

    assert lora_live.attach(model, stack) == []

    plain = base.a(x)
    plan = lora.plan_loras(base, stack)
    (down, up, scale), = plan["a"]
    expected = plain + (x.float() @ down.T @ up.T * scale).to(plain.dtype)
    torch.testing.assert_close(model.a(x), expected, rtol=0.02, atol=0.05)


def test_targets_that_cannot_go_live_attach_nothing(tmp_path: Path) -> None:
    path = _lora(tmp_path, "l.safetensors", seed=1)
    model = _model()
    # What AdaLN factorisation does: same path, a narrower input, so a planned delta no longer fits.
    model.a = torch.nn.Linear(4, 16)

    blocked = lora_live.attach(model, (LoraRef(path, 1.0),))

    assert blocked == ["a"]
    assert not model.a._forward_hooks and not model.b._forward_hooks


def test_a_reshaped_or_conv_target_is_a_blocker(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    class _Conv(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv = torch.nn.Conv2d(4, 4, 1)
            self.proj = torch.nn.Linear(4, 4)

    path = tmp_path / "c.safetensors"
    save_file(
        {
            "conv.lora_down.weight": torch.ones(1, 4, 1, 1),
            "conv.lora_up.weight": torch.ones(4, 1, 1, 1),
            "proj.lora_down.weight": torch.ones(1, 4), "proj.lora_up.weight": torch.ones(4, 1),
        },
        str(path),
    )
    model = _Conv()
    plans = lora_live.plan_stack(model, (LoraRef(str(path), 1.0),))

    assert lora_live.blockers(model, plans) == ["conv"]
    assert lora_live.blockers(model, plans, lambda name: name == "proj") == ["conv", "proj"]


def test_an_unmatched_key_still_fails_loudly(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    from inline_core.errors import ComponentError

    path = tmp_path / "x.safetensors"
    save_file(
        {"nope.lora_down.weight": torch.ones(1, 8), "nope.lora_up.weight": torch.ones(16, 1)},
        str(path),
    )

    with pytest.raises(ComponentError, match="does not match this model"):
        lora_live.attach(_model(), (LoraRef(str(path), 1.0),))


# --- the load seam ----------------------------------------------------------------------------


class _Pipe:
    def __init__(self, fused: tuple[LoraRef, ...]) -> None:
        self.fused = fused
        self.transformer = _model()


def _loader(calls: list[tuple[LoraRef, ...]]) -> Any:
    cache: dict[tuple[LoraRef, ...], _Pipe] = {}

    def load(fused: tuple[LoraRef, ...]) -> _Pipe:
        calls.append(fused)
        return cache.setdefault(fused, _Pipe(fused))

    return load


def test_a_lora_swap_reuses_the_base(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("INLINE_LORA_MODE", raising=False)
    calls: list[tuple[LoraRef, ...]] = []
    load = _loader(calls)
    one = (LoraRef(_lora(tmp_path, "one.safetensors", seed=1), 1.0),)
    two = (LoraRef(_lora(tmp_path, "two.safetensors", seed=2), 0.7),)

    first = lora_live.load_with_stack(load, lambda p: p.transformer, one, label="t")
    second = lora_live.load_with_stack(load, lambda p: p.transformer, two, label="t")
    plain = lora_live.load_with_stack(load, lambda p: p.transformer, (), label="t")

    assert first is second is plain and calls == [(), (), ()]
    assert not plain.transformer.a._forward_hooks


def test_a_stack_that_cannot_go_live_is_fused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("INLINE_LORA_MODE", raising=False)
    calls: list[tuple[LoraRef, ...]] = []
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),)

    pipe = lora_live.load_with_stack(
        _loader(calls), lambda p: p.transformer, stack, label="t", precheck=lambda: ["a"]
    )

    assert calls == [stack] and pipe.fused == stack


def test_the_fuse_flag_rolls_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("INLINE_LORA_MODE", "fuse")
    calls: list[tuple[LoraRef, ...]] = []
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),)

    lora_live.load_with_stack(_loader(calls), lambda p: p.transformer, stack, label="t")

    assert calls == [stack]


@pytest.mark.parametrize(
    ("raw", "mode"), [("", "live"), ("LIVE", "live"), ("fuse", "fuse"), ("fsue", "fuse")]
)
def test_the_mode_flag(monkeypatch: pytest.MonkeyPatch, raw: str, mode: str) -> None:
    from inline_core import config

    monkeypatch.setenv("INLINE_LORA_MODE", raw)
    assert config.lora_mode() == mode


def test_a_failed_install_leaves_nothing_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model, base = _model(), _model()
    stack = (LoraRef(_lora(tmp_path, "l.safetensors", seed=1), 1.0),)
    real = lora_live._add_term  # pyright: ignore[reportPrivateUsage]
    calls: list[int] = []

    def flaky(*args: Any) -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("out of memory")
        real(*args)

    monkeypatch.setattr(lora_live, "_add_term", flaky)
    with pytest.raises(RuntimeError):
        lora_live.attach(model, stack)
    monkeypatch.undo()

    x = torch.randn(2, 8)
    assert torch.equal(model(x), base(x)) and not model.a._forward_hooks
    assert lora_live.attach(model, stack) == [] and not torch.equal(model(x), base(x))
