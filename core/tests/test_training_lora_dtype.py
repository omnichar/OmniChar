"""The trainable adapter's precision: fp32 by default, bf16 only when a run asks for it."""

from __future__ import annotations

from typing import Any

import pytest

torch: Any = pytest.importorskip("torch")
peft: Any = pytest.importorskip("peft")

from inline_core.training import trainer  # noqa: E402


def _bf16_model_with_adapter() -> Any:
    model = torch.nn.Sequential(torch.nn.Linear(16, 16)).to(torch.bfloat16)
    model.requires_grad_(False)
    config = peft.LoraConfig(r=4, lora_alpha=4, target_modules=["0"])
    return peft.inject_adapter_in_model(config, model)


def _adapter_dtypes(model: Any) -> set[Any]:
    return {p.dtype for p in model.parameters() if p.requires_grad}


def test_peft_creates_the_adapter_in_the_base_dtype() -> None:
    # The premise of the fix: without it, a bf16 base trains a bf16 adapter.
    assert _adapter_dtypes(_bf16_model_with_adapter()) == {torch.bfloat16}


def test_adapter_is_upcast_and_the_base_is_not() -> None:
    model = _bf16_model_with_adapter()
    trainer.upcast_adapter(model, "fp32")
    assert _adapter_dtypes(model) == {torch.float32}
    frozen = {p.dtype for p in model.parameters() if not p.requires_grad}
    assert frozen == {torch.bfloat16}
    out = model(torch.randn(2, 16, dtype=torch.bfloat16))
    assert out.dtype == torch.bfloat16


def test_an_fp32_adapter_keeps_a_step_bf16_rounds_away() -> None:
    model = _bf16_model_with_adapter()
    trainer.upcast_adapter(model, "fp32")
    weight = next(p for n, p in model.named_parameters() if "lora_A" in n)
    before = weight.detach().clone()
    with torch.no_grad():
        weight.add_(1e-5)
    assert torch.all(weight != before)


def test_bf16_leaves_the_adapter_alone_and_anything_else_is_refused() -> None:
    model = _bf16_model_with_adapter()
    trainer.upcast_adapter(model, "bf16")
    assert _adapter_dtypes(model) == {torch.bfloat16}
    with pytest.raises(RuntimeError, match="fp32 or bf16"):
        trainer.upcast_adapter(model, "fp16")
