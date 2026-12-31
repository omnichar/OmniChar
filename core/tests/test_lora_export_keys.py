"""Each arch exports LoRA keys in a form ComfyUI's loader was measured to accept (2026-12-15)."""

from __future__ import annotations

import pytest

from inline_core.training import arch as archs

torch = pytest.importorskip("torch")

#: One trained module per arch, as PEFT names it, and the exported key ComfyUI resolves.
CASES = {
    archs.Z_IMAGE: ("layers.0.attention.to_q", "transformer.layers.0.attention.to_q"),
    archs.KREA2: ("final_layer.linear", "transformer.final_layer.linear"),
    archs.FLUX1: ("transformer_blocks.0.attn.to_q", "transformer.transformer_blocks.0.attn.to_q"),
    archs.FLUX2: ("transformer_blocks.0.attn.to_q", "transformer.transformer_blocks.0.attn.to_q"),
    archs.MOSS_IMAGE: ("layers.0.proj.ffn_down", "diffusion_model.layers.0.proj.ffn_down"),
    archs.IDEOGRAM46: ("layers.0.attention.qkv", "diffusion_model.layers.0.attention.qkv"),
    archs.QWEN21: (
        "transformer_blocks.0.img_mlp.gate_layer",
        "transformer.transformer_blocks.0.img_mlp.gate_layer",
    ),
    archs.MINIMAX_H3: ("transformer_blocks.0.ff.net.2", "diffusion_model.blocks.0.mlp.fc2"),
    archs.LTX25: (
        "transformer_blocks.0.attn1.to_q",
        "diffusion_model.transformer_blocks.0.attn1.to_q",
    ),
}


def test_every_training_arch_is_pinned() -> None:
    assert set(CASES) == set(archs.ARCHS)


@pytest.mark.parametrize("key", sorted(CASES))
def test_exported_keys_are_ones_comfyui_loads(key: str) -> None:
    module, expected = CASES[key]
    state = {
        f"{module}.lora_A.weight": torch.ones(2, 4),
        f"{module}.lora_B.weight": torch.ones(4, 2),
        f"{module}.alpha": torch.tensor(2.0),
    }
    out = archs.exported(archs.ARCHS[key], state)
    assert f"{expected}.lora_A.weight" in out
    assert all(k.startswith(("diffusion_model.", "transformer.")) for k in out)


@pytest.mark.parametrize("key", sorted(CASES))
def test_exported_lokr_keys_land_where_the_lora_ones_do(key: str) -> None:
    module, expected = CASES[key]
    state = {
        f"{module}.lokr_w1": torch.ones(2, 2),
        f"{module}.lokr_w2": torch.ones(4, 4),
        f"{module}.alpha": torch.tensor(1.0),
    }
    out = archs.exported(archs.ARCHS[key], state)
    assert f"{expected}.lokr_w1" in out and f"{expected}.lokr_w2" in out
    assert all(k.startswith(("diffusion_model.", "transformer.")) for k in out)
