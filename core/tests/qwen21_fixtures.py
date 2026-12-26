"""A two-block Qwen-Image 2.1 small enough to build on a CPU, written in ComfyUI's layout."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

#: head_dim 128 keeps the release RoPE axes (16, 56, 56), which the loader does not read.
TINY: dict[str, Any] = {
    "num_layers": 2,
    "num_attention_heads": 2,
    "attention_head_dim": 128,
    "in_channels": 64,
    "out_channels": 64,
    "context_in_dim": 48,
    "mlp_ratio": 3,
}
HEADERS = Path(__file__).parent / "fixtures" / "qwen21_headers.json"
_BLOCK_LINEARS = ("attn.to_q", "attn.to_k", "attn.to_v", "attn.to_out.0", "img_mlp.gate_up",
                  "img_mlp.out")


def headers() -> dict[str, Any]:
    """Shapes and dtypes read from the released Comfy-Org files, block 0 kept of the DiT's 32."""
    return json.loads(HEADERS.read_text())


def tiny_model(seed: int = 0) -> Any:
    from inline_core.models.qwenimage21.vendor.transformer_qwenimage21 import (
        QwenImage21Transformer2DModel,
    )

    torch.manual_seed(seed)
    model: Any = QwenImage21Transformer2DModel(**TINY)
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.02)
    return model.eval()


def write_comfy(model: Any, path: Path, *, int8: bool) -> Path:
    """The model as ComfyUI ships it: SwiGLU gate and up fused, gate rows first."""
    from safetensors.torch import save_file

    from inline_core.models.comfy_int8 import Int8Spec
    from inline_core.models.int8_linear import quantize

    state = {k: v.detach().clone() for k, v in model.state_dict().items() if "freqs" not in k}
    out: dict[str, torch.Tensor] = {}
    for index in range(TINY["num_layers"]):
        stem = f"transformer_blocks.{index}"
        gate = state.pop(f"{stem}.img_mlp.gate_layer.weight")
        state[f"{stem}.img_mlp.gate_up.weight"] = torch.cat([gate, state.pop(
            f"{stem}.img_mlp.proj.weight")])
        if not int8:
            continue
        for name in _BLOCK_LINEARS:
            codes, scale = quantize(state.pop(f"{stem}.{name}.weight"), Int8Spec(256))
            out[f"{stem}.{name}.weight"] = codes
            out[f"{stem}.{name}.weight_scale"] = scale.float()
            out[f"{stem}.{name}.comfy_quant"] = _bytes(
                {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
            )
    for key, value in state.items():
        out[key] = value.to(torch.bfloat16) if value.is_floating_point() else value
    save_file({k: v.contiguous() for k, v in out.items()}, str(path))
    return path


def inputs(text: int = 5, grid: tuple[int, int] = (2, 4)) -> dict[str, Any]:
    """One text-to-image call; latent sides stay even, as the 32 px grid keeps them."""
    from inline_core.models.qwenimage21.pipeline import target_slots

    torch.manual_seed(1)
    height, width = grid
    return {
        "hidden_states": torch.randn(1, height * width, TINY["in_channels"]),
        "encoder_hidden_states": torch.randn(1, text, TINY["context_in_dim"]),
        "timestep": torch.tensor([0.4]),
        "img_shapes": [[(1, height, width)]],
        "img_mask": target_slots(torch.zeros(text, dtype=torch.bool), height * width),
        "return_dict": False,
    }


def run(model: Any, **overrides: Any) -> torch.Tensor:
    with torch.no_grad():
        return model(**{**inputs(), **overrides})[0]


def _bytes(payload: dict[str, Any]) -> torch.Tensor:
    return torch.tensor(list(json.dumps(payload).encode()), dtype=torch.uint8)
