"""A two-block Ideogram 4.6 small enough to build on a CPU, written as either checkpoint layout."""

from __future__ import annotations

from pathlib import Path
from typing import Any

#: head_dim 128 keeps the interleaved mRoPE's 60 indices inside the 64-entry frequency table.
TINY = {
    "emb_dim": 256,
    "num_layers": 2,
    "num_heads": 2,
    "intermediate_size": 64,
    "adanln_dim": 16,
    "in_channels": 128,
    "ref_in_channels": 512,
    "llm_features_dim": 13 * 8,
}


def tiny_model(seed: int = 0) -> Any:
    import torch

    from inline_core.models.ideogram46.vendor.modeling_ideogram4_6 import (
        Ideogram4_6Config,
        Ideogram4_6Transformer,
    )

    torch.manual_seed(seed)
    model = Ideogram4_6Transformer(Ideogram4_6Config(**TINY))
    with torch.no_grad():
        for param in model.parameters():
            param.normal_(0.0, 0.02)
    return model.eval()


def write_checkpoint(model: Any, path: Path, *, split: bool = False) -> Path:
    """The model as ComfyUI's fused file, or as diffusers' split q/k/v layout."""
    from safetensors.torch import save_file

    state = {k: v.contiguous() for k, v in model.state_dict().items() if "inv_freq" not in k}
    if split:
        for key in [k for k in state if k.endswith(".attention.qkv.weight")]:
            stem = key.removesuffix(".attention.qkv.weight")
            q, k, v = state.pop(key).chunk(3, dim=0)
            for name, part in (("to_q", q), ("to_k", k), ("to_v", v)):
                state[f"{stem}.attention.{name}.weight"] = part.contiguous()
            state[f"{stem}.attention.to_out.0.weight"] = state.pop(f"{stem}.attention.o.weight")
        state = {f"transformer.{k}": v for k, v in state.items()}
    save_file(state, str(path))
    return path


def inputs(cond_text: int = 3, grid: tuple[int, int] = (2, 2), refs: int = 0) -> dict[str, Any]:
    """A packed single-sample call: text, optional reference tokens, then image tokens."""
    import torch

    from inline_core.models.ideogram46 import packing

    ref = torch.randn(refs * 4, TINY["ref_in_channels"]) if refs else None
    packed = packing.pack(
        [torch.zeros(cond_text, dtype=torch.long)],
        [(ref, [(2, 2)] * refs)],
        grid[0],
        grid[1],
        TINY["ref_in_channels"],
        "cpu",
    )
    total = packed.cond_len + packed.num_image_tokens
    torch.manual_seed(1)
    return {
        "llm_features": torch.randn(1, total, TINY["llm_features_dim"]),
        "x": torch.randn(1, total, TINY["in_channels"]),
        "t": torch.tensor([0.4]),
        **packed.model_inputs(),
    }
