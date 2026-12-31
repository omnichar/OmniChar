"""LoKr: factorisation, the factored forward, export scale, and loading back through the fuser."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")

from inline_core.errors import ComponentError  # noqa: E402
from inline_core.graph.loader_runners import LoraRef  # noqa: E402
from inline_core.models import kron, lora, lora_live  # noqa: E402
from inline_core.models.minimaxh3 import lora_keys as h3_keys  # noqa: E402
from inline_core.models.qwenimage21 import lora_keys as qwen_keys  # noqa: E402
from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import lokr  # noqa: E402


@pytest.mark.parametrize(
    ("dimension", "factor", "expected"),
    [
        (1024, 8, (8, 128)),
        (4096, -1, (64, 64)),
        (3072, 8, (8, 384)),
        (3072, 16, (16, 192)),
        (3072, -1, (48, 64)),
        (12, 8, (3, 4)),
        (7, 8, (1, 7)),
    ],
)
def test_factorize(dimension: int, factor: int, expected: tuple[int, int]) -> None:
    small, large = kron.factorize(dimension, factor)
    assert (small, large) == expected and small * large == dimension


def test_factored_apply_matches_the_dense_product() -> None:
    w1, w2 = torch.randn(4, 3), torch.randn(5, 6)
    x = torch.randn(2, 7, 18)
    dense = x @ torch.kron(w1, w2).T
    assert torch.allclose(kron.apply(x, w1, w2), dense, atol=1e-5)


def test_row_slices_and_parts_reassemble() -> None:
    w1, w2 = torch.randn(6, 2), torch.randn(3, 4)
    full = torch.kron(w1, w2)
    assert torch.equal(kron.rows(w1, w2, 4, 11), full[4:11])
    parts = kron.row_parts(w1, w2, 3, "t")
    assert torch.equal(torch.cat([torch.kron(a, b) for a, b in parts]), full)
    swapped = torch.kron(kron.swap_halves(w1, "t"), w2)
    assert torch.equal(swapped, torch.cat([full[9:], full[:9]]))


def _model() -> Any:
    return torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.GELU(), torch.nn.Linear(32, 16)
    )


@pytest.mark.parametrize("rank", [0, 2])
def test_a_fresh_lokr_changes_nothing_and_trains(rank: int) -> None:
    model = _model()
    x = torch.randn(3, 16)
    before = model(x)
    wrapped = lokr.inject(model, ["0", "2"], {"lokrFactor": 4, "lokrRank": rank})
    assert wrapped == ["0", "2"]
    assert torch.allclose(model(x), before)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(".lokr_w" in n for n in trainable)
    assert all(p.dtype == torch.float32 for p in lokr.state_dict(model).values())
    model(x).sum().backward()
    assert all(p.grad is not None for p in lokr.state_dict(model).values())


def test_targets_match_like_peft() -> None:
    model = torch.nn.Module()
    model.attn = torch.nn.Module()
    model.attn.to_q = torch.nn.Linear(8, 8)
    model.attn.extra_to_q = torch.nn.Linear(8, 8)
    assert lokr.inject(model, ["attn.to_q"], {"lokrFactor": 2}) == ["attn.to_q"]


def test_settings_refuse_out_of_range() -> None:
    with pytest.raises(RuntimeError):
        lokr.settings({"lokrFactor": 1})
    with pytest.raises(RuntimeError):
        lokr.settings({"lokrFactor": 8, "lokrRank": 129})


def _trained(rank: int, alpha: float | None = None) -> Any:
    model = _model()
    hp: dict[str, Any] = {"lokrFactor": 4, "lokrRank": rank}
    if alpha is not None:
        hp["alpha"] = alpha
    lokr.inject(model, ["0", "2"], hp)
    with torch.no_grad():
        for p in lokr.state_dict(model).values():
            p.copy_(torch.randn_like(p) * 0.1)
    return model


@pytest.mark.parametrize(("rank", "alpha"), [(0, None), (2, 8.0)])
def test_export_loads_back_at_the_trained_strength(
    tmp_path: Path, rank: int, alpha: float | None
) -> None:
    from safetensors.torch import save_file

    model = _trained(rank, alpha)
    x = torch.randn(3, 16)
    want = model(x)
    path = tmp_path / "a.safetensors"
    save_file(archs.exported(archs.ARCHS[archs.Z_IMAGE], lokr.export_state(model)), str(path))

    plain = _model()
    plain.load_state_dict({k.replace(".base_layer", ""): v for k, v in model.state_dict().items()
                           if ".lokr_" not in k})
    lora.fuse_loras(plain, (LoraRef(str(path), 1.0),))
    assert torch.allclose(plain(x), want, atol=1e-4)


def test_comfyui_scale_of_the_export_is_one() -> None:
    model = _trained(2, 8.0)
    state = lokr.export_state(model)
    for stem in ("0", "2"):
        tensors = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith(stem + ".")}
        # ComfyUI: alpha / w2_b.shape[0] when w2 is split, else 1.
        assert float(tensors["alpha"]) / tensors["lokr_w2_b"].shape[0] == 1.0


def test_live_attach_matches_the_fuse(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    model = _trained(0)
    x = torch.randn(3, 16)
    want = model(x)
    path = tmp_path / "a.safetensors"
    save_file(lokr.export_state(model), str(path))
    plain = _model()
    plain.load_state_dict({k.replace(".base_layer", ""): v for k, v in model.state_dict().items()
                           if ".lokr_" not in k})
    assert lora_live.attach(plain, (LoraRef(str(path), 1.0),)) == []
    assert torch.allclose(plain(x), want, atol=1e-4)
    lora_live.detach(plain)
    assert not torch.allclose(plain(x), want, atol=1e-4)


def test_checkpoint_round_trip() -> None:
    model = _trained(2, 4.0)
    state = {k: v.detach().clone() for k, v in lokr.state_dict(model).items()}
    other = _model()
    lokr.inject(other, ["0", "2"], {"lokrFactor": 4, "lokrRank": 2, "alpha": 4.0})
    lokr.load_state_dict(other, state)
    x = torch.randn(2, 16)
    other.load_state_dict(model.state_dict())
    assert torch.allclose(other(x), model(x))
    with pytest.raises(ValueError):
        lokr.load_state_dict(other, {})


def test_warm_start_from_an_export_unfolds_the_scale() -> None:
    model = _trained(2, 8.0)
    exported = archs.exported(archs.ARCHS[archs.Z_IMAGE], lokr.export_state(model))
    other = _model()
    lokr.inject(other, ["0", "2"], {"lokrFactor": 4, "lokrRank": 2, "alpha": 8.0})
    other.load_state_dict({k: v for k, v in model.state_dict().items() if ".lokr_" not in k},
                          strict=False)
    lokr.load_exported(other, exported, "transformer.")
    x = torch.randn(2, 16)
    assert torch.allclose(other(x), model(x), atol=1e-5)


def test_a_mismatched_lokr_is_refused(tmp_path: Path) -> None:
    from safetensors.torch import save_file

    path = tmp_path / "bad.safetensors"
    save_file({"0.lokr_w1": torch.ones(2, 2), "0.lokr_w2": torch.ones(3, 3)}, str(path))
    with pytest.raises(ComponentError):
        lora.fuse_loras(_model(), (LoraRef(str(path), 1.0),))


def test_an_oversized_lokr_is_refused() -> None:
    with pytest.raises(ComponentError):
        kron.compose({"lokr_w1": torch.empty(1 << 16, 2), "lokr_w2": torch.empty(1 << 16, 2)}, "x")


@pytest.mark.parametrize("role", ["lokr_t1", "lokr_t2", "dora_scale"])
def test_unsupported_lokr_parts_are_refused(role: str) -> None:
    with pytest.raises(ComponentError):
        kron.compose({"lokr_w1": torch.ones(1, 1), "lokr_w2": torch.ones(1, 1),
                      role: torch.ones(1)}, "x")


def test_integer_lokr_factors_are_refused() -> None:
    with pytest.raises(ComponentError):
        kron.compose({"lokr_w1": torch.ones(2, 2, dtype=torch.int32),
                      "lokr_w2": torch.ones(2, 2)}, "x")


def test_unset_settings_take_the_defaults() -> None:
    assert kron.settings({"lokrFactor": None, "lokrRank": None}) == (8, 0, 1.0)


def test_bf16_cast_leaves_the_frozen_base_alone() -> None:
    model = _model()
    lokr.inject(model, ["0"], {"lokrFactor": 4}, dtype=torch.bfloat16)
    wrapped = model.get_submodule("0")
    assert wrapped.weight.dtype == torch.float32
    assert all(p.dtype == torch.bfloat16 for p in wrapped.parameters(recurse=False))


def test_qwen_fused_gate_up_lokr_splits_exactly() -> None:
    w1, w2 = torch.randn(4, 2), torch.randn(3, 5)
    state = {"transformer_blocks.0.img_mlp.gate_up.lokr_w1": w1,
             "transformer_blocks.0.img_mlp.gate_up.lokr_w2": w2}
    out = qwen_keys.adapt(state)
    gate = torch.kron(out["transformer_blocks.0.img_mlp.gate_layer.lokr_w1"],
                      out["transformer_blocks.0.img_mlp.gate_layer.lokr_w2"])
    proj = torch.kron(out["transformer_blocks.0.img_mlp.proj.lokr_w1"],
                      out["transformer_blocks.0.img_mlp.proj.lokr_w2"])
    assert torch.allclose(torch.cat([gate, proj]), torch.kron(w1, w2))


def test_h3_lokr_round_trips_the_swapped_fc1() -> None:
    w1, w2 = torch.randn(4, 2), torch.randn(3, 5)
    ours = {"transformer_blocks.0.ff.net.0.proj.lokr_w1": w1,
            "transformer_blocks.0.ff.net.0.proj.lokr_w2": w2,
            "transformer_blocks.0.ff.net.0.proj.alpha": torch.tensor(1.0)}
    exported = h3_keys.export_reference(ours)
    assert "diffusion_model.blocks.0.mlp.fc1.lokr_w1" in exported
    back = h3_keys.import_reference(exported)
    delta = torch.kron(back["transformer_blocks.0.ff.net.0.proj.lokr_w1"],
                       back["transformer_blocks.0.ff.net.0.proj.lokr_w2"])
    assert torch.allclose(delta, torch.kron(w1, w2))


def test_h3_lokr_skips_qkv_and_refuses_one_there() -> None:
    targets = archs.lokr_target_modules(archs.ARCHS[archs.MINIMAX_H3], "full")
    assert not {"to_q", "to_k", "to_v"} & set(targets) and "to_out.0" in targets
    with pytest.raises(ComponentError):
        h3_keys.export_reference({"transformer_blocks.0.attn.to_q.lokr_w1": torch.ones(2, 2),
                                  "transformer_blocks.0.attn.to_q.lokr_w2": torch.ones(2, 2)})


def test_a_lokr_run_starts_from_the_lokr_rate() -> None:
    from inline_core.studio import training_store as ts

    merged = ts.merged_hyperparams({"trainingType": "lokr", "arch": "krea2"})
    assert merged["learningRate"] == 5e-5 and merged["lokrFactor"] == 8
    assert ts.merged_hyperparams({"trainingType": "lora"})["learningRate"] == 1e-4
    assert ts.merged_hyperparams({"trainingType": "lokr", "learningRate": 1e-4})[
        "learningRate"
    ] == 1e-4


def test_krea2_raw_lokr_defaults_to_1e4_for_2000_steps_and_turbo_keeps_the_shared_rate():
    from inline_core.studio import training_store as ts

    raw = ts.merged_hyperparams({"trainingType": "lokr", "arch": "krea2", "baseMode": "raw"})
    assert (raw["learningRate"], raw["steps"]) == (1e-4, 2000)
    turbo = ts.merged_hyperparams(
        {"trainingType": "lokr", "arch": "krea2", "baseMode": "turbo_adapter"}
    )
    assert turbo["learningRate"] == 5e-5 and turbo["steps"] == 1000
    lora = ts.merged_hyperparams({"trainingType": "lora", "arch": "krea2", "baseMode": "raw"})
    assert lora["learningRate"] == 1e-4 and lora["steps"] != 2000


@pytest.mark.parametrize("bad", [
    {"lokrFactor": "x"}, {"lokrRank": -1}, {"alpha": -2}, {"lokrFactor": 0}, {"lokrFactor": 8.5},
    {"lokrFactor": True}, {"lokrFactor": float("nan")}, {"lokrRank": 4.5}, {"alpha": "16"},
])
def test_settings_refuse_garbage(bad: dict[str, Any]) -> None:
    with pytest.raises(RuntimeError):
        kron.settings(bad)


def test_a_hostile_low_rank_pair_is_refused_before_it_multiplies() -> None:
    tensors = {"lokr_w1": torch.ones(1, 1), "lokr_w2_a": torch.empty(1 << 20, 1),
               "lokr_w2_b": torch.empty(1, 1 << 20)}
    with pytest.raises(ComponentError):
        kron.compose(tensors, "x")
