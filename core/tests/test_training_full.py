"""Full fine-tuning: the fused step, exact resume, refusals, the export round trip, extraction."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from inline_core.errors import ComponentError  # noqa: E402
from inline_core.models.checkpoint import CheckpointReader  # noqa: E402
from inline_core.models.ideogram46 import convert as ideogram_convert  # noqa: E402
from inline_core.models.krea2 import convert as krea_convert  # noqa: E402
from inline_core.models.moss import convert as moss_convert  # noqa: E402
from inline_core.studio import training_store as ts  # noqa: E402
from inline_core.studio.schema import apply_schema  # noqa: E402
from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import (  # noqa: E402
    export,
    extract,
    full_step,
    full_vram,
    models,
    trainer,
)

nn = torch.nn


# --- a tiny MOSS-shaped model and its base file ---------------------------------------------------


class _Norm(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(4))


class _Proj(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(4, 4, bias=False) for _ in range(4))


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = _Proj()
        self.q_norm = _Norm()


class _TinyMoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Block()])
        self.video_embedder = nn.Linear(4, 4, bias=False)

    def forward(self, x: Any) -> Any:
        h = self.video_embedder(x.to(self.video_embedder.weight.dtype))
        p = self.layers[0].proj
        return p.o(p.q(h) * self.layers[0].q_norm.weight + p.k(h) + p.v(h))


def _write_base(path: Path, dtype: Any = None) -> Path:
    gen = torch.Generator().manual_seed(7)
    tensors = {
        "layers.0.proj.qkv.weight": torch.randn(12, 4, generator=gen),
        "layers.0.proj.o.weight": torch.randn(4, 4, generator=gen),
        "layers.0.q_norm.weight": torch.ones(4),
        "video_embedder.weight": torch.randn(4, 4, generator=gen),
        "rope.bands": torch.arange(3, dtype=torch.float32),
    }
    want = dtype or torch.bfloat16
    safetensors_torch.save_file({k: v.to(want) for k, v in tensors.items()}, str(path))
    return path


def _load_tiny(base: Path) -> _TinyMoss:
    model = _TinyMoss().to(torch.bfloat16)
    with CheckpointReader(base) as reader:
        sources = moss_convert.model_sources(reader.keys())
        for name, param in model.named_parameters():
            param.data = export.model_tensor(reader, sources[name]).to(torch.bfloat16)
    return model


def _tiny_arch() -> archs.TrainingArch:
    return archs.TrainingArch(
        key=archs.MOSS_IMAGE,
        target_modules=["proj.q", "proj.k", "proj.v", "proj.o"],
        sigma=lambda device, shift: torch.rand((), device=device),
        timestep=lambda sigma: sigma,
        target=lambda clean, noise: noise - clean,
        forward=lambda transformer, noisy, timestep, item: transformer(noisy),
        export_prefix=archs.ARCHS[archs.MOSS_IMAGE].export_prefix,
    )


@pytest.fixture
def rig(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Patch the trainer's heavy edges so a real ``trainer.train`` runs the full path on the CPU."""
    base = _write_base(tmp_path / "moss_image_sft_bf16.safetensors")
    gen = torch.Generator().manual_seed(3)
    data = [{"latent": torch.randn(2, 4, generator=gen)} for _ in range(3)]
    monkeypatch.setattr(archs, "get", lambda key: _tiny_arch())
    monkeypatch.setattr(trainer.cache, "build", lambda *a, **k: (data, None, 0.0))
    monkeypatch.setattr(models, "check_base_mappable", lambda *a: None)
    monkeypatch.setattr(models, "compute_dtype", lambda: torch.bfloat16)
    monkeypatch.setattr(models, "base_path", lambda *a: str(base))
    monkeypatch.setattr(models, "base_name", lambda *a: base.name)
    # Real loads land on the trainer's device, so the stub does too, or a GPU box splits the model.
    monkeypatch.setattr(models, "load_transformer", lambda *a, **k: _load_tiny(base).to(a[3]))
    monkeypatch.setattr(full_vram, "VRAM_PROBE", lambda: 80.0)
    return base


def _manifest(root: Path, steps: int, ckpt: Path, resume: Path | None = None) -> dict[str, Any]:
    return {
        "arch": archs.MOSS_IMAGE,
        "baseMode": "sft_bf16",
        "modelsDir": str(root),
        "datasetDir": str(root),
        "checkpointDir": str(ckpt),
        "resumeFrom": str(resume) if resume else None,
        "outputPath": str(root / f"out-{ckpt.name}-{steps}.safetensors"),
        "extractPath": str(root / f"lora-{ckpt.name}-{steps}.safetensors"),
        "gpuIds": [],
        "hyperparams": {
            "trainingType": "full", "steps": steps, "learningRate": 1e-2, "saveEvery": 2,
            "warmupSteps": 2, "maxGradNorm": 1.0, "fullScope": "blocks", "extractRank": 2,
            "resolution": 256,
        },
    }


# --- the step itself ------------------------------------------------------------------------------


def test_stochastic_rounding_keeps_exact_values_and_averages_to_the_input() -> None:
    exact = torch.zeros(4, dtype=torch.bfloat16)
    full_step.stochastic_round_(exact, torch.tensor([1.0, -2.0, 0.5, 0.0]))
    assert exact.float().tolist() == [1.0, -2.0, 0.5, 0.0]

    value = torch.full((20000,), 1.0 + 2**-10)  # between two bf16 neighbours, 1/8 of the way up
    target = torch.empty(20000, dtype=torch.bfloat16)
    torch.manual_seed(0)
    full_step.stochastic_round_(target, value)
    assert set(target.float().unique().tolist()) == {1.0, 1.0078125}
    assert target.float().mean().item() == pytest.approx(1.0 + 2**-10, abs=2e-4)


def test_the_blocks_scope_trains_block_linears_and_freezes_the_rest(tmp_path: Path) -> None:
    model = _load_tiny(_write_base(tmp_path / "base.safetensors"))
    named = dict(full_step.select_trainable(model, archs.MOSS_IMAGE, "blocks"))
    assert set(named) == {f"layers.0.proj.{p}.weight" for p in "qkvo"}
    assert not model.video_embedder.weight.requires_grad
    assert not model.layers[0].q_norm.weight.requires_grad
    everything = dict(full_step.select_trainable(model, archs.MOSS_IMAGE, "all"))
    assert "video_embedder.weight" in everything and "layers.0.q_norm.weight" in everything


def test_a_fused_step_moves_the_weights_and_frees_each_grad(tmp_path: Path) -> None:
    model = _load_tiny(_write_base(tmp_path / "base.safetensors"))
    named = full_step.select_trainable(model, archs.MOSS_IMAGE, "blocks")
    before = {n: p.detach().clone() for n, p in named}
    stepper = full_step.FusedStepper(named, lr=1e-2, warmup=0)
    model(torch.randn(2, 4)).float().pow(2).mean().backward()
    assert all(p.grad is None for _, p in named)
    assert all(p.dtype == torch.bfloat16 for _, p in named)
    assert any(not torch.equal(before[n], p) for n, p in named)
    stepper.close()


def test_no_step_between_accumulation_boundaries(tmp_path: Path) -> None:
    model = _load_tiny(_write_base(tmp_path / "base.safetensors"))
    named = full_step.select_trainable(model, archs.MOSS_IMAGE, "blocks")
    before = {n: p.detach().clone() for n, p in named}
    stepper = full_step.FusedStepper(named, lr=1e-2, warmup=0)
    stepper.stepping = False
    model(torch.randn(2, 4)).float().pow(2).mean().backward()
    assert all(torch.equal(before[n], p) for n, p in named)
    assert all(p.grad is not None for _, p in named)
    stepper.close()


def test_warmup_ramps_to_the_rate() -> None:
    assert full_step.warmup_lr(1e-5, 0, 100) == pytest.approx(1e-7)
    assert full_step.warmup_lr(1e-5, 99, 100) == pytest.approx(1e-5)
    assert full_step.warmup_lr(1e-5, 500, 100) == pytest.approx(1e-5)
    assert full_step.warmup_lr(1e-5, 0, 0) == pytest.approx(1e-5)


# --- the whole run, end to end on the CPU ---------------------------------------------------------


def test_a_resumed_run_matches_an_uninterrupted_one_bit_for_bit(rig: Path, tmp_path: Path) -> None:
    torch.manual_seed(0)
    straight = trainer.train(_manifest(tmp_path, 4, tmp_path / "a"))

    torch.manual_seed(0)
    trainer.train(_manifest(tmp_path, 2, tmp_path / "b"))
    resumed = trainer.train(_manifest(tmp_path, 4, tmp_path / "b", resume=tmp_path / "b"))

    assert straight is not None and resumed is not None
    a = safetensors_torch.load_file(straight)
    b = safetensors_torch.load_file(resumed)
    assert a.keys() == b.keys()
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.loads((tmp_path / "b" / "step.json").read_text())["step"] == 4
    assert json.loads((tmp_path / "b" / "previous" / "step.json").read_text())["step"] == 2


def test_the_export_is_the_base_layout_with_trained_weights(rig: Path, tmp_path: Path) -> None:
    torch.manual_seed(0)
    out = trainer.train(_manifest(tmp_path, 2, tmp_path / "c"))
    assert out is not None
    base = safetensors_torch.load_file(str(rig))
    tuned = safetensors_torch.load_file(out)
    assert tuned.keys() == base.keys()
    assert {k: v.shape for k, v in tuned.items()} == {k: v.shape for k, v in base.items()}
    assert torch.equal(tuned["rope.bands"], base["rope.bands"])
    assert torch.equal(tuned["video_embedder.weight"], base["video_embedder.weight"])
    assert not torch.equal(tuned["layers.0.proj.qkv.weight"], base["layers.0.proj.qkv.weight"])
    meta = CheckpointReader(out).metadata
    assert meta["inline_mode"] == "full" and meta["inline_arch"] == archs.MOSS_IMAGE

    lora = Path(_manifest(tmp_path, 2, tmp_path / "c")["extractPath"])
    keys = safetensors_torch.load_file(str(lora)).keys()
    assert "diffusion_model.layers.0.proj.q.lora_A.weight" in keys
    assert "diffusion_model.layers.0.proj.o.lora_B.weight" in keys
    assert CheckpointReader(lora).metadata["inline_mode"] == "extracted"


# --- refusals -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("arch", "base_mode", "gpus", "scope", "match"),
    [
        ("z-image", "turbo_adapter", [], "blocks", "LoRAs only"),
        (archs.MOSS_IMAGE, "sft_bf16", [0, 1], "blocks", "one GPU"),
        (archs.KREA2, "turbo_adapter", [], "blocks", "RAW"),
        (archs.IDEOGRAM46, "bf16", [], "attention", "scope"),
    ],
)
def test_requests_a_fine_tune_cannot_honour_are_refused(
    arch: str, base_mode: str, gpus: list[int], scope: str, match: str
) -> None:
    with pytest.raises(RuntimeError, match=match):
        full_vram.check_request(arch, base_mode, gpus, scope)


def test_a_quantized_base_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _write_base(tmp_path / "int8.safetensors", dtype=torch.int8)
    monkeypatch.setattr(models, "base_path", lambda *a: str(base))
    monkeypatch.setattr(full_vram, "VRAM_PROBE", lambda: 80.0)
    with pytest.raises(RuntimeError, match="quantized build"):
        full_vram.check(archs.MOSS_IMAGE, str(tmp_path), "sft", [], "blocks")


@pytest.mark.parametrize(("vram", "match"), [(16.0, "needs 24GB"), (None, "NVIDIA GPU")])
def test_a_card_below_the_minimum_is_refused(
    vram: float | None, match: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base = _write_base(tmp_path / "base.safetensors")
    monkeypatch.setattr(models, "base_path", lambda *a: str(base))
    monkeypatch.setattr(full_vram, "VRAM_PROBE", lambda: vram)
    with pytest.raises(RuntimeError, match=match):
        full_vram.check(archs.MOSS_IMAGE, str(tmp_path), "sft_bf16", [], "blocks")


def test_the_gate_is_on_unless_a_test_replaces_the_probe() -> None:
    assert full_vram.VRAM_PROBE is None


def test_a_checkpoint_for_other_weights_is_refused(tmp_path: Path) -> None:
    model = _load_tiny(_write_base(tmp_path / "base.safetensors"))
    blocks = full_step.select_trainable(model, archs.MOSS_IMAGE, "blocks")
    stepper = full_step.FusedStepper(blocks, 1e-3)
    full_step.save_checkpoint(tmp_path / "ck", stepper, 2)
    stepper.close()
    other = _load_tiny(_write_base(tmp_path / "base2.safetensors"))
    wider = full_step.FusedStepper(full_step.select_trainable(other, archs.MOSS_IMAGE, "all"), 1e-3)
    with pytest.raises(RuntimeError, match="other weights"):
        full_step.load_checkpoint(tmp_path / "ck", wider)
    wider.close()


# --- convert(inverse(x)) == x, per arch -----------------------------------------------------------


def _round_trip(plan: Any, sources: Any, ckpt: dict[str, Any]) -> dict[str, Any]:
    """Load ``ckpt`` the way the loader does, then write it back through the export plan."""
    model = {name: _assemble(ckpt, src) for name, src in sources.items()}
    shapes = {k: list(v.shape) for k, v in ckpt.items()}
    return {key: export.checkpoint_tensor(key, e, model, shapes) for key, e in plan.items()}


def _assemble(ckpt: dict[str, Any], src: Any) -> Any:
    whole = torch.cat([ckpt[k] for k in src.keys], dim=0)
    step = whole.shape[0] // src.parts
    return whole[src.part * step : (src.part + 1) * step]


def test_moss_round_trips_its_fused_qkv() -> None:
    ckpt = {
        "layers.0.proj.qkv.weight": torch.randn(12, 4),
        "layers.0.proj.o.weight": torch.randn(4, 4),
        "rope.bands": torch.randn(3),
        "layers.0.comfy_attention.config": torch.zeros(1),
    }
    keys = list(ckpt)
    plan = moss_convert.export_plan(keys)
    assert "rope.bands" not in plan and "layers.0.comfy_attention.config" not in plan
    back = _round_trip(plan, moss_convert.model_sources(keys), ckpt)
    assert all(torch.equal(back[k], ckpt[k]) for k in plan)


@pytest.mark.parametrize("split", [True, False])
def test_ideogram_round_trips_split_and_fused_attention(split: bool) -> None:
    ckpt: dict[str, Any] = {
        "layers.0.feed_forward.w1.weight": torch.randn(8, 4),
        "rotary_emb.inv_freq": torch.randn(2),
    }
    if split:
        # Uneven rows, so the split back must read the base's shapes rather than cut in thirds.
        ckpt |= {
            "layers.0.attention.to_q.weight": torch.randn(4, 4),
            "layers.0.attention.to_k.weight": torch.randn(2, 4),
            "layers.0.attention.to_v.weight": torch.randn(2, 4),
            "layers.0.attention.to_out.0.weight": torch.randn(4, 4),
        }
    else:
        ckpt |= {
            "layers.0.attention.qkv.weight": torch.randn(12, 4),
            "layers.0.attention.o.weight": torch.randn(4, 4),
        }
    keys = list(ckpt)
    sources = ideogram_convert.model_sources(keys)
    assert "layers.0.attention.qkv.weight" in sources and "layers.0.attention.o.weight" in sources
    plan = ideogram_convert.export_plan(keys)
    assert "rotary_emb.inv_freq" not in plan
    back = _round_trip(plan, sources, ckpt)
    assert set(back) == set(ckpt) - {"rotary_emb.inv_freq"}
    assert all(torch.equal(back[k], ckpt[k]) for k in back)


def test_krea_round_trips_its_renames_and_flat_modulation() -> None:
    ckpt = {
        "blocks.0.attn.wq.weight": torch.randn(4, 4),
        "blocks.0.mlp.down.weight": torch.randn(4, 8),
        "blocks.0.prenorm.scale": torch.randn(4),
        "blocks.0.mod.lin": torch.randn(24),
        "last.modulation.lin": torch.randn(8),
        "txtmlp.0.scale": torch.randn(4),
    }
    keys = list(ckpt)
    sources = krea_convert.model_sources(keys)
    assert "transformer_blocks.0.attn.to_q.weight" in sources
    assert "transformer_blocks.0.scale_shift_table" in sources
    model = {name: _assemble(ckpt, src) for name, src in sources.items()}
    # The diffusers model holds the modulation 2-D; the export must flatten it back.
    model["transformer_blocks.0.scale_shift_table"] = model[
        "transformer_blocks.0.scale_shift_table"
    ].reshape(6, 4)
    shapes = {k: list(v.shape) for k, v in ckpt.items()}
    plan = krea_convert.export_plan(keys)
    back = {key: export.checkpoint_tensor(key, e, model, shapes) for key, e in plan.items()}
    assert set(back) == set(ckpt)
    assert all(torch.equal(back[k], ckpt[k]) for k in ckpt)


def test_an_export_missing_a_trained_tensor_is_refused() -> None:
    plan = moss_convert.export_plan(["layers.0.proj.o.weight"])
    with pytest.raises(ComponentError, match="no layers.0.proj.o.weight"):
        export.checkpoint_tensor(
            "layers.0.proj.o.weight", plan["layers.0.proj.o.weight"], {}, {"x": [4, 4]}
        )


# --- LoRA extraction ------------------------------------------------------------------------------


def test_extraction_reproduces_a_low_rank_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archs, "get", lambda key: _tiny_arch())
    base = _write_base(tmp_path / "base.safetensors", dtype=torch.float32)
    tensors = safetensors_torch.load_file(str(base))
    gen = torch.Generator().manual_seed(1)
    delta = torch.randn(4, 2, generator=gen) @ torch.randn(2, 4, generator=gen)
    tensors["layers.0.proj.qkv.weight"][4:8] += delta  # the k rows only
    tuned = tmp_path / "tuned.safetensors"
    safetensors_torch.save_file(tensors, str(tuned))

    out = tmp_path / "lora.safetensors"
    layers = extract.extract(archs.MOSS_IMAGE, str(base), str(tuned), 2, str(out), {})
    assert layers == 1
    lora = safetensors_torch.load_file(str(out))
    stem = "diffusion_model.layers.0.proj.k"
    up = lora[f"{stem}.lora_B.weight"].float()
    down = lora[f"{stem}.lora_A.weight"].float()
    assert torch.allclose(up @ down, delta, atol=0.05 * delta.abs().max().item())
    assert lora[f"{stem}.alpha"].item() == 2.0


def test_randomized_low_rank_is_as_close_as_the_exact_svd() -> None:
    gen = torch.Generator().manual_seed(3)
    # A few strong directions over a long tail, on a layer big enough to take the randomized path.
    strong = torch.randn(384, 12, generator=gen) @ torch.randn(12, 768, generator=gen)
    delta = strong + 0.05 * torch.randn(384, 768, generator=gen)
    down, up = extract.low_rank(delta, 12)
    assert down.shape == (12, 768) and up.shape == (384, 12)
    u, s, vh = torch.linalg.svd(delta, full_matrices=False)
    exact = (u[:, :12] * s[:12]) @ vh[:12]
    ours = torch.linalg.norm(delta - up @ down)
    best = torch.linalg.norm(delta - exact)
    assert ours <= best * 1.01


def test_extraction_reports_each_layer_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archs, "get", lambda key: _tiny_arch())
    base = _write_base(tmp_path / "base.safetensors", dtype=torch.float32)
    tensors = safetensors_torch.load_file(str(base))
    tensors["layers.0.proj.qkv.weight"][4:8] += 1.0
    tuned = tmp_path / "tuned.safetensors"
    safetensors_torch.save_file(tensors, str(tuned))
    seen: list[tuple[int, int]] = []
    extract.extract(
        archs.MOSS_IMAGE, str(base), str(tuned), 2, str(tmp_path / "l.safetensors"), {},
        on_layer=lambda done, total: seen.append((done, total)),
    )
    assert seen and seen[-1][0] == seen[-1][1]
    assert [d for d, _ in seen] == list(range(1, len(seen) + 1))


def test_extraction_refuses_an_unchanged_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(archs, "get", lambda key: _tiny_arch())
    base = _write_base(tmp_path / "base.safetensors")
    with pytest.raises(ComponentError, match="does not differ"):
        extract.extract(archs.MOSS_IMAGE, str(base), str(base), 4, str(tmp_path / "x"), {})


# --- run defaults and the run row -----------------------------------------------------------------


def test_a_full_run_starts_from_the_fine_tune_defaults() -> None:
    merged = ts.merged_hyperparams({"trainingType": "full"})
    assert merged["learningRate"] == 1e-5 and merged["steps"] == 2000
    assert merged["fullScope"] == "blocks" and merged["extractRank"] == 64
    assert merged["warmupSteps"] == 100 and merged["maxGradNorm"] == 1.0
    assert ts.merged_hyperparams({"trainingType": "full", "steps": 500})["steps"] == 500
    lora = ts.merged_hyperparams({})
    assert lora["trainingType"] == "lora" and lora["learningRate"] == 1e-4


def test_ideogram_fine_tunes_at_its_own_rate_unless_one_is_sent() -> None:
    full = {"trainingType": "full", "arch": "ideogram-4.6"}
    assert ts.merged_hyperparams(full)["learningRate"] == 2e-6
    assert ts.merged_hyperparams({**full, "learningRate": 5e-6})["learningRate"] == 5e-6
    assert ts.merged_hyperparams({"trainingType": "full", "arch": "krea2"})["learningRate"] == 1e-5


def test_a_run_row_records_the_model_it_wrote() -> None:
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    apply_schema(conn)
    conn.execute("INSERT INTO project (id, name, created_at, updated_at) VALUES ('p', 'P', 0, 0)")
    dataset = ts.create_dataset(conn, "set", "tok")
    run = ts.create_run(conn, dataset["id"], "ft", {"trainingType": "full", "arch": "moss-image"})
    assert run["outputModelPath"] is None
    done = ts.update_run(conn, run["id"], {"outputModelPath": "diffusion_models/ft.safetensors"})
    assert done["outputModelPath"] == "diffusion_models/ft.safetensors"
    assert done["hyperparams"]["learningRate"] == 1e-5


# --- the graph nodes ------------------------------------------------------------------------------


class _DoneService:
    def __init__(self, lora: str | None) -> None:
        self.started: list[dict[str, Any]] = []
        self._lora = lora

    def start(self, dataset_id: str, hyperparams: dict[str, Any]) -> dict[str, Any]:
        self.started.append(hyperparams)
        return {"id": "run-1"}

    def status(self, run_id: str) -> dict[str, Any]:
        return {
            "status": "done", "hyperparams": {"arch": archs.MOSS_IMAGE},
            "outputModelPath": "diffusion_models/ft.safetensors", "outputLoraPath": self._lora,
        }


@pytest.mark.parametrize("lora", ["loras/ft-extracted-r64.safetensors", None])
def test_fine_tune_model_hands_on_the_model_and_its_lora(lora: str | None) -> None:
    from inline_core.config import models_dir
    from inline_core.graph.loader_runners import ComponentRef
    from inline_core.graph.schema import Node
    from inline_core.models.training.full_runner import TrainFullRunner
    from inline_core.models.training.runner import Dataset, TrainingBridge
    from inline_core.runtime.context import CancelToken, ExecutionContext
    from inline_core.runtime.progress import CollectingEmitter

    service = _DoneService(lora)
    ctx = ExecutionContext(
        run_id="r", policy=object(), emitter=CollectingEmitter(), cancel=CancelToken()
    )
    node = Node(id="n", type="train/full", params={"hyperparams": {"trainingType": "lora"}})
    result = TrainFullRunner(TrainingBridge(service)).run(
        node, {"dataset": [Dataset(id="d", name="set")]}, ctx
    )
    assert service.started[0]["trainingType"] == "full"
    model = result.outputs["model"]
    assert isinstance(model, ComponentRef) and model.kind == "diffusion"
    assert model.file == str(models_dir() / "diffusion_models/ft.safetensors")
    assert len(result.outputs["lora"]) == (1 if lora else 0)


@pytest.mark.parametrize(
    "name", ["", "../base.safetensors", "/etc/passwd", "..", "a/b.safetensors"]
)
def test_extract_lora_only_looks_up_a_base_by_bare_file_name(name: str) -> None:
    from inline_core.models.training import extract_node

    with pytest.raises(ComponentError):
        extract_node._base_for(name)


def test_extract_lora_refuses_a_file_that_is_not_a_fine_tune(tmp_path: Path) -> None:
    from inline_core.models.training import extract_node

    with pytest.raises(ComponentError, match="Fine-tune Model"):
        extract_node.extract_from(str(_write_base(tmp_path / "b.safetensors")), 8, "x", "cpu")
