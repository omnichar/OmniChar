"""Full fine-tuning: the training loop on one GPU, then the export and the extracted LoRA."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import arch as archs
from . import full_vram
from .full_step import (
    DEFAULT_MAX_GRAD_NORM,
    DEFAULT_WARMUP,
    FusedStepper,
    has_checkpoint,
    load_checkpoint,
    save_checkpoint,
    select_trainable,
)

if TYPE_CHECKING:
    import torch


def provenance(manifest: dict[str, Any], arch: str) -> dict[str, str]:
    """What this model was fine-tuned from and how, as safetensors metadata (strings only)."""
    from . import models, trainer

    hp: dict[str, Any] = manifest.get("hyperparams") or {}
    return {
        "inline_arch": arch,
        "inline_base": models.base_name(manifest["modelsDir"], arch, manifest["baseMode"]),
        "inline_mode": full_vram.FULL,
        "inline_steps": str(hp.get("steps", "")),
        "inline_resolution": str(hp.get("resolution", "")),
        "inline_scope": str(hp.get("fullScope") or "blocks"),
        "inline_learning_rate": str(hp.get("learningRate", "")),
        **trainer._trigger(manifest),  # pyright: ignore[reportPrivateUsage]
        **trainer._licence(arch),  # pyright: ignore[reportPrivateUsage]
    }


def train(
    manifest: dict[str, Any],
    arch: archs.TrainingArch,
    data: list[dict[str, Any]],
    unconditional: dict[str, Any] | None,
    shift: float,
    device: torch.device,
    dtype: torch.dtype,
) -> str | None:
    """The full fine-tune loop; returns the exported model's path, or None on a resumable stop."""
    import signal

    import torch

    from ..device.policy import Quantization
    from . import models, protocol, trainer

    hp: dict[str, Any] = manifest["hyperparams"]
    steps = int(hp["steps"])
    save_every = max(1, int(hp.get("saveEvery", 250)))
    resolution = int(hp.get("resolution", 1024))
    accumulate = max(1, int(hp.get("batchSize", 1)))
    dropout = max(0.0, min(1.0, float(hp.get("captionDropout") or 0.0)))
    scope = str(hp.get("fullScope") or "blocks")
    ckpt_dir = Path(manifest["checkpointDir"])
    models_dir, base_mode = manifest["modelsDir"], manifest["baseMode"]

    offload = models.resolve_offload(
        str(hp.get("offload") or "auto"), Quantization.NONE, models_dir, arch.key, base_mode,
        resolution,
    )
    protocol.progress(0, steps, status="loading model (full precision)")
    transformer = models.load_transformer(
        models_dir, arch.key, base_mode, str(device), dtype, Quantization.NONE, resolution
    )
    print(trainer._vram_note("VRAM after the base loaded"), flush=True)  # pyright: ignore[reportPrivateUsage]
    named = select_trainable(transformer, arch.key, scope)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()
    elif hasattr(transformer, "set_gradient_checkpointing"):
        transformer.set_gradient_checkpointing(True)
    if getattr(transformer, "block_swap", None) is not None:
        raise RuntimeError("This card cannot hold the whole model, and a fine-tune cannot swap.")
    stepper = FusedStepper(
        named,
        float(hp["learningRate"]),
        warmup=int(hp.get("warmupSteps", DEFAULT_WARMUP)),
        max_grad_norm=float(hp.get("maxGradNorm", DEFAULT_MAX_GRAD_NORM)),
        # The stepper counts optimizer updates, one per `accumulate` loop steps.
        steps=-(-steps // accumulate),
        lr_schedule=str(hp.get("lrSchedule") or "constant"),
        cycles=max(1, int(hp.get("lrCycles") or 1)),
    )
    print(f"Training {sum(p.numel() for _, p in named) / 1e9:.2f}B weights ({scope})", flush=True)

    start = 0
    resume_from = manifest.get("resumeFrom")
    if resume_from and has_checkpoint(Path(resume_from)):
        start = load_checkpoint(Path(resume_from), stepper)

    stop = trainer._Stop()  # pyright: ignore[reportPrivateUsage]
    signal.signal(signal.SIGTERM, stop)
    transformer.train()
    protocol.progress(start, steps, status="training")
    step = start
    for step in range(start, steps):
        if stop.flagged:
            break
        source = data[step % len(data)]
        if dropout and random.random() < dropout:
            swap = source.get("uncond") or unconditional
            if swap is not None:
                source = {**source, **swap}
        item = trainer._to_device(source, device, dtype)  # pyright: ignore[reportPrivateUsage]
        clean = item["latent"]
        noise = torch.randn_like(clean)
        sigma = arch.sigma(device, shift)
        noisy = (1 - sigma) * clean + sigma * noise
        target = arch.target(clean, noise)
        done = step + 1
        stepper.stepping = done % accumulate == 0 or done == steps
        with trainer._activation_offload(offload):  # pyright: ignore[reportPrivateUsage]
            pred = arch.forward(transformer, noisy, arch.timestep(sigma), item)
            loss = torch.nn.functional.mse_loss(pred.float(), target.float())
        (loss / accumulate).backward()
        if stepper.stepping:
            stepper.advance()
        protocol.progress(
            done, steps, loss=float(loss.detach().item()), status="training",
            vram=trainer._peak_vram_gb(),  # pyright: ignore[reportPrivateUsage]
        )
        if done % save_every == 0 or done == steps:
            save_checkpoint(ckpt_dir, stepper, done)
            protocol.checkpoint(str(ckpt_dir))

    if stop.flagged:
        save_checkpoint(ckpt_dir, stepper, step)
        stepper.close()
        return None

    stepper.close()
    return finish(manifest, arch.key, transformer, device)


def finish(
    manifest: dict[str, Any], arch: str, transformer: torch.nn.Module, device: torch.device
) -> str:
    """Export the model in its base's layout, then cut the LoRA from it when one was asked for."""
    import gc

    import torch

    from . import export, extract, models, protocol

    hp: dict[str, Any] = manifest["hyperparams"]
    steps = int(hp["steps"])
    base_file = models.base_path(manifest["modelsDir"], arch, manifest["baseMode"])
    out = manifest["outputPath"]
    meta = provenance(manifest, arch)
    protocol.progress(steps, steps, status="writing the fine-tuned model")
    export.write_model(transformer.state_dict(), arch, base_file, out, meta)
    del transformer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    rank = int(hp.get("extractRank", extract.DEFAULT_RANK) or 0)
    lora_out = manifest.get("extractPath")
    if rank > 0 and lora_out:
        label = f"extracting a rank-{rank} LoRA"
        protocol.progress(steps, steps, status=label)
        # About ten updates: each status is a run-log line, and the log keeps only 200.
        def report(done: int, total: int) -> None:
            if done == total or done % max(1, total // 10) == 0:
                protocol.progress(steps, steps, status=f"{label} · {done}/{total} layers")

        extract.extract(
            arch, base_file, out, rank, str(lora_out),
            {**{k: v for k, v in meta.items() if k != "inline_mode"},
             "inline_mode": "extracted", "inline_extracted_from": Path(out).name},
            device=str(device),
            on_layer=report,
        )
    return out
