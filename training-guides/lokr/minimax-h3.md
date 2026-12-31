# Train a MiniMax H3 LoKr locally

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) is MiniMax's video model. A LoKr trains on still images (look, style, character) or short clips (motion too), the same as the LoRA. Sound is never learned. This page covers the LoKr. The [MiniMax H3 LoRA guide](../minimax-h3.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

512px, 4-bit base (always; H3 has no full-precision training):

| GPU  | Peak VRAM | Seconds per step |
| ---- | --------- | ---------------- |
| 48GB | 16.8GB    | 2.04             |
| 24GB | Measuring | Measuring        |
| 16GB | Measuring | Measuring        |

Measured on one 46GB L40S: 1-second clips at 512px, factor 8, a 30-step check run, so seconds a step are the training loop's median rather than the whole run. Stills and the 24GB and 16GB setups are not measured yet.

A 16GB card runs the text conditioner on the CPU and needs 64GB of system RAM, as for the LoRA.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  minimax_h3_fl2va_bf16.safetensors
```

From [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), plus the text encoder and VAEs the missing-models popup lists: the same files as the LoRA. It has to be the bf16 file: the pruned, fp8 and int8 builds generate but cannot train.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset of clips or stills in the Trainer's **Datasets** tab, as in the [LoRA guide](../minimax-h3.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to MiniMax H3, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on an H3 node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                | Value                                                           |
| ---------------------- | --------------------------------------------------------------- |
| Base                   | MiniMax H3 FL2VA (required)                                     |
| Base precision         | 4-bit (NF4), the only option                                    |
| Resolution             | 512                                                             |
| Factor                 | 8                                                               |
| Low-rank second factor | Off                                                             |
| Learning rate          | 5e-5                                                            |
| Steps                  | Starts at the LoRA default, 1,500. no LoKr-specific run yet     |
| Clip length            | Snaps down to 17n+5 frames at 24fps; the panel shows the result |

## What it trains

The same layers as the H3 LoRA, except attention q, k and v. H3 stores those three fused in one weight, and ComfyUI has no per-part mapping for a Kronecker adapter on them, so the LoKr leaves them out. The rest of each block trains.

## Output

| Factor 8, full second factor | Value     |
| ---------------------------- | --------- |
| File size                    | 878 MB    |
| Works on all four H3 nodes   | Measuring |

**Loads in:** Omnichar Studio (Load LoRA), ComfyUI (the stock LoRA loader patches all 157 layers) and SwarmUI, which runs ComfyUI. Forge: not tested.

## Licence

See [MiniMax H3's licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
