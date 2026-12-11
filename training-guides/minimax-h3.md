# Train a MiniMax H3 LoRA locally

[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) is MiniMax's video model. It trains on still images (look, style, character) or short clips (motion too). Sound is never learned.

## What you need

512px, 4-bit base (always; H3 has no full-precision training):

| GPU                 | Peak VRAM | Seconds per step | Caption pass, 26 images |
| ------------------- | --------- | ---------------- | ----------------------- |
| L40S (48GB)         | 20.6GB    | 0.63             | 1 min                   |
| L4 (24GB)           | 20.55GB   | 1.81             | 1 min                   |
| T4 (16GB, 64GB RAM) | 12.7GB    | 16.2             | 19 min                  |

Expect about 7 minutes of startup before step 1. A 1,500-step run at 512px is about 16 minutes on an L40S. On a 16GB card the text conditioner runs on the CPU, so it needs 64GB of system RAM; a 16GB card with 16GB of RAM is refused. The download is about 139GB.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-minimax-h3).

## Files

```
core/models/
  diffusion_models/  minimax_h3_fl2va_bf16.safetensors
```

From [Comfy-Org/MiniMax-H3](https://huggingface.co/Comfy-Org/MiniMax-H3), plus the text encoder and VAEs the missing-models popup lists. It has to be the bf16 file: the pruned, fp8 and int8 builds generate but cannot train. The LoRA works on all four H3 nodes.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in clips or stills.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to MiniMax H3, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. It works on all four H3 nodes; put the trigger word first in the prompt.

## Settings

| Setting        | Value                                                           |
| -------------- | --------------------------------------------------------------- |
| Base           | MiniMax H3 FL2VA (required)                                     |
| Base precision | 4-bit (NF4), the only option                                    |
| Resolution     | 512                                                             |
| Rank / Alpha   | 16 / 16                                                         |
| Learning rate  | 1e-4                                                            |
| Steps          | 1,500 (about 16 minutes on an L40S, after about 7 of startup)   |
| Clip length    | Snaps down to 17n+5 frames at 24fps; the panel shows the result |
| Batch size     | 1                                                               |

## Licence

See [MiniMax H3's licence](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
