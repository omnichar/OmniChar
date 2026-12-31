# Train a Krea 2 LoKr locally

[Krea 2](https://www.krea.ai/) is Krea's 12.9B image model. The LoKr trains on the undistilled RAW base and runs on the fast Turbo node, the same as the LoRA. This page covers the LoKr. The [Krea 2 LoRA guide](../krea-2.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Resolution | Base precision | Peak VRAM | Seconds per step |
| ---------- | -------------- | --------- | ---------------- |
| 1024px     | 4-bit (NF4)    | 29.3GB    | 9.56             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Pick a base

- **Krea 2 RAW** (recommended): undistilled, so there is nothing to drift. Train on `krea2_raw_bf16.safetensors`, then generate with the Krea 2 Turbo node.
- **Krea 2 Turbo + training adapter**, if you only hold Turbo: put [ostris/krea2_turbo_training_adapter](https://huggingface.co/ostris/krea2_turbo_training_adapter) in `models/loras/`.

Weights: [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2), the same files as the LoRA.

## Steps

1. Put the files in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../krea-2.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to Krea 2, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on the Krea 2 Turbo node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                | Value                                                                          |
| ---------------------- | ------------------------------------------------------------------------------ |
| Base                   | Krea 2 RAW (recommended)                                                       |
| Base precision         | 4-bit (NF4) under 32GB, else Auto                                              |
| Resolution             | 512, or 1024 on a larger card                                                  |
| Factor                 | 8                                                                              |
| Low-rank second factor | Off                                                                            |
| Learning rate          | 1e-4 on RAW, 5e-5 on Turbo + adapter                                           |
| Steps                  | 2,000 on RAW, 1,000 on Turbo + adapter. At 5e-5, RAW was still rising at 1,000 |
| Save every             | 250, with Keep a LoRA at every checkpoint on                                   |

Only the frozen base is quantized; the two factors train in fp32. The LoKr trains the same layers as the Krea 2 LoRA.

## Output

| Factor 8, full second factor               | Value                                        |
| ------------------------------------------ | -------------------------------------------- |
| File size                                  | 621 MB                                       |
| Kara likeness, 500 / 1,000 steps at 5e-5   | 0.36 / 0.45, still rising                    |
| Kara likeness, 1,000 / 2,000 steps at 1e-4 | 0.50 / 0.62, against 0.59 for a rank-16 LoRA |
| A rank 16 LoRA on the same set, 1e-4       | 0.56 / 0.59                                  |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 232 of 232. SwarmUI runs ComfyUI, so it loads it too. Forge: not tested.

## Licence

Read [Krea 2 licensing](https://www.krea.ai/krea-2-licensing) before commercial use.
