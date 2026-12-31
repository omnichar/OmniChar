# Train a FLUX.2 klein LoKr locally

[FLUX.2 klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) is Black Forest Labs' small FLUX.2 line, in 4B and 9B. You train on the undistilled Base build and generate with the fast distilled one. This page covers the LoKr. The [FLUX.2 klein LoRA guide](../flux-2.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Base                | Resolution | Peak VRAM | Seconds per step |
| ------------------- | ---------- | --------- | ---------------- |
| klein Base 9B, bf16 | 1024px     | 21.9GB    | 2.66             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  flux-2-klein-base-4b.safetensors   (or flux-2-klein-base-9b.safetensors)
  text_encoders/     qwen_3_4b.safetensors              (9B uses qwen_3_8b.safetensors)
  vae/               flux2-vae.safetensors
```

The same files as the LoRA. The Trainer refuses a distilled checkpoint. Train on Base, then generate with the distilled klein checkpoint.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../flux-2.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to FLUX.2 klein, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on a FLUX.2 klein node with the distilled checkpoint and put the trigger word first in the prompt.

## Settings

| Setting                | Value                                                 |
| ---------------------- | ----------------------------------------------------- |
| Base                   | FLUX.2 klein Base 4B, or Base 9B                      |
| Base precision         | Auto                                                  |
| Resolution             | 512 or 1024                                           |
| Factor                 | 8                                                     |
| Low-rank second factor | Off                                                   |
| Learning rate          | 5e-5                                                  |
| Steps                  | Starts at the LoRA default, 1,500. Recommended: 1,000 |
| Save every             | 250, with Keep a LoRA at every checkpoint on          |

The LoKr trains the same layers as the FLUX.2 klein LoRA.

## Output

| Factor 8, full second factor     | 4B           | 9B                               |
| -------------------------------- | ------------ | -------------------------------- |
| File size                        | Not measured | 448 MB                           |
| Kara likeness, 500 / 1,000 steps | Not measured | 0.68 / 0.72                      |
| Against a LoRA on the same set   | Not measured | LoRA 0.69 / 0.74 (rank 16, 1e-4) |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 123 of 123. SwarmUI runs ComfyUI, so it loads it too. diffusers 0.39 reads the keys; loading it there is not tested. Forge: not tested.

## Licence

klein 4B is Apache-2.0 and ungated. [klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) is gated and non-commercial.
