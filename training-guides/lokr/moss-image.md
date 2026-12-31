# Train a MOSS-Image LoKr locally

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) is OpenMOSS's image model. The int8 build trains as it is, for a LoKr as for a LoRA. This page covers the LoKr. The [MOSS-Image LoRA guide](../moss-image.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Base                   | Resolution | Peak VRAM | Seconds per step |
| ---------------------- | ---------- | --------- | ---------------- |
| int8 ConvRot (default) | 1024px     | 11.2GB    | 2.49             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

It needs an Ampere or newer GPU (bf16 is required; a T4 is refused), as the LoRA does.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  moss_image_sft_int8_convrot.safetensors
  text_encoders/     qwen3.5_9b_int8_convrot.safetensors
  vae/               flux2-vae_small.safetensors
```

From [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image), the same files as the LoRA. NF4 is refused; int8 ConvRot is the small option.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../moss-image.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to MOSS-Image, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on a MOSS-Image node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                | Value                                                 |
| ---------------------- | ----------------------------------------------------- |
| Base                   | MOSS-Image SFT, int8 (recommended)                    |
| Resolution             | 1024                                                  |
| Factor                 | 8                                                     |
| Low-rank second factor | Off                                                   |
| Learning rate          | 5e-5                                                  |
| Steps                  | Starts at the LoRA default, 1,500. Recommended: 1,000 |
| Caption dropout        | 0.05                                                  |
| Save every             | 250, with Keep a LoRA at every checkpoint on          |

The LoKr trains the same layers as the MOSS-Image LoRA.

## Output

| Factor 8, full second factor     | Value                            |
| -------------------------------- | -------------------------------- |
| File size                        | 297 MB                           |
| Kara likeness, 500 / 1,000 steps | 0.68 / 0.71                      |
| Against a LoRA on the same set   | LoRA 0.64 / 0.65 (rank 16, 1e-4) |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 252 of 252. SwarmUI runs ComfyUI, so it loads it too. Forge: not tested.

## Train every weight instead

A full fine-tune of MOSS-Image writes a new base model rather than an adapter: [Fine-tune MOSS-Image](../finetuning/moss-image.md).
