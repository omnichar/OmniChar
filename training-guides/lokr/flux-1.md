# Train a FLUX.1 dev LoKr locally

[FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) is Black Forest Labs' 12B image model. It is guidance-distilled, not step-distilled, so it trains directly with no adapter. This page covers the LoKr. The [FLUX.1 dev LoRA guide](../flux-1.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Resolution | Base precision | Peak VRAM | Seconds per step |
| ---------- | -------------- | --------- | ---------------- |
| 1024px     | bf16           | 27.3GB    | 2.85             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  flux1-dev.safetensors
  text_encoders/     t5xxl_fp16.safetensors
  text_encoders/     clip_l.safetensors
  vae/               ae.safetensors
```

The same files as the LoRA. The two text encoders are in [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders). The Trainer refuses schnell and the Fill, Canny and Depth builds.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../flux-1.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to FLUX.1 dev, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on a FLUX.1 dev node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                         | Value                                                                                    |
| ------------------------------- | ---------------------------------------------------------------------------------------- |
| Base                            | FLUX.1 dev (required)                                                                    |
| Base precision                  | Auto                                                                                     |
| Resolution                      | 512 or 1024                                                                              |
| Factor                          | 8                                                                                        |
| Low-rank second factor          | Off                                                                                      |
| Learning rate                   | 5e-5                                                                                     |
| Steps                           | Starts at the LoRA default, 1,500. Recommended: 500 to 1,000; 500 scored a little higher |
| Train at each image's own shape | On, as for the LoRA                                                                      |
| Save every                      | 250, with Keep a LoRA at every checkpoint on                                             |

The LoKr trains the same layers as the FLUX.1 LoRA.

## Output

| Factor 8, full second factor     | Value                            |
| -------------------------------- | -------------------------------- |
| File size                        | 539 MB                           |
| Kara likeness, 500 / 1,000 steps | 0.71 / 0.68                      |
| Against a LoRA on the same set   | LoRA 0.74 / 0.78 (rank 16, 1e-4) |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 421 of 421. SwarmUI runs ComfyUI, so it loads it too. Forge: not tested.

## Licence

FLUX.1 dev weights are non-commercial, and a LoKr trained on them inherits that. Accept the licence on the [model page](https://huggingface.co/black-forest-labs/FLUX.1-dev) first: the repo is gated.
