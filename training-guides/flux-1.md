# Train a FLUX.1 dev LoRA locally

[FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) is Black Forest Labs' 12B image model. It is guidance-distilled, not step-distilled, so it trains directly with no adapter.

## What you need

| Resolution | Base precision | Peak VRAM | Seconds per step (L40S) |
| ---------- | -------------- | --------- | ----------------------- |
| 512px      | 4-bit          | 10.4GB    | 0.82                    |
| 1024px     | 4-bit          | 11.6GB    | 2.23                    |
| 512px      | bf16           | 24.9GB    | 0.66                    |
| 1024px     | bf16           | 26.5GB    | 2.08                    |

A 12GB card trains it with the 4-bit base, for about 10 percent more time per step. Base precision on Auto picks it for you. A 500-step run at 512px takes about 6 minutes on an L40S.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-flux-1).

## Files

```
core/models/
  diffusion_models/  flux1-dev.safetensors
  text_encoders/     t5xxl_fp16.safetensors
  text_encoders/     clip_l.safetensors
  vae/               ae.safetensors
```

The two text encoders are in [comfyanonymous/flux_text_encoders](https://huggingface.co/comfyanonymous/flux_text_encoders). The Trainer refuses schnell and the Fill, Canny and Depth builds.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in 20 to 50 images.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to FLUX.1 dev, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. Add it to a FLUX.1 dev node and put the trigger word first in the prompt.

## Settings

| Setting                         | Value                                                                                                                           |
| ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Base                            | FLUX.1 dev (required)                                                                                                           |
| Base precision                  | Auto (4-bit on a 12GB card)                                                                                                     |
| Resolution                      | 512, or 1024 on 12GB+ with 4-bit                                                                                                |
| Rank / Alpha                    | 16 / 16                                                                                                                         |
| Learning rate                   | 1e-4                                                                                                                            |
| Steps                           | 1,000 to 1,500 (500 steps at 512px take about 6 minutes on an L40S)                                                             |
| Train at each image's own shape | On, the default: it tied square crops at 1,500 steps and got there sooner ([comparison](character-lora-training-comparison.md)) |
| Batch size                      | 1                                                                                                                               |
| Save every                      | 250                                                                                                                             |

## Licence

FLUX.1 dev weights are non-commercial, and a LoRA trained on them inherits that. Accept the licence on the [model page](https://huggingface.co/black-forest-labs/FLUX.1-dev) first: the repo is gated.
