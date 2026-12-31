# Train a Z-Image LoKr locally

[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is Tongyi-MAI's 6B image model, built for 8-step generation. This page covers the LoKr. The [Z-Image LoRA guide](../z-image.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Resolution | Base     | Peak VRAM | Seconds per step |
| ---------- | -------- | --------- | ---------------- |
| 1024px     | De-Turbo | 15.6GB    | 2.28             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Pick a base

The same two as for a LoRA, for the same reason: training on the 8-step Turbo checkpoint breaks its distillation down.

- **De-Turbo** needs no extra download. Better for long runs.
- **Turbo + training adapter** keeps the 8-step speed. Put [ostris/zimage_turbo_training_adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter) in `models/loras/`. Keep runs short.

## Files

```
core/models/
  diffusion_models/  z_image_bf16.safetensors
  text_encoders/     qwen_3_4b.safetensors
  vae/               ae.safetensors
```

From [Comfy-Org/z_image](https://huggingface.co/Comfy-Org/z_image), the same files as the LoRA. The missing-models popup downloads them for you.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../z-image.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to Z-Image, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on a Z-Image node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                         | Value                                                                                                       |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------- |
| Base                            | Z-Image De-Turbo, or Turbo + training adapter                                                               |
| Base precision                  | Auto                                                                                                        |
| Resolution                      | 512 or 1024                                                                                                 |
| Factor                          | 8                                                                                                           |
| Low-rank second factor          | Off                                                                                                         |
| Learning rate                   | 5e-5                                                                                                        |
| Steps                           | Starts at the LoRA default, 1,000 on De-Turbo. Recommended: 1,500, since likeness was still rising at 1,000 |
| Train at each image's own shape | Off, as for the LoRA                                                                                        |
| Save every                      | 250, with Keep a LoRA at every checkpoint on                                                                |

The LoKr trains the same layers as the Z-Image LoRA.

## Output

| Factor 8, full second factor     | Value                            |
| -------------------------------- | -------------------------------- |
| File size                        | 376 MB                           |
| Kara likeness, 500 / 1,000 steps | 0.39 / 0.60, still rising        |
| Against a LoRA on the same set   | LoRA 0.59 / 0.67 (rank 16, 1e-4) |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 238 of 238. SwarmUI runs ComfyUI, so it loads it too. diffusers 0.39 does not load it. Forge: not tested.

## Licence

Apache-2.0, as in the [LoRA guide](../z-image.md).
