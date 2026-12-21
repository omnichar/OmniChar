# Train a Z-Image LoRA locally

[Z-Image](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) is Tongyi-MAI's 6B image model, built for 8-step generation. Apache-2.0.

## What you need

| Resolution | Peak VRAM                  | Card                        |
| ---------- | -------------------------- | --------------------------- |
| 512px      | 13.1GB (L40S), 13.4GB (T4) | 16GB                        |
| 1024px     | 14.9GB (L40S)              | 24GB; out of memory on a T4 |

Both base modes peak at the same number. There is no 4-bit base, and Z-Image doesn't need one.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-z-image).

## Pick a base

Training directly on the 8-step Turbo checkpoint breaks its distillation down. Two ways around it:

- **Turbo + training adapter** keeps the 8-step speed. Put [ostris/zimage_turbo_training_adapter](https://huggingface.co/ostris/zimage_turbo_training_adapter) in `models/loras/`. The adapter is fused for the run and dropped when the LoRA is saved. Keep runs short: it slows the breakdown, it doesn't stop it.
- **De-Turbo** needs no extra download. Better for long runs.

## Files

```
core/models/
  diffusion_models/  z_image_bf16.safetensors
  text_encoders/     qwen_3_4b.safetensors
  vae/               ae.safetensors
```

From [Comfy-Org/z_image](https://huggingface.co/Comfy-Org/z_image). The missing-models popup downloads them for you.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in 20 to 50 images.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to Z-Image, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. Add it to a Z-Image node and put the trigger word first in the prompt.

## Settings

| Setting                         | Value                                                                  |
| ------------------------------- | ---------------------------------------------------------------------- |
| Base                            | Z-Image De-Turbo, or Z-Image Turbo (+ training adapter) for short runs |
| Base precision                  | Auto                                                                   |
| Resolution                      | 512 on a 16GB card, 1024 on 24GB                                       |
| Rank / Alpha                    | 16 / 16                                                                |
| Learning rate                   | 1e-4                                                                   |
| Steps                           | 1,000 on De-Turbo; fewer with the adapter                              |
| Train at each image's own shape | Off: square crops scored higher at 1,000 steps (below)                 |
| Batch size                      | 1                                                                      |
| Save every                      | 250                                                                    |

A T4 takes about 3.4 times as long as an L40S, because Turing has no native bf16.

There is no need to upscale a dataset that is already near 1024px. If the images are generated, check the faces match: the LoRA learns the average of them.

## What we measured

A character LoRA on 10 photos, De-Turbo base, rank 16, lr 1e-4, 1024px, one L40S. Each cell is 8 renders on the Z-Image base (`z_image_bf16`) at 30 steps, CFG 4, scored by face similarity to the photos (likeness) and CLIP prompt match. Without a LoRA, likeness is 0.426.

| Steps | Likeness, square crops | Likeness, own shape | CLIP, square crops |
| ----- | ---------------------- | ------------------- | ------------------ |
| 1,000 | 0.785                  | 0.639               | 0.288              |
| 1,500 | 0.721                  | 0.715               | 0.286              |

- **More steps is not better.** Square crops peaked at 1,000 steps and fell by 1,500. Keep a LoRA at every checkpoint and pick by looking.
- **Square crops won at 1,000 steps**, 0.785 against 0.639. By 1,500 the two runs were level.
- A run took 57 minutes, at 2.28s a step. One run per setting and 8 renders per cell, so treat differences under about 0.04 as noise. The 500-step checkpoints were not rendered.

The same run sits beside FLUX.1, FLUX.2 Klein 9B and Krea 2 in the [character LoRA training comparison](character-lora-training-comparison.md).
