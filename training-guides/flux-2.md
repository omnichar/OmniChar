# Train a FLUX.2 klein LoRA locally

[FLUX.2 klein](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) is Black Forest Labs' small FLUX.2 line, in 4B and 9B. You train on the undistilled Base build and generate with the fast distilled one.

## What you need

| Base                 | Resolution     | Peak VRAM (L40S) | Seconds per step |
| -------------------- | -------------- | ---------------- | ---------------- |
| klein Base 4B        | 512px          | 8.6GB            | 0.3              |
| klein Base 4B        | 1024px         | 9.9GB            | 1.0              |
| klein Base 9B, bf16  | 512px / 1024px | 19.2GB / 20.8GB  | 0.53 / 1.95      |
| klein Base 9B, 4-bit | 512px / 1024px | 15.7GB / 16.9GB  | about 10% slower |

A 1,500-step 4B run takes about 8 minutes at 512px and 25 minutes at 1024px. Leave base precision on Auto: on 4B, 4-bit saves nothing, because the text-encoder pass at the start is the peak.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-flux-2-klein-4b,train-lora-flux-2-klein-9b).

## Files

```
core/models/
  diffusion_models/  flux-2-klein-base-4b.safetensors   (or flux-2-klein-base-9b.safetensors)
  text_encoders/     qwen_3_4b.safetensors              (9B uses qwen_3_8b.safetensors)
  vae/               flux2-vae.safetensors
```

The Trainer refuses a distilled checkpoint. Train on Base, then generate with the distilled klein checkpoint; the LoRA carries over unchanged.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in 20 to 50 images.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to FLUX.2 klein, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. Add it to a FLUX.2 klein node with the distilled checkpoint and put the trigger word first in the prompt.

## Settings

| Setting        | Value                                                        |
| -------------- | ------------------------------------------------------------ |
| Base           | FLUX.2 klein Base 4B (recommended), or Base 9B on about 22GB |
| Base precision | Auto                                                         |
| Resolution     | 512 or 1024                                                  |
| Rank / Alpha   | 16 / 16                                                      |
| Learning rate  | 1e-4                                                         |
| Steps          | 1,500 (4B: about 8 minutes at 512px, 25 at 1024px)           |
| Batch size     | 1                                                            |
| Save every     | 250                                                          |

## Licence

klein 4B is Apache-2.0 and ungated. [klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) is gated and non-commercial, and Black Forest Labs asks for about 22GB of VRAM and 64GB of system RAM.
