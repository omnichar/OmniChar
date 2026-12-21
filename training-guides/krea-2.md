# Train a Krea 2 LoRA locally

[Krea 2](https://www.krea.ai/) is Krea's 12.9B image model. The LoRA trains on the undistilled RAW base and runs on the fast Turbo node.

## What you need

| Resolution | Base precision | Peak VRAM                  | Card |
| ---------- | -------------- | -------------------------- | ---- |
| 512px      | 4-bit          | 11.7GB (L40S), 11.9GB (T4) | 16GB |
| 512px      | bf16           | 30.4GB                     | 32GB |
| 1024px     | 4-bit          | 27.8GB                     | 32GB |

1024px needs about 32GB and no setting closes that gap. Train at 512px on a smaller card: the LoRA still applies at any generation size. A 1,500-step run takes about 40 minutes on an L40S and about 3 hours on a T4. System RAM stays near 3GB.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-krea-2).

## Pick a base

- **Krea 2 RAW** (recommended): undistilled, so there is nothing to drift. Train on `krea2_raw_bf16.safetensors`, then generate with the Krea 2 Turbo node; the LoRA carries over unchanged.
- **Krea 2 Turbo + training adapter**, if you only hold Turbo: put [ostris/krea2_turbo_training_adapter](https://huggingface.co/ostris/krea2_turbo_training_adapter) in `models/loras/`. Same VRAM as RAW.

Weights: [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2).

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in 20 to 50 images.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to Krea 2, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. Add it to the Krea 2 Turbo node and put the trigger word first in the prompt.

## Settings

| Setting         | Value                                                                                                                                |
| --------------- | ------------------------------------------------------------------------------------------------------------------------------------ |
| Base            | Krea 2 RAW (recommended)                                                                                                             |
| Base precision  | 4-bit (NF4) under 32GB, else Auto                                                                                                    |
| Resolution      | 512 (1024 needs about 32GB)                                                                                                          |
| Rank / Alpha    | 16 / 16                                                                                                                              |
| Learning rate   | 1e-4                                                                                                                                 |
| Steps           | 1,500 (about 40 minutes on an L40S)                                                                                                  |
| On Krea 2 Turbo | 1,000 steps with "Train at each image's own shape" on, the app's default there ([comparison](character-lora-training-comparison.md)) |
| Batch size      | 1                                                                                                                                    |
| Save every      | 250                                                                                                                                  |

Only the frozen base is quantized; the LoRA trains at full precision. Our published [skin LoRA](https://huggingface.co/inlineresearch/skin-lora-krea-2-raw) trained this way.

## Licence

Read [Krea 2 licensing](https://www.krea.ai/krea-2-licensing) before commercial use.

## Train every weight instead

A full fine-tune of Krea 2 writes a new base model rather than a LoRA: [Fine-tune Krea 2](finetuning/krea-2.md).
