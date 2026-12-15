# Train a MOSS-Image LoRA locally

[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) is OpenMOSS's image model. The int8 build trains as it is, so it is one of the lightest models here.

## What you need

Measured on an RTX PRO 4500 (32GB), rank 16:

| Base                   | 512px  | 768px  | 1024px |
| ---------------------- | ------ | ------ | ------ |
| int8 ConvRot (default) | 6.5GB  | 7.3GB  | 8.5GB  |
| bf16                   | 11.0GB | 11.8GB | 12.8GB |

The caption pass at the start peaks at 10.0GB, so plan on a 12GB card. It needs an Ampere or newer GPU (bf16 is required; a T4 is refused) and 24GB of system RAM, 32GB to be comfortable.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-moss-image).

## Files

```
core/models/
  diffusion_models/  moss_image_sft_int8_convrot.safetensors
  text_encoders/     qwen3.5_9b_int8_convrot.safetensors
  vae/               flux2-vae_small.safetensors
```

From [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image). NF4 is refused; int8 ConvRot is the small option.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in your images (our character LoRA used 10).
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to MOSS-Image, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. Add it to a MOSS-Image node and put the trigger word first in the prompt.

## Settings

| Setting         | Character                          | Style           |
| --------------- | ---------------------------------- | --------------- |
| Base            | MOSS-Image SFT, int8 (recommended) | same            |
| Resolution      | 1024                               | 512             |
| Rank / Alpha    | 16 / 16                            | 16 / 16         |
| Learning rate   | 1e-4                               | 2e-4            |
| Steps           | 1,500                              | 400 (12 images) |
| Caption dropout | 0.05                               | 0.05            |
| Batch size      | 1                                  | 1               |

The character run took 88 minutes start to finish, about 3.6s per step, with 8.8GB in use. The dataset, the LoRA and 16 renders are public: [inlineresearch/lin-moss-image-lora](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora).

## Train every weight instead

A full fine-tune of MOSS-Image writes a new base model rather than a LoRA: [Fine-tune MOSS-Image](finetuning/moss-image.md).
