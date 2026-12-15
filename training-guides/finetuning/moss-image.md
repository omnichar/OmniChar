# Fine-tune MOSS-Image locally, on your own GPU

A full fine-tune trains all 5B weights of MOSS-Image and writes a new 10.2GB bf16 model that the
MOSS-Image node loads like the original. It needs a 24GB card. On a smaller card, train a
MOSS-Image LoRA instead, which fits in 6.5GB at 512px.

<!-- Figures mirror TRAINING.md#full-fine-tune-benchmark-results and full_vram.py; change those first. -->

| Card needed | Trains from                                                                             | Output         | Default learning rate | Extracted LoRA (rank 64) |
| ----------- | --------------------------------------------------------------------------------------- | -------------- | --------------------- | ------------------------ |
| 24GB        | `moss_image_sft_bf16.safetensors`, or the Base build `moss_image_base_bf16.safetensors` | 10.2GB in bf16 | 1e-5                  | 297MB                    |

## Why the bf16 file

The node generates from the int8 ConvRot build, but an int8 weight cannot take a small gradient
step. A LoRA trains beside the int8 weights without touching them; a fine-tune changes them, so it
starts from bf16. The trainer refuses the int8 file and names the bf16 one. SFT is the build
generation runs; Base is the raw pretrain.

## Files

| Folder                     | File                                  | Download from                                                                            |
| -------------------------- | ------------------------------------- | ---------------------------------------------------------------------------------------- |
| `models/diffusion_models/` | `moss_image_sft_bf16.safetensors`     | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image), `diffusion_models/` |
| `models/text_encoders/`    | `qwen3.5_9b_int8_convrot.safetensors` | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image), `text_encoders/`    |
| `models/vae/`              | `flux2-vae_small.safetensors`         | [Comfy-Org/MOSS-Image](https://huggingface.co/Comfy-Org/MOSS-Image), `vae/`              |

## Run it

Add **Fine-tune a base model (graph)**, set **Fine-tune Model** to MOSS-Image and press Run. The
[overview](README.md#run-one) walks through each node.

## Measured

One L40S 48GB at 1024px, 200 steps on 10 image and caption pairs, learning rate 1e-5.

| Peak VRAM          | s/step | Peak RAM | Checkpoint | 2000 steps (default) |
| ------------------ | ------ | -------- | ---------- | -------------------- |
| 22.5GB (23,223MiB) | 2.06   | 14.9GB   | 19.2GB     | about 70 min         |

A 24GB card has 24,564MiB, so the run leaves about 1.3GB spare. Close other programs that use the
GPU first. Leave about 50GB free on disk: two checkpoints plus the 10.2GB output. The checkpoint
saved in 17 seconds and extracting the LoRA took about 3.5 minutes.

## What it learned

![Three MOSS-Image renders of the same prompt and seed: the base model, the fine-tuned model and the base with the extracted LoRA](../../screenshots/finetune/moss-image-lin.webp)

Same prompt and seed, left to right: the base model, the model after the 200-step fine-tune above,
and the base with the LoRA extracted from it. The extracted LoRA tracks the fine-tune closely.

## Try it on a dataset

[`inlineresearch/lin-moss-image-lora`](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora)
is Lin, the 10 captioned images behind our MOSS-Image character LoRA, under Apache-2.0. Ten images
are enough to check the pipeline end to end. A fine-tune meant to change the model broadly wants
hundreds.

## Licence

MOSS-Image's weights and code are Apache-2.0, so a fine-tuned MOSS-Image is yours to use and share
commercially. Keep the licence and any notice files with a copy you distribute, and say that you
changed the model. See the [model card](https://huggingface.co/Comfy-Org/MOSS-Image).

## In OmniChar Cloud

MOSS-Image fine-tunes run on a 48GB L40S. See the
[MOSS-Image fine-tuning guide](https://www.omnichar.org/finetuning-base-model/moss-image) and
[pricing](https://www.omnichar.org/pricing).

---

[All fine-tunes](README.md) · [LoRA guides](../README.md) · [Krea 2](krea-2.md) · [Ideogram 4.6](ideogram-4-6.md) ·
[TRAINING.md, Full fine-tune](../../TRAINING.md#full-fine-tune)
