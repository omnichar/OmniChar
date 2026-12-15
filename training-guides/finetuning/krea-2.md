# Fine-tune Krea 2 locally, on your own GPU

A full fine-tune trains all 12.9B weights of Krea 2 RAW and writes a new 26GB bf16 model that the
Krea 2 node loads in place of the original. It needs a 64GB card. On a smaller card, train a
[Krea 2 LoRA](../../TRAINING.md) instead, which fits a 16GB card at 512px with a 4-bit base.

<!-- Figures mirror TRAINING.md#full-fine-tune-benchmark-results and full_vram.py; change those first. -->

| Card needed | Trains from                  | Output         | Default learning rate | Extracted LoRA (rank 64) |
| ----------- | ---------------------------- | -------------- | --------------------- | ------------------------ |
| 64GB        | `krea2_raw_bf16.safetensors` | 26.3GB in bf16 | 1e-5                  | 372MB                    |

## Train RAW, not Turbo

Turbo is step-distilled, and a full fine-tune moves every weight, which undoes the distillation. The
trainer refuses Turbo. Fine-tune RAW and generate with it at RAW's step count, or extract a LoRA
from the fine-tune and apply it to Turbo.

## Files

| Folder                     | File                                   | Download from                                                                                                               |
| -------------------------- | -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `models/diffusion_models/` | `krea2_raw_bf16.safetensors`           | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2), `diffusion_models/`                                            |
| `models/text_encoders/`    | `qwen3vl_4b_bf16.safetensors`          | [Comfy-Org/Krea-2](https://huggingface.co/Comfy-Org/Krea-2), `text_encoders/`                                               |
| `models/vae/`              | `qwen_image_vae_diffusers.safetensors` | [Qwen/Qwen-Image](https://huggingface.co/Qwen/Qwen-Image), `vae/diffusion_pytorch_model.safetensors`, saved under this name |

## Run it

Add **Fine-tune a base model (graph)**, set **Fine-tune Model** to Krea 2 and press Run. The
[overview](README.md#run-one) walks through each node.

## Measured

One A100 80GB at 1024px, 200 steps on 10 image and caption pairs, learning rate 1e-5.

| Peak VRAM | s/step | Peak RAM | Checkpoint | 2000 steps (default) |
| --------- | ------ | -------- | ---------- | -------------------- |
| 58.1GB    | 4.2    | 28.0GB   | 50.4GB     | about 2h 20m         |

Leave about 130GB free on disk: two checkpoints plus the 26.3GB output. The checkpoint took about 2
minutes to save to a network disk. Extracting the LoRA took about 13 minutes.

## What it learned

![Three Krea 2 renders of the same prompt and seed: the base model, the fine-tuned model and the base with the extracted LoRA](../../screenshots/finetune/krea-2-lin.webp)

Same prompt and seed, left to right: the base model, the model after the 200-step fine-tune above,
and the base with the LoRA extracted from it. At 1e-5 Krea 2 moved toward the dataset and kept an
unrelated prompt on its subject, so 1e-5 stays the default.

## Try it on a dataset

[`inlineresearch/krea2-skin-lora`](https://huggingface.co/datasets/inlineresearch/krea2-skin-lora)
holds 26 image and caption pairs chosen for unretouched skin across tones, ages and lighting. It
imports straight into a dataset. A set this small changes the look quickly, so start short and
compare checkpoints. A fine-tune meant to change the model broadly wants hundreds of images.

## Licence

Krea 2 is under the [Krea 2 Community License](https://www.krea.ai/krea-2-licensing). It allows
fine-tuned derivatives and commercial use while your company's annual revenue is under US$1M; above
that, Krea requires an enterprise licence. If you share a fine-tune, its name must start with
"Krea", and it must ship with the licence and a Notice file saying you modified the model.

## In OmniChar Cloud

Krea 2 fine-tunes run on an 80GB A100 or a 96GB RTX PRO 6000. See the
[Krea 2 fine-tuning guide](https://www.omnichar.org/finetuning-base-model/krea-2) and
[pricing](https://www.omnichar.org/pricing).

---

[All fine-tunes](README.md) · [LoRA guides](../README.md) · [MOSS-Image](moss-image.md) · [Ideogram 4.6](ideogram-4-6.md) ·
[TRAINING.md, Full fine-tune](../../TRAINING.md#full-fine-tune)
