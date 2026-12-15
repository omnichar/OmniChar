# Fine-tune Ideogram 4.6 locally, on your own GPU

A full fine-tune trains all 9.3B weights of Ideogram 4.6 dev and writes a new 18.6GB bf16 model that
the Ideogram 4.6 node loads in place of the original. It needs a 48GB card. On a smaller card, down
to 6GB, train an Ideogram 4.6 LoRA instead. The result is a derivative under Ideogram's
non-commercial agreement, see [Licence](#licence).

<!-- Figures mirror TRAINING.md#full-fine-tune-benchmark-results and full_vram.py; change those first. -->

| Card needed | Trains from                     | Output         | Default learning rate | Extracted LoRA (rank 64) |
| ----------- | ------------------------------- | -------------- | --------------------- | ------------------------ |
| 48GB        | `ideogram_4.6_bf16.safetensors` | 18.6GB in bf16 | 2e-6                  | 341MB                    |

## Why the bf16 file

The node runs the int8 ConvRot build, which can carry a LoRA but cannot be fully trained. The
trainer refuses it and names the bf16 file instead.

## Files

| Folder                     | File                                  | Download from                                                                                                        |
| -------------------------- | ------------------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| `models/diffusion_models/` | `ideogram_4.6_bf16.safetensors`       | [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), `diffusion_models/` |
| `models/text_encoders/`    | `qwen3vl_8b_int8_convrot.safetensors` | [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), `text_encoders/`    |
| `models/vae/`              | `flux2-vae.safetensors`               | [Comfy-Org/flux2-klein-4B](https://huggingface.co/Comfy-Org/flux2-klein-4B), `split_files/vae/`                      |

## Run it

Add **Fine-tune a base model (graph)**, set **Fine-tune Model** to Ideogram 4.6 and press Run. The
[overview](README.md#run-one) walks through each node.

## Measured

One L40S 48GB at 1024px, 200 steps on 10 image and caption pairs.

| Peak VRAM          | s/step | Peak RAM | Checkpoint | 2000 steps (default) |
| ------------------ | ------ | -------- | ---------- | -------------------- |
| 40.3GB (39,711MiB) | 3.84   | 19.8GB   | 36.2GB     | about 2h 10m         |

Leave about 95GB free on disk: two checkpoints plus the 18.6GB output. The checkpoint saved in 144
seconds and extracting the LoRA took about 11 minutes.

## Why the learning rate is 2e-6

![Four Ideogram 4.6 renders of a red fox in a snowy forest: the base model, then fine-tunes at learning rates 1e-5, 5e-6 and 2e-6](../../screenshots/finetune/ideogram-4-6-fox-lr.webp)

A prompt the 10-image dataset never covered, left to right: the base model, then fine-tunes at 1e-5,
5e-6 and 2e-6. At 1e-5 the run overfits within 200 steps and crops unrelated prompts to close-ups;
5e-6 still crops the fox. At 2e-6 the framing matches the base on both prompts, while the face and
clothes move toward the dataset, so 2e-6 is the default.

![Three Ideogram 4.6 renders of the same prompt and seed: the base model, the model fine-tuned at learning rate 2e-6 and the base with the extracted LoRA](../../screenshots/finetune/ideogram-4-6-lin.webp)

Same prompt and seed, left to right: the base model, the model after a 200-step fine-tune at 2e-6,
and the base with the LoRA extracted from it.

Ideogram renders text well, and a fine-tune keeps what your data does not push against. A dataset
with no lettering, trained long at a high learning rate, can weaken it. Keep some images with text in
the set, and compare checkpoints on a prompt with a sign in it.

## Try it on a dataset

[`inlineresearch/lin-moss-image-lora`](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora)
is the Lin character set, the same 10 captioned photos our Ideogram 4.6 Lin LoRA trained on. Use it
to check a run end to end before you bring a larger set of your own.

## Licence

Ideogram 4.6 dev is under Ideogram's
[Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL),
which also allows commercial use below US$1M in annual revenue. A fine-tuned model is a derivative,
and so is a LoRA extracted from it. OmniChar writes Ideogram's notice into both files' metadata;
keep it there, and ship the licence with any copy you share. OmniChar is not affiliated with or
endorsed by Ideogram.

## In OmniChar Cloud

Ideogram 4.6 fine-tunes run on a 48GB L40S. See the
[Ideogram 4.6 fine-tuning guide](https://www.omnichar.org/finetuning-base-model/ideogram-4-6) and
[pricing](https://www.omnichar.org/pricing).

---

[All fine-tunes](README.md) · [LoRA guides](../README.md) · [Krea 2](krea-2.md) · [MOSS-Image](moss-image.md) ·
[TRAINING.md, Full fine-tune](../../TRAINING.md#full-fine-tune)
