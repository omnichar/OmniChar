# Train a Qwen-Image 2.1 LoRA locally

[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) is the Qwen team's 7.1B single-stream image model. It makes images from text and edits from up to 10 reference images, in order. OmniChar trains two kinds of LoRA on it: text-to-image (characters, products, styles) and edit pairs (before and after images, with the instruction as the caption).

Built with Qwen.

## What you need

Measured on an RTX PRO 6000 (96GB) and an L40S, rank 16, Lin's 10 photos.

| Base          | Card         | Resolution | Peak VRAM | Seconds per step |
| ------------- | ------------ | ---------- | --------- | ---------------- |
| bf16, rank 16 | RTX PRO 6000 | 1024px     | 17.9GB    | 1.17             |
| int8, rank 16 | RTX PRO 6000 | 1024px     | 13.8GB    | 1.27             |
| bf16, rank 16 | L40S         | 1024px     | 17.7GB    | 2.31             |

On small cards, blocks that don't fit wait in system RAM and are copied in as each one runs. Simulated on an L40S with the memory capped, int8 base, 1024px:

| Card | Blocks in system RAM | Peak VRAM |
| ---- | -------------------- | --------- |
| 24GB | 0 of 32              | 13.6GB    |
| 16GB | 0 of 32              | 11.2GB    |
| 12GB | 4 of 32              | 11.2GB    |
| 8GB  | 24 of 32             | 7.5GB     |

An 8GB card trains it, but the caption pass runs the text encoder from system RAM: plan on 24GB of RAM there. The 12GB run used 8.3GB of RAM while training.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-qwen-image-2-1).

## Files

```
core/models/
  diffusion_models/  qwen_image_2.1_bf16.safetensors          (14.2GB, the training base)
                     qwen_image_2.1_int8_convrot.safetensors  (7.26GB, the build the node runs)
  text_encoders/     qwen3vl_8b_int8_convrot.safetensors      (9.4GB)
  vae/               qwen_image_2.1_vae_bf16.safetensors      (676MB)
```

From [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1). The text encoder is the same file Ideogram 4.6 uses, so if you have Ideogram you already have it. The turbo builds (8 steps) are in the same repo; they generate, but you don't train on them.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in your images.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to Qwen-Image 2.1, enter the settings below (turn on **Keep a LoRA at every checkpoint**) and press **Update**.
5. For an edit LoRA, set the dataset to **Control**, attach each target's before image as its reference, and set **Training mode** to **Edit pairs (before to after)**. The instruction is the caption.
6. Press **Start**. A **Graph** node wired to the run plots the loss.
7. When it finishes, the LoRA is in `models/loras/`. Use **Review checkpoints** on the **Trained** tab and **Use this checkpoint** on the best column. Wire it into the Qwen-Image 2.1 node's LoRA input and put the trigger word first in the prompt. It loads on the turbo build too.

## Settings

| Setting                         | Default                                                         |
| ------------------------------- | --------------------------------------------------------------- |
| Base                            | Qwen-Image 2.1, bf16 (recommended), or int8 (for smaller cards) |
| Base precision                  | Auto                                                            |
| Resolution                      | 1024                                                            |
| Rank / Alpha                    | 16 / 16                                                         |
| Learning rate                   | 1e-4                                                            |
| Steps                           | 1,000                                                           |
| Train at each image's own shape | On                                                              |
| Face detail share               | 0 (the model's own 24%)                                         |
| Save the averaged LoRA          | On, EMA 0.98                                                    |
| Save every                      | 250, with Keep a LoRA at every checkpoint on                    |
| Training mode                   | Text to image, or Edit pairs                                    |

- 1,000 steps comes from a Lin run saved every 250 steps and scored on 16 renders each (face match to her photos, 0 to 1):

  | Steps          | 250   | 500   | 750   | 1,000     | 1,250 | 1,500 | 1,750 | 2,000 |
  | -------------- | ----- | ----- | ----- | --------- | ----- | ----- | ----- | ----- |
  | Base, 40 steps | 0.766 | 0.766 | 0.856 | **0.863** | 0.861 | 0.851 | 0.862 | 0.846 |
  | Turbo, 8 steps | 0.836 | 0.832 | 0.874 | **0.902** | 0.881 | 0.883 | 0.885 | 0.871 |

  Without the LoRA she scores 0.19 on the base. Past 1,000 steps nothing improves.

  ![Qwen-Image 2.1 Lin LoRA likeness by training steps: base and turbo both peak at 1,000 steps, 0.863 and 0.902](images/qwen-image-2-1/likeness-by-steps.webp)

  ![One prompt across the run: a different woman with no LoRA, then Lin at 250, 750, 1,000 and 2,000 steps](images/qwen-image-2-1/lin-by-steps.webp)

  ![Eight renders of Lin from the step-1,000 LoRA on the int8 base: Paris street, cafe, golden hour, red gown, beach, studio, black and white, profile](images/qwen-image-2-1/lin-gallery.webp)

- Face detail share is off by default. Qwen-Image 2.1's own schedule already puts 24% of steps near the finished image, more than the 16% that helped Ideogram 4.6. EMA 0.98 comes from Ideogram's measured recipe; the run above used both.
- There is no training adapter. Qwen-Image 2.1 is guidance-distilled (40 steps at CFG 1), not step-distilled, the same case as FLUX.1 dev, so the base is the training base. Without one, Lin reached 0.863, in line with our other models, so we skipped the adapter A/B.
- Pick the checkpoint from its renders in **Review checkpoints**.
- A missing before image in an edit dataset stops the run before the first step.

## Generating

The **Qwen-Image 2.1** node takes a prompt, up to 10 reference images for an edit (the order matters: "the jacket from image 2"), and a LoRA. The base samples at 40 steps with guidance off. The turbo build always runs its own saved 8-step schedule, whatever **Steps** says; **Sampling schedule** in Adjust picks base or turbo when the file name doesn't say. Sizes snap to a 32px grid, 256 to 4096px a side, up to 3:1.

## Other trainers

|                | AI Toolkit                                                                                                                                   | Fizgig                                                                                                                                                                                                    | OmniChar                                                                                                                     |
| -------------- | -------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- |
| Qwen-Image 2.1 | Not in the repo yet. Its Qwen-Image (v1) config: 3-bit base plus an accuracy-recovery adapter, rank 16, lr 1e-4, 2,000 steps, 512/768/1024px | Yes. bf16, INT8 or NF4 base picked for you, 0.5MP, rank 8, adaptive lr 2e-4 to 4e-4, Muon optimizer, EMA 0.98, its own training adapter. Reports about 9.9GB (INT8) and 7.3GB (NF4) peak on a capped 5090 | int8 ConvRot or bf16 base, block swap, rank 16, lr 1e-4, EMA 0.98, no adapter. 13.8GB (int8) at 1024px, 7.5GB on an 8GB card |
| Edit LoRAs     | n/a for 2.1                                                                                                                                  | Not documented                                                                                                                                                                                            | Yes, before and after pairs                                                                                                  |
| Cloud          | Not documented                                                                                                                               | Not documented                                                                                                                                                                                            | OmniChar Cloud trains it, at about 1.2s a step on an RTX PRO 6000                                                            |

Fizgig's training adapter ships without a licence file, so OmniChar doesn't use it. Sources: [Qwen/Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1), [Fizgig's Qwen-Image notes](https://github.com/shootthesound/Fizgig/blob/master/docs/QWEN_IMAGE.md), [AI Toolkit](https://github.com/ostris/ai-toolkit).

## Using it in ComfyUI

The LoRA saves with the `transformer.` key prefix. ComfyUI maps those keys onto its Qwen-Image 2.1 model and splits its fused `img_mlp.gate_up` for them, so all 224 trained layers (32 blocks x 7) find a target. In ComfyUI (LoraLoaderModelOnly) a Lin LoRA scored 0.855 likeness against 0.863 in OmniChar, the same prompts and seeds.

## Licence

Qwen-Image 2.1 is under the [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1): non-commercial research use. Commercial use needs a separate licence from Qwen. A LoRA you train on it inherits that licence. OmniChar writes the Qwen notice into every Qwen-Image 2.1 LoRA's `modelspec.license` metadata; keep it if you share the file. OmniChar is not affiliated with or endorsed by Qwen.
