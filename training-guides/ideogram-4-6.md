# Train an Ideogram 4.6 LoRA locally

[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) is [Ideogram](https://ideogram.ai/)'s open-weights 9.3B image model, known for readable text. OmniChar trains two kinds of LoRA on it: text-to-image (characters, products, styles) and edit pairs (before and after images, with the instruction as the caption).

## What you need

Measured on an L40S, capped to each card's size. Blocks that don't fit wait in system RAM and are copied in as each one runs, so a 6GB card trains it.

| Base          | Card  | Resolution | Peak VRAM | Seconds per step |
| ------------- | ----- | ---------- | --------- | ---------------- |
| bf16, rank 64 | 24GB+ | 1024px     | 21.5GB    | 2.9              |
| int8, rank 64 | 16GB+ | 1024px     | 13.5GB    | 4.2              |
| int8, rank 16 | 16GB  | 704px      | 11.0GB    | about 1.5        |
| int8, rank 16 | 12GB  | 704px      | 10.2GB    | about 1.5        |
| int8, rank 16 | 8GB   | 704px      | 6.0GB     | about 1.6        |
| int8, rank 16 | 8GB   | 1024px     | 4.7GB     | about 3.3        |
| int8, rank 16 | 6GB   | 704px      | 4.0GB     | about 1.7        |

Each run fills the card it has, so 1024px on 8GB moves more blocks off the card and peaks lower than 704px. The int8 rank-64 row was measured before the faster int8 path, so it is slower than the rows below it. On cards under 16GB, plan on 32GB of system RAM: the caption pass peaks at 25GB. A 1,500-step bf16 run took 75 minutes.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-ideogram-4-6).

## Files

```
core/models/
  diffusion_models/  ideogram_4.6_bf16.safetensors          (18.6GB; or the 9.6GB int8 file)
  text_encoders/     qwen3vl_8b_int8_convrot.safetensors    (9.4GB)
  vae/               flux2-vae.safetensors
```

From [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy). The repo is gated: accept Ideogram's terms on Hugging Face first.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in your images (our character LoRA used 10).
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to Ideogram 4.6, enter the settings below (turn on **Keep a LoRA at every checkpoint**) and press **Update**.
5. For an edit LoRA, set the dataset to **Control**, attach each target's before image as its reference, and set **Training mode** to **Edit pairs (before to after)**. The instruction is the caption.
6. Press **Start**. A **Graph** node wired to the run plots the loss.
7. When it finishes, the LoRA is in `models/loras/`. Use **Review checkpoints** on the **Trained** tab and **Use this checkpoint** on the best column. Add it to an Ideogram 4.6 node and put the trigger word first in the prompt.

## Settings

| Setting                         | 24GB+ card                                   | 6GB to 16GB card                           |
| ------------------------------- | -------------------------------------------- | ------------------------------------------ |
| Base                            | Ideogram 4.6 dev, bf16 (recommended)         | Ideogram 4.6 dev, int8 (for smaller cards) |
| Base precision                  | Auto                                         | Auto                                       |
| Resolution                      | 1024                                         | 704 (1024 works, about twice as slow)      |
| Rank / Alpha                    | 32 / 32                                      | 16 / 16                                    |
| Learning rate                   | 5e-5 (default)                               | 5e-5 (default)                             |
| Steps                           | 1,200 (default)                              | 1,200 (default)                            |
| Train at each image's own shape | On (default)                                 | On (default)                               |
| Save every                      | 250, with Keep a LoRA at every checkpoint on | same                                       |
| Training mode                   | Text to image, or Edit pairs                 | same                                       |

- Plain-sentence captions work. Ideogram's own [JSON caption format](https://github.com/ideogram-oss/ideogram4.6/tree/main/docs/prompting) is also accepted.
- Use the LoRA at strength 0.8. On a 63-photo character set, 1,200 steps at 5e-5 used at 0.8 matched the likeness of five reference images (0.455 against 0.456) with clean faces on all 16 renders; at 1.0 two of 16 lost the face. The older 1,500 steps at 1e-4 overcooked: a wider jaw and broken clothing on new scenes.
- Pick a checkpoint by looking, not by the last step. Our 10-image character LoRA held the face from step 500, and later steps copied the dataset's outfits into every prompt.
- A rank-64 skin-texture LoRA made every checkpoint worse than the base, because Ideogram already renders skin well. Train what the base doesn't know.
- A missing before image in an edit dataset stops the run before the first step.

## Licence

[Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL): non-commercial use, plus commercial use under US$1M in annual revenue. A LoRA you share must ship with the licence and Ideogram's notice; OmniChar writes the notice into every Ideogram LoRA's metadata.

## Train every weight instead

A full fine-tune of Ideogram 4.6 writes a new base model rather than a LoRA: [Fine-tune Ideogram 4.6](finetuning/ideogram-4-6.md).
