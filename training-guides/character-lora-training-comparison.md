# Character LoRA training comparison: FLUX.1 vs FLUX.2 Klein vs Krea 2 vs Z-Image vs Ideogram 4.6

We trained the same character LoRA on five models with the same 10 photos, rendered the same prompts, and scored every image. Use this page to pick a model and a step count before you spend GPU time.

## Setup

**Want to run it yourself?** Install the free [OmniChar app](../README.md#install) & train on your own GPU, or use [OmniChar Cloud](https://cloud.omnichar.org/training/new) if you don't have one. Both can pull the [Lin dataset](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora) straight from Hugging Face.

|                    |                                                                                                                                  |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------- |
| Dataset            | [Lin](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora): 10 captioned photos of one woman, trigger `lin`       |
| Training           | rank 16, alpha 16, learning rate 1e-4 (constant), 1024px, batch 1, 1,500 steps, checkpoints at 500 and 1,000                     |
| Two runs per model | **square**: every image cropped to 1024x1024. **own shape**: "Train at each image's own shape" on                                |
| Renders            | 8 prompts x 2 seeds per cell (FLUX.1, Z-Image and Ideogram: 4 x 2), 832x1216, each model at its own node settings                |
| Scores             | **Likeness**: face similarity to the 10 photos (FaceNet, 0 to 1). **CLIP**: how well the image matches the prompt (ViT-L-14)     |
| Renders and scores | [all 616 renders with per-image scores](https://huggingface.co/datasets/inlineresearch/lin-character-lora-study) on Hugging Face |
| Hardware           | one NVIDIA L40S (48GB)                                                                                                           |
| Z-Image renders    | on the Z-Image base checkpoint at 30 steps, CFG 4; its 500-step checkpoints were not rendered                                    |
| Ideogram 4.6       | one earlier run (11 December) at **rank 32**, alpha 32, square crops, bf16 adapter; rendered at 832x1248, 12 steps, on 4 prompts |

Each model renders at its own settings, so compare scores within a model. Across models they are a rough guide.

## Results at strength 1.0

| Model           | Base trained    | No LoRA | 500 steps         | 1,000 steps       | 1,500 steps       | CLIP at best | Training time |
| --------------- | --------------- | ------- | ----------------- | ----------------- | ----------------- | ------------ | ------------- |
| FLUX.1 dev      | dev             | 0.110   | 0.666 / 0.789     | 0.774 / 0.814     | **0.825** / 0.823 | 0.293        | 71 min        |
| FLUX.2 Klein 9B | Base 9B         | 0.119   | 0.741 / 0.707     | 0.786 / 0.735     | 0.790 / **0.813** | 0.271        | 63 min        |
| Krea 2 Turbo    | Turbo + adapter | 0.296   | 0.770 / **0.806** | 0.754 / 0.805     | 0.791 / 0.793     | 0.261        | 241 min       |
| Z-Image         | De-Turbo        | 0.426   | not rendered      | **0.785** / 0.639 | 0.721 / 0.715     | 0.288        | 57 min        |
| Ideogram 4.6    | bf16, rank 32   | 0.068   | 0.852             | **0.864**         | 0.860             | 0.261        | 75 min        |

Each likeness cell is **square / own shape** (Ideogram: square only). Bold is the best cell for that model.

![Face likeness by training steps for each model, and each model's best checkpoint next to the Lin training photos](images/character-lora-training-comparison/character-lora-comparison.webp)

## The numbers

- **Every model learned the face.** Likeness went from 0.07 to 0.43 without a LoRA to 0.79 to 0.86 at each model's best checkpoint, and prompt match (CLIP) stayed within 0.02 of the base.
- **Strength 1.0 beat 0.8 on every model we rendered at both** (all but Z-Image). At 0.8 likeness dropped by 0.01 to 0.15.
- **Training at each image's own shape helped most early.** FLUX.1 at 500 steps went from 0.666 to 0.789. By 1,500 steps the two runs were within 0.03 of each other. Z-Image went the other way: square crops scored 0.785 at 1,000 steps against 0.639.
- **Most of the likeness arrives early.** FLUX.1, Klein 9B and Krea 2 scored 0.67 to 0.81 by step 500 and gained at most 0.16 more by step 1,500. Z-Image peaked at 1,000 steps on square crops and fell to 0.721 by 1,500, the only model that clearly got worse with more steps.
- **Ideogram 4.6 scored highest**, 0.852 by step 500 and 0.864 at 1,000, but this run is rank 32, twice the others, so it is not a like-for-like ranking. Its prompt match slipped the most, from 0.275 to 0.255 by step 1,500. A rank 16 run with the current defaults is running now.
- **Krea 2 Turbo is the slow one.** Trained at each image's own shape it scored 0.806 by step 500 and stayed there, but it took 3.3 to 4.2 times as long to train as the others on this card.

## What we changed

These runs set the presets on OmniChar Cloud and the LoRA defaults in the next OmniChar release:

| Model            | New default                                       | Cloud presets (Fast / Balanced / Quality) |
| ---------------- | ------------------------------------------------- | ----------------------------------------- |
| Krea 2 Turbo     | 1,000 steps, "Train at each image's own shape" on | 500 / 1,000 / 1,500                       |
| Z-Image De-Turbo | 1,000 steps, square crops                         | 750 / 1,000 / 1,500                       |
| FLUX.1 dev       | 1,500 steps, "Train at each image's own shape" on | 1,000 / 1,500 / 2,500                     |

FLUX.2 Klein 9B and Krea 2 RAW keep the shared defaults. Ideogram 4.6 keeps its current ones until the rank 16 runs finish.

## Same prompts, every model

FLUX.1, Z-Image and Ideogram were rendered on 4 prompts and the others on 8. Here is every model on the 4 prompts they all share, at each model's best checkpoint. The spread is the standard deviation across those 8 renders.

| Model           | Best checkpoint        | Likeness, 4 shared prompts | Spread (SD) | Lowest render | Highest render |
| --------------- | ---------------------- | -------------------------- | ----------- | ------------- | -------------- |
| Ideogram 4.6    | 1,000, square, rank 32 | 0.864                      | 0.041       | 0.798         | 0.928          |
| FLUX.1 dev      | 1,500, square          | 0.825                      | 0.031       | 0.791         | 0.886          |
| FLUX.2 Klein 9B | 1,500, own shape       | 0.818                      | 0.043       | 0.743         | 0.871          |
| Krea 2 Turbo    | 500, own shape         | 0.808                      | 0.046       | 0.726         | 0.857          |
| Z-Image         | 1,000, square          | 0.785                      | 0.099       | 0.601         | 0.898          |

Z-Image's renders swung the most: one Paris street render scored 0.60, its best laughing close-up 0.90.

## Which shots are hard

Likeness by prompt at each model's best checkpoint. The half-length studio portrait scored 0.85 to 0.90 on every model. The full-length beach shot, where the face is smallest, scored lowest wherever it was rendered (0.71 to 0.75), and Z-Image fell to 0.63 on the Paris street shot. The laughing close-up scored lower than its face size suggests on FLUX.1 (0.80) and Klein 9B (0.77).

| Prompt                          | FLUX.1 dev   | FLUX.2 Klein 9B | Krea 2 Turbo | Z-Image      | Ideogram 4.6 |
| ------------------------------- | ------------ | --------------- | ------------ | ------------ | ------------ |
| Studio portrait, half-length    | 0.872        | 0.865           | 0.845        | 0.875        | 0.904        |
| Black and white studio portrait | not rendered | 0.825           | 0.885        | not rendered | not rendered |
| Evening gown on a staircase     | not rendered | 0.858           | 0.846        | not rendered | not rendered |
| Laughing close-up               | 0.797        | 0.769           | 0.849        | 0.831        | 0.872        |
| Reading in a cafe, waist-up     | 0.818        | 0.824           | 0.799        | 0.801        | 0.879        |
| Side profile                    | not rendered | 0.798           | 0.779        | not rendered | not rendered |
| Fashion editorial, Paris street | 0.814        | 0.815           | 0.738        | 0.634        | 0.803        |
| Full-length, walking on a beach | not rendered | 0.747           | 0.710        | not rendered | not rendered |

## Training cost

| Model                  | Time per run   | Seconds per step | Peak VRAM |
| ---------------------- | -------------- | ---------------- | --------- |
| Z-Image                | 57 min         | 2.28             | 15.4 GB   |
| FLUX.2 Klein 9B        | 63 to 64 min   | 2.51 to 2.57     | 21.5 GB   |
| FLUX.1 dev             | 71 to 72 min   | 2.83 to 2.87     | 27.1 GB   |
| Ideogram 4.6 (rank 32) | 75 min         | 3.01             | 21.3 GB   |
| Krea 2 Turbo           | 240 to 241 min | 9.62 to 9.64     | 29.2 GB   |

1,500 steps at 1024px, rank 16 (Ideogram: 32), batch 1, on one L40S with the model fully on the card. Times include loading. Peak VRAM is what the trainer reports for the run.

## Grids

Each image is one model's likeness chart over a grid: a Lin photo, then the same prompt with no LoRA and at 500, 1,000 and 1,500 steps (Z-Image: 1,000 and 1,500), at strength 1.0. Each model uses its better run (square or own shape, named under the grid). Rows are the studio and cafe prompts, seed 1. The number above each column is that setting's mean likeness over all its renders (16, or 8 for FLUX.1, Z-Image and Ideogram), not just the two shown.

### FLUX.1 dev

![FLUX.1 dev: likeness chart, then the Lin photo, no LoRA and 500, 1,000 and 1,500 training steps](images/character-lora-training-comparison/card-flux1.webp)

### FLUX.2 Klein 9B

![FLUX.2 Klein 9B: likeness chart, then the Lin photo, no LoRA and 500, 1,000 and 1,500 training steps](images/character-lora-training-comparison/card-klein9b.webp)

### Krea 2 Turbo

![Krea 2 Turbo: likeness chart, then the Lin photo, no LoRA and 500, 1,000 and 1,500 training steps](images/character-lora-training-comparison/card-krea2t.webp)

### Z-Image

![Z-Image: likeness chart, then the Lin photo, no LoRA and 1,000 and 1,500 training steps](images/character-lora-training-comparison/card-zimage.webp)

### Ideogram 4.6 (rank 32)

![Ideogram 4.6: likeness chart, then the Lin photo, no LoRA and 500, 1,000 and 1,500 training steps](images/character-lora-training-comparison/card-ideogram.webp)

Ideogram frames the cafe prompt closer than the other models on both seeds, so its cafe row shows fewer reading-at-table shots.

## Caveats

- One training run per setting. Two identical runs can differ by about 0.03 to 0.04 likeness, so treat smaller gaps as noise.
- The 1,500-step file is the run's final weights; 500 and 1,000 are checkpoints from the same run.
- Likeness measures the face only. It does not catch a LoRA that copies the dataset's clothes or poses; the grids do.

MOSS-Image, FLUX.2 Klein 4B and Ideogram 4.6 at rank 16 are running on the same setup and will be added here.

Per-model settings and steps: [Z-Image](z-image.md), [Krea 2](krea-2.md), [FLUX.1](flux-1.md), [FLUX.2](flux-2.md), [Ideogram 4.6](ideogram-4-6.md).
