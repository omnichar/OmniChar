# Character LoRA training comparison: FLUX.1 vs FLUX.2 Klein vs Krea 2 vs Z-Image vs MOSS-Image vs Ideogram 4.6 vs Qwen-Image 2.1

I trained character LoRAs on eight models with the same settings & scored every checkpoint for face likeness. Lin (10 photos) on all eight, Kara (41 photos) on MOSS-Image & Krea 2 Turbo.

Interactive version: [omnichar.org/research/character-lora-training](https://www.omnichar.org/research/character-lora-training).

## Settings

|               |                                                          |
| ------------- | -------------------------------------------------------- |
| Rank / alpha  | 16 / 16 (Ideogram 4.6: 32 / 32)                          |
| Learning rate | 1e-4, constant                                           |
| Resolution    | 1024px, square crops                                     |
| Batch         | 1                                                        |
| LoRA weights  | fp32 (Ideogram 4.6: bf16)                                |
| Steps         | 1,500 on Lin, 2,000 on Kara                              |
| GPU           | one NVIDIA L40S (48GB)                                   |
| Renders       | 832x1216, seeds 1 & 2, each model's own sampler settings |

## Results

Face likeness to the training photos, 0 to 1, at LoRA strength 1.0.

| Model                  | Character | No LoRA | 500  | 1,000 | 1,500 | Train time          | Peak VRAM |
| ---------------------- | --------- | ------- | ---- | ----- | ----- | ------------------- | --------- |
| FLUX.1 dev             | Lin       | 0.11    | 0.67 | 0.77  | 0.83  | 72 min              | 27.1 GB   |
| FLUX.2 Klein 9B        | Lin       | 0.12    | 0.71 | 0.74  | 0.81  | 64 min              | 21.5 GB   |
| Krea 2 Turbo           | Lin       | 0.30    | 0.81 | 0.80  | 0.79  | 240 min             | 29.2 GB   |
| Z-Image                | Lin       | 0.43    | -    | 0.79  | 0.72  | 57 min              | 15.4 GB   |
| MOSS-Image             | Lin       | 0.33    | 0.84 | 0.77  | 0.83  | 60 min              | 11.2 GB   |
| FLUX.2 Klein 4B        | Lin       | -0.02   | 0.54 | 0.57  | 0.64  | 33 min              | 10.0 GB   |
| Ideogram 4.6 (rank 32) | Lin       | 0.07    | 0.85 | 0.86  | 0.86  | 75 min              | 21.3 GB   |
| Qwen-Image 2.1         | Lin       | 0.19    | 0.77 | 0.86  | 0.85  | 79 min, 2,000 steps | 17.7 GB   |
| MOSS-Image             | Kara      | 0.23    | 0.64 | 0.74  | 0.68  | 82 min, 2,000 steps | 11.2 GB   |
| Krea 2 Turbo           | Kara      | 0.27    | 0.66 | 0.76  | 0.74  | 243 min             | 29.2 GB   |

Where a model had two Lin runs (square crops vs own aspect ratio, or fp32 vs bf16 weights), this shows the one that ended higher. Kara on MOSS-Image went on to 0.58 at 1,750 & 0.71 at 2,000. Qwen-Image 2.1 went on to 0.86 at 1,750 & 0.85 at 2,000.

## Kara: MOSS-Image vs Krea 2 Turbo

![MOSS-Image vs Krea 2 Turbo on Kara: face likeness by training steps, then a Kara training photo, no LoRA and 500, 1,000 and 1,500 steps on the evening gown prompt](images/character-lora-training-comparison/kara-moss-vs-krea2.webp)

## Lin: all eight models

![Face likeness by training steps for each model on Lin, then each model's best checkpoint next to two Lin training photos](images/character-lora-training-comparison/character-lora-comparison.webp)

## How likeness is scored

- Each render's face is found & cropped with MTCNN, then turned into a face embedding by FaceNet (InceptionResnetV1, trained on VGGFace2).
- The reference is the average embedding of all the training photos. A render's likeness is the cosine similarity between its face & that average, so higher means closer. With no LoRA, the base models score 0.2 to 0.3 on Kara.
- A checkpoint's score is the mean over all its renders: 4 to 8 prompts, seeds 1 & 2, LoRA strength 1.0. Renders where no face is found are left out & counted separately.
- Every model trained on the same settings above, except where a note below says otherwise. None were tuned for this study.
- The scoring script is `score.py` in both datasets below.

## Notes

- One run per setting. Two identical runs differ by about 0.03 to 0.04, so treat smaller gaps as noise.
- Each model renders at its own settings, so compare checkpoints within a model before comparing models.
- Krea 2 Turbo on Kara was stopped at 1,500 of 2,000 steps & rendered on seed 1 only.
- Z-Image has no 500-step renders.
- Qwen-Image 2.1 trained on its own defaults: each image at its own aspect ratio, EMA 0.98, 2,000 steps, rendered on the int8 base at 40 steps. Its per-step results are in the [Qwen-Image 2.1 guide](qwen-image-2-1.md).

## Datasets

- Kara photos, renders & scores: [inlineresearch/kara-character-lora-study](https://huggingface.co/datasets/inlineresearch/kara-character-lora-study)
- Lin photos: [inlineresearch/lin-moss-image-lora](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora)
- Lin renders & scores: [inlineresearch/lin-character-lora-study](https://huggingface.co/datasets/inlineresearch/lin-character-lora-study)

Train it yourself with the free [OmniChar app](../README.md#install) or on [OmniChar Cloud](https://cloud.omnichar.org/training/new). Per-model settings: [Z-Image](z-image.md), [Krea 2](krea-2.md), [FLUX.1](flux-1.md), [FLUX.2](flux-2.md), [MOSS-Image](moss-image.md), [Ideogram 4.6](ideogram-4-6.md), [Qwen-Image 2.1](qwen-image-2-1.md).
