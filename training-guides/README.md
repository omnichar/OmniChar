# Training guides

One page per architecture: what card it needs, which files to download, the steps, and settings that worked. Every number is measured, and each page says on which GPU.

| Model              | Maker                            | Smallest card that trains it | Guide                                  |
| ------------------ | -------------------------------- | ---------------------------- | -------------------------------------- |
| Z-Image            | Tongyi-MAI (Alibaba)             | 16GB at 512px                | [z-image.md](z-image.md)               |
| Krea 2             | Krea                             | 16GB at 512px, 4-bit base    | [krea-2.md](krea-2.md)                 |
| FLUX.1 dev         | Black Forest Labs                | 12GB, 4-bit base             | [flux-1.md](flux-1.md)                 |
| FLUX.2 klein       | Black Forest Labs                | 12GB (4B)                    | [flux-2.md](flux-2.md)                 |
| MOSS-Image         | OpenMOSS                         | 12GB                         | [moss-image.md](moss-image.md)         |
| Ideogram 4.6       | [Ideogram](https://ideogram.ai/) | 6GB, int8 base, 32GB RAM     | [ideogram-4-6.md](ideogram-4-6.md)     |
| Qwen-Image 2.1     | Qwen team (Alibaba)              | 8GB, int8 base, 24GB RAM     | [qwen-image-2-1.md](qwen-image-2-1.md) |
| MiniMax H3 (video) | MiniMax                          | 16GB, slowly                 | [minimax-h3.md](minimax-h3.md)         |
| LTX-2.5 (video)    | Lightricks                       | 48GB                         | [ltx-2-5.md](ltx-2-5.md)               |

## LoRA Training: Likeness vs steps sweep

We trained one 10-photo character on five models and scored every render for face likeness (0 to 1). Full results, grids and settings: [character LoRA training comparison](character-lora-training-comparison.md).

[![Face likeness by training steps for each model, and each model's best checkpoint next to the Lin training photos](images/character-lora-training-comparison/character-lora-comparison.webp)](character-lora-training-comparison.md)

| Model           | No LoRA | Best likeness | At                    | Training time on an L40S |
| --------------- | ------- | ------------- | --------------------- | ------------------------ |
| Ideogram 4.6    | 0.07    | 0.86          | 1,000 steps (rank 32) | 75 min                   |
| FLUX.1 dev      | 0.11    | 0.83          | 1,500 steps           | 71 min                   |
| FLUX.2 Klein 9B | 0.12    | 0.81          | 1,500 steps           | 63 min                   |
| Krea 2 Turbo    | 0.30    | 0.81          | 500 steps             | 241 min (1,500 steps)    |
| Z-Image         | 0.43    | 0.79          | 1,000 steps           | 57 min                   |

- Most models had the face by 500 steps. Z-Image peaked at 1,000 and dropped by 1,500, so keep the checkpoints.
- Strength 1.0 scored higher than 0.8 on every model rendered at both.
- These runs set the Cloud presets for Krea 2 Turbo, Z-Image and FLUX.1, and the app defaults in the next release.

MOSS-Image and FLUX.2 Klein 4B are running on the same setup and will be added.

## Full fine-tune guides

A full fine-tune trains every weight of the base and writes a new model. Three models support it:

| Model        | Trains from       | Card needed | Guide                                                    |
| ------------ | ----------------- | ----------- | -------------------------------------------------------- |
| Krea 2       | RAW, bf16         | 64GB        | [finetuning/krea-2.md](finetuning/krea-2.md)             |
| Ideogram 4.6 | dev, bf16         | 48GB        | [finetuning/ideogram-4-6.md](finetuning/ideogram-4-6.md) |
| MOSS-Image   | SFT or Base, bf16 | 24GB        | [finetuning/moss-image.md](finetuning/moss-image.md)     |

Start with the [fine-tuning overview](finetuning/README.md).

## LoKr guides

A LoKr is a LyCORIS adapter that stores each layer's change as a Kronecker product. Pick it when a LoRA is not holding a face or a fine texture. All nine models train one, from the **Train LoKr** node: [what it is and when to pick it](lokr/README.md).

| Model          | Guide                                            |
| -------------- | ------------------------------------------------ |
| Z-Image        | [lokr/z-image.md](lokr/z-image.md)               |
| Krea 2         | [lokr/krea-2.md](lokr/krea-2.md)                 |
| FLUX.1 dev     | [lokr/flux-1.md](lokr/flux-1.md)                 |
| FLUX.2 klein   | [lokr/flux-2.md](lokr/flux-2.md)                 |
| MOSS-Image     | [lokr/moss-image.md](lokr/moss-image.md)         |
| Ideogram 4.6   | [lokr/ideogram-4-6.md](lokr/ideogram-4-6.md)     |
| Qwen-Image 2.1 | [lokr/qwen-image-2-1.md](lokr/qwen-image-2-1.md) |
| MiniMax H3     | [lokr/minimax-h3.md](lokr/minimax-h3.md)         |
| LTX-2.5        | [lokr/ltx-2-5.md](lokr/ltx-2-5.md)               |

## How the LoRA guides run

Every guide uses the same Trainer graph: **Load Dataset** into **Train LoRA**, with the settings in the node's Adjust panel. [TRAINING.md](../TRAINING.md) covers the Trainer itself: datasets, checkpoint review, stop and resume, and the full benchmark tables.
