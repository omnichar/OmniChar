# Fine-tune a base model locally, on your own GPU

A LoRA trains a small adapter beside a frozen base. A full fine-tune trains the base's own
transformer weights and writes a new model, the same size as the one it started from. Reach for it
when a high-rank LoRA still cannot hold a look, or when you want a house model that every prompt
starts from with no adapter to load.

Three models fine-tune, each on its own page:

<!-- Figures mirror TRAINING.md#full-fine-tune-benchmark-results and full_vram.py; change those first. -->

| Model                           | Trains from       | Card needed | Output | Measured peak     | Default learning rate |
| ------------------------------- | ----------------- | ----------- | ------ | ----------------- | --------------------- |
| [Krea 2](krea-2.md)             | RAW, bf16         | 64GB        | 26.3GB | 58.1GB on an A100 | 1e-5                  |
| [Ideogram 4.6](ideogram-4-6.md) | dev, bf16         | 48GB        | 18.6GB | 40.3GB on an L40S | 2e-6                  |
| [MOSS-Image](moss-image.md)     | SFT or Base, bf16 | 24GB        | 10.2GB | 22.5GB on an L40S | 1e-5                  |

Each starts from its bf16 file, because an int8 or 4-bit file has no full-precision weights to
train. The other models train LoRAs only, see [TRAINING.md](../../TRAINING.md).

![The Fine-tune a base model graph: Load Dataset with 10 captioned images, Caption, Fine-tune Model set to MOSS-Image, Graph and Extract LoRA, with the training settings open](../../screenshots/finetune-graph.png)

## Run one

```
[ Load Dataset ] --> [ Caption ] --> [ Fine-tune Model ] --> [ Graph ]
                                             |
                                             +--> [ Extract LoRA ]
```

1. Put the model's bf16 file and its text encoder and VAE in `models/`. Each model page lists the
   files and where to download them.
2. Add **Fine-tune a base model (graph)** from the Training section of the Add node menu. It drops
   the five nodes above, already wired. A **Fine-tune Model** node can also be added on its own; a
   Train LoRA node always trains a LoRA.
3. Load a dataset of captioned images into **Load Dataset**, or import one from Hugging Face.
4. Pick the model on **Fine-tune Model**, open **Adjust** to check the settings, and press Run. On a
   card below the minimum the Run button stays off and says why.
5. The finished model is written to `models/diffusion_models/`. Pick it in the model's Generate node
   under **Diffusion model**. **Extract LoRA** also saves the change as a rank 64 LoRA in
   `models/loras/`, about 0.3GB, that you can share or load on another build of the same model.

## Defaults

| Setting           | Default                                                  |
| ----------------- | -------------------------------------------------------- |
| Learning rate     | 1e-5, or 2e-6 for Ideogram 4.6                           |
| Steps             | 2000                                                     |
| Resolution        | 1024px                                                   |
| Warmup            | 100 steps                                                |
| Gradient clipping | 1.0                                                      |
| What trains       | The transformer blocks; embeddings and norms stay frozen |
| Optimizer         | 8-bit AdamW, stepped during the backward pass            |
| Precision         | bf16 weights with stochastic rounding                    |
| Checkpoints       | The newest two, each with optimizer state for resuming   |
| Extracted LoRA    | Rank 64                                                  |

A run uses one GPU. A checkpoint is about twice the size of the model, so leave room on disk for
two checkpoints plus the output. Stop and Resume work as they do for a LoRA.

## In OmniChar Cloud

The same three fine-tunes run in [OmniChar Cloud](https://www.omnichar.org/finetuning-base-model)
with no GPU of your own: pick a dataset, a model and a preset, see the price before you start, then
download the model or use the LoRA extracted from it in chat. Prices are on the
[pricing page](https://www.omnichar.org/pricing).

## More

- [TRAINING.md, Full fine-tune](../../TRAINING.md#full-fine-tune): what the trainer refuses, how it
  fits on one card, every setting, and the benchmark table.
- [README](../../README.md#fine-tune-a-base-model)
