# Train a LoKr locally, on your own GPU

A LoKr is a [LyCORIS](https://github.com/KohakuBlueleaf/LyCORIS) adapter. Where a LoRA stores each
layer's change as two thin matrices, a LoKr stores it as the Kronecker product of two small ones,
`kron(w1, w2)`. For a 3072x3072 layer at factor 8 it trains an 8x8 block and a 384x384 block:
147,520 weights, about what a rank-24 LoRA holds on that layer.

LyCORIS recommends it when a LoRA does not learn a subject well enough.
[Fizgig](https://github.com/shootthesound/Fizgig) ships it with factor 8 and learning rate 5e-5,
and Omnichar starts from the same two numbers.

## When to pick it

- **Pick a LoKr** when a LoRA at a sensible rank is not holding a face or a fine texture.
- **Pick a LoRA** when file size or the widest app compatibility matters most.

Fizgig puts a LoKr at about 20% more time per step than a LoRA. Ours trains at a LoRA's speed:
2.17 against 2.35 seconds a step on Qwen-Image 2.1, 9.56 against 9.68 on Krea 2, because the
Kronecker product runs in bf16 while the two factors stay in fp32. At factor 8 the file is 2.6 to 3.2
times a rank-16 LoRA (436 against 168 MB on Qwen-Image 2.1); the low-rank second factor brings it down
to about 20 MB.

## Run one

```
[ Load Dataset ] --> [ Caption ] --> [ Train LoKr ] --> [ Graph ]
```

1. Put the model's files in `core/models/`. Each model page links the LoRA guide that lists them;
   a LoKr needs the same files.
2. Add **Train LoKr** from the Training section of the Add node menu, directly below **Train LoRA**.
3. Wire a **Load Dataset** node into it. Build and caption the dataset as for a LoRA:
   [CAPTIONING.md](../../CAPTIONING.md).
4. Open **Adjust**, set **Architecture**, check the settings below and press **Update**.
5. Press **Start**. The node runs like Train LoRA: Start, Stop and Resume, the live log and loss,
   and snapshots if **Keep a LoRA at every checkpoint** is on.
6. The finished file is in `models/loras/`. A **Load LoRA** node lists it beside your LoRAs.

## Settings

The Adjust sidebar is the LoRA trainer's, with **Rank** and **Alpha** replaced by these:

| Setting                | Default      | What it does                                                                                                                         |
| ---------------------- | ------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| Factor                 | 8            | Size of the small block. 4 is the largest adapter, closest to a full fine-tune; 8 is recommended; 16 is smallest.                    |
| Low-rank second factor | Off          | Off trains both blocks in full, as Fizgig does. On splits the large block into a low-rank pair: a smaller file and a weaker adapter. |
| Rank                   | 16           | Only with the low-rank second factor on. 1 to 128.                                                                                   |
| Alpha                  | Same as rank | Only with the low-rank second factor on.                                                                                             |
| Learning rate          | 5e-5         | Against 1e-4 for a LoRA; 1e-4 on Krea 2 RAW (5e-5 is also Ideogram 4.6's LoRA rate).                                                 |
| Steps                  | 1,000        | Held on the seven image models; 2,000 on Krea 2 RAW. Z-Image was still improving at 1,000; see its page.                             |

Under **Factor** the panel shows what it resolves to on a 3072-wide layer, so you see the size
before you train:

| Factor | Blocks on a 3072x3072 layer | Weights | About the same as |
| ------ | --------------------------- | ------- | ----------------- |
| 4      | 4x4 and 768x768             | 589,840 | rank-96 LoRA      |
| 8      | 8x8 and 384x384             | 147,520 | rank-24 LoRA      |
| 16     | 16x16 and 192x192           | 37,120  | rank-6 LoRA       |

Every other setting works as it does for a LoRA: steps, resolution, LoRA scope, caption dropout,
train at each image's own shape, LR schedule, snapshots, clip length on the video models, control
pairs on LTX-2.5, Ideogram 4.6 and Qwen-Image 2.1, and face detail share and EMA on Ideogram 4.6 and
Qwen-Image 2.1. See [TRAINING.md](../../TRAINING.md#lokr).

## Base precision

A LoKr trains on the same bases a LoRA does: bf16, int8 ConvRot or 4-bit (NF4), with the same
**Base precision** choices per model. Only the frozen base is quantized. The two factors train in
fp32.

## The file

- A `.safetensors` in `models/loras/`, with the standard LyCORIS keys: `lokr_w1` and `lokr_w2`, or
  `lokr_w2_a` and `lokr_w2_b` when the second factor is low-rank, plus `alpha`.
- The key prefix is the one that model's LoRA export uses, so the file goes in the same loader slot
  as a LoRA.
- The scale is folded into the weights, so every loader applies the same strength.
- The metadata says `ss_network_module=lycoris.kohya` and records the factor and rank.

## Where it loads

- **Omnichar Studio:** the Load LoRA node, on every model below.
- **ComfyUI:** the stock LoRA loader patches every layer on all nine models, from 123 on FLUX.2
  klein 9B to 421 on FLUX.1 dev among the image models, 157 on MiniMax H3 and 480 on LTX-2.5.
- **SwarmUI:** runs ComfyUI, so it loads the same files.
- **diffusers:** 0.39 does not load our Z-Image LoKr. Not a supported path.
- **Forge:** not tested.

Each model page has a **Loads in** line.

## By model

All nine trainable models train a LoKr, on the same layers as their LoRA, with two exceptions noted
in the table. Image models measured at 1024px on one 46GB L40S with Kara's 41 images, factor 8, bf16
base unless noted. Seconds a step are the whole run over its steps, model loading included.

| Model                           | Base files from                    | Peak VRAM      | s/step    | File at factor 8 | Guide                                  |
| ------------------------------- | ---------------------------------- | -------------- | --------- | ---------------- | -------------------------------------- |
| Z-Image                         | [LoRA guide](../z-image.md)        | 15.6GB         | 2.28      | 376 MB           | [z-image.md](z-image.md)               |
| Krea 2                          | [LoRA guide](../krea-2.md)         | 29.3GB (4-bit) | 9.56      | 621 MB           | [krea-2.md](krea-2.md)                 |
| FLUX.1 dev                      | [LoRA guide](../flux-1.md)         | 27.3GB         | 2.85      | 539 MB           | [flux-1.md](flux-1.md)                 |
| FLUX.2 klein                    | [LoRA guide](../flux-2.md)         | 21.9GB (9B)    | 2.66      | 448 MB (9B)      | [flux-2.md](flux-2.md)                 |
| MOSS-Image                      | [LoRA guide](../moss-image.md)     | 11.2GB (int8)  | 2.49      | 297 MB           | [moss-image.md](moss-image.md)         |
| Ideogram 4.6 (fused qkv trains) | [LoRA guide](../ideogram-4-6.md)   | 22.7GB         | 3.69      | 542 MB           | [ideogram-4-6.md](ideogram-4-6.md)     |
| Qwen-Image 2.1                  | [LoRA guide](../qwen-image-2-1.md) | 18.1GB         | 2.17      | 436 MB           | [qwen-image-2-1.md](qwen-image-2-1.md) |
| MiniMax H3 (video, skips q/k/v) | [LoRA guide](../minimax-h3.md)     | 16.8GB (512px) | 2.04 loop | 878 MB           | [minimax-h3.md](minimax-h3.md)         |
| LTX-2.5 (video)                 | [LoRA guide](../ltx-2-5.md)        | 42.0GB (512px) | 0.80 loop | 806 MB           | [ltx-2-5.md](ltx-2-5.md)               |

## In Omnichar Cloud

The sidebar has **Train LoKr** below **Train LoRA**, with the same datasets, presets, test and
publish flow: [cloud.omnichar.org/lokr](https://cloud.omnichar.org/lokr). A LoKr is priced from its LoRA twin's step time, so it costs about the same as the LoRA.
The MCP server and the REST API take the same `train-lokr-<model>` slugs; see the
[API docs](https://docs.omnichar.org/api/lora-training#lokr).

## More

- [TRAINING.md, LoKr](../../TRAINING.md#lokr)
- [LoRA training guides](../README.md)
- [Fine-tune a base model](../finetuning/README.md), for when even a LoKr cannot hold a look
