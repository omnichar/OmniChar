# Train a Qwen-Image 2.1 LoKr locally

[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) is the Qwen team's 7.1B single-stream image model. A LoKr trains the same two kinds a LoRA does: text-to-image (characters, products, styles) and edit pairs (before and after images, with the instruction as the caption). This page covers the LoKr. The [Qwen-Image 2.1 LoRA guide](../qwen-image-2-1.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

Built with Qwen.

## What you need

| Base | Resolution | Second factor     | Peak VRAM | Seconds per step |
| ---- | ---------- | ----------------- | --------- | ---------------- |
| bf16 | 1024px     | Full (default)    | 18.1GB    | 2.17             |
| int8 | 1024px     | Full (default)    | 11.5GB    | 2.41             |
| int8 | 1024px     | Low-rank, rank 16 | 10.4GB    | 2.41             |

Measured on one 46GB L40S, factor 8, learning rate 5e-5. The bf16 row is a 1,000-step run over its steps, loading included, where a rank 16 LoRA took 2.35 seconds a step and peaked at 17.7GB. The int8 rows are the median training step of a short run, where the LoRA took 2.49. Either way a LoKr costs about what a LoRA does.

The LoRA trains on an 8GB card by keeping the blocks that don't fit in system RAM. A LoKr's smallest card is not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  qwen_image_2.1_bf16.safetensors          (the training base)
                     qwen_image_2.1_int8_convrot.safetensors  (the build the node runs)
  text_encoders/     qwen3vl_8b_int8_convrot.safetensors
  vae/               qwen_image_2.1_vae_bf16.safetensors
```

From [Comfy-Org/Qwen-Image-2.1](https://huggingface.co/Comfy-Org/Qwen-Image-2.1), the same files as the LoRA. The turbo builds generate, but you don't train on them.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../qwen-image-2-1.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to Qwen-Image 2.1, enter the settings below (turn on **Keep a LoRA at every checkpoint**) and press **Update**.
4. For an edit LoKr, set the dataset to **Control**, attach each target's before image as its reference, and set **Training mode** to **Edit pairs (before to after)**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the file is in `models/loras/`. Use **Review checkpoints** on the **Trained** tab to pick a step, wire it into the Qwen-Image 2.1 node's LoRA input and put the trigger word first in the prompt. A turbo-build check for the LoKr is not run yet.

## Settings

| Setting                         | Value                                                         |
| ------------------------------- | ------------------------------------------------------------- |
| Base                            | Qwen-Image 2.1, bf16 (recommended), or int8 for smaller cards |
| Base precision                  | Auto                                                          |
| Resolution                      | 1024                                                          |
| Factor                          | 8                                                             |
| Low-rank second factor          | Off                                                           |
| Learning rate                   | 5e-5                                                          |
| Steps                           | 1,000                                                         |
| Train at each image's own shape | On                                                            |
| Face detail share and EMA       | As for the LoRA                                               |
| Save every                      | 250, with Keep a LoRA at every checkpoint on                  |
| Training mode                   | Text to image, or Edit pairs                                  |

The LoKr trains the same layers as the Qwen-Image 2.1 LoRA.

## Output

| Factor 8, full second factor                         | Value                                                       |
| ---------------------------------------------------- | ----------------------------------------------------------- |
| File size                                            | 436 MB, or 21 MB with the low-rank second factor at rank 16 |
| Kara likeness, 500 / 1,000 / 1,500 steps             | 0.66 / 0.77 / 0.77                                          |
| A rank 16 LoRA on the same set, 1e-4, at 1,000 steps | 0.72                                                        |

**Loads in:** Omnichar Studio (Qwen-Image 2.1 node's LoRA input). ComfyUI's stock LoRA loader: every layer, 224 of 224, including the fused gate and up projections. SwarmUI runs ComfyUI, so it loads it too. Forge: not tested.

## Licence

Qwen-Image 2.1 is under the [Qwen Research License Agreement](https://huggingface.co/Qwen/Qwen-Image-2.1): non-commercial research use. A LoKr you train on it inherits that licence. Omnichar is not affiliated with or endorsed by Qwen.
