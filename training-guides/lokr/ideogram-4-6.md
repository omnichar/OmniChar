# Train an Ideogram 4.6 LoKr locally

[Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) is [Ideogram](https://ideogram.ai/)'s open-weights 9.3B image model. A LoKr trains the same two kinds a LoRA does: text-to-image (characters, products, styles) and edit pairs (before and after images, with the instruction as the caption). This page covers the LoKr. The [Ideogram 4.6 LoRA guide](../ideogram-4-6.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

| Base | Resolution | Peak VRAM | Seconds per step |
| ---- | ---------- | --------- | ---------------- |
| bf16 | 1024px     | 22.7GB    | 3.69             |

Measured on one 46GB L40S with Kara's 41 captioned images, factor 8, learning rate 5e-5, 1,000 steps. Seconds a step are the whole run over its steps, model loading included. Other setups are not measured yet.

The LoRA trains on a 6GB card by keeping the blocks that don't fit in system RAM. A LoKr's smallest card is not measured yet.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  ideogram_4.6_bf16.safetensors          (or the int8 file)
  text_encoders/     qwen3vl_8b_int8_convrot.safetensors
  vae/               flux2-vae.safetensors
```

From [ideogram-ai/Ideogram-4.6-dev-Comfy](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy), the same files as the LoRA. The repo is gated: accept Ideogram's terms on Hugging Face first.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset in the Trainer's **Datasets** tab, as in the [LoRA guide](../ideogram-4-6.md#steps).
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to Ideogram 4.6, enter the settings below (turn on **Keep a LoRA at every checkpoint**) and press **Update**.
4. For an edit LoKr, set the dataset to **Control**, attach each target's before image as its reference, and set **Training mode** to **Edit pairs (before to after)**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the file is in `models/loras/`. Use **Review checkpoints** on the **Trained** tab to pick a step, load it on an Ideogram 4.6 node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                         | Value                                                                      |
| ------------------------------- | -------------------------------------------------------------------------- |
| Base                            | Ideogram 4.6 dev, bf16, or int8 for smaller cards                          |
| Base precision                  | Auto                                                                       |
| Resolution                      | 1024, or 704 on a small card                                               |
| Factor                          | 8                                                                          |
| Low-rank second factor          | Off                                                                        |
| Learning rate                   | 5e-5, the same as the Ideogram LoRA                                        |
| Steps                           | Starts at the LoRA default, 1,200. Recommended: 1,000; 500 scored the same |
| Train at each image's own shape | On (default)                                                               |
| Face detail share and EMA       | As for the LoRA                                                            |
| Save every                      | 250, with Keep a LoRA at every checkpoint on                               |
| Training mode                   | Text to image, or Edit pairs                                               |

The LoKr trains the same layers as the Ideogram 4.6 LoRA, the fused qkv layer included, which it trains as it does for a LoRA.

## Output

| Factor 8, full second factor     | Value                            |
| -------------------------------- | -------------------------------- |
| File size                        | 542 MB                           |
| Kara likeness, 500 / 1,000 steps | 0.68 / 0.69                      |
| Against a LoRA on the same set   | LoRA 0.68 / 0.75 (rank 16, 1e-4) |
| Strength to use                  | 1.0                              |

**Loads in:** Omnichar Studio (Load LoRA). ComfyUI's stock LoRA loader: every layer, 170 of 170. SwarmUI runs ComfyUI, so it loads it too. Forge: not tested.

## Licence

[Ideogram Non-Commercial Model Agreement](https://github.com/ideogram-oss/ideogram4.6/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL), as for the LoRA. A LoKr you share must ship with the licence and Ideogram's notice.
