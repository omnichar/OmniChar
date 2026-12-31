# Train an LTX-2.5 LoKr locally

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) is Lightricks' 22B video model. A LoKr trains the same two kinds a LoRA does: a **Clip LoKr** learns look and motion, a **Control LoKr** learns a transform from paired reference and target clips. The soundtrack is never trained. This page covers the LoKr. The [LTX-2.5 LoRA guide](../ltx-2-5.md) has the dataset advice and the LoRA numbers; [what a LoKr is](README.md).

## What you need

|                         | 48GB card |
| ----------------------- | --------- |
| Peak VRAM, 512px        | 42.0GB    |
| Seconds per step, 512px | 0.80      |

The LoRA already needs 48GB with under 3GB to spare, and there is no 4-bit option. A LoKr at factor 8 peaks at 42.0GB, the same as the LoRA, so it fits a 48GB card the same way. Measured on one 46GB L40S with 1-second clips at 512px in a 30-step check run, so seconds a step are the training loop's median.

**No GPU?** [Train it on Omnichar Cloud](https://cloud.omnichar.org/lokr).

## Files

```
core/models/
  diffusion_models/  ltx-2.5-22b-dev-transformer-bf16.safetensors
```

From [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), plus the Gemma text encoder and VAEs the missing-models popup lists: the same files as the LoRA. Train on dev, the undistilled build.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. Build and caption a dataset of clips in the Trainer's **Datasets** tab, as in the [LoRA guide](../ltx-2-5.md#steps). For a Control LoKr, wire a reference clip to each item; each pair must have the same frame count.
3. Add **Train LoKr** from the Training section of the Add node menu and wire **Load Dataset** into it. Open **Adjust**, set **Architecture** to LTX-2.5, enter the settings below and press **Update**.
4. Press **Start**. A **Graph** node wired to the run plots the loss.
5. When it finishes, the file is in `models/loras/`. Load it on an LTX node with **Load LoRA** and put the trigger word first in the prompt.

## Settings

| Setting                | Value                                                                      |
| ---------------------- | -------------------------------------------------------------------------- |
| Base                   | LTX-2.5 dev (required)                                                     |
| Training mode          | Clip (look and motion) or Control (reference to target)                    |
| Resolution             | 512                                                                        |
| Factor                 | 8                                                                          |
| Low-rank second factor | Off                                                                        |
| Learning rate          | 5e-5                                                                       |
| Steps                  | Starts at the LoRA default, 1,500. no LoKr-specific run yet                |
| Clip length            | Snaps down to 8n+1 frames at 24fps (9 minimum); the panel shows the result |

The LoKr trains the same layers as the LTX-2.5 LoRA.

## Output

| Factor 8, full second factor | Value     |
| ---------------------------- | --------- |
| File size                    | 806 MB    |
| Works on all three LTX nodes | Measuring |

**Loads in:** Omnichar Studio (Load LoRA), ComfyUI (the stock LoRA loader patches all 480 layers) and SwarmUI, which runs ComfyUI. Forge: not tested.

## Licence

LTX-2 Community License, gated on Hugging Face: accept it with the account your token belongs to.
