# Train an LTX-2.5 LoRA locally

[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) is Lightricks' 22B video model. It trains on clips: a **Clip LoRA** learns look and motion, a **Control LoRA** (an IC-LoRA) learns a transform from paired reference and target clips. The soundtrack is never trained.

## What you need

|                            | L40S (48GB) |
| -------------------------- | ----------- |
| Peak VRAM, 512px           | 42.0GB      |
| Seconds per step, 512px    | 0.67        |
| Precache, 25 clips of 0.7s | 13 min      |

48GB is the floor, with under 3GB to spare. There is no 4-bit option. Startup dominates short runs: 300 steps is 3 minutes of training after 13 minutes of precache, so prefer long runs. Precache is reused on a second run over the same data.

**No GPU?** [Train it on OmniChar Cloud](https://cloud.omnichar.org/training/new?models=train-lora-ltx-2-5).

## Files

```
core/models/
  diffusion_models/  ltx-2.5-22b-dev-transformer-bf16.safetensors
```

From [Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5), plus the Gemma text encoder and VAEs the missing-models popup lists. Train on dev, the undistilled build; the LoRA then loads on all three LTX nodes.

## Steps

1. Put the files above in `core/models/`, or let the missing-models popup download them.
2. In the Trainer's **Datasets** tab, create a dataset, give it a trigger word, and drag in clips. For a Control LoRA, wire a reference clip to each item; each pair must have the same frame count.
3. Press **Auto-caption** and fix any caption that's wrong. Leave the trigger word out: it is added at training time.
4. Add a **Load Dataset** node and a **Train LoRA** node and wire them together. Open **Adjust** on Train LoRA, set **Architecture** to LTX-2.5, enter the settings below and press **Update**.
5. Press **Start**. A **Graph** node wired to the run plots the loss.
6. When it finishes, the LoRA is in `models/loras/`. It loads on all three LTX nodes; put the trigger word first in the prompt.

## Settings

| Setting       | Value                                                                      |
| ------------- | -------------------------------------------------------------------------- |
| Base          | LTX-2.5 dev (required)                                                     |
| Training mode | Clip LoRA (look and motion) or Control LoRA (reference to target)          |
| Resolution    | 512                                                                        |
| Rank / Alpha  | 16 / 16                                                                    |
| Learning rate | 1e-4                                                                       |
| Steps         | 1,500; startup dominates short runs                                        |
| Clip length   | Snaps down to 8n+1 frames at 24fps (9 minimum); the panel shows the result |
| Batch size    | 1                                                                          |

Lightricks' [dataset preparation guide](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/docs/dataset-preparation.md) applies.

## Licence

LTX-2 Community License, gated on Hugging Face: accept it with the account your token belongs to.
