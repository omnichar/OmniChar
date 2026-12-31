<div align="center">

# Omnichar Studio

**Train character LoRAs across models, packaged as one .char.**

Build a character once and keep the same face, body, clothes and voice across shots and models.
Generate locally on your own GPU with a built-in LoRA trainer, in ComfyUI, or with hosted models.

[**Try it in your browser**](https://cloud.omnichar.org) ·
[**Install locally**](#install) ·
[**ComfyUI node**](https://github.com/omnichar/ComfyUI-Omnichar) ·
[**SwarmUI**](https://github.com/omnichar/SwarmUI-Omnichar) ·
[**Training guides**](training-guides/README.md) ·
[**Getting started**](https://www.omnichar.org/getting-started) ·
[**Workflows**](https://www.omnichar.org/workflows)

[![Website][website-shield]][website-url]
[![License: GPLv3][license-shield]][license-url]
[![Python 3.11+][python-shield]][python-url]
[![Latest release][release-shield]][release-url]
<br>
[![Discord][discord-shield]][discord-url]
[![Reddit][reddit-shield]][reddit-url]

<img width="1590" alt="Building a .char from two photos and generating the same woman with FLUX.2 on the node canvas" src="https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/hero.webp" />

</div>

[website-shield]: https://img.shields.io/badge/Website-omnichar.org-blue?style=flat
[website-url]: https://www.omnichar.org
[license-shield]: https://img.shields.io/badge/License-GPLv3-blue?style=flat
[license-url]: LICENSE
[python-shield]: https://img.shields.io/badge/Python-3.11%2B-blue?style=flat&logo=python&logoColor=white
[python-url]: https://www.python.org/downloads/
[release-shield]: https://img.shields.io/github/v/release/omnichar/OmniChar?style=flat&label=Release&color=blue
[release-url]: ../../releases/latest
[discord-shield]: https://img.shields.io/badge/Discord-Join%20the%20community-5865F2?logo=discord&logoColor=white&style=flat
[discord-url]: https://discord.gg/cSUS88VdY9
[reddit-shield]: https://img.shields.io/badge/Reddit-r%2Fomnichar-FF4500?logo=reddit&logoColor=white&style=flat
[reddit-url]: https://www.reddit.com/r/omnichar/

## Features

- **[LoRA training](#train-a-lora)** on 9 models, image & video. Ideogram 4.6 trains on a 6GB card.
- **[LoKr training](training-guides/lokr/README.md)** on the same 9 models, for when a LoRA won't hold a face or a fine texture.
- **[Full fine-tune](#fine-tune-a-base-model)** for Krea 2, Ideogram 4.6 & MOSS-Image.
- **[Characters](#characters):** one `.char` file holds the face, body, clothes & voice, & every take gets a continuity score.
- **[Auto-captioning](CAPTIONING.md#auto-captioning)** with Florence-2 or BLIP, as a sentence or as tags.
- **[Checkpoint review](TRAINING.md#checkpoint-review)** renders every snapshot side by side & scores the face, so you pick the step before it overcooks.
- **[Video with sound](#generate)** from MiniMax H3 & LTX-2.5, both trainable on clips.
- **[ComfyUI & SwarmUI](#comfyui-and-swarmui)** read the same `.char`.
- **[Omnichar Cloud](#omnichar-cloud)** trains without a GPU, & an MCP server lets Claude drive your characters.

## Supported models

<!-- The VRAM column mirrors TRAINING.md#benchmark-results and the fine-tune column full_vram.py; change those first. -->

| Model                                                                       | Train | Generate | Trains on a 16GB card   | Full fine-tune                                               | Guide                                      |
| --------------------------------------------------------------------------- | ----- | -------- | ----------------------- | ------------------------------------------------------------ | ------------------------------------------ |
| [FLUX.2](https://bfl.ai/blog/flux-2) (klein Base 4B / 9B)                   | yes   | yes      | yes, ~8.6GB             | no                                                           | [guide](training-guides/flux-2.md)         |
| [FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-dev) dev (4-bit)   | yes   | yes      | yes, ~10.4GB            | no                                                           | [guide](training-guides/flux-1.md)         |
| [Krea 2](https://www.krea.ai/) (RAW, 4-bit)                                 | yes   | yes      | yes, ~11.9GB            | [yes, 64GB card](training-guides/finetuning/krea-2.md)       | [guide](training-guides/krea-2.md)         |
| [MOSS-Image](https://github.com/OpenMOSS/MOSS-Image) (int8 ConvRot)         | yes   | yes      | yes, ~6.5GB             | [yes, 24GB card](training-guides/finetuning/moss-image.md)   | [guide](training-guides/moss-image.md)     |
| [Ideogram 4.6](https://ideogram.ai/) dev (int8 ConvRot)                     | yes   | yes      | yes, ~11.0GB; 6GB works | [yes, 48GB card](training-guides/finetuning/ideogram-4-6.md) | [guide](training-guides/ideogram-4-6.md)   |
| [Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1) (int8 ConvRot) | yes   | yes      | yes, ~11.2GB; 8GB works | no                                                           | [guide](training-guides/qwen-image-2-1.md) |
| Z-Image Turbo                                                               | yes   | yes      | yes, ~13.4GB            | no                                                           | [guide](training-guides/z-image.md)        |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) (video, sound)    | yes   | yes      | yes but slowly, ~12.7GB | no                                                           | [guide](training-guides/minimax-h3.md)     |
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (video, sound)         | yes   | yes      | no, wants 48GB          | no                                                           | [guide](training-guides/ltx-2-5.md)        |
| Hosted models (API Nodes)                                                   | no    | yes      | no GPU needed           | no                                                           | n/a                                        |

Those are training peaks at 512px, except Ideogram 4.6 at 704px, which keeps the blocks a card
cannot hold in system RAM and so trains in 4.0GB on a 6GB card. Training is cheaper than
generating, and a LoRA trained at 512 applies at any generation resolution. On a 16GB card H3
moves its text encoder to the CPU, which is why it costs the least VRAM and the most time, and it
wants 64GB of system RAM to do that. Not every row has been run on a 16GB card, and
[Benchmark results](TRAINING.md#benchmark-results) says which were measured and which are
interpolated, alongside the full per-card matrix and timings.

[![Character LoRA trained on five models: face likeness by training steps, and each model's best render](training-guides/images/character-lora-training-comparison/character-lora-comparison.webp)](training-guides/character-lora-training-comparison.md)

One character, 10 photos, five models, every render scored for likeness: [see how each model learns a face](training-guides/character-lora-training-comparison.md).

## Install

You need [Python 3.11+](https://python.org). The web UI ships as a Python package, so there is no
Node step. `--install --extra all` installs everything: the engine, the model runtime, the trainer
and the UI.

**macOS / Linux:**

```bash
git clone https://github.com/omnichar/OmniChar
cd OmniChar/core
./webui.sh --install --extra all
./webui.sh                         # http://127.0.0.1:8848
```

**Windows** (use `webui.bat`; `webui.sh` is a bash script and will not run in PowerShell):

```powershell
git clone https://github.com/omnichar/OmniChar
cd OmniChar/core
.\webui.bat --install --extra all
.\webui.bat

rem If the CUDA build is wrong for your card, name the index yourself:
.\webui.bat --install --extra all --torch-index cu130
```

On NVIDIA, `--install` reads your GPU's compute capability and pulls the matching CUDA build of
PyTorch, RTX 50-series included. Everything lands in `core/.venv`, which Omnichar owns; an
environment already activated in your shell is never touched. Re-running `--install` is safe, and
it is also how you update: it upgrades the prebuilt web UI package, so `git pull` followed by
`--install` moves both halves forward.

Both versions are printed at launch, and Omnichar checks PyPI once a day in the background and
says so when either half is behind:

```
Versions: omnichar-core 1.3.50, omnichar-frontend 1.3.49
UPDATE AVAILABLE: omnichar-frontend 1.3.49 -> 1.3.50
  Update with: ./webui.sh --install  (or: pip install -U omnichar-frontend)
```

Set `INLINE_NO_UPDATE_CHECK=1` to skip the check.

Prefer pip? `pip install -r requirements.txt` from the repo root installs the whole app from PyPI,
then run `inline-studio`.

[**No GPU? Train LoRAs in Omnichar Cloud →**](https://cloud.omnichar.org/training)

<details>
<summary><b>Hardware support, RTX 50-series, AMD ROCm, Apple Silicon</b></summary>

What has been run, and what has a code path nobody has verified:

| Hardware                | Status                                                                                           | Extra steps                                                                                    |
| ----------------------- | ------------------------------------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------- |
| **NVIDIA, Linux**       | **Tested**, Z-Image Turbo 1024² on a T4 (16GB); Krea 2 1024² and LoRA training on an L40S (48GB) | None                                                                                           |
| **NVIDIA, Windows**     | Supported                                                                                        | PyPI's default torch is CPU-only on Windows, so `--install` picks the CUDA build for your card |
| **Apple Silicon (MPS)** | Code path exists, **untested**                                                                   | None. No int8 quantising on MPS, so a model must fit unified memory; ComfyUI int8 loads        |
| **AMD (ROCm), Linux**   | **Untested**, reports welcome                                                                    | Needs a ROCm build of PyTorch, see below                                                       |
| **AMD (ROCm), Windows** | **Untested**, reports welcome                                                                    | Needs AMD's own PyTorch wheels (pytorch.org has none for Windows), see below                   |
| **CPU only**            | Works, very slow                                                                                 | `./webui.sh --cpu`                                                                             |

#### RTX 50-series (Blackwell)

RTX 50-series cards are compute capability `sm_120`, and no wheel built for CUDA 12.4 or 12.6 has
kernels for them. `--install` reads the capability off the driver and picks `cu130`, so a plain
`.\webui.bat --install --extra all` is all you need.

**Old driver?** CUDA 13 needs driver R580 or newer. If yours predates it, `--install` picks `cu128`
and says so: cu128 still has `sm_120` but is frozen at torch 2.11 and will never update, so update
the driver when you can.

`--torch-index` takes a short name (`cu130`, `cu128`, `cu126`), a full index URL, or `cpu`. Naming it
explicitly also **replaces** an already-installed torch, which a plain re-run will not do, so you
rarely need `--recreate`. `INLINE_TORCH_INDEX` does the same thing.

Not sure what you have? `.\webui.bat --print-torch-index` prints what the driver reported and which
index would be used, and installs nothing. That one line is what to paste into a bug report.

#### AMD (ROCm)

Nobody has verified this yet, so treat it as a starting point. Install normally **first**, then
replace PyTorch, so nothing can overwrite your ROCm build afterwards:

```bash
cd core
./webui.sh --install --extra runtime

# Pick the index matching YOUR ROCm version: https://pytorch.org/get-started/locally/
uv pip install --python .venv/bin/python --force-reinstall \
  --index-url https://download.pytorch.org/whl/rocm6.2 torch

# hip should print a version, not None
.venv/bin/python -c "import torch; print(torch.cuda.is_available(), torch.version.hip)"
```

**Windows:** pytorch.org publishes no ROCm wheels for Windows, so a short name like `gfx1201` or
`rocm6.4` is refused. AMD publishes its own index per GPU family; pass its full URL. For an
RX 9000-series card (gfx1200/gfx1201):

```bat
.\webui.bat --install --extra all --torch-index https://rocm.nightlies.amd.com/v2/gfx120X-all/
```

Do not run `uv sync` or pass `--recreate` afterwards; both put the PyPI torch back over your ROCm
build. The dtype heuristics key off NVIDIA compute capability, which is meaningless on RDNA and
CDNA, so [open an issue](https://github.com/omnichar/OmniChar/issues) either way.

#### Generation VRAM, so you can judge before downloading

Krea 2 is 26GB on disk and generation peaks near 36GB at 1024, so a 40GB card is the practical floor
for **inference**. Training is far cheaper, see the table above. Z-Image Turbo is the low-VRAM path
for generation: it is distilled to run CFG-free, so 1024² fits in about 11.5GB.

</details>

<details>
<summary><b>Command-line options</b></summary>

`webui.sh` (macOS/Linux) and `webui.bat` (Windows) map friendly flags onto the engine's `INLINE_*`
environment variables. `core/main.py` takes the same flags. Run `--help` for the full list.

| Flag                  | Env var                  | What it does                                                 |
| --------------------- | ------------------------ | ------------------------------------------------------------ |
| `--listen`            | `INLINE_HOST=0.0.0.0`    | Bind all interfaces so other machines can reach it           |
| `--port N`            | `INLINE_PORT`            | Port to serve on (default 8848)                              |
| `--models-dir PATH`   | `INLINE_MODELS_DIR`      | Where weights are scanned from (default `./models`)          |
| `--data-dir PATH`     | `INLINE_DATA_DIR`        | Where runs and takes are written                             |
| `--lowvram`           | `INLINE_PROFILE=lowvram` | Tight-VRAM profile (tiling, slicing, int8)                   |
| `--cpu`               | `INLINE_PROFILE=cpu`     | Force CPU generation                                         |
| `--vram-budget GB`    | `INLINE_VRAM_BUDGET_GB`  | Treat the GPU as having GB of usable VRAM                    |
| `--multi-gpu [SPEC]`  | `INLINE_PARALLEL`        | Split one image's denoise across GPUs; auto with 2+ GPUs     |
| `--torch-index WHICH` | `INLINE_TORCH_INDEX`     | With `--install`, override the PyTorch wheel index           |
| `--print-torch-index` | n/a                      | Print the GPU probe and chosen index, then exit              |
| `--extra NAME`        | n/a                      | Add an install extra: `runtime`, `server`, `training`, `all` |
| `--recreate`          | n/a                      | Rebuild `.venv` from scratch                                 |
| `--dev` / `--rebuild` | n/a                      | Live-reload dev loop / force a fresh SPA build               |

**From source (UI development):** build the SPA with `npm ci && npm run build:spa`, then serve it
with `cd core && uv run python main.py --front-end-root ../dist-web`. Or `./webui.sh --dev` for
Vite HMR on `:5173`.

</details>

<a id="comfyui-custom-node"></a>

## ComfyUI and SwarmUI

A `.char` is not tied to this app. The
[ComfyUI custom node](https://github.com/omnichar/ComfyUI-Omnichar) reads the same file, so a
character built here applies on a ComfyUI graph, and one built there opens in the Characters
panel.

Workflows: [build a `.char`](https://github.com/omnichar/ComfyUI-Omnichar/blob/main/workflows/character_encode.json),
[FLUX.2 Klein 9B](https://github.com/omnichar/ComfyUI-Omnichar/blob/main/workflows/flux_klein_9b_image_char.json),
[MiniMax H3](https://github.com/omnichar/ComfyUI-Omnichar/blob/main/workflows/minimax_h3_char_video.json).

In [SwarmUI](https://github.com/omnichar/SwarmUI-Omnichar) you pick a `.char` on the Generate tab &
Swarm sends the references as prompt images, puts the description in the prompt & applies the LoRA.
it runs free on your own GPU, with no custom ComfyUI nodes & no account. to train in Swarm, there's
[SwarmUI-Omnichar-Trainer](https://github.com/omnichar/SwarmUI-Omnichar-Trainer).

## Characters

Getting the same person across shots normally means training a LoRA for each one, or re-wiring the
same reference photos into every node by hand. Build a character once instead, then pick it from a
dropdown.

[![Body, face, shirt and jeans wired in as separate references on the canvas, and the same person generated walking a street in that outfit](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/char-mm-poster.webp)](https://www.omnichar.org/workflows/minimax-h3-guided-consistent-characters-via-reference-identity-face-body-cloths)

[**Workflow: Minimax H3. Consistent face, body & cloths via reference identity →**](https://www.omnichar.org/workflows/minimax-h3-guided-consistent-characters-via-reference-identity-face-body-cloths)

Drop in a photo or two and Omnichar compiles a **`.char`**: one portable file holding your
references and an identity fingerprint. Describe the scene, and the references carry the likeness.
On MiniMax H3 the same person moves and speaks, in video with sound. Every take comes back with a
continuity score out of 100, so drift shows up as a number. On a clip the score carries the worst
frame and the second it happened, so a dip cannot hide behind an average.

- **FLUX.2** applies a character with no training at all. The references ride in the prompt's token
  sequence, so picking one costs nothing but the render.
- **Krea 2** and **MOSS-Image** have no reference channel, so each trains a small adapter for the
  character once, then reuses it on every render.
- **MiniMax H3** does both. Reference to Video reads the references directly, and its other three
  nodes have no reference channel, so they take a trained adapter instead.
- **Hosted models** take a character too. Wire one into Nano Banana Pro or MiniMax H3 Reference to
  Video on fal and the references and locked description go out with the request, the same as on a
  local node.

Not every hosted model will take a face. Seedance 2.0 rejects any reference image with one in it, so
a character reaches it as build and wardrobe only. The node says so before you run, rather than
after you have paid for a video of somebody else.

[**How characters work, in detail →**](https://www.omnichar.org/characters)

## Train a LoRA

Train on your own images, or on short video clips, on your own GPU with no cloud step. The training
nodes sit on the same canvas as everything else: wire them up, press Start, watch it run. The
finished `.safetensors` lands in `models/loras/`, where the LoRA loader node picks it up, so you can
generate with it straight away.

No GPU? [Train in Omnichar Cloud](https://www.omnichar.org/lora-training/cloud): the same trainer in your
browser, up to four base models at once, with auto-captioning and every checkpoint kept if you ask,
priced before you start.

![The Trainer canvas: the Lin dataset's 10 photos in the Datasets panel, wired Load Dataset to Caption to Train LoRA to Graph, with the training settings open and Keep a LoRA at every checkpoint ticked](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/lora-trainer-2026-12.webp)

```
[ Load Dataset ] --> [ Caption ] --> [ Train LoRA ] --> [ Graph ]
                                          |
                                          +--> Resources (VRAM monitor)
```

Hyperparameters sit behind an Adjust button, so the node face stays a status surface. MiniMax H3
trains on stills for look and style, or on clips to learn motion as well, and one dataset can hold
both. LTX-2.5 trains on clips, and can also learn a transform between a reference clip and a target
one, which upstream calls an IC-LoRA.

The image models train on stills. **FLUX.1** trains on dev - it is guidance-distilled rather than
step-distilled, so it is its own training base and needs no adapter, and 4-bit puts it on a 12GB
card at 512px. **FLUX.2** trains on a klein Base build, 4B or 9B, and the adapter still loads on the
distilled build afterwards. **MOSS-Image** trains through its int8 ConvRot file as stored, so the
5.4GB base needs about 6.5GB at 512px. **Ideogram 4.6** trains text-to-image LoRAs and editing
LoRAs from before and after pairs, on any card from 6GB up. **Qwen-Image 2.1** trains the same two
kinds, on its guidance-distilled base with no adapter. **Krea 2**, **Z-Image**, **MOSS-Image**,
**Ideogram 4.6** and **Qwen-Image 2.1** are covered in TRAINING.md.

### Dataset & captions

drop your images on the **Datasets** tab & give them a trigger word. the Caption node writes captions
locally with Florence-2 or BLIP, as a sentence or as comma tags, for free. read them before you
train & cut anything that describes the face, so the LoRA learns it instead.
[CAPTIONING.md](CAPTIONING.md) covers what a caption should say.

### Settings

- **Aspect buckets:** each still trains at its own shape instead of a square crop, up to 2:1, never more pixels than the square. off by default, on for Ideogram 4.6. [options](TRAINING.md#dataset-and-adapter-options)
- **LR schedule:** constant, cosine, or cosine with warm restarts.
- **fp32 LoRA weights** on every model since 1.3.50, so late small steps still land. [why](TRAINING.md#base-precision)

### Checkpoints

tick **Keep a LoRA at every checkpoint** & you get a usable LoRA at every save point. when the run
ends, **Review checkpoints** renders each one on the same prompts & seed, scores the face & marks the
best column. stop a run whenever you want, Resume picks up from the same step.
[Checkpoint review](TRAINING.md#checkpoint-review) · [stop and resume](TRAINING.md#stop-and-resume)

### Which model to train

i trained one character on five models & scored every render. most had the face by 500 steps, &
Z-Image got worse after 1,000, so keep the checkpoints. the
[training guides](training-guides/README.md) have a page per model, & the
[likeness study](training-guides/character-lora-training-comparison.md) has every number.

### LoKr

the **Train LoKr** node sits right below Train LoRA & trains a LyCORIS LoKr instead: same dataset,
same run controls, same `models/loras/` output, with **Factor** in place of rank. reach for it when a
LoRA at a sensible rank still isn't holding the face. [LoKr guides](training-guides/lokr/README.md) ·
[TRAINING.md](TRAINING.md#lokr)

Already installed with `--extra all`? The trainer is ready. Otherwise
`./webui.sh --install --extra training`.

**Windows:** MiniMax H3 training maps the whole 62 GB bf16 checkpoint into memory. On a 64 GB machine it crashed with a 64 GB page file on each of two drives and ran with 128 GB on each.

**[TRAINING.md](TRAINING.md) is the full reference:**
[which base to train on](TRAINING.md#architecture-and-base-model-modes) ·
[benchmarks](TRAINING.md#benchmark-results) ·
[training on clips](TRAINING.md#training-on-clips) ·
[control LoRAs](TRAINING.md#control-loras) ·
[datasets and outputs](TRAINING.md#datasets-and-outputs) ·
[stop and resume](TRAINING.md#stop-and-resume) ·
[LoKr](TRAINING.md#lokr) ·
[trigger words](TRAINING.md#trigger-words) ·
[captioning a dataset](CAPTIONING.md)

A worked example: [`skin-lora-krea-2-raw`](https://huggingface.co/inlineresearch/skin-lora-krea-2-raw),
trained here on Krea 2 RAW from the 26 pairs published as
[`krea2-skin-lora`](https://huggingface.co/datasets/inlineresearch/krea2-skin-lora).

## Fine-tune a base model

A LoRA trains a small adapter beside a frozen base. A full fine-tune trains the base's own
transformer weights and writes a new model, the same size as the one it started from. Reach for it
when a high-rank LoRA still cannot hold a look, or when you want a house model that every prompt
starts from with no adapter to load.

![The Fine-tune a base model graph: Load Dataset with 10 captioned images, Caption, Fine-tune Model set to MOSS-Image, Graph and Extract LoRA, with the training settings open](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/finetune-graph.webp)

Add **Fine-tune a base model (graph)** from the Training section of the Add node menu. The finished
model lands in `models/diffusion_models/`, where the model's Generate node lists it, and **Extract
LoRA** saves the change as a rank 64 LoRA you can share. Each model has its own page with its files,
measured numbers, renders and licence:

<!-- Mirrors TRAINING.md#full-fine-tune-benchmark-results and full_vram.py; change all three together. -->

| Model                                                      | Trains from       | Card needed |
| ---------------------------------------------------------- | ----------------- | ----------- |
| [Krea 2](training-guides/finetuning/krea-2.md)             | RAW, bf16         | 64GB        |
| [Ideogram 4.6](training-guides/finetuning/ideogram-4-6.md) | dev, bf16         | 48GB        |
| [MOSS-Image](training-guides/finetuning/moss-image.md)     | SFT or Base, bf16 | 24GB        |

Start with the [fine-tuning overview](training-guides/finetuning/README.md). [TRAINING.md](TRAINING.md#full-fine-tune)
covers the memory recipe, checkpoints and every setting.

## Omnichar Cloud

![A finished Ideogram 4.6 LoRA run in Omnichar Cloud: 100 steps in 12 minutes on an A100, final loss 0.756, 65 credits, with the raw and smoothed loss curve by step and the GPU resources](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/cloud-training.webp)

no GPU? [Omnichar Cloud](https://cloud.omnichar.org) runs the same stuff in your browser:

- **Train without a GPU:** up to 4 base models at once, auto-captioning, priced before you start.
- **LoRA tests:** try a finished LoRA on your own prompts before you download it.
- **Character sheets** from your `.char`.
- **MCP server:** drive your characters from Claude & other agents. [setup](https://www.omnichar.org/mcp)

the local app needs none of it, no account & no login.

## Generate

Drop a model node, wire a prompt, hit Run. One node, no loader or sampler wiring. Either put a
`.safetensors` in `core/models/diffusion_models/`, or use the node's model popup to download the
diffusion model, VAE and text encoder with visible progress. Nothing is fetched behind your back.

![A Z-Image Turbo node fed by an image, a prompt and its VAE, text encoder and model loaders, with its render and the settings sidebar open](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/zit.webp)

- **Z-Image Turbo** is the low-VRAM starting point, distilled to run CFG-free.
- **[Krea 2](https://www.krea.ai/)** is a 12.9B MMDiT, published as an undistilled RAW base
  alongside an 8-step distilled Turbo build.
- **[MOSS-Image](https://github.com/OpenMOSS/MOSS-Image)** is OpenMOSS' 5B single-stream DiT with
  a Qwen3.5-9B text encoder, Apache-2.0. Its int8 ConvRot build is 5.4GB, and generating at 1024
  peaks near 18GB with the int8 encoder.
- **[Ideogram 4.6](https://ideogram.ai/)** dev is a 9.3B model with readable text, 12 steps and no
  CFG, and it edits from reference images plus an instruction. About 12 seconds an image at 1024px on
  an L40S. Its weights are gated and non-commercial, with commercial use allowed below US$1M in revenue.
- **[Qwen-Image 2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)** is the Qwen team's 7.1B
  single-stream DiT. It edits from up to 10 ordered reference images, samples at 40 steps with CFG 1
  (8 on the turbo build), and reads the Qwen3-VL 8B encoder Ideogram 4.6 uses. Built with Qwen,
  under the Qwen Research License: non-commercial research use.
- **[FLUX.2](https://bfl.ai/blog/flux-2)** is natively multi-reference: wire several images and the
  prompt addresses them by position. One node covers klein 4B and 9B, their Base builds, and dev.
- **[MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3)** generates video **and its
  soundtrack** in one pass, as four nodes (text, image, first and last frame, reference). 24fps, 5 to
  15 seconds. See the [open weights guide](https://www.omnichar.org/minimax-h3-open-weights).
- **[LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)** is Lightricks' 22B model, video with sound
  again, as three nodes (text, image, first and last frame). 24fps, 1 to 20 seconds. Every node has a
  **Fast** mode on the distilled transformer and a **Quality** mode on dev.
- **ControlNet** steers a local render with a pose, depth or edge map. **Control Space** is a 3D pose
  editor in a node, so you can build the skeleton rather than find a reference photo.

<details>
<summary><b>Model files: what goes where</b></summary>

Most builds load. For MiniMax H3 that means the full **bf16** file, the **pruned** build, and the
**fp8_scaled** build, which is the same model at 21.0GB instead of 66.3GB. The `mxfp8` and `nvfp4`
H3 transformers do not load. A build the node cannot read is listed along with the reason, and a
quantisation it does not recognise is refused rather than guessed at.

**ComfyUI int8 support.** The `int8_convrot` and `int8_tensorwise` files you use in ComfyUI load
here unchanged, except LTX-2.5's Gemma encoder, and stay int8 in VRAM, about half their bf16 size.

A smaller file downloads faster, but it does not use less VRAM. Fitting the model to your card is
the device policy's job whichever build you start from.

```
core/models/
  diffusion_models/  krea2_turbo_bf16.safetensors        <- Krea 2 Turbo (generate)
                     krea2_raw_bf16.safetensors          <- Krea 2 RAW (train)
                     flux-2-klein-4b.safetensors         <- FLUX.2 default, Apache 2.0
                     flux-2-klein-base-4b.safetensors    <- FLUX.2 base build, for training
                     flux-2-klein-base-9b.safetensors    <- FLUX.2 9B base, for training (gated)
                     flux1-dev.safetensors               <- FLUX.1 dev, generate and train
                     moss_image_sft_int8_convrot.safetensors  <- MOSS-Image, generate and train
                     minimax_h3_fl2va_pruned_int8_convrot.safetensors   <- H3 text, image, first/last frame
                     minimax_h3_ref2va_pruned_int8_convrot.safetensors  <- H3 reference node
                     ltx-2.5-22b-distilled-transformer-bf16.safetensors  <- LTX fast mode
                     ltx-2.5-22b-dev-transformer-bf16.safetensors        <- LTX quality mode, and training
  text_encoders/     qwen3vl_4b_bf16.safetensors         <- Krea 2
                     qwen_3_4b.safetensors               <- FLUX.2 klein 4B, shared with Z-Image
                     qwen_3_8b.safetensors               <- FLUX.2 klein 9B
                     qwen3.5_9b_int8_convrot.safetensors <- MOSS-Image
                     t5xxl_fp16.safetensors              <- FLUX.1 sequence encoder
                     clip_l.safetensors                  <- FLUX.1 pooled encoder
                     qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors       <- H3, Qwen3-VL-32B
                     MiniMax-H3-processor/
                     gemma4-12b-with-proj-ltx-2.5-bf16.safetensors       <- LTX
  vae/               qwen_image_vae_diffusers.safetensors
                     ae.safetensors                      <- FLUX.1, the same file Z-Image uses
                     flux2-vae.safetensors
                     flux2-vae_small.safetensors         <- MOSS-Image
                     minimax_h3_video_vae_int8_convrot.safetensors
                     minimax_h3_audio_vae_fp32.safetensors
                     ltx-2.5-video-vae-bf16.safetensors
                     ltx-2.5-audio-vae-bf16.safetensors
  loras/             your trained adapters land here
  controlnet/        ControlNet and control-LoRA files
```

Krea 2's VAE is the **diffusers-format** one from [`Qwen/Qwen-Image`](https://huggingface.co/Qwen/Qwen-Image);
ComfyUI's `qwen_image_vae.safetensors` holds the same weights in a layout diffusers cannot read.

**MiniMax H3 is big:** the int8 builds above come to about 40GB for the first three nodes and
61GB with the reference node. Training needs the 66.3GB bf16 transformer on top. Measured before
the int8 default on a 45GB card, a 10 second clip at 960x544 takes about 7.2 minutes, peaking at
38.9GB VRAM and 46.7GB of system RAM, so plan on 64GB of RAM. Canvas size is the biggest speed lever: 960x544 renders about 2.3x faster per step than
1344x768.

**LTX-2.5 is gated and big:** 71GB for fast mode, 122GB with quality mode. Accept the LTX-2 Community
License on the model page first, with the account your Hugging Face token belongs to, or every
download returns a permission error. It streams its own weights, so a card that cannot hold the
whole model still runs, just slowly.

**FLUX.2 dev on a 24GB card:** take the ungated
[`diffusers/FLUX.2-dev-bnb-4bit`](https://huggingface.co/diffusers/FLUX.2-dev-bnb-4bit) folder rather
than the fp8 single file. A diffusers folder is a valid checkpoint anywhere a single file is.

Everything else is public and needs no token.

</details>

<details>
<summary><b>Hosted models (API Nodes)</b></summary>

Add a Generate node and pick a model: hosted, closed models across image, video and audio, with no
GPU and no setup. Bring your own provider key; it stays on your machine and you pay the provider per
render, with each node estimating the price first.

The initial provider is **[fal](https://fal.ai)**: FLUX.2, FLUX.2 Edit, GPT Image 2, Nano Banana,
Seedance, MiniMax H3, LTX, Sonilo and more. Add your [key](https://fal.ai/dashboard/keys) in
Settings. MiniMax H3 and LTX are on the canvas both ways, as API nodes and as local nodes with no
per-render cost.

Your [characters](#characters) work here too. Nano Banana Pro and MiniMax H3 Reference to Video take
a `.char` from the same wire a local node uses, and score what comes back against it.

Local and hosted mix freely in one project, and either way the frame keeps its full take history.

</details>

<details>
<summary><b>Multi-GPU: split one image across GPUs</b></summary>

With two or more GPUs, Inline Core can cut a single image's latency by running its denoise loop
collectively across them. The GPUs share the sampling of one image, so a single render finishes
faster. This is different from running one image per GPU.

Built on [xDiT](https://github.com/xdit-project/xDiT) in an isolated worker group, one process per
GPU. The split method follows the interconnect Core detects: PipeFusion over PCIe, Ulysses with
NVLink. Turn it on with `./webui.sh --multi-gpu` after `uv pip install -e ".[runtime,parallel]"`.
The split methods and the `INLINE_PARALLEL` syntax are in
[core/README.md](core/README.md#multi-gpu-split-one-image-across-gpus).

</details>

## How it works

A **frame** holds every **take** you have generated for it. Generating again adds a take rather than
overwriting the last one, so you can always go back to an earlier attempt. **Export** zips a project
into one archive: inputs, outputs and the graph that turned one into the other, so whoever opens it
can re-run the pipeline exactly. Video Director, Trim Video and Trim Audio nodes cut the result into
a sequence.

![One prompt wired into GPT Image 2, Krea and Nano Banana 2 nodes, each showing its price, with every take listed in the Outputs panel](https://raw.githubusercontent.com/omnichar/OmniChar/main/screenshots/screenshot-dashboard.webp)

It runs as a single process on one port: the Inline Core engine (Python) serves the web UI and does
the generation. No desktop install, no separate backend. For the engineering story see
[core/README.md](core/README.md) and [core/CLAUDE.md](core/CLAUDE.md).

Every route the app exposes is documented at **`/api`** while it is running - open
<http://127.0.0.1:8848/api>. The reference is served by the app itself and needs no network. Like
the rest of the surface it is unauthenticated, so `--listen` publishes it too.

[**Workflow: Ideogram 4.6 character LoRA training →**](https://www.omnichar.org/workflows/ideogram-4-6-character-lora-training)

## FAQ

**Is Omnichar free?** Yes, free and open source under GPL-3.0. Local generation and training
cost nothing to run. Hosted models are billed by the provider. Omnichar Cloud runs on credits, &
you see the price before anything starts.

**What is a `.char` file?** One portable file holding a character: your reference photos, an
identity fingerprint, a locked description, any adapter trained from the same photos, and a voice
clip if you add one. It is not tied to this app. The [ComfyUI custom node](https://github.com/omnichar/ComfyUI-Omnichar)
reads the same file, and a character built there opens in the Characters panel here.

**Which models take a character?** FLUX.2 and MiniMax H3 Reference to Video read the references
directly, with nothing to train. Krea 2 and H3's other nodes have no reference channel, so they
take an adapter trained once from the same photos. On fal, Nano Banana Pro and H3 Reference to
Video take one too. Seedance 2.0 rejects any reference with a face in it, so a character reaches it
as build and wardrobe only. See [Characters](#characters).

**Do I need a GPU?** Not for the canvas, planning, editing or hosted models, and not for
[Omnichar Cloud](https://cloud.omnichar.org), which runs in the browser. Local generation and LoRA
training need one; see the table at the top.

**Can I train a LoRA locally?** Yes, for all nine trainable architectures, on your own GPU: stills for the image
models, and short clips too for MiniMax H3 and LTX-2.5. The training nodes sit on the same canvas as everything else. See [TRAINING.md](TRAINING.md).

**Can I train a LoRA without a GPU?** Yes, in [Omnichar Cloud](https://www.omnichar.org/lora-training/cloud),
billed in credits with the price shown before you start. The LoRA it makes is a standard
`.safetensors` file that loads here like any other.

**What models can I run?** Locally: Z-Image Turbo, FLUX.1, FLUX.2, Krea 2, MOSS-Image, Ideogram
4.6, Qwen-Image 2.1, MiniMax H3 and LTX-2.5. Hosted: the fal catalogue, with more providers to follow. Adding a new local model is a
Core change, not a UI release.

**Does a LoRA trained here work in ComfyUI?** yes. since 1.3.44 every LoRA saves with the key
prefix ComfyUI's loader expects (`transformer.` for Z-Image, Krea 2, FLUX.1, FLUX.2 & Qwen-Image 2.1,
`diffusion_model.` for MOSS-Image, Ideogram 4.6, H3 & LTX-2.5), & a test pins it for all 9. it loads
as long as your ComfyUI runs that base model. Qwen-Image 2.1 checked in ComfyUI: 0.855 likeness against 0.863 here.

**The UI is a blank page on Windows.** You are on a build older than v1.3.0. A clean Windows install
maps `.js` to `text/plain` in the registry, Python honours that, and browsers will not run a module
script served under it. Update and Core sets the type itself. Nothing to change on your machine.

## Contributing

Issues, ideas and pull requests are all welcome. Start with [CONTRIBUTING.md](CONTRIBUTING.md) for
setup and the checks to run; [CLAUDE.md](CLAUDE.md) is the deeper engineering guide. By taking part
you agree to our [Code of Conduct](CODE_OF_CONDUCT.md).

## Credits

- [**xDiT**](https://github.com/xdit-project/xDiT) for the PipeFusion and Ulysses parallelism behind the multi-GPU denoise.
- [**ai-toolkit**](https://github.com/ostris/ai-toolkit) by ostris, for the approach to training on a step-distilled model, and the [Z-Image](https://huggingface.co/ostris/zimage_turbo_training_adapter) and [Krea 2](https://huggingface.co/ostris/krea2_turbo_training_adapter) training adapters.
- [**diffusers**](https://github.com/huggingface/diffusers) for the Krea 2 and MiniMax H3 reference implementations.
- [**Krea AI**](https://www.krea.ai/) for Krea 2, under the [Krea AI Community License](https://www.krea.ai/krea-2-licensing).
- [**Black Forest Labs**](https://bfl.ai/blog/flux-2) for FLUX.2: klein 4B, its Base build and the VAE are Apache 2.0; dev and the 9B builds are non-commercial. And for [FLUX.1](https://huggingface.co/black-forest-labs/FLUX.1-dev) dev, which is non-commercial - a LoRA trained on it inherits that.
- [**MiniMax**](https://huggingface.co/MiniMaxAI/MiniMax-H3) for MiniMax H3, under the MiniMax H3 Community License.
- [**Lightricks**](https://huggingface.co/Lightricks/LTX-2.5) for LTX-2.5, under the LTX-2 Community License, and for the [paired dataset pipeline](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-trainer/docs/dataset-preparation.md) the control LoRA trainer follows.

## License

[GPL-3.0](LICENSE). Model weights are yours to obtain and carry their own licences, which the GPL
does not change.
