# Captioning a LoRA dataset

A LoRA learns from image and caption pairs. The Omnichar Studio Trainer and Omnichar Cloud train
on them the same way, so everything here applies to both. For the Trainer itself, see
[TRAINING.md](TRAINING.md).

**Contents:** [How a caption is used](#how-a-caption-is-used) ·
[What to write](#what-to-write) · [Examples](#examples) ·
[Characters, styles and products](#characters-styles-and-products) ·
[Preparing the images](#preparing-the-images) · [Auto-captioning](#auto-captioning) ·
[Caption dropout](#caption-dropout) · [What we found](#what-we-found) ·
[Example datasets](#example-datasets)

## How a caption is used

When a run starts, the dataset's trigger word is put in front of every caption, joined with a
comma (`core/src/inline_core/studio/training.py`, `_prepare`). A dataset with trigger `linchar`
and the caption `waist-up, holding a mug of tea, grey oversized sweatshirt, modern kitchen` trains
on:

```
linchar, waist-up, holding a mug of tea, grey oversized sweatshirt, modern kitchen
```

So a caption must not contain the trigger word, and must not name the subject either. The trigger
is added exactly once, with no check for a copy already in the text: a caption that repeats it, or
carries a second name for the same person, trains two tokens that compete for one identity.

## What to write

The LoRA learns what the caption leaves out. Whatever every caption describes, the model can
explain with those words; whatever no caption describes, it has to attach to the trigger.

- **Describe what should vary:** pose, framing, expression, clothing, setting, light, camera angle.
  Then a prompt can change those things and the LoRA follows.
- **Leave out what should stay fixed:** face shape, eye colour, skin, the subject's name, a
  product's design. Those belong to the trigger.
- **Write each caption for its own image.** Identical or near-identical captions on every image
  spread the identity across those shared words instead of the trigger.
- **Keep it short and literal.** A list of what is in the frame teaches more than a paragraph of
  mood words ("serene", "stunning").
- **Match how you will prompt.** Sentences for models you prompt in plain language (FLUX.2,
  Krea 2, Z-Image, MOSS-Image, Ideogram 4.6), comma tags if you plan to prompt with tags.

## Examples

The good captions are taken from our published datasets with their trigger prefix removed.

| LoRA               | Weak caption                                                                                   | Better caption                                                                                                                                                | Why                                                                                                           |
| ------------------ | ---------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| Character (Lin)    | `photographic portrait of a woman, neutral expression, soft lighting`, the same on every image | `full body, walking toward the camera, black long coat, dark jeans, white sneakers, city sidewalk, overcast daylight`                                         | The weak one is identical across the set, so it teaches nothing that varies and shares the face with "woman". |
| Character (Lin)    | `linchar, lin2, close-up, <eye colour>, <face shape>`                                          | `close-up, direct gaze, bare shoulders, hard side light, dark background, black and white photo`                                                              | The weak one repeats the trigger, adds a second name, and captions fixed features the trigger should own.     |
| Style (1909 tarot) | `a tarot card in a vintage woodcut style with flat colours and ink lines`                      | `a religious figure in elaborate robes and a triple crown, sitting on a throne, holding a scepter, with two followers kneeling before them, "the hierophant"` | A style LoRA should own the style, so the caption names the content and leaves the look out.                  |

## Characters, styles and products

- **A character or person.** Caption the scene, clothing, pose, expression and light. Leave the
  face, the name and fixed traits (eye colour, birthmarks) uncaptioned.
- **A style.** Caption the content of each image (who, what, where) and leave the style out. The
  tarot run captioned the card's subject and title; the 1909 look attached to the trigger.
- **A product.** Caption the scene around it (surface, setting, hands, light, angle) and leave the
  product's fixed design (shape, logo, colourway) to the trigger.

## Preparing the images

For a person, likeness depends on the photos as much as on the captions:

- **One subject.** Every photo is of the same person. A second face in frame trains into the LoRA.
- **Sharp, unfiltered photos.** Drop blurred shots and heavy beauty or colour filters; the LoRA
  copies them.
- **The face visible.** Drop photos where the face is hidden, turned away or covered.
- **Variety.** Change angle, light, setting and clothing across the set, so none of them sticks to
  the trigger.
- **Resolution.** At least the training resolution on the short side: about 1,400 px for a 1408
  run, 1,024 px for a 1024 run. A smaller photo has less detail than the run trains at.

Train near the size you will render. A LoRA trained at 1024 renders best near 1 MP; for 2 MP
renders, train at 1408 with aspect buckets on (**Train at each image's own shape** in the Adjust
panel, on by default for Ideogram 4.6). Each image then trains at its own shape, up to 2:1, within
1408x1408 pixels (about 2 MP), instead of being cropped to a square.

## Auto-captioning

Both captioners run the same four models: Florence-2 large (the most detailed, and Cloud's
default), Florence-2 base, BLIP large (Studio's default) and BLIP base. Each writes either a
**natural sentence** or **comma tags**.

- **Omnichar Studio:** the **Caption** node on the Trainer canvas, or Auto-caption on the
  **Datasets** tab. It runs locally and is free. Images that already have a caption are kept.
- **Omnichar Cloud:** the **Captions** section of Train LoRA. Leave **Overwrite manual captions**
  off to fill only the images with no caption. It is charged per caption written, and the price
  shows on the button before it runs. See the
  [Cloud captioning docs](https://docs.omnichar.org/cloud/lora-training/captioning).

Auto-captions describe everything they see, including the subject. Read them through and delete
the parts that describe fixed identity (for example "a woman with brown hair and brown eyes"
becomes "a woman") before training.

## Caption dropout

Caption dropout trains a share of steps against an empty caption, so the LoRA still responds when a
prompt does not repeat the caption's wording. Studio and Cloud default to 0.05 (5% of steps). The
skin LoRA trained at 0.05 and the tarot run at 0.1.

## What we found

Each finding below comes from a single run.

- **A second name and identical captions drifted the face.** A user's character LoRA on
  Ideogram 4.6 trained on 63 portraits whose captions all began with a second name and read almost
  the same ("photographic portrait of a woman, neutral expression, soft lighting"). Renders
  drifted between seeds: eye colour, face width and nose changed. The set was re-captioned with
  auto-caption sentences that describe scene, clothing and pose, then retrained.
- **Render resolution mattered as much as training.** The same LoRA, trained at 1024, rendered
  blurry and deformed at 1184x1760 (2 MP) and clean at 832x1248 (1 MP), from the same file.
- **The trigger carries only to what the captions covered.** On 78 public-domain tarot scans
  captioned "a trtcrd of ...", a 1,000-step Ideogram 4.6 fine-tune and the rank-64 LoRA extracted
  from it turned knight, wizard, lion, owl and fisher prompts into tarot cards with printed titles
  ("the wizard", "king of beasts"). In the LoRA, modern scenes (a violinist, a dancer, and an
  astronaut on one of two seeds) stayed photographic, because the captions had shown no scene like
  them.
- **Later checkpoints copied the captions' outfits.** Lin, 10 captioned photos, rank 32, 1024 px:
  step 500 held the identity and followed the prompt's clothing; from step 1,000 the outfits
  drifted to the dataset's (black blazer, grey and blue shirts) whatever the prompt said.

## Example datasets

Real captions to copy the shape of:

- [`inlineresearch/krea2-skin-lora`](https://huggingface.co/datasets/inlineresearch/krea2-skin-lora):
  26 image and caption pairs behind the
  [skin LoRA](https://huggingface.co/inlineresearch/skin-lora-krea-2-raw).
- [`inlineresearch/tarot-1909-dataset`](https://huggingface.co/datasets/inlineresearch/tarot-1909-dataset):
  the 78 tarot scans and captions behind the
  [tarot LoRA](https://huggingface.co/inlineresearch/tarot-ideogram-4-6-lora).
- [`inlineresearch/lin-moss-image-lora`](https://huggingface.co/datasets/inlineresearch/lin-moss-image-lora):
  the 10 captioned photos of Lin, a fictional character, behind the
  [Lin LoRA](https://huggingface.co/inlineresearch/lin-ideogram-4-6-lora).

These keep their trigger at the front of each `.txt` so other trainers read them unchanged. When
you import one into Omnichar, either remove that prefix or leave the dataset's trigger word empty,
or the trigger is written twice.
