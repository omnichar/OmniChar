# LoRA training guides

One page per architecture: what card it needs, which files to download, the steps, and settings that worked. Every number is measured, and each page says on which GPU.

| Model              | Maker                            | Smallest card that trains it | Guide                              |
| ------------------ | -------------------------------- | ---------------------------- | ---------------------------------- |
| Z-Image            | Tongyi-MAI (Alibaba)             | 16GB at 512px                | [z-image.md](z-image.md)           |
| Krea 2             | Krea                             | 16GB at 512px, 4-bit base    | [krea-2.md](krea-2.md)             |
| FLUX.1 dev         | Black Forest Labs                | 12GB, 4-bit base             | [flux-1.md](flux-1.md)             |
| FLUX.2 klein       | Black Forest Labs                | 12GB (4B)                    | [flux-2.md](flux-2.md)             |
| MOSS-Image         | OpenMOSS                         | 12GB                         | [moss-image.md](moss-image.md)     |
| Ideogram 4.6       | [Ideogram](https://ideogram.ai/) | 6GB, int8 base, 32GB RAM     | [ideogram-4-6.md](ideogram-4-6.md) |
| MiniMax H3 (video) | MiniMax                          | 16GB, slowly                 | [minimax-h3.md](minimax-h3.md)     |
| LTX-2.5 (video)    | Lightricks                       | 48GB                         | [ltx-2-5.md](ltx-2-5.md)           |

Every guide uses the same Trainer graph: **Load Dataset** into **Train LoRA**, with the settings in the node's Adjust panel. [TRAINING.md](../TRAINING.md) covers the Trainer itself: datasets, checkpoint review, stop and resume, and the full benchmark tables.
