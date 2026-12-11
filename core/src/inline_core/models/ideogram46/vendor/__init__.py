"""Vendored Ideogram 4.6 dev model and sampler code, verbatim (Apache-2.0, LICENSE-APACHE-2.0.md).

    upstream: https://github.com/ideogram-oss/ideogram4.6
    path:     src/ideogram4/
    branch:   main (released code; there is no PR)
    commit:   8d4685de27e2ba222dee8c757842c923f4cbb67d
    taken:    2026-12-10

Copyright Ideogram, Inc. The only edit is ``from ideogram4.x import`` rewritten to ``from .x``.
The pipeline is ported into ``ideogram46/pipeline.py`` instead of vendored: its hub loaders,
bitsandbytes and OpenCV imports are not Core's, and training needs its packing with gradients on.
``magic_prompt.py`` and ``safety.py`` are not taken at all: they send prompts and images to
third-party APIs. The model weights are under the Ideogram 4.6 Non-Commercial Model Agreement.
"""
