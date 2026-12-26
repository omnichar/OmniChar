"""Vendored Qwen-Image 2.1 transformer and VAE, taken from diffusers' release.

    upstream: https://github.com/huggingface/diffusers (PR #14804)
    files:    src/diffusers/models/transformers/transformer_qwenimage21.py
              src/diffusers/models/autoencoders/autoencoder_kl_qwenimage21.py
    release:  v0.43.0 (last commit on the transformer: 0905b667fe3f37f43b6ef9c6e05ad20636206938)
    taken:    2026-12-23
    licence:  Apache-2.0 (LICENSE-APACHE-2.0.md); the weights are under the Qwen Research License

Core pins diffusers 0.39, which predates 2.1. The only edit is the relative imports rewritten to
absolute ``diffusers.`` ones, so a re-sync is a copy plus that rewrite. The pipeline is not
vendored: its encode and sampling steps are ported onto Core-loaded parts in ``../pipeline.py``.
"""
