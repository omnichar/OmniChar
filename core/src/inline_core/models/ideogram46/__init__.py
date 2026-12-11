"""The Ideogram 4.6 runtime; it imports torch, so ``server.bootstrap`` guards the import."""

from .runner import register_ideogram46

__all__ = ["register_ideogram46"]
