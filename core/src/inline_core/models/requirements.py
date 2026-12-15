"""What a node needs on disk, and who answers that question for it.

The model popup asks one thing - *"which weight files does this node need, are they here, and where
do I get the missing ones?"* - and until now only Z-Image could answer, by a hardcoded node-type
check in the Studio download layer. This module turns that into a registry keyed by node type, so a
built-in model and a community extension answer it the same way and share the whole download UI.

Providers are **torch-free and pure-filesystem**: they run on every popup open, on installs with no
ML stack, and must never fetch anything. Downloading stays exclusively the Studio downloader's job.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class ModelComponent:
    """One required model component: whether it's present, and the exact file the popup fetches."""

    id: str
    label: str
    category: str  # models/ subfolder it belongs to
    present: bool
    filename: str  # the file, or folder, that lands in models/<category>/ (a dropdown entry)
    repo: str  # HF repo the popup downloads from
    repo_file: str  # exact repo-relative path fetched from ``repo``
    # A repo-relative *folder* to fetch instead of a single file, for a model whose component is a
    # directory: a sharded text encoder, a tokenizer, a diffusers-format checkpoint. Mutually
    # exclusive with ``repo_file``; when set, ``filename`` is the folder name it lands under.
    repo_folder: str = ""
    # Exact repo files to fetch instead of a whole subfolder, for a component whose files sit at
    # the repo root beside ones it must not pull (DINOv2 ships safetensors AND a .bin twin).
    repo_files: tuple[str, ...] = ()
    # A suggested (not required) component - e.g. the opt-in ControlNet. It never counts toward
    # "models missing" or "Download all"; the UI offers it as a separate suggestion.
    optional: bool = False

    @property
    def local_path(self) -> str:
        """Where this lands, relative to the models root (flat in its category)."""
        return f"{self.category}/{self.filename}"

    @property
    def is_folder(self) -> bool:
        return bool(self.repo_folder)


@runtime_checkable
class RequirementsProvider(Protocol):
    """Answers the model popup for one or more node types.

    Must be torch-free and pure-filesystem - it runs on every popup open, including on a torch-less
    install where the node itself is unavailable.
    """

    def components(self, params: dict[str, object] | None = None) -> list[ModelComponent]:
        """The components this node needs, with live presence."""
        ...

    def download_target(self, component: ModelComponent) -> Path:
        """Absolute directory the component's file lands in - under the models root, flat, never
        the hidden Hugging Face cache."""
        ...

    def resolved(self) -> dict[str, str]:
        """param key -> the file this node would load right now, for its own dropdowns.

        Optional. Without it a node's file pickers sit on "auto", which tells a user nothing about
        what actually ran; with it the node opens showing the real selection, which is also the
        thing they need in order to change it.
        """
        ...

    def catalog_options(self, category: str) -> list[str] | None:
        """The files in a category this node can actually load, or None to accept the whole catalog.

        Optional. Categories are shared across architectures, so an unfiltered list offers a FLUX.2
        node a Z-Image checkpoint that would fail on load.
        """
        ...

    def estimate(self, policy: Any) -> dict[str, Any] | None:
        """Whether the model will fit this machine, or None when it can't be sized.

        Returning None is always safe and is the right answer when the on-disk footprint isn't
        knowable - a wrong fit estimate is worse than no estimate.
        """
        ...


class RequirementsRegistry:
    """Maps a node type to the provider that answers its model requirements.

    Registration replaces by node type, matching ``graph.Registry``. Built-ins register first and
    extensions last, so the loader can detect and refuse a collision.
    """

    def __init__(self) -> None:
        self._providers: dict[str, RequirementsProvider] = {}

    def register(self, node_type: str, provider: RequirementsProvider) -> None:
        self._providers[node_type] = provider

    def unregister(self, node_type: str) -> None:
        """Drop a provider when its extension is disabled; unknown types are ignored."""
        self._providers.pop(node_type, None)

    def get(self, node_type: str) -> RequirementsProvider | None:
        return self._providers.get(node_type)

    def has(self, node_type: str) -> bool:
        return node_type in self._providers

    def resolved(self, node_type: str) -> dict[str, str]:
        """A node's resolved file picks, or empty when it does not implement the optional hook."""
        return _optional(self._providers.get(node_type), "resolved", {}) or {}

    def catalog_options(self, node_type: str, category: str) -> list[str] | None:
        """A node's allowed files in a category, or None to accept the whole catalog."""
        provider = self._providers.get(node_type)
        hook = getattr(provider, "catalog_options", None)
        if hook is None:
            return None
        try:
            return hook(category)
        except Exception:  # noqa: BLE001 - a provider must never break the model list
            return None

    def node_types(self) -> list[str]:
        return sorted(self._providers)


def _optional(provider: object | None, name: str, fallback: Any) -> Any:
    """Call an optional provider hook, tolerating both absence and failure: the node list is served
    on every catalog change and must not depend on a provider behaving."""
    hook = getattr(provider, name, None)
    if hook is None:
        return fallback
    try:
        return hook()
    except Exception:  # noqa: BLE001 - a provider must never break the model list
        return fallback


def picked_file(
    category: str, chosen: object, *, allow_dir: bool = False, missing_is_error: bool = True
) -> Path | None:
    """The file a dropdown names under ``category``, or None when nothing was picked."""
    from pathlib import PurePosixPath, PureWindowsPath

    from ..config import models_dir
    from ..errors import ComponentError

    name = str(chosen or "").strip()
    if not name:
        return None
    rel = PurePosixPath(name.replace("\\", "/"))
    # A dropdown value is client input, so it may name a file under its category and nothing else.
    if rel.is_absolute() or PureWindowsPath(name).drive or ".." in rel.parts:
        raise ComponentError(f"{name!r} is not a file name in models/{category}.")
    path = models_dir() / category / rel
    if not (path.exists() if allow_dir else path.is_file()):
        if not missing_is_error:
            return None
        # Falling back to another file would render with a model the node does not name.
        raise ComponentError(
            f"{name} is not in models/{category}. Pick another file from the node's dropdown."
        )
    return path


def resolves(resolve: Any) -> bool:
    """Whether a component resolves, counting a stale dropdown pick as missing for the popup."""
    from ..errors import ComponentError

    try:
        return resolve() is not None
    except ComponentError:
        return False
