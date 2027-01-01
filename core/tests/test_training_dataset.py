"""Dataset precache: flip augmentation and the unconditional embedding caption dropout swaps in.

Both are encoded up front, because by training time the VAE and text encoder have been freed to
make room for the transformer - there is no second chance to encode anything.
"""

from __future__ import annotations

from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")

from inline_core.training import arch as archs  # noqa: E402
from inline_core.training import dataset as ds  # noqa: E402


class _Vae:
    """Records the pixels it was handed, and returns a latent derived from them."""

    def __init__(self) -> None:
        self.seen: list[Any] = []
        self.config = type("C", (), {"scaling_factor": 1.0, "shift_factor": 0.0})()

    def encode(self, pixels: Any) -> Any:
        self.seen.append(pixels.clone())
        latent = pixels[:, :, ::8, ::8]
        dist = type("D", (), {"sample": lambda _self: latent})()
        return type("O", (), {"latent_dist": dist})()


class _Components:
    def __init__(self) -> None:
        self.vae = _Vae()
        self.captions: list[str] = []


def _fake_caption(components: Any, caption: str, device: str) -> dict[str, Any]:
    components.captions.append(caption)
    # A tensor that encodes the caption's length, so a swapped-in item is identifiable.
    return {"embed": torch.full((4, 2), float(len(caption)))}


@pytest.fixture
def dataset(tmp_path, monkeypatch):
    from PIL import Image

    for i in range(3):
        img = Image.new("RGB", (64, 64), (10 * i, 20, 30))
        # An asymmetric mark, so a mirrored copy is distinguishable from the original.
        img.putpixel((2, 2), (255, 255, 255))
        img.save(tmp_path / f"{i:04d}.png")
        (tmp_path / f"{i:04d}.txt").write_text(f"caption {i}", encoding="utf-8")
    monkeypatch.setattr(ds, "_zimage_caption", _fake_caption)
    return tmp_path


def test_flip_doubles_the_dataset_with_genuinely_mirrored_pixels(dataset) -> None:
    components = _Components()

    plain = ds.precache(str(dataset), components, archs.Z_IMAGE, "cpu", torch.float32, 32)
    seen_plain = len(components.vae.seen)

    components = _Components()
    flipped = ds.precache(
        str(dataset), components, archs.Z_IMAGE, "cpu", torch.float32, 32, flip=True
    )

    assert len(plain) == 3
    assert len(flipped) == 6
    assert len(components.vae.seen) == 2 * seen_plain
    # Every second entry is the mirror of the one before it, encoded from flipped pixels rather
    # than produced by flipping a cached latent.
    original, mirror = components.vae.seen[0], components.vae.seen[1]
    assert not torch.equal(original, mirror)
    assert torch.equal(original, torch.flip(mirror, dims=[-1]))


def test_flip_keeps_each_image_paired_with_its_own_caption(dataset) -> None:
    components = _Components()

    ds.precache(str(dataset), components, archs.Z_IMAGE, "cpu", torch.float32, 32, flip=True)

    assert components.captions == [
        "caption 0", "caption 0", "caption 1", "caption 1", "caption 2", "caption 2",
    ]


def test_the_unconditional_embedding_encodes_an_empty_caption(dataset) -> None:
    components = _Components()

    empty = ds.precache_empty(components, archs.Z_IMAGE, "cpu")

    assert components.captions == [""]
    assert empty["embed"].shape == (4, 2)
    assert float(empty["embed"][0][0]) == 0.0  # len("") == 0, so it is distinguishable


def test_precache_refuses_an_empty_folder(tmp_path) -> None:
    with pytest.raises(RuntimeError, match="empty"):
        ds.precache(str(tmp_path), _Components(), archs.Z_IMAGE, "cpu", torch.float32, 32)


def test_the_export_naming_is_the_naming_the_reader_looks_for(tmp_path) -> None:
    """The round trip the Studio export depends on.

    The export renames items positionally (`0000.mp4`), so a reference has to be re-named onto the
    convention too. Writer and reader lived in different modules and the writer simply did not
    exist: every paired dataset exported its targets alone and trained unconditioned, which is legal
    for a Clip LoRA and therefore silent. Both halves go through `reference_path_for` now, and this
    asserts they still agree.
    """
    from inline_core.training.dataset import media_triples, reference_path_for

    for i in range(2):
        target = tmp_path / f"{i:04d}.mp4"
        target.write_bytes(b"target")
        target.with_suffix(".txt").write_text(f"clip {i}")
        reference_path_for(target).write_bytes(b"reference")

    triples = media_triples(tmp_path)
    assert [t.target.name for t in triples] == ["0000.mp4", "0001.mp4"]
    assert [t.reference.name for t in triples if t.reference] == ["0000.ref.mp4", "0001.ref.mp4"]
    assert [t.caption for t in triples] == ["clip 0", "clip 1"]


def test_an_unpaired_item_is_a_clip_item_not_an_error(tmp_path) -> None:
    """A Clip LoRA dataset is the same folder without references, so a missing one is not a fault.

    This is also why the export bug was invisible: `reference=None` is the normal case.
    """
    from inline_core.training.dataset import media_triples

    (tmp_path / "0000.mp4").write_bytes(b"target")
    (tmp_path / "0000.txt").write_text("a clip")

    triples = media_triples(tmp_path)
    assert len(triples) == 1
    assert triples[0].reference is None


def test_a_clip_dataset_on_a_stills_arch_says_so_before_the_encoders_load(tmp_path) -> None:
    """The real report this came from: a 173-clip H3 dataset trained as FLUX.1 reported only "The
    exported dataset is empty" - true, but not the reason, and only after a 10GB encoder had
    loaded. The check names what is there and what will train it."""
    from inline_core.training import dataset as ds

    for i in range(3):
        (tmp_path / f"{i:04d}.mp4").write_bytes(b"")

    with pytest.raises(RuntimeError, match="3 video clips and no images"):
        ds.check_usable(str(tmp_path), "flux1")
    # The video archs take the same folder without complaint.
    ds.check_usable(str(tmp_path), "minimax-h3")
    ds.check_usable(str(tmp_path), "ltx-2-5")

    # One image alongside is enough for a stills arch; the clips are simply skipped.
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "0000.png")
    ds.check_usable(str(tmp_path), "flux1")


def test_an_empty_dataset_folder_is_named(tmp_path) -> None:
    from inline_core.training import dataset as ds

    with pytest.raises(RuntimeError, match="no images or clips"):
        ds.check_usable(str(tmp_path), "flux1")


def test_an_unreadable_image_is_skipped_not_fatal(dataset) -> None:
    """One truncated or empty file used to crash the whole run after the encoders loaded."""
    good = (dataset / "0000.png").read_bytes()
    (dataset / "0003.jpg").write_bytes(good[: len(good) // 2])
    (dataset / "0003.txt").write_text("truncated", encoding="utf-8")
    (dataset / "0004.png").write_bytes(b"")

    ds.check_usable(str(dataset), archs.Z_IMAGE)
    assert ds.unreadable_images(dataset) == ["0003.jpg", "0004.png"]
    components = _Components()
    items = ds.precache(str(dataset), components, archs.Z_IMAGE, "cpu", torch.float32, 32)
    assert len(items) == 3
    assert "truncated" not in components.captions


def test_a_dataset_of_only_unreadable_images_says_so_before_the_encoders_load(tmp_path) -> None:
    (tmp_path / "0000.png").write_bytes(b"not an image")
    with pytest.raises(RuntimeError, match="could be opened"):
        ds.check_usable(str(tmp_path), archs.Z_IMAGE)


def test_a_reference_is_not_trained_as_an_item_on_a_stills_arch(dataset) -> None:
    """The export writes `NNNN.ref.png` whenever an item has one; a caption-mode arch trained it
    as an extra uncaptioned item."""
    from PIL import Image

    Image.new("RGB", (64, 64), (200, 0, 0)).save(ds.reference_path_for(dataset / "0000.png"))
    components = _Components()
    items = ds.precache(str(dataset), components, archs.Z_IMAGE, "cpu", torch.float32, 32)
    assert len(items) == 3
    assert components.captions == ["caption 0", "caption 1", "caption 2"]


def test_an_edit_pair_keeps_its_reference_and_drops_a_broken_one(dataset) -> None:
    from PIL import Image

    Image.new("RGB", (64, 64)).save(ds.reference_path_for(dataset / "0000.png"))
    ds.reference_path_for(dataset / "0001.png").write_bytes(b"")
    triples = ds.image_triples(dataset)
    assert [t.target.name for t in triples] == ["0000.png", "0002.png"]
    assert triples[0].reference is not None and triples[0].reference.name == "0000.ref.png"


def test_the_cache_key_still_sees_a_reference(dataset) -> None:
    """Training skips references, but an edited one must still bust the encode cache."""
    from inline_core.training import precache_store as store

    before = store.fingerprint(str(dataset), archs.QWEN21, {})
    ds.reference_path_for(dataset / "0000.png").write_bytes(b"changed")
    assert store.fingerprint(str(dataset), archs.QWEN21, {}) != before
