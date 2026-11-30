"""The auto-captioner's model list, style switch and remote-code rule, without loading a model."""

from __future__ import annotations

import io
import json
from typing import Any

import pytest

from inline_core.training import caption


def test_blip_stays_the_default_and_florence_is_listed() -> None:
    ids = [c["id"] for c in caption.available_captioners()]
    assert ids[0] == "blip-large"
    assert {"florence-2-large", "florence-2-base"} <= set(ids)


def test_a_curated_id_resolves_to_its_repo_and_a_raw_repo_passes_through() -> None:
    assert caption.resolve_model({"model": "florence-2-large"}) == (
        "florence-community/Florence-2-large"
    )
    assert caption.resolve_model({"model": "someone/custom-vlm"}) == "someone/custom-vlm"


def test_only_a_raw_repo_may_run_remote_code() -> None:
    assert all(caption.is_curated(c["repo"]) for c in caption.CAPTIONERS)
    assert not caption.is_curated("microsoft/Florence-2-large")


def test_an_unknown_style_falls_back_to_a_sentence() -> None:
    assert caption.resolve_style({"style": "tags"}) == "tags"
    assert caption.resolve_style({"style": "haiku"}) == "sentence"
    assert caption.resolve_style({}) == "sentence"


def test_a_sentence_becomes_comma_tags() -> None:
    text = (
        "The image shows a woman with short dark hair wearing a white t-shirt and a denim jacket."
    )
    assert caption.to_tags(text) == "woman, short dark hair, white t-shirt, denim jacket"


def test_tags_drop_repeats_and_empty_clauses() -> None:
    assert caption.to_tags("A cat, a cat. ") == "cat"
    assert caption.to_tags("") == ""


@pytest.mark.parametrize(
    ("style", "expected"), [("sentence", "A man with a hat."), ("tags", "man, hat")]
)
def test_main_writes_the_requested_style(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], style: str, expected: str
) -> None:
    manifest = {"items": [{"id": "i1", "path": "unused.png"}], "style": style}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(manifest)))
    monkeypatch.setattr(caption, "_load_with_fallback", lambda _m: (None, None, "cpu"))

    def fake_caption(*_args: Any) -> str:
        return "A man with a hat."

    monkeypatch.setattr(caption, "_caption_one", fake_caption)
    assert caption.main() == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert lines == [{"id": "i1", "caption": expected}]
