"""The four H3 nodes: their descriptors, how a request resolves, and what the provider offers."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("torch")

from inline_core.errors import ComponentError  # noqa: E402
from inline_core.graph.schema import PortKind  # noqa: E402
from inline_core.media import MediaKind  # noqa: E402
from inline_core.models.minimaxh3 import requirements as reqs  # noqa: E402
from inline_core.models.minimaxh3.provider import MiniMaxH3Provider  # noqa: E402
from inline_core.models.minimaxh3.runner import (  # noqa: E402
    DESCRIPTORS,
    GRID,
    VARIANTS,
    build_request,
    call_kwargs,
)

BY_TYPE = {v.node_type: v for v in VARIANTS}
T2V = "minimax/h3-text-to-video"
I2V = "minimax/h3-image-to-video"
FLF = "minimax/h3-first-last-frame"
REF = "minimax/h3-reference-to-video"


def _defaults(node_type: str) -> dict[str, Any]:
    return DESCRIPTORS[node_type].defaults()


def _prompt(text: str = "a fox in snow") -> dict[str, list[Any]]:
    return {"prompt": [text]}


# --- descriptors ----------------------------------------------------------------------------------


def test_there_are_four_separate_nodes_not_one_with_a_mode() -> None:
    assert set(DESCRIPTORS) == {T2V, I2V, FLF, REF}


@pytest.mark.parametrize("node_type", [T2V, I2V, FLF, REF])
def test_every_node_outputs_video_plus_a_separate_audio_port(node_type: str) -> None:
    descriptor = DESCRIPTORS[node_type]
    assert descriptor.output_kind is MediaKind.VIDEO
    assert [(p.id, p.kind) for p in descriptor.outputs] == [
        ("video", PortKind.VIDEO),
        ("audio", PortKind.AUDIO),
    ]


#: On every Core node, so a load/* subnode can override the dropdowns. Not part of what a node is
#: *for*, which is what the media ports below say.
COMPONENTS = ["model", "vae", "text_encoder", "lora"]


def test_the_inputs_are_what_each_node_is_for() -> None:
    def media(node_type: str) -> list[str]:
        # `character` is an identity handle, not media: it is on every node, so it says nothing
        # about what a given node is for.
        skip = {*COMPONENTS, "character"}
        return [p.id for p in DESCRIPTORS[node_type].inputs if p.id not in skip]

    assert media(T2V) == ["prompt"]
    assert media(I2V) == ["prompt", "image"]
    assert media(FLF) == ["prompt", "image", "last_image"]
    assert media(REF) == ["prompt", "references", "video", "audio"]


@pytest.mark.parametrize("node_type", [T2V, I2V, FLF, REF])
def test_every_node_takes_a_character(node_type: str) -> None:
    """The reference partition applies one by compiled references and the rest by its trained
    adapter, so one `.char` serves the whole family rather than only the node that reads images."""
    port = {p.id: p for p in DESCRIPTORS[node_type].inputs}.get("character")
    assert port is not None and port.kind is PortKind.CHARACTER_LIST
    assert not port.required


@pytest.mark.parametrize("node_type", [T2V, I2V, FLF, REF])
def test_every_node_carries_the_component_handles(node_type: str) -> None:
    """They were missing at first, which left H3 the only model family on the canvas with no way to
    wire a checkpoint in. Optional, so nothing is required to draw a connection."""
    ports = {p.id: p for p in DESCRIPTORS[node_type].inputs}
    for name in COMPONENTS:
        assert name in ports, f"{node_type} has no {name} handle"
        assert not ports[name].required
    # The LoRA handle is on every variant, including ref2va: the two partitions are structurally
    # identical, so an adapter trained on one loads on the other.
    assert ports["lora"].kind is PortKind.LORA


def test_first_and_last_frame_are_both_optional() -> None:
    """The partition supports either alone or both, so neither may be required."""
    ports = {p.id: p for p in DESCRIPTORS[FLF].inputs}
    assert not ports["image"].required and not ports["last_image"].required


def test_references_is_a_list_port_so_wiring_order_survives() -> None:
    ports = {p.id: p for p in DESCRIPTORS[REF].inputs}
    assert ports["references"].kind is PortKind.IMAGE_LIST


@pytest.mark.parametrize("node_type", [T2V, I2V, FLF, REF])
def test_no_guidance_and_no_negative_prompt_exist(node_type: str) -> None:
    """The checkpoints are guidance-distilled, so these must be absent rather than ignored."""
    keys = {p.key for p in DESCRIPTORS[node_type].params}
    assert not keys & {"guidance", "guidance_scale", "cfg", "negative_prompt"}


@pytest.mark.parametrize("node_type", [T2V, I2V, FLF, REF])
def test_fps_is_not_editable(node_type: str) -> None:
    """A model constant. Editing it only desyncs it from the 17n+5 frame grid."""
    assert "fps" not in {p.key for p in DESCRIPTORS[node_type].params}


def test_no_node_carries_a_reference_size_of_its_own() -> None:
    """One number, one place. Reference size is fixed when the character is compiled, so a second
    control here would let a node promise a size the stored payload does not have."""
    for descriptor in DESCRIPTORS.values():
        assert "ref_image_size" not in {p.key for p in descriptor.params}


def test_the_default_duration_is_a_real_grid_point() -> None:
    duration = next(p for p in DESCRIPTORS[T2V].params if p.key == "duration")
    frames = round(float(duration.default) * GRID.fps)
    assert (frames - GRID.offset) % GRID.grid == 0


# --- building a request ---------------------------------------------------------------------------


def test_a_duration_snaps_onto_the_frame_grid() -> None:
    params = {**_defaults(T2V), "duration": 14.9}
    request = build_request(BY_TYPE[T2V], params, _prompt())
    assert request.num_frames == 345 and request.seconds == pytest.approx(14.375)


def test_a_canvas_snaps_to_the_multiple() -> None:
    params = {**_defaults(T2V), "width": 1000, "height": 500}
    request = build_request(BY_TYPE[T2V], params, _prompt())
    assert (request.width, request.height) == (992, 512)


def test_a_missing_prompt_is_refused_by_name() -> None:
    with pytest.raises(ComponentError, match="needs a prompt"):
        build_request(BY_TYPE[T2V], _defaults(T2V), {})


def test_the_reference_node_needs_at_least_one_reference() -> None:
    with pytest.raises(ComponentError, match="at least one reference"):
        build_request(BY_TYPE[REF], _defaults(REF), _prompt())


def test_too_many_references_is_refused_before_any_load() -> None:
    inputs = {**_prompt(), "references": [f"img{i}" for i in range(10)]}
    with pytest.raises(ComponentError, match="at most 9"):
        build_request(BY_TYPE[REF], _defaults(REF), inputs)


def test_reference_wiring_order_reaches_the_call(tmp_path: Any) -> None:
    """Order is the numbering the prompt addresses, and the call must carry the type the blocks
    accept.

    An earlier version of this test asserted `r.value` on our own `Reference` objects, so it passed
    while the node handed the vendored blocks a type they reject outright. It was asserting the bug.
    The contract is the vendored `MiniMaxH3Reference`, one medium each, in wiring order.
    """
    pytest.importorskip("PIL")
    from PIL import Image

    from inline_core.models.minimaxh3.vendor import MiniMaxH3Reference
    from inline_core.takes import AssetRef

    lead, dog = tmp_path / "lead.png", tmp_path / "dog.png"
    for path in (lead, dog):
        Image.new("RGB", (32, 32), (10, 20, 30)).save(path)
    # A real, decodable clip: the vendored reference decodes audio when it is built, so a stub
    # file would only prove that a stub file fails.
    av = pytest.importorskip("av")
    voice = tmp_path / "voice.wav"
    with av.open(str(voice), "w") as out:
        stream = out.add_stream("pcm_s16le", rate=16000, layout="mono")
        frame = av.AudioFrame(format="s16", layout="mono", samples=1600)
        for plane in frame.planes:
            plane.update(bytes(plane.buffer_size))
        frame.sample_rate = 16000
        out.mux(stream.encode(frame))
        out.mux(stream.encode(None))

    asset = lambda path: AssetRef(ref="path", path=str(path))  # noqa: E731 - reads better inline
    inputs = {
        **_prompt(),
        "references": [asset(lead), asset(dog)],
        "audio": [asset(voice)],
    }
    request = build_request(BY_TYPE[REF], _defaults(REF), inputs)
    call = call_kwargs(request, BY_TYPE[REF], inputs)

    assert all(isinstance(r, MiniMaxH3Reference) for r in call["references"])
    assert [r.image is not None for r in call["references"]] == [True, True, False]
    # The vendored dataclass decodes at construction: no H3 block opens a media file, so what
    # arrives is a waveform and the rate that came with it, not a path.
    audio_ref = call["references"][2]
    assert audio_ref.image is None and audio_ref.video is None
    assert audio_ref.sample_rate == 16000
    assert audio_ref.audio is not None and audio_ref.audio.ndim == 2


def test_a_text_to_video_call_carries_no_keyframes() -> None:
    request = build_request(BY_TYPE[T2V], _defaults(T2V), _prompt())
    call = call_kwargs(request, BY_TYPE[T2V], _prompt())
    assert "image" not in call and "last_image" not in call and "references" not in call
    assert call["output_type"] == "pil"
    assert set(call) >= {"prompt", "num_frames", "height", "width", "num_inference_steps"}


def test_the_seed_is_resolved_to_a_concrete_value() -> None:
    """-1 means random, but the take has to record what was actually used."""
    request = build_request(BY_TYPE[T2V], {**_defaults(T2V), "seed": -1}, _prompt())
    assert request.seed >= 0
    fixed = build_request(BY_TYPE[T2V], {**_defaults(T2V), "seed": 99}, _prompt())
    assert fixed.seed == 99


# --- recognising checkpoints ----------------------------------------------------------------------


def _fake_checkpoint(
    path: Path, keys: dict[str, list[int]], dtypes: dict[str, str] | None = None
) -> Path:
    header = {
        name: {"dtype": (dtypes or {}).get(name, "BF16"), "shape": shape, "data_offsets": [0, 0]}
        for name, shape in keys.items()
    }
    blob = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(blob)) + blob)
    return path


_H3_PROBE = {"blocks.0.attn.qkv_proj.weight": [21504, 5376]}


@pytest.fixture()
def models_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("INLINE_MODELS_DIR", str(tmp_path))
    reqs._inspect_cached.cache_clear()
    (tmp_path / "diffusion_models").mkdir(parents=True)
    return tmp_path


def test_an_h3_checkpoint_is_recognised_by_header_not_name(models_root: Path) -> None:
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "renamed_by_a_user.safetensors", _H3_PROBE
    )
    assert reqs.inspect_file(path).usable


def test_another_architecture_is_not_offered(models_root: Path) -> None:
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_looking_name.safetensors",
        {"blocks.0.attn.qkv_proj.weight": [9216, 3072]},
    )
    assert not reqs.inspect_file(path).is_h3


def test_a_pruned_bf16_build_is_accepted(models_root: Path) -> None:
    """40.2 GB against 66.3 GB, and the loader reads its AdaLN table directly."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_bf16.safetensors",
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
    )
    candidate = reqs.inspect_file(path)
    assert candidate.is_h3 and candidate.pruned and candidate.usable
    assert candidate.reason == ""


def test_a_pruned_fp8_build_is_accepted(models_root: Path) -> None:
    """21.0 GB. A scalar scale per weight and no rotation, so it dequantises exactly."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_fp8_scaled.safetensors",
        {
            **_H3_PROBE,
            "adaln_t_table": [1025, 8],
            "blocks.0.attn.qkv_proj.comfy_quant": [27],
            "blocks.0.attn.qkv_proj.weight_scale": [],
        },
        dtypes={"blocks.0.attn.qkv_proj.weight": "F8_E4M3"},
    )
    candidate = reqs.inspect_file(path)
    assert candidate.usable and candidate.quantisation == "float8_e4m3fn"
    # A reason on a loadable file reads as a refusal to anything that shows it.
    assert candidate.reason == ""


def test_an_int8_convrot_build_is_offered(models_root: Path) -> None:
    """ComfyUI's int8 runs natively, so it is offered like the fp8 build."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        {
            **_H3_PROBE,
            "adaln_t_table": [1025, 8],
            "blocks.0.attn.qkv_proj.comfy_quant": [70],
        },
        dtypes={"blocks.0.attn.qkv_proj.weight": "I8"},
    )
    candidate = reqs.inspect_file(path)
    assert candidate.usable and candidate.quantisation == "int8"
    assert candidate.reason == ""


def test_the_popup_estimate_sizes_an_int8_build_the_way_the_loader_will(models_root: Path) -> None:
    """The popup and the loader must not disagree about the same file.

    The estimate builds its own footprint, so it used to discount an int8 build that the loader does
    not, promising "int8 resident, fits" for a plan that actually streams. A warning the render then
    contradicts is worse than no warning, which is the provider's own rule.
    """
    from inline_core.device.memory import MemoryPolicy
    from inline_core.device.policy import ModelFootprint
    from inline_core.device.types import Device, DeviceKind
    from inline_core.models.minimaxh3.provider import MiniMaxH3Provider

    _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors",
        {
            **_H3_PROBE,
            "adaln_t_table": [1025, 8],
            "blocks.0.attn.qkv_proj.comfy_quant": [70],
        },
        dtypes={"blocks.0.attn.qkv_proj.weight": "I8"},
    )
    # The 5080 from the report: 16 GiB reads as ~17.1 decimal GB, 32 GiB of RAM as ~34.4.
    policy = MemoryPolicy(Device(DeviceKind.CUDA, 0), vram_gb=17.1, ram_gb=34.4)
    seen: list[ModelFootprint] = []
    original = policy.estimate_fit

    def capture(footprint: ModelFootprint) -> object:
        seen.append(footprint)
        return original(footprint)

    policy.estimate_fit = capture  # type: ignore[method-assign]
    assert MiniMaxH3Provider("fl2va").estimate(policy) is not None
    # The flag, not the verdict: this fixture is a header with no bytes behind it, so every rung
    # fits and the verdict says nothing. What matters is that the ladder was told not to discount.
    assert seen and seen[0].prequantized is True


def test_int8_without_a_comfy_marker_is_refused(models_root: Path) -> None:
    """Bare int8 carries no recipe to read it by, so it is named unknown and refused."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_mystery_int8.safetensors",
        _H3_PROBE,
        dtypes={"blocks.0.attn.qkv_proj.weight": "I8"},
    )
    assert reqs.inspect_file(path).quantisation == "unknown"
    assert not reqs.inspect_file(path).usable


def test_an_unrecognised_quantisation_is_refused_rather_than_guessed(models_root: Path) -> None:
    """A comfy_quant format we do not know would render a plausible wrong video, not raise."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_something_new.safetensors",
        {**_H3_PROBE, "blocks.0.attn.qkv_proj.comfy_quant": [40]},
    )
    assert not reqs.inspect_file(path).usable


def test_an_int8_build_is_sized_at_a_byte_per_quantised_param(models_root: Path) -> None:
    """Its codes are never unpacked, so sizing them as bf16 would double what it places."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / "minimax_h3_fl2va_int8_convrot.safetensors",
        {**_H3_PROBE, "blocks.0.attn.qkv_proj.comfy_quant": [72]},
        dtypes={"blocks.0.attn.qkv_proj.weight": "I8"},
    )
    rows, cols = _H3_PROBE["blocks.0.attn.qkv_proj.weight"]
    assert reqs.resident_bytes(path) == rows * cols + 72 * 2


def test_the_picker_offers_the_usable_file_and_explains_the_rest(models_root: Path) -> None:
    _fake_checkpoint(models_root / "diffusion_models" / "good.safetensors", _H3_PROBE)
    _fake_checkpoint(
        models_root / "diffusion_models" / "pruned.safetensors",
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
    )
    provider = MiniMaxH3Provider("fl2va")

    assert provider.catalog_options("diffusion_models") == [
        "good.safetensors",
        "pruned.safetensors",
    ]
    assert provider.rejected() == []
    assert provider.catalog_options("loras") is None  # not ours to filter


def test_a_picked_transformer_wins_over_the_default_name(models_root: Path) -> None:
    """The dropdown is the recovery path for a renamed checkpoint, so an explicit pick beats the
    expected filename even when that filename is sitting right there."""
    default = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE
    )
    picked = _fake_checkpoint(
        models_root / "diffusion_models" / "renamed_by_a_user.safetensors", _H3_PROBE
    )

    assert reqs.resolve_transformer("fl2va") == default
    assert reqs.resolve_transformer("fl2va", "renamed_by_a_user.safetensors") == picked


def test_a_pick_that_is_not_there_falls_back_rather_than_failing(models_root: Path) -> None:
    default = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE
    )
    assert reqs.resolve_transformer("fl2va", "no_such_file.safetensors") == default
    assert reqs.resolve_transformer("fl2va", "") == default
    assert reqs.resolve_transformer("fl2va", None) == default


def test_a_picked_transformer_is_what_gets_sized(models_root: Path) -> None:
    """A footprint taken from the default name would be zero once the pick is a renamed file, and a
    zero footprint makes the fit ladder wave through a model that cannot load."""
    picked = _fake_checkpoint(
        models_root / "diffusion_models" / "renamed_by_a_user.safetensors", _H3_PROBE
    )
    assert reqs.footprint_bytes("fl2va", factorised=False)["diffusion_bytes"] == 0

    raw = reqs.footprint_bytes("fl2va", factorised=False, transformer=picked)["diffusion_bytes"]
    assert raw == reqs.resident_bytes(picked) > 0


def test_the_factorised_share_comes_off_whichever_file_was_picked(models_root: Path) -> None:
    """The two knobs compose: the pick decides *which* file is sized, ``factorised`` decides how
    much of it the policy is told to place."""
    picked = _fake_checkpoint(
        models_root / "diffusion_models" / "renamed_by_a_user.safetensors", _H3_PROBE
    )
    raw = reqs.footprint_bytes("fl2va", factorised=False, transformer=picked)["diffusion_bytes"]
    placed = reqs.footprint_bytes("fl2va", factorised=True, transformer=picked)["diffusion_bytes"]
    assert placed == int(raw * (1 - reqs.ADALN_SHARE)) < raw


def test_header_reads_are_cached_against_size_and_mtime(models_root: Path) -> None:
    path = _fake_checkpoint(models_root / "diffusion_models" / "a.safetensors", _H3_PROBE)
    assert reqs.inspect_file(path).usable

    _fake_checkpoint(path, {"something.else": [4, 4]})
    # Same path, different bytes: the cache key includes size, so this is re-read rather than stale.
    assert not reqs.inspect_file(path).is_h3


# --- the provider ---------------------------------------------------------------------------------


def test_the_reference_node_requires_the_other_partition(models_root: Path) -> None:
    """Each partition asks only for its own transformer, and asks for the int8 build by default."""
    fl2va = {c.id: c for c in MiniMaxH3Provider("fl2va").components()}
    ref2va = {c.id: c for c in MiniMaxH3Provider("ref2va").components()}
    assert not fl2va["h3-fl2va-int8"].optional and fl2va["h3-ref2va-int8"].optional
    assert not ref2va["h3-ref2va-int8"].optional and ref2va["h3-fl2va-int8"].optional
    # bf16 is the training route and fp8 an alternative, never a second thing to download.
    for entries in (fl2va, ref2va):
        for other in ("h3-fl2va", "h3-ref2va", "h3-fl2va-fp8", "h3-ref2va-fp8"):
            assert entries[other].optional, other


def test_the_folder_components_declare_a_repo_folder(models_root: Path) -> None:
    by_id = {c.id: c for c in MiniMaxH3Provider().components()}
    assert by_id["h3-text-encoder"].is_folder and by_id["h3-processor"].is_folder
    assert not by_id["h3-fl2va"].is_folder and by_id["h3-fl2va"].repo_file.endswith(".safetensors")


def test_the_default_nvfp4_encoder_is_found_without_a_pick(models_root: Path) -> None:
    """The popup downloads the nvfp4 file by default, so the node has to find it without a pick."""
    encoders = models_root / "text_encoders"
    encoders.mkdir()
    (encoders / reqs.ENCODER_NVFP4_FILE).write_bytes(b"x")
    assert reqs.resolve_encoder() == encoders / reqs.ENCODER_NVFP4_FILE
    assert MiniMaxH3Provider().resolved()["text_encoder"] == reqs.ENCODER_NVFP4_FILE
    # A pick whose file is gone falls back to the encoder on disk.
    assert reqs.resolve_encoder("gone.safetensors") == encoders / reqs.ENCODER_NVFP4_FILE


def test_provenance_survives_a_rename(models_root: Path) -> None:
    """The two partitions are indistinguishable by inspection, so this is the only record."""
    renamed = _fake_checkpoint(
        models_root / "diffusion_models" / "my_ref_model.safetensors", _H3_PROBE
    )
    assert reqs.resolve_transformer("ref2va") is None

    reqs.record_provenance("ref2va", renamed.name)

    assert reqs.resolve_transformer("ref2va") == renamed


def test_each_blockset_gets_its_denoiser_under_the_name_it_declares() -> None:
    """Ref2VA calls it `transformer_ref`, FL2VA calls it `transformer`, and `update_components`
    only warns about a name it does not know. Pass the wrong one and the pipeline ends up with no
    denoiser at all, which surfaces much later as a missing attribute part-way into a render."""
    pytest.importorskip("torch")
    from inline_core.models.minimaxh3.pipeline import _denoiser_name
    from inline_core.models.minimaxh3.vendor import MiniMaxH3Blocks, MiniMaxH3Ref2VABlocks

    assert _denoiser_name(MiniMaxH3Blocks()) == "transformer"
    assert _denoiser_name(MiniMaxH3Ref2VABlocks()) == "transformer_ref"


def test_a_pruned_build_is_sized_by_what_it_becomes_not_its_file_size(models_root: Path) -> None:
    """Under-sizing is the dangerous direction: the fit ladder would promise a machine that then
    dies to a host-RAM OOM kill instead of raising. A pruned build has already lost its AdaLN
    branch, so taking the usual 39 percent off it a second time under-counts by that much again."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FILE,
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
    )
    resident = reqs.resident_bytes(path)
    assert resident == (21504 * 5376 + 1025 * 8) * 2
    sizes = reqs.footprint_bytes("fl2va", transformer=path)
    assert sizes["diffusion_bytes"] == resident


def test_an_unpruned_build_still_has_the_adaln_share_taken_off(models_root: Path) -> None:
    path = _fake_checkpoint(models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE)
    sizes = reqs.footprint_bytes("fl2va", transformer=path)
    assert sizes["diffusion_bytes"] == int(reqs.resident_bytes(path) * (1 - reqs.ADALN_SHARE))


def test_an_fp8_build_is_sized_at_its_dequantised_weight(models_root: Path) -> None:
    """The file is half the size it will occupy, and sizing from disk would halve the estimate."""
    path = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FILE,
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
        dtypes={"blocks.0.attn.qkv_proj.weight": "F8_E4M3"},
    )
    expected = (21504 * 5376 + 1025 * 8) * 2
    assert reqs.footprint_bytes("fl2va", transformer=path)["diffusion_bytes"] == expected


def test_a_pruned_build_is_not_factorised_again(models_root: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Re-running the transform would multiply a rank-8 projection by a full-width basis. The load
    fails long before that, at the first shape mismatch, so this asserts the flag rather than the
    crash."""
    pytest.importorskip("torch")
    from inline_core.models.minimaxh3 import pipeline as pl

    path = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FILE,
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
    )
    for folder in ("MiniMax-H3-text-encoder", "MiniMax-H3-processor"):
        (models_root / "text_encoders" / folder).mkdir(parents=True, exist_ok=True)
    for name in (reqs.VIDEO_VAE_FILE, reqs.AUDIO_VAE_FILE):
        (models_root / "vae").mkdir(parents=True, exist_ok=True)
        (models_root / "vae" / name).write_bytes(b"")
    seen: dict[str, object] = {}

    def stop(*_a: object, **kw: object) -> None:
        seen.update(kw)
        raise RuntimeError("stop here")

    monkeypatch.setattr(pl.reqs, "footprint_bytes", stop)
    with pytest.raises(RuntimeError, match="stop here"):
        pl.load_pipeline(_NullPolicy(), params={"model": path.name}, partition="fl2va")
    assert seen["factorised"] is False


class _NullPolicy:
    """Enough policy for the resolve-and-size prologue, which is all this reaches."""

    def set_footprint(self, *_a: object) -> None: ...
    def fit_estimate(self) -> None: return None
    def free_swap_mb(self) -> None: return None


def test_generation_asks_for_the_int8_builds_and_training_for_bf16(models_root: Path) -> None:
    """A third of the download and it stays int8 in VRAM, so a fresh install fetches it first.
    Training still names bf16: a pruned build renders, it does not fine-tune."""
    entries = {c.id: c for c in reqs.components("fl2va")}
    int8 = entries["h3-fl2va-int8"]
    assert not int8.optional and int8.filename == reqs.FL2VA_INT8_FILE
    assert "generation only" in int8.label
    assert entries["h3-fl2va"].optional and entries["h3-fl2va-fp8"].optional
    assert "needed to train" in entries["h3-fl2va"].label
    assert not entries["h3-video-vae-int8"].optional and entries["h3-video-vae"].optional

    training = {c.id: c for c in reqs.components("fl2va", pruned_substitutes=False)}
    assert not training["h3-fl2va"].optional and training["h3-fl2va-int8"].optional


def test_training_refuses_a_pruned_build_by_name(models_root: Path) -> None:
    """It would otherwise fail reading a timestep tensor the file does not contain, which reads
    like a corrupt download rather than the wrong build."""
    pytest.importorskip("torch")
    from inline_core.training import h3 as train_h3

    path = _fake_checkpoint(
        models_root / "diffusion_models" / reqs.FL2VA_FP8_FILE,
        {**_H3_PROBE, "adaln_t_table": [1025, 8]},
    )
    with pytest.raises(RuntimeError, match="pruned MiniMax H3 build"):
        train_h3._refuse_pruned(path)


def test_training_accepts_the_full_build(models_root: Path) -> None:
    pytest.importorskip("torch")
    from inline_core.training import h3 as train_h3

    path = _fake_checkpoint(models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE)
    train_h3._refuse_pruned(path)  # does not raise


# --- per-step progress ---------------------------------------------------------------------------


class _FakeBar:
    def __init__(self) -> None:
        self.updates = 0

    def __enter__(self) -> _FakeBar:
        return self

    def __exit__(self, *_exc: object) -> bool:
        return False

    def update(self, n: int = 1) -> None:
        self.updates += n


class _FakeLoop:
    """Stands in for the vendored denoise block: it has a loop_step and drives a progress bar."""

    def __init__(self) -> None:
        self.bar = _FakeBar()
        self.progress_bar = lambda total=None, **_kw: self.bar

    def loop_step(self) -> None: ...


def test_step_progress_hooks_the_denoise_loop() -> None:
    """The modular loop has no callback_on_step_end, so the progress bar is the only per-step hook.
    Without it a long denoise emits nothing and the UI shows 'loading model' for the whole render."""
    from inline_core.models import pipeline_runtime as rt

    loop = _FakeLoop()

    class _Blocks:
        sub_blocks = {"denoise": loop}

    class _Pipe:
        blocks = _Blocks()

    seen: list[tuple[int, int]] = []
    assert rt.attach_step_progress(_Pipe(), lambda done, total: seen.append((done, total)))

    with loop.progress_bar(total=3) as bar:
        for _ in range(3):
            bar.update()

    assert seen == [(1, 3), (2, 3), (3, 3)]
    assert loop.bar.updates == 3  # the real bar is still driven


def test_step_progress_reports_when_there_is_no_loop_to_hook() -> None:
    class _Pipe:
        blocks = None

    from inline_core.models import pipeline_runtime as rt

    assert rt.attach_step_progress(_Pipe(), lambda *_a: None) is False


def test_step_progress_survives_the_blocks_property_returning_a_copy() -> None:
    """``ModularPipeline.blocks`` is a property that deepcopies, so patching what it returns is a
    silent no-op. This is the bug that made the hook look installed while the UI showed nothing."""
    from inline_core.models import pipeline_runtime as rt

    loop = _FakeLoop()

    class _Blocks:
        sub_blocks = {"denoise": loop}

    class _Pipe:
        _blocks = _Blocks()

        @property
        def blocks(self) -> object:
            import copy

            return copy.deepcopy(self._blocks)

    seen: list[tuple[int, int]] = []
    assert rt.attach_step_progress(_Pipe(), lambda done, total: seen.append((done, total)))

    with loop.progress_bar(total=2) as bar:
        bar.update()
        bar.update()
    assert seen == [(1, 2), (2, 2)]


def test_re_attaching_replaces_the_hook_instead_of_stacking() -> None:
    """The pipeline is cached across renders, so attach runs again on the same loop object.

    Wrapping instead of replacing kept every earlier run's callback alive. Those closures hold the
    run's cancel token, and a cancelled token stays cancelled, so one cancelled render made every
    later render raise at its first step.
    """
    from inline_core.models import pipeline_runtime as rt

    loop = _FakeLoop()

    class _Blocks:
        sub_blocks = {"denoise": loop}

    class _Pipe:
        _blocks = _Blocks()

    pipe = _Pipe()
    first: list[tuple[int, int]] = []
    second: list[tuple[int, int]] = []
    rt.attach_step_progress(pipe, lambda d, t: first.append((d, t)))
    rt.attach_step_progress(pipe, lambda d, t: second.append((d, t)))

    with loop.progress_bar(total=2) as bar:
        bar.update()
        bar.update()

    assert second == [(1, 2), (2, 2)]
    assert first == []  # the earlier run's callback is gone, not merely outvoted
    assert loop.bar.updates == 2  # and the real bar is driven once per step, not twice


def test_a_cancelled_run_does_not_poison_the_next_one() -> None:
    """The symptom the stacking caused: render, cancel, then every later render dies immediately."""
    from inline_core.errors import CancelledError
    from inline_core.models import pipeline_runtime as rt

    loop = _FakeLoop()

    class _Blocks:
        sub_blocks = {"denoise": loop}

    class _Pipe:
        _blocks = _Blocks()

    pipe = _Pipe()

    def cancelled(_done: int, _total: int) -> None:
        raise CancelledError("Run cancelled.")

    rt.attach_step_progress(pipe, cancelled)
    rt.attach_step_progress(pipe, lambda _d, _t: None)

    with loop.progress_bar(total=1) as bar:
        bar.update()  # must not raise: the cancelled run's callback is no longer installed


def test_any_one_transformer_build_satisfies_the_partition(models_root: Path) -> None:
    """A box holding only the fp8 build was told its 66.3 GB bf16 twin was missing: the ref2va fp8
    file was declared nowhere at all, so the only reference transformer on offer was one most
    cards cannot hold. A partition needs *a* transformer, not a particular one."""
    fresh = {c.id: c for c in MiniMaxH3Provider("ref2va").components()}
    assert not fresh["h3-ref2va-int8"].optional, "with nothing on disk the slot still needs one"

    (models_root / "diffusion_models" / reqs.REF2VA_FP8_FILE).write_bytes(b"x")
    held = {c.id: c for c in MiniMaxH3Provider("ref2va").components()}
    assert held["h3-ref2va-fp8"].present
    assert held["h3-ref2va-int8"].optional, "holding fp8 is not missing the int8 build"
    # The other partition is unaffected: its own slot is still unsatisfied.
    assert not {c.id: c for c in MiniMaxH3Provider("fl2va").components()}["h3-fl2va-int8"].optional


def test_both_partitions_offer_an_fp8_build(models_root: Path) -> None:
    """FL2VA had one and ref2va did not, which is the asymmetry that hid the smaller build."""
    by_id = {c.id: c for c in MiniMaxH3Provider().components()}
    for component_id, filename in (
        ("h3-fl2va-fp8", reqs.FL2VA_FP8_FILE),
        ("h3-ref2va-fp8", reqs.REF2VA_FP8_FILE),
    ):
        assert by_id[component_id].filename == filename
        assert by_id[component_id].repo_file.endswith(filename)


def test_the_int8_builds_are_the_default_picks(models_root: Path) -> None:
    """With every build on disk, the node renders with int8 unless the dropdown says otherwise."""
    for name in (reqs.FL2VA_FILE, reqs.FL2VA_INT8_FILE, reqs.FL2VA_FP8_FILE):
        (models_root / "diffusion_models" / name).write_bytes(b"x")
    (models_root / "vae").mkdir()
    for name in (reqs.VIDEO_VAE_FILE, reqs.VIDEO_VAE_INT8_FILE):
        (models_root / "vae" / name).write_bytes(b"x")

    assert reqs.resolve_transformer("fl2va").name == reqs.FL2VA_INT8_FILE
    assert reqs.resolve_video_vae().name == reqs.VIDEO_VAE_INT8_FILE
    assert reqs.resolve_video_vae(reqs.VIDEO_VAE_FILE).name == reqs.VIDEO_VAE_FILE
    assert reqs.resolve_transformer("fl2va", reqs.FL2VA_FILE).name == reqs.FL2VA_FILE


def test_a_downloaded_int8_build_is_remembered_as_its_partition(models_root: Path) -> None:
    """Only the bf16 ids were recorded, so a renamed int8 or fp8 file could not be told apart."""
    provider = MiniMaxH3Provider("ref2va")
    by_id = {c.id: c for c in provider.components()}
    path = models_root / "diffusion_models" / "renamed.safetensors"
    path.write_bytes(b"x")

    provider.after_download(by_id["h3-ref2va-int8"], path)

    assert reqs.resolve_transformer("ref2va") == path
    assert reqs.resolve_transformer("fl2va") is None


def test_the_reference_node_is_not_offered_the_fl2va_file(models_root: Path) -> None:
    """With only FL2VA on disk the UI took the first option and ran ref2va on FL2VA weights."""
    for name in (reqs.FL2VA_INT8_FILE, "my_h3.safetensors"):
        _fake_checkpoint(models_root / "diffusion_models" / name, _H3_PROBE)

    assert MiniMaxH3Provider("ref2va").catalog_options("diffusion_models") == ["my_h3.safetensors"]
    assert reqs.FL2VA_INT8_FILE in MiniMaxH3Provider("fl2va").catalog_options("diffusion_models")

    reqs.record_provenance("ref2va", "my_h3.safetensors")
    assert MiniMaxH3Provider("fl2va").catalog_options("diffusion_models") == [reqs.FL2VA_INT8_FILE]


def test_training_never_resolves_the_pruned_int8_build(models_root: Path) -> None:
    """Both on disk, as on the cloud volume: training must land on bf16, not refuse int8."""
    for name in (reqs.FL2VA_FILE, reqs.FL2VA_INT8_FILE):
        (models_root / "diffusion_models" / name).write_bytes(b"x")
    (models_root / "vae").mkdir()
    for name in (reqs.VIDEO_VAE_FILE, reqs.VIDEO_VAE_INT8_FILE):
        (models_root / "vae" / name).write_bytes(b"x")

    assert reqs.resolve_transformer("fl2va", for_training=True).name == reqs.FL2VA_FILE
    assert reqs.resolve_video_vae(for_training=True).name == reqs.VIDEO_VAE_FILE
    training = {c.id: c for c in reqs.components("fl2va", pruned_substitutes=False)}
    assert not training["h3-video-vae"].optional or training["h3-video-vae"].present


def test_a_cached_pipeline_is_reused_even_when_free_ram_looks_short(  # type: ignore[no-untyped-def]
    models_root: Path, monkeypatch
) -> None:
    """The check ran before the cache lookup, so the pipeline already resident counted against
    free RAM and a second render on the same model refused to start."""
    pytest.importorskip("torch")
    from inline_core.device.policy import Quantization
    from inline_core.models import pipeline_runtime as rt
    from inline_core.models.minimaxh3 import pipeline as pl

    path = _fake_checkpoint(models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE)
    for folder in ("MiniMax-H3-text-encoder", "MiniMax-H3-processor"):
        (models_root / "text_encoders" / folder).mkdir(parents=True, exist_ok=True)
    for name in (reqs.VIDEO_VAE_FILE, reqs.AUDIO_VAE_FILE):
        (models_root / "vae").mkdir(parents=True, exist_ok=True)
        (models_root / "vae" / name).write_bytes(b"")
    monkeypatch.setattr(
        pl.reqs, "footprint_bytes", lambda *_a, **_k: {"diffusion_bytes": 40e9, "vae_bytes": 1}
    )
    built: list[object] = []

    def build(*_a: object, **_k: object) -> object:
        built.append(object())
        return built[-1]

    monkeypatch.setattr(pl, "_build", build)

    class Policy(_NullPolicy):
        free_mb = 200 * 1024

        def free_ram_mb(self) -> int:
            return self.free_mb

        def quantization(self) -> Quantization:
            return Quantization.INT8

    policy = Policy()
    rt.PIPELINES.clear()
    try:
        first = pl.load_pipeline(policy, params={"model": path.name}, partition="fl2va")
        policy.free_mb = 4 * 1024  # what the first pipeline itself now occupies
        again = pl.load_pipeline(policy, params={"model": path.name}, partition="fl2va")
        assert again is first and len(built) == 1
    finally:
        rt.PIPELINES.clear()


def test_the_packed_encoder_loads_at_the_cards_dtype_not_the_files() -> None:
    """A bf16 file on a card the policy runs in fp16 left the vision tower bf16 beside an fp16
    transformer. Before Ampere bf16 attention has no memory-efficient kernel, so one reference
    asked SDPA for 16 GiB of scores and OOM'd; fp16 at the same shape needs 3.4 GiB. The cast must
    not touch quantisation storage, where a silently converted float8 scale renders a wrong clip.
    """
    import torch

    from inline_core.models.minimaxh3.pipeline import _load_into

    class _Slots(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = torch.nn.Linear(4, 4).to(torch.float16)
            self.register_buffer("weight", torch.empty(4, 2, dtype=torch.uint8))
            self.register_buffer("weight_scale", torch.empty(4, dtype=torch.float8_e4m3fn))
            self.register_buffer("weight_scale_2", torch.empty((), dtype=torch.float32))

    stored = {
        "lin.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
        "lin.bias": torch.zeros(4, dtype=torch.bfloat16),
        "weight": torch.ones(4, 2, dtype=torch.uint8),
        "weight_scale": torch.ones(4, dtype=torch.float8_e4m3fn),
        "weight_scale_2": torch.ones((), dtype=torch.float32),
    }

    class _Handle:
        def get_tensor(self, key: str) -> torch.Tensor:
            return stored[key]

    model = _Slots()
    assert _load_into(model, _Handle(), set(stored), skip=set()) == set()

    got = {n: t.dtype for n, t in [*model.named_parameters(), *model.named_buffers()]}
    assert got["lin.weight"] is torch.float16, "the file's bf16 must take the slot's dtype"
    assert got["lin.bias"] is torch.float16
    assert got["weight"] is torch.uint8, "packed nvfp4 weights are not a compute dtype"
    assert got["weight_scale"] is torch.float8_e4m3fn, "a cast scale is a silently wrong render"
    assert got["weight_scale_2"] is torch.float32


def _h3_setup(models_root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Any, Any, Path]:
    from inline_core.device.policy import Quantization
    from inline_core.models.minimaxh3 import pipeline as pl

    path = _fake_checkpoint(models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE)
    for folder in ("MiniMax-H3-text-encoder", "MiniMax-H3-processor"):
        (models_root / "text_encoders" / folder).mkdir(parents=True, exist_ok=True)
    for name in (reqs.VIDEO_VAE_FILE, reqs.AUDIO_VAE_FILE):
        (models_root / "vae").mkdir(parents=True, exist_ok=True)
        (models_root / "vae" / name).write_bytes(b"")
    def sizes(*_a: object, **_k: object) -> dict[str, float]:
        return {"diffusion_bytes": 40e9, "vae_bytes": 1}

    monkeypatch.setattr(pl.reqs, "footprint_bytes", sizes)
    monkeypatch.delenv("INLINE_LORA_MODE", raising=False)

    class Policy(_NullPolicy):
        def free_ram_mb(self) -> int:
            return 200 * 1024

        def quantization(self) -> Quantization:
            return Quantization.INT8

    return pl, Policy(), path


def _h3_lora(root: Path, name: str, module: str, shape: tuple[int, int]) -> Any:
    import torch
    from safetensors.torch import save_file

    from inline_core.graph.loader_runners import LoraRef

    out, width = shape
    file = root / name
    save_file(
        {
            f"{module}.lora_A.weight": torch.ones(1, width),
            f"{module}.lora_B.weight": torch.ones(out, 1),
        },
        str(file),
    )
    return LoraRef(str(file), 1.0)


def test_an_h3_lora_swap_keeps_the_cached_base(
    models_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fused LoRAs keyed the cache, so every new stack re-streamed 62 GB; live ones attach to it."""
    torch = pytest.importorskip("torch")
    from inline_core.models import pipeline_runtime as rt

    pl, policy, path = _h3_setup(models_root, monkeypatch)
    builds: list[object] = []

    class Pipe:
        _inline_denoiser = "transformer"

        def __init__(self) -> None:
            self.transformer = torch.nn.Sequential(torch.nn.Linear(4, 4))

    def build(*_a: object, **kw: object) -> object:
        builds.append(kw["loras"])
        return Pipe()

    monkeypatch.setattr(pl, "_build", build)
    def none_blocked(*_a: object, **_k: object) -> list[str]:
        return []

    monkeypatch.setattr(pl, "_live_blockers", none_blocked)
    one = _h3_lora(models_root, "one.safetensors", "0", (4, 4))
    two = _h3_lora(models_root, "two.safetensors", "0", (4, 4))
    rt.PIPELINES.clear()
    try:
        params = {"model": path.name}
        first = pl.load_pipeline(policy, params=params, partition="fl2va", loras=(one,))
        second = pl.load_pipeline(policy, params=params, partition="fl2va", loras=(two,))
        assert first is second and builds == [()]
        assert len(first.transformer[0]._forward_hooks) == 1
    finally:
        rt.PIPELINES.clear()


def test_an_h3_lora_on_the_factorised_adaln_still_fuses(
    models_root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Factorisation narrows that layer to rank 8 after planning, so no live adapter fits it."""
    pytest.importorskip("torch")
    from inline_core.models import pipeline_runtime as rt

    pl, policy, path = _h3_setup(models_root, monkeypatch)
    builds: list[object] = []

    def build(*_a: object, **kw: object) -> object:
        builds.append(kw["loras"])
        return object()

    monkeypatch.setattr(pl, "_build", build)
    adaln = _h3_lora(
        models_root, "adaln.safetensors", "transformer_blocks.0.adaln_proj.linear", (96768, 2688)
    )
    rt.PIPELINES.clear()
    try:
        pl.load_pipeline(policy, params={"model": path.name}, partition="fl2va", loras=(adaln,))
        assert builds == [(adaln,)]
    finally:
        rt.PIPELINES.clear()


def test_the_h3_precheck_passes_an_attention_lora(models_root: Path) -> None:
    pytest.importorskip("torch")
    from inline_core.models.minimaxh3 import pipeline as pl

    path = _fake_checkpoint(models_root / "diffusion_models" / reqs.FL2VA_FILE, _H3_PROBE)
    to_q = _h3_lora(models_root, "q.safetensors", "transformer_blocks.0.attn.to_q", (7168, 5376))

    assert pl._live_blockers(path, (to_q,), reshaped=True) == []
