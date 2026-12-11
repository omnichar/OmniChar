"""Block swap: how many blocks leave the card, and that swapping leaves the gradients unchanged."""

from __future__ import annotations

import pytest

from inline_core.training.blockswap import MARGIN_BYTES, blocks_to_swap

GB = 1024**3


def test_nothing_swaps_when_the_whole_base_fits() -> None:
    assert blocks_to_swap(48 * GB, GB, [GB // 4] * 34, 4 * GB) == 0


def test_a_small_card_swaps_the_fewest_blocks_that_fit_it() -> None:
    blocks = [GB // 4] * 34
    swapped = blocks_to_swap(8 * GB, GB, blocks, 2 * GB)
    room = 8 * GB - MARGIN_BYTES - 2 * GB - GB
    # The lent block and the prefetched one ride on top of the resident ones.
    assert sum(blocks[swapped:]) + 2 * (GB // 4) <= room
    assert sum(blocks[swapped - 1 :]) + 2 * (GB // 4) > room


def test_a_card_too_small_for_anything_swaps_every_block() -> None:
    assert blocks_to_swap(2 * GB, GB, [GB // 4] * 34, 2 * GB) == 34


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_swapping_under_checkpointing_gives_the_same_gradients(device: str) -> None:
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    from torch.utils import checkpoint

    from inline_core.training.blockswap import BlockSwap

    def model() -> tuple[object, object]:
        torch.manual_seed(0)
        blocks = torch.nn.ModuleList(torch.nn.Linear(8, 8) for _ in range(4)).to(device)
        for block in blocks:
            block.requires_grad_(False)
        lora = torch.nn.Parameter(torch.randn(8, device=device))
        return blocks, lora

    def run(blocks: object, lora: object) -> object:
        x = torch.randn(2, 8, generator=torch.Generator().manual_seed(1)).to(device)
        for block in blocks:  # type: ignore[attr-defined]
            x = checkpoint.checkpoint(block, x * lora, use_reentrant=False)  # type: ignore[no-untyped-call]
        x.sum().backward()  # type: ignore[attr-defined]
        return lora.grad.clone()  # type: ignore[attr-defined]

    plain = run(*model())
    blocks, lora = model()
    swap = BlockSwap(blocks, 3, device)
    swap.install()
    for _ in range(2):  # the second step starts from the block the first one ended on
        lora.grad = None  # type: ignore[attr-defined]
        assert torch.equal(run(blocks, lora), plain)  # type: ignore[arg-type]
    assert swap.lent in {0, 1, 2}


def test_a_tensor_shared_with_the_rest_of_the_model_stays_put() -> None:
    torch = pytest.importorskip("torch")
    from inline_core.training.blockswap import BlockSwap

    shared = torch.nn.Linear(4, 4).requires_grad_(False)
    blocks = [torch.nn.Sequential(shared), torch.nn.Linear(4, 4).requires_grad_(False)]
    swap = BlockSwap(blocks, 2, "cpu", torch.nn.ModuleList([shared]))
    assert swap.host[0] == []
    assert len(swap.host[1]) == 2
