"""Train a base bigger than the card: frozen block weights wait in pinned host RAM."""

from __future__ import annotations

from typing import Any

#: Held back for the CUDA context, the allocator's slack and the LoRA's optimizer state.
MARGIN_BYTES = 1_200_000_000


def blocks_to_swap(
    card_bytes: int,
    resident_bytes: int,
    block_bytes: list[int],
    activation_bytes: int,
) -> int:
    """The fewest leading blocks to keep off the card so the rest, plus activations, fit it."""
    room = card_bytes - MARGIN_BYTES - activation_bytes - resident_bytes
    # The lent block and the one prefetched behind it are on the card, so both count.
    largest = max(block_bytes, default=0)
    total = sum(block_bytes)
    for swapped in range(len(block_bytes) + 1):
        on_card = total - sum(block_bytes[:swapped]) + largest * min(swapped, 2)
        if on_card <= room:
            return swapped
    return len(block_bytes)


def frozen_tensors(module: Any) -> list[Any]:
    """A block's frozen parameters and buffers; the LoRA's trainable weights stay put."""
    found: list[Any] = [p for p in module.parameters() if not p.requires_grad]
    found.extend(module.buffers())
    return found


class BlockSwap:
    """Lends swapped blocks' frozen weights to the card, prefetching the next on a side stream."""

    def __init__(self, blocks: Any, swapped: int, device: Any, rest: Any = None) -> None:
        import torch

        self.device: Any = torch.device(device)
        self.blocks = list(blocks)
        self.swapped = set(range(swapped))
        # A tensor shared with another block or the rest of the model must never leave the card.
        counts: dict[int, int] = {}
        for block in [*self.blocks, *([] if rest is None else [rest])]:
            for t in {id(t): t for t in frozen_tensors(block)}.values():
                counts[id(t)] = counts.get(id(t), 0) + 1
        self.host: dict[int, list[tuple[Any, Any]]] = {}
        for i in sorted(self.swapped):
            pairs: list[tuple[Any, Any]] = []
            for t in {id(t): t for t in frozen_tensors(self.blocks[i])}.values():
                if counts[id(t)] > 1:
                    continue
                pinned = t.data.to("cpu")
                if self.device.type == "cuda":
                    pinned = pinned.pin_memory()
                t.data = pinned
                pairs.append((t, pinned))
            self.host[i] = pairs
        self.lent: int | None = None
        self.prev: int | None = None
        self.ready: dict[int, tuple[Any, list[Any]]] = {}
        self.side: Any = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

    def lend(self, i: int) -> None:
        """Put block ``i`` on the card, returning whichever block was there before."""
        if i not in self.swapped:
            return
        if self.lent != i:
            if self.lent is not None:
                self.give_back(self.lent)
            self._adopt(i)
        self._prefetch(self._next(i))
        self.prev = i

    def _next(self, i: int) -> int:
        """Forward walks up, checkpoint recompute walks down; at either end it turns round."""
        if self.prev is None or self.prev == i:
            return i - 1 if i == max(self.swapped) else i + 1
        return i + 1 if i > self.prev else i - 1

    def _adopt(self, i: int) -> None:
        import torch

        staged = self.ready.pop(i, None)
        if staged is None:
            for t, pinned in self.host[i]:
                t.data = pinned.to(self.device, non_blocking=True)
        else:
            event, copies = staged
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(event)
            for (t, _), copy in zip(self.host[i], copies, strict=True):
                copy.record_stream(stream)  # allocated on the side stream, freed on this one
                t.data = copy
        self.lent = i

    def _prefetch(self, j: int) -> None:
        if self.side is None or j not in self.swapped or j == self.lent or j in self.ready:
            return
        import torch

        self.ready.clear()  # a mispredicted block's copies are simply dropped
        with torch.cuda.stream(self.side):
            copies = [pinned.to(self.device, non_blocking=True) for _, pinned in self.host[j]]
            event = torch.cuda.Event()
            event.record(self.side)
        self.ready[j] = (event, copies)

    def give_back(self, i: int) -> None:
        if self.lent != i:
            return
        for t, pinned in self.host[i]:
            t.data = pinned
        self.lent = None

    def install(self) -> None:
        """Lend inside each block's own forward, which checkpointing's recompute also calls."""
        # Given back only when the next block is lent, which is safe only under checkpointing.
        import functools

        for i in sorted(self.swapped):
            block = self.blocks[i]
            inner = block.forward

            def run(*args: Any, _i: int = i, _inner: Any = inner, **kwargs: Any) -> Any:
                self.lend(_i)
                return _inner(*args, **kwargs)

            block.forward = functools.update_wrapper(run, inner)


def _cuda_card(device: str) -> int | None:
    """Total VRAM of ``device``, or None when it is not a CUDA card."""
    import torch

    if not str(device).startswith("cuda") or not torch.cuda.is_available():
        return None
    props: Any = torch.cuda.get_device_properties(torch.device(device))
    return int(props.total_memory)


def card_below(need: int, device: str) -> bool:
    card = _cuda_card(device)
    return card is not None and card < need


def resident_bytes(on_disk: int, int8: bool) -> int:
    """Storing a bf16 file int8 at load halves it; an int8 file is already its resident size."""
    return on_disk // 2 if int8 and on_disk >= 12 * 1024**3 else on_disk


def _activation_bytes(arch: str, resolution: int) -> int:
    from . import models

    return models._activation_bytes(arch, resolution)  # pyright: ignore[reportPrivateUsage]


def swap_wanted(arch: str, file: str, device: str, int8: bool, resolution: int) -> bool:
    """Whether the whole base plus activations would overflow this card."""
    from pathlib import Path

    card = _cuda_card(device)
    if card is None:
        return False
    resident = resident_bytes(Path(file).stat().st_size, int8)
    return resident + _activation_bytes(arch, resolution) + MARGIN_BYTES > card


def _block_bytes(block: Any) -> int:
    return sum(t.numel() * t.element_size() for t in frozen_tensors(block))


def install_swap(transformer: Any, stack: str, arch: str, device: str, resolution: int) -> Any:
    """Size the swap from the card, move the adapter on, and lend ``stack`` blocks per forward."""
    import torch

    blocks = list(getattr(transformer, stack))
    swapped = blocks_to_swap(
        _cuda_card(device) or 0,
        sum(_block_bytes(c) for n, c in transformer.named_children() if n != stack),
        [_block_bytes(b) for b in blocks],
        _activation_bytes(arch, resolution),
    )
    for i, block in enumerate(blocks):
        if i >= swapped:
            block.to(device)
    for p in transformer.parameters():
        if p.requires_grad and p.device.type != torch.device(device).type:
            p.data = p.data.to(device)
    rest = torch.nn.ModuleList(c for n, c in transformer.named_children() if n != stack)
    swap = BlockSwap(blocks, swapped, device, rest)
    swap.install()
    print(f"Block swap: {swapped} of {len(blocks)} blocks from host RAM", flush=True)
    return swap


def reclaim() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
