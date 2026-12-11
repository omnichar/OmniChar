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
