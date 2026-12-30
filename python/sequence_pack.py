"""SequencePack 0.1.0. Pass an iterable of documents, each an iterable of IDs."""
from array import array
from typing import Iterable, Iterator, NamedTuple


class Slot(NamedTuple):
    input: int
    target: int
    segment: int
    position: int
    attention: int
    loss: int


def visible(block: tuple[Slot, ...], query: int, key: int) -> bool:
    """Causal attention within one segment. Padding and invalid indices are hidden."""
    if (type(query) is not int or type(key) is not int
            or not 0 <= key <= query < len(block)):
        return False
    a, b = block[query], block[key]
    return bool(a.attention and b.attention and a.segment and a.segment == b.segment)


def pack(documents: Iterable[Iterable[int]], width: int, vocab: int,
         pad: int = 0) -> Iterator[tuple[Slot, ...]]:
    """Yield immutable fixed-width blocks. Each document is validated before use."""
    if any(type(n) is not int for n in (width, vocab, pad)):
        raise TypeError("packing parameters must be integers")
    if not (1 <= width <= 65536 and 1 <= vocab <= 65536 and 0 <= pad < vocab):
        raise ValueError("invalid packing configuration")
    block = []
    padding = Slot(pad, pad, 0, 0, 0, 0)
    for document in documents:
        ids = array("H")
        for token in document:
            if len(ids) >= 4194304:
                raise ValueError("document too large")
            if type(token) is not int:
                raise TypeError("expected integer token ID")
            if not 0 <= token < vocab:
                raise ValueError("unknown token ID")
            ids.append(token)

        segment = block[-1].segment + 1 if block else 1
        position = 0
        for i, token in enumerate(ids):
            more = i + 1 < len(ids)
            block.append(Slot(token, ids[i + 1] if more else pad, segment, position,
                              1, int(more)))
            position += 1
            if len(block) == width:
                yield tuple(block)
                block.clear()
                segment, position = 1, 0
    if block:
        block.extend([padding] * (width - len(block)))
        yield tuple(block)
