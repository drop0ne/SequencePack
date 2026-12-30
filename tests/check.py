"""Test the independent implementations against a document-index oracle."""
from itertools import repeat
from pathlib import Path
import subprocess
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from sequence_pack import pack, visible


def fixture():
    return [[7 if i == 0 else 65535 if i == 1 else (i + d) % 97
             for i in range((d * 13) % 29)] for d in range(32)]


def oracle(docs, width):
    indexed = [(d, j) for d, doc in enumerate(docs) for j in range(len(doc))]
    for start in range(0, len(indexed), width):
        block = indexed[start:start + width]
        owners = [d for d, _ in block]
        segments = list(dict.fromkeys(owners))
        for q in range(width):
            if q >= len(block):
                yield (7, 7, 0, 0, 0, 0), "0" * width
                continue
            d, j = block[q]
            doc = docs[d]
            last = j == len(doc) - 1
            values = (doc[j], 7 if last else doc[j+1], segments.index(d) + 1,
                      q - owners.index(d), 1, int(not last))
            mask = "".join("1" if k <= q and owners[k] == d else "0" for k in range(width))
            yield values, mask


def check_python(docs, width):
    for block in pack(iter(docs), width, 65536, 7):
        assert len(block) == width
        assert not visible(block, -1, 0) and not visible(block, 0, width)
        assert not visible(block, width, 0)
        for q, row in enumerate(block):
            mask = "".join(str(int(visible(block, q, k))) for k in range(width))
            yield tuple(row), mask


def reject(kind, *args):
    try:
        list(pack(*args))
    except kind:
        return
    raise AssertionError("missing error")


def checks(commands):
    docs = fixture()
    lines = []
    for width in range(1, 17):
        expected = list(oracle(docs, width))
        assert list(check_python(docs, width)) == expected
        lines.extend("\t".join(map(str, (*slots, mask))) + "\n" for slots, mask in expected)
    expected = "".join(lines).encode("ascii")
    for command in commands:
        assert subprocess.check_output([command], timeout=30) == expected

    for args in ((0, 2), (65537, 2), (2, 0), (2, 65537), (1, 2, 2), (1, 2, -1)):
        reject(ValueError, [], *args)
    for bad in (True, 1.0, "1", None):
        reject(TypeError, [[bad]], 1, 2)
        reject(TypeError, [], bad, 2)
    for invalid in ([2], [-1], repeat(0, 4194305)):
        reject(ValueError, [invalid], 1, 2)
    assert list(pack([[], []], 2, 1)) == []
    assert next(pack([[0]], 65536, 1))[-1].attention == 0
    assert list(pack([[0, 0]], 1, 1)) == [((0, 0, 1, 0, 1, 1),), ((0, 0, 1, 0, 1, 0),)]
    print(f"PASS: {len(lines)} slots with complete attention rows per language, widths 1..16")
    print("PASS: malformed documents, bounds, empty input and callback state checks")


def bench(commands):
    n = 1024 * 1024
    expected = 1024 * sum(range(1024))
    for command in commands:
        begin = perf_counter()
        value = int(subprocess.check_output([command, "--bench"], timeout=30))
        elapsed = perf_counter() - begin
        assert value == expected
        print(f"{command.name}  {elapsed:.6f} s  {n / elapsed:,.0f} tokens/s")
    begin = perf_counter()
    blocks = pack(repeat(range(1024), 1024), 1024, 1024)
    value = sum(slot.target for block in blocks for slot in block if slot.loss)
    elapsed = perf_counter() - begin
    assert value == expected
    print(f"python  {elapsed:.6f} s  {n / elapsed:,.0f} tokens/s")
    print(f"PASS: {n} tokens per language, masked target sum {expected}")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests require enabled assertions")
    binaries = [Path(sys.argv[1]).resolve() / exe for exe in ("check-c", "check-cpp")]
    (bench if "--bench" in sys.argv else checks)(binaries)
