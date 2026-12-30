# SequencePack 0.1.0

**Copyright © 2026 Jacob Dougherty. All rights reserved.**

This code is public for researchers and testers. For licensing and permissions,
contact [drop0ne@outlook.com](mailto:drop0ne@outlook.com). I’m open to fair,
good-faith proposals. [Read the full notice](LICENSE).

Pack complete tokenized documents into fixed-width training blocks with one
next-token label per input. Each implementation runs offline. Copy one C11
header, one C++17 header, or one Python 3.9+ module. No packages, dependencies
on a tokenizer, or model files are needed. This is the first release.

## Interface

Each document is a finite ordered sequence of integer token IDs. Empty
documents have no effect. The document boundary is explicit. Keep documents
separate when calling the library. The last input of a document has no target
and contributes zero loss. A document crossing a block boundary retains its
next-token label, while attention history resets at each block.

| Field | Meaning |
| --- | --- |
| input | Current ID or the chosen padding ID |
| target | Next ID in the same document, or the padding ID if absent |
| segment | Positive document fragment number in this block, starting at 1. Padding uses 0 |
| position | Zero-based position inside this fragment. Resets on every new block and document |
| attention | 1 for each real input, 0 for padding |
| loss | 1 when the target is valid, 0 at a document end or padding |

The portable row format uses these six unsigned decimal fields in order,
separated by single ASCII tabs and terminated by LF. There is no header.
The consumer groups consecutive rows by the agreed width. Keep width, padding ID,
vocabulary size and tokenizer identity with each dataset. Native structs may
contain alignment bytes and must not be stored as a binary interchange format.
The libraries produce typed rows. Applications handle serialization.

For width 4, vocabulary 16, pad 0 and documents [4, 5], [6, 7, 8], the rows are

~~~text
4	5	1	0	1	1
5	0	1	1	1	0
6	7	2	0	1	1
7	8	2	1	1	1
8	0	1	0	1	0
0	0	0	0	0	0
0	0	0	0	0	0
0	0	0	0	0	0
~~~

Use **visible** to compute a causal mask cell within one block. It allows key k
only if k is at or before query q, both are real, and both belong to the same
segment. A padding vector alone cannot isolate documents. In the example,
query 3 can see only keys 2 and 3. Skip fully masked padding queries before
softmax. Use the loss field to exclude invalid labels and skip updates on a
block with zero valid targets. These labels already include the next-token
shift. Disable any automatic second shift in the training loop.

## Examples

Run from the project directory, or adjust the import or include path to the
copied file. All three examples write the same eight rows.

### Python

~~~python
from python.sequence_pack import pack, visible

for block in pack([[4, 5], [6, 7, 8]], width=4, vocab=16, pad=0):
    assert not visible(block, 3, 0)
    for row in block:
        print(*row, sep="\t")
~~~

The generator validates one entire document into an unsigned-short array,
then yields immutable tuples. A malformed parameter or ID raises TypeError
or ValueError during iteration. A MemoryError or upstream exception propagates.
Stop consuming to cancel. Outputs already yielded remain with the caller.

### C11

~~~c
#include "c/sequence_pack.h"
#include <stdio.h>

static int write_block(const sp_slot *b, size_t n, void *context) {
    (void)context;
    if (sp_visible(b, n, 3, 0)) return 1;
    for (size_t i = 0; i < n; ++i) {
        const sp_slot *s = b + i;
        if (printf("%u\t%u\t%u\t%u\t%u\t%u\n",
                   (unsigned)s->input, (unsigned)s->target,
                   (unsigned)s->segment, (unsigned)s->position,
                   (unsigned)s->attention, (unsigned)s->loss) < 0) return 1;
    }
    return 0;
}

int main(void) {
    const uint16_t first[] = {4, 5}, second[] = {6, 7, 8};
    sp_packer p;
    sp_slot workspace[4];
    return sp_init(&p, workspace, 4, 16, 0, write_block, NULL) != SP_OK ||
           sp_push(&p, first, 2) != SP_OK || sp_push(&p, second, 3) != SP_OK ||
           sp_finish(&p) != SP_OK || fflush(stdout) != 0;
}
~~~

The C library allocates no memory. Supply an initialized packer object through
sp_init, an exclusive workspace of at least width slots and a valid sink.
Keep workspace alive until finish. Use a heap workspace with a checked
allocation for very wide blocks. A nonzero sink result permanently stops
the run with SP_STOPPED. Invalid parameters or IDs return SP_INVALID.
Push and finish return SP_BUSY during a callback and SP_DONE after finish.
Do not reinitialize the packer from inside a callback.

### C++17

~~~cpp
#include "cpp/sequence_pack.hpp"
#include <iostream>

int main() {
    using namespace sequence_pack;
    Packer p(4, 16, 0, [](const Block &b) {
        if (visible(b, 3, 0)) throw std::logic_error("cross-document attention");
        for (const auto &s : b)
            std::cout << s.input << '\t' << s.target << '\t' << s.segment << '\t'
                      << s.position << '\t' << s.attention << '\t' << s.loss << '\n';
    });
    p.push({4, 5});
    p.push({6, 7, 8});
    p.finish();
    return !std::cout.flush();
}
~~~

C++ accepts a vector of unsigned 16-bit IDs. Invalid arguments, overlong
documents and calls on inactive or busy packers raise std::invalid_argument,
std::length_error and std::logic_error respectively. Allocation failure
propagates as std::bad_alloc. Throwing from the sink cancels the packer and
propagates the exception. Both native callbacks borrow a block for the
duration of the callback. Copy slots to retain them. Keep input arrays
unchanged during push. Never modify the packer state directly.

## Limits and testing

- Block width and vocabulary size each range from 1 through 65,536.
- Inputs and pad must be in [0, vocab). Validate wider values before
  conversion to a native 16-bit ID. A real ID may equal the pad ID.
- One push accepts at most 4,194,304 tokens. User-supplied documents must
  be complete. There is no concatenation of partial document calls.
- The library materializes no square attention matrix. Each visibility
  query takes constant time. Total packing work scales with output slots.
  The final partial block is padded once. An empty dataset emits zero blocks.
- No EOS token is synthesized. Append an EOS ID to each document before
  packing if the model should learn it. The vocabulary must include this ID.

From this directory use a POSIX shell, Make, GCC or compatible compilers
and Python 3.9+. The sanitizer target uses Linux GCC flags.

~~~sh
make test
make bench
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 make sanitize
make clean
~~~

The oracle uses original document indices to independently check 7,185 slots
and every visibility row per implementation across widths 1 through 16.
It exercises real padding-ID collisions, ID 65,535, repeated boundaries,
invalid settings and documents, empty streams and native callback rejection.
The benchmark packs 1,024 documents of 1,024 tokens and verifies the sum
of valid targets, 536,346,624. It includes native process startup and runs
the Python loop in process. Results are environment dependent. Leak detection
was disabled for the traced Linux environment.

One Linux x86-64 verification run using GCC 14.2 at -O2 and Python 3.12.16
took 0.012946 s for C, 0.034004 s for C++ and 0.972855 s for Python in the
above benchmark. The ordinary and ASan/UBSan checks passed. Each README
example matched the eight example rows byte for byte.
