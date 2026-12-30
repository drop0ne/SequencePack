#include "../c/sequence_pack.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint64_t total;
static int bench;

static int collect(const sp_slot *b, size_t w, void *ctx)
{
    (void)ctx;
    for (size_t q = 0; q < w; ++q) {
        const sp_slot *x = b + q;
        if (x->loss) total += x->target;
        if (bench) continue;
        printf("%u\t%u\t%u\t%u\t%u\t%u\t", (unsigned)x->input, (unsigned)x->target,
               (unsigned)x->segment, (unsigned)x->position, (unsigned)x->attention, (unsigned)x->loss);
        for (size_t k = 0; k < w; ++k) putchar(sp_visible(b, w, q, k) ? '1' : '0');
        putchar('\n');
    }
    assert(!sp_visible(b, w, w, 0) && !sp_visible(b, w, 0, SIZE_MAX));
    return 0;
}

static int cancel(const sp_slot *b, size_t w, void *ctx)
{
    (void)b;
    (void)w;
    assert(sp_finish(ctx) == SP_BUSY);
    return 1;
}

static void failures(void)
{
    sp_packer p;
    sp_slot work[2];
    sp_packer uninitialized = {0};
    assert(sp_push(&uninitialized, NULL, 0) == SP_INVALID);
    assert(sp_finish(&uninitialized) == SP_INVALID);
    uint16_t ids[] = {0, 1, 2};
    assert(sp_init(&p, work, 0, 2, 0, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 65537, 2, 0, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 1, 0, 0, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 1, 65537, 0, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 1, 2, 2, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 1, 2, 1, NULL, NULL) == SP_INVALID);
    assert(sp_init(&p, NULL, 1, 2, 0, collect, NULL) == SP_INVALID);
    assert(sp_init(&p, work, 2, 2, 0, cancel, &p) == SP_OK);
    assert(sp_push(&p, NULL, 1) == SP_INVALID);
    assert(sp_push(&p, ids, 4194305) == SP_INVALID);
    assert(sp_push(&p, ids, 3) == SP_INVALID && p.used == 0);
    assert(sp_push(&p, ids, 1) == SP_OK);
    assert(sp_push(&p, ids, 3) == SP_INVALID && p.used == 1);
    assert(sp_push(&p, ids, 1) == SP_STOPPED);
    assert(sp_finish(&p) == SP_STOPPED);
    assert(sp_init(&p, work, 1, 2, 0, collect, NULL) == SP_OK);
    assert(sp_push(&p, NULL, 0) == SP_OK);
    assert(sp_finish(&p) == SP_OK);
    assert(sp_finish(&p) == SP_DONE && sp_push(&p, ids, 1) == SP_DONE);
    assert(!sp_visible(NULL, 1, 0, 0));
}

int main(int argc, char **argv)
{
    bench = argc == 2 && strcmp(argv[1], "--bench") == 0;
    if (!bench) failures();
    sp_slot work[1024];
    sp_packer p;
    uint16_t ids[1024];
    if (bench) {
        for (unsigned i = 0; i < 1024; ++i) ids[i] = (uint16_t)i;
        assert(sp_init(&p, work, 1024, 1024, 0, collect, NULL) == SP_OK);
        for (unsigned i = 0; i < 1024; ++i) assert(sp_push(&p, ids, 1024) == SP_OK);
        assert(sp_finish(&p) == SP_OK);
        printf("%llu\n", (unsigned long long)total);
    } else {
        for (size_t width = 1; width <= 16; ++width) {
            assert(sp_init(&p, work, width, 65536, 7, collect, NULL) == SP_OK);
            for (unsigned d = 0; d < 32; ++d) {
                size_t n = (d * 13u) % 29u;
                for (size_t i = 0; i < n; ++i)
                    ids[i] = i == 0 ? 7 : i == 1 ? 65535 : (uint16_t)((i + d) % 97);
                assert(sp_push(&p, ids, n) == SP_OK);
            }
            assert(sp_finish(&p) == SP_OK);
        }
    }
    return fflush(stdout) ? 1 : 0;
}
