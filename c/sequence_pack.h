#ifndef SEQUENCE_PACK_H
#define SEQUENCE_PACK_H

/* SequencePack 0.1.0. A workspace holds exactly one block. All input, workspace
   and context pointers remain caller-owned and must not alias each other.
   Return zero from the sink to continue. Copy retained slots before returning. */
#include <stddef.h>
#include <stdint.h>

_Static_assert(SIZE_MAX >= UINT32_MAX, "SequencePack requires 32-bit or wider size_t");

typedef struct {
    uint16_t input, target;
    uint32_t segment, position;
    uint8_t attention, loss;
} sp_slot;

typedef int (*sp_sink)(const sp_slot *block, size_t width, void *context);
typedef enum { SP_OK = 0, SP_INVALID, SP_STOPPED, SP_DONE, SP_BUSY } sp_status;

typedef struct {
    sp_slot *block;
    size_t width, used;
    uint32_t vocab;
    uint16_t pad;
    sp_sink sink;
    void *context;
    sp_status state;
} sp_packer;

/* Supply at least width slots. Initialize before any other call. */
static inline sp_status sp_init(sp_packer *p, sp_slot *workspace, size_t width,
                                uint32_t vocab, uint32_t pad, sp_sink sink, void *context)
{
    if (!p) return SP_INVALID;
    *p = (sp_packer){.state = SP_INVALID};
    if (!workspace || !sink || width < 1 || width > 65536 ||
        vocab < 1 || vocab > 65536 || pad >= vocab) return SP_INVALID;
    *p = (sp_packer){workspace, width, 0, vocab, (uint16_t)pad, sink, context, SP_OK};
    return SP_OK;
}

static inline int sp_visible(const sp_slot *b, size_t width, size_t q, size_t k)
{
    return b && k <= q && q < width && b[q].attention && b[k].attention &&
           b[q].segment && b[q].segment == b[k].segment;
}

/* Internal. While the sink runs, push/finish reject recursive calls. */
static inline sp_status sp_emit_block(sp_packer *p)
{
    p->state = SP_BUSY;
    int cancelled = p->sink(p->block, p->width, p->context);
    p->used = 0;
    p->state = cancelled ? SP_STOPPED : SP_OK;
    return p->state;
}

/* One complete document per call. Validate before touching the partial block. */
static inline sp_status sp_push(sp_packer *p, const uint16_t *ids, size_t n)
{
    if (!p) return SP_INVALID;
    if (!p->block || !p->sink || !p->width) return SP_INVALID;
    if (p->state != SP_OK) return p->state;
    if ((!ids && n) || n > 4194304) return SP_INVALID;
    for (size_t i = 0; i < n; ++i)
        if (ids[i] >= p->vocab) return SP_INVALID;

    uint32_t segment = 0, position = 0;
    for (size_t i = 0; i < n; ++i) {
        if (!p->used) {
            segment = 1;
            position = 0;
        } else if (!i) {
            segment = p->block[p->used - 1].segment + 1;
        }
        int has_next = i + 1 < n;
        p->block[p->used++] = (sp_slot){
            ids[i], has_next ? ids[i + 1] : p->pad, segment, position++, 1,
            (uint8_t)has_next
        };
        if (p->used == p->width && sp_emit_block(p) != SP_OK) return p->state;
    }
    return SP_OK;
}

static inline sp_status sp_finish(sp_packer *p)
{
    if (!p) return SP_INVALID;
    if (!p->block || !p->sink || !p->width) return SP_INVALID;
    if (p->state != SP_OK) return p->state;
    if (p->used) {
        while (p->used < p->width)
            p->block[p->used++] = (sp_slot){p->pad, p->pad, 0, 0, 0, 0};
        if (sp_emit_block(p) != SP_OK) return p->state;
    }
    p->state = SP_DONE;
    return SP_OK;
}

#endif
