/* tensor.c -- shape helpers and a non-allocating arena constructor. */
#include "cinfer.h"
#include <string.h>

static int mul_u32_to_size(size_t a, uint32_t b, size_t* out) {
    if (b != 0 && a > SIZE_MAX / (size_t)b) return 0;
    *out = a * (size_t)b;
    return 1;
}

uint32_t cinf_numel(const cinf_tensor_t* t) {
    if (t == NULL) return 0;
    size_t acc = 0;
    switch (t->rank) {
        case 1:
            acc = (size_t)t->n;
            break;
        case 2:
            if (!mul_u32_to_size((size_t)t->n, t->c, &acc)) return 0;
            break;
        case 4:
            if (!mul_u32_to_size((size_t)t->n, t->c, &acc)) return 0;
            if (!mul_u32_to_size(acc, t->h, &acc)) return 0;
            if (!mul_u32_to_size(acc, t->w, &acc)) return 0;
            break;
        default:
            return 0;
    }
    if (acc > UINT32_MAX) return 0;
    return (uint32_t)acc;
}

int cinf_shape_eq(const cinf_tensor_t* a, const cinf_tensor_t* b) {
    if (a == NULL || b == NULL) return 0;
    if (a->rank != b->rank) return 0;
    if (a->n != b->n) return 0;
    if (a->c != b->c) return 0;
    if (a->h != b->h) return 0;
    if (a->w != b->w) return 0;
    return 1;
}

/* Copy shape fields, expanding the smaller rank with 1s. */
void cinf_shape_copy(cinf_tensor_t* dst, const cinf_tensor_t* src) {
    if (dst == NULL || src == NULL) return;
    dst->rank = src->rank;
    dst->n = src->n; dst->c = src->c; dst->h = src->h; dst->w = src->w;
}
