/* RGB adapter for the verified integer BPE and selective-read kernel. */
#include "mnist_window_cold_kernel.c"

#define RGB_GRID 3072

static void center_green(const uint8_t *raw, const int16_t *green, uint8_t *output) {
    for (int i = 0; i < OLD; i++) {
        int address = green[i];
        output[i] = (uint8_t)(raw[i] - (address < 0 ? 0 : raw[address]));
    }
    memcpy(output + OLD, raw + OLD, OLD);
}

EXPORT int mbpe_rgb_cold_block(
    int size, const uint8_t *seen, const int64_t *cuts,
    const int16_t *styles, const int16_t *green, const int16_t *left,
    const uint16_t *ranks, const uint16_t *products, const uint16_t *token_ids,
    const uint8_t *widths, const uint8_t *words, const int16_t *selected,
    const int16_t *relative, const int32_t *ranges, const uint8_t *slots,
    uint16_t *ids, int64_t *lengths, uint16_t *taps
) {
    for (int i = 0; i < size; i++) {
        if (cuts[i] < WINDOW || cuts[i] >= RGB_GRID) return i + 1;
        int64_t style = styles[cuts[i]];
        if (style < WINDOW || style >= 784) return i + 1;
        uint8_t centered[WINDOW];
        center_green(seen + (size_t)i * WINDOW, green + style * OLD, centered);
        int status = mbpe_cold_block(
            1, centered, &style, left, ranks, products, token_ids, widths, words,
            selected, relative, ranges, slots, ids + (size_t)i * WINDOW, lengths + i,
            taps ? taps + (size_t)i * TAPS : NULL
        );
        if (status) return i + 1;
    }
    return 0;
}

/* Time the identical color prepass on its own and check its address contract. */
EXPORT int mbpe_rgb_center(
    int size, const uint8_t *seen, const int64_t *cuts,
    const int16_t *styles, const int16_t *green, uint8_t *output
) {
    for (int i = 0; i < size; i++) {
        if (cuts[i] < WINDOW || cuts[i] >= RGB_GRID) return i + 1;
        int style = styles[cuts[i]];
        if (style < WINDOW || style >= 784) return i + 1;
        center_green(seen + (size_t)i * WINDOW, green + style * OLD, output + (size_t)i * WINDOW);
    }
    return 0;
}
