/* Fixed MNIST 192-byte prefix. The tokenizer tables and routes are public. */
#include <stdint.h>
#include <string.h>

#define OLD 96
#define WINDOW 192
#define TAPS 23
#define SYMBOLS 1280
#define PAD 2829
#define MASK 256
#define NO_RANK UINT16_MAX
#define REMOVED (-2)
#define INDEX_BITS 7

#if defined(_WIN32)
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

static uint16_t pair_rank(const uint16_t *symbols, const uint16_t *ranks,
                          int left, int right) {
    return ranks[(size_t)symbols[left] * SYMBOLS + symbols[right]];
}

static void enqueue(uint32_t *queue, int *size, int index,
                    const uint16_t *symbols, const int16_t *next, const uint16_t *ranks) {
    int other = next[index];
    if (other < 0) return;
    uint16_t rank = pair_rank(symbols, ranks, index, other);
    if (rank == NO_RANK) return;
    uint32_t key = ((uint32_t)rank << INDEX_BITS) | (uint32_t)index;
    int position = (*size)++;
    while (position && queue[(position - 1) / 2] > key) {
        queue[position] = queue[(position - 1) / 2];
        position = (position - 1) / 2;
    }
    queue[position] = key;
}

static uint32_t pop(uint32_t *queue, int *size) {
    uint32_t answer = queue[0];
    uint32_t last = queue[--(*size)];
    int position = 0;
    for (int child = 1; child < *size; child = position * 2 + 1) {
        if (child + 1 < *size && queue[child + 1] < queue[child]) child++;
        if (queue[child] >= last) break;
        queue[position] = queue[child];
        position = child;
    }
    queue[position] = last;
    return answer;
}

static void tokenize(const uint8_t *observed, const int16_t *left,
                     const uint16_t *ranks, const uint16_t *products,
                     uint16_t *symbols, int16_t *next) {
    int16_t previous[OLD];
    /* At most 95 original edges and two new edges for each of at most 95 merges. */
    uint32_t queue[3 * OLD];
    int size = 0;
    for (int j = 0; j < OLD; j++) {
        uint8_t delta = (uint8_t)(observed[j] - (left[j] < 0 ? 0 : observed[left[j]]));
        symbols[j] = delta;
        previous[j] = (int16_t)(j - 1);
        next[j] = (int16_t)(j + 1);
    }
    next[OLD - 1] = -1;
    for (int j = 0; j < OLD - 1; j++) enqueue(queue, &size, j, symbols, next, ranks);
    while (size) {
        uint32_t key = pop(queue, &size);
        int index = (int)(key & ((1u << INDEX_BITS) - 1));
        int other = next[index];
        uint16_t rank = (uint16_t)(key >> INDEX_BITS);
        if (other < 0 || pair_rank(symbols, ranks, index, other) != rank) continue;
        symbols[index] = products[rank];
        next[index] = next[other];
        next[other] = REMOVED;
        if (next[index] >= 0) previous[next[index]] = (int16_t)index;
        if (previous[index] >= 0) enqueue(queue, &size, previous[index], symbols, next, ranks);
        enqueue(queue, &size, index, symbols, next, ranks);
    }
}

EXPORT int mbpe_cold_block(
    int size, const uint8_t *seen, const int64_t *cuts, const int16_t *left,
    const uint16_t *ranks, const uint16_t *products, const uint16_t *token_ids,
    const uint8_t *widths, const uint8_t *words, const int16_t *selected,
    const int16_t *relative, const int32_t *ranges, const uint8_t *slots,
    uint16_t *ids, int64_t *lengths, uint16_t *taps
) {
    for (int i = 0; i < size; i++) {
        if (cuts[i] < WINDOW || cuts[i] >= 784) return i + 1;
        int cut = (int)cuts[i];
        const uint8_t *row = seen + (size_t)i * WINDOW;
        const int16_t *needed = selected + cut * OLD;
        uint16_t *stream = ids + (size_t)i * WINDOW;
        uint16_t *values = taps ? taps + (size_t)i * TAPS : NULL;
        uint16_t symbols[OLD];
        int16_t next[OLD];
        uint8_t recovered[OLD];
        tokenize(row, left + cut * OLD, ranks, products, symbols, next);

        int end = 0;
        int token_count = 0;
        int k = 0;
        for (int j = 0; j >= 0; j = next[j]) {
            uint16_t symbol = symbols[j];
            int start = end;
            end += widths[symbol];
            stream[token_count++] = token_ids[symbol];
            /* Consume the sorted requested positions as their owner word passes. */
            while (values && k < OLD && needed[k] >= 0 && needed[k] < end) {
                recovered[k] = words[(size_t)symbol * OLD + needed[k] - start];
                k++;
            }
        }
        if (end != OLD || (values && k < OLD && needed[k] >= 0)) return i + 1;
        for (int j = 0; j < OLD; j++) stream[token_count + j] = row[OLD + j];
        lengths[i] = token_count + OLD;
        for (int j = token_count + OLD; j < WINDOW; j++) stream[j] = PAD;
        if (!values) continue;

        const int16_t *at = relative + cut * TAPS;
        const int32_t *span = ranges + cut * (TAPS + 1);
        for (int t = 0; t < TAPS; t++) {
            if (at[t] < 0) {
                values[t] = MASK;
            } else if (at[t] >= OLD) {
                values[t] = stream[token_count + at[t] - OLD];
            } else {
                unsigned sum = 0;
                for (int j = span[t]; j < span[t + 1]; j++) sum += recovered[slots[j]];
                values[t] = (uint16_t)(sum & 255);
            }
        }
    }
    return 0;
}
