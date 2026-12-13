/* One byte enters the stream only through feed(). */
#include "mnist_window_cold_kernel.c"

enum { RAW = 0, COLD = 1, ROLLING = 2, SAME_EMITTER_COLD = 3 };
enum { EMITS, STARTS, GAPS, RETAINED, RESIDUALS, PARSES, IDENTICAL, FEEDS, N_STATS };

typedef struct {
    const int16_t *styles, *left, *green, *identity, *selected, *relative;
    const int32_t *ranges;
    const uint8_t *slots, *widths, *words, *changes, *change_count;
    const uint16_t *ranks, *products, *token_ids;
    int grid, templates;
} MbpeStreamConfig;

typedef struct {
    uint8_t raw[2 * WINDOW], delta[2 * OLD], prior[OLD];
    uint16_t symbols[OLD];
    int16_t next[OLD];
    uint64_t stats[N_STATS];
    int observed, head, delta_head, last_cut, grid, mode;
} MbpeStream;

EXPORT int mbpe_stream_bytes(void) { return (int)sizeof(MbpeStream); }

EXPORT int mbpe_stream_reset(MbpeStream *s, int grid, int mode) {
    if (grid <= WINDOW || grid > 3072 || mode < RAW || mode > SAME_EMITTER_COLD) return -1;
    memset(s, 0, sizeof(*s));
    s->grid = grid;
    s->mode = mode;
    return 0;
}

EXPORT int mbpe_stream_feed(MbpeStream *s, int value) {
    if (value < 0 || value > 255 || s->observed >= s->grid) return -1;
    s->raw[s->head] = s->raw[s->head + WINDOW] = (uint8_t)value;
    if (++s->head == WINDOW) s->head = 0;
    s->stats[FEEDS]++;
    return ++s->observed;
}

EXPORT int mbpe_stream_snapshot(const MbpeStream *s, uint8_t *out) {
    if (s->observed < WINDOW) return -1;
    memcpy(out, s->raw + s->head, WINDOW);
    return s->observed;
}

EXPORT void mbpe_stream_stats(const MbpeStream *s, uint64_t *out) {
    memcpy(out, s->stats, sizeof(s->stats));
}

static uint8_t delta_at(const uint8_t *raw, const int16_t *left, const int16_t *green, int i) {
    int earlier = left[i];
    int value = raw[i];
    if (green[i] >= 0) value -= raw[green[i]];
    if (earlier >= 0) {
        value -= raw[earlier];
        if (green[earlier] >= 0) value += raw[green[earlier]];
    }
    return (uint8_t)value;
}

static void set_delta(MbpeStream *s, int i, uint8_t value) {
    int ring = s->delta_head + i;
    if (ring >= OLD) ring -= OLD;
    s->delta[ring] = s->delta[ring + OLD] = value;
}

static int cold_kernel(const MbpeStreamConfig *c, const uint8_t *raw, int key,
                       int64_t *ids, int64_t *taps) {
    uint8_t centered[WINDOW];
    const int16_t *green = c->green + key * OLD;
    for (int i = 0; i < OLD; i++) {
        centered[i] = (uint8_t)(raw[i] - (green[i] < 0 ? 0 : raw[green[i]]));
    }
    memcpy(centered + OLD, raw + OLD, OLD);
    int64_t at = key, length = 0;
    uint16_t token[WINDOW], value[TAPS];
    int status = mbpe_cold_block(1, centered, &at, c->left, c->ranks, c->products, c->token_ids,
                                 c->widths, c->words, c->selected, c->relative, c->ranges, c->slots,
                                 token, &length, value);
    if (status) return -1;
    for (int i = 0; i < length; i++) ids[i] = token[i];
    for (int i = 0; i < TAPS; i++) taps[i] = value[i];
    return (int)length;
}

static int emit(const MbpeStreamConfig *c, const MbpeStream *s, const uint8_t *raw,
                int key, int64_t *ids, int64_t *taps) {
    const int16_t *needed = c->selected + key * OLD;
    const int16_t *positions = c->relative + key * TAPS;
    const int32_t *ranges = c->ranges + key * (TAPS + 1);
    uint8_t recovered[OLD];
    int end = 0, count = 0, k = 0;
    for (int j = 0; j >= 0; j = s->next[j]) {
        uint16_t symbol = s->symbols[j];
        int start = end;
        end += c->widths[symbol];
        ids[count++] = c->token_ids[symbol];
        while (k < OLD && needed[k] >= 0 && needed[k] < end) {
            recovered[k] = c->words[(size_t)symbol * OLD + needed[k] - start];
            k++;
        }
    }
    if (end != OLD || (k < OLD && needed[k] >= 0)) return -1;
    for (int j = 0; j < OLD; j++) ids[count+j] = raw[OLD+j];
    for (int t = 0; t < TAPS; t++) {
        int p = positions[t];
        if (p < 0) {
            taps[t] = MASK;
        } else if (p >= OLD) {
            taps[t] = raw[p];
        } else {
            unsigned sum = 0;
            for (int j = ranges[t]; j < ranges[t + 1]; j++) sum += recovered[c->slots[j]];
            taps[t] = (int64_t)(sum & 255);
        }
    }
    return count + OLD;
}

EXPORT int mbpe_stream_render(MbpeStream *s, const MbpeStreamConfig *c,
                              int64_t *ids, int64_t *taps, int64_t *current_cut) {
    int cut = s->observed;
    int mode = s->mode;
    if (c->grid != s->grid || cut < WINDOW || cut >= c->grid || cut <= s->last_cut) return -1;
    const uint8_t *raw = s->raw + s->head;
    int key = c->styles[cut];
    if (key < WINDOW || key >= c->templates) return -1;
    *current_cut = cut;
    s->stats[EMITS]++;
    int consecutive = s->last_cut >= WINDOW && s->last_cut + 1 == cut;
    if (s->last_cut < WINDOW) s->stats[STARTS]++;
    else if (!consecutive) s->stats[GAPS]++;
    s->last_cut = cut;

    if (mode == RAW) {
        for (int i = 0; i < WINDOW; i++) ids[i] = raw[i];
        return WINDOW;
    }
    if (mode == COLD) {
        s->stats[RESIDUALS] += OLD;
        s->stats[PARSES]++;
        return cold_kernel(c, raw, key, ids, taps);
    }
    if (mode != ROLLING && mode != SAME_EMITTER_COLD) return -1;
    const int16_t *left = c->left + key * OLD;
    const int16_t *green = c->green + key * OLD;
    if (mode == ROLLING && consecutive) {
        if (++s->delta_head == OLD) s->delta_head = 0;
        int n = c->change_count[cut];
        const uint8_t *changes = c->changes + cut * OLD;
        for (int j = 0; j < n; j++) set_delta(s, changes[j], delta_at(raw, left, green, changes[j]));
        s->stats[RETAINED] += OLD - n;
        s->stats[RESIDUALS] += n;
    } else {
        s->delta_head = 0;
        for (int i = 0; i < OLD; i++) set_delta(s, i, delta_at(raw, left, green, i));
        s->stats[RESIDUALS] += OLD;
    }
    const uint8_t *deltas = s->delta + s->delta_head;
    if (mode == ROLLING && consecutive && memcmp(deltas, s->prior, OLD) == 0) {
        s->stats[IDENTICAL]++;
    } else {
        tokenize(deltas, c->identity, c->ranks, c->products, s->symbols, s->next);
        if (mode == ROLLING) memcpy(s->prior, deltas, OLD);
        s->stats[PARSES]++;
    }
    return emit(c, s, raw, key, ids, taps);
}
