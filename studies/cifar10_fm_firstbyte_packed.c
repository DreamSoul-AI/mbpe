#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

/* Torch BF16 log_softmax writes a rounded conditional score before root addition. */
static float round_bfloat16(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    if ((bits & UINT32_C(0x7f800000)) != UINT32_C(0x7f800000)) {
        bits += UINT32_C(0x7fff) + ((bits >> 16) & 1U);
    }
    bits &= UINT32_C(0xffff0000);
    memcpy(&value, &bits, sizeof(bits));
    return value;
}

__declspec(dllexport) void firstbyte_normalize(
    const float *root, const float *members, size_t rows,
    const int32_t *roots, const int32_t *offsets, const int32_t *word_ids,
    size_t groups, size_t member_width, size_t vocab, int bf16, float *out)
{
    for (size_t row = 0; row < rows; ++row) {
        const float *current_root = root + row * groups;
        const float *current_members = members + row * member_width;
        float *output = out + row * vocab;
        size_t first_member = 0;
        for (size_t group = 0; group < groups; ++group) {
            const int32_t start = offsets[group];
            const int32_t width = offsets[group + 1] - start;
            const float base = current_root[roots[group]];
            const int32_t *ids = word_ids + start;
            if (width == 1) {
                output[ids[0]] = base;
                continue;
            }
            const float *scores = current_members + first_member;
            first_member += (size_t)width;
            float maximum = scores[0];
            for (int32_t j = 1; j < width; ++j) {
                if (scores[j] > maximum) {
                    maximum = scores[j];
                }
            }
            float sum = 0.0f;
            for (int32_t j = 0; j < width; ++j) {
                sum += expf(scores[j] - maximum);
            }
            const float normalizer = logf(sum);
            for (int32_t j = 0; j < width; ++j) {
                const float conditional = (scores[j] - maximum) - normalizer;
                output[ids[j]] = bf16 ? round_bfloat16(base + round_bfloat16(conditional))
                                      : base + conditional;
            }
        }
    }
}
