#include <cstdint>
#include <cstring>
extern "C" __declspec(dllexport) size_t encode_interleaved(const uint8_t * a, unsigned n, unsigned width, const uint16_t * freq, const uint16_t * cdf, uint8_t * out) {
    size_t pos = 64;
    for (unsigned lane = 0; lane < 32; ++lane) {
        uint8_t tmp[4096];
        uint8_t * p = tmp + sizeof(tmp);
        uint32_t x = 1u << 23;
        int i = lane >= n ? -1 : ((int(n) - 1 - int(lane)) / 32) * 32 + int(lane);
        for (; i >= 0; i -= 32) {
            unsigned at = (unsigned(i) % width) * 256 + a[i];
            unsigned f = freq[at], start = cdf[at];
            unsigned limit = ((1u << 23) >> 12) * 256 * f;
            while (x >= limit) { *--p = uint8_t(x); x >>= 8; }
            x = ((x / f) << 12) + x % f + start;
        }
        p -= 4;
        memcpy(p, &x, 4);
        uint16_t off = uint16_t(pos);
        memcpy(out + lane * 2, &off, 2);
        size_t bytes = tmp + sizeof(tmp) - p;
        memcpy(out + pos, p, bytes);
        pos += bytes;
    }
    return pos;
}
