#ifndef XOSHIRO256_HPP
#define XOSHIRO256_HPP

#include <cstdint>

class Xoshiro256PlusPlus {
private:
    uint64_t s[4];

    static inline uint64_t rotl(const uint64_t x, int k) {
        return (x << k) | (x >> (64 - k));
    }

public:
    Xoshiro256PlusPlus(uint64_t seed1, uint64_t seed2, uint64_t seed3, uint64_t seed4) {
        s[0] = seed1; s[1] = seed2; s[2] = seed3; s[3] = seed4;
        if ((s[0] | s[1] | s[2] | s[3]) == 0) s[0] = 0x123456789ABCDEF0ULL;
    }

    inline uint64_t operator()() {
        const uint64_t result = rotl(s[0] + s[3], 23) + s[0];
        const uint64_t t = s[1] << 17;
        s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
        s[2] ^= t;
        s[3] = rotl(s[3], 45);
        return result;
    }

    static constexpr uint64_t min() { return 0; }
    static constexpr uint64_t max() { return UINT64_MAX; }
};

// Seeding helper defined inline directly in the header
inline Xoshiro256PlusPlus create_xoshiro_generator(uint64_t base_seed) {
    uint64_t x = base_seed;
    auto splitmix = [&x]() {
        uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    };
    return Xoshiro256PlusPlus(splitmix(), splitmix(), splitmix(), splitmix());
}

#endif // XOSHIRO256_HPP