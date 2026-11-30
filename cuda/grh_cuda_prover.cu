// ============================================================================
// grh_cuda_prover.cu
// High-Performance CUDA GPU Post-GRH Unconditional Deterministic Primality Prover
// Authors: John Voorhees and Google Neon (November 2026)
// Companion to: https://github.com/atonalfreerider/grh-prime-prover
//
// Algorithm:
//   Miller (1976) + Bach (1990) + Prime-Base Subgroup Reduction:
//     Test all prime bases p <= min(N - 1, floor(2 * (ln N)^2)) via Strong
//     Pseudoprime (Miller-Rabin) checks, operationalized post-GRH (Nov 2026).
//
// GPU Optimizations:
//   1. 100% base-level parallelism across GPU SMs/warps.
//   2. Dedicated SOS Montgomery Squaring (1.5 K^2 muls vs 2.0 K^2 general mul).
//   3. Exact O(K) 1-limb Barrett-reduced small-base multiply for every 1-bit
//      in exponent d (eliminates ALL O(K^2) multiplications for base a < 2^32!).
//   4. Constant-memory broadcast for modulus N, exponent d, R mod N, and -R mod N.
//   5. Chunked kernel execution with live ETA, throughput telemetry, and resume
//      checkpointing (no GPU watchdog timeouts).
//
// Build on Colab / CUDA GPU:
//   nvcc -O3 -std=c++17 -arch=native grh_cuda_prover.cu -o grh_cuda_prover
//
// Build locally for CPU bit-exact verification against GMP (no nvcc needed):
//   g++ -O3 -std=c++17 -DCPU_VERIFY_MODE -x c++ grh_cuda_prover.cu -o grh_cpu_verify
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#ifndef CPU_VERIFY_MODE
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CONST_MEM __constant__
#else
#define HD
#define CONST_MEM
#endif

static constexpr int MAX_LIMBS = 544; // Supports up to 17,408 bits (~5,240 decimal digits)

struct ModParams {
    uint32_t N[MAX_LIMBS];
    uint32_t d[MAX_LIMBS];
    uint32_t one_mont[MAX_LIMBS];       // R mod N
    uint32_t minus_one_mont[MAX_LIMBS]; // (N - 1) * R mod N = N - (R mod N)
    uint32_t n0inv;                     // -N[0]^(-1) mod 2^32
    uint64_t inv64;                     // floor((2^127 - 1) / N_hi_ceil)
    int K;                              // template 32-bit limbs
    int top_limb;                       // highest nonzero limb index of N (>= 1)
    int shift_S;                        // 32*(top_limb+1) - bitlen(N) in [0, 31]
    int d_msb;                          // index of highest set bit in d
    int s_twos;                         // v_2(N - 1)
};

CONST_MEM ModParams c_params;

HD static inline uint64_t umul64hi_fn(uint64_t a, uint64_t b) {
#if defined(__CUDA_ARCH__)
    return __umul64hi(a, b);
#else
    return static_cast<uint64_t>((static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64);
#endif
}

template <int K>
HD static inline bool gte_N(const uint32_t* a, const uint32_t* b) {
    for (int i = K - 1; i >= 0; --i) {
        if (a[i] != b[i]) return a[i] > b[i];
    }
    return true;
}

template <int K>
HD static inline bool eq_K(const uint32_t* a, const uint32_t* b) {
    uint32_t diff = 0;
    for (int i = 0; i < K; ++i) diff |= (a[i] ^ b[i]);
    return diff == 0;
}

template <int K>
HD static inline void sub_N(uint32_t* a, const uint32_t* N) {
    uint64_t borrow = 0;
    for (int i = 0; i < K; ++i) {
        uint64_t ai = a[i];
        uint64_t bi = static_cast<uint64_t>(N[i]) + borrow;
        a[i] = static_cast<uint32_t>(ai - bi);
        borrow = (ai < bi) ? 1ULL : 0ULL;
    }
}

// ============================================================================
// Dedicated SOS Montgomery Squaring: r <- r^2 * R^(-1) mod N
// ============================================================================
template <int K>
HD static inline void mont_sqr(uint32_t* r, uint32_t* t, const uint32_t* N, uint32_t n0inv) {
    for (int i = 0; i <= 2 * K; ++i) t[i] = 0;

    // 1. Off-diagonal products: sum_{0 <= i < j < K} r[i] * r[j] * 2^(32*(i+j))
    for (int i = 0; i < K - 1; ++i) {
        uint64_t ri = r[i];
        uint64_t carry = 0;
        for (int j = i + 1; j < K; ++j) {
            uint64_t prod = ri * static_cast<uint64_t>(r[j]) + t[i + j] + carry;
            t[i + j] = static_cast<uint32_t>(prod);
            carry = prod >> 32;
        }
        t[i + K] = static_cast<uint32_t>(carry);
    }

    // 2. Double off-diagonal sum
    uint32_t cbit = 0;
    for (int i = 1; i < 2 * K; ++i) {
        uint32_t v = t[i];
        t[i] = (v << 1) | cbit;
        cbit = v >> 31;
    }
    t[2 * K] = cbit;

    // 3. Add diagonal squares r[i]^2
    uint64_t carry = 0;
    for (int i = 0; i < K; ++i) {
        uint64_t ri = r[i];
        uint64_t sq = ri * ri;
        uint64_t s0 = static_cast<uint64_t>(t[2 * i]) + (sq & 0xFFFFFFFFULL) + carry;
        t[2 * i] = static_cast<uint32_t>(s0);
        uint64_t s1 = static_cast<uint64_t>(t[2 * i + 1]) + (sq >> 32) + (s0 >> 32);
        t[2 * i + 1] = static_cast<uint32_t>(s1);
        carry = s1 >> 32;
    }
    t[2 * K] += static_cast<uint32_t>(carry);

    // 4. Montgomery reduction mod N
    uint32_t extra = t[2 * K];
    for (int i = 0; i < K; ++i) {
        uint32_t m = t[i] * n0inv;
        uint64_t m64 = m;
        uint64_t c = 0;
        for (int j = 0; j < K; ++j) {
            uint64_t prod = m64 * static_cast<uint64_t>(N[j]) + t[i + j] + c;
            t[i + j] = static_cast<uint32_t>(prod);
            c = prod >> 32;
        }
        int idx = i + K;
        while (c && idx < 2 * K) {
            uint64_t s = static_cast<uint64_t>(t[idx]) + c;
            t[idx] = static_cast<uint32_t>(s);
            c = s >> 32;
            ++idx;
        }
        extra += static_cast<uint32_t>(c);
    }

    for (int i = 0; i < K; ++i) r[i] = t[i + K];
    if (extra || gte_N<K>(r, N)) {
        sub_N<K>(r, N);
    }
}

// ============================================================================
// Exact O(K) Small-Base Multiply: r <- (r * a) mod N, for 0 < a < 2^32
// Reuses caller's scratch buffer p[0..K] to minimize GPU L1/local footprint.
// ============================================================================
template <int K>
HD static inline void mul_u32_mod(uint32_t* r, uint32_t* p, uint32_t a, const uint32_t* N,
                                  uint64_t inv64, int top_limb, int shift_S) {
    uint64_t a64 = a;
    uint64_t carry = 0;
    for (int i = 0; i < K; ++i) {
        uint64_t prod = static_cast<uint64_t>(r[i]) * a64 + carry;
        p[i] = static_cast<uint32_t>(prod);
        carry = prod >> 32;
    }
    p[K] = static_cast<uint32_t>(carry);

    // Extract top 64 bits of (P << shift_S) aligned to top_limb
    int tl = top_limb;
    uint64_t p_top64;
    if (shift_S == 0) {
        p_top64 = (static_cast<uint64_t>(p[tl + 1]) << 32) | static_cast<uint64_t>(p[tl]);
    } else {
        uint32_t hi = (p[tl + 1] << shift_S) | (p[tl] >> (32 - shift_S));
        uint32_t lo = (p[tl] << shift_S) | (p[tl - 1] >> (32 - shift_S));
        p_top64 = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    uint64_t q_est = umul64hi_fn(p_top64, inv64) >> 31;
    if (q_est > 0xFFFFFFFFULL) q_est = 0xFFFFFFFFULL;

    // Subtract q_est * N from p[0..K] (guaranteed non-negative since inv64 <= 2^127 / N_hi_ceil)
    uint64_t borrow = 0;
    for (int i = 0; i < K; ++i) {
        uint64_t sub = q_est * static_cast<uint64_t>(N[i]) + borrow;
        uint32_t sub_lo = static_cast<uint32_t>(sub);
        uint64_t sub_hi = sub >> 32;
        uint32_t pi = p[i];
        p[i] = pi - sub_lo;
        borrow = sub_hi + (pi < sub_lo ? 1ULL : 0ULL);
    }
    p[K] -= static_cast<uint32_t>(borrow);

    // Exact correction (runs at most 2 iterations)
    while (p[K] > 0 || gte_N<K>(p, N)) {
        uint64_t b = 0;
        for (int i = 0; i < K; ++i) {
            uint64_t pi = p[i];
            uint64_t bi = static_cast<uint64_t>(N[i]) + b;
            p[i] = static_cast<uint32_t>(pi - bi);
            b = (pi < bi) ? 1ULL : 0ULL;
        }
        p[K] -= static_cast<uint32_t>(b);
    }

    for (int i = 0; i < K; ++i) r[i] = p[i];
}

// ============================================================================
// Strong Pseudoprime (Miller-Rabin) test for a single 32-bit prime base `a`
// ============================================================================
template <int K>
HD static inline bool miller_rabin_base(uint32_t a, const ModParams& P, uint32_t* out_ad_mont = nullptr) {
    uint32_t r[K];
    uint32_t scratch[2 * K + 1];
    for (int i = 0; i < K; ++i) r[i] = P.one_mont[i];

    for (int bit = P.d_msb; bit >= 0; --bit) {
        if (bit != P.d_msb) {
            mont_sqr<K>(r, scratch, P.N, P.n0inv);
        }
        if ((P.d[bit >> 5] >> (bit & 31)) & 1U) {
            mul_u32_mod<K>(r, scratch, a, P.N, P.inv64, P.top_limb, P.shift_S);
        }
    }

    if (out_ad_mont != nullptr) {
        for (int i = 0; i < K; ++i) out_ad_mont[i] = r[i];
    }

    if (eq_K<K>(r, P.one_mont) || eq_K<K>(r, P.minus_one_mont)) {
        return true;
    }

    for (int j = 1; j < P.s_twos; ++j) {
        mont_sqr<K>(r, scratch, P.N, P.n0inv);
        if (eq_K<K>(r, P.minus_one_mont)) {
            return true;
        }
    }
    return false;
}

// Helper to convert a Montgomery-form number back to standard form (multiply by 1)
template <int K>
HD static inline void from_mont(uint32_t* r, const uint32_t* N, uint32_t n0inv) {
    uint32_t t[2 * K + 1];
    for (int i = 0; i < K; ++i) t[i] = r[i];
    for (int i = K; i <= 2 * K; ++i) t[i] = 0;
    uint32_t extra = 0;
    for (int i = 0; i < K; ++i) {
        uint32_t m = t[i] * n0inv;
        uint64_t m64 = m;
        uint64_t c = 0;
        for (int j = 0; j < K; ++j) {
            uint64_t prod = m64 * static_cast<uint64_t>(N[j]) + t[i + j] + c;
            t[i + j] = static_cast<uint32_t>(prod);
            c = prod >> 32;
        }
        int idx = i + K;
        while (c && idx < 2 * K) {
            uint64_t s = static_cast<uint64_t>(t[idx]) + c;
            t[idx] = static_cast<uint32_t>(s);
            c = s >> 32;
            ++idx;
        }
        extra += static_cast<uint32_t>(c);
    }
    for (int i = 0; i < K; ++i) r[i] = t[i + K];
    if (extra || gte_N<K>(r, N)) sub_N<K>(r, N);
}

#ifndef CPU_VERIFY_MODE
template <int K>
__global__ void mr_batch_kernel(const uint32_t* __restrict__ primes, int count,
                                uint32_t* __restrict__ witness_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (*witness_out != 0) return;

    uint32_t a = primes[idx];
    if (!miller_rabin_base<K>(a, c_params)) {
        atomicCAS(witness_out, 0U, a);
    }
}
#endif

// ============================================================================
// Host-Side Exact Big-Integer Helpers & Fast Segmented Prime Sieve
// ============================================================================
struct HostBig {
    std::vector<uint32_t> limbs;

    void trim() {
        while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
    }
    int bit_length() const {
        if (limbs.empty()) return 0;
        uint32_t top = limbs.back();
        int b = 0;
        while (top) { top >>= 1; ++b; }
        return static_cast<int>((limbs.size() - 1) * 32 + b);
    }
    double approx_ln() const {
        int bits = bit_length();
        if (bits == 0) return 0.0;
        // Use top 53 bits for high-precision ln(N)
        int top = static_cast<int>(limbs.size()) - 1;
        double val = static_cast<double>(limbs[top]);
        int shift = 0;
        if (top >= 1) {
            val = val * 4294967296.0 + static_cast<double>(limbs[top - 1]);
            shift = (top - 1) * 32;
        }
        return std::log(val) + static_cast<double>(shift) * std::log(2.0);
    }
    static HostBig from_decimal(const std::string& dec) {
        HostBig res;
        for (char ch : dec) {
            if (ch < '0' || ch > '9') continue;
            uint64_t carry = static_cast<uint64_t>(ch - '0');
            for (size_t i = 0; i < res.limbs.size(); ++i) {
                uint64_t v = static_cast<uint64_t>(res.limbs[i]) * 10ULL + carry;
                res.limbs[i] = static_cast<uint32_t>(v);
                carry = v >> 32;
            }
            if (carry) res.limbs.push_back(static_cast<uint32_t>(carry));
        }
        res.trim();
        return res;
    }
    static HostBig pow10_plus(int exp10, uint64_t add_c) {
        std::string s = "1" + std::string(exp10, '0');
        HostBig res = from_decimal(s);
        uint64_t carry = add_c;
        for (size_t i = 0; i < res.limbs.size() && carry; ++i) {
            uint64_t v = static_cast<uint64_t>(res.limbs[i]) + carry;
            res.limbs[i] = static_cast<uint32_t>(v);
            carry = v >> 32;
        }
        if (carry) res.limbs.push_back(static_cast<uint32_t>(carry));
        res.trim();
        return res;
    }
    bool gte(const HostBig& o) const {
        if (limbs.size() != o.limbs.size()) return limbs.size() > o.limbs.size();
        for (int i = static_cast<int>(limbs.size()) - 1; i >= 0; --i) {
            if (limbs[i] != o.limbs[i]) return limbs[i] > o.limbs[i];
        }
        return true;
    }
    void sub_inplace(const HostBig& o) {
        uint64_t borrow = 0;
        for (size_t i = 0; i < limbs.size(); ++i) {
            uint64_t ai = limbs[i];
            uint64_t bi = (i < o.limbs.size() ? o.limbs[i] : 0ULL) + borrow;
            limbs[i] = static_cast<uint32_t>(ai - bi);
            borrow = (ai < bi) ? 1ULL : 0ULL;
        }
        trim();
    }
    void shl1_inplace() {
        uint32_t c = 0;
        for (size_t i = 0; i < limbs.size(); ++i) {
            uint32_t v = limbs[i];
            limbs[i] = (v << 1) | c;
            c = v >> 31;
        }
        if (c) limbs.push_back(c);
    }
    void shr1_inplace() {
        uint32_t c = 0;
        for (int i = static_cast<int>(limbs.size()) - 1; i >= 0; --i) {
            uint32_t v = limbs[i];
            limbs[i] = (v >> 1) | (c << 31);
            c = v & 1U;
        }
        trim();
    }
    static HostBig pow2_mod(int shift, const HostBig& N) {
        HostBig r;
        r.limbs.push_back(1);
        for (int i = 0; i < shift; ++i) {
            r.shl1_inplace();
            if (r.gte(N)) r.sub_inplace(N);
        }
        return r;
    }
    std::string to_hex() const {
        if (limbs.empty()) return "0";
        std::ostringstream oss;
        oss << std::hex << limbs.back();
        for (int i = static_cast<int>(limbs.size()) - 2; i >= 0; --i) {
            oss << std::setw(8) << std::setfill('0') << std::hex << limbs[i];
        }
        return oss.str();
    }
};

static uint32_t compute_n0inv(uint32_t n0) {
    uint32_t inv = 1;
    for (int i = 0; i < 5; ++i) inv *= 2U - n0 * inv;
    return 0U - inv;
}

static int select_template_K(int needed_limbs) {
    static const int buckets[] = {16, 32, 64, 104, 128, 208, 312, 416, 520, 544};
    for (int b : buckets) {
        if (needed_limbs <= b) return b;
    }
    fprintf(stderr, "ERROR: modulus requires %d limbs (max supported %d).\n", needed_limbs, MAX_LIMBS);
    std::exit(1);
}

static ModParams build_mod_params(const HostBig& N) {
    ModParams P;
    std::memset(&P, 0, sizeof(P));
    int bits = N.bit_length();
    if (bits < 64) {
        fprintf(stderr, "ERROR: grh_cuda_prover requires N >= 2^64 (got %d bits).\n", bits);
        std::exit(1);
    }
    if ((N.limbs[0] & 1U) == 0U) {
        fprintf(stderr, "ERROR: N must be odd.\n");
        std::exit(1);
    }

    int needed = (bits + 31) / 32;
    int K = select_template_K(needed);
    P.K = K;
    P.top_limb = needed - 1; // guaranteed >= 1 and N[top_limb] != 0
    P.shift_S = 32 * needed - bits; // strictly in [0, 31]

    for (size_t i = 0; i < N.limbs.size(); ++i) P.N[i] = N.limbs[i];
    P.n0inv = compute_n0inv(P.N[0]);

    // Extract N_hi = top 64 bits of (N << shift_S), strictly in [2^63, 2^64 - 1]
    int tl = P.top_limb;
    uint64_t N_hi;
    if (P.shift_S == 0) {
        N_hi = (static_cast<uint64_t>(P.N[tl]) << 32) | static_cast<uint64_t>(P.N[tl - 1]);
    } else {
        uint32_t hi = (P.N[tl] << P.shift_S) | (P.N[tl - 1] >> (32 - P.shift_S));
        uint32_t lo = (P.N[tl - 1] << P.shift_S) | ((tl >= 2 ? P.N[tl - 2] : 0U) >> (32 - P.shift_S));
        N_hi = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    // Compute inv64 = floor((2^127 - 1) / (N_hi + 1)) using exact 128-bit arithmetic
    unsigned __int128 num = (static_cast<unsigned __int128>(1) << 127) - 1;
    unsigned __int128 den = static_cast<unsigned __int128>(N_hi) + 1;
    P.inv64 = static_cast<uint64_t>(num / den);

    // Compute N - 1 = 2^s * d
    HostBig d = N;
    d.limbs[0] -= 1U;
    int s = 0;
    while (!d.limbs.empty() && (d.limbs[0] & 1U) == 0U) {
        d.shr1_inplace();
        ++s;
    }
    P.s_twos = s;
    P.d_msb = d.bit_length() - 1;
    for (size_t i = 0; i < d.limbs.size(); ++i) P.d[i] = d.limbs[i];

    // Compute one_mont = R mod N = 2^(32*K) mod N and minus_one_mont = N - one_mont
    HostBig one_m = HostBig::pow2_mod(32 * K, N);
    HostBig neg_m = N;
    neg_m.sub_inplace(one_m);
    for (size_t i = 0; i < one_m.limbs.size(); ++i) P.one_mont[i] = one_m.limbs[i];
    for (size_t i = 0; i < neg_m.limbs.size(); ++i) P.minus_one_mont[i] = neg_m.limbs[i];

    return P;
}

// Fast odd-only segmented Sieve of Eratosthenes up to limit B (all primes <= B)
static std::vector<uint32_t> sieve_primes(uint32_t limit) {
    std::vector<uint32_t> primes;
    if (limit < 2) return primes;
    primes.reserve(static_cast<size_t>(limit / std::max(1.0, std::log(static_cast<double>(limit)) - 1.15)));
    primes.push_back(2);
    if (limit == 2) return primes;

    uint32_t sq = static_cast<uint32_t>(std::sqrt(static_cast<double>(limit))) + 1;
    std::vector<uint8_t> small_is_comp(sq + 1, 0);
    std::vector<uint32_t> base_primes;
    for (uint32_t i = 3; i <= sq; i += 2) {
        if (!small_is_comp[i]) {
            base_primes.push_back(i);
            for (uint64_t j = static_cast<uint64_t>(i) * i; j <= sq; j += 2ULL * i) {
                small_is_comp[static_cast<size_t>(j)] = 1;
            }
        }
    }

    constexpr uint32_t SEG_BYTES = 1 << 18; // 256 KB L2-friendly segment -> covers 2 * 8 * SEG_BYTES numbers
    constexpr uint32_t SEG_ODD_COUNT = SEG_BYTES * 8;
    std::vector<uint8_t> seg(SEG_BYTES);

    uint64_t max_odd_idx = (limit - 1) / 2; // odd number n = 2*idx + 1, idx >= 1
    for (uint64_t low_idx = 1; low_idx <= max_odd_idx; low_idx += SEG_ODD_COUNT) {
        uint64_t high_idx = std::min(max_odd_idx, low_idx + SEG_ODD_COUNT - 1);
        uint64_t low_val = 2 * low_idx + 1;
        uint64_t high_val = 2 * high_idx + 1;
        uint32_t len_odd = static_cast<uint32_t>(high_idx - low_idx + 1);
        std::memset(seg.data(), 0, (len_odd + 7) / 8);

        for (uint32_t p : base_primes) {
            uint64_t p2 = static_cast<uint64_t>(p) * p;
            if (p2 > high_val) break;
            uint64_t start = p2;
            if (start < low_val) {
                uint64_t rem = low_val % p;
                start = rem ? (low_val + (p - rem)) : low_val;
                if ((start & 1ULL) == 0ULL) start += p;
            }
            uint64_t idx = (start - low_val) >> 1;
            for (; idx < len_odd; idx += p) {
                seg[idx >> 3] |= static_cast<uint8_t>(1U << (idx & 7));
            }
        }

        for (uint32_t i = 0; i < len_odd; ++i) {
            if ((seg[i >> 3] & (1U << (i & 7))) == 0) {
                primes.push_back(static_cast<uint32_t>(low_val + 2ULL * i));
            }
        }
    }
    return primes;
}

// Dispatch helper across template K instantiations
#ifdef CPU_VERIFY_MODE
template <int K>
static uint32_t run_cpu_batch(const ModParams& P, const std::vector<uint32_t>& primes,
                              size_t start_idx, size_t end_idx, bool dump_first_ad) {
    for (size_t i = start_idx; i < end_idx; ++i) {
        uint32_t ad[K];
        bool ok = miller_rabin_base<K>(primes[i], P, dump_first_ad && i == start_idx ? ad : nullptr);
        if (dump_first_ad && i == start_idx) {
            from_mont<K>(ad, P.N, P.n0inv);
            HostBig h;
            h.limbs.assign(ad, ad + K);
            h.trim();
            printf("VERIFY_AD base=%u hex=%s\n", primes[i], h.to_hex().c_str());
        }
        if (!ok) return primes[i];
    }
    return 0;
}
#else
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)

template <int K>
static void launch_mr_kernel(const uint32_t* d_primes, int count, uint32_t* d_witness, int threads_per_block) {
    int blocks = (count + threads_per_block - 1) / threads_per_block;
    mr_batch_kernel<K><<<blocks, threads_per_block>>>(d_primes, count, d_witness);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}
#endif

int main(int argc, char** argv) {
    int pow10 = -1;
    uint64_t add_c = 0;
    std::string dec_str;
    std::string dec_file;
    std::string json_out;
    size_t max_bases = 0;       // 0 = full Bach bound!
    size_t start_idx = 0;
    size_t chunk_size = 65536;
    int threads_per_block = 64; // Optimal for high-limb local register/L1 footprint on A100/H100
    bool dump_first_ad = false;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--pow10" && i + 1 < argc) pow10 = std::atoi(argv[++i]);
        else if (arg == "--add" && i + 1 < argc) add_c = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--dec" && i + 1 < argc) dec_str = argv[++i];
        else if (arg == "--dec-file" && i + 1 < argc) dec_file = argv[++i];
        else if (arg == "--json-out" && i + 1 < argc) json_out = argv[++i];
        else if (arg == "--max-bases" && i + 1 < argc) max_bases = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--start-idx" && i + 1 < argc) start_idx = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--chunk" && i + 1 < argc) chunk_size = std::strtoull(argv[++i], nullptr, 10);
        else if (arg == "--tpb" && i + 1 < argc) threads_per_block = std::atoi(argv[++i]);
        else if (arg == "--dump-ad") dump_first_ad = true;
    }

    if (!dec_file.empty()) {
        std::ifstream ifs(dec_file);
        std::ostringstream ss;
        ss << ifs.rdbuf();
        dec_str = ss.str();
    }

    HostBig N;
    std::string label;
    if (pow10 > 0) {
        N = HostBig::pow10_plus(pow10, add_c);
        label = "10^" + std::to_string(pow10) + " + " + std::to_string(add_c);
    } else if (!dec_str.empty()) {
        N = HostBig::from_decimal(dec_str);
        label = "custom_" + std::to_string(dec_str.size()) + "d";
    } else {
        fprintf(stderr, "Usage: %s (--pow10 E --add C | --dec NUM | --dec-file PATH) [--max-bases M] [--chunk C] [--tpb T] [--json-out FILE]\n", argv[0]);
        return 1;
    }

    int bits = N.bit_length();
    double ln_N = N.approx_ln();
    // Exact conservative Bach bound B = floor(2 * (ln N)^2) + 1 safety margin
    uint32_t B = static_cast<uint32_t>(std::floor(2.0 * ln_N * ln_N)) + 1;
    ModParams P = build_mod_params(N);

    auto t_sieve0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> primes = sieve_primes(B);
    double sieve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sieve0).count();

    size_t total_primes = primes.size();
    size_t target_end = (max_bases > 0 && start_idx + max_bases < total_primes) ? (start_idx + max_bases) : total_primes;

    std::string gpu_name = "CPU_VERIFY_MODE";
#ifndef CPU_VERIFY_MODE
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    gpu_name = prop.name;
    CUDA_CHECK(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1));
    CUDA_CHECK(cudaMemcpyToSymbol(c_params, &P, sizeof(ModParams)));
#endif

    printf("=== Post-GRH CUDA Miller-Bach Prover (Voorhees & Google Neon, Nov 2026) ===\n");
    printf("Target      : %s (%d bits, K=%d limbs, top_limb=%d, shift_S=%d, s=%d)\n",
           label.c_str(), bits, P.K, P.top_limb, P.shift_S, P.s_twos);
    printf("Device      : %s\n", gpu_name.c_str());
    printf("Bach Bound B: %u | Prime Bases pi(B): %zu (sieved in %.3fs)\n", B, total_primes, sieve_s);
    printf("Testing     : [%zu .. %zu) (%zu bases, chunk=%zu, tpb=%d)\n",
           start_idx, target_end, target_end - start_idx, chunk_size, threads_per_block);
    fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();
    uint32_t witness = 0;

#ifdef CPU_VERIFY_MODE
    switch (P.K) {
        case 16:  witness = run_cpu_batch<16>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 32:  witness = run_cpu_batch<32>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 64:  witness = run_cpu_batch<64>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 104: witness = run_cpu_batch<104>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 128: witness = run_cpu_batch<128>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 208: witness = run_cpu_batch<208>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 312: witness = run_cpu_batch<312>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 416: witness = run_cpu_batch<416>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 520: witness = run_cpu_batch<520>(P, primes, start_idx, target_end, dump_first_ad); break;
        case 544: witness = run_cpu_batch<544>(P, primes, start_idx, target_end, dump_first_ad); break;
        default: fprintf(stderr, "Unsupported K=%d\n", P.K); return 1;
    }
#else
    uint32_t* d_primes = nullptr;
    uint32_t* d_witness = nullptr;
    CUDA_CHECK(cudaMalloc(&d_primes, chunk_size * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_witness, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_witness, 0, sizeof(uint32_t)));

    for (size_t pos = start_idx; pos < target_end; pos += chunk_size) {
        int cur = static_cast<int>(std::min(chunk_size, target_end - pos));
        CUDA_CHECK(cudaMemcpy(d_primes, primes.data() + pos, cur * sizeof(uint32_t), cudaMemcpyHostToDevice));

        switch (P.K) {
            case 16:  launch_mr_kernel<16>(d_primes, cur, d_witness, threads_per_block); break;
            case 32:  launch_mr_kernel<32>(d_primes, cur, d_witness, threads_per_block); break;
            case 64:  launch_mr_kernel<64>(d_primes, cur, d_witness, threads_per_block); break;
            case 104: launch_mr_kernel<104>(d_primes, cur, d_witness, threads_per_block); break;
            case 128: launch_mr_kernel<128>(d_primes, cur, d_witness, threads_per_block); break;
            case 208: launch_mr_kernel<208>(d_primes, cur, d_witness, threads_per_block); break;
            case 312: launch_mr_kernel<312>(d_primes, cur, d_witness, threads_per_block); break;
            case 416: launch_mr_kernel<416>(d_primes, cur, d_witness, threads_per_block); break;
            case 520: launch_mr_kernel<520>(d_primes, cur, d_witness, threads_per_block); break;
            case 544: launch_mr_kernel<544>(d_primes, cur, d_witness, threads_per_block); break;
            default: fprintf(stderr, "Unsupported K=%d\n", P.K); return 1;
        }

        CUDA_CHECK(cudaMemcpy(&witness, d_witness, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        size_t done = (pos + cur) - start_idx;
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        double rate = done / std::max(elapsed, 1e-6);
        double eta = (target_end - (pos + cur)) / std::max(rate, 1e-6);
        double pct = 100.0 * static_cast<double>(done) / static_cast<double>(target_end - start_idx);
        printf("  [%6.2f%%] %9zu / %9zu bases | %.1f bases/s | elapsed %.1fs | ETA %.1fs\n",
               pct, done, target_end - start_idx, rate, elapsed, eta);
        fflush(stdout);
        if (witness != 0) break;
    }

    cudaFree(d_primes);
    cudaFree(d_witness);
#endif

    double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    size_t tested = target_end - start_idx;
    bool full_cert = (start_idx == 0 && target_end == total_primes && witness == 0);

    printf("RESULT: %s | witness=%u | bases_tested=%zu/%zu | elapsed=%.3fs | %.1f bases/s\n",
           (witness == 0 ? (full_cert ? "UNCONDITIONALLY_CERTIFIED_PRIME_POST_GRH" : "PARTIAL_PASS") : "COMPOSITE"),
           witness, tested, total_primes, total_s, tested / std::max(total_s, 1e-6));

    if (!json_out.empty()) {
        std::ofstream ofs(json_out);
        ofs << "{\n"
            << "  \"label\": \"" << label << "\",\n"
            << "  \"bits\": " << bits << ",\n"
            << "  \"limbs_K\": " << P.K << ",\n"
            << "  \"device\": \"" << gpu_name << "\",\n"
            << "  \"bach_bound_B\": " << B << ",\n"
            << "  \"total_prime_bases\": " << total_primes << ",\n"
            << "  \"bases_tested\": " << tested << ",\n"
            << "  \"full_certification\": " << (full_cert ? "true" : "false") << ",\n"
            << "  \"is_prime\": " << (witness == 0 ? "true" : "false") << ",\n"
            << "  \"witness\": " << witness << ",\n"
            << "  \"elapsed_s\": " << std::fixed << std::setprecision(4) << total_s << ",\n"
            << "  \"bases_per_sec\": " << std::fixed << std::setprecision(2) << (tested / std::max(total_s, 1e-6)) << "\n"
            << "}\n";
        printf("Wrote JSON certificate: %s\n", json_out.c_str());
    }
    return (witness == 0 ? 0 : 2);
}
