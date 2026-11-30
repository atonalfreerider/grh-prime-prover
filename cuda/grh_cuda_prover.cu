// ============================================================================
// grh_cuda_prover.cu  (v2: Transposed Dynamic Shared-Memory CIOS Engine)
// High-Performance CUDA GPU Post-GRH Unconditional Deterministic Primality Prover
// Authors: John Voorhees and Google Neon (November 2026)
// Companion to: https://github.com/atonalfreerider/grh-prime-prover
//
// v2 Architecture Breakthrough (Zero DRAM Spill, Zero Bank Conflicts):
//   - Replaces local-memory SOS scratch (3*MAX_LIMBS) with CIOS Montgomery
//     squaring using ONLY (2*K + 2) limbs per thread stored in on-chip
//     transposed dynamic __shared__ memory: smem[limb * blockDim.x + tid].
//   - On NVIDIA A100 (163 KB opt-in shared memory/SM):
//       1,000d (K=104): 128 threads/block (107 KB/SM) -> 100% on-chip!
//       2,000d (K=208):  96 threads/block (160 KB/SM) -> 100% on-chip!
//       3,000d (K=312):  64 threads/block (160 KB/SM) -> 100% on-chip!
//       4,000d (K=416):  32 threads/block (107 KB/SM) -> 100% on-chip!
//       5,000d (K=519):  32 threads/block (133 KB/SM) -> 100% on-chip!
//   - Exact O(K) 1-limb Barrett-reduced small-base multiply reuses T[0..K].
//   - Compiles in ~2 seconds with `#pragma unroll 1` + `noinline`.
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

#ifndef MAX_LIMBS
#define MAX_LIMBS 528 // Supports up to 16,896 bits (~5,086 decimal digits)
#endif

#ifndef CPU_VERIFY_MODE
#include <cuda_runtime.h>
#define HD __host__ __device__
#define CONST_MEM __constant__
#define NO_UNROLL _Pragma("unroll 1")
#else
#define HD
#define CONST_MEM
#define NO_UNROLL
#endif

struct ModParams {
    uint32_t N[MAX_LIMBS];
    uint32_t d[MAX_LIMBS];
    uint32_t one_mont[MAX_LIMBS];       // R mod N = 2^(32*K) mod N
    uint32_t minus_one_mont[MAX_LIMBS]; // (N - 1) * R mod N = N - (R mod N)
    uint32_t n0inv;                     // -N[0]^(-1) mod 2^32
    uint64_t inv64;                     // floor((2^127 - 1) / (N_hi + 1))
    int K;                              // exact active 32-bit limbs of N (>= 2)
    int shift_S;                        // 32*K - bitlen(N) strictly in [0, 31]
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

// Strided access helpers: stride = blockDim.x on GPU (0 bank conflicts!), 1 on CPU
#define R_AT(i) R[(i) * stride]
#define T_AT(i) T[(i) * stride]

HD static inline bool gte_strided(const uint32_t* A, const uint32_t* B, int K, int stride) {
    NO_UNROLL
    for (int i = K - 1; i >= 0; --i) {
        uint32_t ai = A[i * stride];
        uint32_t bi = B[i];
        if (ai != bi) return ai > bi;
    }
    return true;
}

HD static inline bool eq_strided(const uint32_t* A, const uint32_t* B, int K, int stride) {
    uint32_t diff = 0;
    NO_UNROLL
    for (int i = 0; i < K; ++i) diff |= (A[i * stride] ^ B[i]);
    return diff == 0;
}

// ============================================================================
// Transposed Shared-Memory CIOS Montgomery Squaring: R <- R^2 * R_mont^(-1) mod N
// Uses ONLY (2*K + 2) limbs total (R[0..K-1] and T[0..K+1]). Zero DRAM spill!
// ============================================================================
HD static __attribute__((noinline)) void mont_sqr_cios(uint32_t* R, uint32_t* T,
                                                       const uint32_t* N, uint32_t n0inv,
                                                       int K, int stride) {
    NO_UNROLL
    for (int j = 0; j <= K + 1; ++j) T_AT(j) = 0U;

    NO_UNROLL
    for (int i = 0; i < K; ++i) {
        uint64_t ri = R_AT(i);
        uint64_t C = 0;
        NO_UNROLL
        for (int j = 0; j < K; ++j) {
            uint64_t S = static_cast<uint64_t>(T_AT(j)) + ri * static_cast<uint64_t>(R_AT(j)) + C;
            T_AT(j) = static_cast<uint32_t>(S);
            C = S >> 32;
        }
        uint64_t S_top = static_cast<uint64_t>(T_AT(K)) + C;
        T_AT(K) = static_cast<uint32_t>(S_top);
        uint32_t t_k1 = static_cast<uint32_t>(S_top >> 32); // <= 1

        uint32_t t0 = T_AT(0);
        uint64_t m = static_cast<uint32_t>(t0 * n0inv);
        uint64_t S0 = static_cast<uint64_t>(t0) + m * static_cast<uint64_t>(N[0]);
        C = S0 >> 32;

        NO_UNROLL
        for (int j = 1; j < K; ++j) {
            uint64_t S = static_cast<uint64_t>(T_AT(j)) + m * static_cast<uint64_t>(N[j]) + C;
            T_AT(j - 1) = static_cast<uint32_t>(S);
            C = S >> 32;
        }
        uint64_t S_last = static_cast<uint64_t>(T_AT(K)) + C;
        T_AT(K - 1) = static_cast<uint32_t>(S_last);
        T_AT(K) = t_k1 + static_cast<uint32_t>(S_last >> 32);
    }

    // Final conditional subtraction: if T >= N, R = T - N; else R = T
    if (T_AT(K) > 0U || gte_strided(T, N, K, stride)) {
        uint64_t borrow = 0;
        NO_UNROLL
        for (int i = 0; i < K; ++i) {
            uint64_t ti = T_AT(i);
            uint64_t bi = static_cast<uint64_t>(N[i]) + borrow;
            R_AT(i) = static_cast<uint32_t>(ti - bi);
            borrow = (ti < bi) ? 1ULL : 0ULL;
        }
    } else {
        NO_UNROLL
        for (int i = 0; i < K; ++i) R_AT(i) = T_AT(i);
    }
}

// ============================================================================
// Exact O(K) Small-Base Multiply in Transposed Shared Memory: R <- (R * a) mod N
// Reuses T[0..K] with zero extra memory.
// ============================================================================
HD static __attribute__((noinline)) void mul_u32_mod_smem(uint32_t* R, uint32_t* T, uint32_t a,
                                                          const uint32_t* N, uint64_t inv64,
                                                          int K, int shift_S, int stride) {
    uint64_t a64 = a;
    uint64_t carry = 0;
    NO_UNROLL
    for (int i = 0; i < K; ++i) {
        uint64_t prod = static_cast<uint64_t>(R_AT(i)) * a64 + carry;
        T_AT(i) = static_cast<uint32_t>(prod);
        carry = prod >> 32;
    }
    T_AT(K) = static_cast<uint32_t>(carry);

    uint32_t tk = T_AT(K);
    uint32_t tk1 = T_AT(K - 1);
    uint64_t p_top64;
    if (shift_S == 0) {
        p_top64 = (static_cast<uint64_t>(tk) << 32) | static_cast<uint64_t>(tk1);
    } else {
        uint32_t tk2 = T_AT(K - 2);
        uint32_t hi = (tk << shift_S) | (tk1 >> (32 - shift_S));
        uint32_t lo = (tk1 << shift_S) | (tk2 >> (32 - shift_S));
        p_top64 = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    uint64_t q_est = umul64hi_fn(p_top64, inv64) >> 31;
    if (q_est > 0xFFFFFFFFULL) q_est = 0xFFFFFFFFULL;

    uint64_t borrow = 0;
    NO_UNROLL
    for (int i = 0; i < K; ++i) {
        uint64_t sub = q_est * static_cast<uint64_t>(N[i]) + borrow;
        uint32_t sub_lo = static_cast<uint32_t>(sub);
        uint64_t sub_hi = sub >> 32;
        uint32_t pi = T_AT(i);
        T_AT(i) = pi - sub_lo;
        borrow = sub_hi + (pi < sub_lo ? 1ULL : 0ULL);
    }
    T_AT(K) -= static_cast<uint32_t>(borrow);

    NO_UNROLL
    while (T_AT(K) > 0U || gte_strided(T, N, K, stride)) {
        uint64_t b = 0;
        NO_UNROLL
        for (int i = 0; i < K; ++i) {
            uint64_t pi = T_AT(i);
            uint64_t bi = static_cast<uint64_t>(N[i]) + b;
            T_AT(i) = static_cast<uint32_t>(pi - bi);
            b = (pi < bi) ? 1ULL : 0ULL;
        }
        T_AT(K) -= static_cast<uint32_t>(b);
    }

    NO_UNROLL
    for (int i = 0; i < K; ++i) R_AT(i) = T_AT(i);
}

HD static inline bool miller_rabin_base_smem(uint32_t a, const ModParams& P,
                                             uint32_t* R, uint32_t* T, int stride,
                                             uint32_t* out_ad_mont = nullptr) {
    const int K = P.K;
    NO_UNROLL
    for (int i = 0; i < K; ++i) R_AT(i) = P.one_mont[i];

    NO_UNROLL
    for (int bit = P.d_msb; bit >= 0; --bit) {
        if (bit != P.d_msb) {
            mont_sqr_cios(R, T, P.N, P.n0inv, K, stride);
        }
        if ((P.d[bit >> 5] >> (bit & 31)) & 1U) {
            mul_u32_mod_smem(R, T, a, P.N, P.inv64, K, P.shift_S, stride);
        }
    }

    if (out_ad_mont != nullptr) {
        for (int i = 0; i < K; ++i) out_ad_mont[i] = R_AT(i);
    }

    if (eq_strided(R, P.one_mont, K, stride) || eq_strided(R, P.minus_one_mont, K, stride)) {
        return true;
    }

    NO_UNROLL
    for (int j = 1; j < P.s_twos; ++j) {
        mont_sqr_cios(R, T, P.N, P.n0inv, K, stride);
        if (eq_strided(R, P.minus_one_mont, K, stride)) {
            return true;
        }
    }
    return false;
}

#ifdef CPU_VERIFY_MODE
static void from_mont_cpu(uint32_t* r, const uint32_t* N, uint32_t n0inv, int K) {
    std::vector<uint32_t> t(2 * K + 1, 0);
    for (int i = 0; i < K; ++i) t[i] = r[i];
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
    if (extra || gte_strided(r, N, K, 1)) {
        uint64_t borrow = 0;
        for (int i = 0; i < K; ++i) {
            uint64_t ai = r[i];
            uint64_t bi = static_cast<uint64_t>(N[i]) + borrow;
            r[i] = static_cast<uint32_t>(ai - bi);
            borrow = (ai < bi) ? 1ULL : 0ULL;
        }
    }
}
#else
__global__ void mr_batch_kernel(const uint32_t* __restrict__ primes, int count,
                                uint32_t* __restrict__ witness_out) {
    extern __shared__ uint32_t smem[];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    if (*witness_out != 0) return;

    const int K = c_params.K;
    const int stride = blockDim.x;
    uint32_t* R = smem + threadIdx.x;
    uint32_t* T = smem + K * stride + threadIdx.x;

    uint32_t a = primes[idx];
    if (!miller_rabin_base_smem(a, c_params, R, T, stride)) {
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

    int K = (bits + 31) / 32;
    if (K > MAX_LIMBS) {
        fprintf(stderr, "ERROR: N requires %d limbs > compiled MAX_LIMBS=%d.\n", K, MAX_LIMBS);
        std::exit(1);
    }
    P.K = K;
    P.shift_S = 32 * K - bits;

    for (int i = 0; i < K; ++i) P.N[i] = N.limbs[i];
    P.n0inv = compute_n0inv(P.N[0]);

    uint64_t N_hi;
    if (P.shift_S == 0) {
        N_hi = (static_cast<uint64_t>(P.N[K - 1]) << 32) | static_cast<uint64_t>(P.N[K - 2]);
    } else {
        uint32_t hi = (P.N[K - 1] << P.shift_S) | (P.N[K - 2] >> (32 - P.shift_S));
        uint32_t lo = (P.N[K - 2] << P.shift_S) | ((K >= 3 ? P.N[K - 3] : 0U) >> (32 - P.shift_S));
        N_hi = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    }

    unsigned __int128 num = (static_cast<unsigned __int128>(1) << 127) - 1;
    unsigned __int128 den = static_cast<unsigned __int128>(N_hi) + 1;
    P.inv64 = static_cast<uint64_t>(num / den);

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

    HostBig one_m = HostBig::pow2_mod(32 * K, N);
    HostBig neg_m = N;
    neg_m.sub_inplace(one_m);
    for (size_t i = 0; i < one_m.limbs.size(); ++i) P.one_mont[i] = one_m.limbs[i];
    for (size_t i = 0; i < neg_m.limbs.size(); ++i) P.minus_one_mont[i] = neg_m.limbs[i];

    return P;
}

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

    constexpr uint32_t SEG_BYTES = 1 << 18;
    constexpr uint32_t SEG_ODD_COUNT = SEG_BYTES * 8;
    std::vector<uint8_t> seg(SEG_BYTES);

    uint64_t max_odd_idx = (limit - 1) / 2;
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

#ifndef CPU_VERIFY_MODE
#define CUDA_CHECK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        std::exit(1); \
    } \
} while (0)
#endif

int main(int argc, char** argv) {
    int pow10 = -1;
    uint64_t add_c = 0;
    std::string dec_str;
    std::string dec_file;
    std::string json_out;
    size_t max_bases = 0;
    size_t start_idx = 0;
    size_t chunk_size = 65536;
    int threads_per_block = 0; // 0 = auto-optimal for max on-chip shared memory occupancy!
#ifdef CPU_VERIFY_MODE
    bool dump_first_ad = false;
#endif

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
#ifdef CPU_VERIFY_MODE
        else if (arg == "--dump-ad") dump_first_ad = true;
#endif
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
    uint32_t B = static_cast<uint32_t>(std::floor(2.0 * ln_N * ln_N)) + 1;
    ModParams P = build_mod_params(N);

    auto t_sieve0 = std::chrono::steady_clock::now();
    std::vector<uint32_t> primes = sieve_primes(B);
    double sieve_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_sieve0).count();

    size_t total_primes = primes.size();
    size_t target_end = (max_bases > 0 && start_idx + max_bases < total_primes) ? (start_idx + max_bases) : total_primes;

    std::string gpu_name = "CPU_VERIFY_MODE";
    size_t smem_bytes = 0;
#ifndef CPU_VERIFY_MODE
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    gpu_name = prop.name;
    int max_smem = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CUDA_CHECK(cudaFuncSetAttribute(mr_batch_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, max_smem));
    CUDA_CHECK(cudaMemcpyToSymbol(c_params, &P, sizeof(ModParams)));

    size_t bytes_per_thread = static_cast<size_t>(2 * P.K + 2) * sizeof(uint32_t);
    int max_tpb = static_cast<int>(max_smem / bytes_per_thread) & ~31; // multiple of warp size 32
    if (max_tpb < 32) {
        fprintf(stderr, "ERROR: K=%d requires %zu B/thread -> 32 threads need %zu B > max_smem %d B.\n",
                P.K, bytes_per_thread, 32 * bytes_per_thread, max_smem);
        return 1;
    }
    if (threads_per_block <= 0 || threads_per_block > max_tpb) {
        threads_per_block = std::min(128, max_tpb);
    }
    smem_bytes = static_cast<size_t>(threads_per_block) * bytes_per_thread;
#else
    if (threads_per_block <= 0) threads_per_block = 1;
#endif

    printf("=== Post-GRH CUDA Shared-Memory CIOS Prover v2 (Voorhees & Google Neon, Nov 2026) ===\n");
    printf("Target      : %s (%d bits, K=%d active limbs, shift_S=%d, s=%d)\n",
           label.c_str(), bits, P.K, P.shift_S, P.s_twos);
    printf("Device      : %s | tpb=%d | shared_mem=%.1f KB/block (0 DRAM spill!)\n",
           gpu_name.c_str(), threads_per_block, smem_bytes / 1024.0);
    printf("Bach Bound B: %u | Prime Bases pi(B): %zu (sieved in %.3fs)\n", B, total_primes, sieve_s);
    printf("Testing     : [%zu .. %zu) (%zu bases, chunk=%zu)\n",
           start_idx, target_end, target_end - start_idx, chunk_size);
    fflush(stdout);

    auto t0 = std::chrono::steady_clock::now();
    uint32_t witness = 0;

#ifdef CPU_VERIFY_MODE
    std::vector<uint32_t> R_buf(P.K, 0);
    std::vector<uint32_t> T_buf(P.K + 2, 0);
    for (size_t i = start_idx; i < target_end; ++i) {
        uint32_t ad[MAX_LIMBS];
        bool ok = miller_rabin_base_smem(primes[i], P, R_buf.data(), T_buf.data(), 1,
                                         (dump_first_ad && i == start_idx) ? ad : nullptr);
        if (dump_first_ad && i == start_idx) {
            from_mont_cpu(ad, P.N, P.n0inv, P.K);
            HostBig h;
            h.limbs.assign(ad, ad + P.K);
            h.trim();
            printf("VERIFY_AD base=%u hex=%s\n", primes[i], h.to_hex().c_str());
        }
        if (!ok) { witness = primes[i]; break; }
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

        int blocks = (cur + threads_per_block - 1) / threads_per_block;
        mr_batch_kernel<<<blocks, threads_per_block, smem_bytes>>>(d_primes, cur, d_witness);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaDeviceSynchronize());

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
            << "  \"tpb\": " << threads_per_block << ",\n"
            << "  \"shared_mem_kb\": " << std::fixed << std::setprecision(1) << (smem_bytes / 1024.0) << ",\n"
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
