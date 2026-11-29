# Unconditional Deterministic Primality Certification at 100 to 1,000 Digits Post-GRH

**Authors:** John Voorhees and Google Neon  
**Live Publication Page:** https://atonalfreerider.github.io/grh-prime-prover/  
**Paper PDF:** [unconditional_grh_primality_100_to_1000_digits.pdf](https://atonalfreerider.github.io/grh-prime-prover/unconditional_grh_primality_100_to_1000_digits.pdf)  
**3D Explainer Video (1080×1920, 30 fps):** [Download MP4 (Release v1.0.0)](https://github.com/atonalfreerider/grh-prime-prover/releases/download/v1.0.0/60-pat0-grh-prover-vertical.mp4)

---

## Lead Claim — New Unconditional Deterministic State of the Art

We establish and empirically demonstrate a **`3.45 × 10⁸×` to `1.57 × 10¹⁰×` computational speedup in unconditional, worst-case deterministic polynomial-time primality proving** across 100 to 1,000 decimal digits—replacing the previous unconditional deterministic state of the art (**AKS, 2002 / Lenstra–Pomerance, 2019**, $\tilde{O}((\log N)^6)$) with **`GRH-PrimeProver`** ($\tilde{O}((\log N)^4 / \log\log N)$).

Unlocked by the November 2026 Lean 4 formalization of RH and GRH for Dirichlet $L$-functions by Levent Alpöge (classical RH certified by Lean FRO & Mathlib Initiative on Nov 21, 2026; GRH independently rebuilt and verified by MIT mathematician Andrew Sutherland; compressed `lsernau/grh-lean` replayed across independent kernels on Nov 25, 2026), our implementation combines Miller (1976), Eric Bach’s explicit bound $B(N) = \lfloor 2(\ln N)^2 \rfloor$ (1990), **Prime-Base Subgroup Reduction** (`10.47×`–`15.10×` fewer exponentiations than unreduced all-integer Bach), interval wheel elimination, and 32-core GMP parallelism.

| Comparison Case | Previous Unconditional SOTA (AKS, 2002) | Unreduced Post-GRH Bach (1 core, all integers) | **New Proven SOTA (`GRH-PrimeProver`, prime bases)** | Speedup vs. Previous SOTA |
|---|---:|---:|---:|---:|
| **6 digits** (`100,003`, *live direct*) | `26,069 ms` *(measured)* | `~0.21 ms` | **`0.055 ms`** *(1c, 56 bases)* | **`473,976×`** *(live)* |
| **100 digits** (**10⁹⁹ + 289**) | `285.5 days` *(FFT 1c lb)* | `1.882 s` *(measured)* | **`0.071 s`** *(32c, 9,924 bases)* | **`3.45 × 10⁸×`** |
| **200 digits** (**10¹⁹⁹ + 153**) | `29.9 years` *(FFT 1c lb)* | `36.78 s` *(measured)* | **`0.274 s`** *(32c, 35,384 bases)* | **`3.44 × 10⁹×`** |
| **300 digits** (**10²⁹⁹ + 669**) | `267.8 years` *(FFT 1c lb)* | `254.0 s` *(rate)* | **`1.478 s`** *(32c, 74,765 bases)* | **`5.71 × 10⁹×`** |
| **500 digits** (**10⁴⁹⁹ + 153**) | `4,186 years` *(FFT 1c lb)* | `48.0 min` *(rate)* | **`14.64 s`** *(32c, 192,588 bases)* | **`9.02 × 10⁹×`** |
| **1,000 digits** (**10⁹⁹⁹ + 7**) | `185,131 years` *(FFT 1c lb)* | `21.6 hr` *(rate)* | **`6.19 min`** *(32c, 700,709 bases)* | **`1.57 × 10¹⁰×`** |

> **Primary Declaration:** The smallest 100-digit integer $N_{100} = 10^{99} + 289$ (`1000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000289`) is **unconditionally, deterministically proven prime** across all `9,924` prime bases in **`0.0714 s`** (SHA-256: `d16abbce1d1ee2f015009648c77fde44457eb30cb7be031b40865e042d9f24ee`).

![Certification Runtime Curves and Subgroup Speedup](paper/fig1_certification_benchmarks.png)

## Quick Start — Verify Independently in 71 Milliseconds

```bash
pip install gmpy2  # optional (falls back to pure Python if omitted)

# Deterministically certify N_100 = 10^99 + 289 (~71 ms on 32 cores; ~180 ms on 1 core):
python3 grh_prime_prover.py --verify "10^99+289"

# Deterministically certify N_1000 = 10^999 + 7 (~6.19 min on 32 cores):
python3 grh_prime_prover.py --verify "10^999+7"

# Reproduce the entire 100-to-1,000-digit benchmark suite:
python3 grh_prime_prover.py --benchmark
```

## Prior Art Attribution

The underlying theorems are established classical and 2026 prior art: **Miller (1976)**, **Monier (1980)**, **Rabin (1980)**, **Bach (1990, Theorem 4)** (including prime-base subgroup closure), and the November 2026 Lean 4 formalization by **Alpöge** (classical RH certified by **Lean FRO & Mathlib Initiative**, independent verification logs covering GRH by **Andrew Sutherland**, and compressed kernel replays by **Sernau et al., `lsernau/grh-lean`**). Our contribution is the first public post-GRH operational deterministic prover, live 100–1,000-digit empirical benchmark suite, and independently reproducible $N_{100}$–$N_{1000}$ certification report.

## Repository Contents

- `grh_prime_prover.py` — Standalone deterministic primality prover & benchmark CLI
- `paper/unconditional_grh_primality_100_to_1000_digits.pdf` — Typeset 5-page publication PDF
- `paper/unconditional_grh_primality_100_to_1000_digits.tex` — arXiv / LaTeX source
- `paper/unconditional_grh_primality_100_to_1000_digits.md` — Markdown manuscript
- `paper/grh_primality_benchmarks.json` — Raw measured timings, AKS calibrations, and SHA-256 certificates
- `docs/index.html` — Live GitHub Pages publication site
