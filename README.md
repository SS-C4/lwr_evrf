# LWR eVRF

Exponent Verifiable Random Function (eVRF) implementation using class group cryptography built on top of [BICYCL](https://github.com/music-group/BICYCL).

## Prerequisites

- **CMake** ≥ 3.14
- **GMP** (GNU Multiple Precision Arithmetic Library)
- **OpenSSL**
- **OpenMP**
- **Go** (for `external/go-lfs`)

On macOS:
```bash
brew install gmp openssl cmake llvm libomp go
```

## Build

```bash
# Initialize submodules (first time only)
git submodule update --init --recursive

# Regenerate the tracked Go LFS wrapper only after changing its Go source.
(cd external/go-lfs && go build -buildmode=c-archive -o lfs_wrapper.a)

# Configure and build
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target evrf_demo lwr_evrf_tests lwr_evrf_bench --parallel
```

If changing compilers or dependency locations, remove `build/` and configure
again so CMake does not reuse the old compiler cache.

## Usage

### Run the eVRF

The `evrf_demo` executable is the end-to-end eVRF program. It performs costly
class-group precomputation; build first, then run it once when collecting a
measurement.

```bash
./build/evrf_demo
```

The default is the main construction, which uses blinded key commitments
$K_i = g_1^{k_i} g_2^{\rho_i}$. Pass `--unblinded` to run the optimized variant
(see [Optimized variant](#optimized-variant-unblinded-keys)) instead:

```bash
./build/evrf_demo --unblinded
```

The expensive shared `BatchEVRF` setup can optionally be cached.  Saving a
cache computes setup normally and writes it after successful construction;
loading skips that computation and checks that the discriminant, protocol
parameters, generators, secret key, exponent bounds, `TABLE_W`, and cache
format all match.

```bash
./build/evrf_demo --save-setup results/evrf_setup.cache
./build/evrf_demo --load-setup results/evrf_setup.cache
```

The default invocation does not read or write a cache.  The cache contains
setup material only; fresh inputs and proofs are still generated on every run.
A main-construction (blinded-key) cache also stores the key-blinding
exponents and uses its own format, so main-construction and optimized-variant
caches are not interchangeable; pass `--unblinded` together with
`--save-setup`/`--load-setup` to use an optimized-variant cache.

### Run Tests

Uses [Google Test](https://github.com/google/googletest), downloaded by CMake
on the first configure.

```bash
# All tests
ctest --test-dir build --output-on-failure

# One test group
./build/lwr_evrf_tests --gtest_filter="*PoLinkProof"

# End-to-end eVRF tests (optimized variant: eVRFProof; main construction: eVRFProofBlindedKey)
./build/lwr_evrf_tests --gtest_filter="*eVRFProof*"

# List test names without running them
./build/lwr_evrf_tests --gtest_list_tests
```

### Run Benchmarks

Uses [Google Benchmark](https://github.com/google/benchmark). Benchmarks run
their target repeatedly, so use a filter when measuring a single proof system.

```bash
# Run all benchmarks
./build/lwr_evrf_bench

# Run specific benchmarks
./build/lwr_evrf_bench --benchmark_filter="BM_PoLinkProve"

# Output in JSON format
./build/lwr_evrf_bench --benchmark_format=json

# Save results to file
./build/lwr_evrf_bench --benchmark_out=results.json --benchmark_out_format=json
```

### Reproduce paper experiments

The paper experiments are kept separately from the normal demo and benchmark
targets.  They are intentionally not run during configuration or build: each
script rebuilds `evrf_demo` with one narrowly scoped parameter substitution,
runs the experiment, writes raw output and CSV data under `results/`, and
restores the source files afterward.  The generated results directory is
ignored by Git.

Install the optional plotting dependency first:

```bash
python3 -m pip install matplotlib
```

Then run the experiments individually from the repository root:

```bash
python3 experiments/parallelism.py      # OMP threads 1, 2, 4, 6, 8, 10, 12; batch size 1000
python3 experiments/precomputation.py   # TABLE_W = 8, 10, 12, 13; batch size 1000
python3 experiments/batching.py         # batch sizes 1, 4, 16, 64, 256, 1024
python3 experiments/discriminant.py     # 1827/3072-bit discriminants; batch size 1000
python3 experiments/optimized.py        # optimized (unblinded-key) variant; 1827/3072-bit discriminants; batch size 1000
```

Each script leaves its `.txt` timing output, `.csv` measurements, and (when
Matplotlib is installed) `.png` plot in `results/`.  These experiments are
slow and should be run separately on the machine used for the artifact
measurements.  Where parameters are shared, the scripts reuse setup caches in
`results/`; caches are parameter-checked by `evrf_demo`.  All scripts except `optimized.py` measure the main
(blinded-key) construction.  The precomputation script always recomputes setup
and reports the fixed-base table time separately from the key-dependent setup;
its plot uses an estimated full table size in MiB.  The scripts require a
configured build directory and preserve
the repository's default values (`TABLE_W = 12`, batch size 1000, and a
3072-bit discriminant).

### Clean generated files

```bash
rm -rf build
```

## eVRF Protocol

The primary objective of the eVRF is to prove the evaluation of a pseudo-random function $F_k(x)$ mapped to an Elliptic Curve point $w_{EC}$:
$$w_{EC} = g_{EC}^{F_k(x)}$$

where the evaluation function relies on Learning With Rounding (LWR):
$$F_k(x) = \lfloor (\text{ord} \cdot \langle H(x), k \rangle) / q \rfloor \bmod \text{ord}$$

- $\text{ord}$ is the order of the Elliptic Curve group $\mathbb{G}_{ec}$ ($\approx 2^{256}$ bits).
- $H(x)$ hashes the input to a vector in $\mathbb{Z}_q^n$.
- $k \in \mathbb{Z}_q^n$ is the secret key vector ($q \approx 2^{350}$ bits, where $q$ is a multiple of $\text{ord}$).

To prove this statement in Zero-Knowledge without revealing $k$, the protocol executes in $4$ phases over an Unknown-Order Class Group ($CL$):

1. **PoHP (Vector Proof of Exponentiation)**
   The verification key consists of blinded commitments $K_i = g_1^{k_i} g_2^{\rho_i}$ with $\rho_i \in [0, 2^{256})$ (`KEY_BLIND_BITS`). The prover binds the inner product $s = \text{ord} \cdot \langle H(x), k \rangle$ into the class group commitment $C = \prod_i K_i^{\text{ord} \cdot h_i} = g_1^s g_2^{\rho_C}$ with $\rho_C = \text{ord} \cdot \langle H(x), \rho \rangle$. A `PoEVec` proof guarantees $C$ was formed correctly from the verification key; the prover's common-base response is $g_1^{\sum_i k_i q_i} g_2^{\sum_i \rho_i q_i}$.

2. **Four-Square Range Proof Decomposition**
   To compute the VRF output $d = \lfloor s/q \rfloor$, the prover isolates the remainder $r = s \bmod q$. To prove $r \in [0, q-1]$ strictly in Zero-Knowledge without bit-decomposition circuits, the prover invokes the native `go-lfs` multi-precision library to securely decompose $r(q-1-r)$ into four integers representing perfect squares:
   $$a_1^2 + a_2^2 + a_3^2 + a_4^2 = r(q-1-r)$$

3. **ZKQuad2 (Quadratic Relations)**
   The prover binds $(s, \rho_C)$, the squares $(a_1, a_2, a_3, a_4)$, and the blinded quotient pair $(d,\rho)$ into commitments with arities $(2,4,2,1)$. The rounding relation leaves every coefficient involving $\rho_C$ or $\rho$ at zero; linear terms use a fixed $g_1^1$ dummy commitment:
   $$a_1^2 + a_2^2 + a_3^2 + a_4^2 + s^2 - 2q \cdot s \cdot d + q^2 \cdot d^2 + q(q-1) \cdot d - (q-1) \cdot s = 0$$

4. **PoLink (Cross-Group Proof of Equivalence)**
   Finally, the prover executes a Fiat-Shamir equivalent `PoLink` bridging the first coordinate of the blinded Class Group commitment $X_2 = g_1^d g_2^\rho$ and the Elliptic Curve output $w_{EC} = g_{EC}^{d \bmod p}$, mathematically guaranteeing the linked exponent and the protocol output are valid.

### Optimized variant (unblinded keys)

The optimized variant (`eVRFParams::blinded_key = false`, `--unblinded`)
publishes the key directly in the exponent, $K_i = g_1^{k_i}$. Its security
additionally relies on a key-relation hardness assumption, since the
verification key determines $k$ information-theoretically.

- **Key generation** samples only $k$ and publishes $K_i = g_1^{k_i}$.
- **PoHP**: $C = g_1^s$, and the prover's common-base response is the single
  exponentiation $g_1^{\sum_i k_i q_i}$.
- **ZKQuad2**: the first commitment $X_0 = C$ has arity 1 with witness $(s)$,
  giving arities $(1,4,2,1)$.

PoLink and the verifier's length-$n$ MSM are unchanged. The prover saves four
fixed-base exponentiations on $g_2$, and the proof shrinks by one 256-bit
residue.


## Project Structure

```
├── main.cpp                  # Main eVRF entry point
├── src/
│   ├── ops.hpp / ops.inl     # Low-level operations (nupow, MSM)
│   ├── proofs.hpp / proofs.inl   # Proof systems (PoE, PoEVec, ZKPoKRep, ZKQuad, PoLink, SchnorrEC)
│   └── evrf.hpp / evrf.inl   # eVRF construction
├── test/
│   ├── test_fixtures.hpp     # Shared GTest fixture (class group setup)
│   ├── test_ops.cpp          # Operation tests
│   ├── test_proofs.cpp       # Proof system tests
│   └── test_all.cpp          # Unity build entry
├── bench/
│   ├── bench_fixtures.hpp    # Shared benchmark helpers
│   ├── bench_ops.cpp         # Operation benchmarks
│   ├── bench_proofs.cpp      # Proof system benchmarks
│   └── bench_all.cpp         # Unity build entry
└── external/
    ├── bicycl/               # BICYCL library (git submodule)
    └── go-lfs/               # Go LFS wrapper
```

## Proof Systems

| Proof | Description |
|-------|-------------|
| **PoE** | Proof of Exponentiation: proves $w = g^x$ for public $x$. Verifier checks $w = Q^l \cdot g^r$ |
| **PoEVec** | Vector PoE: proves $w = \prod_i g_i^{x_i}$ where $g_i = g^{k_i}$. Prover computes $Q = g^{\sum_i k_i q_i}$ (single exp). With key blinding, $g_i = g^{k_i} h^{\rho_i}$ and $Q = g^{\sum_i k_i q_i} h^{\sum_i \rho_i q_i}$. Verifier checks $w = Q^l \cdot \prod_i g_i^{r_i}$ |
| **ZKPoKRep** | ZK proof of knowledge of $x$ such that $w = g^x$ |
| **ZKQuad** | ZK proof that $w = \prod_i g_i^{x_i}$ and $\sum_{i,j} a_{ij} x_i x_j = 0$ |
| **ZKQuad2** | ZK proof over $m$ commitments $X_t = \prod_j g_j^{x_{t,j}}$ with cross-commitment quadratic constraints $\sum a^{t,t'}_{j,j'} x_{t,j} x_{t',j'} = 0$ |
| **PoLink** | Proves $X_{\text{uo}} = g_1^x g_2^z$ and $X_{\text{EC}} = g_{\text{EC}}^{x \bmod p}$, linking the first commitment coordinate |
| **SchnorrEC** | Schnorr proof of knowledge of $x$ such that $w = g^x$ on an elliptic curve |
