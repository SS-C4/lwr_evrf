#ifndef EVRF_HPP
#define EVRF_HPP

#include <chrono>
#include <optional>

#include "bicycl.hpp"
#include "external/go-lfs/lfs_wrapper.h"
#include "proofs.hpp"
#include <memory>
#include <sstream>
#include <string>

namespace BICYCL
{
// Parameter class for eVRF configuration
struct eVRFParams
{
    size_t n;          // Vector dimension
    Mpz p;             // EC group order / LWR output modulus
    Mpz q;             // Key modulus / rounding modulus (k in Z_q, q multiple of p)
    size_t stat_sec_bits; // Statistical security parameter for RLC checks
    bool blinded_key;     // true (main construction): K_i = g_1^{k_i} g_2^{rho_i};
                          // false (optimized variant, needs key-relation hardness): K_i = g_1^{k_i}

    eVRFParams(size_t n, const Mpz &p, const Mpz &q, size_t stat_sec_bits = STAT_SEC_BITS, bool blinded_key = true)
        : n(n), p(p), q(q), stat_sec_bits(stat_sec_bits), blinded_key(blinded_key)
    {
    }
};

// Bit length of the key-blinding exponents rho_i (2*lambda for lambda = 128).
inline size_t KEY_BLIND_BITS = 256;

// Per-generator exponent widths for the fixed-base tables used by eVRF:
// g_1, ..., g_4, followed by the auxiliary quadratic-relation generator.
std::vector<size_t> evrf_exponent_bit_bounds(const eVRFParams &params, const ClassGroup &C);

// Verification key K_i = g_1^{k_i}, or K_i = g_1^{k_i} g_2^{rho_i} when rho is nonempty.
std::vector<QFI> evrf_key_commitments(const ClassGroup &C, const std::vector<QFI> &quad_gen,
                                      const std::vector<Mpz> &k, const std::vector<Mpz> &rho,
                                      const std::vector<size_t> &max_bitlen, const std::vector<QFI *> &tab1,
                                      const std::vector<QFI *> &tab2);

// eVRF: proves Y_ec = g_ec^{F_k(x)} where
//   F_k(x) = floor(ord * <H(x), k> / q) mod ord
//   ord = EC group order, H(x) hash to Z_q^n, k in Z_q^n
//
// Protocol (main construction, params.blinded_key = true):
//   0. Key: K_i = g_1^{k_i} g_2^{rho_i} with rho_i < 2^KEY_BLIND_BITS
//   1. PoHP (PoEVec): prove C = g_1^s g_2^{rho_C}, s = ord * <H(x), k>, rho_C = ord * <H(x), rho>
//   2. Four-square decomposition: a_1^2+a_2^2+a_3^2+a_4^2 = r*(q-1-r)
//      where r = s mod q
//   3. ZKQuad2: prove the quadratic relation over commitments
//      X_0 = C (arity 2, witness (s, rho_C)), X_1 = prod g_j^{a_j}, X_2 = g_1^d g_2^rho, X_3 = g_1^1 (dummy)
//   4. PoLink: link the first coordinate d of X_2 to Y_ec = g_ec^d
//
// Optimized variant (params.blinded_key = false; additionally assumes key-relation hardness):
// the key is K_i = g_1^{k_i}, so C = g_1^s and X_0 has arity 1 with witness (s).
class eVRF
{
  protected:
    eVRFParams params;
    ClassGroup Cl;
    QFI gc;                    // g_1 (main CL generator)
    std::vector<QFI> quad_gen; // [g_1, g_2, g_3, g_4, g_constraint]

    ECPoint wec;         // Y_ec
    std::vector<Mpz> hx; // H(x) hash values
    std::vector<Mpz> k;  // secret key
    std::vector<Mpz> rho; // key-blinding exponents (blinded-key variant only, otherwise empty)

    // Precomputed tables for all generators (gc and quad_gen)
    size_t gc_max_bitlen;
    std::vector<size_t> quad_max_bitlen;
    std::vector<QFI *> quad_tab1;
    std::vector<QFI *> quad_tab2;
    bool owns_tables_; // whether this instance owns (and should free) the tables

    // Intermediate values
    Mpz ip_scaled;            // ord * <H(x), k>
    Mpz d_val;                // floor(ip_scaled / q)
    Mpz r_val;                // ip_scaled mod q
    Mpz rho_val;              // statistical-ZK mask for the quotient commitment
    Mpz rho_c_val;            // ord * <H(x), rho> (blinded-key variant only)
    std::vector<Mpz> four_sq; // [a_1, a_2, a_3, a_4]

    // Commitments
    QFI Ccomm; // C = g_1^{ip_scaled}, times g_2^{rho_c_val} in the blinded-key variant

    // Sub-proofs
    std::optional<PoEVecProof> poevec_proof; // Step 1
    std::optional<ZKQuad2Proof> quad2_proof; // Step 3
    std::optional<PoLinkProof> link_proof;   // Step 4

    // Protected constructor: borrows pre-existing tables and gen_list (does not own them)
    eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
         const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<Mpz> &rho,
         const std::vector<size_t> &max_bitlen, std::vector<QFI *> &shared_tab1, std::vector<QFI *> &shared_tab2,
         std::shared_ptr<PoEVecSetup> shared_setup);

  public:
    // quad_gen: [g_1, g_2, g_3, g_4, g_constraint] (5 generators for ZKQuad2)
    // k: secret key vector; rho: key-blinding exponents (required iff params.blinded_key)
    eVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
         const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<size_t> &max_bitlen,
         const std::vector<Mpz> &rho = {});
    ~eVRF();

    // hx: H(x) hash values, wec: Y_ec = g_ec^{F_k(x)}
    void prove(RandGen &randgen, const std::vector<Mpz> &hx, const ECGroup &EC, const ECPoint &wec);
    bool verify(const ECGroup &EC);

    friend class BatchEVRF;
};

// BatchEVRF: batch prove/verify with shared key setup
// Allocates tables once, creates N eVRF instances that share them.
class BatchEVRF
{
  protected:
    // Shared precomputed tables (owned by this struct)
    std::vector<QFI *> shared_tab1;
    std::vector<QFI *> shared_tab2;
    size_t num_generators; // number of generators (for cleanup)

    // Shared setup for PoEVec (gen_list, delegation, etc)
    std::shared_ptr<PoEVecSetup> shared_setup;

    // Per-instance eVRF objects
    std::vector<std::unique_ptr<eVRF>> instances;

    // Cached setup parameters for creating instances
    eVRFParams params;
    ClassGroup Cl;
    QFI gc;
    std::vector<QFI> quad_gen;
    std::vector<Mpz> k;
    std::vector<Mpz> rho;
    std::vector<size_t> max_bitlen;

    void save_setup_file(const std::string &path) const;
    void load_setup_file(const std::string &path);

  public:
    // Wall-clock time of the fixed-base table precomputation alone (0 if the setup was loaded).
    double table_setup_seconds = 0.0;

    // rho: key-blinding exponents (required iff params.blinded_key)
    BatchEVRF(const eVRFParams &params, const ECGroup &EC, const ClassGroup &C, const QFI &gc,
              const std::vector<QFI> &quad_gen, const std::vector<Mpz> &k, const std::vector<size_t> &max_bitlen,
              size_t batch_size, const std::string &setup_file = {}, bool load_setup = false,
              const std::vector<Mpz> &rho = {});
    ~BatchEVRF();

    void prove(RandGen &randgen, const std::vector<std::vector<Mpz>> &hx_vec, const ECGroup &EC,
               const std::vector<ECPoint> &wec_vec);
    std::vector<bool> verify(RandGen &randgen, const ECGroup &EC);
};

// Utility: decompose m into four squares m = a1^2 + a2^2 + a3^2 + a4^2
std::vector<Mpz> four_square_decompose(RandGen &randgen, const Mpz &m);

} // namespace BICYCL

#include "evrf.inl"

#endif // EVRF_HPP
