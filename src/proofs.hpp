#ifndef PROOFS_HPP
#define PROOFS_HPP

#include "bicycl.hpp"
#include "ops.hpp"
#include <tuple>
#include <vector>

namespace BICYCL
{
// w = u^x and x is public
// If u is not set, w = g^x
// PoE
class PoEProof
{
  protected:
    ClassGroup C;
    QFI gen;

    Mpz x;
    QFI u, w, Q;

    QFI *tab1, *tab2;  // for nupow with precomputation
    size_t max_bitlen; // for nupow with precomputation

  public:
    PoEProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen);
    void prove(const Mpz &x, const QFI &w);
    void prove(const Mpz &x, const QFI &u, const QFI &w);
    bool verify();
};

struct PoEVecSetup {
    std::vector<QFI> gen_list;
    Mpz r_delegation;
    std::vector<QFI> G_hat;
};

class PoEVecProof
{
  protected:
    ClassGroup C;
    QFI gen;
    std::shared_ptr<PoEVecSetup> setup; // g_i = g^{k_i}, r, G_hat

    std::vector<Mpz> k; // k_i
    std::vector<Mpz> x; // x_i
    QFI u, w, Q;

    QFI *tab1, *tab2;  // for nupow with precomputation
    size_t max_bitlen; // for nupow with precomputation

    // Optional key blinding: g_i = gen^{k_i} * blind_gen^{rho_i} (rho empty if unblinded)
    QFI blind_gen;
    std::vector<Mpz> rho;
    QFI *blind_tab1 = nullptr, *blind_tab2 = nullptr;
    size_t blind_max_bitlen = 0;

    // MSM Delegation state
    MSMHint msm_hint;

  public:
    PoEVecProof(const ClassGroup &C, const QFI &gen, const std::vector<Mpz> &k, const size_t max_bitlen,
                QFI *precomp_tab1 = nullptr, QFI *precomp_tab2 = nullptr);
    // Constructor with pre-computed setup
    PoEVecProof(const ClassGroup &C, const QFI &gen, const std::vector<Mpz> &k,
                std::shared_ptr<PoEVecSetup> precomp_setup, const size_t max_bitlen, QFI *precomp_tab1,
                QFI *precomp_tab2);
    // Use blinded bases g_i = gen^{k_i} * blind_gen^{rho_i}; the setup must already hold them.
    void set_key_blinding(const QFI &blind_gen, const std::vector<Mpz> &rho, size_t blind_max_bitlen,
                          QFI *blind_tab1, QFI *blind_tab2);
    void prove(const std::vector<Mpz> &x, const QFI &u, const QFI &w);
    // Optimized path for callers that already know sum_i k_i*x_i.
    void prove(const std::vector<Mpz> &x, const QFI &u, const QFI &w, const Mpz &sum_kx);
    bool verify();

    // Batch verify: given multiple PoEVecProof instances with the same gen_list,
    // reduce N MSMs to a single MSM via random linear combination.
    static bool batch_verify(RandGen &randgen, std::vector<PoEVecProof *> &proofs);
};

// w = g^x and proof is ZK
// ZKPoKRep
class ZKPoKRePProof
{
  protected:
    ClassGroup C;
    QFI gen;
    Mpz x, k, r;
    QFI w, A, Q;

    QFI *tab1, *tab2;  // for nupow with precomputation
    size_t max_bitlen; // for nupow with precomputation

  public:
    ZKPoKRePProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen);
    void prove(RandGen &randgen, const Mpz &x, const QFI &w);
    bool verify();
};

// w = g1^x1 * g2^x2 * ... and sum_{i,j} a_i x_i x_j = 0 and proof is ZK
// ZKQuad
class ZKQuadProof
{
  protected:
    ClassGroup C;
    std::vector<QFI> gen;
    std::vector<Mpz> x, k, r;
    std::vector<std::tuple<size_t, size_t, Mpz>> a;
    QFI w, A, Y, B, Q, Qy;

    std::vector<QFI *> tab1, tab2;  // for nupow with precomputation
    std::vector<size_t> max_bitlen; // for nupow with precomputation

  public:
    ZKQuadProof(const ClassGroup &C, const std::vector<QFI> &gen, const std::vector<size_t> &max_bitlen);
    void prove(RandGen &randgen, const std::vector<Mpz> &x, const QFI &w,
               const std::vector<std::tuple<size_t, size_t, Mpz>> &a);
    bool verify();
};

// X_t = prod_j g_j^{x_{t,j}} for t in [m] and sum a^{t,t'}_{j,j'} x_{t,j} x_{t',j'} = 0
// ZKQuad2: degree-2 equations over multiple commitments
class ZKQuad2Proof
{
  protected:
    ClassGroup C;
    std::vector<QFI> gen;   // g_1, ..., g_{N+1} (N = max_t n_t)
    size_t m;               // number of commitments
    std::vector<size_t> nt; // n_t for each commitment t

    std::vector<std::vector<Mpz>> x;                                // x[t][j] witness values
    std::vector<std::vector<Mpz>> k;                                // k[t][j] random values
    std::vector<std::tuple<size_t, size_t, size_t, size_t, Mpz>> a; // (t, t', j, j', a_val)

    std::vector<QFI> Xcomm;          // X_t commitments
    std::vector<QFI> Acomm;          // A_t
    QFI Y, Bcomm;                    // Y and B
    std::vector<QFI> Qcomm;          // Q_t
    QFI Qy;                          // Q_Y
    std::vector<std::vector<Mpz>> r; // r[t][j]
    Mpz r_last;                      // r_{N+1}

    std::vector<QFI *> tab1, tab2;  // for nupow with precomputation
    std::vector<size_t> max_bitlen; // per generator

  public:
    ZKQuad2Proof(const ClassGroup &C, const std::vector<QFI> &gen, const std::vector<size_t> &max_bitlen,
                 const std::vector<size_t> &nt, const std::vector<QFI *> &precomp_tab1 = {},
                 const std::vector<QFI *> &precomp_tab2 = {});
    void prove(RandGen &randgen, const std::vector<std::vector<Mpz>> &x, const std::vector<QFI> &X,
               const std::vector<std::tuple<size_t, size_t, size_t, size_t, Mpz>> &a);
    bool verify();

    // Batch verify: given multiple ZKQuad2Proof instances with the same generators,
    // reduce N verifications to combined checks via 80-bit random linear combination.
    static bool batch_verify(RandGen &randgen, std::vector<ZKQuad2Proof *> &proofs);
};

// X_uo = g_1^x * g_2^z and X_ec = g_ec^(x mod ord) for GUO and EC; proof is ZK.
// PoLink links the first coordinate of a two-base unknown-order commitment.
class PoLinkProof
{
  protected:
    ClassGroup C;
    QFI g1, g2;

    Mpz x, z, k1, k2, r1, r2;
    QFI Xuo, Auo, Quo;
    ECPoint wec, Aec;

    std::vector<QFI *> tab1, tab2;  // g_1, g_2 precomputation tables
    std::vector<size_t> max_bitlen; // per base

  public:
    PoLinkProof(const ClassGroup &C, const QFI &g1, const QFI &g2, const ECGroup &EC,
                const std::vector<size_t> &max_bitlen, const std::vector<QFI *> &precomp_tab1 = {},
                const std::vector<QFI *> &precomp_tab2 = {});
    void prove(RandGen &randgen, const Mpz &x, const Mpz &z, const QFI &Xuo, const ECGroup &EC,
               const ECPoint &wec);
    bool verify(const ECGroup &EC);

    // Batch verify: given multiple PoLinkProof instances with the same two GUO bases,
    // reduce N GUO checks to one combined check via 80-bit random linear combination.
    // EC checks remain per-instance (cheap).
    static bool batch_verify(RandGen &randgen, std::vector<PoLinkProof *> &proofs, const ECGroup &EC);
};

// wec = gec^x for EC and proof is ZK
// SchnorrEC
class SchnorrECProof
{
  protected:
    Mpz x, k, r;
    ECPoint wec, Aec;

  public:
    SchnorrECProof(const ECGroup &EC);
    void prove(RandGen &randgen, const Mpz &x, const ECGroup &EC, const ECPoint &wec);
    bool verify(const ECGroup &EC);
};
} // namespace BICYCL

#include "proofs.inl"

#endif // PROOFS_HPP
