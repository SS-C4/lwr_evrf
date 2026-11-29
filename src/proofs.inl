#include "proofs.hpp"
#include <iostream>
#include <omp.h>

namespace BICYCL
{
// HashAlgo specialization for std::vector<Mpz> (needed by PoEVecProof)
template <> inline void HashAlgo::hash(const std::vector<Mpz> &m)
{
    for (const Mpz &v : m)
        hash(v);
}

// HashToPrime
template <typename... Args> inline Mpz hash_to_prime(Args &...args)
{
    BICYCL::HashAlgo hash(NID_sha3_256);
    BICYCL::HashAlgo::Digest digest = hash(args...);

    Mpz p(digest);
    p.nextprime();
    return p;
}

// Hash
template <typename... Args> inline Mpz hash(Args &...args)
{
    BICYCL::HashAlgo hash(NID_sha3_256);
    BICYCL::HashAlgo::Digest digest = hash(args...);

    return Mpz(digest);
}

// ZKbound
inline Mpz zk_bound(const ClassGroup &C)
{
    Mpz b = C.class_number_bound();
    Mpz::mulby2k(b, b, 256);
    return b;
}

inline const std::vector<unsigned char> &zkquad2_v2_domain()
{
    static const std::vector<unsigned char> domain{'Z', 'K', 'Q', 'u', 'a', 'd', '2', '-', 'v', '2'};
    return domain;
}

inline Mpz zkquad2_prime_challenge(const std::vector<QFI> &Acomm, const std::vector<QFI> &Xcomm, const QFI &Y,
                                    const QFI &Bcomm, const std::vector<size_t> &nt)
{
    std::vector<Mpz> shape;
    shape.reserve(nt.size() + 1);
    shape.emplace_back(static_cast<unsigned long>(nt.size()));
    for (size_t arity : nt)
        shape.emplace_back(static_cast<unsigned long>(arity));
    const auto &domain = zkquad2_v2_domain();
    return hash_to_prime(domain, shape, Acomm, Xcomm, Y, Bcomm);
}

inline Mpz zkquad2_challenge(const Mpz &l)
{
    const auto &domain = zkquad2_v2_domain();
    return hash(domain, l);
}

inline const std::vector<unsigned char> &polink_v2_domain()
{
    static const std::vector<unsigned char> domain{'P', 'o', 'L', 'i', 'n', 'k', '-', 'v', '2'};
    return domain;
}

inline Mpz polink_prime_challenge(const QFI &Auo, const ECPoint &Aec, const QFI &Xuo, const ECPoint &wec,
                                  const ECGroup &EC)
{
    ECPointGroupCRefPair Aec_for_hash(Aec, EC);
    ECPointGroupCRefPair wec_for_hash(wec, EC);
    const auto &domain = polink_v2_domain();
    return hash_to_prime(domain, Auo, Aec_for_hash, Xuo, wec_for_hash);
}

inline Mpz polink_challenge(const Mpz &l, const Mpz &p)
{
    const auto &domain = polink_v2_domain();
    Mpz c = hash(domain, l);
    Mpz::mod(c, c, p);
    return c;
}

// PoE
inline PoEProof::PoEProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen)
    : C(C), gen(gen), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();

    // Precompute for nupow
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    this->tab1 = new BICYCL::QFI[tab_size];
    this->tab2 = new BICYCL::QFI[tab_size];

    BICYCL::nupow_precomp(this->C, this->tab1, this->tab2, gen, max_bitlen);
}

inline void PoEProof::prove(const Mpz &x, const QFI &w)
{
    this->x = x;
    this->w = w;

    Mpz l = hash_to_prime(x, w);

    Mpz q, r;
    Mpz::fdiv_qr(q, r, x, l);
    BICYCL::nupow_fast(C, Q, gen, q, max_bitlen, BICYCL::TABLE_W, tab1, tab2);
}

inline void PoEProof::prove(const Mpz &x, const QFI &u, const QFI &w)
{
    this->x = x;
    this->u = u;
    this->w = w;

    Mpz l = hash_to_prime(x, u, w);

    Mpz q, r;
    Mpz::fdiv_qr(q, r, x, l);
    C.nupow(Q, u, q);
}

inline bool PoEProof::verify()
{
    QFI lhs, rhs;
    if (u == QFI())
    {
        Mpz l = hash_to_prime(x, w);

        Mpz r;
        Mpz::mod(r, x, l);

        QFI Ql, gr;
#pragma omp parallel sections if (VERIFIER_PARALLEL && !omp_in_parallel())
        {
#pragma omp section
            { C.nupow(Ql, Q, l); }
#pragma omp section
            { nupow_fast(C, gr, gen, r, max_bitlen, BICYCL::TABLE_W, tab1, tab2, true); }
        }

        lhs = w;
        C.nucomp(rhs, Ql, gr);
    }

    else
    {
        Mpz l = hash_to_prime(x, u, w);

        Mpz r;
        Mpz::mod(r, x, l);

        QFI Ql, ur;
#pragma omp parallel sections if (VERIFIER_PARALLEL && !omp_in_parallel())
        {
#pragma omp section
            { C.nupow(Ql, Q, l); }
#pragma omp section
            { C.nupow(ur, u, r); }
        }

        lhs = w;
        C.nucomp(rhs, Ql, ur);
    }

    return lhs == rhs;
}

// PoEVec
inline PoEVecProof::PoEVecProof(const ClassGroup &C, const QFI &gen, const std::vector<Mpz> &k, const size_t max_bitlen,
                                QFI *precomp_tab1, QFI *precomp_tab2)
    : C(C), gen(gen), k(k), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();

    // Precompute for nupow on the single generator
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    if (precomp_tab1 != nullptr && precomp_tab2 != nullptr)
    {
        this->tab1 = precomp_tab1;
        this->tab2 = precomp_tab2;
    }
    else
    {
        this->tab1 = new BICYCL::QFI[tab_size];
        this->tab2 = new BICYCL::QFI[tab_size];
        BICYCL::nupow_precomp(this->C, this->tab1, this->tab2, gen, max_bitlen);
    }

    setup = std::make_shared<PoEVecSetup>();

    // Precompute g_i = g^{k_i}
    setup->gen_list.resize(k.size());
    for (size_t i = 0; i < k.size(); ++i)
    {
        BICYCL::nupow_fast(C, setup->gen_list[i], gen, k[i], max_bitlen, BICYCL::TABLE_W, tab1, tab2);
    }

    size_t padded_size = (k.size() + BICYCL::MSM_C - 1) / BICYCL::MSM_C * BICYCL::MSM_C;
    setup->gen_list.resize(padded_size, C.one());

    // Precompute MSM delegation folded bases
    RandGen randgen;
    msm_delegation_precomp(C, randgen, setup->gen_list, setup->G_hat, setup->r_delegation);
}

// PoEVec constructor with pre-computed setup
inline PoEVecProof::PoEVecProof(const ClassGroup &C, const QFI &gen, const std::vector<Mpz> &k,
                                std::shared_ptr<PoEVecSetup> precomp_setup, const size_t max_bitlen, QFI *precomp_tab1,
                                QFI *precomp_tab2)
    : C(C), gen(gen), setup(precomp_setup), k(k), max_bitlen(max_bitlen), tab1(precomp_tab1), tab2(precomp_tab2)
{
}

inline void PoEVecProof::set_key_blinding(const QFI &blind_gen, const std::vector<Mpz> &rho,
                                          size_t blind_max_bitlen, QFI *blind_tab1, QFI *blind_tab2)
{
    if (rho.size() != k.size())
        throw std::invalid_argument("PoEVecProof::set_key_blinding: rho has the wrong dimension");
    this->blind_gen = blind_gen;
    this->rho = rho;
    this->blind_max_bitlen = blind_max_bitlen;
    this->blind_tab1 = blind_tab1;
    this->blind_tab2 = blind_tab2;
}

inline void PoEVecProof::prove(const std::vector<Mpz> &x, const QFI &u, const QFI &w)
{
    if (x.size() != k.size())
        throw std::invalid_argument("PoEVecProof::prove: exponent vector has the wrong dimension");

    Mpz sum_kx(0ul);
    for (size_t i = 0; i < x.size(); ++i)
        Mpz::addmul(sum_kx, k[i], x[i]);

    prove(x, u, w, sum_kx);
}

inline void PoEVecProof::prove(const std::vector<Mpz> &x, const QFI &u, const QFI &w, const Mpz &sum_kx)
{
    if (x.size() != k.size())
        throw std::invalid_argument("PoEVecProof::prove: exponent vector has the wrong dimension");

    this->x = x;
    this->u = u;
    this->w = w;

    Mpz l = hash_to_prime(x, u, w);

    // For x_i = q_i*l + r_i,
    //   sum_i k_i*q_i = (sum_i k_i*x_i - sum_i k_i*r_i) / l.
    Mpz sum_kr(0ul);
    std::vector<Mpz> exponents;
    const bool needs_delegation_hint = setup && setup->r_delegation != BICYCL::Mpz(0ul);
    if (needs_delegation_hint)
        exponents.reserve(setup->gen_list.size());

    for (size_t i = 0; i < x.size(); ++i)
    {
        Mpz r_i;
        Mpz::mod(r_i, x[i], l);
        Mpz::addmul(sum_kr, k[i], r_i);
        if (needs_delegation_hint)
            exponents.push_back(r_i);
    }

    Mpz quotient_numerator;
    Mpz::sub(quotient_numerator, sum_kx, sum_kr);
    Mpz sum_kq, division_remainder;
    Mpz::fdiv_qr(sum_kq, division_remainder, quotient_numerator, l);
    if (!division_remainder.is_zero())
        throw std::invalid_argument("PoEVecProof::prove: supplied exponent sum is inconsistent with x and k");

    // Q = g^{sum_i k_i * q_i}
    BICYCL::nupow_fast(C, Q, gen, sum_kq, max_bitlen, BICYCL::TABLE_W, tab1, tab2);

    if (!rho.empty())
    {
        // Blinded bases: Q = prod_i g_i^{q_i} = gen^{sum_i k_i*q_i} * blind_gen^{sum_i rho_i*q_i}
        Mpz sum_rhoq(0ul);
        for (size_t i = 0; i < x.size(); ++i)
        {
            Mpz q_i, r_i;
            Mpz::fdiv_qr(q_i, r_i, x[i], l);
            Mpz::addmul(sum_rhoq, rho[i], q_i);
        }
        QFI blind_part;
        BICYCL::nupow_fast(C, blind_part, blind_gen, sum_rhoq, blind_max_bitlen, BICYCL::TABLE_W, blind_tab1,
                           blind_tab2);
        C.nucomp(Q, Q, blind_part);
    }

    if (needs_delegation_hint)
    {
        if (!rho.empty() && BICYCL::MSM_C > 1)
            throw std::invalid_argument("PoEVecProof::prove: MSM delegation hints do not support key blinding");
        size_t padded_size = setup->gen_list.size();
        exponents.resize(padded_size, BICYCL::Mpz(0ul));

        std::vector<Mpz> k_padded = k;
        k_padded.resize(padded_size, BICYCL::Mpz(0ul));

        size_t chunk_size = padded_size / BICYCL::MSM_C;
        msm_delegation_prove(C, gen, exponents, k_padded, chunk_size, msm_hint, max_bitlen, tab1, tab2);
    }
}

inline bool PoEVecProof::verify()
{
    Mpz l = hash_to_prime(x, u, w);

    // MSM: prod_i gen_list[i]^{r_i}  (same bases for all instances with same key)
    std::vector<QFI> bases;
    bases.reserve(x.size());
    bases.insert(bases.end(), setup->gen_list.begin(), setup->gen_list.end());

    std::vector<Mpz> exponents;
    exponents.reserve(x.size());
    for (size_t i = 0; i < x.size(); ++i)
    {
        Mpz r_i;
        Mpz::mod(r_i, x[i], l);
        exponents.push_back(r_i);
    }

    if (setup && setup->r_delegation != BICYCL::Mpz(0ul))
    {
        size_t padded_size = setup->gen_list.size();
        exponents.resize(padded_size, BICYCL::Mpz(0ul));

        QFI Ql;
        C.nupow(Ql, Q, l);
        
        QFI msm_result_scaled;
        msm_delegation_verify(C, setup->G_hat, exponents, setup->r_delegation, msm_hint, msm_result_scaled);

        // Check w^{r^{c-1}} == (Q^l)^{r^{c-1}} * msm_result_scaled
        Mpz r_power_c(1ul);
        for (size_t j = 0; j < BICYCL::MSM_C - 1; ++j) {
            Mpz::mul(r_power_c, r_power_c, setup->r_delegation);
        }

        QFI w_pow, Ql_pow;
#pragma omp parallel sections if (VERIFIER_PARALLEL && !omp_in_parallel())
        {
#pragma omp section
            { C.nupow(w_pow, w, r_power_c); }
#pragma omp section
            { C.nupow(Ql_pow, Ql, r_power_c); }
        }

        QFI rhs;
        C.nucomp(rhs, Ql_pow, msm_result_scaled);

        return w_pow == rhs;
    }
    else
    {
        QFI Ql;
        C.nupow(Ql, Q, l);

        QFI msm_result;
        BICYCL::nupow_parallel(C, msm_result, bases, exponents, 7);

        // rhs = Q^l * MSM
        QFI rhs;
        C.nucomp(rhs, Ql, msm_result);

        return w == rhs;
    }
}

// Batch verify: reduce N independent PoEVecProof MSMs into a single MSM.
// All proofs must share the same gen_list (same keys).
// Security: 128-bit random challenges ensure soundness of the batch check.
//
// Single verify checks: w_i == Q_i^{l_i} * prod_j gen_list[j]^{r_{i,j}}
//
// Batch check: sample α_i, verify:
//   prod_i (w_i * (Q_i^{l_i})^{-1})^{α_i} == prod_j gen_list[j]^{sum_i α_i * r_{i,j}}
//
// LHS: N exponentiations (cheap, single-base)
// RHS: 1 MSM over gen_list with combined exponents
inline bool PoEVecProof::batch_verify(RandGen &randgen, std::vector<PoEVecProof *> &proofs)
{
    if (proofs.empty())
        return true;

    size_t N = proofs.size();
    if (!proofs[0]->setup)
        return false;
    size_t n = proofs[0]->setup->gen_list.size(); // dimension (same for all)
    const ClassGroup &C = proofs[0]->C;

    // Sample random challenges (statistical security)
    Mpz bound(1ul);
    Mpz::mulby2k(bound, bound, STAT_SEC_BITS);
    std::vector<Mpz> alpha(N);
    for (size_t i = 0; i < N; ++i)
        alpha[i] = randgen.random_mpz(bound);

    // For each instance: compute l_i, r_{i,j}, Q_i^{l_i}
    // LHS: prod_i (w_i * (Q_i^{l_i})^{-1})^{alpha_i}
    QFI lhs = C.one();
    // RHS exponents: sum_i alpha_i * r_{i,j} for each j
    std::vector<Mpz> combined_exp(n, Mpz(0ul));

    // Phase 1: Parallel per-instance computation
    std::vector<Mpz> l_vec(N);
    std::vector<QFI> terms(N);
    std::vector<std::vector<Mpz>> r_vecs(N);

    for (size_t i = 0; i < N; ++i)
    {
        l_vec[i] = hash_to_prime(proofs[i]->x, proofs[i]->u, proofs[i]->w);
        r_vecs[i].resize(proofs[i]->x.size());
        for (size_t j = 0; j < proofs[i]->x.size(); ++j)
            Mpz::mod(r_vecs[i][j], proofs[i]->x[j], l_vec[i]);
    }

#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
    for (size_t i = 0; i < N; ++i)
    {
        PoEVecProof &pf = *proofs[i];

        // Compute Q_i^{l_i}
        QFI Ql;
        C.nupow(Ql, pf.Q, l_vec[i]);

        // w_i * (Q_i^{l_i})^{-1}
        QFI Ql_neg(Ql);
        Ql_neg.neg();
        QFI w_over_Ql;
        C.nucomp(w_over_Ql, pf.w, Ql_neg);

        // (w_i / Q_i^{l_i})^{alpha_i}
        C.nupow(terms[i], w_over_Ql, alpha[i]);
    }

    // Phase 2: Sequential accumulation
    for (size_t i = 0; i < N; ++i)
    {
        C.nucomp(lhs, lhs, terms[i]);

        for (size_t j = 0; j < proofs[i]->x.size(); ++j)
        {
            Mpz::addmul(combined_exp[j], alpha[i], r_vecs[i][j]);
        }
    }

    auto setup = proofs[0]->setup;
    if (setup && setup->r_delegation != BICYCL::Mpz(0ul))
    {
        // Combine cross terms
        MSMHint combined_hint;
        size_t num_cross_terms = proofs[0]->msm_hint.cross_terms.size();
        combined_hint.cross_terms.resize(num_cross_terms, C.one());

        // Parallelize cross term exponentiations per-instance
        // Each (i, m) pair produces an independent exponentiation
        size_t total_cross_ops = N * num_cross_terms;
        std::vector<QFI> cross_terms_flat(total_cross_ops);

#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t idx = 0; idx < total_cross_ops; ++idx)
        {
            size_t i = idx / num_cross_terms;
            size_t m = idx % num_cross_terms;
            C.nupow(cross_terms_flat[idx], proofs[i]->msm_hint.cross_terms[m], alpha[i]);
        }

        // Sequential accumulation of cross terms
        for (size_t idx = 0; idx < total_cross_ops; ++idx)
        {
            size_t m = idx % num_cross_terms;
            C.nucomp(combined_hint.cross_terms[m], combined_hint.cross_terms[m], cross_terms_flat[idx]);
        }

        QFI msm_result_scaled;
        msm_delegation_verify(C, setup->G_hat, combined_exp, setup->r_delegation, combined_hint, msm_result_scaled);

        // Check lhs^{r^{c-1}} == msm_result_scaled
        Mpz r_power_c(1ul);
        for (size_t j = 0; j < BICYCL::MSM_C - 1; ++j) {
            Mpz::mul(r_power_c, r_power_c, setup->r_delegation);
        }

        QFI lhs_pow;
        C.nupow(lhs_pow, lhs, r_power_c);

        return lhs_pow == msm_result_scaled;
    }
    else
    {
        // RHS: single MSM over gen_list with combined exponents
        QFI rhs;
        BICYCL::nupow_parallel(C, rhs, proofs[0]->setup->gen_list, combined_exp, 7);

        return lhs == rhs;
    }
}

// ZkPoKRep
inline ZKPoKRePProof::ZKPoKRePProof(const ClassGroup &C, const QFI &gen, const size_t max_bitlen)
    : C(C), gen(gen), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();

    // Precompute for nupow
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    this->tab1 = new BICYCL::QFI[tab_size];
    this->tab2 = new BICYCL::QFI[tab_size];

    BICYCL::nupow_precomp(this->C, this->tab1, this->tab2, gen, max_bitlen);
}

// For one element
inline void ZKPoKRePProof::prove(RandGen &randgen, const Mpz &x, const QFI &w)
{
    this->x = x;
    this->w = w;

    this->k = randgen.random_mpz(zk_bound(C));
    BICYCL::nupow_fast(C, A, gen, k, max_bitlen, BICYCL::TABLE_W, tab1, tab2);

    Mpz l = hash_to_prime(A, w);
    Mpz c = hash(l);

    Mpz q, r;
    Mpz s = k;
    Mpz::addmul(s, x, c);

    Mpz::fdiv_qr(q, r, s, l);
    BICYCL::nupow_fast(C, Q, gen, q, max_bitlen, BICYCL::TABLE_W, tab1, tab2);
    this->r = r;
}

inline bool ZKPoKRePProof::verify()
{
    Mpz l = hash_to_prime(A, w);
    Mpz c = hash(l);

    QFI lhs_wc, Ql, gr;
#pragma omp parallel sections if (VERIFIER_PARALLEL && !omp_in_parallel())
    {
#pragma omp section
        { C.nupow(lhs_wc, w, c); }
#pragma omp section
        { C.nupow(Ql, Q, l); }
#pragma omp section
        { nupow_fast(C, gr, gen, r, max_bitlen, BICYCL::TABLE_W, tab1, tab2, true); }
    }

    QFI lhs;
    C.nucomp(lhs, lhs_wc, A);

    QFI rhs;
    C.nucomp(rhs, Ql, gr);

    return lhs == rhs;
}

// ZKQuad
inline ZKQuadProof::ZKQuadProof(const ClassGroup &C, const std::vector<QFI> &gen, const std::vector<size_t> &max_bitlen)
    : C(C), gen(gen), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();
    size_t n = gen.size() - 1;
    if (n == 0)
    {
        throw std::invalid_argument("ZKQuadProof::ZKQuadProof: gen size should be at least 2");
    }
    if (max_bitlen.size() != n + 1)
    {
        throw std::invalid_argument("ZKQuadProof::ZKQuadProof: max_bitlen size should be gen.size()");
    }
    k.resize(n);
    r.resize(n + 1);

    // Precompute for nupow with provided max_bitlen for each generator
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    this->tab1.resize(n + 1);
    this->tab2.resize(n + 1);
    for (size_t i = 0; i <= n; ++i)
    {
        this->tab1[i] = new BICYCL::QFI[tab_size];
        this->tab2[i] = new BICYCL::QFI[tab_size];
        BICYCL::nupow_precomp(this->C, this->tab1[i], this->tab2[i], gen[i], max_bitlen[i]);
    }
}

inline void ZKQuadProof::prove(RandGen &randgen, const std::vector<Mpz> &x, const QFI &w,
                               const std::vector<std::tuple<size_t, size_t, Mpz>> &a)
{
    this->x = x;
    this->w = w;
    this->a = a;

    size_t n = gen.size() - 1;
    if (x.size() != n)
    {
        throw std::invalid_argument("ZKQuadProof::prove: x size should be gen.size() - 1");
    }

    // Compute A
    Mpz bound = zk_bound(C);
    A = C.one();
    for (size_t i = 0; i < n; ++i)
    {
        k[i] = randgen.random_mpz(bound);
        QFI tmp;
        BICYCL::nupow_fast(C, tmp, gen[i], k[i], max_bitlen[i], BICYCL::TABLE_W, tab1[i], tab2[i]);
        C.nucomp(A, A, tmp);
    }

    // Compute x_n = sum_{i,j} a_{i,j} (x_i k_j + x_j k_i)
    // Compute k_n = sum_{i,j} a_{i,j} k_i k_j
    Mpz x_n(0ul), k_n(0ul);
    for (auto &tuple : a)
    {
        size_t i = std::get<0>(tuple);
        size_t j = std::get<1>(tuple);
        Mpz a_ij = std::get<2>(tuple);

        Mpz term1, term2, sum_term;
        Mpz::mul(term1, x[i], k[j]);
        Mpz::mul(term2, x[j], k[i]);
        Mpz::add(sum_term, term1, term2);
        Mpz::mul(sum_term, sum_term, a_ij);
        Mpz::add(x_n, x_n, sum_term);

        Mpz term3;
        Mpz::mul(term3, k[i], k[j]);
        Mpz::mul(term3, term3, a_ij);
        Mpz::add(k_n, k_n, term3);
    }

    // Compute Y, B
    BICYCL::nupow_fast(C, Y, gen[n], x_n, max_bitlen[n], BICYCL::TABLE_W, tab1[n], tab2[n]);
    BICYCL::nupow_fast(C, B, gen[n], k_n, max_bitlen[n], BICYCL::TABLE_W, tab1[n], tab2[n]);

    // Compute l, c
    Mpz l = hash_to_prime(A, w, Y, B);
    Mpz c = hash(l);

    // Compute Q_i, r_i
    Q = C.one();
    for (size_t i = 0; i < n; ++i)
    {
        Mpz q_i, r_i;
        Mpz s = k[i];
        Mpz::addmul(s, x[i], c);

        Mpz::fdiv_qr(q_i, r_i, s, l);
        QFI Qi;
        BICYCL::nupow_fast(C, Qi, gen[i], q_i, max_bitlen[i], BICYCL::TABLE_W, tab1[i], tab2[i]);
        C.nucomp(Q, Q, Qi);
        r[i] = r_i;
    }

    // Compute Qy
    Mpz q_n, r_n;
    Mpz s_n = k_n;
    Mpz::addmul(s_n, x_n, c);
    Mpz::fdiv_qr(q_n, r_n, s_n, l);
    BICYCL::nupow_fast(C, Qy, gen[n], q_n, max_bitlen[n], BICYCL::TABLE_W, tab1[n], tab2[n]);
    r[n] = r_n;
}

inline bool ZKQuadProof::verify()
{
    size_t n = gen.size() - 1;

    Mpz l = hash_to_prime(A, w, Y, B);
    Mpz c = hash(l);

    // Parallelize all independent exponentiations
    QFI lhs_wc, Ql;
    std::vector<QFI> gri_vec(n);
    QFI lhs2_Yc, Qyl, grn;

#pragma omp parallel if (VERIFIER_PARALLEL && !omp_in_parallel())
    {
        // First check: Aw^c == Q^l * prod_i gen_i^{r_i}
#pragma omp sections nowait
        {
#pragma omp section
            { C.nupow(lhs_wc, w, c); }
#pragma omp section
            { C.nupow(Ql, Q, l); }
        }
#pragma omp for nowait
        for (size_t i = 0; i < n; ++i)
        {
            nupow_fast(C, gri_vec[i], gen[i], r[i], max_bitlen[i], BICYCL::TABLE_W, tab1[i], tab2[i], true);
        }
        // Second check: BY^c == Qy^l * gen_n^{r_n}
#pragma omp sections
        {
#pragma omp section
            { C.nupow(lhs2_Yc, Y, c); }
#pragma omp section
            { C.nupow(Qyl, Qy, l); }
#pragma omp section
            { nupow_fast(C, grn, gen[n], r[n], max_bitlen[n], BICYCL::TABLE_W, tab1[n], tab2[n], true); }
        }
    }

    // First check accumulation
    QFI lhs;
    C.nucomp(lhs, lhs_wc, A);

    QFI rhs = Ql;
    for (size_t i = 0; i < n; ++i)
    {
        C.nucomp(rhs, rhs, gri_vec[i]);
    }
    bool first_check = (lhs == rhs);

    // Second check accumulation
    QFI lhs2;
    C.nucomp(lhs2, lhs2_Yc, B);

    QFI rhs2;
    C.nucomp(rhs2, Qyl, grn);
    bool second_check = (lhs2 == rhs2);

    return first_check && second_check;
}

// ZKQuad2
inline ZKQuad2Proof::ZKQuad2Proof(const ClassGroup &C, const std::vector<QFI> &gen,
                                  const std::vector<size_t> &max_bitlen, const std::vector<size_t> &nt,
                                  const std::vector<QFI *> &precomp_tab1, const std::vector<QFI *> &precomp_tab2)
    : C(C), gen(gen), max_bitlen(max_bitlen), m(nt.size()), nt(nt)
{
    this->C.class_number_bound();

    size_t N = gen.size() - 1;
    if (N == 0)
        throw std::invalid_argument("ZKQuad2Proof: gen size should be at least 2");
    if (max_bitlen.size() != N + 1)
        throw std::invalid_argument("ZKQuad2Proof: max_bitlen size should be gen.size()");
    if (m == 0)
        throw std::invalid_argument("ZKQuad2Proof: nt should have at least 1 element");
    for (size_t t = 0; t < m; ++t)
    {
        if (nt[t] > N)
            throw std::invalid_argument("ZKQuad2Proof: nt[t] should be <= gen.size() - 1");
    }

    k.resize(m);
    r.resize(m);
    for (size_t t = 0; t < m; ++t)
    {
        k[t].resize(nt[t]);
        r[t].resize(nt[t]);
    }

    // Precompute for nupow
    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    this->tab1.resize(N + 1);
    this->tab2.resize(N + 1);
    for (size_t i = 0; i <= N; ++i)
    {
        if (i < precomp_tab1.size() && i < precomp_tab2.size() && precomp_tab1[i] != nullptr &&
            precomp_tab2[i] != nullptr)
        {
            this->tab1[i] = precomp_tab1[i];
            this->tab2[i] = precomp_tab2[i];
        }
        else
        {
            this->tab1[i] = new BICYCL::QFI[tab_size];
            this->tab2[i] = new BICYCL::QFI[tab_size];
            BICYCL::nupow_precomp(this->C, this->tab1[i], this->tab2[i], gen[i], max_bitlen[i]);
        }
    }
}

inline void ZKQuad2Proof::prove(RandGen &randgen, const std::vector<std::vector<Mpz>> &x, const std::vector<QFI> &X,
                                const std::vector<std::tuple<size_t, size_t, size_t, size_t, Mpz>> &a)
{
    this->x = x;
    this->Xcomm = X;
    this->a = a;

    size_t N = gen.size() - 1;

    // Step 1: For each t, sample k[t][j] sequentially
    Mpz bound = zk_bound(C);
    for (size_t t = 0; t < m; ++t)
    {
        for (size_t j = 0; j < nt[t]; ++j)
        {
            k[t][j] = randgen.random_mpz(bound);
        }
    }

    // Compute x_{N+1} = sum a^{t,t'}_{j,j'} (x_{t,j} k_{t',j'} + x_{t',j'} k_{t,j})
    // Compute k_{N+1} = sum a^{t,t'}_{j,j'} k_{t,j} k_{t',j'}
    Mpz x_last(0ul), k_last(0ul);
    for (auto &tuple : a)
    {
        size_t t = std::get<0>(tuple);
        size_t tp = std::get<1>(tuple);
        size_t j = std::get<2>(tuple);
        size_t jp = std::get<3>(tuple);
        Mpz a_val = std::get<4>(tuple);

        Mpz term1, term2, sum_term;
        Mpz::mul(term1, x[t][j], k[tp][jp]);
        Mpz::mul(term2, x[tp][jp], k[t][j]);
        Mpz::add(sum_term, term1, term2);
        Mpz::mul(sum_term, sum_term, a_val);
        Mpz::add(x_last, x_last, sum_term);

        Mpz term3;
        Mpz::mul(term3, k[t][j], k[tp][jp]);
        Mpz::mul(term3, term3, a_val);
        Mpz::add(k_last, k_last, term3);
    }

    std::vector<std::tuple<size_t, size_t>> flat_idx;
    for (size_t t = 0; t < m; ++t)
    {
        for (size_t j = 0; j < nt[t]; ++j)
        {
            flat_idx.push_back({t, j});
        }
    }

    std::vector<QFI> A_tmps(flat_idx.size());

    const bool use_parallel = !omp_in_parallel() && omp_get_max_threads() > 1;
    if (use_parallel)
    {
#pragma omp parallel
        {
#pragma omp for nowait
            for (size_t i = 0; i < flat_idx.size(); ++i)
            {
                size_t t = std::get<0>(flat_idx[i]);
                size_t j = std::get<1>(flat_idx[i]);
                BICYCL::nupow_fast(C, A_tmps[i], gen[j], k[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j],
                                   tab2[j]);
            }

#pragma omp single nowait
            {
                BICYCL::nupow_fast(C, Y, gen[N], x_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
            }

#pragma omp single
            {
                BICYCL::nupow_fast(C, Bcomm, gen[N], k_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
            }
        }
    }
    else
    {
        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            size_t t = std::get<0>(flat_idx[i]);
            size_t j = std::get<1>(flat_idx[i]);
            BICYCL::nupow_fast(C, A_tmps[i], gen[j], k[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j]);
        }
        BICYCL::nupow_fast(C, Y, gen[N], x_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
        BICYCL::nupow_fast(C, Bcomm, gen[N], k_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
    }

    Acomm.resize(m);
    for (size_t t = 0; t < m; ++t)
        Acomm[t] = C.one();

    for (size_t i = 0; i < flat_idx.size(); ++i)
    {
        size_t t = std::get<0>(flat_idx[i]);
        C.nucomp(Acomm[t], Acomm[t], A_tmps[i]);
    }

    // Step 2: Fiat-Shamir challenge
    Mpz l = zkquad2_prime_challenge(Acomm, Xcomm, Y, Bcomm, nt);
    Mpz c = zkquad2_challenge(l);

    // Step 3: For each t, j: s_{t,j} = k_{t,j} + c*x_{t,j}, write as q_{t,j}*l + r_{t,j}
    std::vector<std::vector<Mpz>> qs(m);
    for (size_t t = 0; t < m; ++t)
    {
        qs[t].resize(nt[t]);
        for (size_t j = 0; j < nt[t]; ++j)
        {
            Mpz s = k[t][j];
            Mpz::addmul(s, x[t][j], c);
            Mpz::fdiv_qr(qs[t][j], r[t][j], s, l);
        }
    }

    // s_{N+1} = k_{N+1} + c*x_{N+1}
    Mpz q_last_val;
    Mpz s_last = k_last;
    Mpz::addmul(s_last, x_last, c);
    Mpz::fdiv_qr(q_last_val, r_last, s_last, l);

    std::vector<QFI> Q_tmps(flat_idx.size());

    if (use_parallel)
    {
#pragma omp parallel
        {
#pragma omp for nowait
            for (size_t i = 0; i < flat_idx.size(); ++i)
            {
                size_t t = std::get<0>(flat_idx[i]);
                size_t j = std::get<1>(flat_idx[i]);
                BICYCL::nupow_fast(C, Q_tmps[i], gen[j], qs[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j],
                                   tab2[j]);
            }

#pragma omp single
            {
                BICYCL::nupow_fast(C, Qy, gen[N], q_last_val, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
            }
        }
    }
    else
    {
        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            size_t t = std::get<0>(flat_idx[i]);
            size_t j = std::get<1>(flat_idx[i]);
            BICYCL::nupow_fast(C, Q_tmps[i], gen[j], qs[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j]);
        }
        BICYCL::nupow_fast(C, Qy, gen[N], q_last_val, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
    }

    Qcomm.resize(m);
    for (size_t t = 0; t < m; ++t)
        Qcomm[t] = C.one();

    for (size_t i = 0; i < flat_idx.size(); ++i)
    {
        size_t t = std::get<0>(flat_idx[i]);
        C.nucomp(Qcomm[t], Qcomm[t], Q_tmps[i]);
    }
}

inline bool ZKQuad2Proof::verify()
{
    size_t N = gen.size() - 1;

    Mpz l = zkquad2_prime_challenge(Acomm, Xcomm, Y, Bcomm, nt);
    Mpz c = zkquad2_challenge(l);

    std::vector<std::tuple<size_t, size_t>> flat_idx;
    for (size_t t = 0; t < m; ++t)
    {
        for (size_t j = 0; j < nt[t]; ++j)
        {
            flat_idx.push_back({t, j});
        }
    }

    std::vector<QFI> lhs_t(m), rhs_t(m);
    std::vector<QFI> grj_tmps(flat_idx.size());
    QFI lhs2, Qyl, grn;

#pragma omp parallel if (VERIFIER_PARALLEL && !omp_in_parallel())
    {
#pragma omp for nowait
        for (size_t t = 0; t < m; ++t)
        {
            C.nupow(lhs_t[t], Xcomm[t], c);
        }
#pragma omp for nowait
        for (size_t t = 0; t < m; ++t)
        {
            C.nupow(rhs_t[t], Qcomm[t], l);
        }
#pragma omp for nowait
        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            size_t j = std::get<1>(flat_idx[i]);
            size_t t_idx = std::get<0>(flat_idx[i]);
            nupow_fast(C, grj_tmps[i], gen[j], r[t_idx][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j], true);
        }
#pragma omp sections
        {
#pragma omp section
            { C.nupow(lhs2, Y, c); }
#pragma omp section
            { C.nupow(Qyl, Qy, l); }
#pragma omp section
            { nupow_fast(C, grn, gen[N], r_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N], true); }
        }
    }

    // For each t: Q_t^l * prod_j g_j^{r_{t,j}} == A_t * X_t^c
    for (size_t t = 0; t < m; ++t)
    {
        C.nucomp(lhs_t[t], lhs_t[t], Acomm[t]);

        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            if (std::get<0>(flat_idx[i]) == t)
            {
                C.nucomp(rhs_t[t], rhs_t[t], grj_tmps[i]);
            }
        }
        if (!(lhs_t[t] == rhs_t[t]))
        {
            std::cout << "ZKQuad2 verify failed at equation t=" << t << std::endl;
            return false;
        }
    }

    // Q_Y^l * g_{N+1}^{r_{N+1}} == B * Y^c
    C.nucomp(lhs2, lhs2, Bcomm);
    QFI rhs2;
    C.nucomp(rhs2, Qyl, grn);
    if (!(lhs2 == rhs2))
    {
        std::cout << "ZKQuad2 verify failed at aggregated Y/B equation" << std::endl;
        return false;
    }

    // sum a^{t,t'}_{j,j'} r_{t,j} r_{t',j'} ≡ r_{N+1} (mod l)
    Mpz quad_sum(0ul);
    for (auto &tuple : a)
    {
        size_t t = std::get<0>(tuple);
        size_t tp = std::get<1>(tuple);
        size_t j = std::get<2>(tuple);
        size_t jp = std::get<3>(tuple);
        Mpz a_val = std::get<4>(tuple);

        Mpz term;
        Mpz::mul(term, r[t][j], r[tp][jp]);
        Mpz::mul(term, term, a_val);
        Mpz::add(quad_sum, quad_sum, term);
    }
    Mpz quad_mod, r_last_mod;
    Mpz::mod(quad_mod, quad_sum, l);
    Mpz::mod(r_last_mod, r_last, l);
    if (!(quad_mod == r_last_mod))
    {
        std::cout << "ZKQuad2 verify failed at constraint modulo check" << std::endl;
        return false;
    }

    return true;
}

// ZKQuad2 batch verify: reduce N independent verifications via 80-bit RLC.
// All proofs must share the same generators, max_bitlen, and nt structure.
//
// Per-commitment check (for each t):
//   ∏_i [A_{i,t} · X_{i,t}^{c_i} · (Q_{i,t}^{l_i})^{-1}]^{α_i} == ∏_j g_j^{∑_i α_i · r_{i,t,j}}
//
// Y/B check:
//   ∏_i [B_i · Y_i^{c_i} · (Q_{Y,i}^{l_i})^{-1}]^{α_i} == g_{N+1}^{∑_i α_i · r_{i,N+1}}
//
// Modular checks: per-instance (no group ops).
inline bool ZKQuad2Proof::batch_verify(RandGen &randgen, std::vector<ZKQuad2Proof *> &proofs)
{
    if (proofs.empty())
        return true;

    size_t N_proofs = proofs.size();
    size_t N_gen = proofs[0]->gen.size() - 1;
    size_t m_val = proofs[0]->m;
    const auto &nt = proofs[0]->nt;
    const ClassGroup &C = proofs[0]->C;
    const auto &gen = proofs[0]->gen;
    const auto &mbl = proofs[0]->max_bitlen;
    const auto &t1 = proofs[0]->tab1;
    const auto &t2 = proofs[0]->tab2;

    // Sample random challenges (statistical security)
    Mpz bound(1ul);
    Mpz::mulby2k(bound, bound, STAT_SEC_BITS);
    std::vector<Mpz> alpha(N_proofs);
    for (size_t i = 0; i < N_proofs; ++i)
        alpha[i] = randgen.random_mpz(bound);

    // Per-instance: compute l_i, c_i
    std::vector<Mpz> l_vec(N_proofs), c_vec(N_proofs);
    for (size_t i = 0; i < N_proofs; ++i)
    {
        l_vec[i] = zkquad2_prime_challenge(proofs[i]->Acomm, proofs[i]->Xcomm, proofs[i]->Y,
                                            proofs[i]->Bcomm, proofs[i]->nt);
        c_vec[i] = zkquad2_challenge(l_vec[i]);
    }

    // ---- Per-commitment checks ----
    for (size_t t = 0; t < m_val; ++t)
    {
        QFI lhs_combined = C.one();
        std::vector<Mpz> combined_exp(nt[t], Mpz(0ul));

        // Phase 1: Parallel per-instance residual computation
        std::vector<QFI> residual_terms(N_proofs);

#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t i = 0; i < N_proofs; ++i)
        {
            // X_{i,t}^{c_i}
            QFI Xc;
            C.nupow(Xc, proofs[i]->Xcomm[t], c_vec[i]);

            // Q_{i,t}^{l_i}
            QFI Ql;
            C.nupow(Ql, proofs[i]->Qcomm[t], l_vec[i]);

            // residual = A_{i,t} · X_{i,t}^{c_i} · (Q_{i,t}^{l_i})^{-1}
            QFI residual;
            C.nucomp(residual, proofs[i]->Acomm[t], Xc);
            QFI Ql_neg(Ql);
            Ql_neg.neg();
            C.nucomp(residual, residual, Ql_neg);

            // Raise to α_i (80-bit, cheap)
            C.nupow(residual_terms[i], residual, alpha[i]);
        }

        // Phase 2: Sequential accumulation
        for (size_t i = 0; i < N_proofs; ++i)
        {
            C.nucomp(lhs_combined, lhs_combined, residual_terms[i]);

            for (size_t j = 0; j < nt[t]; ++j)
                Mpz::addmul(combined_exp[j], alpha[i], proofs[i]->r[t][j]);
        }

        // RHS: ∏_j g_j^{combined_exp_j}
        QFI rhs_combined = C.one();
        std::vector<QFI> grj_vec(nt[t]);
#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
        for (size_t j = 0; j < nt[t]; ++j)
        {
            nupow_fast(C, grj_vec[j], gen[j], combined_exp[j], mbl[j], TABLE_W, t1[j], t2[j], true);
        }
        for (size_t j = 0; j < nt[t]; ++j)
        {
            C.nucomp(rhs_combined, rhs_combined, grj_vec[j]);
        }

        if (!(lhs_combined == rhs_combined))
        {
            std::cout << "ZKQuad2 batch verify failed at commitment t=" << t << std::endl;
            return false;
        }
    }

    // ---- Y/B check ----
    QFI lhs_yb = C.one();
    Mpz combined_r_last(0ul);

    // Phase 1: Parallel per-instance Y/B residual computation
    std::vector<QFI> yb_terms(N_proofs);

#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
    for (size_t i = 0; i < N_proofs; ++i)
    {
        QFI Yc;
        C.nupow(Yc, proofs[i]->Y, c_vec[i]);

        QFI Qyl;
        C.nupow(Qyl, proofs[i]->Qy, l_vec[i]);

        QFI residual;
        C.nucomp(residual, proofs[i]->Bcomm, Yc);
        QFI Qyl_neg(Qyl);
        Qyl_neg.neg();
        C.nucomp(residual, residual, Qyl_neg);

        C.nupow(yb_terms[i], residual, alpha[i]);
    }

    // Phase 2: Sequential accumulation
    for (size_t i = 0; i < N_proofs; ++i)
    {
        C.nucomp(lhs_yb, lhs_yb, yb_terms[i]);
        Mpz::addmul(combined_r_last, alpha[i], proofs[i]->r_last);
    }

    QFI rhs_yb;
    nupow_fast(C, rhs_yb, gen[N_gen], combined_r_last, mbl[N_gen], TABLE_W, t1[N_gen], t2[N_gen], true);

    if (!(lhs_yb == rhs_yb))
    {
        std::cout << "ZKQuad2 batch verify failed at Y/B check" << std::endl;
        return false;
    }

    // ---- Modular checks (per-instance, pure arithmetic — no group ops) ----
    for (size_t i = 0; i < N_proofs; ++i)
    {
        Mpz quad_sum(0ul);
        for (auto &tuple : proofs[i]->a)
        {
            size_t t = std::get<0>(tuple);
            size_t tp = std::get<1>(tuple);
            size_t j = std::get<2>(tuple);
            size_t jp = std::get<3>(tuple);
            Mpz a_val = std::get<4>(tuple);

            Mpz term;
            Mpz::mul(term, proofs[i]->r[t][j], proofs[i]->r[tp][jp]);
            Mpz::mul(term, term, a_val);
            Mpz::add(quad_sum, quad_sum, term);
        }
        Mpz quad_mod, r_last_mod;
        Mpz::mod(quad_mod, quad_sum, l_vec[i]);
        Mpz::mod(r_last_mod, proofs[i]->r_last, l_vec[i]);
        if (!(quad_mod == r_last_mod))
        {
            std::cout << "ZKQuad2 batch verify failed at constraint modulo check for instance " << i << std::endl;
            return false;
        }
    }

    return true;
}

// PoLink
inline PoLinkProof::PoLinkProof(const ClassGroup &C, const QFI &g1, const QFI &g2, const ECGroup &EC,
                                const std::vector<size_t> &max_bitlen, const std::vector<QFI *> &precomp_tab1,
                                const std::vector<QFI *> &precomp_tab2)
    : C(C), g1(g1), g2(g2), wec(EC), Aec(EC), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();
    if (max_bitlen.size() != 2)
        throw std::invalid_argument("PoLinkProof: max_bitlen must contain one entry per GUO base");

    size_t tab_size = 1ULL << BICYCL::TABLE_W;
    this->tab1.resize(2);
    this->tab2.resize(2);
    const std::vector<QFI> bases{g1, g2};
    for (size_t i = 0; i < 2; ++i)
    {
        if (i < precomp_tab1.size() && i < precomp_tab2.size() && precomp_tab1[i] != nullptr &&
            precomp_tab2[i] != nullptr)
        {
            this->tab1[i] = precomp_tab1[i];
            this->tab2[i] = precomp_tab2[i];
        }
        else
        {
            this->tab1[i] = new BICYCL::QFI[tab_size];
            this->tab2[i] = new BICYCL::QFI[tab_size];
            BICYCL::nupow_precomp(this->C, this->tab1[i], this->tab2[i], bases[i], max_bitlen[i]);
        }
    }
}

inline void PoLinkProof::prove(RandGen &randgen, const Mpz &x, const Mpz &z, const QFI &Xuo, const ECGroup &EC,
                               const ECPoint &wec)
{
    this->x = x;
    this->z = z;
    this->Xuo = Xuo;
    this->wec = wec;

    Mpz bound = zk_bound(C);
    k1 = randgen.random_mpz(bound);
    k2 = randgen.random_mpz(bound);

    QFI g1k1, g2k2;
    nupow_fast(C, g1k1, g1, k1, max_bitlen[0], TABLE_W, tab1[0], tab2[0]);
    nupow_fast(C, g2k2, g2, k2, max_bitlen[1], TABLE_W, tab1[1], tab2[1]);
    C.nucomp(Auo, g1k1, g2k2);

    Mpz k1_mod_p;
    Mpz::mod(k1_mod_p, k1, EC.order());
    EC.scal_mul_gen(Aec, BN(k1_mod_p));

    Mpz l = polink_prime_challenge(Auo, Aec, Xuo, wec, EC);
    Mpz c = polink_challenge(l, EC.order());

    Mpz s1 = k1;
    Mpz::addmul(s1, x, c);
    Mpz s2 = k2;
    Mpz::addmul(s2, z, c);

    Mpz p_l;
    Mpz::mul(p_l, EC.order(), l);
    Mpz u1, u2;
    Mpz::fdiv_qr(u1, r1, s1, p_l);
    Mpz::fdiv_qr(u2, r2, s2, l);

    Mpz p_u1;
    Mpz::mul(p_u1, EC.order(), u1);
    QFI g1pu1, g2u2;
    nupow_fast(C, g1pu1, g1, p_u1, max_bitlen[0], TABLE_W, tab1[0], tab2[0]);
    nupow_fast(C, g2u2, g2, u2, max_bitlen[1], TABLE_W, tab1[1], tab2[1]);
    C.nucomp(Quo, g1pu1, g2u2);
}

inline bool PoLinkProof::verify(const ECGroup &EC)
{
    Mpz l = polink_prime_challenge(Auo, Aec, Xuo, wec, EC);
    Mpz c = polink_challenge(l, EC.order());

    QFI Xc, Ql, g1r1, g2r2;
#pragma omp parallel sections if (VERIFIER_PARALLEL && !omp_in_parallel())
    {
#pragma omp section
        { C.nupow(Xc, Xuo, c); }
#pragma omp section
        { C.nupow(Ql, Quo, l); }
#pragma omp section
        { nupow_fast(C, g1r1, g1, r1, max_bitlen[0], TABLE_W, tab1[0], tab2[0], true); }
#pragma omp section
        { nupow_fast(C, g2r2, g2, r2, max_bitlen[1], TABLE_W, tab1[1], tab2[1], true); }
    }

    QFI lhs, rhs;
    C.nucomp(lhs, Auo, Xc);
    C.nucomp(rhs, Ql, g1r1);
    C.nucomp(rhs, rhs, g2r2);

    Mpz r1_mod_p;
    Mpz::mod(r1_mod_p, r1, EC.order());
    ECPoint lhs_ec(EC), rhs_ec(EC);
    EC.scal_mul_gen(lhs_ec, BN(r1_mod_p));
    EC.scal_mul(rhs_ec, BN(c), wec);
    EC.ec_add(rhs_ec, rhs_ec, Aec);

    bool guo_ok = (lhs == rhs);
    bool ec_ok = EC.ec_point_eq(lhs_ec, rhs_ec);
    return guo_ok && ec_ok;
}

// PoLink batch verification aggregates only the GUO equation. EC checks remain per proof.
inline bool PoLinkProof::batch_verify(RandGen &randgen, std::vector<PoLinkProof *> &proofs, const ECGroup &EC)
{
    if (proofs.empty())
        return true;

    size_t N = proofs.size();
    const ClassGroup &C = proofs[0]->C;
    const QFI &g1 = proofs[0]->g1;
    const QFI &g2 = proofs[0]->g2;
    const auto &mbl = proofs[0]->max_bitlen;
    const auto &t1 = proofs[0]->tab1;
    const auto &t2 = proofs[0]->tab2;

    for (size_t i = 1; i < N; ++i)
    {
        if (!(proofs[i]->g1 == g1) || !(proofs[i]->g2 == g2))
            throw std::invalid_argument("PoLinkProof::batch_verify: proofs must share both GUO bases");
    }

    Mpz bound(1ul);
    Mpz::mulby2k(bound, bound, STAT_SEC_BITS);
    std::vector<Mpz> alpha(N);
    for (size_t i = 0; i < N; ++i)
        alpha[i] = randgen.random_mpz(bound);

    std::vector<Mpz> l_vec(N), c_vec(N);
    for (size_t i = 0; i < N; ++i)
    {
        l_vec[i] = polink_prime_challenge(proofs[i]->Auo, proofs[i]->Aec, proofs[i]->Xuo, proofs[i]->wec, EC);
        c_vec[i] = polink_challenge(l_vec[i], EC.order());
    }

    QFI lhs_guo = C.one();
    Mpz combined_r1(0ul), combined_r2(0ul);
    std::vector<QFI> residual_terms(N);
#pragma omp parallel for if (VERIFIER_PARALLEL && !omp_in_parallel())
    for (size_t i = 0; i < N; ++i)
    {
        QFI Xc, Ql, residual;
        C.nupow(Xc, proofs[i]->Xuo, c_vec[i]);
        C.nupow(Ql, proofs[i]->Quo, l_vec[i]);
        C.nucomp(residual, proofs[i]->Auo, Xc);
        QFI Ql_neg(Ql);
        Ql_neg.neg();
        C.nucomp(residual, residual, Ql_neg);
        C.nupow(residual_terms[i], residual, alpha[i]);
    }

    for (size_t i = 0; i < N; ++i)
    {
        C.nucomp(lhs_guo, lhs_guo, residual_terms[i]);
        Mpz::addmul(combined_r1, alpha[i], proofs[i]->r1);
        Mpz::addmul(combined_r2, alpha[i], proofs[i]->r2);
    }

    QFI g1_combined, g2_combined, rhs_guo;
    nupow_fast(C, g1_combined, g1, combined_r1, mbl[0], TABLE_W, t1[0], t2[0], true);
    nupow_fast(C, g2_combined, g2, combined_r2, mbl[1], TABLE_W, t1[1], t2[1], true);
    C.nucomp(rhs_guo, g1_combined, g2_combined);

    bool guo_ok = (lhs_guo == rhs_guo);
    if (!guo_ok)
        std::cout << "PoLink batch verify failed at GUO check" << std::endl;

    bool ec_ok = true;
    for (size_t i = 0; i < N; ++i)
    {
        Mpz r1_mod_p;
        Mpz::mod(r1_mod_p, proofs[i]->r1, EC.order());
        ECPoint lhs_ec(EC), rhs_ec(EC);
        EC.scal_mul_gen(lhs_ec, BN(r1_mod_p));
        EC.scal_mul(rhs_ec, BN(c_vec[i]), proofs[i]->wec);
        EC.ec_add(rhs_ec, rhs_ec, proofs[i]->Aec);
        if (!EC.ec_point_eq(lhs_ec, rhs_ec))
        {
            std::cout << "PoLink batch verify failed at EC check for instance " << i << std::endl;
            ec_ok = false;
        }
    }

    return guo_ok && ec_ok;
}

// SchnorrEC
inline SchnorrECProof::SchnorrECProof(const ECGroup &EC) : wec(EC), Aec(EC)
{
}

inline void SchnorrECProof::prove(RandGen &randgen, const Mpz &x, const ECGroup &EC, const ECPoint &wec)
{
    this->x = x;
    this->wec = wec;
    this->k = randgen.random_mpz(EC.order());
    EC.scal_mul_gen(Aec, BN(k));

    ECPointGroupCRefPair wec_for_hash(wec, EC);
    ECPointGroupCRefPair Aec_for_hash(Aec, EC);
    Mpz c = hash(Aec_for_hash, wec_for_hash);

    Mpz::mul(this->r, x, c);
    Mpz::add(this->r, r, k);
    Mpz::mod(this->r, r, EC.order());
}

inline bool SchnorrECProof::verify(const ECGroup &EC)
{
    ECPointGroupCRefPair wec_for_hash(wec, EC);
    ECPointGroupCRefPair Aec_for_hash(Aec, EC);
    Mpz c = hash(Aec_for_hash, wec_for_hash);

    ECPoint lhs_ec(EC), rhs_ec(EC);
    EC.scal_mul_gen(lhs_ec, BN(r));
    EC.scal_mul(rhs_ec, BN(c), wec);
    EC.ec_add(rhs_ec, rhs_ec, Aec);

    return EC.ec_point_eq(lhs_ec, rhs_ec);
}
} // namespace BICYCL
