#include "proofs.hpp"
#include <iostream>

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
        C.nupow(Ql, Q, l); // Base Q has no precomputed tables
        nupow_fast(C, gr, gen, r, max_bitlen, BICYCL::TABLE_W, tab1, tab2, true);

        lhs = w;
        C.nucomp(rhs, Ql, gr);
    }

    else
    {
        Mpz l = hash_to_prime(x, u, w);

        Mpz r;
        Mpz::mod(r, x, l);

        QFI Ql, ur;
        C.nupow(Ql, Q, l); // Base Q has no precomputed tables
        // ur = u^r. PoEProof doesn't have tables for u by default, only for gen.
        // Wait, if PoEProof was created with u, it might not have tables.
        // Looking at PoEProof::prove(x, u, w), it uses C.nupow(Q, u, q).
        // So we keep C.nupow for ur as well.
        C.nupow(ur, u, r);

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

inline void PoEVecProof::prove(const std::vector<Mpz> &x, const QFI &u, const QFI &w)
{
    this->x = x;
    this->u = u;
    this->w = w;

    Mpz l = hash_to_prime(x, u, w);

    // Compute sum_i k_i * q_i for the single-exponentiation optimization
    Mpz sum_kq(0ul);
    for (size_t i = 0; i < x.size(); ++i)
    {
        Mpz q_i, r_i;
        Mpz::fdiv_qr(q_i, r_i, x[i], l);
        Mpz::addmul(sum_kq, k[i], q_i);
    }

    // Q = g^{sum_i k_i * q_i}
    BICYCL::nupow_fast(C, Q, gen, sum_kq, max_bitlen, BICYCL::TABLE_W, tab1, tab2);

    if (setup && setup->r_delegation != BICYCL::Mpz(0ul))
    {
        size_t padded_size = setup->gen_list.size();
        std::vector<Mpz> exponents;
        exponents.reserve(padded_size);
        for (size_t i = 0; i < x.size(); ++i)
        {
            Mpz r_i;
            Mpz::mod(r_i, x[i], l);
            exponents.push_back(r_i);
        }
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

    // Compute Q^l separately
    QFI Ql;
    C.nupow(Ql, Q, l);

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

        QFI msm_result_scaled;
        msm_delegation_verify(C, setup->G_hat, exponents, setup->r_delegation, msm_hint, msm_result_scaled);

        // Check w^{r^{c-1}} == (Q^l)^{r^{c-1}} * msm_result_scaled
        Mpz r_power_c(1ul);
        for (size_t j = 0; j < BICYCL::MSM_C - 1; ++j) {
            Mpz::mul(r_power_c, r_power_c, setup->r_delegation);
        }

        QFI w_pow, Ql_pow;
        C.nupow(w_pow, w, r_power_c);
        C.nupow(Ql_pow, Ql, r_power_c);

        QFI rhs;
        C.nucomp(rhs, Ql_pow, msm_result_scaled);

        return w_pow == rhs;
    }
    else
    {
        QFI msm_result;
        C.nupow(msm_result, bases, exponents, 7);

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

    // Sample 128-bit random challenges
    Mpz bound(1ul);
    Mpz::mulby2k(bound, bound, 128);
    std::vector<Mpz> alpha(N);
    for (size_t i = 0; i < N; ++i)
        alpha[i] = randgen.random_mpz(bound);

    // For each instance: compute l_i, r_{i,j}, Q_i^{l_i}
    // LHS: prod_i (w_i * (Q_i^{l_i})^{-1})^{alpha_i}
    QFI lhs = C.one();
    // RHS exponents: sum_i alpha_i * r_{i,j} for each j
    std::vector<Mpz> combined_exp(n, Mpz(0ul));

    for (size_t i = 0; i < N; ++i)
    {
        PoEVecProof &pf = *proofs[i];
        Mpz l = hash_to_prime(pf.x, pf.u, pf.w);

        // Compute Q_i^{l_i}
        QFI Ql;
        C.nupow(Ql, pf.Q, l);

        // w_i * (Q_i^{l_i})^{-1}
        QFI Ql_neg(Ql);
        Ql_neg.neg();
        QFI w_over_Ql;
        C.nucomp(w_over_Ql, pf.w, Ql_neg);

        // (w_i / Q_i^{l_i})^{alpha_i}
        QFI term;
        C.nupow(term, w_over_Ql, alpha[i]);
        C.nucomp(lhs, lhs, term);

        // Accumulate combined exponents: combined_exp[j] += alpha_i * r_{i,j}
        for (size_t j = 0; j < pf.x.size(); ++j)
        {
            Mpz r_j;
            Mpz::mod(r_j, pf.x[j], l);
            Mpz::addmul(combined_exp[j], alpha[i], r_j);
        }
    }

    auto setup = proofs[0]->setup;
    if (setup && setup->r_delegation != BICYCL::Mpz(0ul))
    {
        // Combine cross terms
        MSMHint combined_hint;
        size_t num_cross_terms = proofs[0]->msm_hint.cross_terms.size();
        combined_hint.cross_terms.resize(num_cross_terms, C.one());

        for (size_t i = 0; i < N; ++i)
        {
            for (size_t m = 0; m < num_cross_terms; ++m)
            {
                QFI term;
                C.nupow(term, proofs[i]->msm_hint.cross_terms[m], alpha[i]);
                C.nucomp(combined_hint.cross_terms[m], combined_hint.cross_terms[m], term);
            }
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
        C.nupow(rhs, proofs[0]->setup->gen_list, combined_exp, 7);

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

    QFI lhs, rhs;
    C.nupow(lhs, w, c);
    C.nucomp(lhs, lhs, A);

    QFI Ql, gr;
    C.nupow(Ql, Q, l); // Base Q has no precomputed tables
    nupow_fast(C, gr, gen, r, max_bitlen, BICYCL::TABLE_W, tab1, tab2, true);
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

    // Check Aw^c == Q^l * prod_i gen_i^{r_i}
    QFI lhs, rhs;
    C.nupow(lhs, w, c);
    C.nucomp(lhs, lhs, A);

    QFI Ql, gr;
    C.nupow(Ql, Q, l); // Base Q has no precomputed tables
    rhs = Ql;
    for (size_t i = 0; i < n; ++i)
    {
        QFI gri;
        nupow_fast(C, gri, gen[i], r[i], max_bitlen[i], BICYCL::TABLE_W, tab1[i], tab2[i], true);
        C.nucomp(rhs, rhs, gri);
    }
    bool first_check = (lhs == rhs);

    // Check BY^c == Qy^l * gen_n^{r_n}
    QFI lhs2, rhs2;
    C.nupow(lhs2, Y, c); // Base Y has no precomputed tables
    C.nucomp(lhs2, lhs2, B);

    QFI Qyl, grn;
    C.nupow(Qyl, Qy, l); // Base Qy has no precomputed tables
    nupow_fast(C, grn, gen[n], r[n], max_bitlen[n], BICYCL::TABLE_W, tab1[n], tab2[n], true);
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

#pragma omp parallel
    {
#pragma omp for nowait
        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            size_t t = std::get<0>(flat_idx[i]);
            size_t j = std::get<1>(flat_idx[i]);
            BICYCL::nupow_fast(C, A_tmps[i], gen[j], k[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j]);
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

    Acomm.resize(m);
    for (size_t t = 0; t < m; ++t)
        Acomm[t] = C.one();

    for (size_t i = 0; i < flat_idx.size(); ++i)
    {
        size_t t = std::get<0>(flat_idx[i]);
        C.nucomp(Acomm[t], Acomm[t], A_tmps[i]);
    }

    // Step 2: Fiat-Shamir challenge
    Mpz l = hash_to_prime(Acomm, Xcomm, Y, Bcomm);
    Mpz c = hash(l);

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

#pragma omp parallel
    {
#pragma omp for nowait
        for (size_t i = 0; i < flat_idx.size(); ++i)
        {
            size_t t = std::get<0>(flat_idx[i]);
            size_t j = std::get<1>(flat_idx[i]);
            BICYCL::nupow_fast(C, Q_tmps[i], gen[j], qs[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j]);
        }

#pragma omp single
        {
            BICYCL::nupow_fast(C, Qy, gen[N], q_last_val, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N]);
        }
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

    Mpz l = hash_to_prime(Acomm, Xcomm, Y, Bcomm);
    Mpz c = hash(l);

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

    for (size_t t = 0; t < m; ++t)
    {
        C.nupow(lhs_t[t], Xcomm[t], c); // Xcomm has no precomputed tables
    }
    for (size_t t = 0; t < m; ++t)
    {
        C.nupow(rhs_t[t], Qcomm[t], l); // Qcomm has no precomputed tables
    }
    for (size_t i = 0; i < flat_idx.size(); ++i)
    {
        size_t t = std::get<0>(flat_idx[i]);
        size_t j = std::get<1>(flat_idx[i]);
        nupow_fast(C, grj_tmps[i], gen[j], r[t][j], max_bitlen[j], BICYCL::TABLE_W, tab1[j], tab2[j], true);
    }
    C.nupow(lhs2, Y, c); // Y has no precomputed tables
    C.nupow(Qyl, Qy, l); // Qy has no precomputed tables
    nupow_fast(C, grn, gen[N], r_last, max_bitlen[N], BICYCL::TABLE_W, tab1[N], tab2[N], true);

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

// PoLink
inline PoLinkProof::PoLinkProof(const ClassGroup &C, const QFI &g, const ECGroup &EC, const size_t max_bitlen,
                                QFI *precomp_tab1, QFI *precomp_tab2)
    : C(C), gc(g), wec(EC), Aec(EC), max_bitlen(max_bitlen)
{
    this->C.class_number_bound();

    // Precompute for nupow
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
        BICYCL::nupow_precomp(this->C, this->tab1, this->tab2, g, max_bitlen);
    }
}

inline void PoLinkProof::prove(RandGen &randgen, const Mpz &x, const QFI &wc, const ECGroup &EC, const ECPoint &wec)
{
    this->x = x;
    this->wc = wc;
    this->wec = wec;

    this->k = randgen.random_mpz(zk_bound(C));
    BICYCL::nupow_fast(C, Ac, gc, k, max_bitlen, BICYCL::TABLE_W, tab1, tab2);
    EC.scal_mul_gen(Aec, BN(k));

    ECPointGroupCRefPair wec_for_hash(wec, EC);
    ECPointGroupCRefPair Aec_for_hash(Aec, EC);
    Mpz l = hash_to_prime(Ac, Aec_for_hash, wc, wec_for_hash);
    Mpz::mul(l, l, EC.order());
    Mpz c = hash(l);

    Mpz q, r_val;
    Mpz s = k;
    Mpz::addmul(s, x, c);

    Mpz::fdiv_qr(q, r_val, s, l);
    BICYCL::nupow_fast(C, Qc, gc, q, max_bitlen, BICYCL::TABLE_W, tab1, tab2);
    this->r = r_val;
}

inline bool PoLinkProof::verify(const ECGroup &EC)
{
    ECPointGroupCRefPair wec_for_hash(wec, EC);
    ECPointGroupCRefPair Aec_for_hash(Aec, EC);
    Mpz l = hash_to_prime(Ac, Aec_for_hash, wc, wec_for_hash);
    Mpz::mul(l, l, EC.order());
    Mpz c = hash(l);

    // CL check
    QFI lhs, rhs;
    C.nupow(lhs, wc, c);
    C.nucomp(lhs, lhs, Ac);

    QFI Qql, gr;
    C.nupow(Qql, Qc, l); // Base Qc has no precomputed tables
    nupow_fast(C, gr, gc, r, max_bitlen, BICYCL::TABLE_W, tab1, tab2, true);
    C.nucomp(rhs, Qql, gr);

    // EC check
    ECPoint lhs_ec(EC), rhs_ec(EC);
    Mpz rmodq = r;
    Mpz::mod(rmodq, r, EC.order());
    EC.scal_mul_gen(lhs_ec, BN(rmodq));
    EC.scal_mul(rhs_ec, BN(c), wec);
    EC.ec_add(rhs_ec, rhs_ec, Aec);

    bool cl_ok = (lhs == rhs);
    bool ec_ok = EC.ec_point_eq(lhs_ec, rhs_ec);
    if (!cl_ok)
        std::cout << "PoLink verify failed at CL check" << std::endl;
    if (!ec_ok)
        std::cout << "PoLink verify failed at EC check" << std::endl;

    return cl_ok && ec_ok;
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