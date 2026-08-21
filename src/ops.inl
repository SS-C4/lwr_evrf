#include "ops.hpp"
#include <omp.h>

namespace BICYCL
{
inline size_t TABLE_W = 12;
inline size_t STAT_SEC_BITS = 80;     // statistical security parameter for RLC checks
inline bool VERIFIER_PARALLEL = true; // global flag: enable/disable verifier parallelism

// Two table precomputation for NUPOW
// Algorithm 3.45 in Guide to Elliptic Curve Cryptography, Hankerson, Menezes, Vanstone
// Note: tab1 and tab2 must be allocated with size 2^TABLE_W
inline void nupow_precomp(const ClassGroup &C, QFI *tab1, QFI *tab2, const QFI &f, size_t exp_bits)
{
    size_t tab_size = 1ULL << TABLE_W;

    size_t d, e;
    d = (exp_bits + TABLE_W - 1) / TABLE_W;
    e = (d + 1) / 2;

#pragma omp parallel for
    for (size_t i = 0; i < tab_size; i++)
    {
        Mpz exp(0ul);
        for (size_t j = 0; j < TABLE_W; j++)
        {
            if (i & (1 << j))
                exp.setbit(j * d);
        }

        C.nupow(tab1[i], f, exp);
        Mpz exp2;
        exp2.setbit(e);
        C.nupow(tab2[i], tab1[i], exp2);
    }
}

inline void nupow_fast(const ClassGroup &C, QFI &r, const QFI &f, const Mpz &n, size_t t, uint8_t w, const QFI *tab1,
                       const QFI *tab2, bool is_verifier)
{
    if (n.is_zero())
    {
        r = C.one();
        return;
    }

    bool is_neg = (n.sgn() < 0);
    Mpz n_abs;
    if (is_neg)
    {
        n_abs = n;
        n_abs.neg();
    }
    else
    {
        n_abs = n;
    }

    if (n_abs.nbits() > t)
        throw std::invalid_argument("nupow_fast: exponent exceeds the precomputed bit length");

    int d, e;
    d = (t + w - 1) / w;
    e = (d + 1) / 2;

    Mpz n_blocks[w], running_n;
    running_n = n_abs;

    for (int i = 0; i < w; i++)
    {
        Mpz::mod2k(n_blocks[i], running_n, d);
        Mpz::divby2k(running_n, running_n, d);
    }

    size_t first_exps[e];
    size_t second_exps[e];
    QFI r_updates;

    for (int i = e - 1; i >= 0; i--)
    {
        first_exps[i] = 0;
        second_exps[i] = 0;

        for (int j = 0; j < w; j++)
        {
            first_exps[i] += (n_blocks[j].extract_bits(i, 1) << j);
            second_exps[i] += (n_blocks[j].extract_bits(i + e, 1) << j);
        }
    }

    std::vector<QFI> all_r_updates(e);

    const bool use_parallel = !omp_in_parallel() && omp_get_max_threads() > 1 && (VERIFIER_PARALLEL || !is_verifier);
    if (use_parallel)
    {
#pragma omp parallel for
        for (int i = 0; i < e; i++)
        {
            C.nucomp(all_r_updates[i], tab1[first_exps[i]], tab2[second_exps[i]]);
        }
    }
    else
    {
        for (int i = 0; i < e; ++i)
        {
            C.nucomp(all_r_updates[i], tab1[first_exps[i]], tab2[second_exps[i]]);
        }
    }

    r = all_r_updates[e - 1];

    for (int i = e - 2; i >= 0; i--)
    {
        C.nudupl(r, r);
        C.nucomp(r, r, all_r_updates[i]);
    }

    if (is_neg)
    {
        // Inverse of QFI (a, b, c) is (a, -b, c)
        Mpz neg_b(r.b());
        neg_b.neg();
        r = QFI(r.a(), neg_b, r.c());
    }
}

// Optimized Pippenger bucketing method with precomputation
// Note: tab must be allocated with size len * ceil(log_q(r))
inline void msm_precomp(const ClassGroup &C, QFI *tab, const QFI *P, const size_t len, const size_t rbits,
                        const size_t c)
{
    // Compute q^j P_i for j=0,...,h-1 and i=0,...,len-1
    size_t q = (1UL << c);
    size_t h = (size_t)ceil(rbits / log2(q));

#pragma omp parallel for
    for (size_t i = 0; i < len; i++)
    {
        tab[i * h] = P[i];
        for (size_t j = 1; j < h; j++)
        {
            C.nupow(tab[i * h + j], tab[i * h + j - 1], Mpz(q));
        }
    }
}

inline void msm_pipp(const ClassGroup &C, QFI &res, const size_t len, const QFI *P, const Mpz *a, const size_t rbits,
                     const size_t c, const QFI *tab)
{
    size_t q = (1UL << c);
    size_t h = (size_t)ceil(rbits / log2(q));

    // Partition scalars into base-q digits
    Mpz a_digits[len * h];
#pragma omp parallel for
    for (size_t i = 0; i < len; i++)
    {
        Mpz running_a = a[i];
        for (size_t j = 0; j < h; j++)
        {
            Mpz::mod2k(a_digits[i * h + j], running_a, c);
            Mpz::divby2k(running_a, running_a, c);
        }
    }

    std::vector<QFI> buckets(q);
    for (size_t k = 0; k < q; k++)
        buckets[k] = C.one(); // identity element

    // Sort precomputed points into buckets by corresponding digit
    std::vector<std::vector<size_t>> bucket_indices(q);
    for (size_t i = 0; i < len; i++)
    {
        for (size_t j = 0; j < h; j++)
        {
            size_t digit = a_digits[i * h + j].extract_bits(c, c + 1);
            if (digit != 0)
                bucket_indices[digit].push_back(i * h + j);
        }
    }

#pragma omp parallel for
    for (size_t k = 1; k < q; k++)
    {
        for (size_t idx : bucket_indices[k])
        {
            C.nucomp(buckets[k], buckets[k], tab[idx]);
        }
    }

    // Subsum accumulation Algorithm 1
    QFI tmp = C.one();
    QFI tmp1 = C.one();
    for (size_t i = q - 1; i >= 1; i--)
    {
        C.nucomp(tmp, tmp, buckets[i]);
        C.nucomp(tmp1, tmp1, tmp);
    }

    res = tmp1;
}

inline void nupow_parallel(const ClassGroup &C, QFI &res, const std::vector<QFI> &bases,
                           const std::vector<Mpz> &exponents, unsigned int w)
{
    size_t len = bases.size();
    if (len == 0)
    {
        res = C.one();
        return;
    }

    if (!VERIFIER_PARALLEL || omp_in_parallel() || len < 100)
    {
        C.nupow(res, bases, exponents, w);
        return;
    }

    int num_threads = 1;
#pragma omp parallel
    {
#pragma omp single
        num_threads = omp_get_num_threads();
    }

    if (num_threads <= 1)
    {
        C.nupow(res, bases, exponents, w);
        return;
    }

    std::vector<QFI> thread_results(num_threads, C.one());
    size_t items_per_thread = (len + num_threads - 1) / num_threads;

#pragma omp parallel for
    for (int t = 0; t < num_threads; ++t)
    {
        size_t start = t * items_per_thread;
        size_t end = std::min(start + items_per_thread, len);
        if (start < end)
        {
            std::vector<QFI> sub_bases(bases.begin() + start, bases.begin() + end);
            std::vector<Mpz> sub_exponents(exponents.begin() + start, exponents.begin() + end);
            C.nupow(thread_results[t], sub_bases, sub_exponents, w);
        }
    }

    res = C.one();
    for (int t = 0; t < num_threads; ++t)
    {
        C.nucomp(res, res, thread_results[t]);
    }
}

} // namespace BICYCL

namespace BICYCL
{

inline size_t MSM_C = 1;

inline void msm_delegation_precomp(const ClassGroup &C, RandGen &randgen, const std::vector<QFI> &G,
                                   std::vector<QFI> &G_hat, Mpz &r_delegation)
{
    // Generate an 80-bit statistical security parameter
    Mpz bound(1ul);
    Mpz::mulby2k(bound, bound, STAT_SEC_BITS);
    r_delegation = randgen.random_mpz(bound);

    size_t chunk_size = G.size() / MSM_C;
    G_hat.resize(chunk_size);

    std::vector<Mpz> r_powers(MSM_C);
    r_powers[0] = Mpz(1ul);
    for (size_t j = 1; j < MSM_C; ++j)
    {
        Mpz::mul(r_powers[j], r_powers[j - 1], r_delegation);
    }

#pragma omp parallel for
    for (size_t i = 0; i < chunk_size; ++i)
    {
        QFI tmp = C.one();
        for (size_t j = 0; j < MSM_C; ++j)
        {
            QFI term;
            // No tables for G_hat precomputation, but it's done once offline
            C.nupow(term, G[j * chunk_size + i], r_powers[j]);
            C.nucomp(tmp, tmp, term);
        }
        G_hat[i] = tmp;
    }
}

inline void msm_delegation_prove(const ClassGroup &C, const QFI &gen, const std::vector<Mpz> &X,
                                 const std::vector<Mpz> &k_sec, size_t chunk_size, MSMHint &hint, size_t max_bitlen,
                                 const QFI *tab1, const QFI *tab2)
{
    hint.cross_terms.clear();

    for (size_t j = 0; j < MSM_C; ++j)
    {
        for (size_t k = 0; k < MSM_C; ++k)
        {
            if (j == k)
                continue;

            Mpz exp_sum(0ul);
            for (size_t i = 0; i < chunk_size; ++i)
            {
                Mpz::addmul(exp_sum, k_sec[j * chunk_size + i], X[k * chunk_size + i]);
            }

            QFI T_jk;
            nupow_fast(C, T_jk, gen, exp_sum, max_bitlen, BICYCL::TABLE_W, tab1, tab2);
            hint.cross_terms.push_back(T_jk);
        }
    }
}

inline void msm_delegation_verify(const ClassGroup &C, const std::vector<QFI> &G_hat, const std::vector<Mpz> &X,
                                  const Mpz &r_delegation, const MSMHint &hint, QFI &M_scaled)
{
    size_t chunk_size = G_hat.size();

    // Compute X_hat = \sum_{k=0}^{c-1} r^{c - 1 - k} X_k
    std::vector<Mpz> X_hat(chunk_size, Mpz(0ul));

    std::vector<Mpz> r_powers(MSM_C);
    r_powers[0] = Mpz(1ul);
    for (size_t j = 1; j < MSM_C; ++j)
    {
        Mpz::mul(r_powers[j], r_powers[j - 1], r_delegation);
    }

    for (size_t i = 0; i < chunk_size; ++i)
    {
        for (size_t k = 0; k < MSM_C; ++k)
        {
            Mpz::addmul(X_hat[i], X[k * chunk_size + i], r_powers[MSM_C - 1 - k]);
        }
    }

    // Compute M_hat = \prod_{i=0}^{N/c - 1} G_hat_i^{X_hat_i}
    QFI M_hat;
    // Use parallel MSM
    nupow_parallel(C, M_hat, G_hat, X_hat, 7);

    // Subtract cross terms: \sum_{j \neq k} r^{c - 1 + j - k} T_{j,k}
    QFI cross_sum = C.one();
    size_t hint_idx = 0;

    for (size_t j = 0; j < MSM_C; ++j)
    {
        for (size_t k = 0; k < MSM_C; ++k)
        {
            if (j == k)
                continue;

            size_t power_idx = MSM_C - 1 + j - k;
            Mpz r_coeff = Mpz(1ul);
            for (size_t p = 0; p < power_idx; ++p)
            {
                Mpz::mul(r_coeff, r_coeff, r_delegation);
            }

            QFI term;
            C.nupow(term, hint.cross_terms[hint_idx++], r_coeff);
            C.nucomp(cross_sum, cross_sum, term);
        }
    }

    // M_scaled = M_hat * cross_sum^{-1}
    QFI cross_sum_inv(cross_sum);
    cross_sum_inv.neg();
    C.nucomp(M_scaled, M_hat, cross_sum_inv);
}

} // namespace BICYCL
